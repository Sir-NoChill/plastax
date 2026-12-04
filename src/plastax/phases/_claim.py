"""Free-slot counting and the claim of free slots for connection growth."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, no_type_check

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Int32

from plastax import monoid
from plastax._types import (
    DEAD,
    FROM_ID,
    Propagation,
)
from plastax.state import (
    Columns,
    NetworkStatic,
)

if TYPE_CHECKING:
    pass
from plastax.phases._product import nvidia_triton_available

# Block length for the two-level free-slot search: the largest power of two up
# to this that divides the bucket, so the per-block counts are a plain reshape.
_FREE_BLOCK = 1024


# jnp.searchsorted's default method ("scan") is a while loop, one tiny kernel
# launch per halving step on GPU; unrolled, the whole search fuses. At 5.4M
# edges this took the add phase from 0.34 to 0.07 ms per step.
_SEARCH = "scan_unrolled"

# Largest num_units whose pair id `src * num_units + dst` still fits in int32.
_INT32_PAIR_UNITS = 46340


def live_pair_member(
    from_id: Int32[Array, " cap"],
    to_id: Int32[Array, " cap"],
    dead: Bool[Array, " cap"],
    cand_src: Int32[Array, " p"],
    cand_dst: Int32[Array, " p"],
    num_units: int,
) -> Bool[Array, " p"]:
    """Whether each candidate `(src, dst)` is already a live edge of the bucket.

    Exact for every `num_units`: the live pair ids `src * num_units + dst`
    are sorted once and each candidate is binary-searched. While the id fits
    in int32 (num_units <= 46340) it is computed in int32; past that it would
    wrap, so it is computed in uint64 under a scoped `jax.enable_x64` (still a
    single-key radix sort on GPU, about 3x the int32 cost). Dead rows get an
    id no candidate can have. Cost is O((P + cap) log cap).

    Args:
        from_id: The bucket's source column.
        to_id: The bucket's destination column.
        dead: The bucket's tombstone mask.
        cand_src: Candidate source ids.
        cand_dst: Candidate destination ids, parallel to `cand_src`.
        num_units: Total unit count, the id bound.

    Returns:
        A mask over the candidates, True where the pair is live in the bucket.
    """
    cap = from_id.shape[0]
    last = jnp.int32(cap - 1)
    src = from_id.astype(jnp.int32)
    dst = to_id.astype(jnp.int32)
    if num_units <= _INT32_PAIR_UNITS:
        live_pair = jnp.where(dead, jnp.int32(-1), src * jnp.int32(num_units) + dst)
        sorted_live = jnp.sort(live_pair)
        cand_pair = cand_src * jnp.int32(num_units) + cand_dst
        pos = jnp.minimum(
            jnp.searchsorted(sorted_live, cand_pair, method=_SEARCH), last
        )
        hit: Bool[Array, " p"] = sorted_live[pos] == cand_pair
        return hit
    # Past the bound, the same search on a uint64 pair id. x64 is enabled
    # only while tracing these ops; nothing 64-bit escapes (the result is a
    # bool mask), so the rest of the step keeps the default 32-bit types.
    with jax.enable_x64(True):
        n = jnp.uint64(num_units)
        sentinel = jnp.uint64(num_units) * n  # above every real pair id
        live_pair64 = jnp.where(
            dead, sentinel, src.astype(jnp.uint64) * n + dst.astype(jnp.uint64)
        )
        sorted_live64 = jnp.sort(live_pair64)
        cand_pair64 = cand_src.astype(jnp.uint64) * n + cand_dst.astype(jnp.uint64)
        pos = jnp.minimum(
            jnp.searchsorted(sorted_live64, cand_pair64, method=_SEARCH), last
        )
        wide_hit: Bool[Array, " p"] = sorted_live64[pos] == cand_pair64
    return wide_hit


def repeats_earlier(
    src: Int32[Array, " k"], dst: Int32[Array, " k"]
) -> Bool[Array, " k"]:
    """Mark each `(src, dst)` pair that also occurs at an earlier position.

    Two stable single-key sorts (dst, then src) order the pairs
    lexicographically while keeping equal pairs in their original order, so
    in every run of equal pairs all but the first-positioned copy is marked.
    O(k log k), for the (small) per-step top-k.

    Args:
        src: Source ids.
        dst: Destination ids, parallel to `src`.

    Returns:
        True where the same pair occurs at a lower index.
    """
    order = jnp.arange(src.shape[0], dtype=jnp.int32)
    _, order = jax.lax.sort_key_val(dst, order, is_stable=True)
    _, order = jax.lax.sort_key_val(src[order], order, is_stable=True)
    s_src, s_dst = src[order], dst[order]
    same_as_prev = jnp.concatenate(
        [
            jnp.zeros((1,), dtype=jnp.bool_),
            (s_src[1:] == s_src[:-1]) & (s_dst[1:] == s_dst[:-1]),
        ]
    )
    repeated: Bool[Array, " k"] = (
        jnp.zeros_like(same_as_prev).at[order].set(same_as_prev)
    )
    return repeated


def free_block_length(capacity: int, max_block: int = _FREE_BLOCK) -> int:
    """The block length of a bucket's per-block free counts.

    The largest power of two up to `max_block` dividing `capacity`, so the
    counts are a plain reshape-and-sum; below 64 (an awkward capacity) it is
    `max_block` and the mask is padded instead. A producer of precomputed
    block counts (see `free_block_counts`) must use this length.

    Args:
        capacity: The bucket's (static) capacity.
        max_block: The largest block length, a power of two of at least 64:
            1024 for the XLA claim, `TRITON_CLAIM_BLOCK` for the Triton one.

    Returns:
        The block length.
    """
    block = max_block
    while block > 1 and capacity % block:
        block //= 2
    return block if block >= 64 else max_block


def free_block_counts(
    dead: Bool[Array, " cap"], max_block: int = _FREE_BLOCK
) -> Int32[Array, " blocks"]:
    """Count the free (dead) slots in each block of the bucket.

    One reduction over the mask, in blocks of `free_block_length(cap,
    max_block)` (the last block padded with live slots when the length does
    not divide `cap`).

    Args:
        dead: The bucket's tombstone mask.
        max_block: As for `free_block_length`.

    Returns:
        The per-block free counts (not cumulative).
    """
    cap = dead.shape[0]
    block = free_block_length(cap, max_block)
    if cap % block:
        dead = jnp.pad(dead, (0, -cap % block))
    counts: Int32[Array, " blocks"] = dead.reshape(-1, block).sum(
        axis=1, dtype=jnp.int32
    )
    return counts


def regroup_free_counts(
    counts: Int32[Array, " blocks"], block: int, capacity: int
) -> Int32[Array, " groups"]:
    """Per-block free counts in `count_free_blocks`' blocks, from finer ones.

    Exact: `free_block_length(capacity)` is a multiple of
    `free_block_length(capacity, m)` for every power-of-two `m` of at least 64
    (it is the same block, or a larger power of two), and the padded tail
    blocks hold no free slots, so each coarse block is a sum of whole fine
    ones.

    Args:
        counts: `free_block_counts(dead, m)` for some `m`.
        block: That count's block length, `free_block_length(capacity, m)`.
        capacity: The bucket's (or shard slice's) capacity.

    Returns:
        `free_block_counts(dead)`, the counts in `free_block_length(capacity)`
        blocks.
    """
    ratio = free_block_length(capacity) // block
    if ratio == 1:
        return counts
    if -counts.shape[0] % ratio:
        counts = jnp.pad(counts, (0, -counts.shape[0] % ratio))
    grouped: Int32[Array, " groups"] = counts.reshape(-1, ratio).sum(axis=1)
    return grouped


def count_free_blocks(
    dead: Bool[Array, " cap"],
) -> tuple[Int32[Array, " blocks"], int]:
    """Inclusive running count of free (dead) slots per block of the bucket.

    The first level of the free-slot search: `blocks[b]` counts the dead slots
    in blocks 0..b. Reads the mask once (a reduction), where a slot-level
    cumsum would also write 4 bytes per slot.

    Args:
        dead: The bucket's tombstone mask.

    Returns:
        The per-block inclusive counts and the (static) block length. The last
        count is the bucket's total free slots.
    """
    running: Int32[Array, " blocks"] = jnp.cumsum(free_block_counts(dead))
    return running, free_block_length(dead.shape[0])


def nth_free_slot(
    dead: Bool[Array, " cap"],
    free_blocks: Int32[Array, " blocks"],
    block: int,
    rank: Int32[Array, " k"],
) -> Int32[Array, " k"]:
    """Position of each `rank`-th (0-based) free slot of the bucket.

    The second level: a binary search over the block counts finds each rank's
    block, then a cumsum over just that block finds the slot -- O(k * block)
    work, independent of the capacity. Ranks at or beyond the free count return
    an arbitrary in-bounds position; callers mask them. `nth_free_slots` for
    one bucket.

    Args:
        dead: The bucket's tombstone mask.
        free_blocks: `count_free_blocks(dead)`'s running counts.
        block: `count_free_blocks(dead)`'s block length.
        rank: The free-slot ranks to locate.

    Returns:
        One slot position per rank.
    """
    slots = nth_free_slots([dead], [free_blocks], block, rank[None])
    slot: Int32[Array, " k"] = slots[0]
    return slot


def nth_free_slots(
    deads: Sequence[Bool[Array, " _cap"]],
    free_blocks: Sequence[Int32[Array, " _blocks"]],
    block: int,
    rank: Int32[Array, "buckets k"],
) -> Int32[Array, "buckets k"]:
    """`nth_free_slot` for several buckets of one block length, in one pass.

    The buckets' running block counts are laid end to end, each lifted by the
    free slots of the buckets before it, so one search over that monotone list
    finds every bucket's blocks, and one cumsum over the gathered blocks finds
    the slots. Each bucket's result equals `nth_free_slot` on that bucket
    alone, placeholders included.

    Args:
        deads: Each bucket's tombstone mask.
        free_blocks: Each bucket's `count_free_blocks` running counts.
        block: The buckets' (shared) block length.
        rank: Per bucket, the free-slot ranks to locate.

    Returns:
        Per bucket, one slot position per rank.
    """
    caps = np.array([d.shape[0] for d in deads], np.int32)
    num_blocks = np.array([r.shape[0] for r in free_blocks], np.int32)
    first_block = np.concatenate([[0], np.cumsum(num_blocks)[:-1]]).astype(np.int32)
    # Bucket i's free slots come after base[i] in the joint count.
    totals = jnp.stack([r[-1] for r in free_blocks])
    base = jnp.cumsum(totals) - totals
    joint = jnp.concatenate([r + base[i] for i, r in enumerate(free_blocks)])
    target = rank + jnp.int32(1)
    found = jnp.searchsorted(
        joint, (target + base[:, None]).ravel(), method=_SEARCH
    ).astype(jnp.int32)
    b = jnp.minimum(
        found.reshape(rank.shape) - first_block[:, None], num_blocks[:, None] - 1
    )
    before = jnp.where(
        b > 0,
        joint[jnp.maximum(first_block[:, None] + b - 1, 0)] - base[:, None],
        jnp.int32(0),
    )
    lane = jnp.arange(block, dtype=jnp.int32)
    blocks: list[jax.Array] = []
    for i, dead in enumerate(deads):
        idx = b[i][:, None] * jnp.int32(block) + lane[None, :]
        cap = dead.shape[0]
        blocks.append(jnp.where(idx < cap, dead[jnp.minimum(idx, cap - 1)], False))
    in_block = jnp.stack(blocks)
    running = jnp.cumsum(in_block.astype(jnp.int32), axis=2)
    offset = jax.vmap(functools.partial(jnp.searchsorted, method=_SEARCH))(
        running.reshape(-1, block), (target - before).ravel()
    ).astype(jnp.int32)
    slot: Int32[Array, "buckets k"] = jnp.minimum(
        b * jnp.int32(block) + offset.reshape(rank.shape), caps[:, None] - 1
    )
    return slot


def _live_conn_count(conns: tuple[Columns, ...]) -> jax.Array:
    """Total live (non-DEAD) connections across the buckets, int32 scalar."""
    return sum(
        (jnp.sum(~bucket[DEAD.name]).astype(jnp.int32) for bucket in conns),
        start=jnp.int32(0),
    )


def _raise_on_overflow(flag: Any) -> None:
    """Raise when a growth commit overflowed (`on_overflow = "error"`)."""
    if bool(flag):
        raise RuntimeError(
            "add_conn overflow: selected candidates exceeded the free "
            'connection capacity (the rule declares on_overflow = "error").'
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class GrowthClaim:
    """One bucket's selected growth candidates, ready for the free-slot claim.

    Candidates claim free slots in candidate order: the i-th growable
    candidate takes the bucket's i-th free (dead) slot, in slot order. A
    growable candidate left without a slot is overflow.

    Attributes:
        growable: `(k,)` candidates that may take a slot.
        violating: `(k,)` candidates whose edge, once committed, breaks the
            leveling invariant (sets `needs_resort`).
        values: Each written connection column's `(k,)` values, already in the
            column's dtype: every connection field but `DEAD`, which a claim
            always clears.
    """

    growable: Bool[Array, " k"]
    violating: Bool[Array, " k"]
    values: dict[str, jax.Array]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class GrowthRemainder:
    """The selected growth candidates a step's claim dropped for lack of room.

    A growth step that overflows returns this alongside its state, so the
    `Driver` can grow the full buckets and claim exactly these candidates
    (`build_growth_retry`) without re-running the step: the selection is kept,
    only the claim gets more room.

    Attributes:
        claims: Per bucket, the step's claim with `growable` narrowed to the
            dropped candidates, still in the total order (all False when
            nothing was dropped).
        levels: Per bucket, each candidate's source level (read by the
            PIPELINE claim).
    """

    claims: tuple[GrowthClaim, ...]
    levels: tuple[Int32[Array, " k"], ...]


def xla_claim(
    bucket: Columns,
    claim: GrowthClaim,
    *,
    shard_axis: str | None = None,
    num_shards: int = 1,
    free_counts: tuple[Int32[Array, " blocks"], int] | None = None,
) -> tuple[Columns, Bool[Array, " k"], Bool[Array, " k"]]:
    """Claim free slots for one bucket's candidates and write them, in plain XLA.

    `xla_claim_buckets` for one bucket.

    Args:
        bucket: The bucket's (local) columns.
        claim: The bucket's candidates.
        shard_axis: The Scheme-A mesh axis, or None when unsharded.
        num_shards: The Scheme-A shard count (1 when unsharded).
        free_counts: As for `xla_claim_buckets`, for this bucket.

    Returns:
        The updated columns, and per candidate whether it overflowed and
        whether it was committed with a leveling-breaking edge. Both masks are
        replicated across shards.
    """
    (new_bucket,), overflowed, resort = xla_claim_buckets(
        [bucket],
        [claim],
        shard_axis=shard_axis,
        num_shards=num_shards,
        free_counts=[free_counts],
    )
    return new_bucket, overflowed[0], resort[0]


def xla_claim_buckets(
    buckets: Sequence[Columns],
    claims: Sequence[GrowthClaim],
    *,
    shard_axis: str | None = None,
    num_shards: int = 1,
    free_counts: Sequence[tuple[Int32[Array, " _blocks"], int] | None] | None = None,
) -> tuple[list[Columns], Bool[Array, "buckets k"], Bool[Array, "buckets k"]]:
    """Claim free slots for each bucket's candidates and write them, in plain XLA.

    The portable claim, sharding-aware. Each bucket's claim is independent
    of the others; they share kernels (the ranking, the cross-shard counts
    and the free-slot search) where their shapes allow, which changes no
    result. Every candidate list has the same length.

    Under Scheme-A the dead mask is this shard's capacity slice, so the claim
    runs over the LOCAL slice and is coordinated across shards: each growable
    candidate takes a GLOBAL free-slot rank and lands on the one shard that
    owns it. Because shard g holds arena positions [g*local_capacity,
    (g+1)*local_capacity), the global free-slot order (shard 0's free slots,
    then shard 1's, ...) is exactly the single-device position order -- so a
    candidate lands where the single-device claim would put it.

    Args:
        buckets: Each bucket's (local) columns.
        claims: Each bucket's candidates.
        shard_axis: The Scheme-A mesh axis, or None when unsharded.
        num_shards: The Scheme-A shard count (1 when unsharded).
        free_counts: Per bucket, precomputed `(free_block_counts(dead,
            max_block), free_block_length(cap, max_block))` of the bucket's
            current (local) dead mask for any `max_block` (for example from a
            fused prune sweep), or None to compute them here.

    Returns:
        The updated columns per bucket, and per bucket and candidate whether
        it overflowed and whether it was committed with a leveling-breaking
        edge. Both masks are replicated across shards.
    """
    num = len(buckets)
    counts: list[tuple[Int32[Array, " _blocks"], int] | None] = (
        list(free_counts) if free_counts is not None else [None] * num
    )
    growable = jnp.stack([claim.growable for claim in claims])
    k = growable.shape[1]
    deads = [bucket[DEAD.name] for bucket in buckets]
    # Per-block free counts over this shard's slice: one reduction reading the
    # dead mask, instead of a capacity-sized cumsum. Two-level search for a
    # small claim (O(k * block) past one reduction); for a claim large next to
    # the bucket that gather outgrows one capacity-sized cumsum, which is then
    # used instead.
    running: dict[int, jax.Array] = {}
    block_len: dict[int, int] = {}
    free_through: dict[int, jax.Array] = {}
    local_free_of: list[jax.Array] = []
    for b, dead_b in enumerate(deads):
        local_capacity = dead_b.shape[0]
        if k * _FREE_BLOCK <= local_capacity:
            given = counts[b]
            if given is None:
                running[b], block_len[b] = count_free_blocks(dead_b)
            else:
                fine, fine_block = given
                running[b] = jnp.cumsum(
                    regroup_free_counts(fine, fine_block, local_capacity)
                )
                block_len[b] = free_block_length(local_capacity)
            local_free_of.append(running[b][-1])
        else:
            free_through[b] = jnp.cumsum(dead_b.astype(jnp.int32))
            local_free_of.append(free_through[b][-1])
    local_free = jnp.stack(local_free_of)
    # This shard's offset into each bucket's global free-slot space, and the
    # total free counts. The offset is an exclusive prefix of the per-shard
    # free counts (an all-gather -- a prefix is not a plain all-reduce) and
    # feeds only the per-shard placement below. total_free is a psum, not
    # sum(all_gather): it flows into `overflow` and `needs_resort`, which
    # shard_map requires be provably replicated, and psum is the all-reduce it
    # recognizes as replicating. Both are device-resident collectives.
    if shard_axis is not None:
        all_free = jax.lax.all_gather(local_free, shard_axis)
        my_index = jax.lax.axis_index(shard_axis)
        offset = jnp.sum(
            jnp.where(jnp.arange(num_shards)[:, None] < my_index, all_free, 0), axis=0
        )
        total_free = monoid.sum_.collective(local_free, shard_axis)
    else:
        offset = jnp.zeros((num,), jnp.int32)
        total_free = local_free
    # growth_rank[b, i] = candidate i's rank among bucket b's growable
    # candidates -- its global free-slot index. A candidate whose rank exceeds
    # the total free slots is overflow: dropped, flag raised.
    growth_rank = jnp.cumsum(growable.astype(jnp.int32), axis=1) - 1
    committed = growable & (growth_rank < total_free[:, None])
    overflowed = growable & (growth_rank >= total_free[:, None])
    # A committed candidate belongs to THIS shard iff its global rank falls in
    # [offset, offset + local_free); place it at that shard-local free slot,
    # else scatter to `local_capacity` (out of this slice's range), dropped by
    # the scatter's drop mode.
    local_rank = growth_rank - offset[:, None]
    mine = committed & (local_rank >= 0) & (local_rank < local_free[:, None])
    safe_rank = jnp.where(mine, local_rank, jnp.int32(0))
    free_slot: dict[int, jax.Array] = {}
    for block in sorted(set(block_len.values())):
        same = [b for b in sorted(block_len) if block_len[b] == block]
        slots = nth_free_slots(
            [deads[b] for b in same],
            [running[b] for b in same],
            block,
            safe_rank[np.array(same)],
        )
        free_slot.update((b, slots[i]) for i, b in enumerate(same))
    for b, through in free_through.items():
        free_slot[b] = jnp.searchsorted(
            through, safe_rank[b] + jnp.int32(1), method=_SEARCH
        ).astype(jnp.int32)
    new_buckets: list[Columns] = []
    for b, (bucket, claim) in enumerate(zip(buckets, claims, strict=True)):
        local_capacity = deads[b].shape[0]
        target_slot = jnp.where(mine[b], free_slot[b], jnp.int32(local_capacity))
        new_bucket: Columns = dict(bucket)
        for name, column in bucket.items():
            value = (
                jnp.zeros((k,), dtype=column.dtype)
                if name == DEAD.name
                else claim.values[name]
            )
            new_bucket[name] = column.at[target_slot].set(value, mode="drop")
        new_buckets.append(new_bucket)
    violating = jnp.stack([claim.violating for claim in claims])
    return new_buckets, overflowed, committed & violating


def pipeline_claim(
    bucket: Columns,
    claim: GrowthClaim,
    cand_level: Int32[Array, " k"],
    unit_level: Int32[Array, " num_units"],
    tail_start: Int32[Array, ""],
    *,
    shard_axis: str | None = None,
    num_shards: int = 1,
) -> tuple[Columns, Bool[Array, " k"], Bool[Array, " k"], Int32[Array, ""]]:
    """Claim the PIPELINE bucket's slots: own dead slots, then the tail.

    A dead slot below `tail_start` belongs to the level of its former
    occupant's source unit (`unit_level[FROM_ID]`). Each level's growable
    candidates, in candidate order, first take that level's own dead slots in
    slot order; the rest spill to the never-used tail, levels ascending and in
    candidate order within a level, the i-th spill taking slot
    `tail_start + i`. A spill past the end of the bucket is overflow. No level
    takes another level's dead slot.

    Under Scheme-A the dead mask is this shard's capacity slice, holding the
    global positions `[g * local_capacity, (g + 1) * local_capacity)`. The
    per-level dead counts are all-gathered (one `num_units`-long count vector
    per shard), so each candidate takes its global per-level rank on the one
    shard holding it, and a tail spill lands on the shard owning its global
    position -- exactly where the single-device claim puts it.

    Args:
        bucket: The bucket's (local) columns.
        claim: The bucket's candidates.
        cand_level: Each candidate's source level.
        unit_level: Every unit's level (levels are below `num_units`).
        tail_start: The bucket's high-water mark (replicated).
        shard_axis: The Scheme-A mesh axis, or None when unsharded.
        num_shards: The Scheme-A shard count (1 when unsharded).

    Returns:
        The updated columns; per candidate whether it overflowed and whether
        it was committed with a leveling-breaking edge (both replicated); and
        the new high-water mark.
    """
    growable = claim.growable
    k = growable.shape[0]
    dead_b = bucket[DEAD.name]
    local_capacity = dead_b.shape[0]
    num_levels = unit_level.shape[0]
    base = (
        jax.lax.axis_index(shard_axis).astype(jnp.int32) * jnp.int32(local_capacity)
        if shard_axis is not None
        else jnp.int32(0)
    )
    position = base + jnp.arange(local_capacity, dtype=jnp.int32)
    owner = jnp.clip(bucket[FROM_ID.name].astype(jnp.int32), 0, num_levels - 1)
    # Each slot's claim domain: its former source's level for a used dead
    # slot, the out-of-range `num_levels` for a live or never-used one.
    domain = jnp.where(
        dead_b & (position < tail_start),
        unit_level[owner].astype(jnp.int32),
        jnp.int32(num_levels),
    )
    local_count = jnp.zeros((num_levels + 1,), jnp.int32).at[domain].add(1)[:num_levels]
    if shard_axis is not None:
        all_counts = jax.lax.all_gather(local_count, shard_axis)
        before = jnp.arange(num_shards) < jax.lax.axis_index(shard_axis)
        offset = jnp.sum(jnp.where(before[:, None], all_counts, 0), axis=0)
        total = monoid.sum_.collective(local_count, shard_axis)
    else:
        offset = jnp.zeros((num_levels,), jnp.int32)
        total = local_count

    # Level-major candidate order (stable, so candidate order within a
    # level); non-growable candidates sort last.
    level = jnp.clip(cand_level.astype(jnp.int32), 0, num_levels - 1)
    key = jnp.where(growable, level, jnp.int32(num_levels))
    order = jnp.argsort(key, stable=True)
    sorted_key = key[order]
    first = jnp.searchsorted(sorted_key, sorted_key, side="left").astype(jnp.int32)
    own_rank = (
        jnp.zeros((k,), jnp.int32).at[order].set(jnp.arange(k, dtype=jnp.int32) - first)
    )
    own = growable & (own_rank < total[level])
    spill = growable & ~own
    spill_rank = (
        jnp.zeros((k,), jnp.int32)
        .at[order]
        .set(jnp.cumsum(spill[order].astype(jnp.int32)) - 1)
    )
    tail_free = jnp.int32(local_capacity * num_shards) - tail_start
    to_tail = spill & (spill_rank < tail_free)
    overflowed = spill & ~to_tail
    committed = own | to_tail

    # This shard's own-slot placements: the local rank inside the level's
    # dead slots, sorted by (domain, position).
    local_rank = own_rank - offset[level]
    mine_own = own & (local_rank >= 0) & (local_rank < local_count[level])
    slot_order = jnp.argsort(domain, stable=True).astype(jnp.int32)
    local_start = jnp.cumsum(local_count) - local_count
    own_slot = slot_order[
        jnp.clip(local_start[level] + local_rank, 0, local_capacity - 1)
    ]
    tail_position = tail_start + spill_rank
    mine_tail = (
        to_tail
        & (tail_position >= base)
        & (tail_position < base + jnp.int32(local_capacity))
    )
    target_slot = jnp.where(
        mine_own,
        own_slot,
        jnp.where(mine_tail, tail_position - base, jnp.int32(local_capacity)),
    )
    new_bucket: Columns = dict(bucket)
    for name, column in bucket.items():
        value = (
            jnp.zeros((k,), dtype=column.dtype)
            if name == DEAD.name
            else claim.values[name]
        )
        new_bucket[name] = column.at[target_slot].set(value, mode="drop")
    new_tail = tail_start + jnp.sum(to_tail, dtype=jnp.int32)
    return new_bucket, overflowed, committed & claim.violating, new_tail


# Triton claim tiling: candidates per program (TILE), block counts compared
# against every candidate per placement step (CHUNK), block counts per coarse
# window (WIDE), the coarse window counts (and earlier tiles' counts) one
# program reads per step (COARSE), and
# warps per claim program.
_CLAIM_TILE = 32
_CLAIM_CHUNK = 1024
_CLAIM_WIDE = 1024
_CLAIM_COARSE = 256
_CLAIM_WARPS = 4
# Written columns per bucket the kernel is specialised for; above it the
# claim falls back to XLA. Generous: the builtins plus an Adam bundle are 6.
TRITON_CLAIM_MAX_FIELDS = 32
# The Triton claim's block length (see `free_block_length`): each candidate
# reads its block's dead mask, so a short block keeps that read small.
TRITON_CLAIM_BLOCK = 256


# no_type_check also keeps jaxtyping's test-time import hook from wrapping the
# nested kernels, which would hide their closure (`tl`) from Triton.
@functools.cache
@no_type_check
def _triton_claim_kernels() -> tuple[Any, Any, Any]:
    """The claim kernels, built on first use so plastax never imports triton.

    `prep` sums the inputs every claim program needs a prefix of: the growable
    candidates per tile, and the free slots per coarse window of block counts.
    `claim` places every candidate and writes every column but `DEAD`; `clear`
    then clears `DEAD` at the placed slots. `clear` is its own launch because
    `claim`'s programs read the dead mask, which a write in `claim` would
    race: a candidate's slot is found by a cumsum over its whole block, where
    another program may be placing its own candidates.
    """
    import triton
    import triton.language as tl

    # Triton kernel arguments are pointers, tuples of pointers and constexprs,
    # which carry no Python annotations the type checkers understand.
    @triton.jit
    def prep(  # noqa: ANN202
        flags_ptr,  # noqa: ANN001
        counts,  # noqa: ANN001
        windows_ptr,  # noqa: ANN001
        tiles_ptr,  # noqa: ANN001
        status_ptr,  # noqa: ANN001
        K: tl.constexpr,
        NBLKS: tl.constexpr,
        NB: tl.constexpr,
        NT: tl.constexpr,
        TILE: tl.constexpr,
        WIDE: tl.constexpr,
        WSTRIDE: tl.constexpr,
        TILES_PER: tl.constexpr,
    ):
        p = tl.program_id(0)
        b = tl.program_id(1)
        for i in tl.static_range(NB):
            if b == i:
                if p * WIDE < NBLKS[i]:
                    o = p * WIDE + tl.arange(0, WIDE)
                    c = tl.load(counts[i] + o, mask=o < NBLKS[i], other=0)
                    tl.store(windows_ptr + i * WSTRIDE + p, tl.sum(c, axis=0))
        if p * TILES_PER < NT:
            t = p * TILES_PER + tl.arange(0, TILES_PER)
            idx = t[:, None] * TILE + tl.arange(0, TILE)[None, :]
            f = tl.load(flags_ptr + b * K + idx, mask=idx < K, other=0).to(tl.int32)
            tl.store(tiles_ptr + b * NT + t, tl.sum(f & 1, axis=1), mask=t < NT)
        if (p == 0) & (b == 0):
            tl.store(status_ptr + tl.arange(0, 2), tl.zeros((2,), tl.int32))

    @triton.jit
    def claim_bucket(  # noqa: ANN202
        flags_ptr,  # noqa: ANN001
        tiles_ptr,  # noqa: ANN001
        windows_ptr,  # noqa: ANN001
        counts_ptr,  # noqa: ANN001
        dead_ptr,  # noqa: ANN001
        vals,  # noqa: ANN001
        cols,  # noqa: ANN001
        status_ptr,  # noqa: ANN001
        slot_ptr,  # noqa: ANN001
        K: tl.constexpr,
        CAP: tl.constexpr,
        NBLK: tl.constexpr,
        BLK: tl.constexpr,
        NF: tl.constexpr,
        TILE: tl.constexpr,
        CHUNK: tl.constexpr,
        LOG_CHUNK: tl.constexpr,
        WIDE: tl.constexpr,
        NWIN: tl.constexpr,
        COARSE: tl.constexpr,
    ):
        tile = tl.program_id(0)
        offs = tile * TILE + tl.arange(0, TILE)
        in_k = offs < K
        flags = tl.load(flags_ptr + offs, mask=in_k, other=0).to(tl.int32)
        grow = flags & 1
        n_grow = tl.sum(grow, axis=0)
        # This tile's first free rank: the growable candidates of earlier tiles.
        base = n_grow * 0
        for s in range(0, tile, COARSE):
            o = s + tl.arange(0, COARSE)
            base += tl.sum(tl.load(tiles_ptr + o, mask=o < tile, other=0), axis=0)
        rank = base + tl.cumsum(grow, axis=0) - 1
        slot = tl.full((TILE,), -1, tl.int32)
        if n_grow > 0:
            # The coarse window of block counts holding free rank `base`, then
            # the chunk within it.
            ow = tl.arange(0, COARSE)
            w = 0
            per_window = tl.load(windows_ptr + ow, mask=ow < NWIN, other=0)
            carry = n_grow * 0
            wsum = tl.sum(per_window, axis=0)
            while (w + COARSE < NWIN) & (carry + wsum <= base):
                carry += wsum
                w += COARSE
                per_window = tl.load(windows_ptr + w + ow, mask=w + ow < NWIN, other=0)
                wsum = tl.sum(per_window, axis=0)
            skipped = (tl.cumsum(per_window, axis=0) + carry) <= base
            w0 = (w + tl.sum(skipped.to(tl.int32), axis=0)) * WIDE
            carry += tl.sum(tl.where(skipped, per_window, 0), axis=0)
            sub = tl.arange(0, WIDE // CHUNK)[:, None] * CHUNK
            o2 = w0 + sub + tl.arange(0, CHUNK)[None, :]
            window = tl.load(counts_ptr + o2, mask=o2 < NBLK, other=0)
            chunk_sums = tl.sum(window, axis=1)
            skipped = (tl.cumsum(chunk_sums, axis=0) + carry) <= base
            c0 = w0 + tl.sum(skipped.to(tl.int32), axis=0) * CHUNK
            carry += tl.sum(tl.where(skipped, chunk_sums, 0), axis=0)
            # Each candidate's block, and the free slots before that block,
            # chunk by chunk (the tile's ranks are consecutive, so usually one
            # chunk): a binary search of the chunk's running counts.
            block = tl.full((TILE,), -1, tl.int32)
            before = tl.zeros((TILE,), tl.int32)
            pending = grow == 1
            while (tl.max(pending.to(tl.int32), axis=0) > 0) & (c0 < NBLK):
                o = c0 + tl.arange(0, CHUNK)
                chunk = tl.load(counts_ptr + o, mask=o < NBLK, other=0)
                through = tl.cumsum(chunk, axis=0) + carry
                csum = tl.sum(chunk, axis=0)
                here = pending & (rank < carry + csum)
                at = tl.zeros((TILE,), tl.int32)  # blocks of the chunk <= rank
                for step in tl.static_range(LOG_CHUNK):
                    half = CHUNK >> (step + 1)
                    probe = tl.gather(through, at + (half - 1), 0)
                    at = tl.where(probe <= rank, at + half, at)
                prior = tl.gather(through, tl.maximum(at - 1, 0), 0)
                block = tl.where(here, c0 + at, block)
                before = tl.where(here, tl.where(at > 0, prior, carry), before)
                pending = pending & ~here
                carry += csum
                c0 += CHUNK
            # Within its block, the candidate's slot is its (rank - before)-th
            # free slot. The block's dead mask is read as 32-bit words (four
            # 0/1 bytes each): a running count over the words finds the word,
            # three compares the byte.
            lanes = tl.arange(0, BLK // 4)[None, :]
            wpos = block[:, None] * (BLK // 4) + lanes
            ok = (block >= 0)[:, None] & (wpos < CAP // 4)
            words = tl.load(
                dead_ptr.to(tl.pointer_type(tl.uint32)) + wpos, mask=ok, other=0
            )
            per_word = ((words * 0x01010101) >> 24).to(tl.int32)
            want = rank - before + 1
            word = tl.sum(
                (tl.cumsum(per_word, axis=1) < want[:, None]).to(tl.int32), axis=1
            )
            picked = tl.sum(tl.where(lanes == word[:, None], words, 0), axis=1)
            want -= tl.sum(tl.where(lanes < word[:, None], per_word, 0), axis=1)
            first = (picked & 1).to(tl.int32)
            second = first + ((picked >> 8) & 1).to(tl.int32)
            third = second + ((picked >> 16) & 1).to(tl.int32)
            byte = (
                (first < want).to(tl.int32)
                + (second < want).to(tl.int32)
                + (third < want).to(tl.int32)
            )
            slot = tl.where(block >= 0, block * BLK + word * 4 + byte, slot)
        committed = slot >= 0
        tl.store(slot_ptr + offs, tl.where(committed, slot, CAP), mask=in_k)
        for f in tl.static_range(NF):
            value = tl.load(vals[f] + offs, mask=in_k)
            tl.store(cols[f] + slot, value, mask=committed)
        if tl.max(((grow == 1) & ~committed).to(tl.int32), axis=0) > 0:
            tl.atomic_max(status_ptr, 1, sem="relaxed")
        if tl.max((committed & ((flags & 2) != 0)).to(tl.int32), axis=0) > 0:
            tl.atomic_max(status_ptr + 1, 1, sem="relaxed")

    @triton.jit
    def claim(  # noqa: ANN202
        flags_ptr,  # noqa: ANN001
        tiles_ptr,  # noqa: ANN001
        windows_ptr,  # noqa: ANN001
        counts,  # noqa: ANN001
        deads,  # noqa: ANN001
        vals,  # noqa: ANN001
        cols,  # noqa: ANN001
        status_ptr,  # noqa: ANN001
        slot_ptr,  # noqa: ANN001
        K: tl.constexpr,
        CAPS: tl.constexpr,
        NBLKS: tl.constexpr,
        BLKS: tl.constexpr,
        NB: tl.constexpr,
        NF: tl.constexpr,
        NT: tl.constexpr,
        TILE: tl.constexpr,
        CHUNK: tl.constexpr,
        LOG_CHUNK: tl.constexpr,
        WIDE: tl.constexpr,
        NWINS: tl.constexpr,
        WSTRIDE: tl.constexpr,
        COARSE: tl.constexpr,
    ):
        b = tl.program_id(1)
        for i in tl.static_range(NB):
            if b == i:
                claim_bucket(
                    flags_ptr + i * K,
                    tiles_ptr + i * NT,
                    windows_ptr + i * WSTRIDE,
                    counts[i],
                    deads[i],
                    vals[i],
                    cols[i],
                    status_ptr,
                    slot_ptr + i * K,
                    K,
                    CAPS[i],
                    NBLKS[i],
                    BLKS[i],
                    NF,
                    TILE,
                    CHUNK,
                    LOG_CHUNK,
                    WIDE,
                    NWINS[i],
                    COARSE,
                )

    @triton.jit
    def clear(  # noqa: ANN202
        slot_ptr,  # noqa: ANN001
        deads,  # noqa: ANN001
        K: tl.constexpr,
        CAPS: tl.constexpr,
        NB: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(1)
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        for i in tl.static_range(NB):
            if b == i:
                slot = tl.load(slot_ptr + i * K + offs, mask=offs < K, other=CAPS[i])
                tl.store(deads[i] + slot, 0, mask=slot < CAPS[i])

    return prep, claim, clear


def triton_claim_applies(static: NetworkStatic, growth: str) -> bool:
    """Whether add_conn claims through `triton_claim` (for a non-empty claim).

    The fused claim is the TOPOLOGICAL bucket claim (`pipeline_claim` serves
    PIPELINE). It needs jax_triton on an NVIDIA GPU and one device (it is not
    validated inside shard_map), is specialised for a bounded column count,
    and reads the dead masks as 32-bit words (capacities a multiple of 4);
    anything else, or `growth="xla"`, takes the portable XLA claim.

    Args:
        static: The network's static configuration.
        growth: The requested claim engine: "auto", "xla", or "triton".

    Returns:
        Whether the Triton claim runs.
    """
    return (
        growth != "xla"
        and static.propagation is Propagation.TOPOLOGICAL
        and static.sharding is None
        and len(static.conn_fields) - 1 <= TRITON_CLAIM_MAX_FIELDS
        and all(cap % 4 == 0 for cap in static.level_capacities)
        and nvidia_triton_available()
    )


def triton_claim(
    buckets: list[Columns],
    claims: list[GrowthClaim],
    *,
    block_counts: list[Int32[Array, " _"]] | None = None,
) -> tuple[list[Columns], Bool[Array, ""], Bool[Array, ""], Bool[Array, "buckets k"]]:
    """Claim free slots and write every column for all buckets in three launches.

    The fused counterpart of `xla_claim` on one device (NVIDIA GPUs, through
    jax_triton): the same slots, the same writes, the same flags. A `prep`
    launch sums the growable candidates per tile and the free slots per
    coarse window of block counts. Then one `claim` program takes a tile of
    candidates: its first free rank is the earlier tiles' growable count; the
    coarse windows, then the block counts, locate each candidate's block; a
    cumsum over that block's dead mask locates its slot; and every column but
    `DEAD` is written in place. A `clear` launch then clears `DEAD` at the
    placed slots. Every bucket shares the three launches (the grid's second
    axis is the bucket), so growth costs three kernels whatever the bucket
    count.

    Args:
        buckets: Every bucket's columns.
        claims: Every bucket's candidates, one per bucket, all of one `k`.
        block_counts: Precomputed `free_block_counts(dead,
            TRITON_CLAIM_BLOCK)` of each bucket's current dead mask (for
            example from a fused prune sweep), or None to compute them here.

    Returns:
        The updated buckets, whether any growable candidate overflowed,
        whether any committed edge breaks the leveling invariant, and per
        bucket and candidate whether it overflowed.

    Raises:
        ValueError: If a bucket capacity is not a multiple of 4 (the kernel
            reads the dead masks as 32-bit words).
    """
    import jax_triton  # ty: ignore[import-not-found]

    # The claim hands triton_call tuples of arrays (one per bucket), which it
    # flattens; its annotation admits only arrays, so call it untyped.
    triton_call: Any = jax_triton.triton_call

    prep_kernel, claim_kernel, clear_kernel = _triton_claim_kernels()
    num_buckets = len(buckets)
    k = claims[0].growable.shape[0]
    num_tiles = -(-k // _CLAIM_TILE)
    names = [name for name in buckets[0] if name != DEAD.name]
    deads = [bucket[DEAD.name] for bucket in buckets]
    caps = tuple(int(dead.shape[0]) for dead in deads)
    if block_counts is None:
        # The barrier keeps XLA from fusing the counts into the producer of
        # the dead masks (the prune sweep), where the reduction slowed that
        # whole elementwise pass: 92 -> 140 us at 5.4M edges. A separate
        # reduction re-reads the masks (2.8 MB per bucket there).
        counted = jax.lax.optimization_barrier(deads)  # type: ignore[no-untyped-call]
        block_counts = [free_block_counts(dead, TRITON_CLAIM_BLOCK) for dead in counted]
    num_blocks = tuple(int(c.shape[0]) for c in block_counts)
    if any(cap % 4 for cap in caps):
        raise ValueError("triton_claim: bucket capacities must be multiples of 4")
    num_windows = tuple(-(-n // _CLAIM_WIDE) for n in num_blocks)
    wstride = max(num_windows)
    flags = jnp.stack(
        [
            c.growable.astype(jnp.int8) | (c.violating.astype(jnp.int8) << 1)
            for c in claims
        ]
    ).reshape(-1)
    tiles_per = 1024 // _CLAIM_TILE
    windows, tiles, status = triton_call(
        flags,
        tuple(block_counts),
        kernel=prep_kernel,
        out_type=(
            jax.ShapeDtypeStruct((num_buckets * wstride,), jnp.int32),  # type: ignore[no-untyped-call]
            jax.ShapeDtypeStruct((num_buckets * num_tiles,), jnp.int32),  # type: ignore[no-untyped-call]
            jax.ShapeDtypeStruct((2,), jnp.int32),  # type: ignore[no-untyped-call]
        ),
        grid=(
            max(-(-max(num_blocks) // _CLAIM_WIDE), -(-num_tiles // tiles_per)),
            num_buckets,
        ),
        K=k,
        NBLKS=num_blocks,
        NB=num_buckets,
        NT=num_tiles,
        TILE=_CLAIM_TILE,
        WIDE=_CLAIM_WIDE,
        WSTRIDE=wstride,
        TILES_PER=tiles_per,
    )
    cols = [{name: jax.new_ref(bucket[name]) for name in names} for bucket in buckets]
    status_ref = jax.new_ref(status)
    slots = triton_call(
        flags,
        tiles,
        windows,
        tuple(block_counts),
        tuple(deads),
        tuple(tuple(c.values[name] for name in names) for c in claims),
        tuple(tuple(col[name] for name in names) for col in cols),
        status_ref,
        kernel=claim_kernel,
        out_type=jax.ShapeDtypeStruct((num_buckets * k,), jnp.int32),  # type: ignore[no-untyped-call]
        grid=(num_tiles, num_buckets),
        num_warps=_CLAIM_WARPS,
        K=k,
        CAPS=caps,
        NBLKS=num_blocks,
        BLKS=tuple(free_block_length(cap, TRITON_CLAIM_BLOCK) for cap in caps),
        NB=num_buckets,
        NF=len(names),
        NT=num_tiles,
        TILE=_CLAIM_TILE,
        CHUNK=_CLAIM_CHUNK,
        LOG_CHUNK=_CLAIM_CHUNK.bit_length() - 1,
        WIDE=_CLAIM_WIDE,
        NWINS=num_windows,
        WSTRIDE=wstride,
        COARSE=_CLAIM_COARSE,
    )
    dead_refs = tuple(jax.new_ref(dead) for dead in deads)
    triton_call(
        slots,
        dead_refs,
        kernel=clear_kernel,
        out_type=(),
        grid=(-(-k // 1024), num_buckets),
        K=k,
        CAPS=caps,
        NB=num_buckets,
        BLOCK=1024,
    )
    new_buckets: list[Columns] = []
    for bucket, col, dead_ref in zip(buckets, cols, dead_refs, strict=True):
        new_buckets.append(
            {
                name: (dead_ref if name == DEAD.name else col[name])[...]
                for name in bucket
            }
        )
    flags_out = status_ref[...] > 0
    growable = jnp.stack([c.growable for c in claims])
    unplaced = slots.reshape(num_buckets, k) == jnp.asarray(caps, jnp.int32)[:, None]
    return new_buckets, flags_out[0], flags_out[1], growable & unplaced
