"""Candidate connections for growth: shortlists, proposals, validity, dedupe."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int32

from plastax import monoid
from plastax import rng as rng_mod
from plastax._types import (
    DEAD,
    FROM_ID,
    LEVEL,
    TO_ID,
    ConnIdx,
    UnitIdx,
)
from plastax.network import Network
from plastax.state import (
    Columns,
    NetworkState,
    NetworkStatic,
)
from plastax.views import ConnView, UnitView

if TYPE_CHECKING:
    pass
from plastax.phases._claim import live_pair_member, repeats_earlier


@dataclasses.dataclass(frozen=True)
class ShortlistCoverage:
    """How much of one bucket's destination population a shortlist can reach.

    Attributes:
        bucket: the source-level bucket index.
        candidate_units: the shortlist size M the rule declares.
        source_units: units sitting at this bucket's source level.
        destination_units: units this bucket may grow INTO, i.e. those within
            the level-gap window and strictly deeper.
        covered: whether M reaches every eligible destination.
    """

    bucket: int
    candidate_units: int
    source_units: int
    destination_units: int
    covered: bool


def shortlist_coverage[GS](
    net: type[Network[GS]], static: NetworkStatic, state: NetworkState[GS]
) -> tuple[ShortlistCoverage, ...]:
    """Report, per bucket, whether the growth shortlist reaches every destination.

    A shortlisted `add_conn` draws candidates from the M most important sources
    at a bucket's own level crossed with the M most important eligible
    destinations. **M therefore bounds how many distinct units can receive a new
    edge**, which is a different and usually tighter constraint than the
    "M >= sqrt(zeta * E)" volume rule: a bucket whose destination layer is wider
    than M can only ever refill into M of those units, so a
    count-conserving churn quietly under-fills and the realized sparsity drifts
    away from the target. Measured on a 16-unit hidden layer, M=8 bled a
    128-edge arena down to 121-125 while M>=16 held it exactly.

    This runs on the host against a built state, because the level assignment
    that decides which units are eligible is runtime data, not static config --
    so the traced phase cannot check it for you.

    Args:
        net: the network type whose ``add_conn`` declares the shortlist.
        static: static network configuration.
        state: a built state, read for its LEVEL column.

    Returns:
        One ShortlistCoverage per bucket, empty when the net declares no
        shortlist (the exhaustive grid always covers everything).
    """
    add_conn = net.resolved().grow_conn
    kind = str(getattr(add_conn, "candidates", "exhaustive"))
    max_candidate_units: int | None = (
        getattr(add_conn, "shortlist_size", None) if kind != "exhaustive" else None
    )
    if add_conn is None or max_candidate_units is None:
        return ()
    levels = np.asarray(state.units[LEVEL.name])
    max_level_gap = int(getattr(add_conn, "max_level_gap", 1))
    out: list[ShortlistCoverage] = []
    for bucket in range(len(static.level_capacities)):
        sources = int(np.sum(levels == bucket))
        # matches build_add_conn_phase's own window: strictly deeper, within
        # the rule's level-gap window.
        destinations = int(
            np.sum((levels > bucket) & (levels <= bucket + max_level_gap))
        )
        out.append(
            ShortlistCoverage(
                bucket=bucket,
                candidate_units=max_candidate_units,
                source_units=sources,
                destination_units=destinations,
                covered=max_candidate_units >= destinations,
            )
        )
    return tuple(out)


def recommended_shortlist[GS](
    net: type[Network[GS]], static: NetworkStatic, state: NetworkState[GS]
) -> int:
    """Smallest shortlist that reaches every eligible destination in every bucket.

    Use as a floor, not a target: it satisfies the destination-coverage
    constraint only. The candidate *volume* rule still applies on top -- a churn
    frees about ``zeta * E`` slots and can refill only from the shortlisted
    grid, so size M above ``sqrt(zeta * E)`` as well.

    Args:
        net: the network type whose ``add_conn`` declares the shortlist.
        static: static network configuration.
        state: a built state, read for its LEVEL column.

    Returns:
        The maximum eligible-destination count over buckets, or 0 when the net
        declares no shortlist.
    """
    coverage = shortlist_coverage(net, static, state)
    return max((c.destination_units for c in coverage), default=0)


def importance_scores[GS](
    importance_fn: Callable[[UnitView, UnitIdx, GS], Float[Array, ""]],
    u_view: UnitView,
    g: GS,
    num_units: int,
) -> jax.Array:
    """The per-unit importance vector, for either shortlist flavour.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        importance_fn: the rule's `importance(u, i, g)` method.
        u_view: the unit view.
        g: the global state.
        num_units: the number of unit slots.

    Returns:
        A `(num_units,)` float32 vector of importances.
    """
    unit_ids = jnp.arange(num_units, dtype=jnp.int32)

    def one(i: jax.Array) -> jax.Array:
        return importance_fn(u_view, UnitIdx(i), g).astype(jnp.float32)

    return jax.vmap(one)(unit_ids)


def candidates_grid(num_units: int) -> tuple[jax.Array, jax.Array]:
    """The exhaustive candidate grid: every ordered `(src, dst)` unit pair.

    Args:
        num_units: the number of unit slots.

    Returns:
        `(flat_src, flat_dst)` int32 arrays of length `num_units**2`.
    """
    unit_ids = jnp.arange(num_units, dtype=jnp.int32)
    full_src = jnp.repeat(unit_ids, num_units, total_repeat_length=num_units**2)
    full_dst = jnp.tile(unit_ids, num_units)
    return full_src, full_dst


def candidates_shortlist(
    importance: jax.Array, pool_side: int
) -> tuple[jax.Array, jax.Array]:
    """The global shortlist grid: the top-M most important units, crossed.

    Args:
        importance: per-unit importance scores, `(num_units,)`.
        pool_side: M, the shortlist size.

    Returns:
        `(flat_src, flat_dst)` int32 arrays of length `pool_side**2`.
    """
    # top_k is the importance ranking: its equal-value tiebreak (lower index
    # first) is exactly the documented rule -- importance ties break by
    # ascending unit id -- so no 4-key sort is needed here.
    _, top = jax.lax.top_k(importance, pool_side)
    src = jnp.broadcast_to(top[:, None], (pool_side, pool_side)).reshape(-1)
    dst = jnp.broadcast_to(top[None, :], (pool_side, pool_side)).reshape(-1)
    return src, dst


def candidates_per_level(
    importance: jax.Array,
    unit_level: jax.Array,
    bucket_idx: int,
    pool_side: int,
    max_level_gap: int,
    direction: str = "any",
) -> tuple[jax.Array, jax.Array]:
    """One bucket's shortlist grid: top-M sources at its level x top-M windowed dests.

    A source top_k that pulls in a wrong-level unit (fewer than M sit at the
    level) is harmless -- the bucket's own `src_ok` filter drops it. The
    destination pool is every unit inside this level's validity window: the
    gap window (`abs(level - bucket) <= max_level_gap`) intersected with the
    rule's `direction`, so a deeper-only shortlist is `direction = "deeper"`
    and its destination pool never wastes slots on units the direction would
    veto anyway.

    Args:
        importance: per-unit importance scores, `(num_units,)`.
        unit_level: per-unit level column, `(num_units,)`.
        bucket_idx: the source-level bucket this grid serves.
        pool_side: M, the shortlist size.
        max_level_gap: the growth rule's level-gap window.
        direction: the rule's level-direction constraint.

    Returns:
        `(flat_src, flat_dst)` int32 arrays of length `pool_side**2`.
    """
    # Both top_k calls are importance rankings; their equal-value tiebreak
    # (lower index first) is the documented rule -- ties break by ascending
    # unit id (see candidates_shortlist).
    src_imp = jnp.where(unit_level == bucket_idx, importance, -jnp.inf)
    _, src_top = jax.lax.top_k(src_imp, pool_side)
    in_window = jnp.abs(unit_level - bucket_idx) <= max_level_gap
    if direction == "deeper":
        in_window = in_window & (unit_level > bucket_idx)
    elif direction == "same_or_deeper":
        in_window = in_window & (unit_level >= bucket_idx)
    _, dst_top = jax.lax.top_k(jnp.where(in_window, importance, -jnp.inf), pool_side)
    src = jnp.broadcast_to(src_top[:, None], (pool_side, pool_side)).reshape(-1)
    dst = jnp.broadcast_to(dst_top[None, :], (pool_side, pool_side)).reshape(-1)
    return src, dst


def _propose_rngs(
    seed: int, step: jax.Array, proposer_key: jax.Array, j: jax.Array
) -> rng_mod.Rng:
    """The draw stream of one proposal site (growth stream).

    Args:
        seed: the network seed (static).
        step: the framework step counter (scalar int32).
        proposer_key: the proposing entity's key word.
        j: the proposal index within the proposer.

    Returns:
        The site's Rng, sub-counter at 0.
    """
    return rng_mod.Rng.for_site(seed, step, 1, proposer_key, j)


def candidates_propose[GS](
    propose_fn: Callable[..., Any],
    u_view: UnitView,
    g: GS,
    num_proposals: int,
    num_units: int,
    *,
    seed: int,
    step: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The global proposer's candidates: P proposals, order index = j.

    An out-of-range id is vetoed through the returned mask and clamped to 0 so
    every downstream gather stays in bounds.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        propose_fn: the rule's `propose(u, j, g, rng)` method.
        u_view: the unit view.
        g: the global state.
        num_proposals: how many proposals to draw (P).
        num_units: the number of unit slots, bounding valid ids.
        seed: the network seed keying each site's rng.
        step: the framework step counter (scalar int32).

    Returns:
        `(src, dst, score, in_range)`: int32 endpoint arrays (clamped), the
        float32 proposal scores, and the in-range mask, each of length P.
    """

    def propose_one(j: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        rng = _propose_rngs(seed, step, jnp.uint32(0), j)
        s_, d_, score_ = propose_fn(u_view, j, g, rng)
        return (
            jnp.asarray(s_, jnp.int32),
            jnp.asarray(d_, jnp.int32),
            jnp.asarray(score_, jnp.float32),
        )

    p_src, p_dst, p_score = jax.vmap(propose_one)(
        jnp.arange(num_proposals, dtype=jnp.int32)
    )
    return _clamp_proposals(p_src, p_dst, p_score, num_units)


def candidates_propose_per_unit[GS](
    propose_fn: Callable[..., Any],
    u_view: UnitView,
    g: GS,
    num_proposals: int,
    num_units: int,
    *,
    seed: int,
    step: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Per-unit proposals: units x P candidates, order index = i * P + j.

    Every unit slot proposes (the growth phase vetoes the proposals of a slot
    holding no live unit); the flat candidate position `i * P + j` is the
    deterministic total order's candidate index.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        propose_fn: the rule's `propose(u, i, j, g, rng)` method.
        u_view: the unit view.
        g: the global state.
        num_proposals: proposals per proposing unit (P).
        num_units: the number of unit slots.
        seed: the network seed keying each site's rng.
        step: the framework step counter (scalar int32).

    Returns:
        `(src, dst, score, in_range)` of length `num_units * P`, laid out
        unit-major so position equals the candidate index.
    """

    def propose_one(
        i: jax.Array, j: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        rng = _propose_rngs(seed, step, i.astype(jnp.uint32), j)
        s_, d_, score_ = propose_fn(u_view, UnitIdx(i), j, g, rng)
        return (
            jnp.asarray(s_, jnp.int32),
            jnp.asarray(d_, jnp.int32),
            jnp.asarray(score_, jnp.float32),
        )

    i_flat = jnp.repeat(jnp.arange(num_units, dtype=jnp.int32), num_proposals)
    j_flat = jnp.tile(jnp.arange(num_proposals, dtype=jnp.int32), num_units)
    p_src, p_dst, p_score = jax.vmap(propose_one)(i_flat, j_flat)
    return _clamp_proposals(p_src, p_dst, p_score, num_units)


def _gather_replicated(
    local: jax.Array, shard_axis: str | None, num_shards: int
) -> jax.Array:
    """Concatenate every shard's `local` along a new leading axis, replicated.

    An all-gather built from a psum of disjoint bands: each shard writes its
    own band of a zero buffer and the sum leaves every band filled on every
    device. Unlike `jax.lax.all_gather`, a psum is a collective shard_map
    recognises as replicating, so values derived from the result may flow into
    the step's replicated outputs (`overflow`, `grown`). Integer sums with a
    single non-zero term are exact.

    Args:
        local: this shard's int32 block.
        shard_axis: the Scheme-A shard axis name, or None when unsharded.
        num_shards: the Scheme-A shard count (1 when unsharded).

    Returns:
        A `(num_shards, *local.shape)` array, shard `r`'s block at index `r`.
    """
    if shard_axis is None:
        return local[None]
    my_index = jax.lax.axis_index(shard_axis)
    banded = jnp.zeros((num_shards, *local.shape), local.dtype).at[my_index].set(local)
    gathered: jax.Array = monoid.sum_.collective(banded, shard_axis)
    return gathered


def _global_conn_slots(
    local_caps: Sequence[int], num_shards: int
) -> Int32[Array, " slots"]:
    """The global arena slot of every gathered connection position.

    Gathered positions are shard-major: shard `r`'s local flat slots (its
    capacity band of each bucket, bucket-major) follow shard `r - 1`'s. Shard
    `r` holds positions `[r * cap / G, (r + 1) * cap / G)` of each bucket, so
    local slot `s` of bucket `b` is global slot `offset(b) + r * cap_b / G + s`
    in the single-device bucket-major arena.

    Args:
        local_caps: each bucket's per-shard capacity.
        num_shards: the Scheme-A shard count (1 when unsharded).

    Returns:
        The global slot of each gathered position, length `G * sum(local_caps)`.
    """
    local_total = sum(local_caps)
    starts = np.cumsum([0, *local_caps])
    pos = jnp.arange(num_shards * local_total, dtype=jnp.int32)
    shard = pos // jnp.int32(local_total)
    slot = pos % jnp.int32(local_total)
    bucket = jnp.searchsorted(jnp.asarray(starts[1:], jnp.int32), slot, side="right")
    start = jnp.asarray(starts[:-1], jnp.int32)[bucket]
    cap = jnp.asarray(local_caps, jnp.int32)[bucket]
    global_slot: jax.Array = start * jnp.int32(num_shards) + shard * cap + slot - start
    return global_slot


def candidates_propose_per_conn[GS](
    propose_fn: Callable[..., Any],
    u_view: UnitView,
    conns: Sequence[Columns],
    g: GS,
    num_proposals: int,
    num_units: int,
    *,
    seed: int,
    step: jax.Array,
    shard_axis: str | None = None,
    num_shards: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Per-connection proposals in rank order: index = r * P + j.

    The proposing connections are the live edges, ranked ascending by
    `(src, dst, occurrence)` -- occurrence counts a pair's parallel edges in
    ascending arena slot order (buckets ascending, slots ascending within a
    bucket). The flat candidate position `r * P + j` is then the total
    order's candidate index; dead slots rank after every live edge and their
    candidates are vetoed.

    Under Scheme-A each shard holds only its band of the arena, so rank and
    occurrence are computed over every shard's edges: the edge keys are
    gathered and ranked on every device by global arena slot. Each shard then
    proposes for its own connections, and the proposals are gathered and laid
    out in rank order, so the returned candidates are replicated and equal the
    single-device ones.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        propose_fn: the rule's `propose(u, c, cid, j, g, rng)` method; `cid`
            is the proposing edge's flat slot in `conns` (bucket-major; under
            Scheme-A, within this shard's band).
        u_view: the unit view.
        conns: the per-bucket connection columns (this shard's band).
        g: the global state.
        num_proposals: proposals per live connection (P).
        num_units: the number of unit slots, bounding valid ids.
        seed: the network seed keying each site's rng.
        step: the framework step counter (scalar int32).
        shard_axis: the Scheme-A shard axis name, or None when unsharded.
        num_shards: the Scheme-A shard count (1 when unsharded).

    Returns:
        `(src, dst, score, valid)` of length `total_slots * P` (every shard's
        slots), laid out rank-major; `valid` is false for dead proposers and
        out-of-range ids.
    """
    flat_cols = {name: jnp.concatenate([b[name] for b in conns]) for name in conns[0]}
    c_view = ConnView(flat_cols)
    c_src = flat_cols[FROM_ID.name].astype(jnp.int32)
    c_dst = flat_cols[TO_ID.name].astype(jnp.int32)
    dead = flat_cols[DEAD.name]
    local_total = c_src.shape[0]
    # Every shard's edge keys, shard-major; a gathered position's arena slot
    # orders a pair's parallel edges into occurrences.
    keys = _gather_replicated(
        jnp.stack([c_src, c_dst, dead.astype(jnp.int32)]), shard_axis, num_shards
    )
    g_src, g_dst, g_dead_i = jnp.moveaxis(keys, 1, 0).reshape(3, -1)
    g_dead = g_dead_i != jnp.int32(0)
    g_slot = _global_conn_slots([b[DEAD.name].shape[0] for b in conns], num_shards)
    total = g_src.shape[0]
    pos = jnp.arange(total, dtype=jnp.int32)
    # Rank live edges ascending by (src, dst, slot): within an equal pair,
    # slot order is occurrence order, so the sorted position is the
    # (src, dst, occurrence) rank. Dead slots sort last. `perm[r]` is the
    # gathered position of rank r.
    big = jnp.int32(num_units)  # > any live id; dead keys sort after live
    k_src = jnp.where(g_dead, big, g_src)
    k_dst = jnp.where(g_dead, big, g_dst)
    _, _, _, perm = jax.lax.sort((k_src, k_dst, g_slot, pos), num_keys=3)
    r_src = g_src[perm]
    r_dst = g_dst[perm]
    # occurrence = position within the run of equal (src, dst): the run start
    # is the last position whose key differs from its predecessor.
    new_run = jnp.concatenate(
        [
            jnp.ones((1,), dtype=bool),
            (r_src[1:] != r_src[:-1]) | (r_dst[1:] != r_dst[:-1]),
        ]
    )
    run_start = jax.lax.associative_scan(jnp.maximum, jnp.where(new_run, pos, 0))
    occ = jnp.zeros_like(pos).at[perm].set(pos - run_start)
    if shard_axis is not None:
        my_index = jax.lax.axis_index(shard_axis)
        occ = jax.lax.dynamic_slice_in_dim(occ, my_index * local_total, local_total)

    def propose_one(
        cid: jax.Array, j: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        key = rng_mod.conn_key(c_src[cid], c_dst[cid], occ[cid])
        rng = _propose_rngs(seed, step, key, j)
        s_, d_, score_ = propose_fn(u_view, c_view, ConnIdx(cid), j, g, rng)
        return (
            jnp.asarray(s_, jnp.int32),
            jnp.asarray(d_, jnp.int32),
            jnp.asarray(score_, jnp.float32),
        )

    cid_flat = jnp.repeat(jnp.arange(local_total, dtype=jnp.int32), num_proposals)
    j_flat = jnp.tile(jnp.arange(num_proposals, dtype=jnp.int32), local_total)
    p_src, p_dst, p_score = jax.vmap(propose_one)(cid_flat, j_flat)
    # Gather every shard's proposals (scores as their bit patterns, so the
    # gather is exact) and lay them out rank-major.
    local_props = jnp.stack(
        [p_src, p_dst, jax.lax.bitcast_convert_type(p_score, jnp.int32)]
    ).reshape(3, local_total, num_proposals)
    props = _gather_replicated(local_props, shard_axis, num_shards)
    by_rank = jnp.moveaxis(props, 1, 0).reshape(3, total, num_proposals)[:, perm]
    p_src, p_dst, p_bits = by_rank.reshape(3, total * num_proposals)
    p_score = jax.lax.bitcast_convert_type(p_bits, jnp.float32)
    src, dst, score, in_range = _clamp_proposals(p_src, p_dst, p_score, num_units)
    live_proposer = jnp.repeat(~g_dead[perm], num_proposals)
    return src, dst, score, in_range & live_proposer


def _clamp_proposals(
    p_src: jax.Array, p_dst: jax.Array, p_score: jax.Array, num_units: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Veto out-of-range proposal ids and clamp them for safe gathers.

    Args:
        p_src: proposed source ids.
        p_dst: proposed destination ids.
        p_score: proposal scores.
        num_units: the number of unit slots, bounding valid ids.

    Returns:
        `(src, dst, score, in_range)` with out-of-range ids clamped to 0.
    """
    in_range = (p_src >= 0) & (p_src < num_units) & (p_dst >= 0) & (p_dst < num_units)
    src = jnp.where(in_range, p_src, jnp.int32(0))
    dst = jnp.where(in_range, p_dst, jnp.int32(0))
    return src, dst, p_score, in_range


def apply_validity(
    flat_src: jax.Array,
    flat_dst: jax.Array,
    unit_level: jax.Array,
    bucket_idx: int,
    max_level_gap: int,
    is_pipeline: bool,
    direction: str = "any",
    allow_self_loops: bool = False,
) -> jax.Array:
    """The framework validity mask for one bucket's candidates.

    A candidate is valid when it sits in the level-gap window
    (`abs(level[dst] - level[src]) <= max_level_gap`), respects the rule's
    `direction` (`"any"` admits same-level and toward-shallower pairs;
    `"deeper"` requires `level[dst] > level[src]`; `"same_or_deeper"`
    requires `>=`), is not a self-loop unless `allow_self_loops`, and, in
    TOPOLOGICAL mode, sources from this bucket's own level. PIPELINE's
    single bucket accepts any source level.

    Args:
        flat_src: candidate source ids.
        flat_dst: candidate destination ids.
        unit_level: per-unit level column.
        bucket_idx: the destination bucket index.
        max_level_gap: the growth rule's level-gap window.
        is_pipeline: whether the net propagates in PIPELINE mode.
        direction: the rule's level-direction constraint.
        allow_self_loops: whether src == dst candidates are admitted.

    Returns:
        A boolean mask over the candidates.
    """
    src_level = unit_level[flat_src]
    dst_level = unit_level[flat_dst]
    window_ok = jnp.abs(dst_level - src_level) <= max_level_gap
    if not allow_self_loops:
        window_ok = window_ok & (flat_src != flat_dst)
    if direction == "deeper":
        window_ok = window_ok & (dst_level > src_level)
    elif direction == "same_or_deeper":
        window_ok = window_ok & (dst_level >= src_level)
    src_ok = (
        jnp.ones_like(src_level, dtype=jnp.bool_)
        if is_pipeline
        else src_level == bucket_idx
    )
    return window_ok & src_ok


def dedupe_live(
    bucket_conns: Columns,
    cand_src: jax.Array,
    cand_dst: jax.Array,
    num_units: int,
    shard_axis: str | None,
) -> jax.Array:
    """Candidates that are not already a live edge of this bucket.

    A sort of the live pairs plus a binary search per candidate,
    O((P + cap) * log cap) with no num_units**2 occupancy grid, so a
    shortlisted or proposal phase stays free of any num_units**2 term.

    Args:
        bucket_conns: the bucket's connection columns.
        cand_src: candidate source ids.
        cand_dst: candidate destination ids.
        num_units: the number of unit slots (pair-id base).
        shard_axis: the Scheme-A shard axis name, or None when unsharded.

    Returns:
        A boolean mask, True where the candidate duplicates no live edge.
    """
    not_duplicate = ~live_pair_member(
        bucket_conns[FROM_ID.name],
        bucket_conns[TO_ID.name],
        bucket_conns[DEAD.name],
        cand_src,
        cand_dst,
        num_units,
    )
    if shard_axis is None:
        return not_duplicate
    # Under Scheme-A the live edges are split across shards, so the
    # binary search above only sees THIS shard's slice. A candidate
    # already live on any other shard must count as a duplicate
    # everywhere -- otherwise shards would score a different candidate
    # set, top_k differently, and disagree on the global slot
    # assignment below. All-reduce the local duplicate mask (pmax ==
    # boolean OR) so valid/scores/top_k are identical on every shard.
    dup_any = monoid.max_.collective((~not_duplicate).astype(jnp.int32), shard_axis)
    nowhere_live: jax.Array = dup_any == jnp.int32(0)
    return nowhere_live


def dedupe_step(
    flat_scores: jax.Array, flat_src: jax.Array, flat_dst: jax.Array
) -> jax.Array:
    """Veto within-step repeats, keeping each pair's highest-scored copy.

    Proposals, unlike grid cells, can repeat within a step. The veto runs
    BEFORE selection, so repeats never take a bucket's k slots. The survivor
    is the pair's first copy in the total candidate order: the stable
    score-descending pass means a higher-scored copy always survives a
    lower-scored one, and equally-scored copies keep the earliest candidate
    index -- the same tiebreak `select` applies (src and dst are equal within
    a pair by definition).

    Args:
        flat_scores: candidate scores (vetoes already applied as -inf).
        flat_src: candidate source ids.
        flat_dst: candidate destination ids.

    Returns:
        The scores with every repeated pair's lower-scored copies at -inf.
    """
    by_score = jnp.argsort(-flat_scores, stable=True)
    repeat = (
        jnp.zeros_like(flat_scores, dtype=jnp.bool_)
        .at[by_score]
        .set(repeats_earlier(flat_src[by_score], flat_dst[by_score]))
    )
    return jnp.where(repeat, jnp.float32(-jnp.inf), flat_scores)
