"""The total order and selection of growth candidates, and their commit."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int32

from plastax._types import (
    DEAD,
    FROM_ID,
    TO_ID,
)
from plastax.state import (
    NetworkStatic,
)

if TYPE_CHECKING:
    pass

# Candidate count from which `total_order` sorts with stable one-key passes
# on a GPU backend (`radix_total_order`). XLA lowers a one-key sort there to a
# CUB radix sort, but sorts with several keys through its own merge network,
# whose kernel count grows as log^2 of the length. Below this count the merge
# network's single sort beats three radix launches.
RADIX_TOTAL_ORDER_MIN = 1 << 17
# The largest unit-id bound for which `radix_total_order` packs (src, dst)
# into one uint32 key: every id then fits in 16 bits.
PACKED_ID_BOUND = 1 << 16
# The most elements of the one-hot running count `select_per_segment` ranks a
# chunk of segments with (16 MB of int32).
_SEGMENT_RANK_ELEMENTS = 1 << 22


def _sort_key(flat_scores: jax.Array) -> Float[Array, " n"]:
    """The leading sort key: the negated score, NaN as +inf (sorted last)."""
    neg_score: Float[Array, " n"] = jnp.where(
        jnp.isnan(flat_scores), jnp.float32(jnp.inf), -flat_scores
    ).astype(jnp.float32)
    return neg_score


def comparison_total_order(
    flat_scores: jax.Array, flat_src: jax.Array, flat_dst: jax.Array
) -> Int32[Array, " n"]:
    """`total_order` as one comparison sort on four keys.

    One `lax.sort` on ``(-score, src, dst, candidate_index)``. Its comparator
    treats -0.0 and +0.0 as equal.

    Args:
        flat_scores: candidate scores.
        flat_src: candidate source ids, parallel to `flat_scores`.
        flat_dst: candidate destination ids, parallel to `flat_scores`.

    Returns:
        The candidate indices, in the total order.
    """
    cand_idx = jnp.arange(flat_scores.shape[0], dtype=jnp.int32)
    *_, perm = jax.lax.sort(
        (
            _sort_key(flat_scores),
            flat_src.astype(jnp.int32),
            flat_dst.astype(jnp.int32),
            cand_idx,
        ),
        num_keys=4,
    )
    return perm


def radix_total_order(
    flat_scores: jax.Array,
    flat_src: jax.Array,
    flat_dst: jax.Array,
    *,
    id_bound: int | None = None,
) -> Int32[Array, " n"]:
    """`total_order` as stable one-key sorts, least significant first.

    Sorts by destination, then by source, then by negated score, each pass
    stable, so equal keys keep the previous pass's order and the candidate
    index needs no pass of its own. When every id is known to lie in
    ``[0, id_bound)`` with `id_bound` at most `PACKED_ID_BOUND`, the
    destination and source passes merge into one on the uint32 key
    ``(src << 16) | dst``, which orders exactly as (src, dst) does; that
    saves one radix sort. The result is the permutation
    `comparison_total_order` returns. A radix sort orders -0.0 before +0.0,
    which the comparator treats as equal, so -0.0 is folded to +0.0 first;
    NaN becomes +inf in both.

    Args:
        flat_scores: candidate scores.
        flat_src: candidate source ids, parallel to `flat_scores`.
        flat_dst: candidate destination ids, parallel to `flat_scores`.
        id_bound: a static bound every source and destination id is below
            (the unit capacity), or None if unknown. Ids at or above it give
            an unspecified order.

    Returns:
        The candidate indices, in the total order.
    """
    neg_score = _sort_key(flat_scores)
    neg_score = jnp.where(neg_score == 0, jnp.float32(0), neg_score)
    cand_idx = jnp.arange(flat_scores.shape[0], dtype=jnp.int32)
    if id_bound is not None and id_bound <= PACKED_ID_BOUND:
        pair = (flat_src.astype(jnp.uint32) << jnp.uint32(16)) | flat_dst.astype(
            jnp.uint32
        )
        keys = [pair, neg_score]
    else:
        keys = [flat_dst.astype(jnp.int32), flat_src.astype(jnp.int32), neg_score]
    _, perm = jax.lax.sort_key_val(keys[0], cand_idx, is_stable=True)
    for key in keys[1:]:
        _, perm = jax.lax.sort_key_val(key[perm], perm, is_stable=True)
    return perm


def total_order(
    flat_scores: jax.Array,
    flat_src: jax.Array,
    flat_dst: jax.Array,
    *,
    id_bound: int | None = None,
) -> jax.Array:
    """The permutation sorting candidates into the total candidate order.

    The sort key is ``(-score, src, dst, candidate_index)`` ascending, where
    the candidate index is the candidate's flat position (the grid's
    ``src * n + dst``, a shortlist grid's row-major position, a proposal's
    draw index). Score ties therefore resolve to the lower source id, then the
    lower destination id, then the earlier candidate -- deterministically,
    identically on every backend, and identically in the C++ implementation.
    A NaN score sorts last, like the -inf veto it becomes at commit time
    (`isfinite` gates growability), rather than first as a raw descending
    float sort would place it; -0.0 and +0.0 tie.

    How it sorts is fixed at trace time and never changes the result: on a GPU
    backend with at least `RADIX_TOTAL_ORDER_MIN` candidates it takes stable
    radix passes (`radix_total_order`: two when `id_bound` is at most
    `PACKED_ID_BOUND`, else three), and otherwise one four-key comparison
    sort (`comparison_total_order`).

    Args:
        flat_scores: candidate scores.
        flat_src: candidate source ids, parallel to `flat_scores`.
        flat_dst: candidate destination ids, parallel to `flat_scores`.
        id_bound: a static bound every id is below (the unit capacity), or
            None if unknown.

    Returns:
        The candidate indices, in the total order.
    """
    if flat_scores.shape[0] >= RADIX_TOTAL_ORDER_MIN and jax.default_backend() == "gpu":
        return radix_total_order(flat_scores, flat_src, flat_dst, id_bound=id_bound)
    return comparison_total_order(flat_scores, flat_src, flat_dst)


def select(
    flat_scores: jax.Array,
    flat_src: jax.Array,
    flat_dst: jax.Array,
    k: int,
    *,
    id_bound: int | None = None,
) -> jax.Array:
    """Indices of the bucket's k selection winners, in selection order.

    Winners are the first k candidates of the total candidate order (see
    `total_order`).

    Args:
        flat_scores: the bucket's candidate scores.
        flat_src: candidate source ids, parallel to `flat_scores`.
        flat_dst: candidate destination ids, parallel to `flat_scores`.
        k: the static per-bucket budget.
        id_bound: a static bound every id is below (the unit capacity), or
            None if unknown.

    Returns:
        Indices of the k selected candidates, in the total order -- also
        when k equals the pool size: under overflow the claim consumes
        winners in this order, so an unsorted full pool would commit in
        candidate order instead.
    """
    perm = total_order(flat_scores, flat_src, flat_dst, id_bound=id_bound)
    top_idx: jax.Array = perm[:k]
    return top_idx


def select_per_segment(
    flat_scores: jax.Array,
    flat_src: jax.Array,
    flat_dst: jax.Array,
    segment: jax.Array,
    num_segments: int,
    k: int,
    *,
    id_bound: int | None = None,
) -> list[tuple[jax.Array, jax.Array]]:
    """Each segment's first k candidates in the total order, from one sort.

    The candidates are sorted once into the total candidate order (see
    `total_order`); segment s's winners are then its own members in that
    order, ranked by a running count of them. Restricted to one segment, this
    is exactly `select` over that segment's candidates. A candidate whose
    segment is outside ``[0, num_segments)`` belongs to none.

    Args:
        flat_scores: candidate scores.
        flat_src: candidate source ids, parallel to `flat_scores`.
        flat_dst: candidate destination ids, parallel to `flat_scores`.
        segment: each candidate's segment id.
        num_segments: the static segment count.
        k: the static per-segment budget.
        id_bound: a static bound every id is below (the unit capacity), or
            None if unknown.

    Returns:
        Per segment, the `(k,)` indices of its winners in the total order, and
        a `(k,)` mask that is False past the segment's member count (those
        indices are placeholders).
    """
    perm = total_order(flat_scores, flat_src, flat_dst, id_bound=id_bound)
    sorted_segment = segment[perm].astype(jnp.int32)
    n = perm.shape[0]
    # Every segment of a chunk is ranked by one running count over a
    # (candidates x segments) one-hot, so a chunk is one pass, not one per
    # segment. The chunk width bounds that count's size: on a long list one
    # pass per segment moves the same bytes, and the launches it saves no
    # longer matter.
    width = max(1, min(num_segments, _SEGMENT_RANK_ELEMENTS // max(n, 1)))
    winners: list[tuple[jax.Array, jax.Array]] = []
    for lo in range(0, num_segments, width):
        hi = min(lo + width, num_segments)
        if hi - lo == 1:
            member = sorted_segment == jnp.int32(lo)
            running = jnp.cumsum(member.astype(jnp.int32))[:, None]
            rank = running[:, 0] - 1
            slot = jnp.where(member & (rank < k), rank, jnp.int32(k))
        else:
            local = sorted_segment - jnp.int32(lo)
            member = (local >= 0) & (local < hi - lo)
            lanes = jnp.arange(hi - lo, dtype=jnp.int32)
            running = jnp.cumsum(
                (local[:, None] == lanes[None, :]).astype(jnp.int32), axis=0
            )
            safe = jnp.where(member, local, jnp.int32(0))
            rank = jnp.take_along_axis(running, safe[:, None], axis=1)[:, 0] - 1
            slot = jnp.where(
                member & (rank < k), safe * jnp.int32(k) + rank, (hi - lo) * k
            )
        top = jnp.zeros(((hi - lo) * k,), jnp.int32).at[slot].set(perm, mode="drop")
        count = running[-1] if n else jnp.zeros((hi - lo,), jnp.int32)
        filled = jnp.arange(k, dtype=jnp.int32)[None, :] < count[:, None]
        top = top.reshape(hi - lo, k)
        winners.extend((top[s], filled[s]) for s in range(hi - lo))
    return winners


def select_level_major(
    flat_scores: jax.Array,
    flat_src: jax.Array,
    flat_dst: jax.Array,
    level: jax.Array,
    k: int,
    num_levels: int,
    *,
    id_bound: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Each source level's first k candidates, listed level-major, in one list.

    The single-list counterpart of `select_per_segment` for a level count too
    large to give every level its own `(k,)` winner array (PIPELINE levels
    run up to `num_units`): the candidates are sorted into the total order
    (see `total_order`), then stably by source level, and the first k of each
    level's run win. The winners are returned levels ascending, the total
    order within a level.

    Args:
        flat_scores: candidate scores.
        flat_src: candidate source ids, parallel to `flat_scores`.
        flat_dst: candidate destination ids, parallel to `flat_scores`.
        level: each candidate's source level, in ``[0, num_levels)``.
        k: the static per-level budget.
        num_levels: a static bound on the level count.
        id_bound: a static bound every id is below (the unit capacity), or
            None if unknown.

    Returns:
        The `(K,)` winner indices, K = min(candidates, k * num_levels), and a
        `(K,)` mask that is False past the winner count (those indices are
        placeholders).
    """
    n = flat_scores.shape[0]
    width = min(n, k * num_levels)
    perm = total_order(flat_scores, flat_src, flat_dst, id_bound=id_bound)
    by_level = jnp.argsort(level[perm].astype(jnp.int32), stable=True)
    sorted_level = level[perm][by_level].astype(jnp.int32)
    first = jnp.searchsorted(sorted_level, sorted_level, side="left").astype(jnp.int32)
    wins = jnp.arange(n, dtype=jnp.int32) - first < jnp.int32(k)
    # Winners first, still level-major: a stable sort on the losing bit.
    keep = jnp.argsort(~wins, stable=True)[:width]
    return perm[by_level][keep], wins[keep]


def level_major(
    top_idx: jax.Array, filled: jax.Array, level: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Reorder a winner list levels ascending, keeping its order within a level.

    Args:
        top_idx: winner indices, in the total order.
        filled: which entries of `top_idx` hold a winner.
        level: each winner's source level, parallel to `top_idx`.

    Returns:
        `top_idx` and `filled`, placeholders last.
    """
    key = jnp.where(filled, level.astype(jnp.int32), np.iinfo(np.int32).max)
    order = jnp.argsort(key, stable=True)
    return top_idx[order], filled[order]


def commit_values(
    static: NetworkStatic,
    init_one: Callable[[jax.Array, jax.Array], dict[str, jax.Array]],
    src: Int32[Array, " k"],
    dst: Int32[Array, " k"],
) -> dict[str, jax.Array]:
    """The values a growth step writes for its selected candidates.

    Args:
        static: static network configuration, naming the connection columns.
        init_one: the rule's `init` for one pair, returning what it writes by
            column name.
        src: each candidate's source.
        dst: each candidate's destination.

    Returns:
        Every connection column's `(k,)` values but `DEAD`, which a claim
        always clears: the two ends, what `init` writes, and the default of
        every field it does not, each in the column's dtype.
    """
    batched_init = jax.vmap(init_one)(src, dst)
    values: dict[str, jax.Array] = {}
    for spec in static.conn_fields:
        if spec.name == FROM_ID.name:
            values[spec.name] = src.astype(spec.dtype)
        elif spec.name == TO_ID.name:
            values[spec.name] = dst.astype(spec.dtype)
        elif spec.name == DEAD.name:
            continue  # a claim always clears DEAD
        elif spec.name in batched_init:
            values[spec.name] = batched_init[spec.name].astype(spec.dtype)
        else:
            # Not touched by the rule's init: reset to the field default
            # rather than inheriting whatever a previous tenant (a conn
            # tombstoned by this same step's prune_conn pass, or the
            # builder's initial padding) left behind.
            values[spec.name] = jnp.full(
                src.shape, np.asarray(spec.default), dtype=spec.dtype
            )
    return values
