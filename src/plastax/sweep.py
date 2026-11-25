"""Edge-sweep core: gather -> vmapped map -> segment reduce -> apply.

One bucket at a time; the topological level loop and the pipeline flat
sweep are both compositions of this. Dead slots use the null-slot trick:
destination index replaced by num_units, dropped by scatter mode
FILL_OR_DROP.

`build_forward_sweep` was originally a single monolithic accumulate-then-
apply pass, correct only for a one-bucket sweep (pipeline). The
topological level walk needs the accumulator to persist across several
buckets before a unit's own level is reached (a level-l unit's incoming
edges may sit in any bucket < l, not just l-1 -- e.g. a skip connection),
so the sweep is split into two composable primitives: `*_accumulate`
(gather + map + segment_reduce, combined into a carried-in accumulator via
`Monoid.combine_pairwise`) and `*_apply` (vmapped apply, masked merge +
accumulator reset per finalized unit). `build_forward_sweep`/
`build_backward_sweep` keep their original signatures and behaviour as
one-shot compositions of these two primitives (identity accumulator in,
finalize every live unit); phases.py's topological walk composes them
directly across the bucket loop instead.

`_build_conn_update` and `build_incoming_conn_update`/
`build_outgoing_conn_update` are a pair of primitives for connection
updates, mirroring `_accumulate_into` + `build_forward_accumulate`/
`build_backward_accumulate`'s private-core-plus-two-directional-wrappers
shape. Unlike the forward/backward accumulate, a connection write targets
only the writing edge's own row (never an aggregation across edges into a
shared unit-indexed accumulator), so there is no segment_reduce and no
out-of-bounds null-slot scatter to perform; the dead-conn "drop" is a
plain masked keep-old-if-dead merge over the bucket's own columns, the
degenerate case of the same discipline (`_apply_masked`'s
`jnp.where(mask, written, old)` shape, applied to conn columns instead of
unit columns).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool

from plastax._types import DEAD, FROM_ID, TO_ID, ConnIdx, FieldSpec, UnitIdx
from plastax.monoid import Monoid, MonoidTree
from plastax.policies import (
    BackwardConnPolicy,
    BackwardUnitPolicy,
    ForwardConnPolicy,
    ForwardUnitPolicy,
)
from plastax.state import Columns, Span, cut, live_unit_mask, put
from plastax.views import ConnView, ConnWrite, UnitView, UnitWrite

# Module-scoped (not PEP 695) so it stays free inside the type aliases below;
# the builders each shadow it with their own PEP 695 [GS] locally.
GS = TypeVar("GS")

# (units, bucket_conns, globals, spans=None, in_scope=None) -> updated units.
# `spans` are the runs of slots that send, None for the whole bucket; `in_scope`
# masks the units that are written, None for all. Written with `...` because
# the last two arguments are optional.
BucketSweep = Callable[..., Columns]
# (units, bucket_conns, acc, globals, spans=None) -> acc combined with the
# edges of this bucket's spans; None for the whole bucket.
AccumulateFn = Callable[..., Any]
type FinalizeMask = Bool[Array, " num_units"]
# (units, acc, globals, finalize_mask) -> (updated units, acc with finalized
# units reset to identity)
ApplyFn = Callable[[Columns, Any, GS, FinalizeMask], tuple[Columns, Any]]
# (u, first_id, second_id, c, cid, globals) -> that edge's conn field writes
ConnUpdateFn = Callable[[UnitView, UnitIdx, UnitIdx, ConnView, ConnIdx, GS], ConnWrite]
# (units, bucket_conns, globals, spans=None) -> that bucket's conns, with the
# live rows of the spans updated; None for every row. Written with `...`
# because the last argument is optional.
ConnUpdateSweep = Callable[..., Columns]


def unit_id_mask(ids: tuple[int, ...], num_units: int) -> Bool[Array, " num_units"]:
    """Build a boolean mask over units selecting the given static id tuple.

    Uses a scatter rather than a shape-changing gather. Shared by
    forward's input-skip and topological backward's input-skip, both of
    which need to bound their apply loop by a set of unit ids; this
    generalizes the assumption that such units form a `[0, n)` prefix to
    an arbitrary id tuple.

    Args:
        ids: Static tuple of unit ids to mark True.
        num_units: Total number of units; the mask's length.

    Returns:
        Boolean mask of shape (num_units,), True at the given ids.
    """
    return (
        jnp.zeros((num_units,), dtype=jnp.bool_)
        .at[jnp.asarray(ids, dtype=jnp.int32)]
        .set(True)
    )


def identity_accumulator(combine: MonoidTree, num_units: int) -> Any:
    """Build a per-unit accumulator tree filled with each leaf's identity.

    Matches `combine`'s structure; serves as the carried-in starting value
    for a bucket-sweep accumulation. Leaves are float32 (matches
    `materialize_acc_columns`; accumulator leaves are always float).

    Args:
        combine: Monoid or MonoidTree describing the accumulator's
            structure and each leaf's identity/dtype behavior.
        num_units: Number of units; each leaf has shape (num_units,).

    Returns:
        A pytree matching `combine`'s structure, each leaf an (num_units,)
        array filled with that leaf's identity value.
    """
    return jax.tree_util.tree_map(
        lambda m: jnp.full((num_units,), m.identity_for(jnp.float32)), combine
    )


def silences_dead_by_value() -> bool:
    """Whether a dead connection is silenced by its value or by its index.

    Both give the same sums. Which is faster depends on what the step is
    compiled for (`benchmarks/results/policy_count.md`):

    - On the CPU nothing fuses into a scatter. Redirecting the index is an
      operation of its own; replacing the value joins the fusion that computes
      it. By value: one operation fewer per bucket and pass.
    - On a GPU the index select is fused into the scatter either way, and a
      write that is out of range is dropped for free, while an identity is a
      real write to the slot's stale target. A slot that never held a
      connection has target 0, so every such write lands on one unit and the
      scatter serializes on it: ten times slower with 1.5M dead slots in a
      bucket. By index.

    Returns:
        True when the step is compiled for the CPU.
    """
    return jax.default_backend() == "cpu"


def _accumulate_into[GS](
    map_fn: Callable[[UnitView, UnitIdx, UnitIdx, ConnView, ConnIdx, GS], Any],
    combine: MonoidTree,
    *,
    num_units: int,
    indices_are_sorted: bool,
    target_col: FieldSpec[Any],
    other_col: FieldSpec[Any],
    shard_axis: str | None = None,
) -> AccumulateFn:
    """Fold one bucket's live edges into a carried-in per-unit accumulator.

    Shared by forward (target=TO_ID, other=FROM_ID) and backward
    (target=FROM_ID, other=TO_ID, direction reversed). Gathers, vmaps
    `map_fn` over this bucket's live edges, segment-reduces the results
    into `target_col`, then folds that into the carried-in `acc` via
    `Monoid.combine_pairwise` so contributions from earlier buckets
    survive (the level-walk correctness requirement: a unit's accumulator
    is not read by Apply until every bucket that can write to it has run).

    `map_fn`'s first unit-id argument is always the accumulator target,
    matching each pass direction's own calling convention.

    When `shard_axis` is set (Scheme-A sharding), the connection arena is
    sharded across that mesh axis, so each shard's `segment_reduce` sees
    only its own edges; the per-shard partial is all-reduced with the
    monoid's collective before it is folded into the carried accumulator,
    making the result identical to the single-device reduction.

    The returned function takes `spans`, the runs of slots whose edges send,
    or None for the whole bucket. `map_fn` is called for the slots of the spans
    only, with each connection's slot in the bucket as its `cid` and a view of
    the whole bucket; each span is one segment reduction folded into `acc`.
    """

    def accumulate(
        units: Columns,
        bucket_conns: Columns,
        acc: Any,
        g: GS,
        spans: tuple[Span, ...] | None = None,
    ) -> Any:
        u_view = UnitView(units)
        c_view = ConnView(bucket_conns)
        target_id = bucket_conns[target_col.name]
        other_id = bucket_conns[other_col.name]
        dead = bucket_conns[DEAD.name]

        def per_edge(target: jax.Array, other: jax.Array, cid: jax.Array) -> Any:
            return map_fn(
                u_view, UnitIdx(target), UnitIdx(other), c_view, ConnIdx(cid), g
            )

        by_value = silences_dead_by_value()
        for span in ((0, target_id.shape[0]),) if spans is None else spans:
            targets = cut(target_id, span)
            per_edge_acc = jax.vmap(per_edge)(
                targets, cut(other_id, span), jnp.arange(*span)
            )

            # A dead conn changes nothing, with no shape-changing masked
            # gather, in one of two forms (see `silences_dead_by_value`):
            # its value is replaced by the monoid's identity, or its target
            # is pushed one past the end and segment_reduce drops it (the
            # null-slot trick).
            dead_span = cut(dead, span)

            def combine_leaf(
                monoid: Monoid[Any],
                prev: jax.Array,
                data: jax.Array,
                targets: jax.Array = targets,
                dead_span: jax.Array = dead_span,
            ) -> jax.Array:
                if by_value and jnp.issubdtype(data.dtype, jnp.floating):
                    silent = dead_span.reshape(dead_span.shape + (1,) * (data.ndim - 1))
                    data = jnp.where(silent, monoid.identity_for(data.dtype), data)
                    into = targets
                else:
                    # An integer or boolean value has no infinity to be the
                    # identity of a max or a min, so here the index is moved:
                    # a dead conn's target is pushed one past the end and
                    # segment_reduce drops it.
                    into = jnp.where(dead_span, num_units, targets)
                bucket_reduced = monoid.segment_reduce(
                    data,
                    into,
                    num_units,
                    indices_are_sorted=indices_are_sorted,
                )
                if shard_axis is not None:
                    bucket_reduced = monoid.collective(bucket_reduced, shard_axis)
                return monoid.combine_pairwise(prev, bucket_reduced)

            # combine (Monoid leaves), acc, and per_edge_acc (Array leaves)
            # share tree structure by the forward and backward unit policies'
            # contract, so tree_map zips them leaf-by-leaf; a bare
            # (non-container) Monoid is itself the sole leaf, so this also
            # covers the common scalar-Acc case.
            acc = jax.tree_util.tree_map(combine_leaf, combine, acc, per_edge_acc)
        return acc

    return accumulate


def _apply_masked[GS](
    apply_fn: Callable[[UnitView, UnitIdx, GS, Any], UnitWrite],
    combine: MonoidTree,
    *,
    num_units: int,
    reset: bool = True,
) -> ApplyFn[GS]:
    """Merge a masked, vmapped apply pass into units and reset finalized acc.

    Shared by forward and backward: apply is computed uniformly for every
    unit under vmap (static shapes, no dynamic-size gather over a unit
    subset); `mask` selects which units are finalized -- written into
    `units` and reset to identity in `acc` -- this call. Units outside the
    mask keep their previous `units` value and carry their in-progress
    `acc` to a later call, which is exactly what lets the accumulator
    persist across topological buckets.

    A slot holding no live unit (see `state.live_unit_mask`) is never
    finalized: its columns keep their values and its accumulator is left
    alone.

    With `reset` off the accumulator is returned as it was. That gives the same
    units whenever no unit is finalized twice between two fresh accumulators
    and the accumulator is discarded afterwards: the only reader of a unit's
    accumulator is its own apply, whose result is kept only where the mask is
    set, so the value left behind for a finalized unit is never used again.
    The caller answers for those two conditions.
    """

    def apply(units: Columns, acc: Any, g: GS, mask: jax.Array) -> tuple[Columns, Any]:
        live = live_unit_mask(units)
        if live is not None:
            mask = mask & live
        u_view = UnitView(units)
        unit_ids = jnp.arange(num_units)

        def per_unit_apply(i: jax.Array, acc_i: Any) -> dict[str, jax.Array]:
            # UnitWrite is not pytree-registered; unwrap .fields to a plain
            # dict before returning, so vmap never has to batch the wrapper
            # object itself, only its array-valued contents.
            write = apply_fn(u_view, UnitIdx(i), g, acc_i)
            return dict(write.fields)

        batched_writes = jax.vmap(per_unit_apply)(unit_ids, acc)

        new_units: Columns = dict(units)
        for name, written in batched_writes.items():
            new_units[name] = jnp.where(mask, written, units[name])

        if not reset:
            return new_units, acc

        def reset_leaf(monoid: Monoid[Any], leaf: jax.Array) -> jax.Array:
            return jnp.where(mask, monoid.identity_for(leaf.dtype), leaf)

        new_acc = jax.tree_util.tree_map(reset_leaf, combine, acc)
        return new_units, new_acc

    return apply


def build_forward_accumulate[GS](
    fc: ForwardConnPolicy[object, GS],
    fu: ForwardUnitPolicy[object, GS],
    *,
    num_units: int,
    indices_are_sorted: bool,
    shard_axis: str | None = None,
) -> AccumulateFn:
    """Build an accumulate step folding one bucket into a TO_ID accumulator.

    Type Args:
        GS: Global-state type threaded through the pass.

    Args:
        fc: The connection half of the forward pass, defining the map.
        fu: The unit half, defining the accumulator monoid.
        num_units: Total number of units.
        indices_are_sorted: Whether TO_ID is sorted within the bucket, to
            speed up segment_reduce.
        shard_axis: Mesh axis to all-reduce the per-shard partial over
            under Scheme-A sharding, or None for a single device.

    Returns:
        Accumulate function combining one bucket's edges into a persisted
        per-unit accumulator indexed by destination unit.
    """
    return _accumulate_into(
        fc.map,
        fu.combine,
        num_units=num_units,
        indices_are_sorted=indices_are_sorted,
        target_col=TO_ID,
        other_col=FROM_ID,
        shard_axis=shard_axis,
    )


def build_forward_apply[GS](
    fu: ForwardUnitPolicy[object, GS],
    *,
    num_units: int,
    reset: bool = True,
) -> ApplyFn[GS]:
    """Build a vmapped apply step over destination units.

    Type Args:
        GS: Global-state type threaded through the pass.

    Args:
        fu: The unit half of the forward pass, defining the apply function
            and the accumulator monoid.
        num_units: Total number of units.
        reset: Whether a finalized unit's accumulator is reset to identity.
            Off, it is left as it was, which is sound only under the
            conditions `_apply_masked` states.

    Returns:
        Apply function merging finalized units' writes and, with `reset`,
        resetting their accumulator to identity.
    """
    return _apply_masked(fu.apply, fu.combine, num_units=num_units, reset=reset)


def build_forward_sweep[GS](
    fc: ForwardConnPolicy[object, GS],
    fu: ForwardUnitPolicy[object, GS],
    *,
    num_units: int,
    indices_are_sorted: bool,
    input_ids: tuple[int, ...],
    shard_axis: str | None = None,
) -> BucketSweep:
    """Build a one-shot forward sweep over a single bucket.

    Identity accumulator in, every non-input unit finalized -- pipeline
    semantics, no level structure, one hop per call. The topological level
    walk instead composes `build_forward_accumulate` and
    `build_forward_apply` directly across the bucket loop so the
    accumulator can persist across buckets; this function is their
    one-bucket-and-done composition.

    Input units are skipped on apply: only non-input units are finalized,
    leaving input units' activation exactly as the step's input-scatter
    wrote it. Input units are an arbitrary id tuple, not necessarily a
    `[0, n)` prefix, so the skip is a static boolean mask rather than a
    slice offset.

    Type Args:
        GS: Global-state type threaded through the pass.

    Args:
        fc: The connection half of the forward pass, defining the map.
        fu: The unit half, defining apply and the accumulator monoid.
        num_units: Total number of units.
        indices_are_sorted: Whether TO_ID is sorted within the bucket, to
            speed up segment_reduce.
        input_ids: Static tuple of input unit ids, skipped on apply.
        shard_axis: Mesh axis to all-reduce the per-shard partial over
            under Scheme-A sharding, or None for a single device.

    Returns:
        Sweep function computing one bucket's forward update.
    """
    accumulate = build_forward_accumulate(
        fc,
        fu,
        num_units=num_units,
        indices_are_sorted=indices_are_sorted,
        shard_axis=shard_axis,
    )
    apply = build_forward_apply(fu, num_units=num_units)
    is_input = unit_id_mask(input_ids, num_units)

    def sweep(
        units: Columns,
        bucket_conns: Columns,
        g: GS,
        spans: tuple[Span, ...] | None = None,
        in_scope: jax.Array | None = None,
    ) -> Columns:
        acc = identity_accumulator(fu.combine, num_units)
        acc = accumulate(units, bucket_conns, acc, g, spans)
        finalize = ~is_input if in_scope is None else ~is_input & in_scope
        new_units, _ = apply(units, acc, g, finalize)
        return new_units

    return sweep


def build_backward_accumulate[GS](
    bc: BackwardConnPolicy[object, GS],
    bu: BackwardUnitPolicy[object, GS],
    *,
    num_units: int,
    indices_are_sorted: bool,
    shard_axis: str | None = None,
) -> AccumulateFn:
    """Build an accumulate step folding one bucket into a FROM_ID accumulator.

    Direction reversal versus forward: the accumulator target is the
    edge's source, not its destination -- accumulates into the source
    unit.

    Type Args:
        GS: Global-state type threaded through the pass.

    Args:
        bc: The connection half of the backward pass, defining the map.
        bu: The unit half, defining the accumulator monoid.
        num_units: Total number of units.
        indices_are_sorted: Whether FROM_ID is sorted within the bucket,
            to speed up segment_reduce.
        shard_axis: Mesh axis to all-reduce the per-shard partial over
            under Scheme-A sharding, or None for a single device.

    Returns:
        Accumulate function combining one bucket's edges into a persisted
        per-unit accumulator indexed by source unit.
    """
    return _accumulate_into(
        bc.map,
        bu.combine,
        num_units=num_units,
        indices_are_sorted=indices_are_sorted,
        target_col=FROM_ID,
        other_col=TO_ID,
        shard_axis=shard_axis,
    )


def build_backward_apply[GS](
    bu: BackwardUnitPolicy[object, GS],
    *,
    num_units: int,
    reset: bool = True,
) -> ApplyFn[GS]:
    """Build a vmapped apply step over source units.

    Type Args:
        GS: Global-state type threaded through the pass.

    Args:
        bu: The unit half of the backward pass, defining the apply function
            and the accumulator monoid.
        num_units: Total number of units.
        reset: Whether a finalized unit's accumulator is reset to identity.
            Off, it is left as it was, which is sound only under the
            conditions `_apply_masked` states.

    Returns:
        Apply function merging finalized units' writes and, with `reset`,
        resetting their accumulator to identity.
    """
    return _apply_masked(bu.apply, bu.combine, num_units=num_units, reset=reset)


def build_backward_sweep[GS](
    bc: BackwardConnPolicy[object, GS],
    bu: BackwardUnitPolicy[object, GS],
    *,
    num_units: int,
    indices_are_sorted: bool,
    shard_axis: str | None = None,
) -> BucketSweep:
    """Build a one-shot backward sweep over a single bucket.

    Accumulates into FROM_ID sources; apply runs on sources, one bucket
    and done -- the pipeline shape of the backward sweep, mirroring
    `build_forward_sweep`. Takes no `input_ids` parameter: pipeline-mode
    backward applies to every unit, inputs included, so this sweep needs
    no skip mask. The topological level walk does skip input units on
    apply (same bound as forward) by composing `build_backward_accumulate`
    and `build_backward_apply` directly with its own mask, same split
    rationale as the forward sweep.

    Type Args:
        GS: Global-state type threaded through the pass.

    Args:
        bc: The connection half of the backward pass, defining the map.
        bu: The unit half, defining apply and the accumulator monoid.
        num_units: Total number of units.
        indices_are_sorted: Whether FROM_ID is sorted within the bucket,
            to speed up segment_reduce.
        shard_axis: Mesh axis to all-reduce the per-shard partial over
            under Scheme-A sharding, or None for a single device.

    Returns:
        Sweep function computing one bucket's backward update.
    """
    accumulate = build_backward_accumulate(
        bc,
        bu,
        num_units=num_units,
        indices_are_sorted=indices_are_sorted,
        shard_axis=shard_axis,
    )
    apply = build_backward_apply(bu, num_units=num_units)

    def sweep(
        units: Columns,
        bucket_conns: Columns,
        g: GS,
        spans: tuple[Span, ...] | None = None,
        in_scope: jax.Array | None = None,
    ) -> Columns:
        acc = identity_accumulator(bu.combine, num_units)
        acc = accumulate(units, bucket_conns, acc, g, spans)
        finalize = jnp.ones((num_units,), dtype=jnp.bool_)
        if in_scope is not None:
            finalize = in_scope
        new_units, _ = apply(units, acc, g, finalize)
        return new_units

    return sweep


def materialize_acc_columns(combine: MonoidTree, num_units: int) -> Columns:
    """Build one accumulator column per monoid leaf, initialized to identity.

    Reset in the sweep epilogue. `combine` is walked like any pytree (a
    bare Monoid is itself an atomic leaf since Monoid is an unregistered
    dataclass, matching the tree_map zip in `_accumulate_into`); leaves
    are named by their key path so a struct accumulator gets one
    distinctly-named column per field, and the common bare-Monoid case
    collapses to a single "acc" column.

    Args:
        combine: Monoid or MonoidTree describing the accumulator's
            structure and each leaf's identity/dtype behavior.
        num_units: Number of units; each column has shape (num_units,).

    Returns:
        Mapping from column name to an (num_units,) array of that leaf's
        identity value.

    Raises:
        ValueError: If two leaves in `combine` produce the same key path.
    """
    leaves_with_paths, _ = jax.tree_util.tree_flatten_with_path(combine)
    columns: Columns = {}
    for path, monoid in leaves_with_paths:
        key = jax.tree_util.keystr(path) or "acc"
        if key in columns:
            raise ValueError(
                f"materialize_acc_columns: MonoidTree paths collide at {key!r}"
            )
        columns[key] = jnp.full(
            (num_units,), monoid.identity_for(jnp.float32), dtype=jnp.float32
        )
    return columns


def _build_conn_update[GS](
    update_fn: ConnUpdateFn[GS],
    *,
    first_col: FieldSpec[Any],
    second_col: FieldSpec[Any],
) -> ConnUpdateSweep:
    """Run one vmapped conn-update pass over a bucket's live edges.

    Shared by the incoming direction (first_col=TO_ID, second_col=FROM_ID)
    and the outgoing direction (first_col=FROM_ID, second_col=TO_ID):
    every conn in the bucket gets one vmapped `update_fn` call, live rows
    merged back into this bucket's own columns. `update_fn`'s first
    unit-id argument matches each direction's own calling convention.

    No segment_reduce: a connection write targets only the writing edge's
    own row (never a cross-edge aggregation into a unit-indexed
    accumulator, unlike `_accumulate_into`), so a dead conn's write is
    dropped by a plain keep-old merge rather than an out-of-bounds
    null-slot scatter -- the degenerate case of the same discipline.

    The returned sweep takes `spans`, the runs of slots it is to update, or
    None for the whole bucket. `update_fn` is called for the slots of the spans
    only, with each connection's slot in the bucket as its `cid` and a view of
    the whole bucket, so a policy is given the same index whether or not its
    phase covers the bucket.
    """

    def update_bucket(
        units: Columns,
        bucket_conns: Columns,
        g: GS,
        spans: tuple[Span, ...] | None = None,
    ) -> Columns:
        u_view = UnitView(units)
        c_view = ConnView(bucket_conns)
        first_id = bucket_conns[first_col.name]
        second_id = bucket_conns[second_col.name]
        dead = bucket_conns[DEAD.name]

        def per_edge(
            first: jax.Array, second: jax.Array, cid: jax.Array
        ) -> dict[str, jax.Array]:
            write = update_fn(
                u_view, UnitIdx(first), UnitIdx(second), c_view, ConnIdx(cid), g
            )
            return dict(write.fields)

        new_conns: Columns = dict(bucket_conns)
        for span in ((0, first_id.shape[0]),) if spans is None else spans:
            batched_writes = jax.vmap(per_edge)(
                cut(first_id, span), cut(second_id, span), jnp.arange(*span)
            )
            for name, written in batched_writes.items():
                kept = jnp.where(cut(dead, span), cut(new_conns[name], span), written)
                new_conns[name] = put(new_conns[name], span, kept)
        return new_conns

    return update_bucket


def build_incoming_conn_update[GS](
    update_fn: ConnUpdateFn[GS],
) -> ConnUpdateSweep:
    """Build one bucket's incoming connection-update pass.

    Type Args:
        GS: Global-state type threaded through the update function.

    Args:
        update_fn: Function computing one edge's connection field writes,
            called with the destination unit id first, source id second.

    Returns:
        Sweep function updating one bucket's live connection rows.
    """
    return _build_conn_update(update_fn, first_col=TO_ID, second_col=FROM_ID)


def build_outgoing_conn_update[GS](
    update_fn: ConnUpdateFn[GS],
) -> ConnUpdateSweep:
    """Build one bucket's outgoing connection-update pass.

    Type Args:
        GS: Global-state type threaded through the update function.

    Args:
        update_fn: Function computing one edge's connection field writes,
            called with the source unit id first, destination id second.

    Returns:
        Sweep function updating one bucket's live connection rows.
    """
    return _build_conn_update(update_fn, first_col=FROM_ID, second_col=TO_ID)
