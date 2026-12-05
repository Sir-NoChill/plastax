"""The connection update on rows: contributions, totals over uses, steps."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, Int32

from plastax import monoid
from plastax._types import (
    DEAD,
    FROM_ID,
    TO_ID,
    WEIGHT_INDEX,
    ConnIdx,
    UnitIdx,
    _refuse,
)
from plastax.network import Network
from plastax.state import (
    Columns,
    NetworkState,
    NetworkStatic,
    Span,
    cut,
    put,
)
from plastax.sweep import (
    identity_accumulator,
    reduce_over_uses,
)
from plastax.views import ConnView, UnitView

if TYPE_CHECKING:
    pass
from plastax.phases._scopes import bucket_spans, phase_scopes
from plastax.phases.dense._passes import batched_update_dense_of


def build_batched_update_conn[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Callable[[NetworkState[GS], Columns], NetworkState[GS]]:
    """One connection update per step from a batch of unit states.

    A network may have several connection updates, each on its own layers
    (`phase_scopes`). Each is reduced over the batch in the form it declares
    (see `_batched_update_conn_of`) and writes only its own runs of slots, so
    they are applied one after another and the order does not matter.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class.
        static: static network configuration giving the unit columns.

    Returns:
        `(state, batched_units) -> state` with updated connections.
    """
    scopes = phase_scopes(net, static)
    updates = [
        _batched_update_conn_of(net, static, scope) for scope in scopes.update_conn
    ]
    # A dense block is no bucket's: its update is its own, on its own arrays.
    updates += [
        batched_update_dense_of(static, update) for update in scopes.update_dense
    ]
    assert updates  # only built when some connection has an update

    def update_all(state: NetworkState[GS], units_b: Columns) -> NetworkState[GS]:
        for update in updates:
            state = update(state, units_b)
        return state

    return update_all


def _batched_update_conn_of[GS](
    net: type[Network[GS]], static: NetworkStatic, scope: Any
) -> Callable[[NetworkState[GS], Columns], NetworkState[GS]]:
    """One policy's connection update from a batch of unit states.

    `contribution` is evaluated per connection for every sample and reduced
    over each weight's uses within the sample (`reduce_over_uses`). The totals
    are averaged over the batch, and `step` is called once per weight with the
    average: for a gradient rule, one step on the gradient of the batch-mean
    loss. `step` reads no units, so no batch-reduced unit state is needed.

    The batch is accumulated in a loop, so memory stays O(capacity) rather
    than O(batch * capacity).

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class.
        static: static network configuration giving the unit columns.
        scope: the update and the runs of slots it applies to (a `ConnScope`).

    Returns:
        `(state, batched_units) -> state` with that policy's connections
        updated.
    """
    del net, static
    uc = scope.policy
    spans = scope.spans

    def sample(units: Columns, b: jax.Array) -> Columns:
        return {name: col[b] for name, col in units.items()}

    def update_shared(state: NetworkState[GS], units_b: Columns) -> NetworkState[GS]:
        """The same for a network that shares weights."""
        batch = next(iter(units_b.values())).shape[0]
        g, conns, shared = state.globals_, state.conns, state.shared
        num_shared = next(iter(shared.values())).shape[0]
        runs = update_runs(conns, spans)

        def of_sample(units: Columns) -> tuple[list[Any], Any]:
            # Within a sample: every use, then each shared weight's total.
            parts = run_contributions(uc, units, conns, shared, g, runs)
            return parts, reduce_uses_by_weight(
                uc.combine, parts, conns, runs, num_shared
            )

        first = of_sample(sample(units_b, jnp.int32(0)))
        _require_floating_total(uc, first)
        summed = jax.lax.fori_loop(
            1,
            batch,
            lambda b, acc: jax.tree.map(jnp.add, acc, of_sample(sample(units_b, b))),
            first,
        )
        parts, totals = jax.tree.map(lambda x: x / jnp.float32(batch), summed)
        conns, shared = step_shared(uc, conns, shared, g, runs, parts, totals)
        return dataclasses.replace(state, conns=conns, shared=shared)

    def update(state: NetworkState[GS], units_b: Columns) -> NetworkState[GS]:
        if state.shared:
            return update_shared(state, units_b)
        batch = next(iter(units_b.values())).shape[0]
        g = state.globals_

        def span_update(bucket: Columns, out: Columns, span: Span) -> Columns:
            """One step for the connections in one run of a bucket."""
            c_view = ConnView(bucket)
            to_id = cut(bucket[TO_ID.name], span)
            from_id = cut(bucket[FROM_ID.name], span)
            cids = jnp.arange(*span)  # each connection's slot in the bucket

            def total_of(units: Columns) -> Any:
                u_view = UnitView(units)

                def one(d: jax.Array, s_: jax.Array, cid: jax.Array) -> Any:
                    return uc.contribution(
                        u_view, UnitIdx(d), UnitIdx(s_), c_view, ConnIdx(cid), g
                    )

                return reduce_over_uses(uc.combine, jax.vmap(one)(to_id, from_id, cids))

            first = total_of(sample(units_b, jnp.int32(0)))
            _require_floating_total(uc, first)
            summed = jax.lax.fori_loop(
                1,
                batch,
                lambda b, acc: jax.tree.map(jnp.add, acc, total_of(sample(units_b, b))),
                first,
            )
            mean_total = jax.tree.map(lambda x: x / jnp.float32(batch), summed)

            def step(cid: jax.Array, total: Any) -> dict[str, jax.Array]:
                return dict(uc.step(c_view, ConnIdx(cid), g, total).fields)

            writes = jax.vmap(step)(cids, mean_total)
            dead = cut(bucket[DEAD.name], span)
            out = dict(out)
            for name, written in writes.items():
                kept = jnp.where(dead, cut(out[name], span), written)
                out[name] = put(out[name], span, kept)
            return out

        def bucket_update(bucket: Columns, index: int) -> Columns:
            out: Columns = dict(bucket)
            for span in bucket_spans(spans, index, bucket):
                out = span_update(bucket, out, span)
            return out

        conns = tuple(
            bucket_update(bucket, index) for index, bucket in enumerate(state.conns)
        )
        return dataclasses.replace(state, conns=conns)

    return update


def resolved_conns(state: NetworkState[Any]) -> tuple[Columns, ...]:
    """Every bucket, with the fields of shared weights read through the store.

    For code that reads a column whole (the linear layouts hand the weight
    column to a sparse product): each connection's value for a field the store
    holds is its shared weight's, or its own. A network that shares nothing
    gets its buckets back untouched.

    Args:
        state: the network's state.

    Returns:
        The buckets, for reading only: nothing is written back from them.
    """
    if not state.shared:
        return state.conns
    resolved = []
    for bucket in state.conns:
        index = bucket[WEIGHT_INDEX.name]
        read = dict(bucket)
        for name, held in state.shared.items():
            through = held.at[index].get(mode="fill", fill_value=0)
            read[name] = jnp.where(index < held.shape[0], through, bucket[name])
        resolved.append(read)
    return tuple(resolved)


# One run of a policy's connections: the bucket and the slots.
type _Run = tuple[int, Span]


def update_runs(
    conns: tuple[Columns, ...], spans: tuple[tuple[Span, ...], ...] | None
) -> list[_Run]:
    """The runs of slots an update covers, bucket after bucket."""
    return [
        (index, span)
        for index, bucket in enumerate(conns)
        for span in bucket_spans(spans, index, bucket)
    ]


def run_contributions(
    policy: Any,
    units: Columns,
    conns: tuple[Columns, ...],
    shared: Columns,
    g: Any,
    runs: list[_Run],
) -> list[Any]:
    """What every connection of each run contributes to its weight's update.

    Args:
        policy: the update policy.
        units: the unit columns.
        conns: the buckets.
        shared: the store of shared weights.
        g: the globals.
        runs: the runs the policy covers.

    Returns:
        For each run, `contribution` for each of its slots.
    """
    u_view = UnitView(units)
    parts = []
    for index, span in runs:
        bucket = conns[index]
        c_view = ConnView(bucket, shared)

        def one(d: jax.Array, s_: jax.Array, cid: jax.Array, c: Any = c_view) -> Any:
            return policy.contribution(
                u_view, UnitIdx(d), UnitIdx(s_), c, ConnIdx(cid), g
            )

        parts.append(
            jax.vmap(one)(
                cut(bucket[TO_ID.name], span),
                cut(bucket[FROM_ID.name], span),
                jnp.arange(*span),
            )
        )
    return parts


def _weight_of_live(bucket: Columns, span: Span, num_shared: int) -> jax.Array:
    """Each slot's shared weight, or `num_shared` for a slot that has none.

    A dead connection and a connection with a weight of its own are both sent
    past the end, where a reduction or a write drops them.
    """
    index = cut(bucket[WEIGHT_INDEX.name], span)
    dead = cut(bucket[DEAD.name], span)
    return jnp.where(dead | (index >= num_shared), num_shared, index)


def first_live_use(
    conns: tuple[Columns, ...], runs: list[_Run], num_shared: int
) -> tuple[Int32[Array, " num_shared"], list[int]]:
    """The lowest live use of every shared weight, among some runs.

    Args:
        conns: the buckets.
        runs: the runs to look in.
        num_shared: how many shared weights there are.

    Returns:
        For each weight, the place of its lowest live use (lowest bucket, then
        lowest slot), counted through the buckets in order, or the largest
        int32 for a weight with no live use in the runs; and each bucket's
        offset in that count.
    """
    capacities = [bucket[DEAD.name].shape[0] for bucket in conns]
    offsets = [sum(capacities[:index]) for index in range(len(conns))]
    first = jnp.full((num_shared,), jnp.iinfo(jnp.int32).max, jnp.int32)
    for index, span in runs:
        weight = _weight_of_live(conns[index], span, num_shared)
        place = jnp.arange(*span, dtype=jnp.int32) + jnp.int32(offsets[index])
        first = jnp.minimum(
            first, jax.ops.segment_min(place, weight, num_segments=num_shared)
        )
    return first, offsets


def prune_weights[GS](
    policy: Any,
    conns: tuple[Columns, ...],
    shared: Columns,
    g: GS,
    runs: list[_Run],
) -> tuple[Columns, ...]:
    """Remove each shared weight a per-weight pruning holds for, at all its uses.

    The predicate is evaluated for every use and the answer of a weight's
    lowest live use is the weight's: a predicate that reads only the weight's
    fields gives the same answer at every use, and one that does not is still
    given one answer per weight. Every live use of a weight it holds for is
    tombstoned. The store is not written: a weight is alive when one of its
    uses is.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        policy: the pruning policy, with `predicate(c, cid, g)`.
        conns: the buckets.
        shared: the store of shared weights.
        g: the globals.
        runs: the runs the policy covers.

    Returns:
        The buckets, with the uses of every removed weight dead.
    """
    num_shared = next(iter(shared.values())).shape[0]
    first, offsets = first_live_use(conns, runs, num_shared)
    removed = jnp.zeros((num_shared,), jnp.bool_)
    for index, span in runs:
        c_view = ConnView(conns[index], shared)

        def one(cid: jax.Array, c: Any = c_view) -> jax.Array:
            return jnp.asarray(policy.predicate(c, ConnIdx(cid), g), jnp.bool_)

        cids = jnp.arange(*span, dtype=jnp.int32)
        said = jax.vmap(one)(cids)
        weight = _weight_of_live(conns[index], span, num_shared)
        place = cids + jnp.int32(offsets[index])
        is_first = (weight < num_shared) & (
            place == first.at[weight].get(mode="fill", fill_value=-1)
        )
        removed = removed.at[jnp.where(is_first, weight, num_shared)].set(
            said, mode="drop"
        )
    new_conns = list(conns)
    for index, span in runs:
        weight = _weight_of_live(conns[index], span, num_shared)
        gone = removed.at[weight].get(mode="fill", fill_value=False)
        bucket: Columns = dict(new_conns[index])
        dead = bucket[DEAD.name]
        bucket[DEAD.name] = put(dead, span, cut(dead, span) | gone)
        new_conns[index] = bucket
    return tuple(new_conns)


def reduce_uses_by_weight(
    combine: monoid.MonoidTree,
    parts: list[Any],
    conns: tuple[Columns, ...],
    runs: list[_Run],
    num_shared: int,
) -> Any:
    """Reduce the contributions of each shared weight's live uses to its total.

    The uses of a weight may sit in several buckets, so the totals are carried
    from run to run and combined, as a unit's accumulator is in a pass.

    Args:
        combine: the update policy's tree of monoids.
        parts: for each run, the contributions of its slots.
        conns: the buckets.
        runs: the runs.
        num_shared: how many shared weights there are.

    Returns:
        A tree like `combine`, each leaf a `(num_shared,)` array: the total of
        every shared weight. A weight with no live use holds the identity.
    """
    totals = identity_accumulator(combine, num_shared)
    for (index, span), part in zip(runs, parts, strict=True):
        weight = _weight_of_live(conns[index], span, num_shared)

        def fold(
            leaf: monoid.Monoid[Any],
            prev: jax.Array,
            data: jax.Array,
            weight: jax.Array = weight,
        ) -> jax.Array:
            reduced = leaf.segment_reduce(
                data, weight, num_shared, indices_are_sorted=False
            )
            return leaf.combine_pairwise(prev, reduced)

        totals = jax.tree_util.tree_map(fold, combine, totals, part)
    return totals


def step_shared(
    policy: Any,
    conns: tuple[Columns, ...],
    shared: Columns,
    g: Any,
    runs: list[_Run],
    parts: list[Any],
    totals: Any,
) -> tuple[tuple[Columns, ...], Columns]:
    """Take one step for every weight an update covers, shared or not.

    `step` is evaluated for every connection. A connection with a weight of its
    own is given its own contribution and its write goes to its row. A
    connection that uses a shared weight is given that weight's total; every
    use of a weight computes the same write, and the one from its lowest live
    use (lowest bucket, then lowest slot) is written to the store. A shared
    weight with no live use is not stepped.

    Args:
        policy: the update policy.
        conns: the buckets.
        shared: the store of shared weights.
        g: the globals.
        runs: the runs the policy covers.
        parts: for each run, the contributions of its slots.
        totals: the total of every shared weight (`reduce_uses_by_weight`).

    Returns:
        The buckets and the store, updated.
    """
    num_shared = next(iter(shared.values())).shape[0]
    capacities = [bucket[DEAD.name].shape[0] for bucket in conns]
    offsets = [sum(capacities[:index]) for index in range(len(conns))]
    # The lowest live use of every shared weight, as a slot counted through
    # the buckets in order.
    first = jnp.full((num_shared,), jnp.iinfo(jnp.int32).max, jnp.int32)
    for index, span in runs:
        weight = _weight_of_live(conns[index], span, num_shared)
        place = jnp.arange(*span, dtype=jnp.int32) + jnp.int32(offsets[index])
        first = jnp.minimum(
            first, jax.ops.segment_min(place, weight, num_segments=num_shared)
        )

    new_conns = [dict(bucket) for bucket in conns]
    store = dict(shared)
    for (index, span), part in zip(runs, parts, strict=True):
        bucket = conns[index]
        c_view = ConnView(bucket, shared)
        cids = jnp.arange(*span)
        dead = cut(bucket[DEAD.name], span)
        weight = _weight_of_live(bucket, span, num_shared)
        uses = weight < num_shared

        def given(own: jax.Array, whole: jax.Array) -> jax.Array:
            through = whole.at[weight].get(mode="fill", fill_value=0)  # noqa: B023
            return jnp.where(uses, through.astype(own.dtype), own)  # noqa: B023

        total = jax.tree_util.tree_map(given, part, totals)

        def step(cid: jax.Array, tot: Any, c: Any = c_view) -> dict[str, jax.Array]:
            return dict(policy.step(c, ConnIdx(cid), g, tot).fields)

        writes = jax.vmap(step)(cids, total)
        place = cids.astype(jnp.int32) + jnp.int32(offsets[index])
        is_first = uses & (place == first.at[weight].get(mode="fill", fill_value=-1))
        to_store = jnp.where(is_first, weight, num_shared)
        for name, written in writes.items():
            old = cut(new_conns[index][name], span)
            if name in store:
                # The weight's field: a private row writes its own, a shared
                # row's write goes to the store from its first use alone.
                kept = jnp.where(dead | uses, old, written)
                store[name] = (
                    store[name]
                    .at[to_store]
                    .set(written.astype(store[name].dtype), mode="drop")
                )
            else:
                kept = jnp.where(dead, old, written)
            new_conns[index][name] = put(new_conns[index][name], span, kept)
    return tuple(new_conns), store


def _require_floating_total(policy: object, total: Any) -> None:
    """Refuse, under a batch, an update whose total is not all floating values.

    A batched step averages the totals over the batch, and the mean of a
    boolean or an integer is not a value of its type. Runs while the step is
    traced.

    Args:
        policy: the update policy, for the message.
        total: one sample's totals, as `contribution` and `combine` leave them.
    """
    kinds = sorted(
        {
            str(leaf.dtype)
            for leaf in jax.tree.leaves(total)
            if not jnp.issubdtype(leaf.dtype, jnp.floating)
        }
    )
    if kinds:
        name = type(policy).__name__
        _refuse(
            f"{name}.contribution returns a value of type {', '.join(kinds)}, and "
            f"the network is stepped with a batch. A batched step averages each "
            f"weight's total over the batch, so every part of it must be floating. "
            f"Return a float from {name}.contribution (1.0 and 0.0 for a flag), or "
            f"step the network one sample at a time."
        )


def sweep_bucket_runs[GS](
    sweep: Callable[..., Columns],
    units: Columns,
    bucket: Columns,
    g: GS,
    spans: tuple[tuple[Span, ...], ...] | None,
    index: int,
) -> Columns:
    """Run a connection-update sweep over the runs of one bucket it covers.

    Args:
        sweep: a `sweep.ConnUpdateSweep`.
        units: the unit columns.
        bucket: the bucket's columns.
        g: the globals.
        spans: the phase's spans for every bucket, or None for every slot.
        index: the bucket.

    Returns:
        The bucket's columns after the sweep; the same columns, untouched, for
        a bucket the phase does not apply in.
    """
    if bucket[DEAD.name].shape[0] == 0:
        return bucket  # No slots: provably empty (see the builder).
    if spans is None:
        return sweep(units, bucket, g)
    return sweep(units, bucket, g, spans[index]) if spans[index] else bucket
