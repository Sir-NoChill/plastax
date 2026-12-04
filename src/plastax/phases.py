"""Phase builders: each builds a pure state->state function for one Do* phase.

Returns None when the trait slot is absent (trace-time elision). Phase
order: forward, loss, backward, update_unit, update_conn, prune_unit,
prune_conn, add_unit, add_conn, reset_global.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, no_type_check

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse

# Imported at module level on purpose. Importing jax.extend registers JAX
# configuration values that are part of the tracing-cache key; a first import
# in the middle of a trace changes that key, and the next call of the function
# being traced then compiles a second time.
from jax.extend.core import Literal
from jaxtyping import Array, Bool, Float, Int32

from plastax import dense, monoid
from plastax import rng as rng_mod
from plastax._types import (
    ACTIVATION,
    DEAD,
    FROM_ID,
    LEVEL,
    PRUNED,
    TO_ID,
    WEIGHT,
    WEIGHT_INDEX,
    ConnField,
    ConnIdx,
    Propagation,
    UnitField,
    UnitIdx,
    _refuse,
)
from plastax.network import Network
from plastax.policies import (
    BatchReductionPolicy,
    ProposeAddConnPolicy,
    Reduction,
    ScoreAddConnPolicy,
)
from plastax.policies._conn import prunes_per_weight
from plastax.state import (
    Columns,
    DenseBlock,
    NetworkState,
    NetworkStatic,
    Span,
    UnitRun,
    cut,
    live_unit_mask,
    put,
)
from plastax.sweep import (
    build_backward_accumulate,
    build_backward_apply,
    build_conn_update,
    build_forward_accumulate,
    build_forward_apply,
    identity_accumulator,
    reduce_over_uses,
    unit_id_mask,
)
from plastax.views import ConnView, UnitView

if TYPE_CHECKING:
    from plastax.layers._scope import Scopes

# PEP 695 generic alias: lazily evaluated, so the NetworkState/StepInputs
# forward references need no quoting. Every phase also returns a scalar loss
# contribution: globals_ is a fully opaque user pytree (GS may be None,
# plain dict, ...), so the loss phase's reduced scalar has no generic slot
# to land in inside NetworkState; thread it out as a second return so
# make_step can fold it into StepResult.loss (sibling to `overflow`, itself
# a framework-computed, state-external signal) instead of assuming
# globals_ has a loss field. Non-loss phases return 0.0.
type Phase[GS] = Callable[
    [NetworkState[GS], StepInputs], tuple[NetworkState[GS], Float[Array, ""]]
]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class StepInputs:
    """Clamped inputs + targets for one step; fixed pytree structure.

    A network that declares its shapes (`NetworkStatic.input_shape` and
    `output_shape`, set when it is built from a topology) is given both in
    those shapes, and the step flattens them. Any other network takes the
    flat vectors.

    Attributes:
        inputs: the (num_inputs,) values scattered to input unit ids, or the
            values in the declared input shape; with a leading (B,) axis for a
            batched step (make_step's batch_size).
        targets: the (num_outputs,) loss targets, or the targets in the
            declared output shape -- with a leading (B,) axis when batched --
            or None when the net has no loss phase.
    """

    # The two shapes are named apart: with declared shapes the leading axes of
    # the inputs and of the targets are not the same.
    inputs: Float[Array, "*input_shape"]
    targets: Float[Array, "*output_shape"] | None


def phase_scopes(net: type[Network[Any]], static: NetworkStatic) -> Scopes:
    """Where each update and prune policy of a network applies.

    A layer may have its own update or pruning, or none, so a phase is built
    for the one policy of its scope and the runs it applies to, and not for the
    network's own policy alone. See `plastax.layers._scope.scopes`. Cached: the
    answer depends only on the class and the static configuration.

    Args:
        net: the network's trait class.
        static: static network configuration, holding the layout.

    Returns:
        The scope of each phase, None for a phase no element has.
    """
    # A class is hashable, which mypy does not grant a `type[Network[GS]]`.
    key: Any = net
    return _cached_scopes(key, static)


@functools.cache
def _cached_scopes(net: Any, static: NetworkStatic) -> Scopes:
    # Imported here: plastax.layers imports the builder, which imports this
    # module's own dependencies.
    from plastax.layers._scope import scopes

    return scopes(net, static)


def build_phases[GS](
    net: type[Network[GS]],
    static: NetworkStatic,
    *,
    overflow_sink: list[Bool[Array, ""]] | None = None,
    prune_fusion: PruneFusionPlan | None = None,
    growth: str = "auto",
    remainder_sink: list[Any] | None = None,
) -> tuple[Phase[GS], ...]:
    """Assemble the phases present for this net; absent slots trace nothing.

    Topological forward walks buckets 1..L (Python loop, static slices);
    backward walks L..1; pipeline is the 1-bucket flat sweep. Phase order:
    forward, loss, backward, update_unit, update_conn, prune_unit, prune_conn,
    add_unit, the growth of each layer that has a rule, add_conn, reset_global.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class, supplying each phase's callbacks.
        static: static network configuration giving the arena shapes.
        overflow_sink: optional length-1 out-parameter that
            build_add_conn_phase overwrites with its computed overflow
            flag on every call.
        prune_fusion: a fused `plan_prune_fusion` plan to evaluate the prune
            predicate inside the forward sweep (the prune slot then only
            commits the tombstones), or None for the separate prune sweep.
        growth: the add_conn free-slot claim engine (see
            `build_add_conn_phase`).
        remainder_sink: optional length-1 out-parameter that
            build_add_conn_phase overwrites with the candidates its claim
            dropped (a `GrowthRemainder`).

    Returns:
        The tuple of phase functions to run in order, one per present
        trait slot.
    """
    fused = prune_fusion is not None and prune_fusion.fused
    num_buckets = len(static.level_capacities)
    dead_sink: list[Any] = [None] * num_buckets
    free_sink: list[Any] = [None] * num_buckets
    if fused:
        assert prune_fusion is not None
        # The fused kernel counts free slots in the blocks of the claim that
        # reads them: 256-slot blocks for the Triton claim, 1024 for XLA's.
        count_block = (
            TRITON_CLAIM_BLOCK
            if net.resolved().grow_conn is not None
            and triton_claim_applies(static, growth)
            else _FREE_BLOCK
        )
        phases: list[Phase[GS]] = [
            build_fused_forward_prune_phase(
                net,
                static,
                prune_fusion,
                dead_sink=dead_sink,
                free_sink=free_sink,
                count_block=count_block,
            )
        ]
    else:
        phases = [_build_forward_phase(net, static)]
    if net.loss is not None:
        phases.append(_build_loss_phase(net, static))
    scopes = phase_scopes(net, static)
    if scopes.backward is not None:
        phases.append(_build_backward_phase(net, static))
    if scopes.update_unit:
        phases.append(build_update_unit_phase(net, static))
    if scopes.update_conn:
        phases.append(build_update_conn_phase(net, static))
    if scopes.update_dense:
        phases.append(build_update_dense_phase(net, static))
    if scopes.prune_unit:
        phases.append(build_prune_unit_phase(net, static))
    if scopes.prune_conn:
        phases.append(
            build_prune_merge_phase(dead_sink)
            if fused
            else build_prune_conn_phase(net, static)
        )
    if net.resolved().grow_unit is not None:
        phases.append(build_add_unit_phase(net, static))
    if scopes.grow_conn:
        # Imported here: plastax.layer_growth imports this module.
        from plastax.layer_growth import build_layer_growth_phase

        phases.append(build_layer_growth_phase(net, static))
    if net.resolved().grow_conn is not None:
        # build_add_conn_phase folds the interval into its own trigger gate.
        phases.append(
            build_add_conn_phase(
                net,
                static,
                overflow_sink=overflow_sink,
                free_sink=free_sink if fused else None,
                growth=growth,
                remainder_sink=remainder_sink,
            )
        )
    if net.reset_global is not None:
        phases.append(_build_reset_global_phase(net))
    return tuple(phases)


@dataclasses.dataclass(frozen=True)
class BatchedPhases[GS]:
    """The phases of a batched step, split by how they see the batch.

    Attributes:
        forward: the per-sample forward phase (vmapped over the batch).
        loss: the per-sample loss phase, or None.
        backward: the per-sample backward phase, or None.
        update_unit: the per-sample unit update phase, or None. It runs on
            every sample's units after backward and before the connection
            update, as in the streaming step.
        csr_forward: the whole-batch CSR forward replacing `forward`, or None
            for the edge-list layout (see build_csr_forward).
        csr_backward: likewise for `backward`.
        update_conn: the batched connection update, or None when the net has
            no update_conn: `(state, batched_units) -> state`, reducing the
            per-sample contributions to one update per connection.
        structural: prune_unit, prune_conn, add_unit, add_conn, and
            reset_global: run once, on the unit state reduced by
            the network's `batch_reduction`.
        dense_passes: the forward pass, the loss and the backward pass of a
            network with no connection rows, in one, replacing all three
            (`build_dense_passes`). None for any other network.
    """

    forward: Phase[GS]
    loss: Phase[GS] | None
    backward: Phase[GS] | None
    update_unit: Phase[GS] | None
    csr_forward: Callable[[NetworkState[GS], Columns], Columns] | None
    csr_backward: Callable[[NetworkState[GS], Columns], Columns] | None
    update_conn: Callable[[NetworkState[GS], Columns], NetworkState[GS]] | None
    structural: tuple[Phase[GS], ...]
    dense_passes: (
        Callable[[NetworkState[GS], Columns, StepInputs], tuple[Columns, jax.Array]]
        | None
    ) = None


def build_batched_phases[GS](
    net: type[Network[GS]],
    static: NetworkStatic,
    *,
    overflow_sink: list[Bool[Array, ""]] | None = None,
    engine: str | None = None,
    growth: str = "auto",
    remainder_sink: list[Any] | None = None,
) -> BatchedPhases[GS]:
    """Assemble a batched step's phases (see `BatchedPhases`).

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class, supplying each phase's callbacks.
        static: static network configuration giving the arena shapes.
        overflow_sink: as for `build_phases`.
        engine: route each linear pass (see `linear_input_field`) through this
            bucket product (`bucket_product`), or None for the per-sample edge
            list; non-linear passes always keep the edge list.
        growth: as for `build_phases`.
        remainder_sink: as for `build_phases`.

    Returns:
        The per-sample, update, and structural phases.
    """
    forward = _build_forward_phase(net, static)
    loss = _build_loss_phase(net, static) if net.loss is not None else None
    scopes = phase_scopes(net, static)
    backward = (
        _build_backward_phase(net, static) if scopes.backward is not None else None
    )
    update_unit = build_update_unit_phase(net, static) if scopes.update_unit else None
    csr_forward = (
        build_csr_forward(net, static, engine=engine)
        if engine is not None and _has_product(scopes.forward)
        else None
    )
    csr_backward = (
        build_csr_backward(net, static, engine=engine)
        if engine is not None and _has_product(scopes.backward)
        else None
    )
    dense_passes = None
    if runs_dense_forward(net, static):
        # No connection rows: the passes hold each unit column by its runs.
        if scopes.backward is None or runs_dense_backward(net, static):
            dense_passes = build_dense_passes(net, static)
        else:
            csr_forward = build_dense_forward(net, static)
    structural: list[Phase[GS]] = []
    if scopes.prune_unit:
        structural.append(build_prune_unit_phase(net, static))
    if scopes.prune_conn:
        structural.append(build_prune_conn_phase(net, static))
    if net.resolved().grow_unit is not None:
        structural.append(build_add_unit_phase(net, static))
    if scopes.grow_conn:
        # Imported here: plastax.layer_growth imports this module.
        from plastax.layer_growth import build_layer_growth_phase

        structural.append(build_layer_growth_phase(net, static))
    if net.resolved().grow_conn is not None:
        structural.append(
            build_add_conn_phase(
                net,
                static,
                overflow_sink=overflow_sink,
                growth=growth,
                remainder_sink=remainder_sink,
            )
        )
    if net.reset_global is not None:
        structural.append(_build_reset_global_phase(net))
    update = (
        build_batched_update_conn(net, static)
        if scopes.update_conn or scopes.update_dense
        else None
    )
    return BatchedPhases(
        forward,
        loss,
        backward,
        update_unit,
        csr_forward,
        csr_backward,
        update,
        tuple(structural),
        dense_passes,
    )


def reduce_batch_units(
    policy: BatchReductionPolicy,
    fields: Sequence[UnitField[Any]],
    units_b: Columns,
    units: Columns,
) -> Columns:
    """Reduce batched unit columns `(B, num_units)` to one `(num_units,)` view.

    Each column is reduced by the `Reduction` the policy declares for it:
    MEAN, SUM, or FIRST (sample 0). A column declared NOT_BATCHED, or not
    declared at all, is one no per-sample phase writes (the batched step
    checks this), and keeps its unbatched value from `units`.

    Args:
        policy: the network's batch-reduction policy.
        fields: the network's unit columns (`NetworkStatic.unit_fields`).
        units_b: Unit columns with a leading batch axis.
        units: The unbatched unit columns the batch started from.

    Returns:
        The unbatched unit columns.
    """
    specs = {spec.name: spec for spec in fields}
    out: Columns = {}
    for name, col in units_b.items():
        red = policy.reduction(specs[name])
        if red is Reduction.MEAN:
            out[name] = col.mean(axis=0).astype(col.dtype)
        elif red is Reduction.SUM:
            out[name] = col.sum(axis=0).astype(col.dtype)
        elif red is Reduction.FIRST:
            out[name] = col[0]
        else:
            out[name] = units[name]
    return out


def per_sample_written_fields[GS](
    net: type[Network[GS]],
    static: NetworkStatic,
    state: NetworkState[GS],
    with_targets: bool,
) -> dict[str, str]:
    """Find the unit columns a batched step's per-sample phases write.

    Traces one sample of the per-sample phases (forward, loss, backward and
    unit update) abstractly, with `jax.eval_shape`, and reports every column
    whose output is not the very array the phases were handed: every phase
    replaces exactly the columns it writes. `ACTIVATION` is always written
    (the step's input scatter).

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class.
        static: static network configuration giving the arena shapes.
        state: the unbatched state (concrete or traced).
        with_targets: whether the step carries targets.

    Returns:
        Each written column's name, mapped to the first phase writing it.
    """
    phases: list[tuple[str, Phase[GS]]] = [
        ("forward_pass", _build_forward_phase(net, static))
    ]
    if net.loss is not None:
        phases.append(("loss", _build_loss_phase(net, static)))
    if phase_scopes(net, static).backward is not None:
        phases.append(("backward_pass", _build_backward_phase(net, static)))
    if phase_scopes(net, static).update_unit:
        phases.append(("update_unit", build_update_unit_phase(net, static)))
    written: dict[str, str] = {ACTIVATION.name: "the input scatter"}

    def probe(state: NetworkState[GS], inputs: StepInputs) -> None:
        for where, phase in phases:
            before = dict(state.units)
            state, _ = phase(state, inputs)
            for name, col in state.units.items():
                if col is not before[name]:
                    written.setdefault(name, where)

    inputs = StepInputs(
        inputs=jnp.zeros((len(static.input_ids),), jnp.float32),
        targets=jnp.zeros((len(static.output_ids),), jnp.float32)
        if with_targets
        else None,
    )
    jax.eval_shape(probe, state, inputs)
    return written


def _store(state: NetworkState[Any]) -> Columns | None:
    """The network's store of shared weights, or None when it has none.

    None, and not an empty store, so that a network with no shared weight is
    traced exactly as one that could not have any.

    Args:
        state: the network's state.

    Returns:
        `state.shared`, or None if it is empty.
    """
    return state.shared or None


def _bucket_spans(
    spans: tuple[tuple[Span, ...], ...] | None, index: int, bucket: Columns
) -> tuple[Span, ...]:
    """The runs of one bucket a connection phase covers.

    Args:
        spans: the phase's spans for every bucket (`ConnScope.spans`), or None
            for every slot.
        index: the bucket.
        bucket: its columns.

    Returns:
        The bucket's runs: the whole bucket as one run when `spans` is None,
        and no run at all for a bucket the phase does not apply in, which then
        traces nothing.
    """
    capacity = bucket[DEAD.name].shape[0]
    if capacity == 0:
        # A bucket with no slots is provably empty (see the builder): no run.
        return ()
    if spans is None:
        return ((0, capacity),)
    return spans[index]


def _swept[GS](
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
        _batched_update_dense_of(static, update) for update in scopes.update_dense
    ]
    assert updates  # only built when some connection has an update

    def update_all(state: NetworkState[GS], units_b: Columns) -> NetworkState[GS]:
        for update in updates:
            state = update(state, units_b)
        return state

    return update_all


def _dense_total(
    static: NetworkStatic, update: Any, units: Columns, *, batched: bool
) -> tuple[DenseBlock, Any]:
    """The totals of one dense block's update, from the unit columns.

    Args:
        static: static network configuration, holding the block.
        update: the block and its policy (a `DenseUpdate`).
        units: the unit columns, each with a leading batch axis if `batched`.
        batched: whether the columns are a batch.

    Returns:
        The block, and for each of its weights the sum over its uses (and
        over the batch) of the product its policy declares.
    """
    block = static.dense[update.block]
    at_dst, at_src = update.policy.product_of

    def at(field: UnitField[Any], end: Any, shape: tuple[int, ...]) -> jax.Array:
        column = units[field.name]
        if batched:
            return jax.vmap(lambda one: dense.read(one, end, shape))(column)
        return dense.read(column, end, shape)

    g = at(at_dst, block.dst, block.dst_shape)
    # A bias's sources are its constant `one`: not read from the column.
    column = units[at_src.name]
    known = dense.constant_sources(block, at_src, column.dtype)
    x = (
        at(at_src, block.src, block.src_shape)
        if known is None
        else jnp.broadcast_to(known, column.shape[:-1] + block.src_shape)
    )
    return block, dense.totals(block, g, x)


def _stepped_dense[GS](
    state: NetworkState[GS], update: Any, block: DenseBlock, total: Any
) -> NetworkState[GS]:
    arrays = list(state.dense)
    arrays[update.block] = dense.step(
        block, update.policy, arrays[update.block], state.globals_, total
    )
    return dataclasses.replace(state, dense=tuple(arrays))


def _batched_update_dense_of[GS](
    static: NetworkStatic, update: Any
) -> Callable[[NetworkState[GS], Columns], NetworkState[GS]]:
    """One dense block's update from a batch of unit states.

    The totals are summed over each weight's uses and over the batch in one
    contraction, averaged, and `step` is called once for each weight: for a
    gradient rule, one step on the gradient of the batch-mean loss, as for a
    layer on rows.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        static: static network configuration, holding the block.
        update: the block and its policy (a `DenseUpdate`).

    Returns:
        `(state, batched_units) -> state` with that block's arrays updated.
    """

    def run(state: NetworkState[GS], units_b: Columns) -> NetworkState[GS]:
        batch = next(iter(units_b.values())).shape[0]
        block, summed = _dense_total(static, update, units_b, batched=True)
        return _stepped_dense(state, update, block, summed / jnp.float32(batch))

    return run


def build_update_dense_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    """Update every dense block that has an update: its totals, then one step each.

    A dense block's update declares `product_of`, so its totals are one tensor
    product of two unit fields, and `step` is mapped over the block's own
    arrays. It reads units and its own arrays only, so its place among the
    connection updates does not matter.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class.
        static: static network configuration, holding the blocks.

    Returns:
        The phase function.
    """
    updates = phase_scopes(net, static).update_dense
    assert updates  # build_phases only calls this when there is one

    def update_dense_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        for update in updates:
            block, total = _dense_total(static, update, state.units, batched=False)
            state = _stepped_dense(state, update, block, total)
        return state, jnp.float32(0.0)

    return update_dense_phase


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
        runs = _update_runs(conns, spans)

        def of_sample(units: Columns) -> tuple[list[Any], Any]:
            # Within a sample: every use, then each shared weight's total.
            parts = _contributions(uc, units, conns, shared, g, runs)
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
        conns, shared = _step_shared(uc, conns, shared, g, runs, parts, totals)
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
            for span in _bucket_spans(spans, index, bucket):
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


def _update_runs(
    conns: tuple[Columns, ...], spans: tuple[tuple[Span, ...], ...] | None
) -> list[_Run]:
    """The runs of slots an update covers, bucket after bucket."""
    return [
        (index, span)
        for index, bucket in enumerate(conns)
        for span in _bucket_spans(spans, index, bucket)
    ]


def _contributions(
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


def _step_shared(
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


def linear_input_field(conn_half: object, unit_half: object) -> UnitField[Any] | None:
    """The unit field a pass is linear in, or None.

    A ForwardConnPolicy or BackwardConnPolicy may declare, structurally,
    `linear_input`: a unit field F such that its `map` is exactly
    `WEIGHT * u[F, other]` (the source unit for forward, the destination for
    backward). When the unit half's `combine` is the additive monoid of one of
    `monoid.LINEAR_SEMIRINGS`, the pass's accumulation is a sparse matrix
    product, which the CSR layout computes with cuSPARSE instead of the
    per-connection map; `apply` is unchanged. The declaration is trusted --
    `map` is not consulted on the CSR path -- so it must be true.

    Args:
        conn_half: The connection half of a forward or backward pass.
        unit_half: The unit half of the same pass.

    Returns:
        The declared field when the pair qualifies, else None.
    """
    field = getattr(conn_half, "linear_input", None)
    combine = getattr(unit_half, "combine", None)
    if isinstance(field, UnitField) and any(
        combine is semiring.add for semiring in monoid.LINEAR_SEMIRINGS
    ):
        return field
    return None


def bucket_csr(
    bucket: Columns, num_units: int, *, rows: ConnField[Any], cols: ConnField[Any]
) -> jsparse.BCSR:
    """A `(num_units, num_units)` CSR view of one bucket's live edges.

    Built on device from the arena in one radix sort (by `rows`), so it is
    always current: in-place churn needs no invalidation. Dead slots stay in
    the view as explicit zeros in an extra null row `num_units` (the matrix is
    `(num_units + 1, num_units)`; callers slice the product), keeping every
    shape static without touching a real unit's row.

    Args:
        bucket: The bucket's columns.
        num_units: Total unit count (the matrix side).
        rows: TO_ID for the forward (rows are destinations), FROM_ID for the
            backward's transpose.
        cols: The other endpoint column.

    Returns:
        The BCSR matrix whose row r < num_units holds the weights of the live
        edges with `rows == r`, at column `cols`; row num_units is the dead
        slots' null row.
    """
    dead = bucket[DEAD.name]
    cap = dead.shape[0]
    row_id = jnp.where(dead, jnp.int32(num_units), bucket[rows.name])
    _, perm = jax.lax.sort_key_val(row_id, jnp.arange(cap, dtype=jnp.int32))
    sorted_rows = row_id[perm]
    counts = jnp.zeros((num_units + 1,), jnp.int32).at[sorted_rows].add(1)
    indptr = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(counts)])
    values = jnp.where(dead[perm], jnp.float32(0.0), bucket[WEIGHT.name][perm])
    return jsparse.BCSR(
        (values, bucket[cols.name][perm].astype(jnp.int32), indptr),
        shape=(num_units + 1, num_units),
        indices_sorted=False,
        unique_indices=False,
    )


# Elements (edges x batch lanes) per Triton program: the edge block shrinks as
# the batch widens so a program's tile stays this size (a 512-edge block at
# B = 32 spilled and ran 25x slower). 1024-4096 and 2-8 warps time within
# ~7 % of each other at 5.4M edges.
_TRITON_TILE = 2048

# Widest padded batch at which the backward product pre-reduces each run of
# equal targets inside a tile before its atomic. Buckets are source-major, so
# the backward's targets (FROM_ID) come in runs of one source's fan-out, and
# unreduced they serialise on one address: at 5.4M edges the pre-reduction
# makes the backward 2.2x faster at B = 1 and 2, 1.2x at 8, and 1.3x slower
# at 32, where the in-tile scan costs more than the contention.
_TRITON_SEGMENT_MAX_WIDTH = 8


@functools.cache
def nvidia_triton_available() -> bool:
    """Whether the jax_triton kernel can run here.

    That needs an NVIDIA (CUDA) default backend with `jax_triton` and `triton`
    importable (the `plastax[triton]` extra).

    Returns:
        True when the Triton edge kernel is usable.
    """
    if jax.default_backend() != "gpu":
        return False
    try:
        platform_version = jax.devices()[0].client.platform_version.lower()
    except Exception:  # noqa: BLE001 - any failure means "not known to be CUDA"
        return False
    if "cuda" not in platform_version:
        return False
    try:
        import jax_triton  # noqa: F401  # ty: ignore[import-not-found]
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


# no_type_check keeps jaxtyping's test-time import hook from wrapping the nested
# kernels, which would hide their closure (`tl`) from Triton.
@functools.cache
@no_type_check
def _triton_edge_kernel() -> Any:
    """The Triton kernel, built on first use so plastax never imports triton."""
    import triton
    import triton.language as tl

    # Triton kernel arguments are pointers and constexprs, which carry no
    # Python annotations the type checkers understand.
    @triton.jit
    def segment_add(f1, v1, f2, v2):  # noqa: ANN001, ANN202
        # Segmented sum over (run-head flag, value): associative for any flags.
        return f1 | f2, tl.where(f2 != 0, v2, v1 + v2)

    @triton.jit
    def edge_product(  # noqa: ANN202
        tgt_ptr,  # noqa: ANN001
        src_ptr,  # noqa: ANN001
        w_ptr,  # noqa: ANN001
        dead_ptr,  # noqa: ANN001
        x_ptr,  # noqa: ANN001
        out_ptr,  # noqa: ANN001
        n_edges,  # noqa: ANN001
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
        SEGMENTED: tl.constexpr,
    ):
        start = tl.program_id(0) * BLOCK
        offs = start + tl.arange(0, BLOCK)
        m = offs < n_edges
        # Dead slots are masked here rather than sent to a null row: every
        # such atomic hits one address and serialises (3.9x slower at 5 %
        # dead slots, 13x at 20 %).
        live = m & (tl.load(dead_ptr + offs, mask=m, other=1) == 0)
        t = tl.load(tgt_ptr + offs, mask=m, other=0)
        s = tl.load(src_ptr + offs, mask=m, other=0)
        w = tl.load(w_ptr + offs, mask=m, other=0.0)
        lanes = tl.arange(0, WIDTH)
        xv = tl.load(
            x_ptr + s[:, None] * WIDTH + lanes[None, :],
            mask=live[:, None],
            other=0.0,
        )
        v = tl.where(live[:, None], w[:, None] * xv, 0.0)
        if SEGMENTED:
            # One atomic per run of equal targets in the tile, at its last
            # edge, carrying the run's sum.
            nxt = offs + 1
            t_prev = tl.load(tgt_ptr + offs - 1, mask=m & (offs > start), other=-1)
            t_next = tl.load(
                tgt_ptr + nxt, mask=(nxt < n_edges) & (nxt < start + BLOCK), other=-1
            )
            head = tl.broadcast_to((t != t_prev).to(tl.int32)[:, None], v.shape)
            _, v = tl.associative_scan((head, v), 0, segment_add)
            keep = m & (t != t_next)
        else:
            keep = live
        tl.atomic_add(
            out_ptr + t[:, None] * WIDTH + lanes[None, :],
            v,
            mask=keep[:, None],
            sem="relaxed",
        )

    return edge_product


def triton_bucket_product(
    bucket: Columns,
    x: Float[Array, "num_units batch"],
    num_units: int,
    *,
    rows: ConnField[Any],
    cols: ConnField[Any],
) -> Float[Array, "num_units batch"]:
    """`bucket_csr(...) @ x` as one edge-once Triton kernel (NVIDIA GPUs).

    Each program loads a block of edges, gathers its `(block, batch)` slab of
    x once (the batch lanes contiguous, so a lane group is one coalesced
    access), and adds `weight * slab` into the target rows with relaxed
    atomics: no sort, every edge read once for the whole batch. Dead edges are
    masked in the kernel. With `rows` = FROM_ID (the backward; buckets are
    source-major, so its targets come in runs) and a batch of at most
    `_TRITON_SEGMENT_MAX_WIDTH`, each run in a tile is summed before one
    atomic. The batch is padded to a power of two (a Triton tile constraint).
    Called through `jax_triton` -- the Pallas Triton lowering this replaces is
    deprecated in jax.

    Args:
        bucket: The bucket's columns.
        x: `(num_units, batch)` input values.
        num_units: Total unit count.
        rows: TO_ID (forward) or FROM_ID (backward): the accumulation target.
        cols: The other endpoint: the gathered row of x.

    Returns:
        The `(num_units, batch)` product.
    """
    import jax_triton  # ty: ignore[import-not-found]

    cap = bucket[DEAD.name].shape[0]
    batch = x.shape[1]
    width = 1 << max(batch - 1, 0).bit_length()
    block = max(16, _TRITON_TILE // width)
    x_pad = x if width == batch else jnp.pad(x, ((0, 0), (0, width - batch)))
    out = jax_triton.triton_call(
        bucket[rows.name].astype(jnp.int32),
        bucket[cols.name].astype(jnp.int32),
        bucket[WEIGHT.name].astype(jnp.float32),
        # A bool buffer goes in as-is (one byte per slot): a cast would be a
        # separate XLA pass over the bucket.
        bucket[DEAD.name],
        x_pad.astype(jnp.float32),
        kernel=_triton_edge_kernel(),
        out_shape=jax.ShapeDtypeStruct((num_units, width), jnp.float32),  # type: ignore[no-untyped-call]
        grid=(-(-cap // block),),
        zeroed_outputs=(0,),
        n_edges=cap,
        WIDTH=width,
        BLOCK=block,
        SEGMENTED=(rows.name == FROM_ID.name and width <= _TRITON_SEGMENT_MAX_WIDTH),
    )
    product: Float[Array, "num_units batch"] = out if width == batch else out[:, :batch]
    return product


def xla_bucket_product(
    bucket: Columns,
    x: Float[Array, "num_units batch"],
    num_units: int,
    *,
    rows: ConnField[Any],
    cols: ConnField[Any],
) -> Float[Array, "num_units batch"]:
    """The same edge-once product in plain XLA, for any backend.

    One gather of `(edges, batch)` rows and one segment sum (dead edges to the
    null row). The portable counterpart of `triton_bucket_product`, used on
    non-NVIDIA backends.

    Args:
        bucket: The bucket's columns.
        x: `(num_units, batch)` input values.
        num_units: Total unit count.
        rows: TO_ID (forward) or FROM_ID (backward): the accumulation target.
        cols: The other endpoint: the gathered row of x.

    Returns:
        The `(num_units, batch)` product.
    """
    target = jnp.where(bucket[DEAD.name], jnp.int32(num_units), bucket[rows.name])
    contrib = bucket[WEIGHT.name][:, None] * x[bucket[cols.name]]
    product: Float[Array, "num_units batch"] = jax.ops.segment_sum(
        contrib, target, num_units + 1
    )[:num_units]
    return product


def _shard_sum(static: NetworkStatic) -> Callable[[jax.Array], jax.Array]:
    """All-reduce a per-shard partial under Scheme-A; identity when unsharded.

    Each shard's CSR view covers only its slice of the bucket's edges, so the
    sparse products are partial sums, combined exactly like the edge-list
    sweep's segment reductions.
    """
    axis = _shard_axis(static)
    if axis is None:
        return lambda x: x
    return lambda x: monoid.sum_.collective(x, axis)


def _has_product(pass_: Any) -> bool:
    """Whether a batched pass is worth running as sparse products.

    A connection policy has the product form when it declares a linear input
    and the units it is sent to add what arrives. A pass is run bucket by
    bucket over the whole batch when at least one of its connection policies
    has it: those are computed as one sparse product per bucket, and every
    other policy of the pass per connection, into the accumulators of its own
    units. A pass none of whose connection policies has the form gains nothing
    from that and is run sample by sample.

    Args:
        pass_: the pass (a `plastax.layers._scope.Pass`), or None.

    Returns:
        True when one connection policy of the pass has the product form.
    """
    if pass_ is None:
        return False
    return any(
        linear_input_field(send.policy, pass_.reducer(send.into)) is not None
        for send in pass_.sends
    )


def _batched_identities(walk: _Walk, batch: int) -> list[Any]:
    """One accumulator per `combine` for a whole batch, at its identity.

    Args:
        walk: the pass.
        batch: the batch size.

    Returns:
        For a sum, zeros of shape `(batch, num_units)`. For any other
        `combine`, its identity (`_Walk.identities`) repeated along a leading
        batch axis, leaf by leaf.
    """
    accs: list[Any] = []
    for combine, identity in zip(walk.combines, walk.identities(), strict=True):
        if combine is monoid.sum_:
            accs.append(jnp.zeros((batch, walk.num_units), jnp.float32))
        else:
            accs.append(
                jax.tree.map(
                    lambda leaf: jnp.broadcast_to(leaf, (batch, *leaf.shape)), identity
                )
            )
    return accs


def _scope_mask(
    spans: tuple[Span, ...] | None, num_units: int
) -> Bool[Array, " num_units"] | None:
    """The units of a unit scope as a mask, or None for every unit.

    Args:
        spans: the scope's runs of unit ids (`UnitScope.spans`).
        num_units: total unit count.

    Returns:
        A static boolean mask, True inside the runs; None when `spans` is None.
    """
    if spans is None:
        return None
    mask = np.zeros((num_units,), np.bool_)
    for start, stop in spans:
        mask[start:stop] = True
    return jnp.asarray(mask)


def _product_over(
    product: Callable[..., jax.Array],
    bucket: Columns,
    x: jax.Array,
    runs: tuple[Span, ...],
    *,
    rows: ConnField[Any],
    cols: ConnField[Any],
) -> jax.Array | None:
    """A bucket's sparse product over the runs of slots that send.

    The product is linear and gives no policy an index, so a run is handed to
    it as a smaller bucket: the slice of every column.

    Args:
        product: a `bucket_product`.
        bucket: the bucket's columns.
        x: `(num_units, batch)` input values.
        runs: the runs of slots (`_bucket_spans`).
        rows: the accumulation target column.
        cols: the other endpoint's column.

    Returns:
        The `(num_units, batch)` product summed over the runs, or None for a
        bucket with no run, which then traces nothing.
    """
    total: jax.Array | None = None
    for span in runs:
        part = product(
            {name: cut(column, span) for name, column in bucket.items()},
            x,
            rows=rows,
            cols=cols,
        )
        total = part if total is None else total + part
    return total


def bucket_product(
    engine: str, num_units: int
) -> Callable[..., Float[Array, "num_units batch"]]:
    """The per-bucket sparse product `(bucket, x, rows, cols) -> (N, B)`.

    Args:
        engine: "csr" (cuSPARSE via a per-step CSR view), "triton" (the
            edge-once jax_triton kernel, NVIDIA GPUs), or "xla" (the same
            edge-once product in plain XLA, any backend).
        num_units: Total unit count.

    Returns:
        The product function.
    """

    def csr(
        bucket: Columns, x: jax.Array, *, rows: ConnField[Any], cols: ConnField[Any]
    ) -> jax.Array:
        full = bucket_csr(bucket, num_units, rows=rows, cols=cols) @ x
        product: jax.Array = full[:num_units]
        return product

    def edge_once(
        bucket: Columns, x: jax.Array, *, rows: ConnField[Any], cols: ConnField[Any]
    ) -> jax.Array:
        fn = triton_bucket_product if engine == "triton" else xla_bucket_product
        return fn(bucket, x, num_units, rows=rows, cols=cols)

    return csr if engine == "csr" else edge_once


@dataclasses.dataclass(frozen=True)
class _Walk:
    """A pass ready to run: an accumulation per send, an apply per unit policy.

    Attributes:
        combines: The `combine` of each accumulator.
        sends: For each connection policy: its accumulate function, the
            accumulator it is reduced into, and its spans per bucket (None for
            every slot).
        applies: For each unit policy: its apply function, the accumulator it
            reads, and a mask of its units (None for every unit).
        num_units: Total unit count.
        dense: For each block run as a tensor product that sends in the pass:
            the block, its place in `NetworkState.dense`, the unit field its
            product reads, and the accumulator it is added into. A block that
            is a max pooling is not a product (`_send_pool`).
        backward: Whether the pass goes backward: a dense block then reads at
            its destinations and sends to its sources.
    """

    combines: tuple[Any, ...]
    sends: tuple[tuple[Callable[..., Any], int, Any], ...]
    applies: tuple[tuple[Callable[..., Any], int, Any], ...]
    num_units: int
    dense: tuple[tuple[DenseBlock, int, UnitField[Any], int], ...] = ()
    backward: bool = False

    def identities(self) -> list[Any]:
        """One accumulator per `combine`, every unit at its identity."""
        return [identity_accumulator(c, self.num_units) for c in self.combines]

    def accumulate(
        self,
        units: Columns,
        bucket: Columns,
        index: int,
        accs: list[Any],
        g: Any,
        shared: Columns | None = None,
    ) -> list[Any]:
        """Reduce what one bucket sends into the accumulators.

        Args:
            units: the unit columns.
            bucket: the bucket's columns.
            index: the bucket.
            accs: the accumulators.
            g: the globals.
            shared: the store of shared weights, or None for a network with
                none.

        Returns:
            The accumulators with this bucket's connections folded in. Only
            the runs of the layers that send are read.
        """
        accs = list(accs)
        for accumulate, into, spans in self.sends:
            runs = _bucket_spans(spans, index, bucket)
            if runs:
                accs[into] = accumulate(
                    units,
                    bucket,
                    accs[into],
                    g,
                    None if spans is None else runs,
                    shared,
                )
        return accs

    def send_dense(
        self, units: Columns, arrays: tuple[Columns, ...], level: int, accs: list[Any]
    ) -> list[Any]:
        """Add what every dense block whose sources are on a level sends.

        Going forward a block reads its field at its sources and adds the
        product at its destinations. Going backward it reads at its
        destinations and adds the transposed product at its sources. Either
        way it sends with the bucket of its sources' level.

        Args:
            units: the unit columns.
            arrays: the arrays of every dense block (`NetworkState.dense`).
            level: the level, which is the bucket being sent.
            accs: the accumulators.

        Returns:
            The accumulators with those blocks' products added. Unchanged, and
            nothing traced, for a level no dense block sends from.
        """
        accs = list(accs)
        for block, place, field, into in self.dense:
            if block.level != level:
                continue
            if block.pool is not None:
                accs[into] = self._send_pool(units, block, field, accs[into])
                continue
            w = arrays[place][WEIGHT.name]
            if self.backward:
                g = dense.read(units[field.name], block.dst, block.dst_shape)
                sent, end = dense.product_transpose(block, w, g), block.src
            else:
                column = units[field.name]
                x = dense.constant_sources(block, field, column.dtype)
                if x is None:
                    x = dense.read(column, block.src, block.src_shape)
                sent, end = dense.product(block, w, x), block.dst
            accs[into] = dense.add_into(accs[into], end, sent)
        return accs

    def _send_pool(
        self, units: Columns, block: DenseBlock, field: UnitField[Any], acc: Any
    ) -> Any:
        """Send what a block that is a max pooling sends in this pass.

        Going forward it reads its field at its sources and combines the
        maximum of each window into the accumulator with `max`: its
        destinations reduce with `max`, and a maximum is not added. Going
        backward it adds, at each source, the field at the destinations whose
        maximum that source holds (`dense.pool_transpose`), which is what
        `plastax.policies.MaxPoolBackward` sends on connection rows.

        Args:
            units: the unit columns.
            block: the block, whose `pool` is set.
            field: going forward, the field read at the sources; going
                backward, the field read at the destinations and sent back.
            acc: the accumulator the block sends into.

        Returns:
            The accumulator with what the block sends.
        """
        if not self.backward:
            x = dense.read(units[field.name], block.src, block.src_shape)
            return dense.max_into(acc, block.dst, dense.pool(block, x))
        held = units[ACTIVATION.name]
        x = dense.read(held, block.src, block.src_shape)
        y = dense.read(held, block.dst, block.dst_shape)
        g = dense.read(units[field.name], block.dst, block.dst_shape)
        return dense.add_into(acc, block.src, dense.pool_transpose(block, x, y, g))

    def apply(
        self, units: Columns, accs: list[Any], g: Any, finalize: jax.Array
    ) -> tuple[Columns, list[Any]]:
        """Write the units that are finalized, each by its own policy.

        Args:
            units: the unit columns.
            accs: the accumulators.
            g: the globals.
            finalize: the units to write now.

        Returns:
            The units, and the accumulators reset where a unit was written. A
            unit with no half in the pass is never written.
        """
        accs = list(accs)
        for apply, into, mask in self.applies:
            mine = finalize if mask is None else finalize & mask
            units, accs[into] = apply(units, accs[into], g, mine)
        return units, accs


def resets_written_accumulators() -> bool:
    """Whether a pass resets a unit's accumulator once the unit is written.

    The reset is never read: every pass here starts from fresh accumulators,
    finalizes each unit at most once (a level is visited once, and a pass with
    no levels finalizes once), and drops the accumulators when it ends. The
    only reader of a unit's accumulator is that unit's own apply, kept only
    where the unit is being finalized. So leaving it out changes no result,
    and `tests/interface/test_layer_phases.py` checks that on whole steps.

    Whether it is worth leaving out depends on what the step is compiled for.
    On the CPU the reset is one operation per level and pass, a tenth of a
    narrow network's step. On a GPU, XLA compiles the step into fewer kernels
    with it than without (`benchmarks/results/policy_count.md`).

    Returns:
        False when the step is compiled for the CPU, True otherwise.
    """
    return jax.default_backend() != "cpu"


def _walk_of(pass_: Any, static: NetworkStatic, *, forward: bool) -> _Walk:
    """Build the accumulate and apply functions of a pass.

    Args:
        pass_: the pass (a `plastax.layers._scope.Pass`).
        static: static network configuration.
        forward: whether it is the forward pass; otherwise the backward.

    Returns:
        The pass, ready to run.
    """
    num_units = static.num_units
    build_accumulate = (
        build_forward_accumulate if forward else build_backward_accumulate
    )
    build_apply = build_forward_apply if forward else build_backward_apply
    # Not indices_are_sorted: buckets are laid out source-major (builder,
    # resort), so TO_ID is not sorted, backward's FROM_ID order is broken by
    # dead slots' null targets, and in-place prune and add would break any
    # order anyway; a violated hint is undefined in XLA.
    sends = tuple(
        (
            build_accumulate(
                send.policy,
                pass_.reducer(send.into),
                num_units=num_units,
                indices_are_sorted=False,
                shard_axis=_shard_axis(static),
            ),
            send.into,
            send.spans,
        )
        for send in pass_.sends
    )
    reset = resets_written_accumulators()
    applies = tuple(
        (
            build_apply(scope.policy, num_units=num_units, reset=reset),
            into,
            _scope_mask(scope.spans, num_units),
        )
        for scope, into in pass_.units
    )
    blocks = tuple(
        (static.dense[send.block], send.block, send.field, send.into)
        for send in pass_.dense
    )
    return _Walk(
        tuple(pass_.combines), sends, applies, num_units, blocks, backward=not forward
    )


def _send_bucket(
    pass_: Any,
    walk: _Walk,
    product: Callable[..., jax.Array],
    reduce_shards: Callable[[jax.Array], jax.Array],
    state: NetworkState[Any],
    units_b: Columns,
    bucket: Columns,
    index: int,
    accs: list[Any],
    *,
    rows: ConnField[Any],
    cols: ConnField[Any],
) -> list[Any]:
    """Send one bucket for a whole batch, each connection policy in its own way.

    A policy of the product form is one sparse product over its runs of
    slots, added to the accumulator of the units it is sent to, which is a
    sum. Any other policy is evaluated per connection for each sample, as the
    pass does when it is run sample by sample, and reduced into its own
    accumulator by that accumulator's `combine`. So a pass may hold both: a
    max pooling on rows beside layers that are products.

    Args:
        pass_: the pass.
        walk: the same pass, ready to run.
        product: a `bucket_product`.
        reduce_shards: the reduction of a product over shards.
        state: the network's state, for the globals and the shared weights.
        units_b: the unit columns, with a leading batch axis.
        bucket: the bucket's columns.
        index: the bucket.
        accs: the accumulators, with a leading batch axis.
        rows: the column of the end that receives.
        cols: the column of the end that is read.

    Returns:
        The accumulators with what the bucket sends.
    """
    accs = list(accs)
    for send, (accumulate, into, spans) in zip(pass_.sends, walk.sends, strict=True):
        runs = _bucket_spans(spans, index, bucket)
        if not runs:
            continue
        field = linear_input_field(send.policy, pass_.reducer(into))
        if field is not None:
            sent = _product_over(
                product, bucket, units_b[field.name].T, runs, rows=rows, cols=cols
            )
            if sent is not None:
                accs[into] = accs[into] + reduce_shards(sent.T)
            continue

        def one(
            units: Columns,
            acc: Any,
            accumulate: Callable[..., Any] = accumulate,
            given: Any = None if spans is None else runs,
        ) -> Any:
            return accumulate(units, bucket, acc, state.globals_, given, _store(state))

        accs[into] = jax.vmap(one)(units_b, accs[into])
    return accs


def build_csr_forward[GS](
    net: type[Network[GS]], static: NetworkStatic, *, engine: str = "csr"
) -> Callable[[NetworkState[GS], Columns], Columns]:
    """Batched topological forward with each bucket as one sparse product.

    The level walk of the edge-list forward, but each bucket's accumulation
    is `CSR(bucket) @ X` with X the `(num_units, B)` linear-input column, and
    each level's `apply` is vmapped over the batch. With several connection
    policies, each is a product over its own runs of slots, into the
    accumulator of the units it is sent to. A connection policy that does not
    have the product form is evaluated per connection (`_send_bucket`).

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class; one connection policy of its forward
            pass has the product form (`_has_product`).
        static: static network configuration.
        engine: the bucket product (see `bucket_product`).

    Returns:
        `(state, batched_units) -> batched_units` after the forward.
    """
    pass_ = phase_scopes(net, static).forward
    assert _has_product(pass_)  # only built when a product is to be had
    walk = _walk_of(pass_, static, forward=True)
    num_units = static.num_units
    not_input = ~unit_id_mask(static.input_ids, num_units)
    reduce_shards = _shard_sum(static)
    product = bucket_product(engine, num_units)
    vapply = jax.vmap(walk.apply, in_axes=(0, 0, None, None))
    # A dense block is no bucket's: it sends beside the bucket of its level.
    vsend = jax.vmap(walk.send_dense, in_axes=(0, None, None, 0))

    def forward(state: NetworkState[GS], units_b: Columns) -> Columns:
        level = state.units[LEVEL.name]
        batch = next(iter(units_b.values())).shape[0]
        accs = _batched_identities(walk, batch)
        for level_idx, bucket in enumerate(state.conns):
            accs = _send_bucket(
                pass_,
                walk,
                product,
                reduce_shards,
                state,
                units_b,
                bucket,
                level_idx,
                accs,
                rows=TO_ID,
                cols=FROM_ID,
            )
            accs = vsend(units_b, state.dense, level_idx, accs)
            finalize = (level == level_idx + 1) & not_input
            units_b, accs = vapply(units_b, accs, state.globals_, finalize)
        return units_b

    return forward


def _run_applies(
    pass_: Any, static: NetworkStatic
) -> dict[int, list[tuple[Any, int, int]]] | None:
    """Sort a pass's unit policies by the level and the run they write.

    Args:
        pass_: the pass.
        static: static network configuration, whose `unit_runs` is set.

    Returns:
        For each level, in the order of `pass_.units`: the policy, the
        accumulator it reads and the run it writes, for every run of that
        level that holds no input and is inside the policy's units. None when
        a policy's units cover part of a run: such a run is not written as one
        array.
    """
    runs = static.unit_runs
    assert runs is not None  # the callers checked
    inputs = set(static.input_ids)
    by_level: dict[int, list[tuple[Any, int, int]]] = {}
    for scope, into in pass_.units:
        for k, level in enumerate(runs.levels):
            start, stop = runs.bounds[k], runs.bounds[k + 1]
            if scope.spans is not None:
                inside = any(a <= start and stop <= b for a, b in scope.spans)
                if not inside and any(a < stop and start < b for a, b in scope.spans):
                    return None
                if not inside:
                    continue
            if start not in inputs:
                by_level.setdefault(level, []).append((scope.policy, into, k))
    return by_level


def runs_dense_forward(net: type[Network[Any]], static: NetworkStatic) -> bool:
    """Whether a network's forward pass can hold its unit columns by their runs.

    Args:
        net: the network's trait class.
        static: static network configuration.

    Returns:
        True when the network has runs of units (`NetworkStatic.unit_runs`: no
        block on connection rows, every end of a block one whole run) and
        every unit policy of its forward pass applies to whole runs.
    """
    if static.unit_runs is None:
        return False
    return _run_applies(phase_scopes(net, static).forward, static) is not None


class _Split(dict[str, Any]):
    """Unit columns held by their runs, each cut the first time it is asked for."""

    def __init__(self, units: Columns, runs: Any) -> None:
        super().__init__()
        self._units, self._runs = units, runs

    def __missing__(self, name: str) -> Any:
        self[name] = dense.split(self._units[name], self._runs)
        return self[name]


class _Joined(dict[str, Any]):
    """Unit columns whole, each put together the first time it is asked for."""

    def __init__(self, parts: _Split) -> None:
        super().__init__()
        self._parts = parts

    def __missing__(self, name: str) -> Any:
        self[name] = dense.join(self._parts[name])
        return self[name]


def _no_runs(net: type[Network[Any]], what: str) -> ValueError:
    return ValueError(
        f"{net.__name__} has no runs of units to hold its {what} by: it has a "
        f"layer on connection rows, a layer whose end is not one run of "
        f"consecutive units, or a unit policy over part of a run."
    )


def _dense_pass(
    pass_: Any, static: NetworkStatic, *, forward: bool
) -> Callable[[_Split, tuple[Columns, ...], Any], None] | None:
    """One pass of a network with no connection rows, on columns held by runs.

    Args:
        pass_: the pass.
        static: static network configuration, whose `unit_runs` is set.
        forward: whether it is the forward pass; otherwise the backward.

    Returns:
        `(parts, arrays, g) -> None`, which runs the pass for one sample and
        leaves what it wrote in `parts`: the level walk of `build_csr_forward`
        or `build_csr_backward`. None when a unit policy of the pass covers
        part of a run.
    """
    runs = static.unit_runs
    assert runs is not None  # the callers checked
    applies = _run_applies(pass_, static)
    if applies is None:
        return None
    blocks = tuple(
        (static.dense[send.block], send.block, send.field, send.into)
        for send in pass_.dense
    )
    combines = tuple(pass_.combines)
    sizes = [b - a for a, b in zip(runs.bounds[:-1], runs.bounds[1:], strict=True)]
    names = [spec.name for spec in static.unit_fields]
    num_levels = len(static.level_capacities)

    def apply_level(parts: _Split, accs: list[Any], level: int, g: Any) -> None:
        """Write the units of one level, run by run, each by its policy."""
        for policy, into, k in applies.get(level, ()):
            own = {name: parts[name][k] for name in names}
            whole = _Joined(parts)

            def per_unit(
                i: jax.Array,
                mine: Columns,
                acc_i: Any,
                policy: Any = policy,
                whole: _Joined = whole,
            ) -> dict[str, jax.Array]:
                idx = UnitIdx(i)
                view = UnitView(whole, _own=(idx, mine))
                return dict(policy.apply(view, idx, g, acc_i).fields)

            ids = jnp.arange(runs.bounds[k], runs.bounds[k + 1])
            writes = jax.vmap(per_unit)(ids, own, accs[into][k])
            for name, written in writes.items():
                held = parts[name]
                parts[name] = (
                    *held[:k],
                    written.astype(held[k].dtype),
                    *held[k + 1 :],
                )

    def send(
        parts: _Split, arrays: tuple[Columns, ...], accs: list[Any], level: int
    ) -> None:
        """Add what every block whose sources are on a level sends."""
        for block, place, field, into in blocks:
            if block.level != level:
                continue
            src, dst = block.src, block.dst
            assert isinstance(src, UnitRun) and isinstance(dst, UnitRun)
            if forward:
                x = dense.constant_sources(block, field, ACTIVATION.dtype)
                if x is None:
                    x = dense.read_part(parts[field.name], runs, src, block.src_shape)
                if block.pool is not None:
                    pooled = dense.pool(block, x)
                    accs[into] = dense.max_part(accs[into], runs, dst, pooled)
                else:
                    sent = dense.product(block, arrays[place][WEIGHT.name], x)
                    accs[into] = dense.add_part(accs[into], runs, dst, sent)
                continue
            got = dense.read_part(parts[field.name], runs, dst, block.dst_shape)
            if block.pool is not None:
                held = parts[ACTIVATION.name]
                x = dense.read_part(held, runs, src, block.src_shape)
                y = dense.read_part(held, runs, dst, block.dst_shape)
                sent = dense.pool_transpose(block, x, y, got)
            else:
                sent = dense.product_transpose(block, arrays[place][WEIGHT.name], got)
            accs[into] = dense.add_part(accs[into], runs, src, sent)

    def run(parts: _Split, arrays: tuple[Columns, ...], g: Any) -> None:
        accs: list[Any] = [
            tuple(identity_accumulator(combine, size) for size in sizes)
            for combine in combines
        ]
        if forward:
            for level in range(num_levels):
                send(parts, arrays, accs, level)
                apply_level(parts, accs, level + 1, g)
            return
        # The deepest level has nothing sent back to it: it starts the pass.
        apply_level(parts, accs, num_levels, g)
        for level in range(num_levels - 1, 0, -1):
            send(parts, arrays, accs, level)
            apply_level(parts, accs, level, g)

    return run


def _joined_columns(units: Columns, parts: _Split) -> Columns:
    """The columns of a sample after its passes: a column none wrote, as it came."""
    return {
        name: dense.join(parts[name]) if name in parts else column
        for name, column in units.items()
    }


def build_dense_forward[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Callable[[NetworkState[GS], Columns], Columns]:
    """Batched forward of a network with no connection rows, run by run.

    The level walk of `build_csr_forward`, with each unit column held as one
    array for each run of units (`NetworkStatic.unit_runs`) in place of one
    array over every unit. A block reads its sources as a run's array and adds
    its product to its destinations' run of the accumulator. A unit policy is
    mapped over the units of each run it writes, on that run's accumulator.
    So nothing is written into a column of every unit and nothing is selected
    from one: the pass is the chain of products and applies a network written
    as a function is.

    The columns it returns are those of `build_csr_forward`
    (`tests/interface/test_dense_walk.py`). A unit policy is called as it is
    there: with the unit's id, and a view in which a read at that id is the
    unit's own value and any other read is of the whole column.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class.
        static: static network configuration, for which `runs_dense_forward`
            holds.

    Returns:
        `(state, batched_units) -> batched_units` after the forward.

    Raises:
        ValueError: `runs_dense_forward` does not hold for the network.
    """
    runs = static.unit_runs
    run = (
        None
        if runs is None
        else _dense_pass(phase_scopes(net, static).forward, static, forward=True)
    )
    if runs is None or run is None:
        raise _no_runs(net, "forward pass")

    def one(units: Columns, arrays: tuple[Columns, ...], g: Any) -> Columns:
        parts = _Split(units, runs)
        run(parts, arrays, g)
        return _joined_columns(units, parts)

    def forward(state: NetworkState[GS], units_b: Columns) -> Columns:
        return jax.vmap(one, in_axes=(0, None, None))(
            units_b, state.dense, state.globals_
        )

    return forward


def runs_dense_backward(net: type[Network[Any]], static: NetworkStatic) -> bool:
    """Whether a network's backward pass can hold its unit columns by their runs.

    Args:
        net: the network's trait class.
        static: static network configuration.

    Returns:
        As `runs_dense_forward`, for the backward pass. False for a network
        with no backward pass.
    """
    pass_ = phase_scopes(net, static).backward
    if static.unit_runs is None or pass_ is None:
        return False
    return _run_applies(pass_, static) is not None


def build_dense_backward[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Callable[[NetworkState[GS], Columns], Columns]:
    """Batched backward of a network with no connection rows, run by run.

    The level walk of `build_csr_backward` on columns held by their runs, as
    `build_dense_forward` is that of `build_csr_forward`: a block reads its
    field at its destinations' run and adds the transposed product to its
    sources' run of the accumulator.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class.
        static: static network configuration, for which `runs_dense_backward`
            holds.

    Returns:
        `(state, batched_units) -> batched_units` after the backward.

    Raises:
        ValueError: `runs_dense_backward` does not hold for the network.
    """
    runs = static.unit_runs
    pass_ = phase_scopes(net, static).backward
    run = (
        None
        if runs is None or pass_ is None
        else _dense_pass(pass_, static, forward=False)
    )
    if runs is None or run is None:
        raise _no_runs(net, "backward pass")

    def one(units: Columns, arrays: tuple[Columns, ...], g: Any) -> Columns:
        parts = _Split(units, runs)
        run(parts, arrays, g)
        return _joined_columns(units, parts)

    def backward(state: NetworkState[GS], units_b: Columns) -> Columns:
        return jax.vmap(one, in_axes=(0, None, None))(
            units_b, state.dense, state.globals_
        )

    return backward


def _dense_loss(
    net: type[Network[Any]], static: NetworkStatic
) -> Callable[[_Split, jax.Array, Any], jax.Array]:
    """The loss of a network with no connection rows, on columns held by runs.

    What `_build_loss_phase` does on whole columns. When the outputs are one
    whole run, the policy's read of every output (`UnitView.gather` with the
    ids it was handed) is that run's array and its seed is written as that
    run's array of the seed column. Otherwise the columns it reads are put
    together and the seed column is written whole and cut again.

    Args:
        net: the network's trait class, which declares a loss.
        static: static network configuration, whose `unit_runs` is set.

    Returns:
        `(parts, targets, g) -> value` for one sample, leaving the seed in
        `parts`.
    """
    loss = net.loss
    runs = static.unit_runs
    assert loss is not None and runs is not None  # the caller checked
    ids = static.output_ids
    output_ids = jnp.asarray(ids, dtype=jnp.int32)
    seed_name = loss.seed_field.name
    names = [spec.name for spec in static.unit_fields]
    spans = list(zip(runs.bounds[:-1], runs.bounds[1:], strict=True))
    consecutive = len(ids) > 0 and tuple(ids) == tuple(range(ids[0], ids[-1] + 1))
    place = (
        spans.index((ids[0], ids[-1] + 1))
        if consecutive and (ids[0], ids[-1] + 1) in spans
        else None
    )

    def calculate(parts: _Split, targets: jax.Array, g: Any) -> jax.Array:
        whole = _Joined(parts)
        if place is None:
            value, seed = loss.calculate_loss(UnitView(whole), output_ids, targets, g)
            column = dense.set_at(whole[seed_name], ids, seed)
            parts[seed_name] = dense.split(column, runs)
            return value
        own = {name: parts[name][place] for name in names}
        view = UnitView(whole, _own=(output_ids, own))
        value, seed = loss.calculate_loss(view, output_ids, targets, g)
        held = parts[seed_name]
        parts[seed_name] = (
            *held[:place],
            jnp.asarray(seed).astype(held[place].dtype),
            *held[place + 1 :],
        )
        return value

    return calculate


def build_dense_passes[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Callable[[NetworkState[GS], Columns, StepInputs], tuple[Columns, jax.Array]]:
    """The forward pass, the loss and the backward pass of a batch, run by run.

    The three of them on columns held by their runs, one after the other, with
    the columns put together once at the end: what `build_dense_forward`, the
    loss phase and `build_dense_backward` give in turn, without a column of
    every unit between them. The loss is left out for a network with none, and
    the backward pass for a network with none.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class.
        static: static network configuration, for which `runs_dense_forward`
            holds, and `runs_dense_backward` if the network has a backward
            pass.

    Returns:
        `(state, batched_units, inputs) -> (batched_units, losses)`: the unit
        columns after the passes, and each sample's loss (zeros for a network
        with no loss).

    Raises:
        ValueError: one of the two does not hold for the network.
    """
    runs = static.unit_runs
    scopes = phase_scopes(net, static)
    forward = (
        None if runs is None else _dense_pass(scopes.forward, static, forward=True)
    )
    if runs is None or forward is None:
        raise _no_runs(net, "forward pass")
    backward = None
    if scopes.backward is not None:
        backward = _dense_pass(scopes.backward, static, forward=False)
        if backward is None:
            raise _no_runs(net, "backward pass")
    loss = _dense_loss(net, static) if net.loss is not None else None

    def one(
        units: Columns, targets: jax.Array | None, arrays: tuple[Columns, ...], g: Any
    ) -> tuple[Columns, jax.Array]:
        parts = _Split(units, runs)
        forward(parts, arrays, g)
        value = jnp.float32(0.0)
        if loss is not None:
            # StepInputs.targets is None only when the network has no loss.
            assert targets is not None
            value = loss(parts, targets, g)
        if backward is not None:
            backward(parts, arrays, g)
        return _joined_columns(units, parts), value

    def passes(
        state: NetworkState[GS], units_b: Columns, inputs: StepInputs
    ) -> tuple[Columns, jax.Array]:
        if inputs.targets is None:
            return jax.vmap(lambda u: one(u, None, state.dense, state.globals_))(
                units_b
            )
        return jax.vmap(one, in_axes=(0, 0, None, None))(
            units_b, inputs.targets, state.dense, state.globals_
        )

    return passes


def build_csr_backward[GS](
    net: type[Network[GS]], static: NetworkStatic, *, engine: str = "csr"
) -> Callable[[NetworkState[GS], Columns], Columns]:
    """Batched topological backward with each bucket as one sparse product.

    Mirrors `_build_backward_topological_phase` (reverse level walk, the top
    level primed from the identity), accumulating `CSR^T(bucket) @ G` with G
    the `(num_units, B)` linear-input column read at the destinations.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class; one connection policy of its backward
            pass has the product form (`_has_product`).
        static: static network configuration.
        engine: the bucket product (see `bucket_product`).

    Returns:
        `(state, batched_units) -> batched_units` after the backward.
    """
    pass_ = phase_scopes(net, static).backward
    assert pass_ is not None and _has_product(pass_)
    walk = _walk_of(pass_, static, forward=False)
    num_units = static.num_units
    num_levels = len(static.level_capacities)
    not_input = ~unit_id_mask(static.input_ids, num_units)
    vapply = jax.vmap(walk.apply, in_axes=(0, 0, None, None))
    # A dense block is no bucket's: it sends beside the bucket of its level.
    vsend = jax.vmap(walk.send_dense, in_axes=(0, None, None, 0))
    reduce_shards = _shard_sum(static)
    product = bucket_product(engine, num_units)

    def backward(state: NetworkState[GS], units_b: Columns) -> Columns:
        level = state.units[LEVEL.name]
        batch = next(iter(units_b.values())).shape[0]
        accs = _batched_identities(walk, batch)
        units_b, accs = vapply(
            units_b, accs, state.globals_, (level == num_levels) & not_input
        )
        for level_idx in range(num_levels - 1, 0, -1):
            bucket = state.conns[level_idx]
            accs = _send_bucket(
                pass_,
                walk,
                product,
                reduce_shards,
                state,
                units_b,
                bucket,
                level_idx,
                accs,
                rows=FROM_ID,
                cols=TO_ID,
            )
            accs = vsend(units_b, state.dense, level_idx, accs)
            finalize = (level == level_idx) & not_input
            units_b, accs = vapply(units_b, accs, state.globals_, finalize)
        return units_b

    return backward


def _shard_axis(static: NetworkStatic) -> str | None:
    """Return the Scheme-A mesh axis name, or None when unsharded."""
    return static.sharding.axis_name if static.sharding is not None else None


def _build_forward_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    if net.propagation is Propagation.PIPELINE:
        # level_capacities is a 1-tuple -- the single flat bucket is
        # state.conns[0]: no level structure, one hop per step, every unit
        # but the inputs written. An input keeps what the step's input
        # scatter wrote.
        walk = _walk_of(phase_scopes(net, static).forward, static, forward=True)
        not_input = ~unit_id_mask(static.input_ids, static.num_units)

        def forward_phase(
            state: NetworkState[GS], inputs: StepInputs
        ) -> tuple[NetworkState[GS], Float[Array, ""]]:
            del inputs
            g = state.globals_
            accs = walk.accumulate(
                state.units, state.conns[0], 0, walk.identities(), g, _store(state)
            )
            new_units, _ = walk.apply(state.units, accs, g, not_input)
            return dataclasses.replace(state, units=new_units), jnp.float32(0.0)

        return forward_phase

    return _build_forward_topological_phase(net, static)


def _build_forward_topological_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    """Level walk over source-level buckets, in order from 0 to num_levels-1.

    One accumulate call per bucket, combined into a carried accumulator
    (sweep.build_forward_accumulate) so a unit's contributions from every
    earlier bucket survive even if its incoming edges are not all in the
    immediately preceding bucket (a skip connection sources from an
    earlier level still). A unit is only finalized
    (sweep.build_forward_apply, write + accumulator reset) once every
    bucket that could feed it has been accumulated -- which for a
    level-`level_idx + 1` unit is exactly buckets `0..level_idx`, i.e.
    right after bucket `level_idx` is processed, since no edge sources
    from a level at or above its own destination's level (the leveling
    invariant).

    With several policies (`phase_scopes`) there is one accumulator for each
    distinct `combine`: each connection policy is reduced, over the runs of
    its own layers, into the accumulator of the units it is sent to, and each
    unit policy writes its own units from its accumulator. A unit with no
    forward half is never written and keeps its activation.
    """
    num_levels = len(static.level_capacities)
    walk = _walk_of(phase_scopes(net, static).forward, static, forward=True)
    not_input = ~unit_id_mask(static.input_ids, static.num_units)

    def forward_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        units, g = state.units, state.globals_
        unit_level = units[LEVEL.name]
        accs = walk.identities()
        for level_idx in range(num_levels):
            accs = walk.accumulate(
                units, state.conns[level_idx], level_idx, accs, g, _store(state)
            )
            accs = walk.send_dense(units, state.dense, level_idx, accs)
            finalize = (unit_level == level_idx + 1) & not_input
            units, accs = walk.apply(units, accs, g, finalize)
        return dataclasses.replace(state, units=units), jnp.float32(0.0)

    return forward_phase


def _build_backward_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    if net.propagation is Propagation.PIPELINE:
        # No level structure, one flat bucket, every unit Applied
        # unconditionally, inputs included.
        pass_ = phase_scopes(net, static).backward
        assert pass_ is not None  # only built when some unit has a backward half
        walk = _walk_of(pass_, static, forward=False)
        everyone = jnp.ones((static.num_units,), dtype=jnp.bool_)

        def backward_phase(
            state: NetworkState[GS], inputs: StepInputs
        ) -> tuple[NetworkState[GS], Float[Array, ""]]:
            del inputs
            g = state.globals_
            accs = walk.accumulate(
                state.units, state.conns[0], 0, walk.identities(), g, _store(state)
            )
            new_units, _ = walk.apply(state.units, accs, g, everyone)
            return dataclasses.replace(state, units=new_units), jnp.float32(0.0)

        return backward_phase

    return _build_backward_topological_phase(net, static)


def _build_backward_topological_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    """Reverse level walk, from bucket num_levels down to bucket 1.

    Bucket `level_idx` holds edges sourced at level_idx; backward
    accumulates into the source, so accumulating bucket `level_idx` is
    exactly what completes a level-`level_idx` unit's accumulator (every
    outgoing edge of a level-`level_idx` unit sources at level_idx, by
    definition of the bucketing -- unlike forward, there is no
    cross-bucket spread on the finalizing side). Walking buckets
    high-to-low is what guarantees a bucket's Map (which reads
    destination-side state, at a strictly higher level) only ever runs
    after that destination has already been finalized.

    The top level (== num_levels) has no source-level bucket of its own,
    since no edge sources from the deepest level -- that would need a
    destination one level deeper still -- so it is primed directly from
    the identity accumulator before the bucket loop, picking up only
    whatever an earlier phase (e.g. loss) wrote into unit columns
    Map/Apply itself read.

    The loop stops at bucket 1, never touching bucket 0 (input units' own
    outgoing edges): input units are excluded from `finalize` exactly like
    forward, so accumulating bucket 0 would only feed an accumulator that
    is never read.

    With several policies (`phase_scopes`) the pass is run as the forward one
    is: an accumulator for each distinct `combine`, each connection policy
    reduced over its own layers' runs into the accumulator of the units it is
    sent back to, and each unit policy writing its own units. With no
    connection that sends back, each unit is handed the identity of its
    accumulator.
    """
    num_levels = len(static.level_capacities)
    pass_ = phase_scopes(net, static).backward
    assert pass_ is not None  # only built when some unit has a backward half
    walk = _walk_of(pass_, static, forward=False)
    not_input = ~unit_id_mask(static.input_ids, static.num_units)

    def backward_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        units, g = state.units, state.globals_
        unit_level = units[LEVEL.name]
        accs = walk.identities()
        units, accs = walk.apply(units, accs, g, (unit_level == num_levels) & not_input)
        for level_idx in range(num_levels - 1, 0, -1):
            accs = walk.accumulate(
                units, state.conns[level_idx], level_idx, accs, g, _store(state)
            )
            accs = walk.send_dense(units, state.dense, level_idx, accs)
            finalize = (unit_level == level_idx) & not_input
            units, accs = walk.apply(units, accs, g, finalize)
        return dataclasses.replace(state, units=units), jnp.float32(0.0)

    return backward_phase


def _build_loss_phase[GS](net: type[Network[GS]], static: NetworkStatic) -> Phase[GS]:
    loss = net.loss
    assert loss is not None  # build_phases only calls this when set
    # One call over the whole output set: the policy returns the scalar loss
    # and the (num_outputs,) seed, and the seed lands in its declared column
    # with one scatter. Trace and compile cost stay independent of the output
    # count, which matters for extreme multi-label classification (10^5-10^6
    # output units).
    output_ids = jnp.asarray(static.output_ids, dtype=jnp.int32)
    seed_name = loss.seed_field.name

    def loss_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        # StepInputs.targets is None only when net.loss is None (phases.py
        # docstring); build_phases only reaches here when net.loss is set.
        assert inputs.targets is not None
        value, seed = loss.calculate_loss(
            UnitView(state.units), output_ids, inputs.targets, state.globals_
        )
        units = dict(state.units)
        units[seed_name] = dense.set_at(units[seed_name], static.output_ids, seed)
        return dataclasses.replace(state, units=units), value

    return loss_phase


def _build_reset_global_phase[GS](net: type[Network[GS]]) -> Phase[GS]:
    reset_global = net.reset_global
    assert reset_global is not None  # build_phases only calls this when set

    def reset_global_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        new_globals = reset_global.reset(state.globals_)
        return dataclasses.replace(state, globals_=new_globals), jnp.float32(0.0)

    return reset_global_phase


def build_update_unit_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    """Write every live unit's update, inputs and outputs included.

    `update_unit.update` is vmapped over every unit slot against the
    pre-phase unit columns (no unit sees another's write of this phase), and
    each written column is merged back where the slot holds a live unit
    (`state.live_unit_mask`; every slot without a unit capacity).

    When the update applies to some layers only (`phase_scopes`), it is
    vmapped over those layers' unit ids and nothing is computed for the rest.
    Several updates, each on its own layers, are each run over their own
    units; no unit sees a write of this phase, whichever policy made it.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class, supplying the update_unit policy.
        static: static network configuration giving the arena shapes.

    Returns:
        The update_unit phase function.
    """
    scopes = phase_scopes(net, static).update_unit
    assert scopes  # build_phases only calls this when set
    whole = ((0, static.num_units),)

    def update_unit_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        u_view = UnitView(state.units)
        g = state.globals_

        live = live_unit_mask(state.units)
        units = dict(state.units)
        # Each policy over its own units; all read the units as they were
        # before the phase.
        for scope in scopes:
            uu = scope.policy

            def one(i: jax.Array, uu: Any = uu) -> dict[str, jax.Array]:
                # UnitWrite is not pytree-registered; vmap carries its fields.
                return dict(uu.update(u_view, UnitIdx(i), g).fields)

            for span in whole if scope.spans is None else scope.spans:
                writes = jax.vmap(one)(jnp.arange(*span, dtype=jnp.int32))
                for name, written in writes.items():
                    written = written.astype(units[name].dtype)
                    if live is not None:
                        written = jnp.where(
                            cut(live, span), written, cut(units[name], span)
                        )
                    units[name] = put(units[name], span, written)
        return dataclasses.replace(state, units=units), jnp.float32(0.0)

    return update_unit_phase


def build_update_conn_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    """Update every live connection: a contribution each, then one step each.

    `state.conns` is swept bucket by bucket (a 1-tuple in PIPELINE, one per
    source level in TOPOLOGICAL): unlike forward/backward, this phase has no
    level structure of its own. Every connection's `contribution` and `step`
    read the state as it was before the phase; an UpdateConnPolicy writes only
    a ConnWrite for its own connection, so no connection sees another's write.

    When the update applies to some layers only (`phase_scopes`), the sweep
    covers those layers' runs of slots: a bucket with none is left alone, and
    a connection is still given its slot in the bucket. Several updates, each
    on its own layers, run one after another; their runs do not overlap, so
    the order does not matter.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class, supplying the update_conn policy.
        static: static network configuration giving the arena shapes.

    Returns:
        The update_conn phase function.
    """
    scopes = phase_scopes(net, static).update_conn
    assert scopes  # build_phases only calls this when set
    sweeps = [(build_conn_update(scope.policy), scope.spans) for scope in scopes]

    def update_conn_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        units, g = state.units, state.globals_
        conns = state.conns
        if state.shared:
            # A network that shares weights: the uses of a weight are reduced
            # across the buckets before any step is taken.
            shared = state.shared
            num_shared = next(iter(shared.values())).shape[0]
            for scope in scopes:
                policy = scope.policy
                runs = _update_runs(conns, scope.spans)
                parts = _contributions(policy, units, conns, shared, g, runs)
                totals = reduce_uses_by_weight(
                    policy.combine, parts, conns, runs, num_shared
                )
                conns, shared = _step_shared(
                    policy, conns, shared, g, runs, parts, totals
                )
            state = dataclasses.replace(state, conns=conns, shared=shared)
            return state, jnp.float32(0.0)
        for sweep, spans in sweeps:
            conns = tuple(
                _swept(sweep, units, bucket, g, spans, index)
                for index, bucket in enumerate(conns)
            )
        return dataclasses.replace(state, conns=conns), jnp.float32(0.0)

    return update_conn_phase


def build_prune_unit_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    """Permanently prune the units the predicate selects.

    `prune_unit.predicate` is vmapped over every unit slot against the
    pre-phase state, and a unit is pruned when it selects it, it is live, and
    it is neither an input nor an output unit (those are exempt, whatever the
    predicate says). A pruned unit is marked `PRUNED` and every other column
    is reset to its declared default, except `LEVEL`, which it keeps. Every
    connection with a pruned endpoint is tombstoned in the same phase. The
    phase leaves `needs_resort` alone, as connection pruning does: removing
    edges never breaks the leveling invariant, and the next resort recomputes
    the levels from the live edges.

    When the pruning applies to some layers only (`phase_scopes`), the
    predicate is evaluated for those layers' units alone. The connections of a
    pruned unit are still tombstoned in every bucket: they belong to the
    layers before and after it.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class, supplying the prune_unit policy.
        static: static network configuration giving the unit count, the I/O
            ids and the unit column defaults.

    Returns:
        The prune_unit phase function.
    """
    scopes = phase_scopes(net, static).prune_unit
    assert scopes  # build_phases only calls this when set
    num_units = static.num_units
    exempt = unit_id_mask(static.input_ids + static.output_ids, num_units)
    defaults = {
        spec.name: np.asarray(spec.default, dtype=spec.dtype)
        for spec in static.unit_fields
        if spec.name not in (LEVEL.name, PRUNED.name)
    }

    def prune_unit_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        u_view = UnitView(state.units)
        g = state.globals_

        # Each policy tests its own units; what they select is joined.
        selected = jnp.zeros((num_units,), jnp.bool_)
        for scope in scopes:
            pu = scope.policy

            def one(i: jax.Array, pu: Any = pu) -> jax.Array:
                return jnp.asarray(pu.predicate(u_view, UnitIdx(i), g), jnp.bool_)

            for span in ((0, num_units),) if scope.spans is None else scope.spans:
                tested = jax.vmap(one)(jnp.arange(*span, dtype=jnp.int32))
                selected = put(selected, span, tested)
        pruned = state.units[PRUNED.name]
        doomed = selected & ~pruned & ~exempt
        units = dict(state.units)
        for name, default in defaults.items():
            units[name] = jnp.where(doomed, default, units[name])
        units[PRUNED.name] = pruned | doomed

        def kill_incident(bucket: Columns) -> Columns:
            incident = doomed[bucket[FROM_ID.name]] | doomed[bucket[TO_ID.name]]
            return {**bucket, DEAD.name: bucket[DEAD.name] | incident}

        conns = tuple(kill_incident(bucket) for bucket in state.conns)
        new_state = dataclasses.replace(state, units=units, conns=conns)
        return new_state, jnp.float32(0.0)

    return prune_unit_phase


def build_add_unit_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    """Place each spawning unit's child in the lowest free slot left.

    `add_unit.spawn` is vmapped over every unit slot against the pre-phase
    state; a slot is a parent when it holds a live unit and its rule spawns.
    The parents are ranked by ascending id and the k-th takes the k-th lowest
    free slot, the free slots being every slot marked `PRUNED` at the start of
    the phase (those pruned earlier in the step included, the never-allocated
    ones above them last). A parent ranked past the last free slot is dropped
    and raises `unit_overflow`. A child is not a parent: the parents are
    fixed before any child is placed.

    A child slot is reset to its column defaults, marked live, and given the
    level ``clamp(level(parent) + offset, 1, max_levels - 1)``; then
    `add_unit.init` is vmapped over the slots against that state and its
    writes land on the child slots only. The phase sets `units_added` and
    `unit_overflow` and leaves `needs_resort` alone: a child has no edges, so
    the leveling invariant holds, and the next resort recomputes its level
    from the live edges. With `structural_interval` > 1 it runs only on steps
    where ``step % interval == 0``, and the skipped steps read 0 units added
    and no overflow.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class, supplying the add_unit policy, the
            level bound and the structural interval.
        static: static network configuration giving the unit count and the
            unit column defaults.

    Returns:
        The add_unit phase function.
    """
    au = net.resolved().grow_unit
    assert au is not None  # build_phases only calls this when set
    num_units = static.num_units
    max_level = int(net.max_levels) - 1
    interval = int(getattr(net, "structural_interval", 1))
    defaults = {
        spec.name: np.asarray(spec.default, dtype=spec.dtype)
        for spec in static.unit_fields
        if spec.name not in (LEVEL.name, PRUNED.name)
    }
    slots = jnp.arange(num_units, dtype=jnp.int32)

    def add_unit_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        g = state.globals_
        pre = UnitView(state.units)

        def spawn_one(i: jax.Array) -> tuple[jax.Array, jax.Array]:
            wants, offset = au.spawn(pre, UnitIdx(i), g)
            return jnp.asarray(wants, jnp.bool_), jnp.asarray(offset, jnp.int32)

        wants, offset = jax.vmap(spawn_one)(slots)
        free = state.units[PRUNED.name]
        parent = wants & ~free
        # The k-th parent (ascending id) takes the k-th free slot (ascending).
        rank = jnp.cumsum(parent, dtype=jnp.int32) - jnp.int32(1)
        free_ids = jnp.nonzero(free, size=num_units, fill_value=num_units)[0]
        num_free = jnp.sum(free, dtype=jnp.int32)
        placed = parent & (rank < num_free)
        child_id = jnp.where(placed, free_ids[jnp.clip(rank, 0, num_units - 1)], -1)
        # parent_of[c] is the parent of child slot c, or -1; dropped parents
        # scatter to the out-of-range index and are discarded.
        parent_of = (
            jnp.full((num_units,), -1, jnp.int32)
            .at[jnp.where(placed, child_id, num_units)]
            .set(slots, mode="drop")
        )
        is_child = parent_of >= 0
        src = jnp.maximum(parent_of, 0)

        units = dict(state.units)
        for name, default in defaults.items():
            units[name] = jnp.where(is_child, default, units[name])
        level = units[LEVEL.name]
        child_level = jnp.clip(
            level[src].astype(jnp.int32) + offset[src], 1, max_level
        ).astype(level.dtype)
        units[LEVEL.name] = jnp.where(is_child, child_level, level)
        units[PRUNED.name] = free & ~is_child

        seeded = UnitView(units)

        def init_one(c: jax.Array, p: jax.Array) -> dict[str, jax.Array]:
            # UnitWrite is not pytree-registered; vmap carries its fields.
            return dict(au.init(seeded, UnitIdx(c), UnitIdx(p), g).fields)

        writes = jax.vmap(init_one)(slots, src)
        for name, written in writes.items():
            units[name] = jnp.where(
                is_child, written.astype(units[name].dtype), units[name]
            )
        new_state = dataclasses.replace(
            state,
            units=units,
            units_added=jnp.sum(placed, dtype=jnp.int32),
            unit_overflow=jnp.any(parent & ~placed),
        )
        return new_state, jnp.float32(0.0)

    if interval == 1:
        return add_unit_phase

    def gated_add_unit_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        fire = (state.step % jnp.int32(interval)) == jnp.int32(0)

        def skip(
            st: NetworkState[GS], _: StepInputs
        ) -> tuple[NetworkState[GS], Float[Array, ""]]:
            return (
                dataclasses.replace(
                    st, units_added=jnp.int32(0), unit_overflow=jnp.bool_(False)
                ),
                jnp.float32(0.0),
            )

        out: tuple[NetworkState[GS], Float[Array, ""]] = jax.lax.cond(
            fire, add_unit_phase, skip, state, inputs
        )
        return out

    gated_add_unit_phase.__name__ = "add_unit_phase"
    return gated_add_unit_phase


def build_prune_conn_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    """Tombstone write: vmap the prune predicate over every conn row.

    vmap's `prune_conn.predicate` runs over every conn row of every
    bucket, OR-ing the result into that bucket's own `dead` column.
    Static shapes, no resort, no counter -- live counts stay derived
    (`state.live_conn_count`, `sum(~dead)`).

    Already-dead rows are not skipped before evaluating the predicate
    (vmap forbids data-dependent control flow), but this is harmless:
    `dead[i] | predicate(...)` is `True` regardless of the (possibly
    meaningless) predicate result whenever `dead[i]` already is, so
    evaluating every row unconditionally and OR-merging is equivalent to
    skipping already-dead rows first.

    When the pruning applies to some layers only (`phase_scopes`), the
    predicate runs over those layers' runs of slots and no other connection
    is tested.

    A policy that declares `per = "weight"` removes a shared weight at all its
    uses (`prune_weights`); it is run after the policies that test each use.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class, supplying the prune_conn policy.
        static: static network configuration (unused directly, kept for
            signature symmetry with the other phase builders).

    Returns:
        The prune_conn phase function.
    """
    scopes = phase_scopes(net, static).prune_conn
    assert scopes  # build_phases only calls this when set

    def prune_conn_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        u_view = UnitView(state.units)
        g = state.globals_

        def prune_bucket(bucket_conns: Columns, index: int) -> Columns:
            # With the store: a predicate that reads a field of a shared weight
            # sees the weight's value through every use of it.
            c_view = ConnView(bucket_conns, _store(state))
            dead = bucket_conns[DEAD.name]
            tested = False
            # Each policy tests its own runs of the bucket. One that removes
            # whole weights is run below, over all the buckets at once.
            for scope in scopes:
                pc = scope.policy
                if prunes_per_weight(pc):
                    continue

                def per_conn(cid: jax.Array, pc: Any = pc) -> jax.Array:
                    return jnp.asarray(pc.predicate(u_view, c_view, ConnIdx(cid), g))

                for span in _bucket_spans(scope.spans, index, bucket_conns):
                    # Each connection is given its slot in the bucket.
                    should_die = jax.vmap(per_conn)(jnp.arange(*span, dtype=jnp.int32))
                    dead = put(dead, span, cut(dead, span) | should_die)
                    tested = True
            if not tested:
                return bucket_conns
            new_bucket: Columns = dict(bucket_conns)
            new_bucket[DEAD.name] = dead
            return new_bucket

        new_conns = tuple(
            prune_bucket(bucket, index) for index, bucket in enumerate(state.conns)
        )
        store = _store(state)
        for scope in scopes:
            if not prunes_per_weight(scope.policy):
                continue
            # Checked when the network is built: every layer it is given to
            # shares its weights, so there is a store.
            assert store is not None
            runs = [
                (index, span)
                for index, bucket in enumerate(new_conns)
                for span in _bucket_spans(scope.spans, index, bucket)
            ]
            new_conns = prune_weights(scope.policy, new_conns, store, g, runs)
        return dataclasses.replace(state, conns=new_conns), jnp.float32(0.0)

    return prune_conn_phase


# ---------------------------------------------------------------------------
# Prune-into-forward fusion (streaming step)
# ---------------------------------------------------------------------------
#
# A streaming step with both a forward and a prune_conn reads every bucket's
# edge columns twice: once in the forward's gather/scatter, once in the prune
# predicate's sweep. When the predicate provably sees the same values in both
# places, `plan_prune_fusion` lets the forward evaluate it during its own edge
# sweep: on an NVIDIA GPU (jax_triton) one Triton kernel per bucket gathers,
# scatter-adds, evaluates the predicate, writes the new tombstones and counts
# each free-slot block for add_conn, reading the edge columns once. Elsewhere
# the same restructured step runs in plain XLA. The tombstones are only
# *committed* at the prune_conn slot (`build_prune_merge_phase`), so loss,
# backward and update_conn still see the step's old dead mask.


@dataclasses.dataclass(frozen=True)
class PruneFusionPlan:
    """The static decision whether a streaming step fuses prune into forward.

    Attributes:
        fused: Whether the predicate is evaluated inside the forward sweep.
        reason: Why (or why not), for tests and debugging.
        engine: "triton" (one jax_triton kernel per bucket) or "xla" when
            fused, else None.
        forwarded: Unit fields the forward writes and the predicate reads.
            Each was proved to depend only on columns the forward does not
            write (never on the accumulator), so its post-forward value is
            computed up front and the predicate reads that.
        triton_kernels: The translated predicate per bucket (engine "triton"
            only); excluded from comparison and repr.
    """

    fused: bool
    reason: str
    engine: str | None = None
    forwarded: tuple[str, ...] = ()
    # One translated predicate per bucket (engine "triton"); not compared.
    triton_kernels: tuple[Any, ...] = dataclasses.field(
        default=(), repr=False, compare=False
    )


@dataclasses.dataclass
class PruneFusionRecord:
    """The plan a step chose on its last trace (`make_step`'s `prune_fusion`).

    Attributes:
        plan: The plan, or None until the step has been traced.
    """

    plan: PruneFusionPlan | None = None


def _sub_jaxpr(eqn: Any) -> Any:
    """The callee of a call-like equation whose invars/outvars map 1:1."""
    for key in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
        sub = eqn.params.get(key)
        if sub is None:
            continue
        inner = getattr(sub, "jaxpr", sub)
        if len(inner.invars) == len(eqn.invars) and len(inner.outvars) == len(
            eqn.outvars
        ):
            return inner
    return None


def _live_invars(jaxpr: Any, live_out: list[bool]) -> list[bool]:
    """Which of `jaxpr`'s inputs the selected outputs depend on.

    A backward liveness walk. Call-like equations (pjit, closed_call, custom
    derivatives) are entered; any other equation with a live output makes all
    of its inputs live, which over-approximates a read set -- the safe
    direction for the fusion check.
    """
    live: set[Any] = {
        v
        for v, keep in zip(jaxpr.outvars, live_out, strict=True)
        if keep and not isinstance(v, Literal)
    }
    for eqn in reversed(jaxpr.eqns):
        outs = [o in live for o in eqn.outvars]
        if not any(outs):
            continue
        sub = _sub_jaxpr(eqn)
        used = _live_invars(sub, outs) if sub is not None else [True] * len(eqn.invars)
        for v, keep in zip(eqn.invars, used, strict=True):
            if keep and not isinstance(v, Literal):
                live.add(v)
    return [v in live for v in jaxpr.invars]


def _flat_labels(
    args: tuple[Any, ...], columns: tuple[int, ...] = (0, 1)
) -> list[tuple[int, Any]]:
    """`(argument index, key)` for each flattened input of a traced policy.

    The arguments at `columns` are column dicts, keyed by column name; every
    other argument is keyed by its running leaf index.
    """
    labels: list[tuple[int, Any]] = []
    for pos, arg in enumerate(args):
        leaves = jax.tree_util.tree_flatten_with_path(arg)[0]
        for k, (path, _) in enumerate(leaves):
            key = getattr(path[0], "key", k) if pos in columns else k
            labels.append((pos, key))
    return labels


def _sds(shape: tuple[int, ...], dtype: Any) -> Any:
    """A `jax.ShapeDtypeStruct` (untyped in jax's stubs, hence Any)."""
    return jax.ShapeDtypeStruct(shape, dtype)  # type: ignore[no-untyped-call]


def _abstract(tree: Any) -> Any:
    """ShapeDtypeStructs standing in for every array leaf of `tree`."""
    return jax.tree.map(lambda x: _sds(jnp.shape(x), jnp.result_type(x)), tree)


def _write_keys(fn: Callable[..., Any], *args: Any) -> frozenset[str]:
    """The field names of the write record `fn` returns (as a dict)."""
    out = jax.eval_shape(fn, *args)
    return frozenset(out)


def plan_prune_fusion[GS](
    net: type[Network[GS]],
    static: NetworkStatic,
    globals_: GS,
    *,
    engine: str = "auto",
) -> PruneFusionPlan:
    """Decide, statically, whether prune_conn can run inside the forward sweep.

    Fusion is legal when the predicate sees the same values inside the forward
    sweep as it would at its own slot. The read and write sets come from
    tracing the policies to jaxprs (a dependency walk, conservative across
    control flow). The rules:

    - The predicate's reads (plus DEAD, which the prune merges into) must
      not be written by loss, backward, update_unit or update_conn, which run
      in between.
    - A unit field the predicate reads that the forward's `apply` writes
      must provably not depend on the accumulator or on any other field the
      forward writes (only on the unit id, the globals and unwritten unit
      columns). Its post-forward value is then known before the sweep and is
      computed up front ("forwarded"); any other forward-written read is
      illegal.
    - The forward never writes edge columns (ForwardPass returns only a
      UnitWrite), so the predicate's edge reads are always current.

    Anything that fails to trace is not fused. The single-pass lowering is
    the Triton one: on an unsharded NVIDIA GPU with jax_triton, a linear
    forward (see `linear_input_field`) whose predicate translates to Triton
    (integer and exact float ops, see `_PredicateTranslator`) runs as one
    kernel per bucket. XLA cannot fuse a scatter with the predicate's
    reduction (a scatter is never a multi-output fusion root), so the fused
    step in plain XLA still reads the edge columns twice: `engine="auto"`
    therefore fuses only when the Triton kernel applies, `"triton"` falls
    back to the XLA fused step where it does not, and `"xla"` always takes
    the XLA fused step (portable; the correctness reference on CPU).

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: The network's trait class.
        static: The network's static configuration.
        globals_: The globals pytree (arrays, tracers or ShapeDtypeStructs);
            only its shapes and dtypes are used.
        engine: "auto", "triton" or "xla" (see above).

    Returns:
        The plan: fused or not, why, and how.

    Raises:
        ValueError: If `engine` is not "auto", "triton" or "xla".
    """
    if not phase_scopes(net, static).whole:
        # The plan below reads the network's own policies, and the fused
        # kernel evaluates the predicate over a whole bucket.
        return PruneFusionPlan(False, "a policy applies to some layers only")
    pc = net.resolved().prune_conn
    if pc is None:
        return PruneFusionPlan(False, "no prune_conn")
    if prunes_per_weight(pc):
        # Its predicate is asked once per weight, not once per row of a sweep.
        return PruneFusionPlan(False, "the pruning removes whole shared weights")
    if net.resolved().prune_unit is not None:
        # The fused forward's tombstones replace the dead masks at the
        # prune_conn slot, which would revive the edges prune_unit killed.
        return PruneFusionPlan(False, "prune_unit tombstones edges before prune_conn")
    fc, fu = net.forward.halves()
    n = static.num_units
    units = {s.name: _sds((n,), np.dtype(s.dtype)) for s in static.unit_fields}

    def conns_at(cap: int) -> dict[str, Any]:
        return {s.name: _sds((cap,), np.dtype(s.dtype)) for s in static.conn_fields}

    conns0 = conns_at(static.level_capacities[0])
    g = _abstract(globals_)
    scalar_i = _sds((), np.dtype(np.int32))
    acc = jax.tree.map(lambda _: _sds((), np.dtype(np.float32)), fu.combine)

    def predicate(u: Columns, c: Columns, cid: jax.Array, g_: Any) -> jax.Array:
        return jnp.asarray(pc.predicate(UnitView(u), ConnView(c), ConnIdx(cid), g_))

    def forward_apply(u: Columns, i: jax.Array, g_: Any, a: Any) -> dict[str, Any]:
        return dict(fu.apply(UnitView(u), UnitIdx(i), g_, a).fields)

    try:
        pred_args = (units, conns0, scalar_i, g)
        closed = jax.make_jaxpr(predicate)(*pred_args)
        if closed.out_avals[0].shape != ():
            return PruneFusionPlan(False, "predicate is not a scalar")
        live = _live_invars(closed.jaxpr, [True])
        reads = {
            ("unit" if pos == 0 else "conn", key)
            for (pos, key), keep in zip(_flat_labels(pred_args), live, strict=True)
            if keep and pos in (0, 1)
        }
        reads.add(("conn", DEAD.name))

        apply_args = (units, scalar_i, g, acc)
        fwd_writes = _write_keys(forward_apply, *apply_args)
        between: set[tuple[str, str]] = set()
        if net.loss is not None:
            # The loss writes exactly its declared seed column.
            between.add(("unit", net.loss.seed_field.name))
        if net.backward is not None:
            backward = net.backward
            assert backward is not None
            _, bu = backward.halves()

            def backward_apply(u: Columns, i: jax.Array, g_: Any, a: Any) -> Any:
                return dict(bu.apply(UnitView(u), UnitIdx(i), g_, a).fields)

            bacc = jax.tree.map(lambda _: _sds((), np.dtype(np.float32)), bu.combine)
            between |= {
                ("unit", k)
                for k in _write_keys(backward_apply, units, scalar_i, g, bacc)
            }
        uu = net.resolved().update_unit
        if uu is not None:

            def unit_update(u: Columns, i: jax.Array, g_: Any) -> Any:
                return dict(uu.update(UnitView(u), UnitIdx(i), g_).fields)

            between |= {
                ("unit", k) for k in _write_keys(unit_update, units, scalar_i, g)
            }
        uc = net.resolved().update_conn
        if uc is not None:
            # What `step` writes, traced with the total `contribution` returns.
            def conn_write(
                u: Columns,
                c: Columns,
                a: jax.Array,
                b: jax.Array,
                cid: jax.Array,
                g_: Any,
            ) -> Any:
                c_view = ConnView(c)
                total = uc.contribution(
                    UnitView(u), UnitIdx(a), UnitIdx(b), c_view, ConnIdx(cid), g_
                )
                return dict(uc.step(c_view, ConnIdx(cid), g_, total).fields)

            between |= {
                ("conn", k)
                for k in _write_keys(
                    conn_write, units, conns0, scalar_i, scalar_i, scalar_i, g
                )
            }
        clash = sorted(name for _, name in reads & between)
        if clash:
            return PruneFusionPlan(
                False, f"a phase between forward and prune writes {clash}"
            )

        forwarded = tuple(
            sorted(
                name for kind, name in reads if kind == "unit" and name in fwd_writes
            )
        )
        if forwarded:
            apply_closed, out_shape = jax.make_jaxpr(forward_apply, return_shape=True)(
                *apply_args
            )
            out_keys = [
                getattr(path[0], "key", None)
                for path, _ in jax.tree_util.tree_flatten_with_path(out_shape)[0]
            ]
            labels = _flat_labels(apply_args, columns=(0,))
            for name in forwarded:
                deps = _live_invars(apply_closed.jaxpr, [k == name for k in out_keys])
                for (pos, key), keep in zip(labels, deps, strict=True):
                    if not keep:
                        continue
                    if pos == 3:
                        return PruneFusionPlan(
                            False,
                            f"predicate reads {name!r}, which the forward computes "
                            "from its accumulator",
                        )
                    if pos == 0 and key in fwd_writes:
                        return PruneFusionPlan(
                            False,
                            f"predicate reads {name!r}, which the forward computes "
                            f"from {key!r}, itself written by the forward",
                        )
    except Exception as exc:  # noqa: BLE001 - any trace failure: not provably safe
        return PruneFusionPlan(False, f"could not trace the policies: {exc!r}")

    if engine not in ("auto", "triton", "xla"):
        raise ValueError(f"plan_prune_fusion: unknown engine {engine!r}")

    def without_triton(why: str) -> PruneFusionPlan:
        if engine == "auto":
            return PruneFusionPlan(False, f"legal, but two-pass: {why}")
        return PruneFusionPlan(True, f"legal; XLA ({why})", "xla", forwarded)

    if engine == "xla":
        return PruneFusionPlan(True, "legal; XLA (requested)", "xla", forwarded)
    if static.sharding is not None:
        return without_triton("jax_triton is not validated inside shard_map")
    if not nvidia_triton_available():
        return without_triton("no NVIDIA GPU with jax_triton")
    field = linear_input_field(fc, fu)
    if (
        field is None
        or np.dtype(field.dtype) != np.float32
        or np.dtype(WEIGHT.dtype) != np.float32
    ):
        return without_triton("the forward is not a float32 linear pass")
    kernels = []
    try:
        for cap in static.level_capacities:
            args = (units, conns_at(cap), scalar_i, g)
            kernels.append(
                _PredicateTranslator(
                    jax.make_jaxpr(predicate)(*args), _flat_labels(args)
                ).build()
            )
    except _Untranslatable as exc:
        return without_triton(f"the predicate does not translate to Triton: {exc}")
    return PruneFusionPlan(True, "legal; Triton", "triton", forwarded, tuple(kernels))


class _Untranslatable(Exception):
    """A predicate jaxpr outside the Triton translator's exact subset."""


_TL_DTYPES: dict[np.dtype[Any], str] = {
    np.dtype(np.bool_): "tl.int1",
    np.dtype(np.int8): "tl.int8",
    np.dtype(np.int16): "tl.int16",
    np.dtype(np.int32): "tl.int32",
    np.dtype(np.uint8): "tl.uint8",
    np.dtype(np.uint16): "tl.uint16",
    np.dtype(np.uint32): "tl.uint32",
    np.dtype(np.float32): "tl.float32",
}

# Binary primitives that are exact (bit-identical to XLA) on integers.
_INT_BINARY = {
    "add": "({a} + {b})",
    "sub": "({a} - {b})",
    "mul": "({a} * {b})",
    "max": "tl.maximum({a}, {b})",
    "min": "tl.minimum({a}, {b})",
}
_BITWISE = {"and": "({a} & {b})", "or": "({a} | {b})", "xor": "({a} ^ {b})"}
_COMPARE = {
    "eq": "({a} == {b})",
    "ne": "({a} != {b})",
    "lt": "({a} < {b})",
    "le": "({a} <= {b})",
    "gt": "({a} > {b})",
    "ge": "({a} >= {b})",
}


@dataclasses.dataclass(frozen=True)
class _TritonPredicate:
    """A predicate translated to Triton: the kernel and its extra inputs.

    Attributes:
        source: The generated kernel source (the cache key).
        inputs: `(kind, key)` per extra kernel input, in order: kind is
            "unit" or "conn" (key a column name) or "g" (key a leaf index).
    """

    source: str
    inputs: tuple[tuple[str, Any], ...]


@dataclasses.dataclass(frozen=True)
class _Val:
    """One translated jaxpr value: a Triton expression and what it is."""

    expr: str
    dtype: np.dtype[Any]
    kind: str  # "tensor", "cid" (the edge index), "const", or "array" (an input)
    const: Any = None
    shape: tuple[int, ...] = ()


class _PredicateTranslator:
    """Translate a per-edge predicate jaxpr into a fused Triton kernel body.

    Only primitives whose Triton lowering is bit-identical to XLA's are
    accepted: integer arithmetic and bit ops (shifts by in-range literals),
    comparisons, selects, integer/bool conversions, float negation, abs,
    int-to-float conversion and division by a power-of-two literal. Gathers
    are scalar `dynamic_slice`s of the unit, edge or globals arrays, clamped
    exactly as XLA clamps them. Anything else raises `_Untranslatable`, and
    the fused step stays on XLA.
    """

    def __init__(self, closed: Any, labels: list[tuple[int, Any]]) -> None:
        self.closed = closed
        self.labels = labels
        self.lines: list[str] = []
        self.consts: dict[str, Any] = {}
        self.params: list[tuple[str, Any]] = []
        self.param_names: dict[tuple[str, Any], str] = {}
        self.count = 0

    def fresh(self, expr: str) -> str:
        name = f"v{self.count}"
        self.count += 1
        self.lines.append(f"    {name} = {expr}")
        return name

    def const_name(self, value: Any) -> str:
        name = f"K{len(self.consts)}"
        self.consts[name] = value
        return name

    def tensor(self, v: _Val) -> str:
        if v.kind == "const":
            k = self.const_name(v.const)
            return self.fresh(f"tl.full([BLOCK], {k}, {_TL_DTYPES[v.dtype]})")
        if v.kind == "cid":
            return "offs"
        if v.kind == "array" and v.shape == () and v.const[0] == "g":
            # A scalar global: one load, broadcast over the block.
            raw = f"tl.load({self.param(v.const)})"
            if v.dtype == np.dtype(np.bool_):
                return self.fresh(f"tl.zeros([BLOCK], tl.int1) | ({raw} != 0)")
            return self.fresh(f"tl.zeros([BLOCK], {_TL_DTYPES[v.dtype]}) + {raw}")
        if v.kind != "tensor":
            raise _Untranslatable("an array used as a value")
        return v.expr

    def param(self, label: tuple[str, Any]) -> str:
        if label not in self.param_names:
            self.param_names[label] = f"p{len(self.params)}"
            self.params.append(label)
        return self.param_names[label]

    def literal(self, lit: Any) -> _Val:
        aval = lit.aval
        dtype = np.dtype(aval.dtype)
        if aval.shape != () or dtype not in _TL_DTYPES:
            raise _Untranslatable(f"literal of {aval}")
        value = np.asarray(lit.val).astype(dtype).item()
        return _Val("", dtype, "const", value)

    def build(self) -> _TritonPredicate:
        jaxpr = self.closed.jaxpr
        if jaxpr.constvars:
            raise _Untranslatable("closed-over constants")
        env: dict[Any, _Val] = {}
        for var, (pos, key) in zip(jaxpr.invars, self.labels, strict=True):
            aval = var.aval
            dtype = np.dtype(aval.dtype)
            if pos == 2:
                env[var] = _Val("offs", dtype, "cid")
            else:
                kind = {0: "unit", 1: "conn", 3: "g"}[pos]
                env[var] = _Val("", dtype, "array", (kind, key), tuple(aval.shape))
        out = self.run(jaxpr, env)
        if out.dtype != np.dtype(np.bool_):
            raise _Untranslatable("predicate is not boolean")
        result = self.tensor(out)
        header = ", ".join(self.param_names[label] for label in self.params)
        consts = "".join(
            f"{k} = tl.constexpr({_py_literal(v)})\n" for k, v in self.consts.items()
        )
        body = "\n".join(self.lines)
        source = _FUSED_KERNEL_TEMPLATE.format(
            consts=consts,
            params=(header + ", ") if header else "",
            body=body,
            result=result,
        )
        return _TritonPredicate(source, tuple(self.params))

    def run(self, jaxpr: Any, env: dict[Any, _Val]) -> _Val:
        def read(v: Any) -> _Val:
            return self.literal(v) if isinstance(v, Literal) else env[v]

        for eqn in jaxpr.eqns:
            ins = [read(v) for v in eqn.invars]
            sub = _sub_jaxpr(eqn)
            if sub is not None and eqn.primitive.name in ("pjit", "closed_call", "jit"):
                inner_env = dict(zip(sub.invars, ins, strict=True))
                if len(sub.outvars) != 1:
                    raise _Untranslatable("multi-output call")
                env[eqn.outvars[0]] = self.run_nested(sub, inner_env)
                continue
            if len(eqn.outvars) != 1:
                raise _Untranslatable(f"multi-output {eqn.primitive.name}")
            out = eqn.outvars[0]
            env[out] = self.eqn(eqn.primitive.name, eqn.params, ins, out.aval)
        outs = [read(v) for v in jaxpr.outvars]
        if len(outs) != 1:
            raise _Untranslatable("multiple outputs")
        return outs[0]

    def run_nested(self, jaxpr: Any, env: dict[Any, _Val]) -> _Val:
        if getattr(jaxpr, "constvars", ()):
            raise _Untranslatable("closed-over constants")
        return self.run(jaxpr, env)

    def eqn(self, prim: str, params: Any, ins: list[_Val], aval: Any) -> _Val:
        dtype = np.dtype(aval.dtype)
        if dtype not in _TL_DTYPES:
            raise _Untranslatable(f"dtype {dtype}")
        if prim == "dynamic_slice":
            return self.gather(ins[0], ins[1:], params, dtype)
        if aval.shape not in ((), (1,)):
            raise _Untranslatable(f"{prim} of shape {aval.shape}")
        if prim in ("squeeze", "reshape", "copy", "copy_p"):
            if ins[0].kind == "array":
                raise _Untranslatable(f"{prim} of an array")
            return ins[0]
        is_float = dtype.kind == "f"
        if prim == "lt" and ins[0].kind == "cid" and ins[1].kind == "const":
            if ins[1].const <= 0:  # the edge index is never negative
                return _Val("", dtype, "const", False)
        if prim == "ge" and ins[0].kind == "cid" and ins[1].kind == "const":
            if ins[1].const <= 0:
                return _Val("", dtype, "const", True)
        if prim == "select_n":
            pred, *cases = ins
            if pred.kind == "const":
                return (
                    cases[int(bool(pred.const))]
                    if len(cases) == 2
                    else cases[int(pred.const)]
                )
            if pred.dtype != np.dtype(np.bool_) or len(cases) != 2:
                raise _Untranslatable("non-boolean select_n")
            p, a, b = (self.tensor(v) for v in (pred, *cases))
            return _Val(self.fresh(f"tl.where({p}, {b}, {a})"), dtype, "tensor")
        if prim in _COMPARE:
            a, b = (self.tensor(v) for v in ins)
            return _Val(self.fresh(_COMPARE[prim].format(a=a, b=b)), dtype, "tensor")
        if prim in _BITWISE and not is_float:
            a, b = (self.tensor(v) for v in ins)
            return _Val(self.fresh(_BITWISE[prim].format(a=a, b=b)), dtype, "tensor")
        if prim in _INT_BINARY and not is_float:
            a, b = (self.tensor(v) for v in ins)
            return _Val(self.fresh(_INT_BINARY[prim].format(a=a, b=b)), dtype, "tensor")
        if prim == "not" and not is_float:
            return _Val(self.fresh(f"~{self.tensor(ins[0])}"), dtype, "tensor")
        if prim == "neg":
            return _Val(self.fresh(f"-{self.tensor(ins[0])}"), dtype, "tensor")
        if prim == "abs":
            return _Val(self.fresh(f"tl.abs({self.tensor(ins[0])})"), dtype, "tensor")
        if prim in ("shift_left", "shift_right_logical", "shift_right_arithmetic"):
            amount = ins[1]
            bits = dtype.itemsize * 8
            if is_float or amount.kind != "const" or not 0 <= amount.const < bits:
                raise _Untranslatable(f"{prim} by a non-literal or out-of-range amount")
            signed = dtype.kind == "i"
            if prim == "shift_right_logical" and signed:
                raise _Untranslatable("logical shift of a signed integer")
            if prim == "shift_right_arithmetic" and not signed:
                raise _Untranslatable("arithmetic shift of an unsigned integer")
            op = "<<" if prim == "shift_left" else ">>"
            a, b = (self.tensor(v) for v in ins)
            return _Val(self.fresh(f"({a} {op} {b})"), dtype, "tensor")
        if prim == "div" and is_float:
            d = ins[1]
            if d.kind == "const" and d.const != 0 and np.frexp(abs(d.const))[0] == 0.5:
                inv = self.const_name(1.0 / d.const)
                return _Val(
                    self.fresh(f"({self.tensor(ins[0])} * {inv})"), dtype, "tensor"
                )
            raise _Untranslatable("float division by a non-power-of-two")
        if prim == "convert_element_type":
            src = ins[0]
            if src.kind == "const":
                return _Val(
                    "", dtype, "const", np.asarray(src.const).astype(dtype).item()
                )
            if src.dtype.kind == "f" and dtype.kind != "f":
                raise _Untranslatable("float to integer conversion")
            if dtype == src.dtype:
                return src
            a = self.tensor(src)
            if dtype == np.dtype(np.bool_):
                return _Val(self.fresh(f"({a} != 0)"), dtype, "tensor")
            return _Val(self.fresh(f"{a}.to({_TL_DTYPES[dtype]})"), dtype, "tensor")
        raise _Untranslatable(f"primitive {prim}")

    def gather(
        self, array: _Val, idx: list[_Val], params: Any, dtype: np.dtype[Any]
    ) -> _Val:
        if array.kind != "array" or any(s != 1 for s in params["slice_sizes"]):
            raise _Untranslatable("dynamic_slice that is not a scalar read")
        kind, key = array.const
        shape = array.shape
        if kind == "conn" and len(shape) == 1 and idx[0].kind == "cid":
            # This edge's own row: the column the kernel already streams.
            builtin = _FUSED_REGISTERS.get(key)
            if builtin is not None:
                return _Val(builtin, dtype, "tensor")
            ptr = self.param((kind, key))
            return self.load(f"{ptr} + offs", dtype)
        ptr = self.param((kind, key))
        flat = ""
        stride = 1
        for dim, i in reversed(list(zip(shape, idx, strict=True))):
            if i.kind == "const":
                term = str(min(max(int(i.const), 0), dim - 1) * stride)
            else:
                e = self.tensor(i) if i.kind != "cid" else "offs"
                clamped = self.fresh(f"tl.minimum(tl.maximum({e}, 0), {dim - 1})")
                term = f"{clamped} * {stride}" if stride != 1 else clamped
            flat = f"{term} + {flat}" if flat else term
            stride *= dim
        return self.load(f"{ptr} + {flat}", dtype)

    def load(self, address: str, dtype: np.dtype[Any]) -> _Val:
        if dtype == np.dtype(np.bool_):
            raw = self.fresh(f"tl.load({address}, mask=m, other=0)")
            return _Val(self.fresh(f"({raw} != 0)"), dtype, "tensor")
        return _Val(self.fresh(f"tl.load({address}, mask=m, other=0)"), dtype, "tensor")


def _py_literal(value: Any) -> str:
    """A Python expression reproducing `value` exactly (floats via hex)."""
    if isinstance(value, float):
        return f"float.fromhex({value.hex()!r})"
    return repr(value)


# Block length for the two-level free-slot search: the largest power of two up
# to this that divides the bucket, so the per-block counts are a plain reshape.
_FREE_BLOCK = 1024

# Slots per fused-kernel program (a whole number of free-count blocks) and its
# warps: the best of a sweep at 5M and 50M edges (1024-8192 slots x 2-8
# warps, within 3 % of each other at 1024-2048 x 8).
_FUSED_TILE = 2048
_FUSED_WARPS = 8

# The edge columns every fused kernel loads anyway, by register name.
_FUSED_REGISTERS = {
    FROM_ID.name: "s",
    TO_ID.name: "t",
    DEAD.name: "d",
    WEIGHT.name: "w",
}

_FUSED_KERNEL_TEMPLATE = """\
import triton
import triton.language as tl

{consts}

@triton.jit
def fused_forward_prune(tgt_ptr, src_ptr, w_ptr, dead_ptr, x_ptr, {params}acc_ptr,
                        cnt_ptr, n, n_blocks, COUNT: tl.constexpr, SUB: tl.constexpr):
    # One program streams SUB free-count blocks of COUNT slots each.
    BLOCK: tl.constexpr = COUNT * SUB
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    d = tl.load(dead_ptr + offs, mask=m, other=1) != 0
    t = tl.load(tgt_ptr + offs, mask=m, other=0)
    s = tl.load(src_ptr + offs, mask=m, other=0)
    w = tl.load(w_ptr + offs, mask=m, other=0.0)
    live = m & ~d
    xv = tl.load(x_ptr + s, mask=live, other=0.0)
    tl.atomic_add(acc_ptr + t, w * xv, mask=live, sem="relaxed")
{body}
    p = {result}
    nd = d | p
    # dead_ptr is aliased to the new-mask output: only fresh tombstones move.
    tl.store(dead_ptr + offs, p, mask=m & p & ~d)
    per_block = tl.sum(tl.reshape(tl.where(m & nd, 1, 0), [SUB, COUNT]), axis=1)
    b = pid * SUB + tl.arange(0, SUB)
    tl.store(cnt_ptr + b, per_block, mask=b < n_blocks)
"""


@functools.cache
def _compile_fused_kernel(source: str) -> Any:
    """Load a generated kernel source as a Triton JITFunction (cached)."""
    import hashlib
    import linecache
    import types

    filename = f"<plastax-fused-{hashlib.sha1(source.encode()).hexdigest()[:16]}>"
    # triton.jit reads the function's source through inspect / linecache.
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    module = types.ModuleType(filename)
    module.__file__ = filename
    exec(compile(source, filename, "exec"), module.__dict__)  # noqa: S102
    return module.fused_forward_prune


def free_block_len(cap: int, max_block: int = _FREE_BLOCK) -> tuple[int, int]:
    """A free-slot block length (see `free_block_length`), and the padding.

    Args:
        cap: The bucket (or shard slice) capacity.
        max_block: As for `free_block_length`: `_FREE_BLOCK` (1024) gives
            `count_free_blocks`' blocks, `TRITON_CLAIM_BLOCK` the Triton
            claim's.

    Returns:
        `(block, pad)`: the block length (`free_block_length(cap,
        max_block)`) and how many False slots are appended so the blocks
        tile the bucket.
    """
    block = free_block_length(cap, max_block)
    return block, -cap % block


def triton_forward_prune(
    kernel: _TritonPredicate,
    bucket: Columns,
    x: Float[Array, " num_units"],
    pred_units: Columns,
    globals_: Any,
    *,
    count_block: int = _FREE_BLOCK,
) -> tuple[
    Float[Array, " num_units"], Bool[Array, " cap"], Int32[Array, " blocks"], int
]:
    """One bucket of the fused forward + prune as a single Triton kernel.

    Gathers `x` at each live edge's source, adds `weight * x` into the
    destination with relaxed atomics (B = 1), evaluates the translated prune
    predicate, writes the new tombstones in place of a copy of the old mask,
    and counts the tombstones in each free-slot block of
    `free_block_len(cap, count_block)` slots (`free_block_counts(new_dead,
    count_block)`, exactly).

    Args:
        kernel: The translated predicate for this bucket.
        bucket: The bucket's columns (the step's old dead mask).
        x: The forward's linear-input column.
        pred_units: The unit columns the predicate reads.
        globals_: The globals pytree.
        count_block: The largest free-count block length (see
            `free_block_length`).

    Returns:
        The bucket's accumulator contribution, the new dead mask, the free
        count per block (not cumulative), and the block length.
    """
    import jax_triton  # ty: ignore[import-not-found]

    dead = bucket[DEAD.name]
    cap = dead.shape[0]
    block, pad = free_block_len(cap, count_block)
    n_blocks = (cap + pad) // block
    sub = max(1, _FUSED_TILE // block)
    leaves = jax.tree.leaves(globals_)
    extra = []
    for kind, key in kernel.inputs:
        col = (
            pred_units[key]
            if kind == "unit"
            else bucket[key]
            if kind == "conn"
            else jnp.asarray(leaves[key]).reshape(-1)
        )
        # Bool buffers go in as-is (jax_triton passes them as *i1, one byte
        # each): a `view` as int8 would be a full convert pass in XLA.
        extra.append(col)
    num_units = x.shape[0]
    # The aliased output goes last: jax_triton 0.4.1 hands the unaliased
    # output pointers out by position, so an aliased output ahead of an
    # unaliased one sends the latter's stores into the aliased buffer.
    acc, counts, new_dead = jax_triton.triton_call(
        bucket[TO_ID.name],
        bucket[FROM_ID.name],
        bucket[WEIGHT.name],
        dead,
        x,
        *extra,
        kernel=_compile_fused_kernel(kernel.source),
        out_shape=(
            _sds((num_units,), jnp.float32),
            _sds((n_blocks,), jnp.int32),
            _sds((cap,), jnp.bool_),
        ),
        grid=(-(-n_blocks // sub),),
        zeroed_outputs=(0,),
        input_output_aliases={3: 2},
        num_warps=_FUSED_WARPS,
        n=cap,
        n_blocks=n_blocks,
        COUNT=block,
        SUB=sub,
    )
    return acc, new_dead, counts, block


def build_fused_forward_prune_phase[GS](
    net: type[Network[GS]],
    static: NetworkStatic,
    plan: PruneFusionPlan,
    *,
    dead_sink: list[Any],
    free_sink: list[Any],
    count_block: int = _FREE_BLOCK,
) -> Phase[GS]:
    """The forward phase with the prune predicate evaluated in its sweep.

    Runs the ordinary forward walk (topological level walk, or the pipeline
    flat sweep). Per bucket it also evaluates `prune_conn.predicate` against
    the unit columns with each forwarded field (see `PruneFusionPlan`)
    replaced by its post-forward value, and leaves `dead | predicate` in
    `dead_sink` (and, on the Triton engine, the per-block free counts in
    `free_sink`) for `build_prune_merge_phase` and add_conn. The state's dead
    masks are not touched here.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: The network's trait class.
        static: The network's static configuration.
        plan: A fused plan from `plan_prune_fusion`.
        dead_sink: One slot per bucket, overwritten with the new dead mask.
        free_sink: One slot per bucket, overwritten with `(free counts per
            block, block length)` (`free_block_counts(new_dead,
            count_block)`, not cumulative) or None.
        count_block: The largest free-count block length (see
            `free_block_length`): `TRITON_CLAIM_BLOCK` when the Triton claim
            reads the counts, else `_FREE_BLOCK`.

    Returns:
        The fused forward phase.
    """
    pc = net.resolved().prune_conn
    assert pc is not None and plan.fused
    fc, fu = net.forward.halves()
    num_units = static.num_units
    num_levels = len(static.level_capacities)
    pipeline = net.propagation is Propagation.PIPELINE
    accumulate = build_forward_accumulate(
        fc,
        fu,
        num_units=num_units,
        indices_are_sorted=False,
        shard_axis=_shard_axis(static),
    )
    apply = build_forward_apply(fu, num_units=num_units)
    not_input = ~unit_id_mask(static.input_ids, num_units)
    field = linear_input_field(fc, fu)
    forwarded = plan.forwarded

    def forwarded_units(units: Columns, g: GS) -> Columns:
        if not forwarded:
            return units
        if pipeline:
            finalized = not_input
        else:
            level = units[LEVEL.name]
            finalized = (level >= 1) & (level <= num_levels) & not_input
        live = live_unit_mask(units)
        if live is not None:
            finalized = finalized & live
        acc0 = identity_accumulator(fu.combine, num_units)
        u_view = UnitView(units)

        def one(i: jax.Array, a: Any) -> dict[str, jax.Array]:
            fields = fu.apply(u_view, UnitIdx(i), g, a).fields
            return {k: fields[k] for k in forwarded}

        writes = jax.vmap(one)(jnp.arange(num_units), acc0)
        return {
            **units,
            **{k: jnp.where(finalized, writes[k], units[k]) for k in forwarded},
        }

    def should_die(pred_units: Columns, bucket: Columns, g: GS) -> jax.Array:
        u_view = UnitView(pred_units)
        c_view = ConnView(bucket)
        cids = jnp.arange(bucket[DEAD.name].shape[0], dtype=jnp.int32)
        result: jax.Array = jax.vmap(
            lambda cid: pc.predicate(u_view, c_view, ConnIdx(cid), g)
        )(cids)
        return result

    def phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        g = state.globals_
        units = state.units
        pred_units = forwarded_units(units, g)
        acc = identity_accumulator(fu.combine, num_units)
        for level_idx in range(num_levels):
            bucket = state.conns[level_idx]
            if plan.engine == "triton":
                assert field is not None
                part, new_dead, free_blocks, block = triton_forward_prune(
                    plan.triton_kernels[level_idx],
                    bucket,
                    units[field.name],
                    pred_units,
                    g,
                    count_block=count_block,
                )
                acc = monoid.sum_.combine_pairwise(acc, part)
                free_sink[level_idx] = (free_blocks, block)
            else:
                acc = accumulate(units, bucket, acc, g)
                new_dead = bucket[DEAD.name] | should_die(pred_units, bucket, g)
                free_sink[level_idx] = None
            dead_sink[level_idx] = new_dead
            if pipeline:
                finalize = not_input
            else:
                finalize = (units[LEVEL.name] == level_idx + 1) & not_input
            units, acc = apply(units, acc, g, finalize)
        units = {**units, **{k: pred_units[k] for k in forwarded}}
        return dataclasses.replace(state, units=units), jnp.float32(0.0)

    return phase


def build_prune_merge_phase[GS](dead_sink: list[Any]) -> Phase[GS]:
    """Commit the fused forward's tombstones at the prune_conn slot.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        dead_sink: The fused forward's per-bucket new dead masks.

    Returns:
        The phase replacing every bucket's dead mask.
    """

    def merge_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        conns = tuple(
            {**bucket, DEAD.name: dead_sink[i]} for i, bucket in enumerate(state.conns)
        )
        return dataclasses.replace(state, conns=conns), jnp.float32(0.0)

    return merge_phase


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


def build_add_conn_phase[GS](
    net: type[Network[GS]],
    static: NetworkStatic,
    *,
    overflow_sink: list[Bool[Array, ""]] | None = None,
    free_sink: list[Any] | None = None,
    growth: str = "auto",
    remainder_sink: list[Any] | None = None,
) -> Phase[GS]:
    """Select each source level's growth candidates and claim free slots.

    Candidates come from the rule. A `ProposeAddConnPolicy` emits
    `proposals_per_proposer` proposals per proposing site (`proposer`:
    "per_unit", the default, "per_connection" or "global"), each with its
    own keyed `Rng`. A `ScoreAddConnPolicy` scores the (src, dst) unit-id grid --
    the full num_units^2 grid, or, when the rule declares
    `candidates = "shortlist"` / `"shortlist_per_level"` (M =
    `shortlist_size`, with an `importance(u, i, g)` method), the M x M grid
    of that step's top-M most important units, globally or per source level
    (an O(num_units + M^2) shortlist replacing the O(num_units^2) sweep).
    Every candidate then passes the validity window (see `apply_validity`):
    `abs(level[dst] - level[src]) <= max_level_gap` (default 1), the rule's
    `direction`, and no self-loops unless `allow_self_loops`. In TOPOLOGICAL
    mode a bucket only sources candidates from units at its own level
    (matching NetworkBuilder.finalize's bucket-of-conn convention);
    PIPELINE's single bucket accepts a source at any level, since every live
    conn lives in one flat arena regardless of source level -- the window
    itself is still consulted in both modes, only the destination bucket
    differs.

    Nothing is deduplicated by default, for either rule kind: a candidate
    equal to a live edge grows a parallel edge. With `dedupe_live`,
    candidates already present as a live edge are vetoed (each candidate's
    pair id binary-searched against the sorted live pair ids -- no
    num_units**2 occupancy grid); with `dedupe_step`, equal candidates
    within the step keep only their first copy in the total order. Each
    source level then selects independently (`selection`: top_k of
    `max_new_per_level`, threshold or all) in the total candidate order
    `(-score, src, dst, candidate index)` -- in both propagation models, the
    PIPELINE bucket's winners grouped by source level -- unless the rule sets
    `level_cap_scope = "step"`, under which `max_new_per_level` caps the
    whole step's winners in the total order, whatever their source levels.
    The winners are listed levels ascending, the total order within a level,
    and `max_new_per_step` caps that list. When every bucket draws from one
    shared candidate list (everything but `"shortlist_per_level"`), the list
    is scored and sorted into that order once, and each bucket takes its own
    source level's members (`select_per_segment`). A candidate with a non-finite score
    is never committed -- the framework scores every invalid candidate
    -inf, and a growth policy returns -inf to veto one it must never grow
    (e.g. a non-deeper edge) -- so a bucket with more free slots than
    finite-scored candidates leaves the surplus empty rather than
    back-filling with vetoed edges. With a unit capacity
    (`Network.unit_capacity`), both endpoints must be live units: a slot
    holding none is never a candidate, a proposer, or shortlisted.

    The slot claim depends on the propagation model. TOPOLOGICAL claims in
    candidate order over each bucket's own `dead` mask: the rank-th growable
    candidate lands in the rank-th free slot, in slot order, and a level never
    uses another level's bucket. PIPELINE (`pipeline_claim`) gives each source
    level the dead slots its former connections left, then spills to the
    bucket's never-used tail (`NetworkState.tail_start`), levels ascending.
    For TOPOLOGICAL, `growth` picks the claim engine: "xla" (`xla_claim`, any
    backend and under Scheme-A sharding: per-block free counts, a search, and
    one scatter per column, dropping uncommitted candidates out of range);
    "triton" (`triton_claim`, one jax_triton kernel placing and writing every
    column of every bucket plus one clearing `DEAD`, on an NVIDIA GPU with the
    `triton` extra); or "auto", which takes "triton" where it is available
    and the step is unsharded. Both choose the same slots and raise the same
    flags; a "triton" request that cannot run (no NVIDIA GPU or jax_triton,
    Scheme-A sharding, more than `TRITON_CLAIM_MAX_FIELDS` connection
    columns, a bucket capacity not a multiple of 4) uses "xla".

    Overflow is a real (growable, top-k-selected) candidate left without a
    slot: its own bucket ran out of dead slots (TOPOLOGICAL), or its level's
    dead slots and the tail both ran out (PIPELINE). It is dropped and the
    flag is raised via `overflow_sink` rather than committed; the dropped
    candidates go to `remainder_sink`, for the Driver's growth-only retry
    (`build_growth_retry`). A committed candidate whose destination is not
    strictly deeper than its source (the window admits same-level and
    behind-src pairs) sets `needs_resort`, since it breaks the leveling
    invariant that every edge sources from a level strictly below its
    destination.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class, supplying the add_conn policy.
        static: static network configuration giving the arena shapes.
        overflow_sink: optional length-1 out-parameter overwritten with
            this call's computed overflow flag.
        free_sink: optional per-bucket `(free counts per block, block
            length)` left by a fused forward (`build_fused_forward_prune_phase`)
            for this step's dead masks: `triton_claim`'s `block_counts` when in
            its 256-slot blocks, and regrouped for the XLA claim in place of
            `count_free_blocks`.
        growth: The free-slot claim engine: "auto", "xla", or "triton".
        remainder_sink: optional length-1 out-parameter overwritten with
            this call's `GrowthRemainder`: the candidates it dropped, for
            `build_growth_retry` to claim after a regrow.

    Returns:
        The add_conn phase function.

    Raises:
        ValueError: If `growth` is not one of the engines.
    """
    ac = net.resolved().grow_conn
    assert ac is not None  # build_phases only calls this when set
    num_units = static.num_units
    num_buckets = len(static.level_capacities)
    max_level_gap = int(getattr(ac, "max_level_gap", 1))
    is_pipeline = net.propagation is Propagation.PIPELINE

    # Scheme-A sharding: the conn arena is split across `num_shards` devices on
    # its capacity axis, so the slot claim below runs over each shard's own
    # slice and coordinates growth across shards with collectives -- entirely
    # device-resident, no host round-trip. Both reduce to the single-device
    # identity (num_shards == 1, shard_axis is None) when unsharded.
    shard_axis = _shard_axis(static)
    num_shards = static.sharding.num_shards if static.sharding is not None else 1

    # Optional candidate reduction: `candidates = "shortlist"` (M =
    # `shortlist_size`, with an `importance(u, i, g)` method) shortlists the M
    # most important units each step and draws candidates only from that M x M
    # grid, cutting the per-step cost from O(num_units^2) to
    # O(num_units + M^2).
    #
    # `candidates = "shortlist_per_level"` instead draws each bucket its own
    # M x M grid -- top-M sources at that bucket's source level x top-M
    # destinations inside its gap window -- so every transition of a layered
    # net is served. A global top-M can concentrate on one level and starve a
    # bucket, letting sparsity drift down; per-level is the fix. It is
    # levels-based, hence topological only.
    # Proposal growth (ProposeAddConnPolicy) replaces the grid as the candidate
    # source: each proposing site emits `proposals_per_proposer` (src, dst,
    # score) triples and everything downstream -- routing, window, selection,
    # slot claim, init -- is shared with the grid path.
    if growth not in ("auto", "xla", "triton"):
        raise ValueError(f"build_add_conn_phase: unknown growth engine {growth!r}")
    use_propose = isinstance(ac, ProposeAddConnPolicy)
    # Both strategies share the two opt-in dedupe stages (default False:
    # parallel edges and within-step repeats are allowed by design).
    ded_live = bool(getattr(ac, "dedupe_live", False))
    ded_step = bool(getattr(ac, "dedupe_step", False))
    selection = str(getattr(ac, "selection", "top_k"))
    max_new_per_level = getattr(ac, "max_new_per_level", None)
    max_new_per_step = getattr(ac, "max_new_per_step", None)
    # Under "step", max_new_per_level caps the whole step's winners in the
    # total order instead of each source level's; `all` has no cap to scope.
    step_scope = (
        str(getattr(ac, "level_cap_scope", "source_level")) == "step"
        and selection != "all"
    )
    threshold_fn = getattr(ac, "threshold", None)
    direction = str(getattr(ac, "direction", "any"))
    allow_self_loops = bool(getattr(ac, "allow_self_loops", False))
    trigger = getattr(ac, "trigger", "every_step")
    when_fn = getattr(ac, "when", None)
    on_overflow = str(getattr(ac, "on_overflow", "flag"))
    proposer = str(getattr(ac, "proposer", "per_unit")) if use_propose else ""
    num_proposals = (
        ac.proposals_per_proposer if isinstance(ac, ProposeAddConnPolicy) else 0
    )
    total_conn_slots = sum(static.level_capacities)

    candidates_kind = (
        str(getattr(ac, "candidates", "exhaustive")) if not use_propose else ""
    )
    importance_fn = getattr(ac, "importance", None)
    shortlist_size = getattr(ac, "shortlist_size", None)
    use_shortlist = (
        not use_propose
        and candidates_kind in ("shortlist", "shortlist_per_level")
        and shortlist_size is not None
        and 0 < shortlist_size < num_units
    )
    use_per_level = use_shortlist and candidates_kind == "shortlist_per_level"
    if candidates_kind == "shortlist_per_level" and is_pipeline:
        raise ValueError(
            'candidates = "shortlist_per_level" is levels-based and so '
            "topological-only; PIPELINE networks use the global shortlist."
        )
    pool_side = (
        int(shortlist_size)
        if use_shortlist and shortlist_size is not None
        else num_units
    )
    # Static (Python-int) candidate-pool bound: selection requires
    # k <= pool size, and a small test network's pool can undercut a
    # generous max_new_per_level.
    if use_propose:
        pool = {
            "per_unit": num_units * num_proposals,
            "per_connection": total_conn_slots * num_proposals,
            "global": num_proposals,
        }[proposer]
    else:
        pool = pool_side * pool_side
    if selection == "all":
        k = pool
    else:
        assert max_new_per_level is not None  # _validate_growth_knobs
        k = max(0, min(int(max_new_per_level), pool))
    use_triton = k > 0 and triton_claim_applies(static, growth)

    # Every candidate grid is built inside the traced phase, never here: this
    # builder runs eagerly (outside jit), where a num_units^2 grid would be a
    # real allocation held by the phase closure -- even for a proposal or
    # shortlist policy that never reads it (4 * num_units^2 bytes per column,
    # terabytes at a million units). Traced, an unused grid is dead code.

    def add_conn_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], GrowthRemainder]:
        del inputs
        units = state.units
        g = state.globals_
        u_view = UnitView(units)
        unit_level = units[LEVEL.name]
        # Growth connects live units only: a slot holding none never ranks in
        # a shortlist, never proposes, and is never a candidate endpoint.
        live = live_unit_mask(units)

        def ranked_importance() -> jax.Array:
            assert importance_fn is not None  # only called when shortlisting
            imp = importance_scores(importance_fn, u_view, g, num_units)
            if live is None:
                return imp
            return jnp.where(live, imp, -jnp.inf)

        # Per-level shortlisting draws each bucket its own grid in the loop
        # below; every other mode reuses this one global grid. Its per-bucket
        # window (`apply_validity`) is also computed in the loop, cheap on the
        # shared grid. The global grid is built unconditionally so the loop's
        # two branches both bind flat_src/flat_dst; when per-level it is the
        # (small) top-M grid and goes unused, dead-code-eliminated -- never the
        # num_units^2 full grid.
        imp = ranked_importance() if use_per_level else None
        if isinstance(ac, ProposeAddConnPolicy):
            # The proposals are this step's global candidate list: computed
            # once, filtered per bucket in the loop. The flat layout is the
            # total order's candidate index (i*P+j / r*P+j / j), and every
            # site's rng is keyed by (seed, step, growth stream, site, j).
            if proposer == "per_unit":
                global_src, global_dst, p_score, in_range = candidates_propose_per_unit(
                    ac.propose,
                    u_view,
                    g,
                    num_proposals,
                    num_units,
                    seed=static.seed,
                    step=state.step,
                )
                if live is not None:
                    in_range = in_range & jnp.repeat(
                        live, num_proposals, total_repeat_length=in_range.shape[0]
                    )
            elif proposer == "per_connection":
                global_src, global_dst, p_score, in_range = candidates_propose_per_conn(
                    ac.propose,
                    u_view,
                    state.conns,
                    g,
                    num_proposals,
                    num_units,
                    seed=static.seed,
                    step=state.step,
                    shard_axis=shard_axis,
                    num_shards=num_shards,
                )
            else:
                global_src, global_dst, p_score, in_range = candidates_propose(
                    ac.propose,
                    u_view,
                    g,
                    num_proposals,
                    num_units,
                    seed=static.seed,
                    step=state.step,
                )
        elif use_shortlist:
            global_src, global_dst = candidates_shortlist(
                ranked_importance(), pool_side
            )
        else:
            global_src, global_dst = candidates_grid(num_units)

        def scored(s: jax.Array, d: jax.Array, ok: jax.Array) -> jax.Array:
            assert isinstance(ac, ScoreAddConnPolicy)  # the score path only
            raw = ac.score(u_view, UnitIdx(s), UnitIdx(d), g)
            return jnp.where(ok, raw.astype(jnp.float32), jnp.float32(-jnp.inf))

        def init_one(s: jax.Array, d: jax.Array) -> dict[str, jax.Array]:
            # ConnWrite is not pytree-registered (views.py); unwrap .fields
            # to a plain dict before vmap, matching _build_conn_update /
            # _apply_masked's UnitWrite handling in sweep.py.
            write = ac.init(u_view, UnitIdx(s), UnitIdx(d), g)
            return dict(write.fields)

        def bucket_valid(
            bucket_idx: int, flat_src: jax.Array, flat_dst: jax.Array
        ) -> jax.Array:
            valid = apply_validity(
                flat_src,
                flat_dst,
                unit_level,
                bucket_idx,
                max_level_gap,
                is_pipeline,
                direction,
                allow_self_loops,
            )
            if use_propose:
                valid = valid & in_range
            if live is not None:
                valid = valid & live[flat_src] & live[flat_dst]
            if ded_live:
                valid = valid & dedupe_live(
                    state.conns[bucket_idx], flat_src, flat_dst, num_units, shard_axis
                )
            return valid

        def scores_of(
            flat_src: jax.Array, flat_dst: jax.Array, valid: jax.Array
        ) -> jax.Array:
            if use_propose:
                flat_scores = jnp.where(valid, p_score, jnp.float32(-jnp.inf))
            else:
                flat_scores = jax.vmap(scored)(flat_src, flat_dst, valid)
            if ded_step:
                flat_scores = dedupe_step(flat_scores, flat_src, flat_dst)
            return flat_scores

        # Per bucket: its candidates (src, dst), their validity and scores,
        # its k winners' indices in the total order, and which winner slots
        # hold a candidate.
        selections: list[tuple[jax.Array, ...]] = []
        if use_per_level:
            assert imp is not None  # use_per_level implies importance is set
            grids = []
            for bucket_idx in range(num_buckets):
                flat_src, flat_dst = candidates_per_level(
                    imp, unit_level, bucket_idx, pool_side, max_level_gap, direction
                )
                valid = bucket_valid(bucket_idx, flat_src, flat_dst)
                grids.append(
                    (flat_src, flat_dst, valid, scores_of(flat_src, flat_dst, valid))
                )
            if step_scope:
                # One cap over every level's grid. Concatenated levels
                # ascending, the grids keep the candidate index order, so the
                # total order over them is the reference's.
                cat_src, cat_dst, cat_valid, cat_scores = (
                    jnp.concatenate(cols) for cols in zip(*grids, strict=True)
                )
                k_step = min(int(max_new_per_level or 0), int(cat_src.shape[0]))
                top_idx = select(
                    cat_scores, cat_src, cat_dst, k_step, id_bound=num_units
                )
                top_level = unit_level[cat_src[top_idx]]
                for bucket_idx in range(num_buckets):
                    selections.append(
                        (
                            cat_src,
                            cat_dst,
                            cat_valid,
                            cat_scores,
                            top_idx,
                            top_level == bucket_idx,
                        )
                    )
            else:
                for flat_src, flat_dst, valid, flat_scores in grids:
                    top_idx = select(
                        flat_scores, flat_src, flat_dst, k, id_bound=num_units
                    )
                    filled = jnp.ones((k,), jnp.bool_)
                    selections.append(
                        (flat_src, flat_dst, valid, flat_scores, top_idx, filled)
                    )
        else:
            # Every bucket draws from the one shared candidate list. A
            # topological bucket admits only candidates sourced at its own
            # level, so the buckets' valid sets partition the list by source
            # level (PIPELINE keeps a single bucket): each candidate can only
            # be valid for its source level's bucket, and every other bucket
            # scores it -inf. Validity therefore merges into one mask, and
            # scoring, the within-step dedupe (a pair's copies share a source,
            # so a bucket) and the total-order sort run once over the whole
            # list. Each bucket's winners are then its own members in that
            # order, which is what a sort of the list with every other level
            # vetoed puts ahead of its first -inf candidate.
            valid = bucket_valid(0, global_src, global_dst)
            for bucket_idx in range(1, num_buckets):
                valid = valid | bucket_valid(bucket_idx, global_src, global_dst)
            flat_scores = scores_of(global_src, global_dst, valid)
            src_level = unit_level[global_src].astype(jnp.int32)
            if is_pipeline:
                assert num_buckets == 1  # PIPELINE keeps one bucket
                # The single bucket's winners, level-major: the step cap
                # below and the claim consume them levels ascending.
                if step_scope:
                    top_idx, filled = select_per_segment(
                        flat_scores,
                        global_src,
                        global_dst,
                        jnp.zeros(global_src.shape, jnp.int32),
                        1,
                        k,
                        id_bound=num_units,
                    )[0]
                    top_idx, filled = level_major(top_idx, filled, src_level[top_idx])
                else:
                    # Levels are below num_units (cosmetic, but bounded).
                    top_idx, filled = select_level_major(
                        flat_scores,
                        global_src,
                        global_dst,
                        src_level,
                        k,
                        num_units,
                        id_bound=num_units,
                    )
                selections.append(
                    (global_src, global_dst, valid, flat_scores, top_idx, filled)
                )
            elif step_scope:
                # One cap over all levels: the step's first k in the total
                # order, each claimed by its own source level's bucket.
                top_idx, filled = select_per_segment(
                    flat_scores,
                    global_src,
                    global_dst,
                    jnp.zeros(global_src.shape, jnp.int32),
                    1,
                    k,
                    id_bound=num_units,
                )[0]
                top_level = src_level[top_idx]
                for bucket_idx in range(num_buckets):
                    selections.append(
                        (
                            global_src,
                            global_dst,
                            valid,
                            flat_scores,
                            top_idx,
                            filled & (top_level == bucket_idx),
                        )
                    )
            else:
                for top_idx, filled in select_per_segment(
                    flat_scores,
                    global_src,
                    global_dst,
                    src_level,
                    num_buckets,
                    k,
                    id_bound=num_units,
                ):
                    selections.append(
                        (global_src, global_dst, valid, flat_scores, top_idx, filled)
                    )

        claims: list[GrowthClaim] = []
        claim_levels: list[jax.Array] = []
        for flat_src, flat_dst, valid, flat_scores, top_idx, filled in selections:
            top_src = flat_src[top_idx]
            top_dst = flat_dst[top_idx]
            top_valid = valid[top_idx]
            # A candidate is growable only if its score is finite. `scored`
            # sends every framework-invalid candidate (out-of-window, wrong
            # source level, or a duplicate of a live edge) to -inf, and a growth
            # policy likewise returns -inf to *veto* a candidate it must never
            # grow (e.g. a non-deeper edge that would break leveling) rather
            # than merely rank it last. Gating commitment on finiteness makes
            # -inf a hard veto: without it, a bucket whose free slots outnumber
            # its finite-scored candidates would back-fill the surplus with
            # vetoed edges, since top_k still surfaces them and `has_room`
            # alone would admit them.
            top_growable = filled & top_valid & jnp.isfinite(flat_scores[top_idx])
            if selection == "threshold":
                assert threshold_fn is not None  # _validate_growth_knobs
                thresh = jnp.asarray(threshold_fn(g), jnp.float32)
                top_growable = top_growable & (flat_scores[top_idx] >= thresh)

            # A committed candidate whose destination is not strictly
            # deeper than its source breaks the leveling invariant, so it
            # marks the network as needing a topological resort.
            level_preserving = unit_level[top_dst] > unit_level[top_src]
            values = commit_values(static, init_one, top_src, top_dst)
            claims.append(
                GrowthClaim(
                    growable=top_growable,
                    violating=~level_preserving,
                    values=values,
                )
            )
            claim_levels.append(unit_level[top_src])

        # The per-step cap applies across levels, level-ascending and in
        # selection order within a level: a growable candidate whose global
        # growable rank reaches the cap is dropped (it does not overflow --
        # the cap, not capacity, excluded it).
        if max_new_per_step is not None:
            cap = jnp.int32(max_new_per_step)
            prior = jnp.int32(0)
            capped: list[GrowthClaim] = []
            for claim in claims:
                grow32 = claim.growable.astype(jnp.int32)
                rank = jnp.cumsum(grow32) - 1 + prior
                capped.append(
                    dataclasses.replace(claim, growable=claim.growable & (rank < cap))
                )
                prior = prior + grow32.sum()
            claims = capped

        # Claim free slots for every bucket's growable candidates, in
        # candidate order, and write them. The claim is a prefix in the
        # free-slot order: the i-th growable candidate takes the i-th free
        # slot, the rest overflow.
        new_conns: list[Columns]
        tail_start = state.tail_start
        # The pipeline and Triton claims count their growth as the change in
        # live connections (unused, and so never computed, by the XLA claim).
        live_before = _live_conn_count(state.conns)

        def live_growth(conns: list[Columns]) -> jax.Array:
            grown = _live_conn_count(tuple(conns)) - live_before
            if shard_axis is not None:
                # Each shard counts its own slice of the arena; the step's
                # total is their sum, replicated like every other scalar on
                # the state.
                grown = monoid.sum_.collective(grown, shard_axis)
            return grown

        if is_pipeline:
            # One bucket: each level's own dead slots, then the shared tail.
            new_bucket, overflowed_p, resort_p, tail_start = pipeline_claim(
                state.conns[0],
                claims[0],
                claim_levels[0],
                unit_level,
                state.tail_start,
                shard_axis=shard_axis,
                num_shards=num_shards,
            )
            new_conns = [new_bucket]
            overflow, reassigning = jnp.any(overflowed_p), jnp.any(resort_p)
            grown_count = live_growth(new_conns)
            dropped = overflowed_p[None]
        elif use_triton:
            # A fused prune sweep's counts, when it made them in this claim's
            # blocks (see build_phases); otherwise triton_claim counts.
            fused_counts = None
            if free_sink is not None and all(
                entry is not None
                and entry[1] == free_block_length(cap, TRITON_CLAIM_BLOCK)
                for entry, cap in zip(free_sink, static.level_capacities, strict=True)
            ):
                fused_counts = [entry[0] for entry in free_sink]
            new_conns, overflow, reassigning, dropped = triton_claim(
                list(state.conns), claims, block_counts=fused_counts
            )
            grown_count = live_growth(new_conns)
        else:
            if jax.default_backend() == "gpu":
                # A GPU runs the claim's many small kernels one after another,
                # so the buckets share them.
                new_conns, overflowed_x, resort_x = xla_claim_buckets(
                    state.conns,
                    claims,
                    shard_axis=shard_axis,
                    num_shards=num_shards,
                    free_counts=free_sink,
                )
            else:
                # XLA:CPU overlaps one bucket's claim with the other buckets'
                # selection (one sort per bucket for a per-level shortlist),
                # which a joint claim would have to wait for.
                per_bucket = [
                    xla_claim(
                        bucket_conns,
                        claim,
                        shard_axis=shard_axis,
                        num_shards=num_shards,
                        free_counts=None if free_sink is None else free_sink[b],
                    )
                    for b, (bucket_conns, claim) in enumerate(
                        zip(state.conns, claims, strict=True)
                    )
                ]
                new_conns = [out[0] for out in per_bucket]
                overflowed_x = jnp.stack([out[1] for out in per_bucket])
                resort_x = jnp.stack([out[2] for out in per_bucket])
            # One reduction for both flags over every bucket.
            either = jnp.any(jnp.stack([overflowed_x, resort_x]), axis=(1, 2))
            overflow, reassigning = either[0], either[1]
            # Each committed candidate turns one distinct free slot live, so
            # the committed count is the growth. It is replicated already: it
            # needs no second pass over the dead masks, nor a collective.
            committed = jnp.stack([claim.growable for claim in claims]) & ~overflowed_x
            grown_count = jnp.sum(committed, dtype=jnp.int32)
            dropped = overflowed_x
        if on_overflow == "error":
            # Raises inline when the phase runs eagerly; under jit the
            # callback raises on the host when the step is consumed
            # (best-effort asynchronous, like any runtime error in XLA).
            jax.debug.callback(_raise_on_overflow, overflow)
        new_state = dataclasses.replace(
            state,
            conns=tuple(new_conns),
            needs_resort=state.needs_resort | reassigning,
            grown=grown_count.astype(jnp.int32),
            overflow=overflow,
            tail_start=tail_start,
        )
        remainder = GrowthRemainder(
            claims=tuple(
                dataclasses.replace(claim, growable=dropped[b])
                for b, claim in enumerate(claims)
            ),
            levels=tuple(lvl.astype(jnp.int32) for lvl in claim_levels),
        )
        return new_state, remainder

    def nothing_dropped() -> GrowthRemainder:
        # The remainder of a growth phase its trigger skipped: same shapes as
        # add_conn_phase's, nothing to claim.
        values = {
            spec.name: jnp.zeros((k,), spec.dtype)
            for spec in static.conn_fields
            if spec.name != DEAD.name
        }
        claim = GrowthClaim(
            growable=jnp.zeros((k,), jnp.bool_),
            violating=jnp.zeros((k,), jnp.bool_),
            values=values,
        )
        return GrowthRemainder(
            claims=(claim,) * num_buckets,
            levels=(jnp.zeros((k,), jnp.int32),) * num_buckets,
        )

    interval = int(getattr(net, "structural_interval", 1))
    gated: Callable[
        [NetworkState[GS], StepInputs], tuple[NetworkState[GS], GrowthRemainder]
    ]
    if trigger == "every_step" and interval == 1:
        gated = add_conn_phase
    else:

        def gated(
            state: NetworkState[GS], inputs: StepInputs
        ) -> tuple[NetworkState[GS], GrowthRemainder]:
            fire = jnp.bool_(True)
            if interval > 1:
                fire = fire & ((state.step % jnp.int32(interval)) == jnp.int32(0))
            if trigger == "on_units_added":
                fire = fire & (state.units_added > jnp.int32(0))
            elif trigger == "when":
                assert when_fn is not None  # _validate_growth_knobs
                fire = fire & jnp.asarray(when_fn(state.globals_), jnp.bool_)
            elif isinstance(trigger, tuple):  # ("every", n): step % n == 0
                fire = fire & ((state.step % jnp.int32(trigger[1])) == jnp.int32(0))

            def skip(
                st: NetworkState[GS], _: StepInputs
            ) -> tuple[NetworkState[GS], GrowthRemainder]:
                return (
                    dataclasses.replace(
                        st, grown=jnp.int32(0), overflow=jnp.bool_(False)
                    ),
                    nothing_dropped(),
                )

            out: tuple[NetworkState[GS], GrowthRemainder] = jax.lax.cond(
                fire, add_conn_phase, skip, state, inputs
            )
            return out

    # Named like the phase it wraps (add_conn_phase, or gated for a trigger).
    @functools.wraps(gated, assigned=("__name__", "__qualname__"))
    def sinked(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        # Written OUTSIDE any trigger/interval cond: a sink write inside a
        # traced branch would leak the branch-local tracer.
        new_state, remainder = gated(state, inputs)
        if overflow_sink is not None:
            overflow_sink[0] = new_state.overflow
        if remainder_sink is not None:
            remainder_sink[0] = remainder
        return new_state, jnp.float32(0.0)

    return sinked


def build_growth_retry[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Callable[
    [NetworkState[GS], GrowthRemainder], tuple[NetworkState[GS], GrowthRemainder]
]:
    """Claim an overflowing growth phase's dropped candidates, after a regrow.

    The second half of growth's overflow recovery: the step ran once, its
    growth phase dropped the candidates in `remainder` (`build_add_conn_phase`'s
    `remainder_sink`), and the `Driver` grew the full buckets. This claims those
    candidates, in the total order, into the state's free slots -- the same
    claim rule as the step (`xla_claim_buckets` per TOPOLOGICAL bucket,
    `pipeline_claim` for PIPELINE) with the values the step already computed.
    An overflowing level claimed every free slot it may use before dropping a
    candidate, and a regrow appends never-used slots at the end of a bucket,
    so its remainder lands in exactly the slots growth would have filled had
    the bucket been that large from the start. No other phase runs and the
    step counter is untouched.

    The returned state's `grown` adds the newly committed edges to the step's,
    its `overflow` is whether candidates are still left (the bucket must grow
    again), and `needs_resort` also counts the new edges.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: The network's trait class.
        static: The regrown static configuration.

    Returns:
        `(state, remainder) -> (state, still dropped)`.
    """
    shard_axis = _shard_axis(static)
    num_shards = static.sharding.num_shards if static.sharding is not None else 1
    is_pipeline = net.propagation is Propagation.PIPELINE

    def retry(
        state: NetworkState[GS], remainder: GrowthRemainder
    ) -> tuple[NetworkState[GS], GrowthRemainder]:
        claims = remainder.claims
        tail_start = state.tail_start
        if is_pipeline:
            new_bucket, dropped_p, resort_p, tail_start = pipeline_claim(
                state.conns[0],
                claims[0],
                remainder.levels[0],
                state.units[LEVEL.name],
                state.tail_start,
                shard_axis=shard_axis,
                num_shards=num_shards,
            )
            new_conns, dropped, resort = [new_bucket], dropped_p[None], resort_p[None]
        else:
            new_conns, dropped, resort = xla_claim_buckets(
                state.conns, claims, shard_axis=shard_axis, num_shards=num_shards
            )
        committed = jnp.stack([claim.growable for claim in claims]) & ~dropped
        new_state = dataclasses.replace(
            state,
            conns=tuple(new_conns),
            needs_resort=state.needs_resort | jnp.any(resort),
            grown=state.grown + jnp.sum(committed, dtype=jnp.int32),
            overflow=jnp.any(dropped),
            tail_start=tail_start,
        )
        left = GrowthRemainder(
            claims=tuple(
                dataclasses.replace(claim, growable=dropped[b])
                for b, claim in enumerate(claims)
            ),
            levels=remainder.levels,
        )
        return new_state, left

    return retry
