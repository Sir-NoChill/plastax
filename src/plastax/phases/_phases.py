"""The builders of the phases a step runs.

Forward, backward, loss, reset, unit and connection updates, unit pruning and
addition, connection pruning.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from plastax import dense
from plastax._types import (
    ACTIVATION,
    DEAD,
    FROM_ID,
    LEVEL,
    PRUNED,
    TO_ID,
    ConnIdx,
    Propagation,
    UnitIdx,
)
from plastax.network import Network
from plastax.policies._conn import prunes_per_weight
from plastax.policies._loss import group_positions, whole_output_loss
from plastax.state import (
    Columns,
    NetworkState,
    NetworkStatic,
    cut,
    live_unit_mask,
    put,
)
from plastax.sweep import (
    build_conn_update,
    unit_id_mask,
)
from plastax.views import ConnView, UnitView

if TYPE_CHECKING:
    pass
from plastax.phases._scopes import (
    Phase,
    StepInputs,
    bucket_spans,
    phase_scopes,
    shared_store,
)
from plastax.phases._update import (
    prune_weights,
    reduce_uses_by_weight,
    run_contributions,
    step_shared,
    sweep_bucket_runs,
    update_runs,
)
from plastax.phases._walk import walk_of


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
        ("forward_pass", build_forward_phase(net, static))
    ]
    if net.loss is not None:
        phases.append(("loss", build_loss_phase(net, static)))
    if phase_scopes(net, static).backward is not None:
        phases.append(("backward_pass", build_backward_phase(net, static)))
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


def build_forward_phase[GS](net: type[Network[GS]], static: NetworkStatic) -> Phase[GS]:
    if net.config.propagation is Propagation.PIPELINE:
        # level_capacities is a 1-tuple -- the single flat bucket is
        # state.conns[0]: no level structure, one hop per step, every unit
        # but the inputs written. An input keeps what the step's input
        # scatter wrote.
        walk = walk_of(phase_scopes(net, static).forward, static, forward=True)
        not_input = ~unit_id_mask(static.input_ids, static.num_units)

        def forward_phase(
            state: NetworkState[GS], inputs: StepInputs
        ) -> tuple[NetworkState[GS], Float[Array, ""]]:
            del inputs
            g = state.globals_
            accs = walk.accumulate(
                state.units,
                state.conns[0],
                0,
                walk.identities(),
                g,
                shared_store(state),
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
    walk = walk_of(phase_scopes(net, static).forward, static, forward=True)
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
                units, state.conns[level_idx], level_idx, accs, g, shared_store(state)
            )
            accs = walk.send_dense(units, state.dense, level_idx, accs)
            finalize = (unit_level == level_idx + 1) & not_input
            units, accs = walk.apply(units, accs, g, finalize)
        return dataclasses.replace(state, units=units), jnp.float32(0.0)

    return forward_phase


def build_backward_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    if net.config.propagation is Propagation.PIPELINE:
        # No level structure, one flat bucket, every unit Applied
        # unconditionally, inputs included.
        pass_ = phase_scopes(net, static).backward
        assert pass_ is not None  # only built when some unit has a backward half
        walk = walk_of(pass_, static, forward=False)
        everyone = jnp.ones((static.num_units,), dtype=jnp.bool_)

        def backward_phase(
            state: NetworkState[GS], inputs: StepInputs
        ) -> tuple[NetworkState[GS], Float[Array, ""]]:
            del inputs
            g = state.globals_
            accs = walk.accumulate(
                state.units,
                state.conns[0],
                0,
                walk.identities(),
                g,
                shared_store(state),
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
    walk = walk_of(pass_, static, forward=False)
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
                units, state.conns[level_idx], level_idx, accs, g, shared_store(state)
            )
            accs = walk.send_dense(units, state.dense, level_idx, accs)
            finalize = (unit_level == level_idx) & not_input
            units, accs = walk.apply(units, accs, g, finalize)
        return dataclasses.replace(state, units=units), jnp.float32(0.0)

    return backward_phase


def build_loss_phase[GS](net: type[Network[GS]], static: NetworkStatic) -> Phase[GS]:
    loss = net.loss
    assert loss is not None  # build_phases only calls this when set
    # One call over the whole output set: the policy returns the scalar loss
    # and the (num_outputs,) seed, and the seed lands in its declared column
    # with one scatter. Trace and compile cost stay independent of the output
    # count, which matters for extreme multi-label classification (10^5-10^6
    # output units).
    output_ids = jnp.asarray(static.output_ids, dtype=jnp.int32)
    seed_name = loss.seed_field.name
    # A loss with an axis is called once for each group of outputs along it.
    calculate_loss = whole_output_loss(
        loss,
        group_positions(
            loss, len(static.output_ids), static.output_shape, net.__name__
        ),
    )

    def loss_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        # StepInputs.targets is None only when net.loss is None (`StepInputs`
        # docstring); build_phases only reaches here when net.loss is set.
        assert inputs.targets is not None
        value, seed = calculate_loss(
            UnitView(state.units), output_ids, inputs.targets, state.globals_
        )
        units = dict(state.units)
        units[seed_name] = dense.set_at(units[seed_name], static.output_ids, seed)
        return dataclasses.replace(state, units=units), value

    return loss_phase


def build_reset_global_phase[GS](net: type[Network[GS]]) -> Phase[GS]:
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
                runs = update_runs(conns, scope.spans)
                parts = run_contributions(policy, units, conns, shared, g, runs)
                totals = reduce_uses_by_weight(
                    policy.combine, parts, conns, runs, num_shared
                )
                conns, shared = step_shared(
                    policy, conns, shared, g, runs, parts, totals
                )
            state = dataclasses.replace(state, conns=conns, shared=shared)
            return state, jnp.float32(0.0)
        for sweep, spans in sweeps:
            conns = tuple(
                sweep_bucket_runs(sweep, units, bucket, g, spans, index)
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
    max_level = int(net.config.max_levels) - 1
    interval = int(net.config.structural_interval)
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
            c_view = ConnView(bucket_conns, shared_store(state))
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

                for span in bucket_spans(scope.spans, index, bucket_conns):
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
        store = shared_store(state)
        for scope in scopes:
            if not prunes_per_weight(scope.policy):
                continue
            # Checked when the network is built: every layer it is given to
            # shares its weights, so there is a store.
            assert store is not None
            runs = [
                (index, span)
                for index, bucket in enumerate(new_conns)
                for span in bucket_spans(scope.spans, index, bucket)
            ]
            new_conns = prune_weights(scope.policy, new_conns, store, g, runs)
        return dataclasses.replace(state, conns=new_conns), jnp.float32(0.0)

    return prune_conn_phase
