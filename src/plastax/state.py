"""Network state: static config (jit cache key).

NetworkStatic meta fields must stay hashable primitives, so the SoA fields
need to be of known size before the jit. These are only checked once, when
jax traces the function/network.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Int32

from plastax._types import PRUNED, ConnField, Propagation, ShardSpec, UnitField, _Field

# A run of consecutive slots or unit ids, `[start, stop)`.
type Span = tuple[int, int]


def cut(column: Array, span: Span) -> Array:
    """The part of a column a span covers.

    Args:
        column: a column, `(n,)`.
        span: the slots `[start, stop)`.

    Returns:
        `column[start:stop]`, or the column itself when the span is all of it,
        so that a phase over everything traces what it did before spans.
    """
    start, stop = span
    return column if (start, stop) == (0, column.shape[0]) else column[start:stop]


def put(column: Array, span: Span, values: Array) -> Array:
    """A column with the part a span covers replaced.

    Args:
        column: a column, `(n,)`.
        span: the slots `[start, stop)`.
        values: the new values of those slots, `(stop - start,)`.

    Returns:
        The column with `values` at the span, or `values` itself when the span
        is all of the column.
    """
    start, stop = span
    if (start, stop) == (0, column.shape[0]):
        return values
    return column.at[start:stop].set(values)


@dataclasses.dataclass(frozen=True)
class Run:
    """The slots one block of connections occupies in one bucket.

    Attributes:
        bucket: The bucket.
        start: The first slot of the run.
        stop: One past its last slot. The run is as long as the block's
            capacity in this bucket; slots past the block's connections are
            dead.
    """

    bucket: int
    start: int
    stop: int


@dataclasses.dataclass(frozen=True)
class Layout:
    """Where each block of a network built from a topology is stored.

    A block of units is a run of consecutive unit ids. A block of connections is
    one run of slots in each bucket it has sources in, and the runs of a bucket
    follow one another in the order the blocks were written. What is left of a
    bucket after its runs is spare and belongs to no block. Whether an element
    is in a block is then a comparison with two integers that are known when a
    step is compiled.

    Attributes:
        unit_runs: For each block of units, in the order of the build record,
            its unit ids as `(start, stop)`. Input units are in no block.
        conn_runs: For each block of connections, in the order of the build
            record, its runs, one per bucket it has sources in, by ascending
            bucket. Empty for a block with no connections.
        spare: For each bucket, its spare slots as `(start, stop)`.
    """

    unit_runs: tuple[tuple[int, int], ...]
    conn_runs: tuple[tuple[Run, ...], ...]
    spare: tuple[tuple[int, int], ...]


@dataclasses.dataclass(frozen=True)
class UnitRun:
    """Consecutive unit ids, in row-major order over a shape.

    Attributes:
        start: The first unit id.
        shape: The shape the ids are arranged in: `start + arange(size)`,
            reshaped.
    """

    start: int
    shape: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class UnitRuns:
    """The unit ids of a network with no connection rows, as consecutive runs.

    Every unit is in exactly one run. Every end of every dense block is one
    whole run, the units of a run are on one level, and a run is either all
    inputs or holds none: so a pass may hold a unit column as one array for
    each run, read a block's end as a run's array and write a level's units
    run by run (`plastax.dense.split`,
    `plastax.phases.dense._passes.build_dense_forward`).

    Attributes:
        bounds: The ids the runs start and stop at, ascending, from 0 to the
            number of units: run `k` is the ids `bounds[k]` up to, and not
            including, `bounds[k + 1]`.
        levels: The level of each run's units.
    """

    bounds: tuple[int, ...]
    levels: tuple[int, ...]

    def of(self, end: UnitRun) -> int:
        """Say which run an end of a block is.

        Args:
            end: The end.

        Returns:
            The run's place in `bounds`.

        Raises:
            ValueError: The end is not one whole run.
        """
        stop = end.start + int(np.prod(end.shape, dtype=np.int64))
        for k in range(len(self.levels)):
            if (self.bounds[k], self.bounds[k + 1]) == (end.start, stop):
                return k
        raise ValueError(
            f"The units {end.start} to {stop - 1} are not one of the runs "
            f"{self.bounds}."
        )


@dataclasses.dataclass(frozen=True)
class Convolution:
    """How a block of connections is one convolution of its sources.

    The block's sources are a grid of units with channels last, its
    destinations another, and its weights a kernel of shape
    `kernel + (channels, features)`: the operands of
    `jax.lax.conv_general_dilated` for one sample.

    Attributes:
        stride: The step between windows along each spatial axis.
        padding: The zeros before and after each spatial axis.
        dilation: The step between the kernel's taps along each spatial axis.
    """

    stride: tuple[int, ...]
    padding: tuple[tuple[int, int], ...]
    dilation: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class Pooling:
    """How a block of connections is one max pooling of its sources.

    The block's sources are a grid of units with channels last and its
    destinations another with the same channels: the operand and the result
    of `jax.lax.reduce_window` with `max` for one sample, each channel pooled
    apart. The block's weights are not read.

    Attributes:
        window: The window's length along each spatial axis.
        stride: The step between windows along each spatial axis.
        padding: The places before and after each spatial axis that a window
            may reach and that hold nothing: they never win a maximum.
    """

    window: tuple[int, ...]
    stride: tuple[int, ...]
    padding: tuple[tuple[int, int], ...]


@dataclasses.dataclass(frozen=True)
class DenseBlock:
    """One block of connections run as a tensor operation, not stored as rows.

    The block is two sets of units and an array of weights that broadcast to
    one shape, as the two handles and the weights of the `CreateConnections`
    call did. Entry `k` of that shape is the connection from the source at `k`
    to the destination at `k`, using the weight at `k`; an operand that lacks
    an axis, or is 1 along it, is the same all along it. Static: known when
    the step is compiled.

    Attributes:
        path: The path of the layer that made the block.
        shape: The shape the two ends and the weights broadcast to.
        src: The source units: a run, or their ids in row-major order of
            `src_shape` for units that are not consecutive.
        src_shape: The shape of the source handle.
        dst: The destination units, likewise.
        dst_shape: The shape of the destination handle.
        weight_shape: The shape of the block's weights, and of every array in
            its entry of `NetworkState.dense`. `shape` for a block in which
            every connection has its own weight.
        level: The level every source unit is on: the block sends when the
            connections whose sources are on that level do.
        conv: None for a block that is the plain product of its three
            operands. Otherwise the block is a convolution: `src_shape` is the
            input grid with its channels, `dst_shape` the output grid with its
            features, `weight_shape` the kernel, and `shape` is not used.
        pool: None, or the block is a max pooling: `src_shape` is the input
            grid with its channels and `dst_shape` the output grid with the
            same channels. It is not a product: what it sends forward is
            combined with `max`, and its weights are not read.
        src_constant: The activation every source holds, when every source
            is a constant unit and they all hold the same value: the `one`
            of a bias. None otherwise, and for a network that does not
            propagate topologically, in which a constant is not kept. A
            step uses the value in place of reading the sources' activation
            (`plastax.dense.source_values`), as a function adds a bias
            without multiplying it by 1.
        masked: Whether the block's connections may be pruned or grown. Such a block
            has an array `dead` of its `weight_shape` in its entry of
            `NetworkState.dense`: a weight that is dead there is left out of
            every product (`plastax.dense.weights`) and is not stepped by the
            update, and keeps the value it had until its place is grown again.
            False for a block whose layer has no pruning and no growth, which
            has no such array.
        capacity: The most connections the block may hold, for a block that
            started with some of its pairs left out (`where=`): the number it
            started with, which its growth does not pass. None for a block
            that started with every pair, which can hold no more than it has
            places.
    """

    path: tuple[str, ...]
    shape: tuple[int, ...]
    src: UnitRun | tuple[int, ...]
    src_shape: tuple[int, ...]
    dst: UnitRun | tuple[int, ...]
    dst_shape: tuple[int, ...]
    weight_shape: tuple[int, ...]
    level: int
    conv: Convolution | None = None
    pool: Pooling | None = None
    src_constant: float | None = None
    masked: bool = False
    capacity: int | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class NetworkStatic:
    """Static network configuration.

    Attributes:
        num_units: number of unit slots: the unit count, or the network's
            unit capacity when it declares one (`Network.config.unit_capacity`).
        propagation: propagation mode used to advance the network.
        unit_fields: field specs defining the unit column layout.
        conn_fields: field specs defining the connection column layout.
        level_capacities: bucket capacities. PIPELINE uses a 1-tuple;
            TOPOLOGICAL uses one bucket per source level.
        kahn_max_depth: Kahn-order depth bound, or None to derive it as
            num_units.
        input_ids: builder-recorded unit ids that StepInputs scatters onto.
        output_ids: builder-recorded unit ids that the loss clamps targets
            to.
        sharding: Scheme-A sharding config, or None for a single device.
        capacity_headroom: the dead-slot fraction every bucket sizing
            (build, grow_bucket, resort) reserves above the live count.
        capacity_align: the capacity rounding for that sizing: None for a
            power of two, an int for a multiple of it (topo.capacity_policy).
        seed: the network seed keying the framework's counter-based RNG
            (`plastax.rng`), copied from `Network.config.seed` at build time.
        deepest_grows: whether the TOPOLOGICAL bucket list includes a bucket
            for the deepest unit level. Set when the net declares a growth
            rule: a forward DAG never sources an edge at its deepest level,
            but growth may (the committed edge is backward and triggers a
            resort), so the bucket must exist for the claim to land in.
            Resort preserves the convention.
        input_shape: the shape a step's inputs are given in, when the network
            declares one (a network built from a topology). The step flattens
            it in row-major order onto `input_ids`. None for the flat
            `(len(input_ids),)` vector.
        output_shape: the same for a step's targets and for the outputs it
            returns, over `output_ids`. None for the flat
            `(len(output_ids),)` vector.
        layout: where each block is stored, for a network built from a
            topology that does not grow connections of its own. None otherwise:
            a network built from edge arrays has no blocks, and growth between
            arbitrary units moves connections out of their runs.
        num_shared: how many weights are shared between connections: the
            length of every column of `NetworkState.shared`. 0 for a network in
            which every connection has its own weight.
        dense: the blocks of connections that are run as tensor operations and
            have no rows, in the order of the build record. Each has an entry
            in `NetworkState.dense`. Empty for a network with none.
        unit_runs: the unit ids as consecutive runs, for a network whose every
            block is in `dense` with each end one whole run (`UnitRuns`). None
            for any other network: one with a block on connection rows, or
            with a block whose end is not consecutive ids or is only part of
            another block's end.
    """

    num_units: int = dataclasses.field(metadata=dict(static=True))
    propagation: Propagation = dataclasses.field(metadata=dict(static=True))
    unit_fields: tuple[UnitField[np.generic], ...] = dataclasses.field(
        metadata=dict(static=True)
    )
    conn_fields: tuple[ConnField[np.generic], ...] = dataclasses.field(
        metadata=dict(static=True)
    )
    level_capacities: tuple[int, ...] = dataclasses.field(metadata=dict(static=True))
    kahn_max_depth: int | None = dataclasses.field(metadata=dict(static=True))
    input_ids: tuple[int, ...] = dataclasses.field(metadata=dict(static=True))
    output_ids: tuple[int, ...] = dataclasses.field(metadata=dict(static=True))
    sharding: ShardSpec | None = dataclasses.field(
        default=None, metadata=dict(static=True)
    )
    capacity_headroom: float = dataclasses.field(
        default=0.0, metadata=dict(static=True)
    )
    capacity_align: int | None = dataclasses.field(
        default=None, metadata=dict(static=True)
    )
    seed: int = dataclasses.field(default=0, metadata=dict(static=True))
    deepest_grows: bool = dataclasses.field(default=False, metadata=dict(static=True))
    input_shape: tuple[int, ...] | None = dataclasses.field(
        default=None, metadata=dict(static=True)
    )
    output_shape: tuple[int, ...] | None = dataclasses.field(
        default=None, metadata=dict(static=True)
    )
    layout: Layout | None = dataclasses.field(default=None, metadata=dict(static=True))
    num_shared: int = dataclasses.field(default=0, metadata=dict(static=True))
    dense: tuple[DenseBlock, ...] = dataclasses.field(
        default=(), metadata=dict(static=True)
    )
    unit_runs: UnitRuns | None = dataclasses.field(
        default=None, metadata=dict(static=True)
    )


Columns = dict[str, Array]  # keyed by the field's name; one array per SOA tag


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class NetworkState[GS]:
    """Mutable arena state: unit/conn columns plus user-defined globals.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Attributes:
        units: per-unit columns, each array shaped (num_units,).
        conns: per-level connection columns; conns[i] is sized to
            level_capacities[i].
        globals_: user-defined global state, opaque to the framework.
        needs_resort: scalar flag raised by growth when a committed edge
            breaks the leveling invariant (same-level or backward). The
            driver reads it between steps and resorts a TOPOLOGICAL network;
            a PIPELINE network never resorts, so there the flag is only
            informational (and sticky).
        step: scalar count of completed framework steps. It reads 0 during
            the first step's phases and is incremented once at the end of
            every step (a batched step counts as one); rules and the
            counter-based RNG key on the pre-increment value.
        grown: connections committed by this step's growth phase (0 when the
            phase was elided, skipped by its trigger, or grew nothing).
        overflow: whether this step's growth phase dropped selected
            candidates for lack of free capacity.
        units_added: units added by this step's unit-addition phase (0 when
            the phase was elided or skipped by `structural_interval`); the
            growth trigger "on_units_added" reads it.
        unit_overflow: whether this step's unit-addition phase dropped a
            spawn for lack of a free unit slot.
        tail_start: PIPELINE only (0 under TOPOLOGICAL): the single bucket's
            high-water mark. Slots below it have held a connection; slots
            from it up are the never-used tail that growth spills into once
            a source level's own dead slots run out.
        shared: the store of shared weights: for each field that belongs to a
            shared weight, one array with a value for each of the
            `static.num_shared` weights. A connection that uses one names it in
            its `weight_index` column. Empty for a network in which every
            connection has its own weight, which then has no such column.
        dense: for each block of `static.dense`, in order, its arrays by field
            name, each of the block's `weight_shape`: its weights under
            `"weight"`, and for a block that may be pruned
            (`DenseBlock.masked`) which of them are dead under `"dead"`.
            Empty for a network with no such block.
    """

    units: Columns
    conns: tuple[Columns, ...]
    globals_: GS
    needs_resort: Bool[Array, ""]
    step: Int32[Array, ""] = dataclasses.field(default_factory=lambda: jnp.int32(0))
    grown: Int32[Array, ""] = dataclasses.field(default_factory=lambda: jnp.int32(0))
    overflow: Bool[Array, ""] = dataclasses.field(
        default_factory=lambda: jnp.bool_(False)
    )
    units_added: Int32[Array, ""] = dataclasses.field(
        default_factory=lambda: jnp.int32(0)
    )
    unit_overflow: Bool[Array, ""] = dataclasses.field(
        default_factory=lambda: jnp.bool_(False)
    )
    tail_start: Int32[Array, ""] = dataclasses.field(
        default_factory=lambda: jnp.int32(0)
    )
    shared: Columns = dataclasses.field(default_factory=dict)
    dense: tuple[Columns, ...] = ()


def _filled_columns(specs: tuple[_Field[Any], ...], capacity: int) -> Columns:
    """One (capacity,) array per spec, filled with that spec's default."""
    # np.asarray: jnp.full's ArrayLike excludes the bare np.generic that
    # _Field[np.generic].default erases to; an ndarray is accepted.
    return {
        spec.name: jnp.full((capacity,), np.asarray(spec.default), dtype=spec.dtype)
        for spec in specs
    }


def make_empty_state[GS](static: NetworkStatic, globals_: GS) -> NetworkState[GS]:
    """Allocate arenas at capacity, with all conn slots dead (tombstoned).

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        static: static network configuration giving the arena sizes.
        globals_: initial user-defined global state.

    Returns:
        A freshly allocated NetworkState with no live connections.
    """
    units = _filled_columns(static.unit_fields, static.num_units)
    conns = tuple(
        _filled_columns(static.conn_fields, capacity)
        for capacity in static.level_capacities
    )
    return NetworkState(
        units=units,
        conns=conns,
        globals_=globals_,
        needs_resort=jnp.bool_(False),
        step=jnp.int32(0),
        grown=jnp.int32(0),
        overflow=jnp.bool_(False),
        units_added=jnp.int32(0),
        unit_overflow=jnp.bool_(False),
        tail_start=jnp.int32(0),
    )


def live_conn_count[GS](state: NetworkState[GS], level: int | None = None) -> Array:
    """Count live connections.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        state: network state to count connections in.
        level: bucket to count, or None to sum across all buckets.

    Returns:
        Scalar array with the live connection count.
    """
    if level is not None:
        return jnp.sum(~state.conns[level]["dead"])
    total = jnp.asarray(0, dtype=jnp.int32)
    for columns in state.conns:
        total = total + jnp.sum(~columns["dead"])
    return total


def live_unit_mask(units: Columns) -> Bool[Array, " num_units"] | None:
    """The unit slots that hold a live unit, or None when every slot does.

    A network that declares a unit capacity carries the `PRUNED` column, and a
    slot is live when it is not marked there. Without that column every slot
    is a live unit, and callers skip the mask entirely, so a network without a
    unit capacity traces no masking equations.

    Args:
        units: the unit columns (batched or not; the mask has their shape).

    Returns:
        The boolean live mask, or None when the network has no `PRUNED`
        column.
    """
    pruned = units.get(PRUNED.name)
    return None if pruned is None else ~pruned


def live_unit_count[GS](state: NetworkState[GS]) -> Array:
    """Count live units: every slot, minus those `PRUNED` marks.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        state: network state to count units in.

    Returns:
        Scalar int32 array with the live unit count.
    """
    live = live_unit_mask(state.units)
    if live is None:
        return jnp.asarray(next(iter(state.units.values())).shape[0], jnp.int32)
    return jnp.sum(live, dtype=jnp.int32)


def grow_bucket[GS](
    static: NetworkStatic, state: NetworkState[GS], level: int
) -> tuple[NetworkStatic, NetworkState[GS]]:
    """Pad one bucket's columns, host-side, and produce a new static/state.

    Pure old-state -> new-state; the caller retraces once against the new
    static config and host-side reallocation. The padding is never-used, so
    in PIPELINE mode it extends the bucket's tail (`tail_start` stays put).

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        static: current static config, whose level_capacities is grown.
        state: current network state, whose bucket columns are padded.
        level: bucket index to grow.

    Returns:
        The new (static, state) pair with the bucket at `level` grown.
    """
    # Local import: topo.py imports NetworkState/NetworkStatic from this
    # module at top level, so a module-level import here would cycle.
    from plastax.topo import capacity_policy

    old_capacity = static.level_capacities[level]
    live = int(live_conn_count(state, level))
    # Seeding the policy with live+1 seeks headroom for one more live slot;
    # the geometric floor (2x for power-of-two rounding, 1.5x for aligned
    # rounding, which exists to keep memory tight) guarantees genuine growth
    # even when grow_bucket is invoked well before the bucket is full, so
    # repeated overflows cost O(log) retraces.
    policy = capacity_policy(
        live + 1, headroom=static.capacity_headroom, align=static.capacity_align
    )
    if static.capacity_align is None:
        floor = old_capacity * 2
    else:
        floor = capacity_policy(
            old_capacity + old_capacity // 2, align=static.capacity_align
        )
    new_capacity = max(policy, floor)
    pad = new_capacity - old_capacity

    old_columns = state.conns[level]
    grown_columns: Columns = {
        spec.name: jnp.concatenate(
            [
                old_columns[spec.name],
                jnp.full((pad,), np.asarray(spec.default), dtype=spec.dtype),
            ]
        )
        for spec in static.conn_fields
    }
    new_conns = tuple(
        grown_columns if i == level else columns
        for i, columns in enumerate(state.conns)
    )
    new_level_capacities = tuple(
        new_capacity if i == level else capacity
        for i, capacity in enumerate(static.level_capacities)
    )

    new_static = dataclasses.replace(static, level_capacities=new_level_capacities)
    new_state = NetworkState(
        units=state.units,
        conns=new_conns,
        globals_=state.globals_,
        needs_resort=state.needs_resort,
        step=state.step,
        grown=state.grown,
        overflow=state.overflow,
        units_added=state.units_added,
        unit_overflow=state.unit_overflow,
        tail_start=state.tail_start,
    )
    return new_static, new_state
