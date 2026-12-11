"""Host-side network construction (pre-jit, eager, plain numpy).

Mirrors the manual construction path of the C++ examples: add units and
connections imperatively, then finalize into (NetworkStatic, NetworkState).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jaxtyping import PRNGKeyArray

from plastax import topo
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
    Propagation,
    ShardSpec,
    UnitField,
)
from plastax.distributed import _addressable_window, _place, _shardings_for_spec
from plastax.network import (
    Network,
    refuse_what_is_not_built,
    reject_sharded_unit_lifecycle,
)
from plastax.state import Columns, Layout, NetworkState, NetworkStatic, Run
from plastax.topology import Topology

# Values a caller may pass into add_unit/add_conn **kwargs, widened with the
# numpy-scalar field default that fills in unset fields (kept private to
# the module).
FieldValue = float | int | bool | np.generic


@dataclasses.dataclass(frozen=True)
class BlockSpan:
    """One block of connections among the edge arrays given to `from_edges`.

    The blocks are consecutive: the first `size` edges are the first block's,
    the next block's follow, and so on.

    Attributes:
        size: How many edges the block has.
        capacity: How many slots the block is given, or None for exactly as
            many as it has edges in each bucket. A number is at least `size`,
            and is only possible for a block whose edges all land in one
            bucket.
        free: For a block with no edges that is to be grown into: its runs of
            free slots, each as the bucket it is in and how many slots it has.
            Its edges would otherwise say where it is stored. Empty for every
            other block; given, `capacity` is their sum.
    """

    size: int
    capacity: int | None = None
    free: tuple[tuple[int, int], ...] = ()


def _window_column(
    spec: ConnField[np.generic],
    order: np.ndarray,
    slots: np.ndarray | None,
    w_lo: int,
    w_hi: int,
    src_arr: np.ndarray,
    dst_arr: np.ndarray,
    conn_columns: dict[str, np.ndarray],
) -> np.ndarray:
    """Materialise arena positions ``[w_lo, w_hi)`` of one padded conn column.

    The full column holds the bucket's live edges (in its sorted ``order``),
    the k-th of them at slot ``slots[k]``, and the field default (a tombstone,
    for ``dead``) at every other slot. ``slots`` is ascending; None puts the
    edges first, at slots ``0 .. len(order) - 1``. This builds only the window.
    ``w_lo == 0`` and ``w_hi == capacity`` reproduce the full column; a
    per-shard band builds just that shard's slice without ever allocating the
    whole column.
    """
    if slots is None:
        first, last = min(w_lo, order.size), min(w_hi, order.size)
        at = np.arange(first, last) - w_lo
    else:
        first, last = (int(k) for k in np.searchsorted(slots, (w_lo, w_hi)))
        at = slots[first:last] - w_lo
    column = np.full((w_hi - w_lo,), spec.default, dtype=spec.dtype)
    if last > first:
        sub = order[first:last]
        vals: np.ndarray
        if spec.name == FROM_ID.name:
            vals = src_arr[sub]
        elif spec.name == TO_ID.name:
            vals = dst_arr[sub]
        elif spec.name == DEAD.name:
            vals = np.zeros((last - first,), dtype=np.bool_)
        else:
            vals = conn_columns[spec.name][sub]
        column[at] = np.asarray(vals).astype(spec.dtype)
    return column


class NetworkBuilder[GS]:
    """Construct a network host-side, unit by unit and connection by connection.

    Callers add units and connections imperatively, then call finalize() to
    freeze the result into a (NetworkStatic, NetworkState) pair.

    Type Args:
        GS: The network's globals type.
    """

    def __init__(self, net: type[Network[GS]], globals_: GS) -> None:
        refuse_what_is_not_built(net)
        self.net = net
        self.globals_ = globals_
        # PRUNED (unit-slot liveness) exists only when the net declares a
        # unit capacity, so a net without one keeps its exact column layout.
        self._unit_fields: tuple[UnitField[np.generic], ...] = (
            ACTIVATION,
            LEVEL,
            *((PRUNED,) if net.config.unit_capacity is not None else ()),
            *net.fields()[0],
        )
        self._conn_fields: tuple[ConnField[np.generic], ...] = (
            FROM_ID,
            TO_ID,
            DEAD,
            WEIGHT,
            *net.fields()[1],
        )
        # level is derived at finalize() time (topo.initial_levels) and
        # pruned from the unit capacity, never user-settable; from_id/to_id/
        # dead are add_conn's positional args and derived tombstone state, not
        # settable via **field_values.
        self._settable_unit_fields: dict[str, UnitField[np.generic]] = {
            spec.name: spec
            for spec in self._unit_fields
            if spec.name not in (LEVEL.name, PRUNED.name)
        }
        self._settable_conn_fields: dict[str, ConnField[np.generic]] = {
            spec.name: spec
            for spec in self._conn_fields
            if spec.name not in (FROM_ID.name, TO_ID.name, DEAD.name)
        }
        self._units: list[dict[str, FieldValue]] = []
        self._conn_src: list[int] = []
        self._conn_dst: list[int] = []
        self._conn_values: list[dict[str, FieldValue]] = []
        self._input_ids: list[int] = []
        self._output_ids: list[int] = []

    @classmethod
    def from_topology(
        cls,
        net: type[Network[GS]],
        topology_fn: Callable[[PRNGKeyArray], Topology],
        key: PRNGKeyArray,
        *,
        globals_: GS,
        capacity_headroom: float = 0.0,
        capacity_align: int | None = None,
        sharding: ShardSpec | None = None,
    ) -> tuple[NetworkStatic, NetworkState[GS]]:
        """Expand a plastax.topology spec into arenas.

        Draws the topology, then hands its EdgeSet straight to `from_edges`
        for vectorized column assembly -- no per-edge Python pass.

        Args:
            net: The network type to build.
            topology_fn: Draws a topology spec from a PRNG key.
            key: PRNG key passed to topology_fn.
            globals_: The network's globals value.
            capacity_headroom: Extra dead-slot fraction to pre-allocate per
                bucket (see from_edges); 0.0 sizes buckets to the live count.
            capacity_align: Round bucket capacities up to a multiple of this
                (see from_edges); None keeps the power-of-two rounding.
            sharding: Scheme-A ShardSpec to build a distributed state directly
                (see from_edges), or None for a single-device state.

        Returns:
            The finalized (NetworkStatic, NetworkState) pair.
        """
        spec = topology_fn(key)
        return cls.from_edges(
            net,
            spec.num_units,
            spec.edges.from_ids,
            spec.edges.to_ids,
            weights=spec.edges.weights,
            input_ids=spec.input_ids,
            output_ids=spec.output_ids,
            globals_=globals_,
            capacity_headroom=capacity_headroom,
            capacity_align=capacity_align,
            sharding=sharding,
        )

    @classmethod
    def from_edges(
        cls,
        net: type[Network[GS]],
        num_units: int,
        from_ids: np.ndarray,
        to_ids: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        input_ids: Sequence[int],
        output_ids: Sequence[int],
        globals_: GS,
        extra_conn_columns: Mapping[str, np.ndarray] | None = None,
        extra_unit_columns: Mapping[str, np.ndarray] | None = None,
        capacity_headroom: float = 0.0,
        capacity_align: int | None = None,
        sharding: ShardSpec | None = None,
        blocks: Sequence[BlockSpan] | None = None,
        shared_weights: np.ndarray | None = None,
        order_edges: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[NetworkStatic, NetworkState[GS]]:
        """Build arenas from whole edge-column arrays, no per-edge Python.

        The vectorized construction path: the caller supplies parallel
        ``(E,)`` source/destination arrays (plus optional per-edge weight and
        extra-field columns), and every column is bucketed, sorted, and padded
        with numpy fancy-indexing instead of the ``add_unit``/``add_conn`` loop
        `finalize` walks. Output is byte-identical to the imperative path (both
        route through the same assembler), so a large sparse or dense net
        builds in one vectorized pass rather than E Python calls.

        A unit field is filled from ``extra_unit_columns`` if given, else its
        spec default; a conn field is filled from
        ``weights``/``extra_conn_columns`` if given, else its spec default. All
        edges live (``DEAD`` false); the assembler tombstones only the
        per-bucket capacity padding.

        Args:
            net: The network type to build.
            num_units: The built unit count; ids must fall in
                ``[0, num_units)``. A net declaring `Network.config.unit_capacity`
                gets that many slots, the ones above `num_units` free.
            from_ids: ``(E,)`` source unit ids.
            to_ids: ``(E,)`` destination unit ids (parallel to ``from_ids``).
            weights: ``(E,)`` initial edge weights, or None for the ``WEIGHT``
                default.
            input_ids: Unit ids StepInputs scatters onto.
            output_ids: Unit ids the loss clamps targets to.
            globals_: The network's globals value.
            extra_conn_columns: Optional per-edge values for settable conn
                fields (e.g. an optimizer's ``opt/…`` columns), each ``(E,)``;
                unset fields take their spec default.
            extra_unit_columns: Optional per-unit values for settable unit
                fields, each ``(num_units,)``: ``activation`` and the net's
                extra unit fields, as `add_unit` takes them. Unset fields take
                their spec default. A unit that is not an input and has no
                incoming connection keeps the activation given here under
                topological propagation.
            capacity_headroom: Extra dead-slot fraction to pre-allocate per
                bucket above its live count (0.0 = size to live). Reserves
                slots add_conn can grow into device-resident, cutting overflow
                -> host grow_bucket rebuilds. See topo.capacity_policy.
            capacity_align: None (default) rounds each capacity up to a power
                of two, which can leave up to half a bucket empty. An int
                rounds up to a multiple of it instead, so capacity tracks
                ``live * (1 + capacity_headroom)`` closely (less memory, and
                less bandwidth for the passes that stream every slot). Under
                Scheme-A it must be a multiple of the shard count. The policy
                is recorded in the static config, so grow_bucket and resort
                size buckets the same way.
            sharding: Scheme-A ShardSpec to build a distributed state directly.
                When set, each process materialises only its own capacity-axis
                band per bucket and assembles a global ``jax.Array`` (conns
                sharded, units/globals replicated), so no process ever holds the
                full arena. None builds an ordinary single-device state.
            blocks: The blocks the edges are made of, in the order of the
                arrays, or None when they are not in blocks. Given, each
                bucket is laid out block after block: a block's edges are
                sorted by source and destination inside its own run of slots,
                the run is as long as the block's capacity, and what is left
                of the bucket is spare. ``capacity_headroom`` and the rounding
                then apply to the sum of a bucket's runs, and
                ``static.layout`` records the runs. None keeps one sort over
                the whole bucket and records no layout.

            shared_weights: The first values of the network's shared weights, a
                `(num_shared,)` array, for a network that shares weights
                between connections; None for one that does not. With it the
                connections get a `weight_index` column, given in
                ``extra_conn_columns`` as the weight each edge uses or
                `NOT_SHARED`, and the state gets its store.
            order_edges: Sources and destinations of further edges that order
                the units and are not stored: they count for the levels and
                for the cycle check, and no bucket holds them. The edges of a
                block that is run as a tensor operation
                (`NetworkStatic.dense`). None for no such edges.

        Returns:
            The finalized (NetworkStatic, NetworkState) pair.

        Raises:
            ValueError: On mismatched array lengths, an out-of-range unit id,
                an unknown/non-settable ``extra_conn_columns`` or
                ``extra_unit_columns`` key, a column of the wrong shape, a negative
                ``capacity_headroom``, a bucket capacity not divisible by the
                shard count, a unit capacity below ``num_units``, or ``blocks``
                that do not add up to the edges or whose capacity cannot be
                given (see `BlockSpan`).
        """
        builder = cls(net, globals_)
        if shared_weights is not None:
            # The column exists only in a network that shares a weight, so one
            # that does not keeps its exact column layout.
            builder._conn_fields = (*builder._conn_fields, WEIGHT_INDEX)
            builder._settable_conn_fields[WEIGHT_INDEX.name] = WEIGHT_INDEX
        src_arr = np.asarray(from_ids, dtype=np.int32)
        dst_arr = np.asarray(to_ids, dtype=np.int32)
        if src_arr.ndim != 1 or dst_arr.shape != src_arr.shape:
            raise ValueError(
                "from_edges: from_ids and to_ids must be 1-D arrays of equal "
                f"length, got {src_arr.shape} and {dst_arr.shape}"
            )
        num_edges = int(src_arr.shape[0])

        extra = dict(extra_conn_columns or {})
        for name in extra:
            if name not in builder._settable_conn_fields or name == WEIGHT.name:
                raise ValueError(
                    f"from_edges: unknown or non-settable conn field {name!r} "
                    "in extra_conn_columns"
                )

        conn_columns: dict[str, np.ndarray] = {}
        for name, spec in builder._settable_conn_fields.items():
            if name == WEIGHT.name and weights is not None:
                supplied: np.ndarray | None = np.asarray(weights)
            else:
                supplied = extra.get(name)
            if supplied is None:
                conn_columns[name] = np.full(
                    (num_edges,), spec.default, dtype=spec.dtype
                )
            elif supplied.shape != (num_edges,):
                raise ValueError(
                    f"from_edges: conn column {name!r} has shape {supplied.shape}, "
                    f"expected ({num_edges},)"
                )
            else:
                conn_columns[name] = supplied
        extra_units = dict(extra_unit_columns or {})
        for name in extra_units:
            if name not in builder._settable_unit_fields:
                raise ValueError(
                    f"from_edges: unknown or non-settable unit field {name!r} "
                    "in extra_unit_columns"
                )

        unit_columns: dict[str, np.ndarray] = {}
        for name, spec in builder._settable_unit_fields.items():
            given = extra_units.get(name)
            if given is None:
                unit_columns[name] = np.full(
                    (num_units,), spec.default, dtype=spec.dtype
                )
            elif given.shape != (num_units,):
                raise ValueError(
                    f"from_edges: unit column {name!r} has shape {given.shape}, "
                    f"expected ({num_units},)"
                )
            else:
                unit_columns[name] = given
        static, state = builder._assemble(
            num_units,
            src_arr,
            dst_arr,
            conn_columns,
            unit_columns,
            tuple(input_ids),
            tuple(output_ids),
            capacity_headroom=capacity_headroom,
            capacity_align=capacity_align,
            sharding=sharding,
            blocks=blocks,
            order_edges=order_edges,
        )
        if shared_weights is None:
            return static, state
        store = {WEIGHT.name: jnp.asarray(shared_weights, dtype=WEIGHT.dtype)}
        return (
            dataclasses.replace(static, num_shared=int(store[WEIGHT.name].shape[0])),
            dataclasses.replace(state, shared=store),
        )

    def add_unit(self, **field_values: float | int | bool) -> int:
        """Add a unit, filling unset fields with their defaults.

        Args:
            **field_values: Settable unit field values, keyed by field name.

        Returns:
            The new unit's global id (dense, 0-based).

        Raises:
            ValueError: A field name is unknown or not settable.
        """
        for name in field_values:
            if name not in self._settable_unit_fields:
                raise ValueError(
                    f"add_unit: unknown or non-settable unit field {name!r}"
                )
        row: dict[str, FieldValue] = {
            name: field_values.get(name, spec.default)
            for name, spec in self._settable_unit_fields.items()
        }
        self._units.append(row)
        return len(self._units) - 1

    def add_conn(self, src: int, dst: int, **field_values: float | int | bool) -> None:
        """Add a connection, filling unset fields with their defaults.

        Args:
            src: Source unit id.
            dst: Destination unit id.
            **field_values: Settable conn field values, keyed by field name.

        Raises:
            ValueError: A field name is unknown or not settable.
        """
        for name in field_values:
            if name not in self._settable_conn_fields:
                raise ValueError(
                    f"add_conn: unknown or non-settable conn field {name!r}"
                )
        row: dict[str, FieldValue] = {
            name: field_values.get(name, spec.default)
            for name, spec in self._settable_conn_fields.items()
        }
        self._conn_src.append(src)
        self._conn_dst.append(dst)
        self._conn_values.append(row)

    def mark_input(self, unit_id: int) -> None:
        """Mark a unit id as a network input."""
        self._input_ids.append(unit_id)

    def mark_output(self, unit_id: int) -> None:
        """Mark a unit id as a network output."""
        self._output_ids.append(unit_id)

    def finalize(
        self,
        *,
        capacity_headroom: float = 0.0,
        capacity_align: int | None = None,
        sharding: ShardSpec | None = None,
    ) -> tuple[NetworkStatic, NetworkState[GS]]:
        """Freeze the accumulated units and connections into arenas.

        Re-views the imperative per-edge / per-unit rows as one array per
        settable field (in insertion order) and hands them to the shared
        `_assemble` core, which validates ids, buckets conns by source level
        with capacity_policy headroom, allocates arenas, and freezes the static
        config (raising ValueError via `_assemble` on an out-of-range id).

        Args:
            capacity_headroom: Extra dead-slot fraction to pre-allocate per
                bucket for device-resident growth (see from_edges); 0.0 sizes
                each bucket to its live count.
            capacity_align: Round bucket capacities up to a multiple of this
                (see from_edges); None keeps the power-of-two rounding.
            sharding: Scheme-A ShardSpec to build a distributed state directly
                (see from_edges), or None for a single-device state.

        Returns:
            The (NetworkStatic, NetworkState) pair for the built network.
        """
        num_units = len(self._units)
        if self._conn_src:
            src_arr = np.asarray(self._conn_src, dtype=np.int32)
            dst_arr = np.asarray(self._conn_dst, dtype=np.int32)
        else:
            src_arr = np.zeros((0,), dtype=np.int32)
            dst_arr = np.zeros((0,), dtype=np.int32)

        # Column-major re-view of the row dicts: one (E,) / (num_units,) array
        # per settable field, in insertion order -- the assembler's contract.
        conn_columns = {
            name: np.asarray([row[name] for row in self._conn_values])
            for name in self._settable_conn_fields
        }
        unit_columns = {
            name: np.asarray([row[name] for row in self._units])
            for name in self._settable_unit_fields
        }
        return self._assemble(
            num_units,
            src_arr,
            dst_arr,
            conn_columns,
            unit_columns,
            tuple(self._input_ids),
            tuple(self._output_ids),
            capacity_headroom=capacity_headroom,
            capacity_align=capacity_align,
            sharding=sharding,
        )

    def _assemble(
        self,
        num_units: int,
        src_arr: np.ndarray,
        dst_arr: np.ndarray,
        conn_columns: dict[str, np.ndarray],
        unit_columns: dict[str, np.ndarray],
        input_ids: tuple[int, ...],
        output_ids: tuple[int, ...],
        *,
        capacity_headroom: float = 0.0,
        capacity_align: int | None = None,
        sharding: ShardSpec | None = None,
        blocks: Sequence[BlockSpan] | None = None,
        order_edges: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[NetworkStatic, NetworkState[GS]]:
        """Bucket, sort, and pad whole edge columns into frozen arenas.

        The single construction core both `finalize` (imperative rows) and
        `from_edges` (vectorized arrays) feed: computes initial levels, buckets
        edges by source level, sorts each bucket by (source, destination), pads
        to a capacity_policy capacity with tombstoned slots, and freezes the
        static config. The built-in `from_id`/`to_id`/`dead` columns and the
        derived `level` are filled here; callers supply only settable fields.

        With `sharding`, the same plan (levels, per-bucket sort order,
        capacities) is computed identically, but each process materialises only
        its own capacity-axis band per bucket and assembles a global
        ``jax.Array`` (conns sharded, units/globals/needs_resort replicated) --
        byte-identical to the full state, without any process holding the whole
        arena. `sharding` overrides ``net.config.sharding`` when given.

        Args:
            num_units: The built unit count (unit slots above it, up to
                ``net.config.unit_capacity``, are free).
            src_arr: (E,) int32 source ids in insertion order.
            dst_arr: (E,) int32 destination ids (parallel to src_arr).
            conn_columns: Settable conn field name -> (E,) values.
            unit_columns: Settable unit field name -> (num_units,) values.
            input_ids: Input unit ids.
            output_ids: Output unit ids.
            capacity_headroom: Extra dead-slot fraction passed to
                capacity_policy for each bucket (0.0 = size to live).
            capacity_align: Capacity rounding passed to capacity_policy (None
                = power of two).
            sharding: Scheme-A ShardSpec for per-shard distributed assembly, or
                None to build a single-device state (falling back to
                ``net.config.sharding``).
            blocks: The blocks the edges are made of (see `from_edges`), or
                None for one sort over each whole bucket and no layout.
            order_edges: Further edges that order the units and are not
                stored (see `from_edges`), or None.

        Returns:
            The (NetworkStatic, NetworkState) pair for the built network.

        Raises:
            ValueError: A referenced unit id or edge endpoint is out of range,
                a bucket capacity is not divisible by the shard count, the
                unit capacity is below the built unit count, the blocks do not
                add up to the edges, or a block's capacity is below its size
                or is given to a block whose edges are in several buckets or
                in none.
            NotImplementedError: The network declares `prune_unit` or
                `add_unit` and is built sharded.
        """
        capacity = self.net.config.unit_capacity
        num_slots = num_units if capacity is None else capacity
        if num_slots < num_units:
            raise ValueError(
                f"finalize: {self.net.__name__}.unit_capacity {capacity} is below "
                f"the {num_units} built units"
            )
        for unit_id in (*input_ids, *output_ids):
            if not 0 <= unit_id < num_units:
                raise ValueError(
                    f"finalize: unit id {unit_id} out of range [0, {num_units})"
                )
        if src_arr.size:
            lo = min(int(src_arr.min()), int(dst_arr.min()))
            hi = max(int(src_arr.max()), int(dst_arr.max()))
            if lo < 0 or hi >= num_units:
                raise ValueError(
                    f"finalize: an edge endpoint is out of range [0, {num_units})"
                )

        ordering = [np.stack([src_arr, dst_arr], axis=1)] if src_arr.size else []
        if order_edges is not None and order_edges[0].size:
            more = np.stack(
                [np.asarray(end, dtype=np.int32) for end in order_edges], axis=1
            )
            if int(more.min()) < 0 or int(more.max()) >= num_units:
                raise ValueError(
                    f"finalize: an edge endpoint is out of range [0, {num_units})"
                )
            ordering.append(more)
        edges = np.concatenate([np.zeros((0, 2), np.int32), *ordering])
        # Pipeline propagation admits recurrent (cyclic) structure -- an
        # echo state network's reservoir is the canonical case -- since
        # every conn lands in the single flat bucket and each step is one
        # synchronous sweep reading the previous step's activations.
        # Topological propagation still requires a DAG.
        levels = topo.initial_levels(
            num_units,
            edges,
            allow_cycles=self.net.config.propagation is Propagation.PIPELINE,
            input_ids=tuple(input_ids),
        )

        # sharding overrides net.config.sharding when given; None -> single device.
        effective = sharding if sharding is not None else self.net.config.sharding
        reject_sharded_unit_lifecycle(self.net, effective)
        conn_sharding: NamedSharding | None = None
        repl_sharding: NamedSharding | None = None
        num_shards = 0
        if effective is not None:
            _, conn_sharding, repl_sharding = _shardings_for_spec(effective)
            num_shards = effective.num_shards
            if capacity_align is not None and capacity_align % num_shards:
                # Checked up front: every capacity is a multiple of the
                # alignment, but a later grow_bucket or resort would otherwise
                # produce one the shards cannot split, far from the cause.
                raise ValueError(
                    f"from_edges: capacity_align {capacity_align} is not a "
                    f"multiple of num_shards {num_shards}"
                )

        unit_cols: Columns = {}
        for spec in self._unit_fields:
            if spec.name == PRUNED.name:
                host = np.arange(num_slots) >= num_units
            else:
                src_vals = (
                    levels if spec.name == LEVEL.name else unit_columns[spec.name]
                )
                host = np.asarray(src_vals, dtype=spec.dtype)
                if num_slots > num_units:
                    # Free slots hold the field defaults (level 0).
                    free = np.full((num_slots - num_units,), spec.default, spec.dtype)
                    host = np.concatenate([host, free])
            unit_cols[spec.name] = (
                jnp.asarray(host)
                if repl_sharding is None
                else _place(host, repl_sharding, (num_slots,))
            )

        if self.net.config.propagation is Propagation.PIPELINE:
            # Single flat arena: every conn lands in bucket 0 regardless of
            # source level.
            bucket_of_conn = np.zeros_like(src_arr)
            num_buckets = 1
            deepest_grows = False
        else:
            # Every edge goes strictly from a lower to a higher level
            # (level(v) = max over incoming edges of level(u) + 1), so the
            # highest level ever used as a SOURCE is max(levels) - 1, i.e.
            # exactly max(levels) buckets (0-indexed); max(., 1) covers the
            # no-edges degenerate case. A growth rule may source an edge at
            # the deepest level too (committed backward, then resorted), so
            # with add_conn declared the deepest level gets its own bucket.
            bucket_of_conn = levels[src_arr]
            max_level = int(levels.max()) if levels.size else 0
            deepest_grows = self.net.resolved().grow_conn is not None
            num_buckets = max(max_level + (1 if deepest_grows else 0), 1)

        # With blocks, `idx` below is in input order and so already grouped by
        # block; the ends of each block among the edges say where to cut it.
        block_ends: np.ndarray | None = None
        if blocks is not None:
            block_ends = np.cumsum([0, *(span.size for span in blocks)])
            if int(block_ends[-1]) != src_arr.size:
                raise ValueError(
                    f"from_edges: the blocks hold {int(block_ends[-1])} edges and "
                    f"{src_arr.size} were given"
                )
            for b, span in enumerate(blocks):
                if span.capacity is None:
                    continue
                if span.capacity < span.size:
                    raise ValueError(
                        f"from_edges: block {b} has {span.size} edges and a "
                        f"capacity of {span.capacity}"
                    )
                if span.size == 0 and span.free:
                    for bucket, _ in span.free:
                        if not 0 <= bucket < num_buckets:
                            raise ValueError(
                                f"from_edges: block {b} has no edges and is given "
                                f"bucket {bucket}; there are {num_buckets}"
                            )
                    continue
                of_block = bucket_of_conn[block_ends[b] : block_ends[b + 1]]
                in_buckets = np.unique(of_block).size
                if in_buckets != 1:
                    raise ValueError(
                        f"from_edges: block {b} is given a capacity and its edges "
                        f"are in {in_buckets} buckets; a capacity is the size of "
                        f"one run of slots, so the block must be in exactly one"
                    )
        runs: list[list[Run]] = [[] for _ in blocks or ()]
        spare: list[tuple[int, int]] = []

        conns: list[Columns] = []
        level_capacities: list[int] = []
        used_total = 0
        for level_idx in range(num_buckets):
            idx = np.flatnonzero(bucket_of_conn == level_idx)
            # Source-major order (ties by destination). Consecutive edges then
            # scatter-add into different destinations, where a destination-
            # sorted bucket sends long runs of atomics at one address: at 50M
            # edges the GPU forward+backward is 1.7x faster, the CPU 1.4x.
            # One stable argsort of a packed (src, dst) key: 2x faster than
            # np.lexsort's two passes at 25M edges; stable keeps parallel
            # edges in insertion order, so the build stays deterministic.
            key = src_arr[idx].astype(np.int64) * num_units + dst_arr[idx]
            slots: np.ndarray | None = None
            if blocks is None or block_ends is None:
                order = idx[np.argsort(key, kind="stable")]
                used = int(order.size)
            else:
                # One run per block that has edges here, in block order; the
                # same sort, inside each run.
                cuts = np.searchsorted(idx, block_ends)
                ordered: list[np.ndarray] = []
                placed: list[np.ndarray] = []
                used = 0
                for b, span in enumerate(blocks):
                    lo, hi = int(cuts[b]), int(cuts[b + 1])
                    if span.size == 0 and span.free:
                        # A block that starts empty: a run of free slots.
                        for bucket, room in span.free:
                            if bucket == level_idx and room:
                                runs[b].append(Run(level_idx, used, used + room))
                                used += room
                        continue
                    if hi == lo:
                        continue
                    length = hi - lo if span.capacity is None else span.capacity
                    ordered.append(idx[lo:hi][np.argsort(key[lo:hi], kind="stable")])
                    placed.append(used + np.arange(hi - lo))
                    runs[b].append(Run(level_idx, used, used + length))
                    used += length
                order = np.concatenate([idx[:0], *ordered])
                slots = np.concatenate([np.zeros(0, np.int64), *placed])
            del key
            used_total += used
            capacity = topo.capacity_policy(
                used, headroom=capacity_headroom, align=capacity_align
            )
            if blocks is not None and used == 0:
                # Provably empty, now and after any step: with blocks, a
                # connection is only ever in a block's run (a network that
                # grows connections between any two units is built without
                # them), and no block has a run in this bucket. It is given no
                # slots, so every phase sees that from the bucket's shape and
                # traces nothing for it. It happens when the connections out
                # of a level are all run as tensor products
                # (`NetworkStatic.dense`).
                capacity = 0
            spare.append((used, capacity))

            # Materialise only this process's addressable band when sharded, so
            # no process holds the whole padded column; the full [0, capacity)
            # window is the single-device path.
            if conn_sharding is None:
                window_lo, window_hi = 0, capacity
            else:
                if capacity % num_shards != 0:
                    raise ValueError(
                        f"from_edges: bucket {level_idx} capacity {capacity} is "
                        f"not divisible by num_shards {num_shards}"
                    )
                window_lo, window_hi = _addressable_window(conn_sharding, capacity)

            cols: Columns = {}
            for spec in self._conn_fields:
                window = _window_column(
                    spec,
                    order,
                    slots,
                    window_lo,
                    window_hi,
                    src_arr,
                    dst_arr,
                    conn_columns,
                )
                cols[spec.name] = (
                    jnp.asarray(window)
                    if conn_sharding is None
                    else _place(window, conn_sharding, (capacity,))
                )
            conns.append(cols)
            level_capacities.append(capacity)

        # PIPELINE's single bucket holds every live edge first (or, with
        # blocks, every run), so its never-used tail starts right after them.
        tail = used_total if self.net.config.propagation is Propagation.PIPELINE else 0
        if repl_sharding is None:
            globals_out: GS = self.globals_
            needs_resort = jnp.bool_(False)
            step = jnp.int32(0)
            tail_start = jnp.int32(tail)
        else:
            repl = repl_sharding  # narrowed non-None for the placement closures
            globals_out = jax.tree_util.tree_map(
                lambda leaf: _place(np.asarray(leaf), repl, np.asarray(leaf).shape),
                self.globals_,
            )
            needs_resort = _place(np.asarray(False), repl, ())
            step = _place(np.asarray(0, dtype=np.int32), repl, ())
            tail_start = _place(np.asarray(tail, dtype=np.int32), repl, ())

        static = NetworkStatic(
            num_units=num_slots,
            propagation=self.net.config.propagation,
            unit_fields=self._unit_fields,
            conn_fields=self._conn_fields,
            level_capacities=tuple(level_capacities),
            kahn_max_depth=self.net.config.kahn_max_depth,
            input_ids=input_ids,
            output_ids=output_ids,
            sharding=effective,
            capacity_headroom=capacity_headroom,
            capacity_align=capacity_align,
            seed=self.net.config.seed,
            deepest_grows=deepest_grows,
            layout=(
                None
                if blocks is None
                else Layout(
                    unit_runs=(),
                    conn_runs=tuple(tuple(of_block) for of_block in runs),
                    spare=tuple(spare),
                )
            ),
        )
        state = NetworkState(
            units=unit_cols,
            conns=tuple(conns),
            globals_=globals_out,
            needs_resort=needs_resort,
            step=step,
            tail_start=tail_start,
        )
        return static, state
