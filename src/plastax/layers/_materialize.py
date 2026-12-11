"""Materialization: a build record becomes a state that can be stepped.

A bridge onto today's `Network` class and today's builder, so that a topology written
as a `Module` runs before the policy redesign lands. It is replaced when
`Network.init` is built, and does as little as it can: it checks the record, gives
constants their value, draws each block's weights, and hands whole arrays to
`NetworkBuilder.from_edges`.

Plan: `plans/20261119T201041Z-step6-materialize.md` at the workspace root.
"""

from __future__ import annotations

import dataclasses
import zlib
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import PRNGKeyArray

from plastax import dense as px_dense
from plastax import init as px_init
from plastax import monoid, topo
from plastax._types import (
    ACTIVATION,
    DEAD,
    FROM_ID,
    LEVEL,
    NOT_SHARED,
    PRUNED,
    TO_ID,
    WEIGHT,
    WEIGHT_INDEX,
    Capacity,
    ConnIdx,
    Format,
    Propagation,
    UnitField,
    UnitIdx,
)
from plastax.builder import BlockSpan, NetworkBuilder
from plastax.distributed import refuse_sharded_layers
from plastax.init import Fans
from plastax.layers._growth import (
    check_growing_levels,
    growing,
    proposes_per_layer,
)
from plastax.layers._growth import ends as handle_units
from plastax.layers._module import BuildError, _show
from plastax.layers._record import ConnBlock, Record
from plastax.layers._resolve import resolve
from plastax.layers._scope import _receiving_groups
from plastax.network import Network
from plastax.policies import MaxPoolBackward
from plastax.policies._loss import group_positions
from plastax.state import (
    Convolution,
    DenseBlock,
    NetworkState,
    NetworkStatic,
    Pooling,
    UnitRun,
)
from plastax.views import ConnView, UnitView


def _name(block: ConnBlock) -> str:
    """Write a block's path as it is shown in an error."""
    return "/".join(block.path)


def _on_a_cycle(src: np.ndarray, dst: np.ndarray, num_units: int) -> np.ndarray:
    """Find the connections that lie on a cycle or between two cycles.

    A connection whose source has nothing coming in cannot be on a cycle, nor can one
    whose destination has nothing going out. Both kinds are set aside until none is
    left; what remains, if anything, is held up by a cycle.

    Args:
        src: The source of each connection.
        dst: The destination of each connection.
        num_units: How many units there are.

    Returns:
        A boolean mask over the connections. All False when there is no cycle.
    """
    held = np.ones(src.shape, bool)
    while True:
        fed = np.bincount(dst[held], minlength=num_units) > 0
        read = np.bincount(src[held], minlength=num_units) > 0
        still = held & fed[src] & read[dst]
        if still.sum() == held.sum():
            return held
        held = still


def _check(record: Record, src: np.ndarray, dst: np.ndarray, check_cycle: bool) -> None:
    """Refuse a record that today's engine cannot run as it was written.

    Args:
        record: The record.
        src: The source of every connection, block after block.
        dst: The destination of every connection, block after block.
        check_cycle: Whether a cycle is refused here.

    Raises:
        BuildError: If a connection leads into a constant unit, or, with
            `check_cycle`, if the connections close a cycle.
    """
    constants = record.constants
    for block in record.blocks:
        into = np.isin(block.dst, constants)
        if into.any():
            k = int(np.flatnonzero(into)[0])
            raise BuildError(
                f"block {_name(block)} connects unit {int(block.src[k])} into unit "
                f"{int(block.dst[k])}, which is a constant; a unit that is fed is "
                f"recomputed every step and would not keep its value"
            )

    if not check_cycle:
        return
    held = _on_a_cycle(src, dst, record.num_units)
    if held.any():
        ends = np.cumsum([block.src.size for block in record.blocks])
        starts = ends - [block.src.size for block in record.blocks]
        names = [
            _name(block)
            for block, start, end in zip(record.blocks, starts, ends, strict=True)
            if held[start:end].any()
        ]
        raise BuildError(
            f"the connections close a cycle, through {', '.join(names)}; "
            f"topological propagation needs a network without one. "
            f"`check_cycle=False` skips this check"
        )


def _check_sharing[GS](
    record: Record, net: type[Network[GS]], spans: list[BlockSpan] | None
) -> None:
    """Refuse a network that shares weights where the engine cannot hold them.

    Args:
        record: The record, which has a block that shares weights.
        net: The network class.
        spans: The blocks as the builder is given them, or None when the network
            keeps no layout.

    Raises:
        BuildError: If the network is sharded, or grows connections between any
            two units and so keeps no layout.
    """
    block = next(b for b in record.blocks if b.weight_shape is not None)
    if net.config.sharding is not None:
        raise BuildError(
            f"block {_name(block)} shares weights between its connections and "
            f"{net.__name__} is sharded. The store of shared weights is not "
            f"sharded yet; run the network on one device, or without `shared=True`"
        )
    if spans is None:
        raise BuildError(
            f"block {_name(block)} shares weights between its connections and "
            f"{net.__name__} grows connections between any two units, so its "
            f"layers do not keep their own runs of slots. A shared layer needs "
            f"one; how a shared weight is grown is not decided"
        )


def _one_row(static: NetworkStatic) -> dict[str, Any]:
    """One connection's worth of every connection column, to trace a policy with.

    Not a bucket of the state: a bucket may have no slots (one that is provably
    empty), and tracing a policy at row 0 needs a row.

    Args:
        static: The static configuration, for the connection fields.

    Returns:
        A column of length 1 for each field, at the field's default.
    """
    return {
        field.name: jnp.full((1,), np.asarray(field.default), dtype=field.dtype)
        for field in static.conn_fields
    }


def _with_weight_fields[GS](
    record: Record,
    net: type[Network[GS]],
    static: NetworkStatic,
    state: NetworkState[GS],
) -> NetworkState[GS]:
    """Give the store a column for every field that belongs to a shared weight.

    A shared weight owns its value and whatever the `step` of its update
    writes: an optimizer's moments are then one value for the weight, and not
    one for each use. `step` is traced with abstract values to find what it
    writes; nothing is computed.

    Args:
        record: The record.
        net: The network class.
        static: The static configuration the builder made.
        state: The state the builder made, whose store holds the weights.

    Returns:
        The state, its store holding each such field at its default.
    """
    # Imported here: the resolver imports the record, as this module does.
    from plastax.layers._resolve import resolve

    views = (state.units, _one_row(static), state.shared, state.globals_)
    written: set[str] = set()
    table = resolve(net, record)
    for block, policies in zip(record.blocks, table.conns, strict=True):
        update = policies.update
        if block.weight_shape is None or update is None:
            continue

        def probe(
            units: Any, conns: Any, shared: Any, g: Any, update: Any = update
        ) -> Any:
            c = ConnView(conns, shared)
            i = jnp.int32(0)
            total = update.contribution(
                UnitView(units), UnitIdx(i), UnitIdx(i), c, ConnIdx(i), g
            )
            return dict(update.step(c, ConnIdx(i), g, total).fields)

        written |= set(jax.eval_shape(probe, *views))
    # The row's ends and its liveness are the use's own, whatever writes them.
    own = {FROM_ID.name, TO_ID.name, DEAD.name, WEIGHT_INDEX.name}
    store = dict(state.shared)
    for field in static.conn_fields:
        if field.name in written - own and field.name not in store:
            store[field.name] = jnp.full(
                (static.num_shared,), np.asarray(field.default), dtype=field.dtype
            )
    return dataclasses.replace(state, shared=store)


def _weights(
    block: ConnBlock,
    key: PRNGKeyArray,
    in_degree: np.ndarray,
    out_degree: np.ndarray,
) -> np.ndarray:
    """Draw one block's weights from its own key.

    Args:
        block: The block.
        key: The key given to `materialize`.
        in_degree: For each unit, the connections into it that are counted in a
            fan-in.
        out_degree: For each unit, the connections out of it.

    Returns:
        The weights as a flat float32 array: in block order, one for each
        connection, or for a block that shares weights one for each weight, in
        the row-major order of its `weight_shape`.

    Raises:
        BuildError: If the initializer cannot be called with `(key, fans)`, refuses
            the block, or returns anything but an array of the block's shape.
    """
    # crc32 and not `hash`, which differs from one process to the next. A block's
    # key depends on its path only, so adding a layer leaves the others' weights.
    block_key = jax.random.fold_in(key, zlib.crc32(_name(block).encode()))
    # A block that shares draws one value for each weight, and a weight's fans
    # are those of one of its uses: the connections into the unit that use ends
    # in, and out of the unit it starts from. For a layer whose uses are alike
    # that is the fan of the weight array, as it is counted for a kernel.
    index = block.weight_index
    shape = block.shape if block.weight_shape is None else block.weight_shape
    size = int(np.prod(shape, dtype=np.int64))
    fan_in = np.ones(size, in_degree.dtype)
    fan_out = np.ones(size, out_degree.dtype)
    if index is not None:
        # Of a weight's uses, the one whose destination has the most
        # connections: where a window is cut by an edge, the whole window.
        order = np.lexsort((-in_degree[block.dst], index))
        use = order[np.unique(index[order], return_index=True)[1]]
        fan_in[:], fan_out[:] = in_degree[block.dst[use]], out_degree[block.src[use]]
    else:
        # A pair the call left out (`where=`) has no weight: its fans stay 1,
        # and what is drawn for it is not kept.
        at = np.arange(size) if block.place is None else block.place
        fan_in[at], fan_out[at] = in_degree[block.dst], out_degree[block.src]
    fans = Fans(shape, fan_in.reshape(shape), fan_out.reshape(shape))
    initializer = px_init.lecun_normal() if block.init is None else block.init
    try:
        drawn = np.asarray(initializer(block_key, fans))
    except TypeError as error:
        raise BuildError(
            f"the initializer of block {_name(block)} could not be called with "
            f"(key, fans): {error}. An initializer of px.init is written with its "
            f"call, as in `px.init.zeros()`"
        ) from error
    except ValueError as error:
        raise BuildError(f"block {_name(block)}: {error}") from error

    numbers = np.issubdtype(drawn.dtype, np.number)
    if drawn.shape != shape or not numbers:
        got = (
            f"an array of shape {drawn.shape}"
            if numbers
            else "something that is not an array of numbers"
        )
        raise BuildError(
            f"the initializer of block {_name(block)} returned {got}, not weights of "
            f"the block's shape {shape}. An initializer of px.init is written "
            f"with its call, as in `px.init.zeros()`"
        )
    flat = drawn.astype(np.float32).reshape(-1)
    return flat if index is not None or block.place is None else flat[block.place]


def _spans[GS](
    record: Record, net: type[Network[GS]], src: np.ndarray, dst: np.ndarray
) -> list[BlockSpan] | None:
    """Give the builder the record's blocks, or None when it cannot keep them.

    A network that grows connections of its own puts a new connection in any
    free slot of its bucket and may re-sort its buckets, so its blocks do not
    stay where they were put. It is built as one sorted bucket per level, with
    no layout, and a capacity on one of its layers is refused.

    Args:
        record: The record.
        net: The network class.
        src: The source of every connection, block after block.
        dst: The destination of every connection, block after block.

    Returns:
        One span per block of the record, in order, or None.

    Raises:
        BuildError: If a layer is given a number as its capacity and the network
            grows connections of its own, the layer has no connections, or its
            sources are on more than one level.
    """
    counted = [b for b in record.blocks if not isinstance(b.capacity, Capacity)]
    # A layer that grows and starts with no connections: its slots go with the
    # connections that leave its sources, as runs of (bucket, slots).
    free: dict[int, tuple[tuple[int, int], ...]] = {}
    grow = net.resolved().grow_conn
    if grow is not None:
        if counted:
            block = counted[0]
            raise BuildError(
                f"{_show(block.path)} is given capacity={block.capacity}, and "
                f"{net.__name__} grows connections of its own "
                f"({type(grow).__name__}), which may take any free slot. A layer's "
                f"own slots beside the network's growth are not supported yet "
                f"(layer policies, stage 5); leave the capacity out"
            )
        return None

    if counted and net.config.propagation is not Propagation.PIPELINE:
        # A run of slots is in one bucket, and a bucket holds the connections
        # whose sources are on one level.
        levels = topo.initial_levels(
            record.num_units,
            np.stack([src, dst], axis=1),
            allow_cycles=False,
            input_ids=tuple(
                int(i) for ids in record.inputs.values() for i in ids.reshape(-1)
            ),
        )
        for block in counted:
            on = np.unique(levels[block.src])
            if block.pool:
                free[id(block)] = _pool_runs(block, levels)
                continue
            if on.size == 0 and _starts_empty(block):
                on = np.unique(levels[handle_units(block)[0]])
                if on.size == 1:
                    free[id(block)] = ((int(on[0]), _slots(block)),)
                    continue
            if on.size == 0:
                raise BuildError(
                    f"{_show(block.path)} is given capacity={block.capacity} and "
                    f"creates no connections, so there is no level to put its "
                    f"slots on; leave the capacity out"
                )
            if on.size > 1:
                raise BuildError(
                    f"{_show(block.path)} is given capacity={block.capacity}, and "
                    f"its sources are on {on.size} levels "
                    f"({', '.join(str(int(level)) for level in on)}). A capacity "
                    f"is one run of slots, and a layer with sources on several "
                    f"levels has one run for each; how a capacity is divided "
                    f"between them is not decided yet. Leave the capacity out, "
                    f"or give each level's sources a layer of its own"
                )
    if net.config.propagation is Propagation.PIPELINE:
        # One bucket holds every connection.
        free = {
            id(block): ((0, _slots(block)),)
            for block in counted
            if _starts_empty(block)
        }
    return [
        BlockSpan(
            int(block.src.size),
            None if isinstance(block.capacity, Capacity) else int(block.capacity),
            free.get(id(block), ()),
        )
        for block in record.blocks
    ]


def _slots(block: ConnBlock) -> int:
    """How many slots a block given a number as its capacity has."""
    assert not isinstance(block.capacity, Capacity)
    return int(block.capacity)


def _pool_runs(block: ConnBlock, levels: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Divide a pool's slots between the levels of its sources.

    A connection is stored with those that leave its source's level. Only a
    level with a destination deeper than it can hold a connection, and each
    such level is given slots in proportion to how many of the pool's sources
    are on it. The slots that division leaves over go one each to the levels
    with the largest remainders, the shallower first.

    Args:
        block: The pool's block.
        levels: The level of every unit.

    Returns:
        A run for each level that is given slots, as the level and how many.
        Empty if no source is on a shallower level than any destination; that
        is refused with the other checks on a layer that grows.
    """
    sources, destinations = handle_units(block)
    deepest = int(levels[destinations].max())
    on, count = np.unique(levels[sources], return_counts=True)
    count = count[on < deepest]
    on = on[on < deepest]
    if on.size == 0:
        return ()
    share = _slots(block) * count / count.sum()
    slots = np.floor(share).astype(np.int64)
    left = _slots(block) - int(slots.sum())
    for k in np.argsort(-(share - slots), kind="stable")[:left]:
        slots[k] += 1
    return tuple((int(level), int(n)) for level, n in zip(on, slots, strict=True) if n)


def _starts_empty(block: ConnBlock) -> bool:
    """Whether a block is a growing layer with slots and no connections yet.

    Args:
        block: A block given a number as its capacity.

    Returns:
        True if it has a growth rule, a capacity above 0, the units of its two
        handles, and no connections.
    """
    return (
        block.policies.grow is not None
        and block.src.size == 0
        and block.src_ids is not None
        and block.src_ids.size > 0
        and not isinstance(block.capacity, Capacity)
        and block.capacity > 0
    )


def _check_growth[GS](
    record: Record, net: type[Network[GS]], src: np.ndarray, dst: np.ndarray
) -> None:
    """Refuse a layer that grows connections and could not keep them in one run.

    Args:
        record: The record.
        net: The network class.
        src: The source of every connection, block after block.
        dst: The destination of every connection, block after block.

    Raises:
        BuildError: What `check_growing_levels` raises.
    """
    if not growing(record):
        return
    if net.config.propagation is Propagation.PIPELINE:
        # One bucket, and no order between the units to keep.
        check_growing_levels(record, None)
        return
    levels = topo.initial_levels(
        record.num_units,
        np.stack([src, dst], axis=1),
        allow_cycles=False,
        input_ids=tuple(
            int(i) for ids in record.inputs.values() for i in ids.reshape(-1)
        ),
    )
    check_growing_levels(record, levels)


def _is_dense(block: ConnBlock) -> bool:
    return block.hint.format is Format.DENSE


def _check_dense(record: Record, net: type[Network[Any]]) -> None:
    """Refuse, by name, a layer hinted `Format.DENSE` that cannot be run so.

    A dense layer is run as one product, which is what its forward policy must
    declare itself to be. A max pooling is the one dense layer that is not a
    product: its units combine with `px.monoid.max_`, and going backward it is
    what `px.policies.MaxPoolBackward` computes. A dense layer in which every
    connection has its own weight may be pruned, and grown by a rule that
    proposes: its weights are masked
    (`plans/20261205T181518Z-dense-masking.md` at the workspace root). The
    rest of what is refused is not built yet: pruning or growth in a dense
    layer that shares its weights, a growth rule that scores, and a dense
    layer in a network whose units or levels change.

    Args:
        record: The record.
        net: The network class.

    Raises:
        BuildError: If a layer is hinted `Format.DENSE` and cannot be honoured.
    """
    dense = [(k, block) for k, block in enumerate(record.blocks) if _is_dense(block)]
    if not dense:
        return
    name = net.__name__
    resolved = net.resolved()

    def refuse(block: ConnBlock, why: str, instead: str) -> BuildError:
        if block.native is not None and isinstance(block.native.op, Pooling):
            # A pool is a tensor operation unless it is told a format, so
            # there may be no hint for the user to leave out.
            as_rows = "give the pool `hint=px.Hint(format=px.Format.COO)`"
            instead = instead.replace(
                rows, f"G{as_rows[1:]}, and it is stored as connection rows"
            ).replace("leave the hint out", f"{as_rows} to store it as connection rows")
        return BuildError(
            f"{name} cannot be built. {_show(block.path)} is hinted "
            f"px.Format.DENSE, and {why}. {instead}"
        )

    rows = "Leave the hint out, and the layer is stored as connection rows"
    first = dense[0][1]
    if net.config.propagation is Propagation.PIPELINE:
        raise refuse(
            first, "a dense layer under pipeline propagation is not built yet", rows
        )
    if net.config.sharding is not None:
        raise refuse(first, "a dense layer is not run sharded", rows)
    for growth, what in (
        (resolved.grow_conn, "grows connections between any two units"),
        (resolved.grow_unit, "adds units"),
    ):
        if growth is not None:
            raise refuse(
                first,
                f"{name} {what} ({type(growth).__name__}). A dense layer is "
                f"only run in a network whose units and levels do not change",
                rows,
            )

    table = resolve(net, record)
    _, combines, _, of_unit = _receiving_groups(table, record, "forward")
    _, back_combines, _, back_of_unit = _receiving_groups(table, record, "backward")
    pruned = np.full(record.num_units, table.network_units.prune is not None)
    for units, cells in zip(record.unit_blocks, table.units, strict=True):
        size = int(np.prod(units.shape, dtype=np.int64))
        pruned[units.start : units.start + size] = cells.prune is not None

    for k, block in dense:
        policies = table.conns[k]
        if block.src_ids is None or block.dst_ids is None:
            raise refuse(block, "its record does not keep its two handles", rows)
        pooling = block.native is not None and isinstance(block.native.op, Pooling)
        if block.native is not None and not pooling and block.weight_shape is None:
            raise refuse(
                block,
                "it is a convolution whose taps each have a weight of their own. "
                "A convolution is run as one tensor operation with one kernel",
                "Share the kernel (`shared=True`), or leave the hint out",
            )
        if not isinstance(block.capacity, Capacity):
            raise refuse(
                block,
                f"it is given capacity={block.capacity}. A dense layer has no "
                f"connection slots",
                "Leave the capacity out",
            )
        shares = block.native is not None or block.weight_shape is not None
        for phase, what in (("prune", "pruning"), ("grow", "growth")):
            policy = getattr(policies, phase)
            if policy is not None and shares:
                # A mask of the weights leaves out a weight. One use of a
                # shared weight, a tap of a convolution at one place, is not
                # a weight.
                raise refuse(
                    block,
                    f"it has the {phase} policy {type(policy).__name__}; {what} "
                    f"in a dense layer is built only for a layer in which "
                    f"every connection has its own weight",
                    f"Give the layer `{phase}=None`, or leave the hint out",
                )
        if policies.grow is not None:
            rule = type(policies.grow).__name__
            if not proposes_per_layer(policies.grow):
                raise refuse(
                    block,
                    f"its growth rule {rule} scores every pair of the layer. "
                    f"In a dense layer only a rule that proposes is run so far",
                    "Give the layer a rule that proposes "
                    '(`proposer = "per_layer"`), or leave the hint out',
                )
            if not (
                isinstance(_end(block.src_ids), UnitRun)
                and isinstance(_end(block.dst_ids), UnitRun)
            ):
                raise refuse(
                    block,
                    f"it has the grow policy {rule}, and its sources or its "
                    f"destinations are not consecutive units. Growth in a dense "
                    f"layer finds a pair's weight from where its two units are "
                    f"in a run",
                    rows,
                )
        if pruned[block.src].any() or pruned[block.dst].any():
            raise refuse(
                block,
                "units it connects have a pruning policy. A dense layer is only "
                "run between units that do not change",
                "Give those units `prune=None`, or leave the hint out",
            )
        update = policies.update
        if update is not None:
            declared = getattr(update, "product_of", None)
            if not (
                isinstance(declared, tuple)
                and len(declared) == 2
                and all(isinstance(field, UnitField) for field in declared)
            ):
                raise refuse(
                    block,
                    f"its update policy {type(update).__name__} does not declare "
                    f"`product_of`. The totals of a dense layer are one product of "
                    f"two unit fields, so the policy has to say that its "
                    f"`contribution` is exactly `u[at_dst, dst] * u[at_src, src]`: "
                    f"`product_of = (at_dst, at_src)`",
                    "Declare it if that is what `contribution` computes; "
                    "otherwise give the layer `update=None`, or leave the hint out",
                )
            if getattr(update, "combine", None) is not monoid.sum_:
                raise refuse(
                    block,
                    f"its update policy {type(update).__name__} does not combine "
                    f"its contributions with `px.monoid.sum_`. The totals of a "
                    f"dense layer are one product, which is a sum over each "
                    f"weight's uses",
                    rows,
                )
        passes = (
            ("forward", policies.forward, block.dst, combines, of_unit, "source"),
            (
                "backward",
                policies.backward,
                block.src,
                back_combines,
                back_of_unit,
                "destination",
            ),
        )
        for phase, policy, receiving, reducers, group_of, other in passes:
            if policy is None:
                continue  # It sends nothing in this pass.
            if pooling and phase == "backward":
                if not isinstance(policy, MaxPoolBackward):
                    raise refuse(
                        block,
                        f"its backward policy is {type(policy).__name__}. A max "
                        f"pooling run as one tensor operation sends the gradient "
                        f"back to the input that won, which is what "
                        f"px.policies.MaxPoolBackward computes for one connection",
                        "Give the layer `grad=` in place of `backward=`, or "
                        "leave the hint out",
                    )
            elif not isinstance(getattr(policy, "linear_input", None), UnitField):
                raise refuse(
                    block,
                    f"its {phase} policy {type(policy).__name__} does not declare "
                    f"`linear_input`. A dense layer is run as one product of its "
                    f"weights and a unit field, so the policy has to say that its "
                    f"`map` is exactly the weight times that field of the {other}: "
                    f"`linear_input = px.ACTIVATION`, or the field it reads",
                    "Declare it if that is what `map` computes; otherwise leave "
                    "the hint out",
                )
            reached = np.unique(group_of[receiving])
            for group in reached[reached >= 0]:
                if pooling and phase == "forward":
                    if reducers[int(group)] is not monoid.max_:
                        raise refuse(
                            block,
                            "its units do not combine what they receive with "
                            "`px.monoid.max_`. A max pooling run as one tensor "
                            "operation is a maximum over each unit's window",
                            "Give the layer a forward unit policy that combines "
                            "with `px.monoid.max_`, such as px.policies.MaxReduce, "
                            "or leave the hint out",
                        )
                elif reducers[int(group)] is not monoid.sum_:
                    raise refuse(
                        block,
                        f"the units it sends to in the {phase} pass do not combine "
                        f"what they receive with `px.monoid.sum_`. A dense layer is "
                        f"run as one product, which is a sum over each unit's "
                        f"connections",
                        rows,
                    )


def _with_step_fields[GS](
    net: type[Network[GS]],
    static: NetworkStatic,
    state: NetworkState[GS],
    block: DenseBlock,
    arrays: dict[str, Any],
    update: Any,
) -> dict[str, Any]:
    """Give a dense block an array for every field its update's `step` writes.

    A dense block owns its weights and whatever its update keeps for them: an
    optimizer's moments are arrays of the weights' shape beside them. `step` is
    traced with abstract values to find what it writes; nothing is computed.

    Args:
        net: The network class, for a message.
        static: The static configuration, for the connection fields.
        state: The state, for abstract values to trace with.
        block: The block.
        arrays: The block's arrays so far: its weights.
        update: The block's update policy, or None.

    Returns:
        The arrays, with each such field at its default.

    Raises:
        BuildError: If `step` writes a connection's ends or its liveness.
    """
    if update is None:
        return arrays

    def probe(units: Any, conns: Any, g: Any) -> Any:
        c = ConnView(conns)
        i = jnp.int32(0)
        total = update.contribution(
            UnitView(units), UnitIdx(i), UnitIdx(i), c, ConnIdx(i), g
        )
        return dict(update.step(c, ConnIdx(i), g, total).fields)

    written = set(jax.eval_shape(probe, state.units, _one_row(static), state.globals_))
    ends = written & {FROM_ID.name, TO_ID.name, DEAD.name}
    if ends:
        raise BuildError(
            f"{net.__name__} cannot be built. {_show(block.path)} is hinted "
            f"px.Format.DENSE, and the `step` of its update policy "
            f"{type(update).__name__} writes {', '.join(sorted(ends))}. A dense "
            f"layer's connections have no ends to write, and whether one is "
            f"dead is its pruning's to say. Leave the hint out, and the layer "
            f"is stored as connection rows"
        )
    held = dict(arrays)
    for field in static.conn_fields:
        if field.name in written and field.name not in held:
            held[field.name] = jnp.full(
                block.weight_shape, np.asarray(field.default), dtype=field.dtype
            )
    return held


def _end(ids: np.ndarray) -> UnitRun | tuple[int, ...]:
    """One end of a dense block: a run where its units are consecutive."""
    flat = ids.reshape(-1).astype(np.int64)
    if flat.size and (flat == flat[0] + np.arange(flat.size)).all():
        return UnitRun(int(flat[0]), tuple(ids.shape))
    # TODO(dense-format): these ids are in `NetworkStatic`, so in the key the
    # compiled step is cached under. Find out whether a large irregular handle
    # can make hashing that key slow, or fail (card `dense-format`).
    return tuple(int(i) for i in flat)


def _dense_block(
    block: ConnBlock,
    levels: np.ndarray,
    net: type[Network[Any]],
    constants: np.ndarray | None = None,
) -> DenseBlock:
    """Describe a block hinted `Format.DENSE` for the step.

    Args:
        block: The block; `_check_dense` has passed it.
        levels: The level of every unit.
        net: The network class, for a message.
        constants: The value of every constant unit and NaN at every other
            unit, or None when no constant is kept (`_kept_constants`).

    Returns:
        The block as the step runs it.

    Raises:
        BuildError: If the block's sources are on more than one level.
    """
    assert block.src_ids is not None and block.dst_ids is not None
    on = np.unique(levels[block.src])
    if on.size > 1:
        raise BuildError(
            f"{net.__name__} cannot be built. {_show(block.path)} is hinted "
            f"px.Format.DENSE, and its sources are on {on.size} levels "
            f"({', '.join(str(int(level)) for level in on)}). A dense layer is "
            f"one product at one point of the pass, so its sources are on one "
            f"level. Leave the hint out, or give each level's sources a layer "
            f"of its own"
        )
    level = int(on[0]) if on.size else 0
    if block.native is not None and isinstance(block.native.op, Pooling):
        # A max pooling: between the two grids. Its weights are the 1 of each
        # tap inside the input, kept flat and not read.
        return DenseBlock(
            path=block.path,
            shape=tuple(block.shape),
            src=_end(block.native.src),
            src_shape=tuple(block.native.src.shape),
            dst=_end(block.native.dst),
            dst_shape=tuple(block.native.dst.shape),
            weight_shape=(int(block.src.size),),
            level=level,
            pool=block.native.op,
        )
    if block.native is not None:
        # A convolution: between the two grids, with the block's weights as
        # its kernel. `_check_dense` has seen that the block shares them.
        assert block.weight_shape is not None
        assert isinstance(block.native.op, Convolution)
        return DenseBlock(
            path=block.path,
            shape=tuple(block.shape),
            src=_end(block.native.src),
            src_shape=tuple(block.native.src.shape),
            dst=_end(block.native.dst),
            dst_shape=tuple(block.native.dst.shape),
            weight_shape=tuple(block.weight_shape),
            level=level,
            conv=block.native.op,
        )
    return DenseBlock(
        path=block.path,
        shape=tuple(block.shape),
        src=_end(block.src_ids),
        src_shape=tuple(block.src_ids.shape),
        dst=_end(block.dst_ids),
        dst_shape=tuple(block.dst_ids.shape),
        weight_shape=tuple(
            block.shape if block.weight_shape is None else block.weight_shape
        ),
        level=int(on[0]) if on.size else 0,
        src_constant=_constant_of(block.src, constants),
    )


def _starts_sparse(block: ConnBlock) -> bool:
    """Whether a dense block was written with some of its pairs left out.

    Only a block with a weight for every pair can be: `where=` on a dense
    block that shares its weights is refused where it is written. A
    convolution or a pooling records the places of its taps too, and those
    are not pairs left out.
    """
    return (
        block.place is not None and block.native is None and block.weight_shape is None
    )


def _dense_arrays(
    described: DenseBlock, block: ConnBlock, values: np.ndarray
) -> dict[str, Any]:
    """Give a dense block its weights and, when it is masked, its `dead`.

    Args:
        described: The block as the step runs it.
        block: The same block in the record.
        values: Its drawn weights: one for each connection it starts with, or
            for a block that shares weights one for each weight.

    Returns:
        The weights in the block's `weight_shape`, and for a masked block
        `dead`. A pair left out with `where` is dead and its weight is 0; every
        other weight is alive.
    """
    shape = described.weight_shape
    size = int(np.prod(shape, dtype=np.int64))
    dead = np.zeros(size, np.bool_)
    if _starts_sparse(block):
        assert block.place is not None
        whole = np.zeros(size, np.float32)
        whole[block.place] = values
        dead[:] = True
        dead[block.place] = False
        values = whole
    arrays: dict[str, Any] = {
        WEIGHT.name: jnp.asarray(values.reshape(shape), WEIGHT.dtype)
    }
    if described.masked:
        arrays[DEAD.name] = jnp.asarray(dead.reshape(shape))
    return arrays


def _kept_constants(record: Record, propagation: Propagation) -> np.ndarray | None:
    """The value of every constant unit, where a step may rely on it.

    Args:
        record: The traced topology.
        propagation: How the network propagates.

    Returns:
        One value for each unit: a constant unit's value, NaN at every other.
        None when the network does not propagate topologically: a constant
        is kept only then (`materialize`).
    """
    if propagation is not Propagation.TOPOLOGICAL:
        return None
    values = np.full(record.num_units, np.nan, np.float64)
    for units in record.unit_blocks:
        if units.constant is not None:
            size = int(np.prod(units.shape, dtype=np.int64))
            values[units.start : units.start + size] = units.constant
    return values


def _constant_of(src: np.ndarray, constants: np.ndarray | None) -> float | None:
    """The value every source of a block holds, if they are one constant.

    Args:
        src: The block's sources, one id for each connection.
        constants: As `_dense_block` takes it.

    Returns:
        The value, when every source is a constant unit of that one value;
        None otherwise.
    """
    if constants is None or src.size == 0:
        return None
    held = np.unique(constants[src])
    if held.size != 1 or np.isnan(held[0]):
        return None
    return float(held[0])


def materialize[GS](
    record: Record,
    net: type[Network[GS]],
    key: PRNGKeyArray,
    *,
    globals_: GS,
    check_cycle: bool = True,
    capacity_headroom: float = 0.0,
    capacity_align: int | None = None,
) -> tuple[NetworkStatic, NetworkState[GS]]:
    """Turn a traced topology into a state that `px.make_step` can run.

    Record ids are the state's unit ids, unchanged. A record with one input declares
    that input's shape as `static.input_shape`, and a step's `inputs` are given in
    it; likewise one returned handle and `static.output_shape`, for a step's
    `targets` and outputs. With several inputs, a step's `inputs` is one flat vector:
    the inputs flattened in row-major order, one after another in the order they
    were given to `trace`. Several returned handles are flattened and joined the
    same way.

    A constant unit starts at its value and keeps it, because nothing feeds it. That
    holds under topological propagation only.

    Each block's weights are drawn by its initializer, `lecun_normal()` when it has
    none, from a key derived from `key` and the block's path. The same key and the
    same topology give the same weights in every run, and adding a layer does not
    change the weights of the others. The fans an initializer is given are counted
    over the whole record: the fan-in leaves out connections from constant units, so
    a bias does not count, and the fan-out counts every connection.

    Two connections between the same pair of units, written by two blocks, become two
    connections, each with its own weight.

    The connections are stored block by block. In each bucket (the connections whose
    sources are on one level) a block has one run of slots, as long as its capacity,
    with its connections sorted by source and then destination; the runs follow one
    another in the order the blocks were written, and the rest of the bucket is
    spare. `static.layout` records the runs of every block, and the unit ids of every
    block of units. A network that grows connections of its own is the exception: it
    is stored as one sorted bucket per level and has no layout.

    Args:
        record: The traced topology.
        net: The network class, as today's builder takes it: its policies and fields.
        key: The key the weights are drawn from.
        globals_: The network's globals value.
        check_cycle: Whether to refuse a record whose connections close a cycle,
            naming the blocks involved. Off, the check is left to the builder, which
            refuses a cycle for a topological network and accepts one for a pipeline
            network.
        capacity_headroom: Extra room in each bucket, beyond its blocks, as a
            fraction of them (`from_edges`).
        capacity_align: What a bucket's capacity is rounded up to a multiple of,
            or None for the next power of two (`from_edges`).

    Returns:
        The `(static, state)` pair, as `NetworkBuilder.from_edges` returns it.

    Raises:
        BuildError: If the network has a `sharding` (a network built from a
            topology is not sharded), if a connection leads into a constant unit,
            if the connections close a cycle and `check_cycle` is on, if an
            initializer cannot be called or does not return weights of its
            block's shape, or if a layer is given a number as its capacity and
            it cannot be honoured: the network grows connections of its own, the
            layer has no connections, or its sources are on several levels. Also
            if a layer is hinted `plastax.Format.DENSE` and cannot be run so (see
            `_check_dense`), or its sources are on several levels. Also if a
            layer given a growth rule has no connections, sources on several
            levels, or a destination that is not on a deeper level than its
            sources. Also if the loss has an `axis` the shape of the outputs
            does not have, or the topology returns several handles.
    """
    refuse_sharded_layers(net.config.sharding, True, net.__name__)
    _check_dense(record, net)
    if record.blocks:
        src = np.concatenate([block.src for block in record.blocks])
        dst = np.concatenate([block.dst for block in record.blocks])
    else:
        src = dst = np.zeros(0, np.int32)
    _check(record, src, dst, check_cycle)
    spans = _spans(record, net, src, dst)
    _check_growth(record, net, src, dst)
    # A block hinted DENSE is given to the builder with no connections: it has
    # no rows, and keeps its place among the blocks of the layout.
    dense = [_is_dense(block) for block in record.blocks]
    if spans is not None:
        spans = [
            BlockSpan(0) if is_dense else span
            for span, is_dense in zip(spans, dense, strict=True)
        ]

    activation = np.full(record.num_units, ACTIVATION.default, ACTIVATION.dtype)
    for units in record.unit_blocks:
        if units.constant is not None:
            size = int(np.prod(units.shape, dtype=np.int64))
            activation[units.start : units.start + size] = units.constant

    counted = ~np.isin(src, record.constants)
    in_degree = np.bincount(dst[counted], minlength=record.num_units)
    out_degree = np.bincount(src, minlength=record.num_units)
    drawn = [_weights(block, key, in_degree, out_degree) for block in record.blocks]
    sharing = [
        block.weight_shape is not None and not is_dense
        for block, is_dense in zip(record.blocks, dense, strict=True)
    ]
    # A connection that uses a shared weight keeps no value of its own; its
    # weight is in the store, block after block, and it names its place there.
    own = [
        np.zeros(0 if is_dense else block.src.size, np.float32)
        if shares or is_dense
        else values
        for block, values, shares, is_dense in zip(
            record.blocks, drawn, sharing, dense, strict=True
        )
    ]
    weights = np.concatenate([np.zeros(0, np.float32), *own])
    shared_weights: np.ndarray | None = None
    columns: dict[str, np.ndarray] = {}
    if any(sharing):
        _check_sharing(record, net, spans)
        held = [values for values, shares in zip(drawn, sharing, strict=True) if shares]
        starts = np.cumsum([0, *(values.size for values in held)])
        places = iter(starts)
        index = [
            np.zeros(0, np.int32)
            if is_dense
            else np.full(block.src.size, NOT_SHARED, np.int32)
            if block.weight_index is None
            else block.weight_index + np.int32(next(places))
            for block, is_dense in zip(record.blocks, dense, strict=True)
        ]
        shared_weights = np.concatenate(held)
        columns[WEIGHT_INDEX.name] = np.concatenate(index).astype(np.int32)

    inputs = [ids.reshape(-1) for ids in record.inputs.values()]
    outputs = [ids.reshape(-1) for ids in record.outputs]
    empty = np.zeros(0, np.int32)
    stored = [block for block in record.blocks if not _is_dense(block)]
    unstored = [block for block in record.blocks if _is_dense(block)]
    static, state = NetworkBuilder.from_edges(
        net,
        record.num_units,
        np.concatenate([empty, *(block.src for block in stored)]),
        np.concatenate([empty, *(block.dst for block in stored)]),
        weights=weights,
        input_ids=tuple(int(i) for ids in inputs for i in ids),
        output_ids=tuple(int(i) for ids in outputs for i in ids),
        globals_=globals_,
        extra_unit_columns={ACTIVATION.name: activation},
        extra_conn_columns=columns,
        shared_weights=shared_weights,
        capacity_headroom=capacity_headroom,
        capacity_align=capacity_align,
        blocks=spans,
        order_edges=(
            np.concatenate([empty, *(block.src for block in unstored)]),
            np.concatenate([empty, *(block.dst for block in unstored)]),
        ),
    )
    if unstored:
        levels = np.asarray(state.units[LEVEL.name])
        constants = _kept_constants(record, static.propagation)
        static = dataclasses.replace(
            static,
            dense=tuple(
                _dense_block(block, levels, net, constants) for block in unstored
            ),
        )
        if (
            not stored
            and static.sharding is None
            and static.propagation is Propagation.TOPOLOGICAL
            and PRUNED.name not in state.units
        ):
            # No connection rows, and units that stay as they are: a pass may
            # hold a unit column by its runs (`plastax.dense.find_unit_runs`).
            static = dataclasses.replace(
                static,
                unit_runs=px_dense.find_unit_runs(
                    static.dense, levels, static.input_ids
                ),
            )
        of_dense = [
            policies
            for block, policies in zip(
                record.blocks, resolve(net, record).conns, strict=True
            )
            if _is_dense(block)
        ]
        updates = [policies.update for policies in of_dense]
        # A block that may be pruned or grown is masked: it holds which
        # weights are dead.
        static = dataclasses.replace(
            static,
            dense=tuple(
                dataclasses.replace(
                    described,
                    # A pair left out with `where` is a dead weight.
                    masked=policies.prune is not None
                    or policies.grow is not None
                    or _starts_sparse(block),
                    capacity=int(block.src.size) if _starts_sparse(block) else None,
                )
                for described, policies, block in zip(
                    static.dense, of_dense, unstored, strict=True
                )
            ),
        )
        state = dataclasses.replace(
            state,
            dense=tuple(
                _dense_arrays(described, block, values)
                for described, block, values in zip(
                    static.dense,
                    unstored,
                    (v for v, d in zip(drawn, dense, strict=True) if d),
                    strict=True,
                )
            ),
        )
        state = dataclasses.replace(
            state,
            dense=tuple(
                _with_step_fields(net, static, state, described, arrays, update)
                for described, arrays, update in zip(
                    static.dense, state.dense, updates, strict=True
                )
            ),
        )
    shapes = [ids.shape for ids in record.inputs.values()]
    returned = [ids.shape for ids in record.outputs]
    layout = static.layout
    if layout is not None:
        unit_runs = tuple(
            (units.start, units.start + int(np.prod(units.shape, dtype=np.int64)))
            for units in record.unit_blocks
        )
        layout = dataclasses.replace(layout, unit_runs=unit_runs)
    static = dataclasses.replace(
        static,
        input_shape=shapes[0] if len(shapes) == 1 else None,
        output_shape=returned[0] if len(returned) == 1 else None,
        layout=layout,
    )
    if shared_weights is not None:
        state = _with_weight_fields(record, net, static, state)
    if net.loss is not None:
        # Refused here, when the network is built, and not at its first step.
        group_positions(
            net.loss,
            len(static.output_ids),
            static.output_shape,
            net.__name__,
            no_shape=f"its topology returns {len(returned)} handles",
        )
    return static, state
