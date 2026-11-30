"""Reading state back out of a built network, on the host.

Numpy in, numpy out: these functions are for tests and for looking at a network
between steps, never for use inside a step. Every function takes the network class
first. Where a function reads values it also takes the network's state, given as
the `Driver` that `Network.init` returns, as the `(static, state)` pair that
`Network.build` returns, or as a bare `NetworkState`. A bare state is enough for
everything except the connections of one layer, which needs to know where that
layer's slots are (`NetworkStatic.layout`).

A layer is named by the object in the network's topology: a layer such as the
`Dense` at `net.topology.fc`, or one of its primitives (`fc.weight`, `fc.units`).
The topology module itself names every block.

Not built yet: references to units (`UnitsRef`, `UnitRef`, `Input`), which do not
exist, and `format`, the format a layer is stored in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from plastax._types import (
    DEAD,
    FROM_ID,
    PRUNED,
    TO_ID,
    WEIGHT_INDEX,
    ConnField,
    UnitField,
)
from plastax.driver import Driver
from plastax.layers import BuildError, ConnBlock, Module, Record, UnitBlock
from plastax.network import Network
from plastax.state import NetworkState, NetworkStatic

type Given = Driver[Any] | tuple[NetworkStatic, NetworkState[Any]] | NetworkState[Any]


@dataclass(frozen=True, eq=False)
class Connections:
    """Live connections, read from a state.

    Every array is in the same order: connection `k` runs from `src[k]` to `dst[k]`.
    Dead slots are left out. A field that belongs to a shared weight is read
    through: every connection that uses the weight shows the weight's value.

    Attributes:
        src: The source unit id of each connection.
        dst: The destination unit id of each connection.
    """

    src: np.ndarray
    dst: np.ndarray
    _columns: dict[str, np.ndarray]

    def field(self, field: ConnField[Any] | UnitField[Any]) -> np.ndarray:
        """A connection field's value on each connection.

        Args:
            field: The field. A `UnitField` is accepted only to be refused with a
                `BuildError` that says so.

        Returns:
            The values, in the order of `src` and `dst`.

        Raises:
            BuildError: If `field` is not a connection field of the network.
        """
        return self._columns[_conn_name(field, self._columns)]


def connections(
    net: type[Network[Any]], state: Given, layer: Module | None = None
) -> Connections:
    """The live connections of one layer, or of the whole network.

    For the whole network the connections are in storage order. A layer made of
    several primitives (a `Dense` with a bias has `weight` and `bias_weight`) gives
    the connections of all of them, block after block in the order they were
    created; a primitive gives its own block only. Within a block they are in
    storage order.

    Args:
        net: The network class.
        state: The network's state: a `Driver`, a `(static, state)` pair, or a
            `NetworkState`. A layer's connections need one of the first two.
        layer: A layer of the network's topology, or None for every connection.

    Returns:
        The live connections.

    Raises:
        BuildError: If `layer` is given with a bare `NetworkState`, if the network
            grows connections between any units and so keeps no layer's
            connections in one place, or if `layer` is not part of the network's
            topology or creates no connections.
    """
    static, arrays = _split(state)
    buckets = [{k: np.asarray(v) for k, v in b.items()} for b in arrays.conns]
    # A connection that uses a shared weight keeps no value of its own for the
    # fields the store holds: it is read through, as a policy reads it.
    for name, held in arrays.shared.items():
        store = np.asarray(held)
        for bucket in buckets:
            index = bucket[WEIGHT_INDEX.name]
            uses = index < len(store)
            bucket[name] = np.where(uses, store[np.where(uses, index, 0)], bucket[name])
    if layer is None:
        slots = [(b, 0, len(b[DEAD.name])) for b in buckets]
    else:
        name = type(layer).__name__
        if static is None:
            raise BuildError(
                f"the connections of {name} cannot be read from a bare NetworkState, "
                f"which does not say where a layer's connections are stored; pass "
                f"the Driver that {net.__name__}.init returns or the (static, state) "
                f"pair that {net.__name__}.build returns"
            )
        # FIXME(dense-format): a layer hinted px.Format.DENSE has no rows, so it
        # reads here as a layer with no connections. Its sources, destinations
        # and weights are in `static.dense` and `state.dense`; read them through
        # the same code as `ConnView` once that reads a dense layer (card
        # `inspect-module`).
        if static.layout is None:
            raise BuildError(
                f"{net.__name__} grows connections between any units, so the "
                f"connections of {name} are not kept in one place and cannot be "
                f"read by layer; read the whole network's with layer=None"
            )
        record = net._trace()
        index = _owned(record, record.blocks, layer, net)
        if not index:
            raise BuildError(f"{_describe(record, layer)} creates no connections")
        slots = [
            (buckets[run.bucket], run.start, run.stop)
            for i in index
            for run in static.layout.conn_runs[i]
        ]
    names = buckets[0].keys() if buckets else (DEAD.name, FROM_ID.name, TO_ID.name)
    columns: dict[str, np.ndarray] = {}
    for key in names:
        parts = [
            b[key][start:stop][~b[DEAD.name][start:stop]] for b, start, stop in slots
        ]
        dtype = buckets[0][key].dtype if buckets else np.int32
        columns[key] = np.concatenate([np.zeros(0, dtype), *parts])
    return Connections(columns[FROM_ID.name], columns[TO_ID.name], columns)


def unit_field(
    net: type[Network[Any]],
    state: Given,
    field: UnitField[Any] | ConnField[Any],
    ref: Module | None = None,
) -> np.ndarray:
    """A unit field's values, over every live unit or over one layer's units.

    Args:
        net: The network class.
        state: The network's state: a `Driver`, a `(static, state)` pair, or a
            `NetworkState`.
        field: The field. A `ConnField` is accepted only to be refused with a
            `BuildError` that says so.
        ref: A layer of the network's topology, or None for every live unit.

    Returns:
        With `ref` None, the value of every live unit, in unit order. With a
        layer, the values of its units (see `unit_ids`), in the shape of their
        handle.

    Raises:
        BuildError: If `field` is not a unit field of the network, or `ref` is not
            part of the network's topology or creates no units.
    """
    units = _split(state)[1].units
    if not isinstance(field, UnitField) or field.name not in units:
        raise BuildError(
            f"{_shown(field)} is not a unit field of {net.__name__}; its unit "
            f"fields are {', '.join(sorted(units))}"
        )
    values = np.asarray(units[field.name])
    if ref is None:
        pruned = units.get(PRUNED.name)
        return values if pruned is None else values[~np.asarray(pruned)]
    return values[unit_ids(net, ref)]


def unit_ids(net: type[Network[Any]], ref: Module) -> np.ndarray:
    """The unit ids of a layer's units, in the shape of their handle.

    A layer gives the units it created, leaving out constant units such as the
    one a `Dense` bias reads; with several blocks of units left, their ids are
    joined, flat, in the order they were created. A primitive (`fc.units`,
    `fc.one`) gives exactly its own block.

    Args:
        net: The network class.
        ref: A layer of the network's topology.

    Returns:
        The unit ids, as an int32 array.

    Raises:
        BuildError: If `ref` is not part of the network's topology or creates no
            units.
    """
    record = net._trace()
    blocks = record.unit_blocks
    index = _owned(record, blocks, ref, net)
    primitive = [i for i in index if blocks[i].path == record._paths[id(ref)]]
    if not primitive:
        index = [i for i in index if blocks[i].constant is None]
    if not index:
        raise BuildError(f"{_describe(record, ref)} creates no units")
    ids = [_ids(blocks[i]) for i in index]
    return ids[0] if len(ids) == 1 else np.concatenate([i.reshape(-1) for i in ids])


def sources(net: type[Network[Any]], layer: Module) -> np.ndarray:
    """The unit ids a layer's connections start from, as the topology wrote them.

    Args:
        net: The network class.
        layer: A layer of the network's topology.

    Returns:
        The distinct ids, sorted. That is the order of the handle the layer read
        only while that handle's ids are consecutive, as they are when it was
        created by one layer.

    Raises:
        BuildError: If `layer` is not part of the network's topology or creates
            no connections.
    """
    return _ends(net, layer, "src")


def destinations(net: type[Network[Any]], layer: Module) -> np.ndarray:
    """The unit ids a layer's connections end in, as the topology wrote them.

    Args:
        net: The network class.
        layer: A layer of the network's topology.

    Returns:
        The distinct ids, sorted. That is the order of the layer's handle only
        while that handle's ids are consecutive, as they are when it was created
        by one layer.

    Raises:
        BuildError: If `layer` is not part of the network's topology or creates
            no connections.
    """
    return _ends(net, layer, "dst")


def num_units(net: type[Network[Any]], state: Given) -> int:
    """How many units are alive.

    Args:
        net: The network class.
        state: The network's state: a `Driver`, a `(static, state)` pair, or a
            `NetworkState`.

    Returns:
        The count.
    """
    units = _split(state)[1].units
    pruned = units.get(PRUNED.name)
    if pruned is None:
        return int(np.asarray(next(iter(units.values()))).shape[0])
    return int((~np.asarray(pruned)).sum())


def num_connections(net: type[Network[Any]], state: Given) -> int:
    """How many connections are alive, over the whole network.

    Args:
        net: The network class.
        state: The network's state: a `Driver`, a `(static, state)` pair, or a
            `NetworkState`.

    Returns:
        The count.
    """
    conns = _split(state)[1].conns
    return int(sum((~np.asarray(b[DEAD.name])).sum() for b in conns))


def _split(state: Given) -> tuple[NetworkStatic | None, NetworkState[Any]]:
    """The static configuration, when given, and the state."""
    if isinstance(state, Driver):
        return state.static, state.state
    if isinstance(state, tuple):
        return state
    return None, state


def _owned(
    record: Record,
    blocks: list[ConnBlock] | list[UnitBlock],
    layer: Module,
    net: type[Network[Any]],
) -> list[int]:
    """The indices of the blocks a layer made, in record order.

    Raises:
        BuildError: If the layer is not part of the network's topology.
    """
    path = record._paths.get(id(layer))
    if path is None:
        raise BuildError(
            f"this {type(layer).__name__} is not part of the topology of "
            f"{net.__name__}; name a layer as it is set up there, such as "
            f"{net.__name__}.topology.<name>"
        )
    return [i for i, b in enumerate(blocks) if b.path[: len(path)] == path]


def _describe(record: Record, layer: Module) -> str:
    """A layer as an error names it: its type and path."""
    path = ".".join(record._paths[id(layer)]) or "the topology"
    return f"{type(layer).__name__} at {path}"


def _ids(block: UnitBlock) -> np.ndarray:
    """A block's unit ids, in the shape of its handle."""
    count = int(np.prod(block.shape, dtype=np.int64))
    return np.arange(block.start, block.start + count, dtype=np.int32).reshape(
        block.shape
    )


def _ends(net: type[Network[Any]], layer: Module, end: str) -> np.ndarray:
    """The distinct sources or destinations of a layer's connections, sorted.

    Raises:
        BuildError: If the layer is not part of the network's topology or creates
            no connections.
    """
    record = net._trace()
    index = _owned(record, record.blocks, layer, net)
    if not index:
        raise BuildError(f"{_describe(record, layer)} creates no connections")
    ids = np.concatenate([getattr(record.blocks[i], end) for i in index])
    return np.unique(ids).astype(np.int32)


def _conn_name(field: object, columns: dict[str, np.ndarray]) -> str:
    """A connection field's column name, checked against the columns there are.

    Raises:
        BuildError: If `field` is not a connection field among the columns.
    """
    if isinstance(field, ConnField) and field.name in columns:
        return field.name
    kind = "a unit field" if isinstance(field, UnitField) else "not a field"
    if isinstance(field, ConnField):
        kind = "not a connection field of this network"
    raise BuildError(
        f"{_shown(field)} is {kind}; the connection fields are "
        f"{', '.join(sorted(columns))}"
    )


def _shown(field: object) -> str:
    """A field as an error names it."""
    name = getattr(field, "name", None)
    return f"field {name!r}" if isinstance(name, str) else repr(field)
