"""How an audit test reads a built network: by the names of its layers, in numpy.

Every function takes the network class and the two values `net.build` returned, as
`read.layer(net, *net.build(KEY), "middle")`, and names a layer by its path in the
topology: `"middle"`, or `"middle.bias_weight"` for one of its parts.

The first section is built on `px.inspect` alone. The second is every place the audit
tests read what is not public; each function there says what would replace it.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np

import plastax as px
import plastax.layers as pxl


# --------------------------------------------------------------------------- #
# Through `px.inspect`
# --------------------------------------------------------------------------- #
def module(net: type[px.Network[Any]], path: str) -> Any:
    """The layer at `path` in the network's topology: `"middle"`, `"middle.weight"`."""
    return functools.reduce(getattr, path.split("."), net.topology)


def units(
    net: type[px.Network[Any]],
    static: Any,
    state: Any,
    path: str | None = None,
    field: px.UnitField[Any] = px.ACTIVATION,
) -> np.ndarray:
    """A unit field over the units a layer created, in the shape of its handle.

    With no `path` it is the field over every unit of the network, in unit order.
    """
    given = (static, state)
    if path is None:
        return np.asarray(px.inspect.unit_field(net, given, field))
    return np.asarray(px.inspect.unit_field(net, given, field, module(net, path)))


def conns(
    net: type[px.Network[Any]],
    static: Any,
    state: Any,
    path: str,
    field: px.ConnField[Any] = px.WEIGHT,
) -> np.ndarray:
    """A connection field over the live connections of a layer, in storage order.

    The connections of `"middle"` are its weights and its bias; `"middle.weight"`
    and `"middle.bias_weight"` are each alone.
    """
    read = px.inspect.connections(net, (static, state), module(net, path))
    return np.asarray(read.field(field))


def pairs(
    net: type[px.Network[Any]], static: Any, state: Any, path: str
) -> list[tuple[int, int]]:
    """The (source, destination) unit ids of a layer's live connections, sorted."""
    read = px.inspect.connections(net, (static, state), module(net, path))
    return sorted(zip(read.src.tolist(), read.dst.tolist(), strict=True))


def layer(
    net: type[px.Network[Any]],
    static: Any,
    state: Any,
    name: str,
    after: str | None = None,
    *fields: px.ConnField[Any],
) -> dict[str, np.ndarray]:
    """One `Dense` layer with no bias as matrices of destinations by sources.

    Args:
        net: The network class.
        static: What `net.build` returned beside the state.
        state: The state.
        name: The layer's name in the topology.
        after: The layer whose units it reads, or None when it reads the inputs.
        *fields: Connection fields to read beside the weight.

    Returns:
        `live`, True where the pair is connected, and `weight` and each of `fields`
        by its name. For a layer on rows a pair that is not connected reads 0; for
        a tensor product it reads what the layer's array holds there.
    """
    wanted = (px.WEIGHT, *fields)
    for block, arrays in zip(static.dense, state.dense, strict=True):
        if block.path == (name, "weight"):
            dead = mask_of(static, state, name)
            weight = np.asarray(arrays[px.WEIGHT.name])
            live = np.ones(weight.shape, bool) if dead is None else ~dead
            return {
                "live": live,
                **{f.name: np.asarray(arrays[f.name]) for f in wanted},
            }
    layer_ = getattr(net.topology, name)
    read = px.inspect.connections(net, (static, state), layer_)
    dst_ids = px.inspect.unit_ids(net, layer_).reshape(-1)
    if after is None:
        src_ids = np.arange(int(np.prod(net.input_shape)))
    else:
        src_ids = px.inspect.unit_ids(net, getattr(net.topology, after)).reshape(-1)
    row, col = np.searchsorted(dst_ids, read.dst), np.searchsorted(src_ids, read.src)
    shape = (len(dst_ids), len(src_ids))
    out = {"live": np.zeros(shape, bool)}
    out["live"][row, col] = True
    for f in wanted:
        values = read.field(f)
        out[f.name] = np.zeros(shape, values.dtype)
        out[f.name][row, col] = values
    return out


# --------------------------------------------------------------------------- #
# What is not public. Each of these goes when its public reader exists.
# --------------------------------------------------------------------------- #
def mask_of(static: Any, state: Any, name: str) -> np.ndarray | None:
    """The mask of a layer run as a tensor product: True where a weight is dead.

    None for a layer on rows, and for a tensor product that has no mask.

    This reads the state's own arrays, as the first branch of `layer` does.
    `px.inspect.connections` does not read a layer hinted DENSE yet (card
    `inspect-module`); when it does, this function goes and `layer` loses that
    branch.
    """
    for block, arrays in zip(static.dense, state.dense, strict=True):
        if block.path == (name, "weight") and "dead" in arrays:
            return np.asarray(arrays["dead"])
    return None


def stored(
    net: type[px.Network[Any]], static: Any, state: Any
) -> dict[str, np.ndarray]:
    """The weights a network keeps outside its connection rows, by block name.

    A block on rows that shares its weights (a convolution) keeps them in a store,
    and a block run as a tensor product keeps them as one array. Each is returned
    in its declared shape under its path, as `"conv1.weight"`.

    This reads the state's own arrays and a private function of `plastax.layers`.
    `px.inspect.connections` reads a shared weight through each connection that uses
    it but does not say which kernel entry that is, and does not read a layer hinted
    DENSE yet (card `inspect-module`); a public reader of a layer's weights in their
    declared shape would replace this function.
    """
    from plastax.layers._growth import store_spans

    record = pxl.trace(net.topology, {"x": static.input_shape})
    read: dict[str, np.ndarray] = {}
    store = np.asarray(state.shared.get(px.WEIGHT.name, ()))
    for k, (first, count) in store_spans(record).items():
        block = record.blocks[k]
        kernel = store[first : first + count].reshape(block.weight_shape)
        read[".".join(block.path)] = kernel
    for block, arrays in zip(static.dense, state.dense, strict=True):
        if px.WEIGHT.name in arrays:
            read[".".join(block.path)] = np.asarray(arrays[px.WEIGHT.name])
    return read


def check_hint(layer_name: str, given: object) -> None:
    """Give a layer a `hint=` of the wrong type, as a user with no type checker can.

    The tests run under a run-time type checker (jaxtyping), which stops the keyword
    before the layer sees it, so the layer's own check is called directly. Without
    the checker this is `Dense(3, hint=given)` for `check_hint("Dense", given)`, and
    that call replaces this function wherever the tests are run without it.
    """
    from plastax.layers._primitives import check_hint as check

    check(layer_name, given)
