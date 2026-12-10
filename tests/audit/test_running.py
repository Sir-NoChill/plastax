"""Domain: running a network and reading its state.

A network is stepped, and `px.inspect` reads what it holds afterwards: connections,
unit fields, unit ids, counts. The rule every test here comes back to is that what is
read is what the declaration says is there: units are numbered in the order the
topology creates them (inputs first, then each layer's units and, for a `Dense` with a
bias, its constant unit after them), and only what is alive is read.

The last section is what a user is told when a reading or a sharding is refused.

Matrices are destinations by sources.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, Dense

from . import nets, policies, toy
from .nets import KEY
from .toy import N_IN, W1, W2, X

f32 = np.float32


# --------------------------------------------------------------------------- #
# The network that is read
# --------------------------------------------------------------------------- #
BORN = px.ConnField[np.int32]("born", default=-1)
SCORE = px.UnitField[np.float32]("score", default=0.0)
B2 = np.array([0.25, -0.5, 0.75], f32)


def ids(start: int, count: int) -> np.ndarray:
    return np.arange(start, start + count)


# Unit ids of `three_layers()`: the input, then each layer's units and its constant
# unit, which holds the 1 its bias multiplies.
INPUT = ids(0, 5)
FIRST, FIRST_ONE = ids(5, 4), 9
MIDDLE, MIDDLE_ONE = ids(10, 3), 13
HEAD, HEAD_ONE = ids(14, 2), 16
N_UNITS = 17
N_CONNECTIONS = (5 * 4 + 4) + (4 * 3 + 3) + (3 * 2 + 2)


def three_layers(
    bias: bool = True, capacity: int | None = None, **attributes: Any
) -> type[px.Network[None]]:
    """5 inputs -> first (4) -> middle (3) -> head (2), each with a bias or none.

    `capacity` is the number of slots the middle layer's weights are given.
    """
    spare = {} if capacity is None else {"capacity": capacity}
    middle = {"bias_init": px.init.array(B2), **spare}
    topology = toy.three_layers(middle=middle, bias=bias)
    return nets.network(topology, (N_IN,), **attributes)


def grid() -> type[px.Network[None]]:
    """5 inputs -> `grid`, 2 by 3 units that each read every input -> `out` (1)."""

    class Grid(pxl.Module):
        def setup(self) -> None:
            self.grid = pxl.CreateUnits()
            self.wire = pxl.CreateConnections()
            self.out = Dense(1, bias=False)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            y = self.grid(shape=(2, 3))
            self.wire(x[None, None, :], y[:, :, None])
            return self.out(y)

    return nets.network(Grid(), (N_IN,))


def stepped(net: type[px.Network[None]], static: Any, state: Any) -> Any:
    """The state after one step on `X`. The step consumes the state it is given."""
    return px.make_step(net, static)(state, px.StepInputs(inputs=X, targets=None)).state


def pairs(conns: Any) -> list[tuple[int, int]]:
    """The (source, destination) of each connection read, in the order read."""
    return list(zip(conns.src.tolist(), conns.dst.tolist(), strict=True))


def dense_pairs(src: Any, dst: Any) -> set[tuple[int, int]]:
    return {(int(s), int(d)) for s in src for d in dst}


def matrix(conns: Any, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The weights read, as a matrix of destinations by sources."""
    out = np.full((len(dst), len(src)), np.nan, f32)
    out[np.searchsorted(dst, conns.dst), np.searchsorted(src, conns.src)] = conns.field(
        px.WEIGHT
    )
    return out


@functools.cache
def plain() -> SimpleNamespace:
    """`three_layers()` built once, for the tests that only read it."""
    net = three_layers()
    static, state = net.build(KEY)
    return SimpleNamespace(
        net=net, static=static, state=state, given=(static, state), layers=net.topology
    )


# --------------------------------------------------------------------------- #
# Connections
# --------------------------------------------------------------------------- #
def test_each_layer_gives_its_own_connections_and_the_network_gives_them_all() -> None:
    n = plain()
    expected = {
        "first": dense_pairs(INPUT, FIRST) | dense_pairs([FIRST_ONE], FIRST),
        "middle": dense_pairs(FIRST, MIDDLE) | dense_pairs([MIDDLE_ONE], MIDDLE),
        "head": dense_pairs(MIDDLE, HEAD) | dense_pairs([HEAD_ONE], HEAD),
    }

    weight: dict[tuple[int, int], float] = {}
    for name, wanted in expected.items():
        conns = px.inspect.connections(n.net, n.given, getattr(n.layers, name))
        assert len(pairs(conns)) == len(wanted)  # each pair once
        assert set(pairs(conns)) == wanted
        weight.update(zip(pairs(conns), conns.field(px.WEIGHT).tolist(), strict=True))

    # With no layer named, and with the topology itself named: all of them.
    for every in (
        px.inspect.connections(n.net, n.given),
        px.inspect.connections(n.net, n.given, n.layers),
    ):
        assert len(pairs(every)) == N_CONNECTIONS
        assert set(pairs(every)) == set(weight)
        np.testing.assert_array_equal(
            every.field(px.WEIGHT), np.array([weight[p] for p in pairs(every)], f32)
        )
        np.testing.assert_array_equal(every.field(px.FROM_ID), every.src)
        np.testing.assert_array_equal(every.field(px.TO_ID), every.dst)


def test_a_layer_with_a_bias_gives_its_weights_then_its_bias() -> None:
    n = plain()
    middle = n.layers.middle

    whole = px.inspect.connections(n.net, n.given, middle)
    weight = px.inspect.connections(n.net, n.given, middle.weight)
    bias = px.inspect.connections(n.net, n.given, middle.bias_weight)

    assert pairs(whole) == pairs(weight) + pairs(bias)
    # Each connection holds the value its place was initialized with.
    np.testing.assert_array_equal(matrix(weight, FIRST, MIDDLE), W2)
    np.testing.assert_array_equal(
        matrix(bias, np.array([MIDDLE_ONE]), MIDDLE), B2[:, None]
    )


def test_sources_and_destinations_are_the_units_a_layer_reads_and_writes() -> None:
    n = plain()
    middle = n.layers.middle

    np.testing.assert_array_equal(
        px.inspect.sources(n.net, middle), np.append(FIRST, MIDDLE_ONE)
    )
    np.testing.assert_array_equal(px.inspect.destinations(n.net, middle), MIDDLE)
    np.testing.assert_array_equal(px.inspect.sources(n.net, middle.weight), FIRST)
    np.testing.assert_array_equal(
        px.inspect.sources(n.net, middle.bias_weight), [MIDDLE_ONE]
    )

    # A layer that reads only some of the units before it: those, in unit order.
    class TwoOfTheInputs(pxl.Module):
        def setup(self) -> None:
            self.wire = pxl.CreateConnections()
            self.out = pxl.CreateUnits()

        def __call__(self, x: pxl.Units) -> pxl.Units:
            y = self.out(shape=(2,))
            self.wire(x[[3, 1]], y)
            return y

    net = nets.network(TwoOfTheInputs(), (N_IN,))
    net.build(KEY)
    wire = net.topology.wire
    np.testing.assert_array_equal(px.inspect.sources(net, wire), [1, 3])
    np.testing.assert_array_equal(px.inspect.destinations(net, wire), [N_IN, N_IN + 1])


def test_a_driver_a_pair_and_a_bare_state_are_read_alike() -> None:
    net = three_layers()
    driver = net.init(KEY)
    pair = (driver.static, driver.state)
    middle = net.topology.middle

    by_driver = px.inspect.connections(net, driver, middle)
    by_pair = px.inspect.connections(net, pair, middle)
    assert pairs(by_driver) == pairs(by_pair)
    np.testing.assert_array_equal(by_driver.field(px.WEIGHT), by_pair.field(px.WEIGHT))

    # A bare state is enough for the whole network (a layer needs more: see REFUSED).
    bare = px.inspect.connections(net, driver.state)
    assert pairs(bare) == pairs(px.inspect.connections(net, pair))
    assert px.inspect.num_units(net, driver) == N_UNITS


@pytest.mark.parametrize(
    "room",
    [
        pytest.param({}, id="as_built"),
        pytest.param(
            {"capacity": 20, "config": px.Config(unit_capacity=40)},
            id="with_spare_capacity",
        ),
    ],
)
def test_room_that_is_not_used_is_neither_units_nor_connections(
    room: dict[str, Any],
) -> None:
    net = three_layers(**room)
    static, state = net.build(KEY)

    weight = px.inspect.connections(net, (static, state), net.topology.middle.weight)

    assert set(pairs(weight)) == dense_pairs(FIRST, MIDDLE)
    assert len(pairs(weight)) == 4 * 3
    assert px.inspect.num_connections(net, state) == N_CONNECTIONS
    assert px.inspect.num_units(net, state) == N_UNITS
    assert px.inspect.unit_field(net, state, px.ACTIVATION).shape == (N_UNITS,)


def test_a_pruned_connection_is_left_out() -> None:
    net = toy.one_layer(
        n_in=N_IN,
        init=px.init.array(W1[:3]),
        prune=px.policies.Prune(conn=policies.Negative()),
    )
    static, state = net.build(KEY)
    only = net.topology.only
    before = px.inspect.connections(net, (static, state), only)
    kept = [
        p for p, w in zip(pairs(before), before.field(px.WEIGHT), strict=True) if w >= 0
    ]

    state = stepped(net, static, state)
    after = px.inspect.connections(net, (static, state), only)

    assert 0 < len(kept) < len(pairs(before))
    assert pairs(after) == kept  # the others keep their order
    assert (after.field(px.WEIGHT) >= 0).all()
    assert px.inspect.num_connections(net, state) == len(kept)


def test_a_connection_field_the_network_adds_is_read_at_its_default() -> None:
    net = three_layers(extra_conn_fields=(BORN,))
    given = net.build(KEY)

    born = px.inspect.connections(net, given, net.topology.head).field(BORN)

    np.testing.assert_array_equal(born, np.full(3 * 2 + 2, -1))


# --------------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------------- #
def test_unit_ids_of_a_layer_are_the_units_it_creates_without_its_constant_unit() -> (
    None
):
    n = plain()

    np.testing.assert_array_equal(px.inspect.unit_ids(n.net, n.layers.first), FIRST)
    np.testing.assert_array_equal(px.inspect.unit_ids(n.net, n.layers.middle), MIDDLE)
    np.testing.assert_array_equal(px.inspect.unit_ids(n.net, n.layers.head), HEAD)
    # The two primitives a `Dense` creates units with give exactly their own.
    np.testing.assert_array_equal(
        px.inspect.unit_ids(n.net, n.layers.middle.units), MIDDLE
    )
    one = px.inspect.unit_ids(n.net, n.layers.middle.one)
    assert one.shape == ()
    assert int(one) == MIDDLE_ONE


def test_a_unit_field_is_every_unit_in_order_or_the_units_of_one_layer() -> None:
    # Built here and not shared: a step consumes the state it is given.
    net = three_layers()
    static, state = net.build(KEY)
    layers = net.topology
    bias = px.inspect.connections(net, (static, state), layers.first.bias_weight)
    b1 = bias.field(px.WEIGHT)
    state = stepped(net, static, state)

    every = px.inspect.unit_field(net, (static, state), px.ACTIVATION)
    middle = px.inspect.unit_field(net, state, px.ACTIVATION, layers.middle)

    assert every.shape == (N_UNITS,)
    np.testing.assert_array_equal(every[INPUT], X)
    # The constant units read by the biases hold 1.
    np.testing.assert_array_equal(every[[FIRST_ONE, MIDDLE_ONE, HEAD_ONE]], 1.0)
    # A `Dense` gives its own units, not its constant unit.
    np.testing.assert_array_equal(middle, every[MIDDLE])
    expected = W2 @ (W1 @ np.asarray(X) + b1) + B2
    np.testing.assert_allclose(middle, expected, rtol=1e-5, atol=1e-6)


def test_units_made_with_several_axes_are_read_in_the_shape_of_their_handle() -> None:
    net = grid()
    static, state = net.build(KEY)
    state = stepped(net, static, state)
    made = net.topology.grid

    unit_ids = px.inspect.unit_ids(net, made)
    activation = px.inspect.unit_field(net, state, px.ACTIVATION, made)

    assert unit_ids.shape == activation.shape == (2, 3)
    np.testing.assert_array_equal(unit_ids, ids(N_IN, 6).reshape(2, 3))
    # Row-major, as the ids are: each unit's own value is at its place.
    every = px.inspect.unit_field(net, state, px.ACTIVATION)
    assert len(set(every[N_IN : N_IN + 6].tolist())) == 6
    np.testing.assert_array_equal(activation, every[N_IN : N_IN + 6].reshape(2, 3))


# --------------------------------------------------------------------------- #
# A network that grows connections between any units
# --------------------------------------------------------------------------- #
@functools.cache
def grows_anywhere() -> SimpleNamespace:
    net = three_layers(bias=False, grow=px.policies.Grow(conn=policies.Anywhere()))
    static, state = net.build(KEY)
    return SimpleNamespace(net=net, state=state, given=(static, state))


def test_a_network_that_grows_between_any_units_is_read_whole_and_by_its_units() -> (
    None
):
    # Its connections are not kept layer by layer, so a layer's own cannot be read
    # (see REFUSED). Everything else can.
    n = grows_anywhere()
    middle = n.net.topology.middle
    first, mid, head = ids(5, 4), ids(9, 3), ids(12, 2)

    every = px.inspect.connections(n.net, n.given)
    assert set(pairs(every)) == (
        dense_pairs(INPUT, first) | dense_pairs(first, mid) | dense_pairs(mid, head)
    )
    assert px.inspect.num_connections(n.net, n.state) == 5 * 4 + 4 * 3 + 3 * 2
    assert px.inspect.num_units(n.net, n.state) == 14
    np.testing.assert_array_equal(px.inspect.unit_ids(n.net, middle), mid)
    np.testing.assert_array_equal(px.inspect.sources(n.net, middle), first)
    np.testing.assert_array_equal(px.inspect.destinations(n.net, middle), mid)
    assert px.inspect.unit_field(n.net, n.state, px.ACTIVATION, middle).shape == (3,)


# --------------------------------------------------------------------------- #
# Sharding
# --------------------------------------------------------------------------- #
SHARDS = px.ShardSpec(axis_name="shards", num_shards=2)


class Sharded(pxl.Module):
    def setup(self) -> None:
        self.fc = Dense(3)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        return self.fc(x)


class Unsharded(px.Network[None]):
    topology = Sharded()
    input_shape = (4,)
    forward = px.policies.Forward(conn=policies.WeightedSum(), unit=policies.Sum())


class ShardedNet(Unsharded):
    config = px.Config(sharding=SHARDS)


@functools.cache
def sharded_after_the_build() -> tuple[Any, Any]:
    """`Unsharded` built, with sharding then written into what the build returned."""
    static, state = Unsharded.build(KEY)
    return dataclasses.replace(static, sharding=SHARDS), state


def test_a_network_built_without_a_topology_is_still_sharded() -> None:
    # Only a topology keeps each layer's connections at fixed positions, which is
    # what sharding does not keep (see REFUSED).
    class Legacy(px.Network[None]):
        forward = px.policies.Forward(conn=policies.WeightedSum(), unit=policies.Sum())

    static, state = px.NetworkBuilder.from_topology(
        Legacy,
        px.topology.sequential(px.topology.input_units(4), px.topology.dense(4, 4)),
        KEY,
        globals_=None,
        sharding=SHARDS,
    )

    assert static.sharding == SHARDS
    px.make_step(Legacy, static)
    px.distribute_state(static, state)
    # And a network with a topology and no sharding is distributed as it is.
    unsharded = Unsharded.build(KEY)
    assert px.distribute_state(*unsharded) is unsharded[1]


# --------------------------------------------------------------------------- #
# What is refused, and what the user is told
# --------------------------------------------------------------------------- #
def conns() -> Any:
    return px.inspect.connections(plain().net, plain().given)


def read(what: str, layer: Callable[[Any], Any]) -> Callable[[], Any]:
    """A reading of `plain()` by one function of `px.inspect`, of the layer given."""

    def declare() -> Any:
        n = plain()
        given = (n.given,) if what == "connections" else ()
        return getattr(px.inspect, what)(n.net, *given, layer(n.layers))

    return declare


NOT_PART = r"not part of the topology of Net"
NO_SHARDING = r"{} cannot be sharded\. It is built from a topology"

REFUSED: list[tuple[str, Callable[[], Any], str]] = [
    # Reading.
    (
        "a_layers_connections_from_a_bare_state",
        lambda: px.inspect.connections(plain().net, plain().state, plain().layers.head),
        r"bare NetworkState.*Driver.*\(static",
    ),
    (
        "a_layers_connections_in_a_network_that_grows_between_any_units",
        lambda: px.inspect.connections(
            grows_anywhere().net,
            grows_anywhere().given,
            grows_anywhere().net.topology.middle,
        ),
        r"grows connections between any units",
    ),
    (
        "a_unit_field_asked_of_connections",
        lambda: conns().field(px.ACTIVATION),
        r"'activation' is a unit field.*weight",
    ),
    (
        "a_connection_field_the_network_lacks",
        lambda: conns().field(BORN),
        r"'born' is not a connection field.*weight",
    ),
    (
        "a_unit_field_the_network_lacks",
        lambda: px.inspect.unit_field(plain().net, plain().state, SCORE),
        r"'score' is not a unit field.*activation",
    ),
    (
        "a_connection_field_asked_of_units",
        lambda: px.inspect.unit_field(plain().net, plain().state, px.WEIGHT),
        r"'weight' is not a unit field.*activation",
    ),
    (
        "unit_ids_of_a_layer_of_no_network",
        read("unit_ids", lambda _: Dense(2)),
        NOT_PART,
    ),
    (
        "connections_of_a_layer_of_no_network",
        read("connections", lambda _: Dense(2)),
        NOT_PART,
    ),
    ("sources_of_a_layer_of_no_network", read("sources", lambda _: Dense(2)), NOT_PART),
    (
        "sources_of_a_layer_that_creates_units",
        read("sources", lambda layers: layers.middle.units),
        r"CreateUnits at middle\.units creates no",
    ),
    (
        "connections_of_a_layer_that_creates_units",
        read("connections", lambda layers: layers.middle.units),
        r"at middle\.units creates no connections",
    ),
    (
        "unit_ids_of_a_layer_that_creates_connections",
        read("unit_ids", lambda layers: layers.middle.weight),
        r"at middle\.weight creates no units",
    ),
    # Sharding a network built from a topology: wherever the two meet.
    (
        "sharding_says_why_and_what_to_do",
        lambda: ShardedNet.build(KEY),
        r"^ShardedNet cannot be sharded\. .*each layer's connections at fixed "
        r"positions.*Build it without sharding",
    ),
    (
        "sharding_at_build",
        lambda: ShardedNet.build(KEY),
        NO_SHARDING.format("ShardedNet"),
    ),
    (
        "sharding_at_init",
        lambda: ShardedNet.init(KEY),
        NO_SHARDING.format("ShardedNet"),
    ),
    (
        "sharding_at_materialize",
        lambda: pxl.materialize(
            pxl.trace(ShardedNet.topology, {"x": (4,)}), ShardedNet, KEY, globals_=None
        ),
        NO_SHARDING.format("ShardedNet"),
    ),
    (
        "sharding_at_make_step",
        lambda: px.make_step(Unsharded, sharded_after_the_build()[0]),
        NO_SHARDING.format("Unsharded"),
    ),
    (
        "sharding_at_the_driver",
        lambda: px.Driver(Unsharded, *sharded_after_the_build()),
        NO_SHARDING.format("Unsharded"),
    ),
    (
        "sharding_at_distribute_state",
        lambda: px.distribute_state(*sharded_after_the_build()),
        NO_SHARDING.format("This network"),
    ),
]


@pytest.mark.parametrize(
    ("declare", "message"), [pytest.param(*row[1:], id=row[0]) for row in REFUSED]
)
def test_a_reading_or_a_sharding_that_is_refused_says_why(
    declare: Callable[[], Any], message: str
) -> None:
    with pytest.raises(BuildError, match=message):
        declare()
