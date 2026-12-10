"""Reading state back out of a built network: `px.inspect`.

Expected values are worked out here from the raw state columns with numpy, or from the
order in which the topology creates units: inputs first, then each layer's units and,
for a `Dense` with a bias, its constant unit after them.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, Dense

KEY = jax.random.key(0)
N_IN = 5
BORN = px.ConnField[np.int32]("born", default=-1)
SCORE = px.UnitField[np.float32]("score", default=0.0)


class WeightedSum(px.policies.ForwardConnPolicy):
    def map(
        self,
        u: px.UnitView,
        dst: px.UnitIdx,
        src: px.UnitIdx,
        c: px.ConnView,
        cid: px.ConnIdx,
        g: None,
    ) -> jax.Array:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]


class Summed(px.policies.ForwardUnitPolicy):
    combine = px.monoid.sum_

    def apply(
        self, u: px.UnitView, i: px.UnitIdx, g: None, acc: jax.Array
    ) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


class Anywhere(px.policies.ScoreAddConnPolicy[None]):
    """The network's own growth: any two units, deeper only."""

    max_new_per_level = 1

    def score(
        self, u: px.UnitView, src: px.UnitIdx, dst: px.UnitIdx, g: None
    ) -> jax.Array:
        return jnp.where(u[px.LEVEL, dst] > u[px.LEVEL, src], 1.0, -jnp.inf)

    def init(
        self, u: px.UnitView, src: px.UnitIdx, dst: px.UnitIdx, g: None
    ) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))


def module(call: Callable[..., Any], **layers: Any) -> pxl.Module:
    class Topology(pxl.Module):
        def setup(self) -> None:
            for name, layer in layers.items():
                setattr(self, name, layer)

    Topology.__call__ = call  # type: ignore[method-assign]
    return Topology()


def three_layers(bias: bool = True, **middle: Any) -> pxl.Module:
    return module(
        lambda m, x: m.head(m.middle(m.first(x))),
        first=Dense(4, bias=bias, init=px.init.uniform(-1.0, 1.0)),
        middle=Dense(3, bias=bias, init=px.init.uniform(-1.0, 1.0), **middle),
        head=Dense(2, bias=bias, init=px.init.uniform(-1.0, 1.0)),
    )


def network(topology: pxl.Module, **attributes: Any) -> type[px.Network[None]]:
    fields = {
        "topology": topology,
        "input_shape": (N_IN,),
        "forward": px.policies.Forward(conn=WeightedSum(), unit=Summed()),
        "config": px.Config(capacity_align=64),
        **attributes,
    }
    return type("Net", (px.Network,), fields)


def layers_of(net: type[px.Network[None]]) -> Any:
    """The network's topology, set up: a module's layers exist once it is traced."""
    net.policy_table()
    return net.topology


def ids(start: int, count: int) -> np.ndarray:
    return np.arange(start, start + count)


# Unit ids of `three_layers()` with biases: the input, then each layer's units and
# its constant unit.
INPUT = ids(0, 5)
FIRST, FIRST_ONE = ids(5, 4), 9
MIDDLE, MIDDLE_ONE = ids(10, 3), 13
HEAD, HEAD_ONE = ids(14, 2), 16


def dense_pairs(src: np.ndarray, dst: np.ndarray) -> set[tuple[int, int]]:
    return {(int(s), int(d)) for s in src for d in dst}


def raw_live(state: px.NetworkState[None], column: str) -> dict[tuple[int, int], Any]:
    """Every live connection's value in a column, by its (source, destination)."""
    found = {}
    for bucket in state.conns:
        live = ~np.asarray(bucket["dead"])
        src = np.asarray(bucket["from_id"])[live]
        dst = np.asarray(bucket["to_id"])[live]
        values = np.asarray(bucket[column])[live]
        for s, d, v in zip(src.tolist(), dst.tolist(), values.tolist(), strict=True):
            found[(s, d)] = v
    return found


def pairs(conns: Any) -> list[tuple[int, int]]:
    return list(zip(conns.src.tolist(), conns.dst.tolist(), strict=True))


# --------------------------------------------------------------------------- #
# connections
# --------------------------------------------------------------------------- #
def test_whole_network_connections_are_every_live_connection() -> None:
    net = network(three_layers())
    static, state = net.build(KEY)

    conns = px.inspect.connections(net, (static, state))
    expected = raw_live(state, "weight")
    assert len(pairs(conns)) == len(expected)
    assert set(pairs(conns)) == set(expected)
    np.testing.assert_array_equal(
        conns.field(px.WEIGHT), [expected[p] for p in pairs(conns)]
    )
    np.testing.assert_array_equal(conns.field(px.FROM_ID), conns.src)
    np.testing.assert_array_equal(conns.field(px.TO_ID), conns.dst)


def test_a_bare_state_is_enough_for_the_whole_network() -> None:
    net = network(three_layers())
    static, state = net.build(KEY)

    bare = px.inspect.connections(net, state)
    paired = px.inspect.connections(net, (static, state))
    assert pairs(bare) == pairs(paired)


def test_a_driver_is_read_like_the_pair() -> None:
    net = network(three_layers())
    driver = net.init(KEY)

    by_driver = px.inspect.connections(net, driver, layers_of(net).middle)
    by_pair = px.inspect.connections(
        net, (driver.static, driver.state), layers_of(net).middle
    )
    assert pairs(by_driver) == pairs(by_pair)
    np.testing.assert_array_equal(by_driver.field(px.WEIGHT), by_pair.field(px.WEIGHT))


def test_each_layer_gives_its_own_connections() -> None:
    net = network(three_layers())
    static, state = net.build(KEY)
    topology = layers_of(net)
    weight = raw_live(state, "weight")

    expected = {
        "first": dense_pairs(INPUT, FIRST) | dense_pairs([FIRST_ONE], FIRST),
        "middle": dense_pairs(FIRST, MIDDLE) | dense_pairs([MIDDLE_ONE], MIDDLE),
        "head": dense_pairs(MIDDLE, HEAD) | dense_pairs([HEAD_ONE], HEAD),
    }
    for name, wanted in expected.items():
        conns = px.inspect.connections(net, (static, state), getattr(topology, name))
        assert len(pairs(conns)) == len(wanted)
        assert set(pairs(conns)) == wanted
        np.testing.assert_array_equal(
            conns.field(px.WEIGHT), [weight[p] for p in pairs(conns)]
        )


def test_a_layer_with_a_bias_gives_its_weights_then_its_bias() -> None:
    net = network(three_layers())
    static, state = net.build(KEY)
    middle = layers_of(net).middle

    whole = pairs(px.inspect.connections(net, (static, state), middle))
    weight = pairs(px.inspect.connections(net, (static, state), middle.weight))
    bias = pairs(px.inspect.connections(net, (static, state), middle.bias_weight))
    assert set(weight) == dense_pairs(FIRST, MIDDLE)
    assert set(bias) == dense_pairs([MIDDLE_ONE], MIDDLE)
    assert whole == weight + bias


def test_the_topology_itself_names_every_connection() -> None:
    net = network(three_layers())
    static, state = net.build(KEY)

    every = px.inspect.connections(net, (static, state), layers_of(net))
    assert set(pairs(every)) == set(raw_live(state, "weight"))


def test_spare_slots_of_a_layer_are_left_out() -> None:
    net = network(three_layers(capacity=20))
    static, state = net.build(KEY)
    assert static.layout is not None

    conns = px.inspect.connections(net, (static, state), layers_of(net).middle.weight)
    assert set(pairs(conns)) == dense_pairs(FIRST, MIDDLE)
    assert px.inspect.num_connections(net, state) == 4 * 5 + 4 + 3 * 4 + 3 + 2 * 3 + 2


def test_a_connection_marked_dead_is_left_out() -> None:
    net = network(three_layers())
    static, state = net.build(KEY)
    middle = layers_of(net).middle.weight
    before = pairs(px.inspect.connections(net, (static, state), middle))

    # Kill the first slot of the middle layer's run by hand. Its block is the
    # third written: first.weight, first.bias_weight, middle.weight.
    assert static.layout is not None
    run = static.layout.conn_runs[2][0]
    bucket = dict(state.conns[run.bucket])
    killed = (
        int(np.asarray(bucket["from_id"])[run.start]),
        int(np.asarray(bucket["to_id"])[run.start]),
    )
    bucket["dead"] = jnp.asarray(bucket["dead"]).at[run.start].set(True)
    conns = tuple(bucket if i == run.bucket else c for i, c in enumerate(state.conns))
    state = dataclasses.replace(state, conns=conns)

    after = pairs(px.inspect.connections(net, (static, state), middle))
    assert killed in before
    assert after == [p for p in before if p != killed]
    assert px.inspect.num_connections(net, state) == len(raw_live(state, "weight"))


def test_an_extra_connection_field_is_read() -> None:
    net = network(three_layers(), extra_conn_fields=(BORN,))
    static, state = net.build(KEY)

    born = px.inspect.connections(net, (static, state), layers_of(net).head).field(BORN)
    np.testing.assert_array_equal(born, np.full(3 * 2 + 2, -1))


# --------------------------------------------------------------------------- #
# units
# --------------------------------------------------------------------------- #
def test_unit_ids_of_a_layer_are_its_output_units_in_the_handles_shape() -> None:
    net = network(three_layers())
    topology = layers_of(net)

    np.testing.assert_array_equal(px.inspect.unit_ids(net, topology.first), FIRST)
    np.testing.assert_array_equal(px.inspect.unit_ids(net, topology.middle), MIDDLE)
    np.testing.assert_array_equal(px.inspect.unit_ids(net, topology.head), HEAD)


def test_a_primitive_gives_exactly_its_own_units() -> None:
    net = network(three_layers())
    middle = layers_of(net).middle

    np.testing.assert_array_equal(px.inspect.unit_ids(net, middle.units), MIDDLE)
    one = px.inspect.unit_ids(net, middle.one)
    assert one.shape == ()
    assert int(one) == MIDDLE_ONE


def test_unit_ids_keep_the_shape_of_a_handle_with_several_axes() -> None:
    grid = pxl.CreateUnits()
    net = network(
        module(
            lambda m, x: m.out(m.grid(shape=(2, 3))),
            grid=grid,
            out=Dense(1, bias=False),
        )
    )

    got = px.inspect.unit_ids(net, grid)
    assert got.shape == (2, 3)
    np.testing.assert_array_equal(got, ids(N_IN, 6).reshape(2, 3))


def test_unit_field_of_a_layer_has_the_shape_of_its_handle() -> None:
    grid = pxl.CreateUnits()
    net = network(
        module(
            lambda m, x: m.out(m.grid(shape=(2, 3))),
            grid=grid,
            out=Dense(1, bias=False),
        ),
        extra_unit_fields=(SCORE,),
    )
    static, state = net.build(KEY)
    score = np.arange(state.units["score"].shape[0], dtype=np.float32)
    state = dataclasses.replace(
        state, units={**state.units, "score": jnp.asarray(score)}
    )

    got = px.inspect.unit_field(net, state, SCORE, grid)
    assert got.shape == (2, 3)
    np.testing.assert_array_equal(got, score[N_IN : N_IN + 6].reshape(2, 3))


def test_unit_field_of_the_network_is_every_unit_in_order() -> None:
    net = network(three_layers())
    static, state = net.build(KEY)

    got = px.inspect.unit_field(net, (static, state), px.ACTIVATION)
    np.testing.assert_array_equal(got, np.asarray(state.units["activation"]))
    assert got.shape == (17,)
    # The constant units read by the biases hold 1.
    np.testing.assert_array_equal(got[[FIRST_ONE, MIDDLE_ONE, HEAD_ONE]], 1.0)


def test_unit_field_of_a_dense_leaves_out_its_constant_unit() -> None:
    net = network(three_layers())
    static, state = net.build(KEY)
    activation = np.asarray(state.units["activation"])

    got = px.inspect.unit_field(net, state, px.ACTIVATION, layers_of(net).middle)
    np.testing.assert_array_equal(got, activation[MIDDLE])


def test_free_unit_slots_are_not_units() -> None:
    net = network(three_layers(), config=px.Config(capacity_align=64, unit_capacity=40))
    static, state = net.build(KEY)
    assert np.asarray(state.units["activation"]).shape == (40,)

    assert px.inspect.num_units(net, state) == 17
    assert px.inspect.unit_field(net, state, px.ACTIVATION).shape == (17,)


def test_num_units_counts_every_unit_without_a_capacity() -> None:
    net = network(three_layers(bias=False))
    driver = net.init(KEY)

    assert px.inspect.num_units(net, driver) == N_IN + 4 + 3 + 2


# --------------------------------------------------------------------------- #
# sources and destinations
# --------------------------------------------------------------------------- #
def test_sources_and_destinations_of_a_layer() -> None:
    net = network(three_layers())
    middle = layers_of(net).middle

    np.testing.assert_array_equal(
        px.inspect.sources(net, middle), np.append(FIRST, MIDDLE_ONE)
    )
    np.testing.assert_array_equal(px.inspect.destinations(net, middle), MIDDLE)
    np.testing.assert_array_equal(px.inspect.sources(net, middle.weight), FIRST)
    np.testing.assert_array_equal(
        px.inspect.sources(net, middle.bias_weight), [MIDDLE_ONE]
    )


def test_sources_of_a_sparse_layer_are_the_units_it_reads() -> None:
    class Topology(pxl.Module):
        def setup(self) -> None:
            self.wire = pxl.CreateConnections()
            self.out = pxl.CreateUnits()

        def __call__(self, x: Any) -> Any:
            y = self.out(shape=(2,))
            self.wire(x[[3, 1]], y)
            return y

    net = network(Topology())
    np.testing.assert_array_equal(px.inspect.sources(net, layers_of(net).wire), [1, 3])
    np.testing.assert_array_equal(
        px.inspect.destinations(net, layers_of(net).wire), [N_IN, N_IN + 1]
    )


# --------------------------------------------------------------------------- #
# A network that grows connections between any units
# --------------------------------------------------------------------------- #
def test_without_a_layout_only_a_layers_connections_cannot_be_read() -> None:
    net = network(three_layers(bias=False), grow=px.policies.Grow(conn=Anywhere()))
    static, state = net.build(KEY)
    assert static.layout is None
    middle = layers_of(net).middle

    with pytest.raises(BuildError, match=r"grows connections between any units"):
        px.inspect.connections(net, (static, state), middle)

    every = px.inspect.connections(net, (static, state))
    assert set(pairs(every)) == (
        dense_pairs(INPUT, ids(5, 4))
        | dense_pairs(ids(5, 4), ids(9, 3))
        | dense_pairs(ids(9, 3), ids(12, 2))
    )
    assert px.inspect.num_connections(net, state) == 5 * 4 + 4 * 3 + 3 * 2
    assert px.inspect.num_units(net, state) == 14
    np.testing.assert_array_equal(px.inspect.unit_ids(net, middle), ids(9, 3))
    np.testing.assert_array_equal(px.inspect.sources(net, middle), ids(5, 4))
    np.testing.assert_array_equal(px.inspect.destinations(net, middle), ids(9, 3))
    assert px.inspect.unit_field(net, state, px.ACTIVATION, middle).shape == (3,)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
def test_a_layers_connections_need_more_than_a_bare_state() -> None:
    net = network(three_layers())
    _, state = net.build(KEY)

    with pytest.raises(BuildError, match=r"bare NetworkState.*Driver.*\(static"):
        px.inspect.connections(net, state, layers_of(net).middle)


def test_a_unit_field_given_to_connections_is_refused() -> None:
    net = network(three_layers())
    conns = px.inspect.connections(net, net.build(KEY))

    with pytest.raises(BuildError, match=r"'activation' is a unit field.*weight"):
        conns.field(px.ACTIVATION)


def test_a_connection_field_the_network_lacks_is_refused() -> None:
    net = network(three_layers())
    conns = px.inspect.connections(net, net.build(KEY))

    with pytest.raises(BuildError, match=r"'born' is not a connection field.*weight"):
        conns.field(BORN)


def test_a_unit_field_the_network_lacks_is_refused() -> None:
    net = network(three_layers())
    _, state = net.build(KEY)

    with pytest.raises(BuildError, match=r"'score' is not a unit field.*activation"):
        px.inspect.unit_field(net, state, SCORE)
    with pytest.raises(BuildError, match=r"'weight' is not a unit field.*activation"):
        px.inspect.unit_field(net, state, px.WEIGHT)


def test_a_layer_of_another_network_is_refused() -> None:
    net = network(three_layers())
    stranger = Dense(2)

    with pytest.raises(BuildError, match=r"not part of the topology of Net"):
        px.inspect.unit_ids(net, stranger)
    with pytest.raises(BuildError, match=r"not part of the topology of Net"):
        px.inspect.connections(net, net.build(KEY), stranger)
    with pytest.raises(BuildError, match=r"not part of the topology of Net"):
        px.inspect.sources(net, stranger)


def test_a_layer_without_connections_or_units_is_refused() -> None:
    net = network(three_layers())
    middle = layers_of(net).middle

    with pytest.raises(BuildError, match=r"CreateUnits at middle\.units creates no"):
        px.inspect.sources(net, middle.units)
    with pytest.raises(BuildError, match=r"at middle\.units creates no connections"):
        px.inspect.connections(net, net.build(KEY), middle.units)
    with pytest.raises(BuildError, match=r"at middle\.weight creates no units"):
        px.inspect.unit_ids(net, middle.weight)
