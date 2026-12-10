"""Domain: what a topology creates, and the notation it is written in.

A topology is a module whose `__call__` takes handles and returns handles. The rule
every test here comes back to: a handle names units and holds no values. Rearranging
a handle (an index, `reshape`, `flatten`) creates nothing; a layer, a primitive or
arithmetic on handles creates units and connections, and the network that is built
computes what the same lines compute in numpy.

Everything here runs today, on the policies of `policies.py`. The specification of
what is not built yet (arithmetic and activations on handles, named inputs,
references) is in `not_built/test_topology.py`. Matrices are destinations by sources.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, ShapeError

from . import nets, policies, read, support, toy
from .nets import DENSE, KEY, LR, W34, X4

STEPS = 3
RNG = np.random.default_rng(0)


# --------------------------------------------------------------------------- #
# Building and reading a network
# --------------------------------------------------------------------------- #
def forward_only(**fields: Any) -> type[px.Network[None]]:
    """A network that only runs forward: nothing in it is trained."""
    forward = px.policies.Forward(conn=policies.WeightedSum(), unit=policies.Sum())
    return type("Net", (px.Network,), {"forward": forward, **fields})


def build(
    call: Callable[..., Any], shape: tuple[int, ...] = (4,), **layers: Any
) -> tuple[type[px.Network[None]], Any]:
    """Build the topology `call(module, x)`: the network and its (static, state)."""
    net = nets.network(support.topology(call, **layers), shape, learns=True)
    return net, net.build(KEY)


def outputs(net: Any, x: Any, target: Any = None) -> np.ndarray:
    """What the network as built computes for `x`, in the shape the topology returned.

    The networks here have a loss, so a step is given a target: zeros, unless told.
    """
    if target is None:
        target = np.zeros(net.build(KEY)[0].output_shape, np.float32)
    return nets.outputs(net, x, target)


def descend(expected: dict[str, Any], loss: Any, *args: Any) -> dict[str, Any]:
    """`STEPS` steps of gradient descent on `loss`, by `jax.grad`."""
    for _ in range(STEPS):
        grads = jax.grad(loss)(expected, *args)
        expected = {k: expected[k] - LR * grads[k] for k in expected}
    return expected


def triples(net: Any, given: Any, layer: Any) -> list[tuple[int, int, float]]:
    """The live connections of `layer` as sorted (source, destination, weight)."""
    held = px.inspect.connections(net, given, layer)
    weights = held.field(px.WEIGHT).tolist()
    return sorted(zip(held.src.tolist(), held.dst.tolist(), weights, strict=True))


def flat_ids(net: Any, layer: Any) -> list[int]:
    return px.inspect.unit_ids(net, layer).reshape(-1).tolist()


# --------------------------------------------------------------------------- #
# Handles: the same units, rearranged
# --------------------------------------------------------------------------- #
def test_indexing_and_reshaping_a_handle_rearrange_the_same_units() -> None:
    seen: dict[str, Any] = {}

    def call(m: Any, x: Any) -> Any:  # x: (2, 3)
        seen.update(
            grid=x.ids,
            new_axis=x[:, None, :],
            reshaped=x.reshape(3, 2),
            by_shape=x.reshape((3, 2)),
            flat=x.reshape(3, 2).flatten(),
            one=x[1, 2],
            row=list(x[0]),
        )
        return x[:, None, :].reshape(3, 2).flatten()

    net, given = build(call, (2, 3))
    grid = seen["grid"]

    assert grid.shape == (2, 3) and grid.dtype == np.int32
    assert seen["new_axis"].shape == (2, 1, 3)
    # Row-major, as numpy reshapes; a shape or its axes, either is taken.
    np.testing.assert_array_equal(seen["reshaped"].ids, grid.reshape(3, 2))
    np.testing.assert_array_equal(seen["by_shape"].ids, seen["reshaped"].ids)
    np.testing.assert_array_equal(seen["flat"].ids, grid.reshape(-1))
    # An integer for every axis gives a handle with no axes, not a bare id.
    assert isinstance(seen["one"], pxl.Units)
    assert seen["one"].shape == () and seen["one"].ids == grid[1, 2]
    # A handle with one axis is iterated unit by unit.
    assert [unit.shape for unit in seen["row"]] == [(), (), ()]
    assert [int(unit.ids) for unit in seen["row"]] == grid[0].tolist()
    # None of it created anything: the network is its six inputs.
    assert px.inspect.num_units(net, given) == 6
    assert px.inspect.num_connections(net, given) == 0


# --------------------------------------------------------------------------- #
# What a layer and a primitive create
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("bias", "units", "connections"),
    [
        pytest.param(False, 4 + 3, 3 * 4, id="without_a_bias"),
        # One unit that is always 1, and a connection from it to each unit.
        pytest.param(True, 4 + 3 + 1, 3 * 4 + 3, id="with_a_bias"),
    ],
)
def test_a_dense_layer_creates_its_units_and_a_connection_from_every_input(
    bias: bool, units: int, connections: int
) -> None:
    net, given = build(lambda m, x: m.fc(x), fc=pxl.Dense(3, bias=bias))

    assert px.inspect.num_units(net, given) == units
    assert px.inspect.num_connections(net, given) == connections


W1 = RNG.normal(size=(4, 3)).astype(np.float32)
B1 = RNG.normal(size=(4,)).astype(np.float32)
W2 = RNG.normal(size=(2, 4)).astype(np.float32)
B2 = RNG.normal(size=(2,)).astype(np.float32)
W_ROWS = RNG.normal(size=(5, 3, 4)).astype(np.float32)
W_IMAGE = RNG.normal(size=(2, 5, 4 * 4 * 3)).astype(np.float32)


def two_layers() -> pxl.Module:
    return support.topology(
        lambda m, x: m.out(m.hidden(x)),
        hidden=pxl.Dense(4, init=px.init.array(W1), bias_init=px.init.array(B1)),
        out=pxl.Dense(2, init=px.init.array(W2), bias_init=px.init.array(B2)),
    )


def rows_of_their_own() -> pxl.Module:
    fc = pxl.Dense(3, bias=False, init=px.init.array(W_ROWS))
    return support.topology(lambda m, x: m.fc(x), fc=fc)


def image_read_twice() -> pxl.Module:
    fc = pxl.Dense(5, bias=False, init=px.init.array(W_IMAGE))
    return support.topology(lambda m, x: m.fc(x.reshape(1, 48)[[0, 0]]), fc=fc)


@pytest.mark.parametrize(
    ("topology", "shape", "numpy"),
    [
        pytest.param(
            two_layers,
            (3,),
            lambda x: W2 @ (W1 @ x + B1) + B2,
            id="two_layers_with_biases",
        ),
        # A dense layer acts on the last axis; every leading position has its own
        # weights.
        pytest.param(
            rows_of_their_own,
            (5, 4),
            lambda x: np.einsum("pji,pi->pj", W_ROWS, x),
            id="a_layer_over_leading_axes",
        ),
        pytest.param(
            image_read_twice,
            (4, 4, 3),
            lambda x: W_IMAGE @ x.reshape(-1),
            id="an_image_reshaped_and_indexed",
        ),
    ],
)
def test_a_network_computes_what_its_topology_says_in_the_shape_it_returned(
    topology: Callable[[], pxl.Module], shape: tuple[int, ...], numpy: Any
) -> None:
    x = np.random.default_rng(1).normal(size=shape).astype(np.float32)

    out = outputs(nets.network(topology(), shape, learns=True), x)

    support.close(out, numpy(x), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("create", "shape"),
    [
        pytest.param(lambda m, x: m.units(shape=()), (), id="a_single_unit"),
        pytest.param(lambda m, x: m.units(shape=(2, 5)), (2, 5), id="a_shape"),
        pytest.param(lambda m, x: m.units(x), (2, 3), id="like_a_handle"),
    ],
)
def test_create_units_makes_new_units_of_the_shape_asked_and_connects_nothing(
    create: Callable[..., Any], shape: tuple[int, ...]
) -> None:
    net, given = build(create, (2, 3), units=pxl.CreateUnits())

    made = px.inspect.unit_ids(net, net.topology.units)

    assert made.shape == shape
    assert np.unique(made).size == made.size
    assert np.intersect1d(made, np.arange(6)).size == 0  # none of them is an input
    assert px.inspect.num_units(net, given) == 6 + made.size
    assert px.inspect.num_connections(net, given) == 0


PLACED = np.arange(12, dtype=np.float32).reshape(3, 4) + 1.0
LISTED = (np.array([0, 1, 3, 3]), np.array([0, 0, 1, 0]))  # sources, destinations


@pytest.mark.parametrize(
    ("arrange", "weights", "expected"),
    [
        # Every pair of the shape the two handles broadcast to, (3, 4) here; a
        # connection takes the weight at its place in that shape.
        pytest.param(
            lambda x, y: (x[None, :], y[:, None]),
            PLACED,
            [(i, j, PLACED[j, i]) for j in range(3) for i in range(4)],
            id="handles_that_broadcast",
        ),
        # Handles indexed with integer arrays list the pairs one by one.
        pytest.param(
            lambda x, y: (x[LISTED[0]], y[LISTED[1]]),
            np.array([1.0, 2.0, 3.0, 4.0], np.float32),
            [(0, 0, 1.0), (1, 0, 2.0), (3, 1, 3.0), (3, 0, 4.0)],
            id="listed_pairs",
        ),
    ],
)
def test_create_connections_connects_exactly_the_pairs_its_two_handles_give(
    arrange: Callable[..., Any],
    weights: np.ndarray,
    expected: list[tuple[int, int, float]],
) -> None:
    seen: dict[str, Any] = {}

    def call(m: Any, x: Any) -> Any:
        y = m.units(shape=(3,))
        seen.update(x=x.ids, y=y.ids)
        m.wire(*arrange(x, y))
        return y

    net, given = build(
        call,
        units=pxl.CreateUnits(),
        wire=pxl.CreateConnections(init=px.init.array(weights)),
    )

    # `expected` is (index into x, index into y, weight).
    by_id = sorted((seen["x"][i], seen["y"][j], w) for i, j, w in expected)
    assert triples(net, given, net.topology.wire) == by_id


def test_two_calls_over_one_pair_make_two_connections_whose_values_add() -> None:
    def call(m: Any, x: Any) -> Any:
        y = m.units(x)
        m.first(x, y)
        m.second(x, y)
        return y

    net, given = build(
        call,
        (2,),
        units=pxl.CreateUnits(),
        first=pxl.CreateConnections(init=px.init.constant(0.25)),
        second=pxl.CreateConnections(init=px.init.constant(3.0)),
    )

    assert px.inspect.num_connections(net, given) == 4
    support.close(outputs(net, [1.0, -2.0]), 3.25 * np.array([1.0, -2.0]))


def test_a_constant_unit_holds_the_value_it_was_given_at_every_step() -> None:
    def call(m: Any, x: Any) -> Any:
        y = m.units(x)
        m.pass_on(x, y)
        m.offset(m.half(shape=(1,)), y)
        return y

    topology = support.topology(
        call,
        units=pxl.CreateUnits(),
        half=pxl.CreateUnits(constant=0.5),
        pass_on=pxl.CreateConnections(init=px.init.constant(1.0)),
        offset=pxl.CreateConnections(init=px.init.constant(4.0)),
    )
    net = forward_only(topology=topology, input_shape=(2,))
    static, state = net.build(KEY)
    step = px.make_step(net, static, outputs=True)
    half = net.topology.half

    def held() -> np.ndarray:
        return px.inspect.unit_field(net, (static, state), px.ACTIVATION, half)

    np.testing.assert_array_equal(held(), [0.5])
    for x in ([1.0, 2.0], [-3.0, 0.0]):
        result = step(state, px.StepInputs(inputs=jnp.asarray(x), targets=None))
        state = result.state
        support.close(result.outputs, np.array(x, np.float32) + 4.0 * 0.5)
        np.testing.assert_array_equal(held(), [0.5])


def test_a_capacity_gives_a_layer_room_and_changes_nothing_it_computes() -> None:
    x = RNG.normal(size=5).astype(np.float32)
    plain = nets.network(toy.three_layers(bias=True, drawn=True), (5,), learns=True)
    roomy = nets.network(
        toy.three_layers(middle={"capacity": 20}, bias=True, drawn=True),
        (5,),
        learns=True,
    )

    # The room is for connections grown later: it creates none.
    weights = px.inspect.connections(roomy, roomy.build(KEY), roomy.topology.middle)
    assert weights.src.size == 3 * 4 + 3
    support.close(outputs(roomy, x), outputs(plain, x))


# --------------------------------------------------------------------------- #
# The weights a build draws
# --------------------------------------------------------------------------- #
def drawn(names: str, seed: int) -> dict[str, np.ndarray]:
    """The weights of a chain of layers, one for each letter, each drawn at random."""
    layers = {
        name: pxl.Dense(3, bias=False, init=px.init.normal(1.0)) for name in names
    }

    net = nets.network(nets.chain(**layers), (3,), learns=True)
    built = net.build(jax.random.key(seed))
    before = [None, *names]
    return {
        name: read.layer(net, *built, name, after)["weight"]
        for name, after in zip(names, before, strict=False)
    }


def test_a_layers_weights_are_fixed_by_the_key_and_by_where_the_layer_is() -> None:
    first = drawn("ab", seed=1)

    np.testing.assert_array_equal(drawn("ab", seed=1)["a"], first["a"])
    assert not np.array_equal(drawn("ab", seed=2)["a"], first["a"])
    # Two layers do not draw the same weights from one key.
    assert not np.array_equal(first["a"], first["b"])
    # A layer's key comes from its path, not from its place among the layers:
    # adding a layer before it changes none of its weights.
    np.testing.assert_array_equal(drawn("b", seed=1)["b"], first["b"])


def test_an_initializer_is_handed_fans_counted_over_the_whole_network() -> None:
    """Dense(3) on four inputs, and three more connections into the same units.

    Unit y0 is fed by 4 connections of the layer and 2 of `more`, y1 by 4 and 1, y2
    by 4. Each also has a bias, which no fan-in counts. The unit that is always 1
    feeds 3 units.
    """
    seen: dict[str, px.init.Fans] = {}

    def recording(name: str) -> Any:
        def initializer(key: Any, fans: px.init.Fans) -> np.ndarray:
            seen[name] = fans
            return np.zeros(fans.shape, np.float32)

        return initializer

    def call(m: Any, x: Any) -> Any:  # x: (6,)
        y = m.fc(x[:4])
        m.more(x[4:][np.array([0, 1, 1])], y[np.array([0, 0, 1])])
        return y

    build(
        call,
        (6,),
        fc=pxl.Dense(3, init=recording("weight"), bias_init=recording("bias")),
        more=pxl.CreateConnections(init=recording("more")),
    )

    np.testing.assert_array_equal(
        seen["weight"].fan_in, [[6, 6, 6, 6], [5, 5, 5, 5], [4, 4, 4, 4]]
    )
    np.testing.assert_array_equal(seen["weight"].fan_out, np.full((3, 4), 3))
    np.testing.assert_array_equal(seen["more"].fan_in, [6, 6, 5])
    np.testing.assert_array_equal(seen["more"].fan_out, [1, 2, 2])
    np.testing.assert_array_equal(seen["bias"].fan_in, [6, 5, 4])
    np.testing.assert_array_equal(seen["bias"].fan_out, [3, 3, 3])
    assert [seen[n].shape for n in ("weight", "more", "bias")] == [(3, 4), (3,), (3,)]


# --------------------------------------------------------------------------- #
# Skip: a sum written into units that exist
# --------------------------------------------------------------------------- #
TARGET = np.array([0.5, -1.0, 2.0], np.float32)
WB = np.array([[0.5, -1.0, 2.0], [1.5, 0.25, -0.75], [0.0, 1.0, 0.5]], np.float32)


class Residual(pxl.Module):
    """h = first(x); out = second(h) + weight * h, the skip sending h into `second`."""

    def __init__(self, sent: Any = slice(None), **skip: Any) -> None:
        self.sent = sent  # the units of h the skip sends: all of them, unless told
        self.given = skip

    def setup(self) -> None:
        self.first = pxl.Dense(3, bias=False, init=px.init.array(W34))
        self.second = pxl.Dense(3, bias=False, init=px.init.array(WB))
        self.skip = pxl.Skip(**self.given)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        h = self.first(x)
        return self.skip(h[self.sent], self.second(h))


def residual(p: dict[str, Any], weight: float) -> Any:
    h = p["first"] @ X4
    return p["second"] @ h + weight * h


def residual_loss(p: dict[str, Any], weight: float) -> Any:
    return 0.5 * jnp.sum((residual(p, weight) - TARGET) ** 2)


def residual_weights(net: Any, static: Any, state: Any) -> dict[str, np.ndarray]:
    return {
        "first": read.layer(net, static, state, "first")["weight"],
        "second": read.layer(net, static, state, "second", "first")["weight"],
    }


@pytest.mark.parametrize(
    ("sent", "weight"),
    [
        pytest.param([0, 1, 2], 1.0, id="unit_for_unit"),
        pytest.param([0, 1, 2], 0.25, id="unit_for_unit_at_a_weight_of_its_own"),
        # A source that broadcasts: as many connections as the units it is sent to.
        pytest.param([0, 0, 0], 1.0, id="one_unit_to_every_unit"),
    ],
)
def test_a_skip_creates_no_units_and_one_connection_that_is_never_trained(
    sent: list[int], weight: float
) -> None:
    class Plain(Residual):
        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.second(self.first(x))

    one_unit = slice(0, 1) if sent == [0, 0, 0] else slice(None)
    net = nets.network(Residual(one_unit, weight=weight), (4,), learns=True)
    without = nets.network(Plain(), (4,), learns=True)
    run = nets.Run(net)
    skip, h, y = net.topology.skip, net.topology.first, net.topology.second

    assert px.inspect.num_units(net, run.state) == px.inspect.num_units(
        without, without.build(KEY)
    )
    # One connection into each unit of `second`, at the weight the skip was given.
    sources = np.asarray(flat_ids(net, h))[sent].tolist()
    created = triples(net, run.built, skip)
    assert created == sorted(zip(sources, flat_ids(net, y), [weight] * 3, strict=True))

    run.step(X4, TARGET, STEPS)

    assert triples(net, run.built, skip) == created
    # The network's optimizer is set and does train the layers that take it.
    assert not np.allclose(residual_weights(net, *run.built)["second"], WB)


@pytest.mark.parametrize(
    ("given", "batch"),
    [
        pytest.param({}, None, id="on_rows"),
        pytest.param({}, 2, id="on_rows_in_a_batch"),
        pytest.param({"hint": DENSE}, None, id="as_a_tensor_product"),
        pytest.param({"hint": DENSE}, 2, id="as_a_tensor_product_in_a_batch"),
        pytest.param({"weight": -0.5}, None, id="with_a_weight_of_its_own"),
    ],
)
def test_a_skip_computes_its_layer_plus_its_source_and_trains_as_jax_grad_says(
    given: dict[str, Any], batch: int | None
) -> None:
    weight = given.get("weight", 1.0)
    net = nets.network(Residual(**given), (4,), learns=True)
    before = {"first": jnp.asarray(W34), "second": jnp.asarray(WB)}
    expected = descend(before, residual_loss, weight)

    out = outputs(net, X4, TARGET)
    run = nets.Run(net, batch=batch).step(X4, TARGET, STEPS)

    support.close(out, residual(before, weight), rtol=1e-4, atol=1e-5)
    got = residual_weights(net, *run.built)
    for name, value in expected.items():
        # The gradient of the first layer arrives by both paths.
        assert not np.allclose(np.asarray(before[name]), np.asarray(value)), name
        np.testing.assert_allclose(
            got[name], np.asarray(value), rtol=2e-4, atol=1e-5, err_msg=name
        )


# --------------------------------------------------------------------------- #
# Add: new units that sum their operands
# --------------------------------------------------------------------------- #
ROWS, D_IN, WIDTH = 2, 3, 4
X2 = RNG.normal(size=(ROWS, D_IN)).astype(np.float32)
TARGET2 = RNG.normal(size=(ROWS, WIDTH)).astype(np.float32)
W_A = RNG.normal(size=(ROWS, WIDTH, D_IN)).astype(np.float32)
W_B = RNG.normal(size=(WIDTH, D_IN)).astype(np.float32)


class Sum(pxl.Module):
    """`a` is (2, 4) and `b` is (4,): the sum broadcasts `b` over the rows."""

    def __init__(self, **add: Any) -> None:
        self.given = add

    def setup(self) -> None:
        self.a = pxl.Dense(WIDTH, bias=False, init=px.init.array(W_A))
        self.b = pxl.Dense(WIDTH, bias=False, init=px.init.array(W_B))
        self.add = pxl.Add(**self.given)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        return self.add(self.a(x), self.b(x[0]))


def summed(p: dict[str, Any], weights: tuple[float, float], rectified: bool) -> Any:
    a = jnp.einsum("roi,ri->ro", p["a"], X2)
    b = p["b"] @ X2[0]
    out = weights[0] * a + weights[1] * b
    return jnp.maximum(out, 0.0) if rectified else out


def summed_loss(p: dict[str, Any], *how: Any) -> Any:
    return 0.5 * jnp.sum((summed(p, *how) - TARGET2) ** 2)


def summed_weights(net: Any, static: Any, state: Any) -> dict[str, np.ndarray]:
    """`a` as (rows, out, in) and `b` as (out, in), out of the matrices of `toy`."""
    a = read.layer(net, static, state, "a")["weight"]  # (2 * 4, 2 * 3)
    b = read.layer(net, static, state, "b")["weight"]  # (4, 2 * 3): it reads row 0
    rows = [
        a[r * WIDTH : (r + 1) * WIDTH, r * D_IN : (r + 1) * D_IN] for r in range(ROWS)
    ]
    return {"a": np.stack(rows), "b": b[:, :D_IN]}


def test_add_creates_units_of_the_broadcast_shape_and_frozen_connections() -> None:
    net = nets.network(Sum(weights=(1.0, -1.0)), (ROWS, D_IN), learns=True)
    run = nets.Run(net)
    add, a, b = net.topology.add, net.topology.a, net.topology.b
    out = flat_ids(net, add)
    first, second = add.terms

    assert px.inspect.unit_ids(net, add).shape == (ROWS, WIDTH)
    # One connection for each new unit from each operand; `b` is read by both rows.
    ones = [1.0] * (ROWS * WIDTH)
    from_a = sorted(zip(flat_ids(net, a), out, ones, strict=True))
    from_b = sorted(zip(flat_ids(net, b) * ROWS, out, [-w for w in ones], strict=True))
    assert triples(net, run.built, first) == from_a
    assert triples(net, run.built, second) == from_b

    run.step(X2, TARGET2, STEPS)

    assert triples(net, run.built, first) == from_a
    assert triples(net, run.built, second) == from_b


@pytest.mark.parametrize("hint", [None, DENSE], ids=["on_rows", "as_a_tensor_product"])
@pytest.mark.parametrize(
    ("given", "how"),
    [
        pytest.param({}, ((1.0, 1.0), False), id="sum"),
        pytest.param({"weights": (1.0, -1.0)}, ((1.0, -1.0), False), id="difference"),
        pytest.param({"relu": True}, ((1.0, 1.0), True), id="relu_of_sum"),
        pytest.param(
            {"weights": (0.5, 2.0), "relu": True},
            ((0.5, 2.0), True),
            id="relu_of_weighted_sum",
        ),
    ],
)
def test_add_computes_the_weighted_sum_of_its_operands_and_trains_as_jax_grad_says(
    given: dict[str, Any], how: tuple[Any, ...], hint: px.Hint | None
) -> None:
    given = {k: v for k, v in given.items() if k != "relu"} | (
        policies.relu_units() if how[1] else {}
    )
    net = nets.network(Sum(hint=hint, **given), (ROWS, D_IN), learns=True)
    before = {"a": jnp.asarray(W_A), "b": jnp.asarray(W_B)}
    expected = descend(before, summed_loss, *how)

    out = outputs(net, X2, TARGET2)

    support.close(out, summed(before, *how), rtol=1e-4, atol=1e-5)
    for batch in (None, 2):
        run = nets.Run(net, batch=batch).step(X2, TARGET2, STEPS)
        got = summed_weights(net, *run.built)
        moved = False
        for name, value in expected.items():
            moved |= not np.allclose(np.asarray(before[name]), np.asarray(value))
            np.testing.assert_allclose(
                got[name], np.asarray(value), rtol=2e-4, atol=1e-5, err_msg=name
            )
        assert moved


# --------------------------------------------------------------------------- #
# What is refused, and what the user is told
# --------------------------------------------------------------------------- #
def units_and_wire(wire: Callable[..., Any], **given: Any) -> Any:
    """Inputs (4,), new units `y` (3,), and `m.wire(*wire(x, y))`."""

    def call(m: Any, x: Any) -> Any:
        y = m.units(shape=(3,))
        m.wire(*wire(x, y))
        return y

    return build(call, units=pxl.CreateUnits(), wire=pxl.CreateConnections(**given))


def after_a_build(use: Callable[..., Any], **layers: Any) -> Any:
    """Build a topology, keep its module and its input handle, then `use` them.

    `use(module, old_x)` is called once the build has returned, or, when it takes a
    third argument, as the `__call__(module, x)` of a second build.
    """
    kept: dict[str, Any] = {}

    def call(m: Any, x: Any) -> Any:
        kept.update(module=m, x=x)
        return x

    build(call, wire=pxl.CreateConnections())
    if use.__code__.co_argcount == 2:
        return use(kept["module"], kept["x"])
    return build(lambda m, x: use(m, x, kept["x"]), **layers)


def a_primitive_that_is_not_in_the_topology() -> None:
    stray = pxl.CreateUnits()
    build(lambda m, x: stray(shape=(3,)))


def one_module_in_two_places() -> None:
    class Inner(pxl.Module):
        def __call__(self, x: pxl.Units) -> pxl.Units:
            return x

    class Twice(pxl.Module):
        def setup(self) -> None:
            self.a = Inner()
            self.b = self.a

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.b(self.a(x))

    nets.network(Twice(), (3,), learns=True).build(KEY)


def call_that_names_no_input() -> None:
    class Starred(pxl.Module):
        def __call__(self, *handles: pxl.Units) -> pxl.Units:
            return handles[0]

    nets.network(Starred(), (3,), learns=True).build(KEY)


def a_module_traced_inside_its_own_call() -> None:
    class Nested(pxl.Module):
        def __call__(self, x: pxl.Units) -> pxl.Units:
            pxl.trace(self, {"x": (2,)})
            return x

    nets.network(Nested(), (2,), learns=True).build(KEY)


def sources_on_two_levels() -> None:
    """A block given a capacity whose sources `h[:2]` are fed and `h[2:]` are not."""

    def call(m: Any, x: Any) -> Any:
        h = m.hidden(shape=(4,))
        m.feed(x[None, :], h[:2, None])
        z = m.z(shape=(2,))
        m.out(h[None, :], z[:, None])
        return z

    build(
        call,
        hidden=pxl.CreateUnits(),
        feed=pxl.CreateConnections(),
        z=pxl.CreateUnits(),
        out=pxl.CreateConnections(capacity=16),
    )


def a_cycle() -> None:
    def call(m: Any, x: Any) -> Any:
        y = m.fc(x)
        m.back(y, y[::-1])
        return y

    build(call, fc=pxl.Dense(2, bias=False), back=pxl.CreateConnections())


def a_connection_into_a_constant() -> None:
    def call(m: Any, x: Any) -> Any:
        m.wrong(x, m.one(shape=(4,)))
        return x

    build(call, one=pxl.CreateUnits(constant=1.0), wrong=pxl.CreateConnections())


def an_initializer_that_returns_a_flat_array() -> None:
    def flat(key: Any, fans: px.init.Fans) -> np.ndarray:
        return np.zeros(int(np.prod(fans.shape)), np.float32)

    build(lambda m, x: m.fc(x), (3,), fc=pxl.Dense(2, bias=False, init=flat))


def an_image() -> Any:
    """A (4, 4, 3) input read whole by 2 groups of 5 units, as a driver."""
    return forward_only(topology=image_read_twice(), input_shape=(4, 4, 3)).init(KEY)


def given(inputs: tuple[int, ...], targets: tuple[int, ...] | None) -> px.StepInputs:
    return px.StepInputs(
        inputs=jnp.zeros(inputs),
        targets=None if targets is None else jnp.zeros(targets),
    )


REFUSED: list[tuple[str, Callable[[], Any], type[Exception], str | None]] = [
    # ---- A handle names units; it is not an array of values ----
    (
        "a_reshape_to_another_number_of_units",
        lambda: build(lambda m, x: x.reshape(4, 2), (2, 3)),
        ShapeError,
        "reshape",
    ),
    (
        "an_index_past_the_end",
        lambda: build(lambda m, x: x[5], (2, 3)),
        ShapeError,
        None,
    ),
    (
        "a_mask_as_an_index",
        lambda: build(lambda m, x: x[np.array([True, False])], (2, 3)),
        TypeError,
        None,
    ),
    (
        "a_handle_read_as_an_array",
        lambda: build(lambda m, x: np.asarray(x)),
        TypeError,
        "holds no values",
    ),
    (
        "an_id_of_a_handle_written",
        lambda: build(lambda m, x: x.ids.__setitem__(0, 9)),
        ValueError,
        "read-only",
    ),
    (
        "a_handle_with_no_axes_iterated",
        lambda: build(lambda m, x: list(x[0])),
        TypeError,
        None,
    ),
    # ---- Modules and what `__call__` takes and returns ----
    (
        "the_path_of_a_module_that_was_never_built",
        lambda: support.topology(lambda m, x: x).path,
        BuildError,
        "no path",
    ),
    ("one_module_in_two_places", one_module_in_two_places, BuildError, "declared at"),
    ("a_call_that_names_no_input", call_that_names_no_input, BuildError, "name each"),
    (
        "a_call_that_returns_ids",
        lambda: build(lambda m, x: x.ids),
        BuildError,
        "must return a handle",
    ),
    (
        "a_call_that_returns_a_handle_of_another_build",
        lambda: after_a_build(lambda m, x, old: old),
        BuildError,
        "another trace",
    ),
    (
        "a_module_traced_inside_its_own_call",
        a_module_traced_inside_its_own_call,
        BuildError,
        "already being traced",
    ),
    # ---- The primitives ----
    (
        "units_given_neither_a_handle_nor_a_shape",
        lambda: build(lambda m, x: m.units(), units=pxl.CreateUnits()),
        TypeError,
        "handle or with `shape=`",
    ),
    (
        "units_given_both_a_handle_and_a_shape",
        lambda: build(lambda m, x: m.units(x, shape=(2,)), units=pxl.CreateUnits()),
        TypeError,
        "not both",
    ),
    (
        "connections_between_handles_that_do_not_broadcast",
        lambda: units_and_wire(lambda x, y: (x, y)),
        ShapeError,
        "do not broadcast",
    ),
    (
        "the_same_pair_twice_in_one_call",
        lambda: units_and_wire(lambda x, y: (x[[0, 1, 0]], y[[0, 1, 0]])),
        ValueError,
        "more than once",
    ),
    (
        "a_primitive_called_a_second_time",
        lambda: build(lambda m, x: (m.wire(x, x), m.wire(x, x))[0], wire=pxl.Skip()),
        NotImplementedError,
        "second time",
    ),
    (
        "a_primitive_that_is_not_in_the_topology",
        a_primitive_that_is_not_in_the_topology,
        BuildError,
        "not part of a topology being traced",
    ),
    (
        "a_primitive_called_after_its_build_returned",
        lambda: after_a_build(lambda m, old: m.wire(old, old)),
        BuildError,
        "finished",
    ),
    (
        "a_connection_to_a_handle_of_another_build",
        lambda: after_a_build(
            lambda m, x, old: m.wire(x, old[:1]), wire=pxl.CreateConnections()
        ),
        BuildError,
        "different traces",
    ),
    (
        "a_connection_into_a_constant",
        a_connection_into_a_constant,
        BuildError,
        "block wrong connects .* is a constant",
    ),
    ("a_cycle", a_cycle, BuildError, "close a cycle, through back;"),
    # ---- Capacity: the room a block of connections is given ----
    (
        "a_capacity_below_what_the_block_creates",
        lambda: units_and_wire(lambda x, y: (x[None, :], y[:, None]), capacity=11),
        BuildError,
        r"wire creates 12 .* capacity=11",
    ),
    (
        "a_negative_capacity",
        lambda: pxl.CreateConnections(capacity=-1),
        BuildError,
        "cannot be negative",
    ),
    (
        "a_capacity_on_a_block_with_sources_on_two_levels",
        sources_on_two_levels,
        BuildError,
        r"out is given capacity=16.*2 levels",
    ),
    (
        "a_capacity_beside_growth_declared_on_the_network",
        lambda: nets.network(
            support.topology(
                lambda m, x: m.middle(x), middle=pxl.Dense(3, bias=False, capacity=20)
            ),
            (4,),
            learns=True,
            grow=px.policies.Grow(conn=policies.Anywhere()),
        ).build(KEY),
        BuildError,
        r"middle\.weight is given capacity=20",
    ),
    (
        "an_alignment_that_is_not_a_power_of_two",
        lambda: nets.network(
            toy.three_layers(bias=True, drawn=True),
            (5,),
            learns=True,
            config=px.Config(capacity_align=1000),
        ).build(KEY),
        BuildError,
        "capacity_align.*power of two",
    ),
    (
        "headroom_that_is_not_a_fraction",
        lambda: nets.network(
            toy.three_layers(bias=True, drawn=True),
            (5,),
            learns=True,
            config=px.Config(capacity_headroom=-0.5),
        ).build(KEY),
        BuildError,
        "capacity_headroom",
    ),
    # ---- An initializer that cannot fill its block ----
    (
        "an_initializer_written_without_its_call",
        lambda: build(
            lambda m, x: m.fc(x), fc=pxl.Dense(2, bias=False, init=px.init.zeros)
        ),
        BuildError,
        r"(?s)block fc/weight.*px\.init\.zeros\(\)",
    ),
    (
        "an_array_of_another_shape",
        lambda: build(
            lambda m, x: m.fc(x),
            (3,),
            fc=pxl.Dense(2, bias=False, init=px.init.array(np.zeros((3, 2)))),
        ),
        BuildError,
        r"block fc/weight: .*shape \(3, 2\)",
    ),
    (
        "an_initializer_that_returns_another_shape",
        an_initializer_that_returns_a_flat_array,
        BuildError,
        r"shape \(6,\), not weights of .* \(2, 3\)",
    ),
    # ---- Skip and Add ----
    (
        "a_skip_between_handles_that_do_not_broadcast",
        lambda: build(
            lambda m, x: m.skip(x, m.fc(x)), (3,), fc=pxl.Dense(4), skip=pxl.Skip()
        ),
        ShapeError,
        "do not broadcast",
    ),
    (
        "a_skip_into_something_that_is_not_a_handle",
        lambda: build(lambda m, x: m.skip(x, 1), skip=pxl.Skip()),
        TypeError,
        "Skip",
    ),
    (
        "an_add_of_operands_that_do_not_broadcast",
        lambda: build(lambda m, x: m.add(x[:3], x), add=pxl.Add()),
        ShapeError,
        r"Add.*\(3,\), \(4,\)",
    ),
    (
        "an_add_of_two_called_with_three",
        lambda: build(lambda m, x: m.add(x, x, x), add=pxl.Add()),
        BuildError,
        r"add sums 2 operands.*called with 3",
    ),
    (
        "an_add_of_something_that_is_not_a_handle",
        lambda: build(lambda m, x: m.add(x, 1.0), add=pxl.Add()),
        TypeError,
        "Add",
    ),
    (
        "an_add_given_one_weight",
        lambda: pxl.Add(weights=(1.0,)),
        ValueError,
        r"Add\(weights=\.\.\.\)",
    ),
    # ---- The network around a topology ----
    (
        "a_network_without_a_topology",
        lambda: forward_only().build(KEY),
        BuildError,
        "has no topology",
    ),
    (
        "a_topology_without_an_input_shape",
        lambda: forward_only(topology=two_layers()).init(KEY),
        BuildError,
        "input_shape",
    ),
    (
        "an_input_shape_that_is_not_a_shape",
        lambda: build(lambda m, x: x, (2, -1)),
        ShapeError,
        "non-negative",
    ),
    (
        "an_input_of_another_shape_than_declared",
        lambda: an_image().step(given((48,), None)),
        ValueError,
        r"inputs must have the declared shape \(4, 4, 3\)",
    ),
    (
        "targets_of_another_shape_than_the_topology_returned",
        lambda: an_image().step(given((4, 4, 3), (10,))),
        ValueError,
        r"targets must have the declared shape \(2, 5\)",
    ),
    # Until named inputs are built (see `not_built/test_topology.py`), one handle in
    # and one out.
    (
        "a_topology_with_two_arguments_for_now",
        lambda: forward_only(
            topology=type("Two", (pxl.Module,), {"__call__": lambda self, a, b: a})(),
            input_shape=(3,),
        ).build(KEY),
        BuildError,
        "takes 2 arguments",
    ),
    (
        "a_topology_that_returns_two_handles_for_now",
        lambda: build(lambda m, x: (x, x)),
        NotImplementedError,
        "returns 2 handles",
    ),
]


@pytest.mark.parametrize(
    ("declare", "error", "message"),
    [pytest.param(*row[1:], id=row[0]) for row in REFUSED],
)
def test_a_topology_that_cannot_be_built_is_refused_with_its_reason(
    declare: Callable[[], Any], error: type[Exception], message: str | None
) -> None:
    with pytest.raises(error, match=message):
        declare()
