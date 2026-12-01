"""`px.layers.Skip` and `px.layers.Add`: sums written with frozen connections.

Plan `plans/20261201T000257Z-residual-sum-and-max-pool.md` (workspace root), stage 1.
A skip is a block of connections of one fixed weight into units that exist, so those
units sum it with what else they receive: `conv(h) + h` with no extra units. `Add`
creates the units of a sum and a frozen block from each operand. The arithmetic is
checked against the same network as a pure function and `jax.grad` of it; hinted
`DENSE`, against the same layers on connection rows.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import Add, BuildError, Conv, Dense, ShapeError, Skip
from plastax.layers._growth import store_spans

from . import test_cnn as cnn
from . import test_shared_weights as sw

KEY = jax.random.key(0)
LR = 0.05
STEPS = 3
DENSE = px.Hint(format=px.Format.DENSE)
RNG = np.random.default_rng(0)


def network(
    topology: pxl.Module, shape: tuple[int, ...], **fields: Any
) -> type[px.Network[None]]:
    attributes = {
        "topology": topology,
        "input_shape": shape,
        "forward": px.policies.Forward(conn=sw.LinearForward(), unit=sw.WeightedSum()),
        "backward": px.policies.Backward(conn=sw.SendGrad(), unit=sw.KeepGrad()),
        "loss": sw.SquaredError(),
        "optimizer": px.optim.sgd(LR, sw.GRAD),
        "extra_unit_fields": (sw.GRAD, sw.SEED),
        "batch_reduction": px.policies.MeanFloatFirstRest(),
        **fields,
    }
    return type("Net", (px.Network,), attributes)


def stepped(
    net: Any, static: Any, state: Any, x: Any, target: Any, batch: int | None = None
) -> Any:
    step = px.make_step(net, static, batch_size=batch)
    if batch is not None:
        x, target = np.stack([x] * batch), np.stack([target] * batch)
    given = px.StepInputs(inputs=jnp.asarray(x), targets=jnp.asarray(target))
    for _ in range(STEPS):
        state = step(state, given).state
    return state


def outputs(net: Any, x: Any, target: Any) -> np.ndarray:
    """What the network as built computes for `x`.

    A step consumes the state it is given, so this builds its own; a build with
    one key gives the same weights every time.
    """
    static, state = net.build(KEY)
    result = px.make_step(net, static)(
        state, px.StepInputs(inputs=jnp.asarray(x), targets=jnp.asarray(target))
    )
    ids = np.asarray(static.output_ids)
    held = np.asarray(result.state.units["activation"])[ids]
    return held.reshape(static.output_shape)


def live(state: Any) -> int:
    return int(sum((~np.asarray(bucket["dead"])).sum() for bucket in state.conns))


def dense_weights(static: Any, state: Any, path: tuple[str, ...]) -> np.ndarray:
    """The weights of a block that is run as a tensor product."""
    (k,) = [k for k, block in enumerate(static.dense) if block.path == path]
    return np.asarray(state.dense[k]["weight"])


def descend(expected: dict[str, Any], loss: Any, *args: Any) -> dict[str, Any]:
    for _ in range(STEPS):
        grads = jax.grad(loss)(expected, *args)
        expected = {k: expected[k] - LR * grads[k] for k in expected}
    return expected


# --------------------------------------------------------------------------- #
# A skip into a convolution's units: conv2(h) + h
# --------------------------------------------------------------------------- #
GRID = (5, 5, 2)
FEATURES = 3
X = RNG.normal(size=GRID).astype(np.float32)
TARGET = RNG.normal(size=(5, 5, FEATURES)).astype(np.float32)
KERNELS = {
    ("conv1", "weight"): (3, 3, 2, FEATURES),
    ("conv1", "bias_weight"): (FEATURES,),
    ("conv2", "weight"): (3, 3, FEATURES, FEATURES),
    ("conv2", "bias_weight"): (FEATURES,),
}


class Residual(pxl.Module):
    def __init__(self, **skip: Any) -> None:
        self.given = skip

    def setup(self) -> None:
        self.conv1 = Conv(FEATURES, 3, padding="same")
        self.conv2 = Conv(FEATURES, 3, padding="same")
        self.skip = Skip(**self.given)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        h = self.conv1(x)
        y = self.conv2(h)
        return self.skip(h, y)


def kernels(net: Any, state: Any) -> dict[str, np.ndarray]:
    """Both kernels and both biases, read out of the store of shared weights."""
    record = pxl.trace(net.topology, {"x": GRID})
    spans = {record.blocks[k].path: span for k, span in store_spans(record).items()}
    store = np.asarray(state.shared["weight"])
    read = {}
    for path, shape in KERNELS.items():
        first, count = spans[path]
        read[".".join(path)] = store[first : first + count].reshape(shape)
    return read


def residual(p: dict[str, Any], x: Any, weight: float = 1.0) -> Any:
    def conv(h: Any, name: str) -> Any:
        out = jax.lax.conv_general_dilated(
            h[None],
            p[f"{name}.weight"],
            (1, 1),
            "SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )[0]
        return out + p[f"{name}.bias_weight"]

    h = conv(jnp.asarray(x), "conv1")
    return conv(h, "conv2") + weight * h


def residual_loss(p: dict[str, Any], x: Any, weight: float = 1.0) -> Any:
    return 0.5 * jnp.sum((residual(p, x, weight) - TARGET) ** 2)


@pytest.mark.parametrize("hint", [None, DENSE], ids=["rows", "dense"])
def test_a_skip_into_a_convolution_computes_conv_plus_its_input(hint: Any) -> None:
    net = network(Residual(hint=hint), GRID)
    static, state = net.build(KEY)
    p = {k: jnp.asarray(v) for k, v in kernels(net, state).items()}

    out = outputs(net, X, TARGET)

    assert out.shape == (5, 5, FEATURES)
    np.testing.assert_allclose(out, np.asarray(residual(p, X)), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize("hint", [None, DENSE], ids=["rows", "dense"])
def test_three_sgd_steps_through_a_skip_are_those_of_jax_grad(
    hint: Any, batch: int | None
) -> None:
    net = network(Residual(hint=hint), GRID)
    static, state = net.build(KEY)
    before = {k: jnp.asarray(v) for k, v in kernels(net, state).items()}
    expected = descend(before, residual_loss, X)

    state = stepped(net, static, state, X, TARGET, batch)

    got = kernels(net, state)
    for name, value in expected.items():
        # The gradient of the first convolution arrives by both paths.
        assert not np.allclose(np.asarray(before[name]), np.asarray(value)), name
        np.testing.assert_allclose(
            got[name], np.asarray(value), rtol=2e-4, atol=1e-5, err_msg=name
        )


def test_a_skips_weight_scales_what_it_sends() -> None:
    net = network(Residual(weight=-0.5), GRID)
    static, state = net.build(KEY)
    before = {k: jnp.asarray(v) for k, v in kernels(net, state).items()}
    expected = descend(before, residual_loss, X, -0.5)

    out = outputs(net, X, TARGET)
    state = stepped(net, static, state, X, TARGET)

    np.testing.assert_allclose(
        out, np.asarray(residual(before, X, -0.5)), rtol=1e-4, atol=1e-5
    )
    got = kernels(net, state)
    for name, value in expected.items():
        np.testing.assert_allclose(
            got[name], np.asarray(value), rtol=2e-4, atol=1e-5, err_msg=name
        )


# --------------------------------------------------------------------------- #
# What a skip creates, and that it is not trained
# --------------------------------------------------------------------------- #
def test_a_skip_creates_no_units_and_one_connection_per_destination_unit() -> None:
    with_skip = pxl.trace(Residual(), {"x": GRID})

    class Plain(Residual):
        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.conv2(self.conv1(x))

    without = pxl.trace(Plain(), {"x": GRID})
    assert with_skip.num_units == without.num_units
    assert len(with_skip.unit_blocks) == len(without.unit_blocks)

    (block,) = [b for b in with_skip.blocks if b.path == ("skip", "weight")]
    h = with_skip.unit_blocks[0]
    first = h.start + np.arange(5 * 5 * FEATURES)
    np.testing.assert_array_equal(block.src, first)
    np.testing.assert_array_equal(np.sort(block.dst), with_skip.outputs[0].reshape(-1))
    assert block.weight_shape is None  # every connection has its own weight
    assert (block.policies.update, block.policies.prune, block.policies.grow) == (
        None,
        None,
        None,
    )
    assert block.policies.forward is px.policies.INHERIT
    assert block.policies.backward is px.policies.INHERIT


@pytest.mark.parametrize("weight", [1.0, 0.25])
def test_a_skips_weights_are_not_trained(weight: float) -> None:
    net = network(Residual(weight=weight), GRID)
    static, state = net.build(KEY)
    skip = net.topology.skip

    before = px.inspect.connections(net, (static, state), skip)
    kernel = kernels(net, state)["conv2.weight"]
    state = stepped(net, static, state, X, TARGET)
    after = px.inspect.connections(net, (static, state), skip)

    assert before.src.size == 5 * 5 * FEATURES
    np.testing.assert_array_equal(np.sort(before.dst), np.unique(before.dst))
    np.testing.assert_array_equal(before.field(px.WEIGHT), np.float32(weight))
    np.testing.assert_array_equal(after.field(px.WEIGHT), np.float32(weight))
    # The network's optimizer is set and does train the layers that take it.
    assert not np.allclose(kernels(net, state)["conv2.weight"], kernel)


def test_a_dense_skips_weights_are_not_trained() -> None:
    net = network(Residual(weight=0.25, hint=DENSE), GRID)
    static, state = net.build(KEY)
    path = ("skip", "weight")

    np.testing.assert_array_equal(dense_weights(static, state, path), np.float32(0.25))
    state = stepped(net, static, state, X, TARGET)
    held = dense_weights(static, state, path)

    assert held.shape == (5, 5, FEATURES)
    np.testing.assert_array_equal(held, np.float32(0.25))


def test_a_skip_broadcasts_its_source() -> None:
    """One unit sent to every unit of a layer: as many connections as the layer."""

    class Net(pxl.Module):
        def setup(self) -> None:
            self.fc = Dense(4)
            self.skip = Skip()

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.skip(x[:1], self.fc(x))

    record = pxl.trace(Net(), {"x": (3,)})

    (block,) = [b for b in record.blocks if b.path == ("skip", "weight")]
    np.testing.assert_array_equal(block.src, np.zeros(4, np.int32))
    np.testing.assert_array_equal(block.dst, record.outputs[0])


def test_a_skip_between_handles_that_do_not_broadcast_is_refused() -> None:
    class Net(pxl.Module):
        def setup(self) -> None:
            self.fc = Dense(4)
            self.skip = Skip()

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.skip(x, self.fc(x))

    with pytest.raises(ShapeError, match="do not broadcast"):
        pxl.trace(Net(), {"x": (3,)})


# In the four tests below that give a wrong type, the layer's own TypeError names the
# layer ("a Skip layer is called with two handles"); in a test run the run's own
# argument check (jaxtyping) raises its TypeError first, which names the layer's
# class and method. Either names the layer, so the match is the class name.
def test_a_skip_takes_connection_policies_not_pairs() -> None:
    with pytest.raises(TypeError, match="Skip"):
        Skip(forward=px.policies.Forward(conn=sw.LinearForward()))  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="Skip"):
        Skip(weight="one")  # ty: ignore[invalid-argument-type]

    own = sw.LinearForward()
    record = pxl.trace(Residual(forward=own, backward=None), {"x": GRID})
    (block,) = [b for b in record.blocks if b.path == ("skip", "weight")]
    assert block.policies.forward is own
    assert block.policies.backward is None


# --------------------------------------------------------------------------- #
# Add: new units that sum their operands
# --------------------------------------------------------------------------- #
ROWS, D_IN, WIDTH = 2, 3, 4
X2 = RNG.normal(size=(ROWS, D_IN)).astype(np.float32)
TARGET2 = RNG.normal(size=(ROWS, WIDTH)).astype(np.float32)


class Sum(pxl.Module):
    """`a` is (2, 4) and `b` is (4,): the sum broadcasts `b` over the rows."""

    def __init__(self, **add: Any) -> None:
        self.given = add

    def setup(self) -> None:
        self.a = Dense(WIDTH)
        self.b = Dense(WIDTH)
        self.add = Add(**self.given)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        return self.add(self.a(x), self.b(x[0]))


def layer_weights(net: Any, static: Any, state: Any, name: str) -> dict[str, Any]:
    """A `Dense` layer's weights, `rows + (out, in)`, and biases, `rows + (out,)`."""
    layer = getattr(net.topology, name)
    held = px.inspect.connections(net, (static, state), layer)
    weights = held.field(px.WEIGHT)
    bias = held.src == held.src.max()  # the unit that is always 1 is made last
    order = np.lexsort((held.src[~bias], held.dst[~bias]))
    by_bias = np.argsort(held.dst[bias])
    lead = (ROWS,) if name == "a" else ()
    return {
        f"{name}.weight": weights[~bias][order].reshape(*lead, WIDTH, D_IN),
        f"{name}.bias": weights[bias][by_bias].reshape(*lead, WIDTH),
    }


def parameters(net: Any, static: Any, state: Any) -> dict[str, np.ndarray]:
    return {
        **layer_weights(net, static, state, "a"),
        **layer_weights(net, static, state, "b"),
    }


def summed(
    p: dict[str, Any],
    x: Any,
    weights: tuple[float, float] = (1.0, 1.0),
    relu: bool = False,
) -> Any:
    x = jnp.asarray(x)
    a = jnp.einsum("roi,ri->ro", p["a.weight"], x) + p["a.bias"]
    b = p["b.weight"] @ x[0] + p["b.bias"]
    out = weights[0] * a + weights[1] * b
    return jnp.maximum(out, 0.0) if relu else out


def summed_loss(p: dict[str, Any], x: Any, *how: Any) -> Any:
    return 0.5 * jnp.sum((summed(p, x, *how) - TARGET2) ** 2)


CASES = [
    pytest.param({}, ((1.0, 1.0), False), id="sum"),
    pytest.param({"weights": (1.0, -1.0)}, ((1.0, -1.0), False), id="difference"),
    pytest.param({**cnn.RELU}, ((1.0, 1.0), True), id="relu"),
    pytest.param(
        {"weights": (0.5, 2.0), **cnn.RELU}, ((0.5, 2.0), True), id="weighted-relu"
    ),
]
HINTS = pytest.mark.parametrize("hint", [None, DENSE], ids=["rows", "dense"])


def test_add_creates_units_of_the_broadcast_shape_and_a_block_per_operand() -> None:
    record = pxl.trace(Sum(), {"x": (ROWS, D_IN)})

    out = record.outputs[0]
    assert out.shape == (ROWS, WIDTH)
    assert record.unit_blocks[-1].path == ("add", "units")
    first, second = [b for b in record.blocks if b.path[:2] == ("add", "terms")]
    assert (first.path, second.path) == (("add", "terms", "0"), ("add", "terms", "1"))
    a = record.unit_blocks[0]
    b = record.unit_blocks[2]  # after `a`'s units and its unit that is always 1
    assert (a.path, b.path) == (("a", "units"), ("b", "units"))
    # One connection for each new unit from each operand; `b` is read by both rows.
    np.testing.assert_array_equal(first.src, a.start + np.arange(ROWS * WIDTH))
    np.testing.assert_array_equal(first.dst, out.reshape(-1))
    np.testing.assert_array_equal(second.src, b.start + np.tile(np.arange(WIDTH), ROWS))
    np.testing.assert_array_equal(second.dst, out.reshape(-1))
    for block in (first, second):
        assert block.weight_shape is None
        assert (block.policies.update, block.policies.prune, block.policies.grow) == (
            None,
            None,
            None,
        )


@HINTS
@pytest.mark.parametrize(("given", "how"), CASES)
def test_add_computes_the_weighted_sum_of_its_operands(
    given: dict[str, Any], how: tuple[Any, ...], hint: Any
) -> None:
    net = network(Sum(hint=hint, **given), (ROWS, D_IN))
    static, state = net.build(KEY)
    p = {k: jnp.asarray(v) for k, v in parameters(net, static, state).items()}

    out = outputs(net, X2, TARGET2)

    assert out.shape == (ROWS, WIDTH)
    np.testing.assert_allclose(
        out, np.asarray(summed(p, X2, *how)), rtol=1e-4, atol=1e-5
    )


@HINTS
@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize(("given", "how"), CASES)
def test_gradients_through_add_are_those_of_jax_grad(
    given: dict[str, Any], how: tuple[Any, ...], batch: int | None, hint: Any
) -> None:
    net = network(Sum(hint=hint, **given), (ROWS, D_IN))
    static, state = net.build(KEY)
    before = {k: jnp.asarray(v) for k, v in parameters(net, static, state).items()}
    expected = descend(before, summed_loss, X2, *how)

    state = stepped(net, static, state, X2, TARGET2, batch)

    got = parameters(net, static, state)
    moved = False
    for name, value in expected.items():
        moved = moved or not np.allclose(np.asarray(before[name]), np.asarray(value))
        np.testing.assert_allclose(
            got[name], np.asarray(value), rtol=2e-4, atol=1e-5, err_msg=name
        )
    assert moved


def test_adds_connections_are_not_trained() -> None:
    net = network(Sum(weights=(1.0, -1.0)), (ROWS, D_IN))
    static, state = net.build(KEY)
    first, second = net.topology.add.terms

    state = stepped(net, static, state, X2, TARGET2)

    for term, weight in ((first, 1.0), (second, -1.0)):
        held = px.inspect.connections(net, (static, state), term)
        assert held.src.size == ROWS * WIDTH
        np.testing.assert_array_equal(held.field(px.WEIGHT), np.float32(weight))


def test_add_of_three_operands() -> None:
    class Net(pxl.Module):
        def setup(self) -> None:
            self.add = Add(weights=(1.0, 2.0, -1.0))

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.add(x[0], x[1], x[2, :1])

    x = RNG.normal(size=(3, 4)).astype(np.float32)
    net = network(Net(), (3, 4))
    static, state = net.build(KEY)

    out = outputs(net, x, np.zeros(4, np.float32))

    np.testing.assert_allclose(out, x[0] + 2.0 * x[1] - x[2, :1], rtol=1e-5, atol=1e-6)
    paths = [b.path for b in pxl.trace(net.topology, {"x": (3, 4)}).blocks]
    assert paths == [
        ("add", "terms", "0"),
        ("add", "terms", "1"),
        ("add", "terms", "2"),
    ]


def test_add_of_operands_that_do_not_broadcast_is_refused() -> None:
    class Net(pxl.Module):
        def setup(self) -> None:
            self.add = Add()

        def __call__(self, a: pxl.Units, b: pxl.Units) -> pxl.Units:
            return self.add(a, b)

    with pytest.raises(ShapeError, match=r"Add.*\(3,\), \(4,\)"):
        pxl.trace(Net(), {"a": (3,), "b": (4,)})


def test_add_called_with_another_number_of_operands_is_refused() -> None:
    class Net(pxl.Module):
        def setup(self) -> None:
            self.add = Add()

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.add(x, x, x)

    with pytest.raises(BuildError, match=r"add sums 2 operands.*called with 3"):
        pxl.trace(Net(), {"x": (3,)})


def test_adds_weights_are_two_or_more_numbers() -> None:
    with pytest.raises(ValueError, match=r"Add\(weights=\.\.\.\)"):
        Add(weights=(1.0,))
    with pytest.raises(TypeError, match="Add"):
        Add(weights=1.0)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="Add"):
        Add(weights=(1.0, "one"))  # ty: ignore[invalid-argument-type]


def test_add_gives_its_unit_half_to_its_units_and_its_conn_half_to_each_block() -> None:
    conn, unit = sw.LinearForward(), cnn.ReluSum()
    record = pxl.trace(
        Sum(forward=px.policies.Forward(conn=conn, unit=unit)), {"x": (ROWS, D_IN)}
    )

    assert record.unit_blocks[-1].policies.forward is unit
    assert record.unit_blocks[-1].policies.backward is px.policies.INHERIT
    for block in record.blocks:
        if block.path[0] == "add":
            assert block.policies.forward is conn
            assert block.policies.backward is px.policies.INHERIT


# --------------------------------------------------------------------------- #
# Hinted DENSE: the same numbers as on rows, and no rows
# --------------------------------------------------------------------------- #
def test_a_dense_skip_is_the_skip_on_rows_and_has_no_rows() -> None:
    on_rows, hinted = network(Residual(), GRID), network(Residual(hint=DENSE), GRID)
    static_r, state_r = on_rows.build(KEY)
    static_d, state_d = hinted.build(KEY)

    assert live(state_r) - live(state_d) == 5 * 5 * FEATURES
    assert ("skip", "weight") in [block.path for block in static_d.dense]
    assert static_r.dense == ()
    np.testing.assert_allclose(
        outputs(hinted, X, TARGET),
        outputs(on_rows, X, TARGET),
        rtol=1e-4,
        atol=1e-6,
    )

    state_r = stepped(on_rows, static_r, state_r, X, TARGET)
    state_d = stepped(hinted, static_d, state_d, X, TARGET)
    rows, dense = kernels(on_rows, state_r), kernels(hinted, state_d)
    for name, value in rows.items():
        np.testing.assert_allclose(
            dense[name], value, rtol=1e-4, atol=1e-6, err_msg=name
        )


@pytest.mark.parametrize(("given", "how"), CASES)
def test_a_dense_add_is_the_add_on_rows_and_has_no_rows(
    given: dict[str, Any], how: tuple[Any, ...]
) -> None:
    shape = (ROWS, D_IN)
    on_rows = network(Sum(**given), shape)
    hinted = network(Sum(hint=DENSE, **given), shape)
    static_r, state_r = on_rows.build(KEY)
    static_d, state_d = hinted.build(KEY)

    assert live(state_r) - live(state_d) == 2 * ROWS * WIDTH
    assert [block.path for block in static_d.dense] == [
        ("add", "terms", "0"),
        ("add", "terms", "1"),
    ]
    np.testing.assert_allclose(
        outputs(hinted, X2, TARGET2),
        outputs(on_rows, X2, TARGET2),
        rtol=1e-4,
        atol=1e-6,
    )

    state_r = stepped(on_rows, static_r, state_r, X2, TARGET2)
    state_d = stepped(hinted, static_d, state_d, X2, TARGET2)
    rows = parameters(on_rows, static_r, state_r)
    dense = parameters(hinted, static_d, state_d)
    for name, value in rows.items():
        np.testing.assert_allclose(
            dense[name], value, rtol=1e-4, atol=1e-6, err_msg=name
        )
    weights = how[0]
    for k, weight in enumerate(weights):
        held = dense_weights(static_d, state_d, ("add", "terms", str(k)))
        assert held.shape == (ROWS, WIDTH)
        np.testing.assert_array_equal(held, np.float32(weight))


# --------------------------------------------------------------------------- #
# What is not a handle
# --------------------------------------------------------------------------- #
# See the note above `test_a_skip_takes_connection_policies_not_pairs`.
@pytest.mark.parametrize("ends", [("x", 1), (1, "x"), (None, None)])
def test_a_skip_called_with_something_that_is_not_a_handle_is_refused(
    ends: tuple[Any, Any],
) -> None:
    class Net(pxl.Module):
        def setup(self) -> None:
            self.skip = Skip()

        def __call__(self, x: pxl.Units) -> pxl.Units:
            src, dst = (x if end == "x" else end for end in ends)
            return self.skip(src, dst)

    with pytest.raises(TypeError, match="Skip"):
        pxl.trace(Net(), {"x": (3,)})


@pytest.mark.parametrize("other", [1.0, None, np.zeros(3)])
def test_add_called_with_something_that_is_not_a_handle_is_refused(other: Any) -> None:
    class Net(pxl.Module):
        def setup(self) -> None:
            self.add = Add()

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.add(x, other)

    with pytest.raises(TypeError, match="Add"):
        pxl.trace(Net(), {"x": (3,)})
