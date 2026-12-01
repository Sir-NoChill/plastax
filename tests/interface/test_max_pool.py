"""`px.layers.MaxPool`: on connection rows, and as one tensor operation.

Plan `plans/20261201T000257Z-residual-sum-and-max-pool.md` (workspace root), stage 2;
design document section 3.7. A pooling is new units that reduce with `max`
(`px.policies.MaxReduce`) and a block of frozen connections of weight 1 from each
window. No winner is stored: going back, a connection passes the gradient where its
source's activation equals its destination's (`px.policies.MaxPoolBackward`), so tied
inputs each receive the whole gradient. Hinted `DENSE` the layer has no rows and is
`jax.lax.reduce_window`, with the same rule going back.

The five cases of `tests/interface/test_pooling.py`, written against what exists. The
grid whose gradient is read is a layer of units that copy the input, since an input
unit keeps no gradient.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import (
    BuildError,
    Conv,
    CreateConnections,
    CreateUnits,
    Dense,
    MaxPool,
    ShapeError,
)
from plastax.layers._growth import store_spans

from . import test_cnn as cnn
from . import test_shared_weights as sw

KEY = jax.random.key(0)
LR = 0.05
STEPS = 3
DENSE = px.Hint(format=px.Format.DENSE)
# A pool is a tensor operation unless it is told a format; this one is rows.
ROWS = px.Hint(format=px.Format.COO)
HINTS = pytest.mark.parametrize("hint", [ROWS, DENSE], ids=["rows", "dense"])
GRAD = sw.GRAD


def network(
    topology: pxl.Module, shape: tuple[int, ...], **fields: Any
) -> type[px.Network[None]]:
    attributes = {
        "topology": topology,
        "input_shape": shape,
        "forward": px.policies.Forward(conn=sw.LinearForward(), unit=sw.WeightedSum()),
        "backward": px.policies.Backward(conn=sw.SendGrad(), unit=sw.KeepGrad()),
        "loss": sw.SquaredError(),
        "optimizer": px.optim.sgd(LR, GRAD),
        "extra_unit_fields": (GRAD, sw.SEED),
        "batch_reduction": px.policies.MeanFloatFirstRest(),
        **fields,
    }
    return type("Net", (px.Network,), attributes)


class Pooled(pxl.Module):
    """Units that copy the input, then the pool. The copies keep a gradient."""

    def __init__(self, *window: Any, **pool: Any) -> None:
        self.window = window or (2,)
        self.given = {"grad": GRAD, "hint": ROWS, **pool}

    def setup(self) -> None:
        self.cells = CreateUnits()
        self.copy = CreateConnections(
            init=px.init.constant(1.0),
            hint=self.given.get("hint"),
            update=None,
            prune=None,
            grow=None,
        )
        self.pool = MaxPool(*self.window, **self.given)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        cells = self.cells(x)
        self.copy(x, cells)
        return self.pool(cells)


def run(
    net: Any, x: np.ndarray, target: np.ndarray | None = None, batch: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """One step. Returns the outputs and the gradient at the copied grid."""
    static, state = net.build(KEY)
    target = np.zeros(static.output_shape, np.float32) if target is None else target
    x = np.asarray(x, np.float32)
    if batch is not None:
        x, target = np.stack([x] * batch), np.stack([target] * batch)
    result = px.make_step(net, static, batch_size=batch)(
        state, px.StepInputs(inputs=jnp.asarray(x), targets=jnp.asarray(target))
    )
    units = result.state.units
    record = pxl.trace(net.topology, {"x": static.input_shape})
    cells = record.unit_blocks[0]
    assert cells.path == ("cells",)
    first, size = cells.start, int(np.prod(cells.shape))
    # A batched step keeps the mean over its samples, which here are all the same.
    out = np.asarray(units["activation"])[np.asarray(static.output_ids)]
    grad = np.asarray(units[GRAD.name])[first : first + size]
    return out.reshape(static.output_shape), grad.reshape(cells.shape)


def live(state: Any) -> int:
    return int(sum((~np.asarray(bucket["dead"])).sum() for bucket in state.conns))


GRID = np.array(
    [[1, 5, 2, 0], [3, 4, 9, 1], [-1, -2, 6, 6], [-3, -4, 7, 8]], np.float32
)[..., None]


# --------------------------------------------------------------------------- #
# The five cases of the design's tests
# --------------------------------------------------------------------------- #
@HINTS
def test_forward_is_the_maximum_of_each_window(hint: Any) -> None:
    out, _ = run(network(Pooled(hint=hint), (4, 4, 1)), GRID)

    np.testing.assert_array_equal(out[..., 0], [[5.0, 9.0], [-1.0, 8.0]])


@HINTS
@pytest.mark.parametrize("batch", [None, 2])
def test_gradient_goes_to_the_input_that_won(hint: Any, batch: int | None) -> None:
    target = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)[..., None]
    out, grad = run(network(Pooled(hint=hint), (4, 4, 1)), GRID, target, batch)

    seed = np.array([[5.0, 9.0], [-1.0, 8.0]], np.float32) - target[..., 0]
    expected = np.zeros((4, 4), np.float32)
    expected[0, 1] = seed[0, 0]  # the 5
    expected[1, 2] = seed[0, 1]  # the 9
    expected[2, 0] = seed[1, 0]  # the -1
    expected[3, 3] = seed[1, 1]  # the 8
    np.testing.assert_allclose(grad[..., 0], expected)


@HINTS
@pytest.mark.parametrize("batch", [None, 2])
def test_tied_inputs_each_receive_the_full_gradient(
    hint: Any, batch: int | None
) -> None:
    grid = np.zeros((4, 4, 1), np.float32)
    grid[0, 0] = grid[1, 1] = 3.0  # two winners in the top-left window
    target = np.zeros((2, 2, 1), np.float32)
    target[0, 0] = 1.0
    out, grad = run(network(Pooled(hint=hint), (4, 4, 1)), grid, target, batch)

    grad = grad[..., 0]
    assert out[0, 0, 0] == 3.0
    assert grad[0, 0] == 2.0
    assert grad[1, 1] == 2.0
    assert grad[0, 1] == grad[1, 0] == 0.0
    # The other windows are all zeros with a seed of zero: four ties, nothing sent.
    np.testing.assert_array_equal(grad[2:], 0.0)


class Trained(pxl.Module):
    """A convolution, the pool, and a head: weights on both sides of the pool."""

    def __init__(self, hint: Any = ROWS, pool_hint: Any = None, **pool: Any) -> None:
        self.hint, self.given = hint, {"grad": GRAD, "hint": pool_hint or hint, **pool}

    def setup(self) -> None:
        self.conv = Conv(3, 3, padding="same", hint=self.hint, **cnn.RELU)
        self.pool = MaxPool(2, **self.given)
        self.head = Dense(2, hint=self.hint)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        return self.head(self.pool(self.conv(x)).flatten())


SHAPE = (6, 6, 2)
X = np.random.default_rng(0).normal(size=SHAPE).astype(np.float32)
TARGET = np.array([0.5, -1.0], np.float32)


def parameters(net: Any, static: Any, state: Any) -> dict[str, np.ndarray]:
    """Every trained weight of a network, by the path of its block.

    A block run as a tensor product keeps its weights as one array; a block on rows
    that shares them keeps them in the store; and a `Dense` layer on rows, which
    must be named `head`, is read connection by connection.
    """
    record = pxl.trace(net.topology, {"x": static.input_shape})
    spans = store_spans(record)
    dense = {block.path: k for k, block in enumerate(static.dense)}
    read: dict[str, np.ndarray] = {}
    for k, block in enumerate(record.blocks):
        name = ".".join(block.path)
        if block.policies.update is None:
            continue  # frozen: a pool or a skip
        if block.path in dense:
            read[name] = np.asarray(state.dense[dense[block.path]]["weight"])
        elif k in spans:
            first, count = spans[k]
            store = np.asarray(state.shared["weight"])
            read[name] = store[first : first + count].reshape(block.weight_shape)
    if "head.weight" not in read:
        head = px.inspect.connections(net, (static, state), net.topology.head)
        weights = head.field(px.WEIGHT)
        bias = head.src == head.src.max()  # the unit that is always 1 is made last
        out, first = int(head.dst.min()), int(head.src[~bias].min())
        shape = (int(head.dst.max()) - out + 1, int(head.src[~bias].max()) - first + 1)
        matrix = np.zeros(shape, np.float32)
        matrix[head.dst[~bias] - out, head.src[~bias] - first] = weights[~bias]
        read["head.weight"] = matrix
        read["head.bias_weight"] = weights[bias][np.argsort(head.dst[bias])]
    return read


def stepped(net: Any, x: Any, target: Any, batch: int | None = None) -> Any:
    static, state = net.build(KEY)
    step = px.make_step(net, static, batch_size=batch)
    if batch is not None:
        x, target = np.stack([x] * batch), np.stack([target] * batch)
    given = px.StepInputs(inputs=jnp.asarray(x), targets=jnp.asarray(target))
    for _ in range(STEPS):
        state = step(state, given).state
    return static, state


def test_pooling_connections_are_not_trained() -> None:
    net = network(Trained(), SHAPE)
    static, state = net.build(KEY)
    before = parameters(net, static, state)
    pool = net.topology.pool

    held = px.inspect.connections(net, (static, state), pool)
    assert held.src.size == 3 * 3 * 4 * 3  # a 2x2 window at 3x3 positions, 3 channels
    np.testing.assert_array_equal(held.field(px.WEIGHT), np.float32(1.0))

    static, state = stepped(net, X, TARGET)

    after = px.inspect.connections(net, (static, state), pool)
    np.testing.assert_array_equal(after.field(px.WEIGHT), np.float32(1.0))
    np.testing.assert_array_equal(np.sort(after.src), np.sort(held.src))
    # The network's optimizer is set, and trains the layers on both sides.
    got = parameters(net, static, state)
    for name in ("conv.weight", "head.weight"):
        assert not np.allclose(got[name], before[name]), name


def test_a_dense_pools_weights_are_not_trained() -> None:
    net = network(Trained(DENSE), SHAPE)
    static, state = stepped(net, X, TARGET)

    (k,) = [k for k, b in enumerate(static.dense) if b.path == ("pool", "weight")]
    assert set(state.dense[k]) == {"weight"}
    np.testing.assert_array_equal(np.asarray(state.dense[k]["weight"]), 1.0)


@HINTS
def test_pooling_over_channels_keeps_them_apart(hint: Any) -> None:
    x = np.zeros((2, 2, 2), np.float32)
    x[..., 0] = [[1, 2], [3, 4]]
    x[..., 1] = [[-1, -5], [-2, -3]]
    target = np.zeros((1, 1, 2), np.float32)
    out, grad = run(network(Pooled(hint=hint), (2, 2, 2)), x, target)

    np.testing.assert_array_equal(out, [[[4.0, -1.0]]])
    expected = np.zeros((2, 2, 2), np.float32)
    expected[1, 1, 0], expected[0, 0, 1] = 4.0, -1.0
    np.testing.assert_array_equal(grad, expected)


# --------------------------------------------------------------------------- #
# Against jax.lax.reduce_window
# --------------------------------------------------------------------------- #
def lax_pool(x: Any, window: Any, stride: Any, padding: Any) -> Any:
    """Max over windows of a grid with channels last, padded with -inf."""
    axes = x.ndim - 1
    each = (window,) * axes if isinstance(window, int) else tuple(window)
    step = each if stride is None else stride
    step = (step,) * axes if isinstance(step, int) else tuple(step)
    pads = padding.upper() if isinstance(padding, str) else (*padding, (0, 0))
    return jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (*each, 1), (*step, 1), pads)


# (input shape, window, what MaxPool is given, the output's shape)
CONFIGURATIONS = [
    pytest.param((6, 6, 2), 2, {}, (3, 3, 2), id="2x2"),
    pytest.param((7, 5, 2), 3, {"stride": 2}, (3, 2, 2), id="3x3-stride-2-overlap"),
    pytest.param((5, 7, 1), 2, {"padding": "same"}, (3, 4, 1), id="same-odd"),
    pytest.param(
        (5, 5, 2), 3, {"stride": 1, "padding": "same"}, (5, 5, 2), id="same-stride-1"
    ),
    pytest.param(
        (6, 4, 2), (3, 2), {"stride": (2, 1)}, (2, 3, 2), id="window-per-axis"
    ),
    pytest.param(
        (5, 4, 1),
        2,
        {"padding": ((1, 0), (0, 1))},
        (3, 2, 1),
        id="padding-pairs",
    ),
    pytest.param((9, 3), 3, {}, (3, 3), id="1d"),
    pytest.param((8, 2), 3, {"stride": 2, "padding": "same"}, (4, 2), id="1d-same"),
    pytest.param((3, 4, 4, 2), 2, {}, (1, 2, 2, 2), id="3d"),
]


@HINTS
@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize(("shape", "window", "given", "out_shape"), CONFIGURATIONS)
def test_the_pool_is_reduce_window_forward_and_in_jax_grad(
    shape: Any,
    window: Any,
    given: dict[str, Any],
    out_shape: Any,
    hint: Any,
    batch: Any,
) -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=shape).astype(np.float32)  # no two values are equal
    target = rng.normal(size=out_shape).astype(np.float32)
    how = (window, given.get("stride"), given.get("padding", "valid"))

    def loss(v: Any) -> Any:
        return 0.5 * jnp.sum((lax_pool(v, *how) - target) ** 2)

    net = network(Pooled(window, hint=hint, **given), shape)
    out, grad = run(net, x, target, batch)

    expected = np.asarray(lax_pool(jnp.asarray(x), *how))
    assert expected.shape == out_shape
    np.testing.assert_array_equal(out, expected)
    wanted = np.asarray(jax.grad(loss)(jnp.asarray(x)))
    assert np.count_nonzero(wanted) > 0
    np.testing.assert_allclose(grad, wanted, rtol=1e-6, atol=1e-7)


@HINTS
def test_overlapping_windows_send_an_input_the_sum_of_what_it_won(hint: Any) -> None:
    """One input that is the maximum of two windows receives both gradients."""
    x = np.array([0.0, 1.0, 5.0, 2.0, 0.5], np.float32)[:, None]
    target = np.array([1.0, 2.0], np.float32)[:, None]
    net = network(Pooled(3, stride=2, hint=hint), (5, 1))
    out, grad = run(net, x, target)

    np.testing.assert_array_equal(out[:, 0], [5.0, 5.0])
    np.testing.assert_array_equal(grad[:, 0], [0.0, 0.0, 4.0 + 3.0, 0.0, 0.0])


# --------------------------------------------------------------------------- #
# What the layer writes down
# --------------------------------------------------------------------------- #
def test_a_pool_is_a_block_of_units_and_a_block_of_frozen_connections() -> None:
    record = pxl.trace(Pooled(2, padding="same"), {"x": (5, 4, 3)})

    cells, pooled = record.unit_blocks
    assert pooled.path == ("pool", "units")
    assert pooled.shape == (3, 2, 3)
    assert pooled.policies.forward == px.policies.MaxReduce()
    assert pooled.policies.backward is px.policies.INHERIT
    (block,) = [b for b in record.blocks if b.path == ("pool", "weight")]
    assert block.shape == (3, 2, 2, 2, 3)  # out + window + (channels,)
    # 5 rows in windows of 2 with one row of padding: the taps of that row are left out.
    assert block.src.size == 5 * 4 * 3
    assert block.weight_shape is None
    assert block.policies.forward is px.policies.INHERIT
    assert block.policies.backward == px.policies.MaxPoolBackward(GRAD)
    assert (block.policies.update, block.policies.prune, block.policies.grow) == (
        None,
        None,
        None,
    )
    # A pooled unit reads its own channel only.
    grid = record.unit_blocks[0].start
    np.testing.assert_array_equal(
        (block.src - grid) % 3, (block.dst - pooled.start) % 3
    )


def test_a_pool_takes_a_unit_half_and_a_backward_of_its_own() -> None:
    unit, back = cnn.ReluSum(), sw.SendGrad()
    own = {
        "forward": px.policies.Forward(unit=unit),
        "backward": px.policies.Backward(conn=back),
    }
    record = pxl.trace(Pooled(2, grad=None, **own), {"x": (4, 4, 1)})

    assert record.unit_blocks[1].policies.forward is unit
    (block,) = [b for b in record.blocks if b.path == ("pool", "weight")]
    assert block.policies.forward is px.policies.INHERIT
    assert block.policies.backward is back


# --------------------------------------------------------------------------- #
# The refusals
# --------------------------------------------------------------------------- #
def test_a_pool_with_no_grad_in_a_network_that_goes_backward_is_refused() -> None:
    net = network(Trained(grad=None), SHAPE)

    with pytest.raises(BuildError, match=r"pool is a MaxPool.*grad=") as refused:
        net.build(KEY)
    assert "MaxPool(..., grad=GRAD)" in str(refused.value)


def test_a_pool_with_no_grad_is_built_where_nothing_goes_backward() -> None:
    net = network(
        Pooled(grad=None),
        (4, 4, 1),
        backward=None,
        loss=None,
        optimizer=None,
        extra_unit_fields=(),
    )
    static, state = net.build(KEY)
    result = px.make_step(net, static)(
        state, px.StepInputs(inputs=jnp.asarray(GRID), targets=None)
    )

    out = np.asarray(result.state.units["activation"])[np.asarray(static.output_ids)]
    np.testing.assert_array_equal(out, [5.0, 9.0, -1.0, 8.0])


def test_a_pool_given_backward_none_sends_nothing_back() -> None:
    out, grad = run(
        network(Pooled(grad=None, backward=None), (4, 4, 1)),
        GRID,
        np.ones((2, 2, 1), np.float32),
    )

    np.testing.assert_array_equal(out[..., 0], [[5.0, 9.0], [-1.0, 8.0]])
    np.testing.assert_array_equal(grad, 0.0)


def test_grad_is_a_unit_field_and_is_not_given_with_a_backward_connection_half() -> (
    None
):
    # The layer's own error is a BuildError; in a test run the run's argument check
    # (jaxtyping) raises a TypeError first. Either names the layer.
    with pytest.raises((BuildError, TypeError), match="MaxPool"):
        MaxPool(2, grad="grad")  # ty: ignore[invalid-argument-type]
    with pytest.raises(BuildError, match="grad= and a backward="):
        MaxPool(2, grad=GRAD, backward=px.policies.Backward(conn=sw.SendGrad()))
    # The unit half alone goes with `grad=`.
    MaxPool(2, grad=GRAD, backward=px.policies.Backward(unit=sw.KeepGrad()))


def refused(pool: MaxPool, shape: tuple[int, ...]) -> str:
    class Net(pxl.Module):
        def setup(self) -> None:
            self.pool = pool

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.pool(x)

    with pytest.raises(ShapeError) as error:
        pxl.trace(Net(), {"x": shape})
    return str(error.value)


def test_a_window_that_does_not_fit_is_refused() -> None:
    message = refused(MaxPool(3), (2, 5, 1))

    assert "MaxPool" in message and "window=(3, 3)" in message
    assert "(2, 5, 1)" in message


def test_a_handle_with_no_spatial_axis_is_refused() -> None:
    message = refused(MaxPool(2), (4,))

    assert "MaxPool" in message and "(4,)" in message


@pytest.mark.parametrize(
    "pool",
    [
        MaxPool((2, 2, 2)),
        MaxPool(2, stride=(1, 2, 3)),
        MaxPool(0),
        MaxPool(2, stride=0),
        MaxPool(2, padding="full"),
        MaxPool(2, padding=((1, 1),)),
    ],
)
def test_window_stride_and_padding_fit_the_spatial_axes(pool: MaxPool) -> None:
    assert "MaxPool" in refused(pool, (4, 4, 1))


# --------------------------------------------------------------------------- #
# Hinted DENSE: the same numbers as on rows, and no rows
# --------------------------------------------------------------------------- #
def test_a_dense_pool_has_no_rows() -> None:
    on_rows, hinted = (
        network(Pooled(), (4, 4, 1)),
        network(Pooled(hint=DENSE), (4, 4, 1)),
    )
    static_r, state_r = on_rows.build(KEY)
    static_d, state_d = hinted.build(KEY)

    assert live(state_r) == 16 + 16  # the copies, and a tap for each input
    assert live(state_d) == 0
    assert static_r.dense == ()
    (block,) = [b for b in static_d.dense if b.path == ("pool", "weight")]
    assert block.pool == px.state.Pooling((2, 2), (2, 2), ((0, 0), (0, 0)))
    assert (block.src_shape, block.dst_shape) == ((4, 4, 1), (2, 2, 1))


@pytest.mark.parametrize("batch", [None, 2])
def test_a_dense_network_with_a_pool_trains_as_the_same_network_on_rows(
    batch: int | None,
) -> None:
    on_rows, hinted = network(Trained(), SHAPE), network(Trained(DENSE), SHAPE)
    static_0, state_0 = on_rows.build(KEY)
    before = parameters(on_rows, static_0, state_0)

    static_r, state_r = stepped(on_rows, X, TARGET, batch)
    static_d, state_d = stepped(hinted, X, TARGET, batch)

    assert live(state_d) == 0
    assert [b.path for b in static_d.dense] == [
        ("conv", "weight"),
        ("conv", "bias_weight"),
        ("pool", "weight"),
        ("head", "weight"),
        ("head", "bias_weight"),
    ]
    rows = parameters(on_rows, static_r, state_r)
    dense = parameters(hinted, static_d, state_d)
    assert set(rows) == set(dense) and len(rows) == 4
    for name, value in rows.items():
        assert not np.allclose(value, before[name]), name
        np.testing.assert_allclose(
            dense[name], value, rtol=1e-4, atol=1e-6, err_msg=name
        )


@pytest.mark.parametrize("batch", [None, 2])
def test_a_dense_pool_between_layers_on_rows_trains_as_the_pool_on_rows(
    batch: int | None,
) -> None:
    """The pool alone is a tensor operation: its neighbours send by connection."""
    on_rows = network(Trained(), SHAPE)
    mixed = network(Trained(pool_hint=DENSE), SHAPE)

    static_r, state_r = stepped(on_rows, X, TARGET, batch)
    static_m, state_m = stepped(mixed, X, TARGET, batch)

    assert [b.path for b in static_m.dense] == [("pool", "weight")]
    assert live(state_r) - live(state_m) == 3 * 3 * 4 * 3
    rows = parameters(on_rows, static_r, state_r)
    got = parameters(mixed, static_m, state_m)
    for name, value in rows.items():
        np.testing.assert_allclose(got[name], value, rtol=1e-4, atol=1e-6, err_msg=name)


def test_a_dense_pool_is_refused_a_backward_policy_that_is_not_the_pools() -> None:
    own = px.policies.Backward(conn=sw.SendGrad())
    net = network(Trained(DENSE, grad=None, backward=own), SHAPE)

    with pytest.raises(BuildError, match=r"pool\.weight.*MaxPoolBackward"):
        net.build(KEY)


def test_a_dense_pool_is_refused_units_that_do_not_reduce_with_max() -> None:
    own = px.policies.Forward(unit=sw.WeightedSum())
    net = network(Trained(DENSE, forward=own), SHAPE)

    with pytest.raises(BuildError, match=r"pool\.weight.*px\.monoid\.max_"):
        net.build(KEY)


def test_a_pool_is_a_tensor_operation_unless_it_is_told_a_format() -> None:
    class Plain(pxl.Module):
        def __init__(self, **pool: Any) -> None:
            self.given = pool

        def setup(self) -> None:
            self.pool = MaxPool(2, grad=GRAD, **self.given)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.pool(x)

    def rows(**pool: Any) -> int:
        _, state = network(Plain(**pool), (4, 4, 1)).build(KEY)
        return live(state)

    assert rows() == 0 and rows(hint=px.Hint()) == 0 and rows(hint=DENSE) == 0
    assert rows(hint=ROWS) == 16
    assert rows(hint=px.Hint(format=px.Format.CSR)) == 16


def test_a_pool_that_cannot_be_a_tensor_operation_says_how_to_store_it_as_rows() -> (
    None
):
    class Plain(pxl.Module):
        def setup(self) -> None:
            self.pool = MaxPool(2, grad=GRAD)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.pool(x)

    # A forward connection half that does not say it is a product.
    net = network(Plain(), (4, 4, 1), forward=sw.WeightedSum())

    with pytest.raises(BuildError) as refused:
        net.build(KEY)

    assert "hint=px.Hint(format=px.Format.COO)" in str(refused.value)
