"""Domain: the forward pass. Weighted sums, the bias, convolution and max pooling.

The rule every test here comes back to is that the outputs of a step are the
arithmetic of the layers written out in numpy: a `Dense` layer is a matrix product, a
`Conv` layer is its kernel summed over every window, a `MaxPool` layer is the maximum
of every window, and a layer hinted `px.Format.DENSE` gives the numbers the same
layer on rows gives.

The policies are those of `policies.py`. Weights are given through the layers'
initializers, so every expected value is written in the test. A grid has its channels
last, and a kernel is laid out as (*window, channels in, features).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, Conv, Dense, MaxPool, ShapeError

from . import nets, policies
from .nets import DENSE, KEY, LR, ROWS, W34, X4
from .policies import GRAD

HINTS = pytest.mark.parametrize("hint", [ROWS, DENSE], ids=["rows", "dense"])
f32 = np.float32


# --------------------------------------------------------------------------- #
# The arithmetic, in numpy
# --------------------------------------------------------------------------- #
def each(value: Any, axes: int) -> tuple[Any, ...]:
    """One integer is used for every spatial axis."""
    return (value,) * axes if isinstance(value, int) else tuple(value)


def windows(
    x: np.ndarray,
    size: Any,
    stride: Any = 1,
    padding: Any = "valid",
    dilation: Any = 1,
    fill: float = 0.0,
) -> np.ndarray:
    """Every window of a grid, as an array of shape (*positions, *size, channels).

    The grid is padded with `fill` first. "same" pads so that there is a position
    for every `stride` inputs, with the odd cell of padding at the high end.
    """
    axes = x.ndim - 1
    size, stride, dilation = (each(v, axes) for v in (size, stride, dilation))
    reach = [(k - 1) * d + 1 for k, d in zip(size, dilation, strict=True)]
    if padding == "valid":
        pads = [(0, 0)] * axes
    elif padding == "same":
        pads = []
        for n, s, r in zip(x.shape, stride, reach, strict=False):
            total = max((-(-n // s) - 1) * s + r - n, 0)
            pads.append((total // 2, total - total // 2))
    else:
        pads = list(padding)
    padded = np.pad(x, [*pads, (0, 0)], constant_values=fill)
    positions = [
        (n - r) // s + 1 for n, r, s in zip(padded.shape, reach, stride, strict=False)
    ]
    out = np.empty((*positions, *size, x.shape[-1]), x.dtype)
    for at in np.ndindex(*positions):
        taken = tuple(
            slice(a * s, a * s + r, d)
            for a, s, r, d in zip(at, stride, reach, dilation, strict=True)
        )
        out[at] = padded[taken]
    return out


def convolved(x: np.ndarray, kernel: np.ndarray, **how: Any) -> np.ndarray:
    """Each feature is its kernel times the window, summed, at every position."""
    seen = windows(x, kernel.shape[:-2], **how)
    positions = seen.shape[: x.ndim - 1]
    return seen.reshape(*positions, -1) @ kernel.reshape(-1, kernel.shape[-1])


def pooled(x: np.ndarray, window: Any, **how: Any) -> np.ndarray:
    """The maximum of every window, channel by channel. The stride is the window's
    size unless it is given; what the padding adds never wins.
    """
    stride = how.pop("stride", window)
    seen = windows(x, window, stride, fill=-np.inf, **how)
    positions = seen.shape[: x.ndim - 1]
    return seen.reshape(*positions, -1, x.shape[-1]).max(axis=-2)


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
RELU = policies.relu_units()


def data(shape: tuple[int, ...], features: int, kernel: tuple[int, ...]) -> Any:
    rng = np.random.default_rng(0)
    x = rng.normal(size=shape).astype(f32)
    weights = rng.normal(size=(*kernel, shape[-1], features)).astype(f32)
    return x, weights


# --------------------------------------------------------------------------- #
# Dense: a matrix product, and a bias
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("hint", [None, DENSE], ids=["rows", "dense"])
def test_a_bias_adds_a_constant_to_each_unit_and_is_learned(hint: Any) -> None:
    # A bias is a weight from a unit that is always 1. As a tensor product the step
    # knows the 1 and does not read it: the numbers are those of the unit read.
    bias, target = np.array([0.5, -1.0, 2.0], f32), np.array([1.0, 0.0, -1.0], f32)
    fc = Dense(
        3, init=px.init.array(W34), bias_init=px.init.array(bias), hint=hint, **RELU
    )
    net = nets.network(nets.chain(fc=fc), (4,), learns=True)

    first = nets.outputs(net, X4, target)
    second = nets.outputs(net, X4, target, steps=2)

    np.testing.assert_allclose(first, np.maximum(W34 @ X4 + bias, 0.0), rtol=1e-5)
    # The gradient step of squared error: the bias learns as a weight whose input
    # is 1.
    sent = (first - target) * (first > 0.0)
    stepped = (W34 - LR * np.outer(sent, X4)) @ X4 + (bias - LR * sent)
    assert np.abs(sent).max() > 0.0
    np.testing.assert_allclose(second, np.maximum(stepped, 0.0), rtol=1e-5)


# --------------------------------------------------------------------------- #
# Convolution
# --------------------------------------------------------------------------- #
# (input shape, features, kernel, how). A tap that falls outside the input is not
# created, which is an input padded with zeros.
CONVOLUTIONS = [
    pytest.param((5, 5, 1), 2, (3, 3), {}, id="valid"),
    pytest.param((6, 5, 2), 3, (3, 3), {"stride": 2}, id="strided"),
    pytest.param((4, 4, 1), 1, (3, 3), {"padding": "same"}, id="same"),
    pytest.param(
        (7, 6, 2), 3, (3, 2), {"padding": "same", "stride": 2}, id="same_strided"
    ),
    # An even kernel pads unevenly.
    pytest.param((7, 6, 2), 3, (4, 3), {"padding": "same"}, id="same_even_kernel"),
    pytest.param(
        (6, 6, 2), 2, (3, 3), {"padding": ((2, 0), (1, 3))}, id="padding_pairs"
    ),
    pytest.param((7, 7, 1), 2, (3, 3), {"dilation": 2}, id="dilated"),
    pytest.param(
        (8, 3),
        4,
        (3,),
        {"padding": ((2, 1),), "dilation": 2, "stride": 2},
        id="one_spatial_axis",
    ),
]


@pytest.mark.parametrize("hint", [None, DENSE], ids=["rows", "dense"])
@pytest.mark.parametrize(("shape", "features", "kernel", "how"), CONVOLUTIONS)
def test_a_convolution_is_its_kernel_summed_over_every_window(
    shape: tuple[int, ...],
    features: int,
    kernel: tuple[int, ...],
    how: dict[str, Any],
    hint: Any,
) -> None:
    x, weights = data(shape, features, kernel)
    conv = Conv(
        features, kernel, bias=False, init=px.init.array(weights), hint=hint, **how
    )

    out = nets.outputs(nets.network(nets.chain(conv=conv), shape), x)

    expected = convolved(x, weights, **how)
    assert out.shape == expected.shape
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)


def test_a_convolutions_bias_is_one_weight_for_each_feature() -> None:
    x, kernel = data((4, 4, 2), 3, (2, 2))
    bias = np.array([1.0, 2.0, 3.0], f32)
    conv = Conv(3, 2, init=px.init.array(kernel), bias_init=px.init.array(bias))

    out = nets.outputs(nets.network(nets.chain(conv=conv), (4, 4, 2)), x)

    np.testing.assert_allclose(out, convolved(x, kernel) + bias, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    ("conv", "shape", "taps", "weights"),
    [
        # 3x3 positions, 2 features, a 3x3 window each; one 3x3 kernel a feature.
        pytest.param(Conv(2, 3, bias=False), (5, 5, 1), 18 * 9, 18, id="valid"),
        # A 3x3 window over a 4x4 grid: 4 corners see 4 inputs, 8 edges 6, 4
        # centres 9. The taps the padding would read are left out.
        pytest.param(
            Conv(1, 3, padding="same", bias=False),
            (4, 4, 1),
            4 * 4 + 8 * 6 + 4 * 9,
            9,
            id="same_padding_leaves_out_the_taps_outside",
        ),
        pytest.param(
            Conv(2, 3, shared=False, bias=False),
            (5, 5, 1),
            18 * 9,
            18 * 9,
            id="not_shared_gives_every_tap_a_weight",
        ),
        # Run as one tensor operation it has no connections to read.
        pytest.param(
            Conv(2, 3, padding="same", bias=False, hint=DENSE),
            (5, 5, 1),
            0,
            0,
            id="dense_has_no_rows",
        ),
    ],
)
def test_a_convolution_has_a_connection_for_each_tap_and_one_kernel(
    conv: Conv, shape: tuple[int, ...], taps: int, weights: int
) -> None:
    assert Conv(2, 3).shared  # sharing is the default

    net = nets.network(nets.chain(conv=conv), shape)
    built = net.build(KEY)

    assert px.inspect.num_connections(net, built) == taps
    # A connection reads the weight it uses, and the weights start at random
    # values: as many different values as there are weights.
    held = px.inspect.connections(net, built).field(px.WEIGHT)
    assert len(np.unique(held)) == weights


def test_a_small_convolutional_network_is_the_same_layers_in_numpy() -> None:
    # Two convolutions with ReLU, the first strided with same padding, and a dense
    # head on the flattened grid; a bias everywhere.
    rng = np.random.default_rng(0)

    def drawn(*shape: int) -> np.ndarray:
        return rng.normal(size=shape).astype(f32)

    x = drawn(8, 8, 1)
    k1, b1, k2, b2 = drawn(3, 3, 1, 3), drawn(3), drawn(3, 3, 3, 4), drawn(4)
    w, b = drawn(2, 16), drawn(2)

    class Cnn(pxl.Module):
        def setup(self) -> None:
            self.conv1 = Conv(
                3,
                3,
                stride=2,
                padding="same",
                init=px.init.array(k1),
                bias_init=px.init.array(b1),
                **RELU,
            )
            self.conv2 = Conv(
                4, 3, init=px.init.array(k2), bias_init=px.init.array(b2), **RELU
            )
            self.head = Dense(2, init=px.init.array(w), bias_init=px.init.array(b))

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.head(self.conv2(self.conv1(x)).flatten())

    out = nets.outputs(nets.network(Cnn(), (8, 8, 1), learns=True), x, np.zeros(2, f32))

    h = np.maximum(convolved(x, k1, stride=2, padding="same") + b1, 0.0)  # (4, 4, 3)
    h = np.maximum(convolved(h, k2) + b2, 0.0)  # (2, 2, 4)
    np.testing.assert_allclose(out, w @ h.reshape(-1) + b, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- #
# Max pooling
# --------------------------------------------------------------------------- #
class Pooled(pxl.Module):
    """Units that copy the input, then the pool. The copies keep a gradient, which
    an input does not.
    """

    def __init__(self, *window: Any, **pool: Any) -> None:
        self.window = window or (2,)
        self.given = {"grad": GRAD, "hint": ROWS, **pool}

    def setup(self) -> None:
        self.cells = pxl.CreateUnits()
        self.copy = pxl.CreateConnections(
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


class ConvPoolHead(pxl.Module):
    """A convolution, the pool, and a head: weights on both sides of the pool."""

    def __init__(self, hint: Any = ROWS, **pool: Any) -> None:
        self.hint, self.given = hint, {"grad": GRAD, "hint": hint, **pool}

    def setup(self) -> None:
        self.conv = Conv(3, 3, padding="same", hint=self.hint, **RELU)
        self.pool = MaxPool(2, **self.given)
        self.head = Dense(2, hint=self.hint)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        return self.head(self.pool(self.conv(x)).flatten())


GRID = np.array([[1, 5, 2, 0], [3, 4, 9, 1], [-1, -2, 6, 6], [-3, -4, 7, 8]], f32)[
    ..., None
]
TWO_CHANNELS = np.stack(
    [np.array([[1, 2], [3, 4]], f32), np.array([[-1, -5], [-2, -3]], f32)], axis=-1
)

# (input shape, window, what MaxPool is given beside it)
POOLS = [
    pytest.param((6, 6, 2), 2, {}, id="2x2"),
    pytest.param((7, 5, 2), 3, {"stride": 2}, id="windows_that_overlap"),
    pytest.param((5, 7, 1), 2, {"padding": "same"}, id="same_on_an_odd_grid"),
    pytest.param((5, 5, 2), 3, {"stride": 1, "padding": "same"}, id="same_stride_1"),
    pytest.param((6, 4, 2), (3, 2), {"stride": (2, 1)}, id="a_window_for_each_axis"),
    pytest.param((5, 4, 1), 2, {"padding": ((1, 0), (0, 1))}, id="padding_pairs"),
    pytest.param((9, 3), 3, {}, id="one_spatial_axis"),
    pytest.param((3, 4, 4, 2), 2, {}, id="three_spatial_axes"),
]


@HINTS
@pytest.mark.parametrize(("shape", "window", "given"), POOLS)
def test_a_pool_is_the_maximum_of_every_window(
    shape: tuple[int, ...], window: Any, given: dict[str, Any], hint: Any
) -> None:
    x = np.random.default_rng(1).normal(size=shape).astype(f32)
    net = nets.network(Pooled(window, hint=hint, grad=None, **given), shape)

    np.testing.assert_array_equal(nets.outputs(net, x), pooled(x, window, **given))


@HINTS
def test_a_pool_reads_each_channel_alone(hint: Any) -> None:
    by_hand = {(4, 4, 1): [[[5.0], [9.0]], [[-1.0], [8.0]]], (2, 2, 2): [[[4.0, -1.0]]]}

    for x in (GRID, TWO_CHANNELS):
        net = nets.network(Pooled(hint=hint, grad=None), x.shape)

        np.testing.assert_array_equal(nets.outputs(net, x), by_hand[x.shape])


def tied() -> np.ndarray:
    grid = np.zeros((4, 4, 1), f32)
    grid[0, 0] = grid[1, 1] = 3.0  # two winners in the top-left window
    return grid


def at(shape: tuple[int, ...], values: dict[tuple[int, ...], float]) -> np.ndarray:
    out = np.zeros(shape, f32)
    for where, value in values.items():
        out[where] = value
    return out


# (the grid, what the pool is given, the targets, the gradient at the grid). The loss
# is squared error, so a pooled unit's gradient is its output less its target.
SENT_BACK: dict[str, tuple[np.ndarray, dict[str, Any], Any, np.ndarray]] = {
    # Outputs 5, 9, -1, 8.
    "to_the_input_that_won": (
        GRID,
        {},
        [[[1.0], [2.0]], [[3.0], [4.0]]],
        at((4, 4), {(0, 1): 4.0, (1, 2): 7.0, (2, 0): -4.0, (3, 3): 4.0})[..., None],
    ),
    # No winner is stored: a connection passes the gradient where its source equals
    # its destination. The other windows are all zeros with a gradient of zero.
    "to_each_of_tied_inputs_in_full": (
        tied(),
        {},
        at((2, 2, 1), {(0, 0, 0): 1.0}),
        at((4, 4, 1), {(0, 0, 0): 2.0, (1, 1, 0): 2.0}),
    ),
    # The 5 is the maximum of both windows: (5 - 1) + (5 - 2).
    "summed_to_an_input_that_won_two_windows": (
        np.array([0.0, 1.0, 5.0, 2.0, 0.5], f32)[:, None],
        {"window": 3, "stride": 2},
        [[1.0], [2.0]],
        at((5, 1), {(2, 0): 7.0}),
    ),
    "within_its_channel": (
        TWO_CHANNELS,
        {},
        np.zeros((1, 1, 2), f32),
        at((2, 2, 2), {(1, 1, 0): 4.0, (0, 0, 1): -1.0}),
    ),
    "nowhere_when_the_pool_is_given_backward_none": (
        GRID,
        {"grad": None, "backward": None},
        np.ones((2, 2, 1), f32),
        np.zeros((4, 4, 1), f32),
    ),
}


# Each on rows and as a tensor operation, and the first two in a batch as well. The
# last is on rows only.
SENT_BACK_AS = [
    pytest.param(*case, hint, batch, id=f"{name}-{how}" + ("-batch" if batch else ""))
    for k, (name, case) in enumerate(SENT_BACK.items())
    for how, hint in (("rows", ROWS), ("dense", DENSE))
    for batch in ((None, 2) if k < 2 else (None,))
    if not (how == "dense" and case[1].get("backward", GRAD) is None)
]


@pytest.mark.parametrize(
    ("x", "given", "target", "expected", "hint", "batch"), SENT_BACK_AS
)
def test_a_pool_sends_its_gradient_to_the_inputs_equal_to_the_maximum(
    x: np.ndarray,
    given: dict[str, Any],
    target: Any,
    expected: np.ndarray,
    hint: Any,
    batch: int | None,
) -> None:
    given = dict(given)
    window = given.pop("window", 2)
    net = nets.network(Pooled(window, hint=hint, **given), x.shape, learns=True)

    run = nets.Run(net, batch=batch).step(x, np.asarray(target, f32))
    # A batched step keeps the mean over its samples, which here are all the same.
    grad = run.units("cells", GRAD)

    np.testing.assert_allclose(grad, expected, rtol=1e-6, atol=1e-7)


def test_a_pools_connections_are_frozen_at_one_while_its_neighbours_train() -> None:
    shape = (6, 6, 2)
    net = nets.network(ConvPoolHead(), shape, learns=True)
    static, state = net.build(KEY)
    pool, trained = net.topology.pool, (net.topology.conv, net.topology.head)

    def weights(layer: Any) -> np.ndarray:
        return px.inspect.connections(net, (static, state), layer).field(px.WEIGHT)

    held = px.inspect.connections(net, (static, state), pool)
    before = [weights(layer) for layer in trained]
    assert held.src.size == 3 * 3 * 4 * 3  # a 2x2 window at 3x3 positions, 3 channels
    np.testing.assert_array_equal(weights(pool), 1.0)

    x = np.random.default_rng(0).normal(size=shape).astype(f32)
    given = px.StepInputs(inputs=jnp.asarray(x), targets=jnp.asarray([0.5, -1.0]))
    step = px.make_step(net, static)
    for _ in range(3):
        state = step(state, given).state

    after = px.inspect.connections(net, (static, state), pool)
    np.testing.assert_array_equal(weights(pool), 1.0)
    np.testing.assert_array_equal(np.sort(after.src), np.sort(held.src))
    # The network's optimizer is set, and trains the layers on both sides.
    for layer, was in zip(trained, before, strict=True):
        assert not np.allclose(weights(layer), was)


@pytest.mark.parametrize(
    ("given", "rows"),
    [
        pytest.param({}, 0, id="no_hint"),
        pytest.param({"hint": px.Hint()}, 0, id="a_hint_with_no_format"),
        pytest.param({"hint": DENSE}, 0, id="dense"),
        pytest.param({"hint": ROWS}, 16, id="coo"),
        pytest.param({"hint": px.Hint(format=px.Format.CSR)}, 16, id="csr"),
    ],
)
def test_a_pool_is_one_tensor_operation_unless_it_is_told_a_format(
    given: dict[str, Any], rows: int
) -> None:
    net = nets.network(
        nets.chain(pool=MaxPool(2, grad=GRAD, **given)), (4, 4, 1), learns=True
    )

    # On rows a pool is a connection of weight 1 from each input of each window.
    assert px.inspect.num_connections(net, net.build(KEY)) == rows


# --------------------------------------------------------------------------- #
# What is refused, and what the user is told
# --------------------------------------------------------------------------- #
class NotAProduct:
    """Weighted sums whose connection half does not say its `map` is a product."""

    combine = px.monoid.sum_

    def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


def build(layer: Callable[[], Any], shape: tuple[int, ...]) -> Callable[[], Any]:
    """Building a network of the one layer, forward only."""
    return lambda: nets.network(nets.chain(layer=layer()), shape).build(KEY)


def build_pool(*hint: Any, **pool: Any) -> Callable[[], Any]:
    """Building a convolution, a pool named `pool` and a head, in a network that
    learns.
    """
    return lambda: nets.network(
        ConvPoolHead(*hint, **pool), (6, 6, 2), learns=True
    ).build(KEY)


SEND = px.policies.Backward(conn=policies.SendGrad())
SUMS = px.policies.Forward(unit=policies.Sum())
VALID_SAME_OR_PAIRS = r'"valid", "same", or a \(low, high\) pair'

REFUSED: list[tuple[str, Callable[[], Any], Any, str]] = [
    # ---- a convolution ----
    (
        "a_convolution_over_no_spatial_axis",
        build(lambda: Conv(2, 3), (5,)),
        (ShapeError, BuildError),
        "spatial axes and then channels",
    ),
    *(
        (
            f"a_convolution_given_three_values_of_{name}_for_two_axes",
            build(
                lambda name=name: Conv(2, **{"kernel_size": 3, name: (2, 2, 2)}),
                (6, 6, 1),
            ),
            (ShapeError, BuildError),
            rf"{name}=\(2, 2, 2\), 3 values",
        )
        for name in ("kernel_size", "stride", "dilation")
    ),
    (
        "a_kernel_larger_than_the_grid",
        build(lambda: Conv(2, 5), (4, 4, 1)),
        (ShapeError, BuildError),
        r"has no window that fits a handle of shape \(4, 4, 1\)",
    ),
    *(
        (
            f"a_convolution_padded_{name}",
            build(lambda padding=padding: Conv(2, 3, padding=padding), (6, 6, 1)),
            (ShapeError, BuildError),
            VALID_SAME_OR_PAIRS,
        )
        for name, padding in [
            ("by_an_unknown_name", "circular"),
            ("with_one_pair_for_two_axes", ((1, 1),)),
            ("with_a_negative_amount", ((1, -1), (0, 0))),
        ]
    ),
    (
        "a_shared_convolution_that_grows_pairs",
        build(
            lambda: Conv(2, 3, grow=px.policies.Grow(conn=policies.RandomRegrow())),
            (5, 5, 1),
        ),
        (ShapeError, BuildError),
        "in a layer that shares weights",
    ),
    (
        "a_dense_convolution_with_a_weight_for_every_tap",
        lambda: Conv(2, 3, shared=False, hint=DENSE),
        BuildError,
        "one tensor operation with one kernel",
    ),
    (
        "a_dense_convolution_that_is_pruned",
        build(
            lambda: Conv(
                2, 3, hint=DENSE, prune=px.policies.Prune(conn=policies.Heavier(0.5))
            ),
            (5, 5, 1),
        ),
        (ShapeError, BuildError),
        "every connection has its own weight",
    ),
    # ---- a pool ----
    (
        "a_pool_with_no_grad_in_a_network_that_goes_backward",
        build_pool(grad=None),
        BuildError,
        r"pool is a MaxPool.*grad=(.|\n)*MaxPool\(\.\.\., grad=GRAD\)",
    ),
    (
        # The layer's own error is a BuildError; in a test run the run's argument
        # check (jaxtyping) raises a TypeError first. Either names the layer.
        "a_grad_that_is_not_a_unit_field",
        lambda: MaxPool(2, grad="grad"),  # ty: ignore[invalid-argument-type]
        (BuildError, TypeError),
        "MaxPool",
    ),
    (
        "a_grad_and_a_backward_connection_half",
        lambda: MaxPool(2, grad=GRAD, backward=SEND),
        BuildError,
        "grad= and a backward=",
    ),
    (
        "a_window_larger_than_the_grid",
        build(lambda: MaxPool(3, grad=None), (2, 5, 1)),
        ShapeError,
        r"MaxPool(.|\n)*window=\(3, 3\)(.|\n)*\(2, 5, 1\)",
    ),
    (
        "a_pool_over_no_spatial_axis",
        build(lambda: MaxPool(2, grad=None), (4,)),
        ShapeError,
        r"MaxPool(.|\n)*\(4,\)",
    ),
    *(
        (
            f"a_pool_given_{name}",
            build(
                lambda given=given: MaxPool(*given[0], grad=None, **given[1]), (4, 4, 1)
            ),
            ShapeError,
            "MaxPool",
        )
        for name, given in [
            ("a_window_of_three_values_for_two_axes", (((2, 2, 2),), {})),
            ("a_stride_of_three_values_for_two_axes", ((2,), {"stride": (1, 2, 3)})),
            ("a_window_of_zero", ((0,), {})),
            ("a_stride_of_zero", ((2,), {"stride": 0})),
            ("padding_by_an_unknown_name", ((2,), {"padding": "full"})),
            ("one_pair_of_padding_for_two_axes", ((2,), {"padding": ((1, 1),)})),
        ]
    ),
    (
        "a_dense_pool_with_a_backward_policy_that_is_not_the_pools",
        build_pool(DENSE, grad=None, backward=SEND),
        BuildError,
        r"pool\.weight(.|\n)*MaxPoolBackward",
    ),
    (
        "a_dense_pool_whose_units_do_not_reduce_with_max",
        build_pool(DENSE, forward=SUMS),
        BuildError,
        r"pool\.weight(.|\n)*px\.monoid\.max_",
    ),
    (
        # It cannot be a tensor operation, and is told how to be stored as rows.
        "a_pool_with_no_format_where_the_forward_map_is_not_a_product",
        lambda: nets.network(
            nets.chain(pool=MaxPool(2, grad=GRAD)),
            (4, 4, 1),
            learns=True,
            forward=NotAProduct(),
        ).build(KEY),
        BuildError,
        r"hint=px\.Hint\(format=px\.Format\.COO\)",
    ),
]


@pytest.mark.parametrize(
    ("declare", "error", "message"),
    [pytest.param(*row[1:], id=row[0]) for row in REFUSED],
)
def test_a_declaration_that_cannot_be_built_is_refused_with_its_reason(
    declare: Callable[[], Any], error: Any, message: str
) -> None:
    with pytest.raises(error, match=message):
        declare()
