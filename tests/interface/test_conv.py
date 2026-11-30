"""`px.layers.Conv` on connection rows.

Plan `plans/20261130T231655Z-shared-convolution.md` (workspace root). A convolution is a
window of sources for every new unit and one kernel used at every position. Its
arithmetic is checked against `jax.lax.conv_general_dilated` and `jax.grad`; the
kernel's layout is that function's `HWIO`, and a tap that falls outside the input is
not created, which is an input padded with zeros.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, Conv, ShapeError

from . import test_shared_weight_growth as growth
from . import test_shared_weights as sw

KEY = jax.random.key(0)
LR = 0.05
SPEC = {1: ("NWC", "WIO", "NWC"), 2: ("NHWC", "HWIO", "NHWC")}


def lax_conv(x: Any, kernel: Any, **how: Any) -> Any:
    """The same convolution in `jax.lax`, on one sample."""
    axes = x.ndim - 1

    def each(value: Any) -> tuple[int, ...]:
        return (value,) * axes if isinstance(value, int) else tuple(value)

    padding = how.get("padding", "valid")
    out = jax.lax.conv_general_dilated(
        jnp.asarray(x)[None],
        jnp.asarray(kernel),
        each(how.get("stride", 1)),
        padding.upper() if isinstance(padding, str) else padding,
        rhs_dilation=each(how.get("dilation", 1)),
        dimension_numbers=SPEC[axes],
    )
    return out[0]


def network(
    conv: Conv, shape: tuple[int, ...], **fields: Any
) -> type[px.Network[None]]:
    class Topology(pxl.Module):
        def setup(self) -> None:
            self.conv = conv

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.conv(x)

    attributes = {
        "topology": Topology(),
        "input_shape": shape,
        # The connection half says its `map` is the weight times a field, which
        # a layer run as a tensor product needs; on rows it changes nothing.
        "forward": px.policies.Forward(conn=sw.LinearForward(), unit=sw.WeightedSum()),
        **fields,
    }
    return type("Net", (px.Network,), attributes)


def stepped(net: Any, x: np.ndarray, targets: Any = None, steps: int = 1) -> Any:
    static, state = net.build(KEY)
    step = px.make_step(net, static)
    given = px.StepInputs(
        inputs=jnp.asarray(x), targets=None if targets is None else jnp.asarray(targets)
    )
    for _ in range(steps):
        state = step(state, given).state
    return static, state


def outputs(static: Any, state: Any) -> np.ndarray:
    ids = np.asarray(static.output_ids)
    return np.asarray(state.units["activation"])[ids].reshape(static.output_shape)


def live(state: Any) -> int:
    return int(sum((~np.asarray(bucket["dead"])).sum() for bucket in state.conns))


def data(shape: tuple[int, ...], features: int, kernel: tuple[int, ...]) -> Any:
    rng = np.random.default_rng(0)
    x = rng.normal(size=shape).astype(np.float32)
    weights = rng.normal(size=(*kernel, shape[-1], features)).astype(np.float32)
    return x, weights


# --------------------------------------------------------------------------- #
# What it creates
# --------------------------------------------------------------------------- #
def test_a_valid_convolution_has_a_connection_per_tap_and_one_kernel() -> None:
    conv = Conv(2, 3, bias=False)
    static, state = network(conv, (5, 5, 1)).build(KEY)

    # 3x3 output positions, 2 output channels, a 3x3x1 window each.
    assert static.output_shape == (3, 3, 2)
    assert live(state) == (3 * 3 * 2) * (3 * 3 * 1)
    assert static.num_shared == 3 * 3 * 1 * 2
    assert static.num_units == 5 * 5 * 1 + 3 * 3 * 2


def test_same_padding_leaves_out_the_taps_that_fall_outside() -> None:
    static, state = network(Conv(1, 3, padding="same", bias=False), (4, 4, 1)).build(
        KEY
    )

    # A 3x3 window over a 4x4 grid: 4 corners see 4 inputs, 8 edges 6, 4 centres 9.
    assert static.output_shape == (4, 4, 1)
    assert live(state) == 4 * 4 + 8 * 6 + 4 * 9
    assert static.num_shared == 9


def test_sharing_is_the_default_and_unshared_gives_every_tap_a_weight() -> None:
    assert Conv(2, 3).shared

    static, state = network(Conv(2, 3, shared=False, bias=False), (5, 5, 1)).build(KEY)

    assert static.num_shared == 0 and live(state) == (3 * 3 * 2) * 9


def test_a_shared_bias_is_one_weight_for_each_feature() -> None:
    conv = Conv(3, 2, bias_init=px.init.array(np.array([1.0, 2.0, 3.0], np.float32)))
    x, kernel = data((4, 4, 2), 3, (2, 2))
    conv.init = px.init.array(kernel)
    net = network(conv, (4, 4, 2))

    static, state = stepped(net, x)

    assert static.num_shared == kernel.size + 3
    expected = lax_conv(x, kernel) + jnp.asarray([1.0, 2.0, 3.0])
    np.testing.assert_allclose(outputs(static, state), expected, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- #
# The arithmetic, against jax.lax
# --------------------------------------------------------------------------- #
WAYS: list[tuple[tuple[int, ...], int, tuple[int, ...], dict[str, Any]]] = [
    ((5, 5, 1), 2, (3, 3), {}),
    ((6, 5, 2), 3, (3, 3), {"stride": 2}),
    ((4, 4, 1), 1, (3, 3), {"padding": "same"}),
    ((7, 6, 2), 3, (3, 2), {"padding": "same", "stride": 2}),
    ((7, 6, 2), 3, (4, 3), {"padding": "same"}),  # an even kernel pads unevenly
    ((6, 6, 2), 2, (3, 3), {"padding": ((2, 0), (1, 3))}),
    ((7, 7, 1), 2, (3, 3), {"dilation": 2}),
    ((8, 3), 4, (3,), {"padding": ((2, 1),), "dilation": 2, "stride": 2}),
]


@pytest.mark.parametrize(("shape", "features", "kernel", "how"), WAYS)
def test_the_forward_pass_is_the_convolution_of_jax_lax(
    shape: tuple[int, ...], features: int, kernel: tuple[int, ...], how: dict[str, Any]
) -> None:
    x, weights = data(shape, features, kernel)
    conv = Conv(features, kernel, bias=False, init=px.init.array(weights), **how)

    static, state = stepped(network(conv, shape), x)

    expected = np.asarray(lax_conv(x, weights, **how))
    assert static.output_shape == expected.shape
    np.testing.assert_allclose(outputs(static, state), expected, rtol=1e-4, atol=1e-5)


def test_one_integer_is_used_for_every_spatial_axis() -> None:
    x, weights = data((6, 6, 1), 2, (3, 3))
    conv = Conv(2, 3, stride=2, bias=False, init=px.init.array(weights))

    static, state = stepped(network(conv, (6, 6, 1)), x)

    expected = np.asarray(lax_conv(x, weights, stride=2))
    np.testing.assert_allclose(outputs(static, state), expected, rtol=1e-4, atol=1e-5)


def trained(conv: Conv, shape: tuple[int, ...]) -> type[px.Network[None]]:
    return network(
        conv,
        shape,
        forward=px.policies.Forward(conn=sw.LinearForward(), unit=sw.WeightedSum()),
        backward=px.policies.Backward(conn=sw.SendGrad(), unit=sw.KeepGrad()),
        loss=sw.SquaredError(),
        optimizer=px.optim.sgd(LR, sw.GRAD),
        extra_unit_fields=(sw.GRAD, sw.SEED),
        batch_reduction=px.policies.MeanFloatFirstRest(),
    )


def kernel_of(state: Any, like: np.ndarray) -> np.ndarray:
    """The convolution's kernel, which is the first block of the store."""
    return np.asarray(state.shared["weight"])[: like.size].reshape(like.shape)


@pytest.mark.parametrize(
    "how", [{}, {"padding": "same"}, {"padding": "same", "stride": 2}]
)
def test_sgd_takes_the_gradient_of_the_convolution(how: dict[str, Any]) -> None:
    shape, features, kernel = (6, 5, 2), 3, (3, 3)
    x, weights = data(shape, features, kernel)
    target = np.asarray(lax_conv(x, 0.5 * weights, **how))
    conv = Conv(features, kernel, bias=False, init=px.init.array(weights), **how)

    def loss(w: Any) -> Any:
        return 0.5 * jnp.sum((lax_conv(x, w, **how) - target) ** 2)

    expected = jnp.asarray(weights)
    for _ in range(2):
        expected = expected - LR * jax.grad(loss)(expected)

    _, state = stepped(trained(conv, shape), x, target, steps=2)

    np.testing.assert_allclose(
        kernel_of(state, weights), np.asarray(expected), rtol=2e-4, atol=1e-5
    )


# --------------------------------------------------------------------------- #
# A kernel entry removed and grown back
# --------------------------------------------------------------------------- #
class Heavier:
    per = "weight"

    def predicate(self, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] > 0.5


def test_pruning_per_weight_removes_a_kernel_entry_at_every_position() -> None:
    shape, features, kernel = (5, 5, 2), 2, (3, 3)
    x, weights = data(shape, features, kernel)
    removed = weights > 0.5
    assert 0 < removed.sum() < removed.size
    conv = Conv(
        features,
        kernel,
        padding="same",
        bias=False,
        init=px.init.array(weights),
        prune=px.policies.Prune(conn=Heavier()),
    )

    static, state = stepped(network(conv, shape), x, steps=2)

    # The second step ran on the kernel with those entries gone.
    masked = np.where(removed, 0.0, weights)
    expected = np.asarray(lax_conv(x, masked, padding="same"))
    np.testing.assert_allclose(outputs(static, state), expected, rtol=1e-4, atol=1e-5)


def test_a_removed_kernel_entry_is_grown_back_where_it_was() -> None:
    shape, features, kernel = (5, 5, 2), 2, (3, 3)
    x, weights = data(shape, features, kernel)
    rule = growth.rule(proposals_per_proposer=weights.size)
    conv = Conv(
        features,
        kernel,
        padding="same",
        bias=False,
        init=px.init.array(weights),
        prune=px.policies.Prune(conn=Heavier()),
        grow=px.policies.Grow(conn=rule),
    )
    net = network(conv, shape)
    before = live(net.build(KEY)[1])

    static, state = stepped(net, x, steps=2)

    # Removed and grown back at zero in the first step: every tap is there
    # again, the ones the padding left out still left out.
    assert live(state) == before
    masked = np.where(weights > 0.5, 0.0, weights)
    np.testing.assert_array_equal(kernel_of(state, weights), masked)
    expected = np.asarray(lax_conv(x, masked, padding="same"))
    np.testing.assert_allclose(outputs(static, state), expected, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- #
# What is refused
# --------------------------------------------------------------------------- #
def refused(conv: Conv, shape: tuple[int, ...]) -> str:
    with pytest.raises((ShapeError, BuildError)) as error:
        network(conv, shape).build(KEY)
    return str(error.value)


def test_a_handle_with_no_spatial_axis_is_refused() -> None:
    message = refused(Conv(2, 3), (5,))

    assert "spatial axes and then channels" in message and "Dense" in message


@pytest.mark.parametrize("name", ["kernel_size", "stride", "dilation"])
def test_one_value_is_given_for_each_spatial_axis(name: str) -> None:
    given = {"kernel_size": 3, name: (2, 2, 2)}

    message = refused(Conv(2, **given), (6, 6, 1))

    assert f"{name}=(2, 2, 2), 3 values" in message and "2 spatial axes" in message


def test_a_kernel_that_does_not_fit_is_refused() -> None:
    message = refused(Conv(2, 5), (4, 4, 1))

    assert "has no window that fits a handle of shape (4, 4, 1)" in message


@pytest.mark.parametrize("padding", ["circular", ((1, 1),), ((1, -1), (0, 0))])
def test_padding_is_valid_same_or_pairs(padding: Any) -> None:
    message = refused(Conv(2, 3, padding=padding), (6, 6, 1))

    assert '"valid", "same", or a (low, high) pair' in message


def test_a_shared_convolution_grows_weights_and_not_pairs() -> None:
    conv = Conv(2, 3, grow=px.policies.Grow(conn=growth.Pairs()))

    assert "in a layer that shares weights" in refused(conv, (5, 5, 1))


# --------------------------------------------------------------------------- #
# Run as one tensor operation: `hint=px.Hint(format=px.Format.DENSE)`
# --------------------------------------------------------------------------- #
DENSE = px.Hint(format=px.Format.DENSE)


def test_a_dense_convolution_has_no_rows_and_one_kernel() -> None:
    static, state = network(Conv(2, 3, padding="same", hint=DENSE), (5, 5, 1)).build(
        KEY
    )

    assert live(state) == 0 and static.num_shared == 0
    kernel, bias = static.dense
    assert kernel.path == ("conv", "weight") and kernel.conv is not None
    assert kernel.conv.padding == ((1, 1), (1, 1)) and kernel.conv.stride == (1, 1)
    assert (kernel.src_shape, kernel.dst_shape) == ((5, 5, 1), (5, 5, 2))
    assert kernel.weight_shape == (3, 3, 1, 2)
    assert bias.conv is None and bias.weight_shape == (2,)
    assert np.asarray(state.dense[0]["weight"]).shape == (3, 3, 1, 2)


@pytest.mark.parametrize(("shape", "features", "kernel", "how"), WAYS)
def test_a_dense_convolution_is_the_convolution_of_jax_lax(
    shape: tuple[int, ...], features: int, kernel: tuple[int, ...], how: dict[str, Any]
) -> None:
    x, weights = data(shape, features, kernel)
    conv = Conv(
        features, kernel, bias=False, init=px.init.array(weights), hint=DENSE, **how
    )

    static, state = stepped(network(conv, shape), x)

    expected = np.asarray(lax_conv(x, weights, **how))
    np.testing.assert_allclose(outputs(static, state), expected, rtol=1e-4, atol=1e-5)


def two_convolutions(hint: px.Hint | None) -> type[px.Network[None]]:
    """A strided convolution with same padding, then a valid one, with biases."""

    class Topology(pxl.Module):
        def setup(self) -> None:
            self.first = Conv(3, 3, stride=2, padding="same", hint=hint)
            self.second = Conv(2, 2, hint=hint)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.second(self.first(x))

    fields = {
        "topology": Topology(),
        "input_shape": (7, 6, 2),
        "forward": px.policies.Forward(conn=sw.LinearForward(), unit=sw.WeightedSum()),
        "backward": px.policies.Backward(conn=sw.SendGrad(), unit=sw.KeepGrad()),
        "loss": sw.SquaredError(),
        "optimizer": px.optim.adam(LR, sw.GRAD),
        "extra_unit_fields": (sw.GRAD, sw.SEED),
        "batch_reduction": px.policies.MeanFloatFirstRest(),
    }
    return type("Net", (px.Network,), fields)


@pytest.mark.parametrize("batch", [None, 2])
def test_dense_convolutions_train_as_the_same_convolutions_on_rows(
    batch: int | None,
) -> None:
    """Three Adam steps: the kernels, the biases and Adam's moments agree."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(7, 6, 2)).astype(np.float32)
    target = rng.normal(size=(3, 2, 2)).astype(np.float32)
    if batch is not None:
        x, target = np.stack([x] * batch), np.stack([target] * batch)
    given = px.StepInputs(inputs=jnp.asarray(x), targets=jnp.asarray(target))

    def train(hint: px.Hint | None) -> tuple[Any, Any, list[float]]:
        net = two_convolutions(hint)
        static, state = net.build(KEY)
        step = px.make_step(net, static, batch_size=batch)
        losses = []
        for _ in range(3):
            result = step(state, given)
            state = result.state
            losses.append(float(np.mean(result.loss)))
        return static, state, losses

    static, dense, dense_losses = train(DENSE)
    _, rows, rows_losses = train(None)

    np.testing.assert_allclose(dense_losses, rows_losses, rtol=1e-4, atol=1e-6)
    # On rows the store holds the four blocks one after another, in the order the
    # dense blocks are listed.
    start = 0
    for block, arrays in zip(static.dense, dense.dense, strict=True):
        size = int(np.prod(block.weight_shape))
        for name in ("weight", "opt/m", "opt/v"):
            held = np.asarray(rows.shared[name])[start : start + size]
            np.testing.assert_allclose(
                np.asarray(arrays[name]).reshape(-1),
                held,
                rtol=2e-4,
                atol=1e-6,
                err_msg=f"{block.path} {name}",
            )
        start += size


def test_a_convolution_with_a_weight_for_every_tap_is_not_run_dense() -> None:
    with pytest.raises(BuildError, match="one tensor operation with one kernel"):
        Conv(2, 3, shared=False, hint=DENSE)


def test_a_dense_convolution_is_not_pruned_yet() -> None:
    conv = Conv(2, 3, hint=DENSE, prune=px.policies.Prune(conn=Heavier()))

    message = refused(conv, (5, 5, 1))

    assert "pruning in a dense layer (by masking) is not built yet" in message
