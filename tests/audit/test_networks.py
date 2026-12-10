"""Domain: whole networks, as a user would write them.

Two convolutional networks. The rule every test here comes back to is that a
network is the function its topology and policies describe: its outputs and its
weights after training are those of the same network written out by hand and
differentiated by `jax.grad`.

The convolutional networks are built. DeepR on a small MLP is not: its
specification is `tests/audit/not_built/test_networks.py`.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import Conv, Dense, MaxPool, Skip

from . import nets, policies, read
from .nets import DENSE, KEY, LR, ROWS, T2
from .policies import relu_units

f32 = np.float32
STEPS = 3


# --------------------------------------------------------------------------- #
# Two convolutional networks, and each as a pure function
# --------------------------------------------------------------------------- #
class Strided(pxl.Module):
    """conv (stride 2) -> relu -> conv -> relu -> dense, on connection rows."""

    def setup(self) -> None:
        self.conv1 = Conv(3, 3, stride=2, padding="same", **relu_units())  # (4, 4, 3)
        self.conv2 = Conv(4, 3, **relu_units())  # (2, 2, 4)
        self.head = Dense(2)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        return self.head(self.conv2(self.conv1(x)).flatten())


class Sketch(pxl.Module):
    """The CNN of `docs/design/sketches/mnist_cnn_residual.py`, small:
    conv -> relu -> [conv + skip] -> relu -> max pool -> dense.
    """

    def __init__(self, hint: px.Hint, pool: px.Hint | None = None) -> None:
        self.hint = hint
        self.pool_hint = hint if pool is None else pool

    def setup(self) -> None:
        hint = self.hint
        self.conv1 = Conv(3, 3, padding="same", hint=hint, **relu_units())
        self.conv2 = Conv(3, 3, padding="same", hint=hint, **relu_units())
        self.skip = Skip(hint=hint)
        self.pool = MaxPool(2, grad=policies.GRAD, hint=self.pool_hint)
        self.head = Dense(2, hint=hint)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        h1 = self.conv1(x)  # (6, 6, 3)
        h2 = self.skip(h1, self.conv2(h1))  # relu(conv2(h1) + h1)
        return self.head(self.pool(h2).flatten())  # (3, 3, 3) -> (27,) -> (2,)


def lax_conv(p: dict[str, Any], name: str, h: Any, stride: int, padding: str) -> Any:
    out = jax.lax.conv_general_dilated(
        h[None],
        p[f"{name}.weight"],
        (stride, stride),
        padding,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )[0]
    return out + p[f"{name}.bias_weight"]


def strided_by_hand(p: dict[str, Any], x: Any) -> Any:
    h = jnp.maximum(lax_conv(p, "conv1", jnp.asarray(x), 2, "SAME"), 0.0)
    h = jnp.maximum(lax_conv(p, "conv2", h, 1, "VALID"), 0.0)
    return p["head.weight"] @ h.reshape(-1) + p["head.bias_weight"]


def sketch_by_hand(p: dict[str, Any], x: Any) -> Any:
    h1 = jnp.maximum(lax_conv(p, "conv1", jnp.asarray(x), 1, "SAME"), 0.0)
    h2 = jnp.maximum(lax_conv(p, "conv2", h1, 1, "SAME") + h1, 0.0)
    pooled = jax.lax.reduce_window(
        h2, -jnp.inf, jax.lax.max, (2, 2, 1), (2, 2, 1), "VALID"
    )
    return p["head.weight"] @ pooled.reshape(-1) + p["head.bias_weight"]


@dataclasses.dataclass(frozen=True)
class Cnn:
    """A convolutional network and the same network written by hand.

    Attributes:
        topology: Makes the network's topology.
        input_shape: The shape of its input.
        by_hand: Its outputs as a function of its weights and an input.
        weights: The shape of each of its trained weights, by the name of its block.
        connections: How many connections it has.
    """

    topology: Callable[[], pxl.Module]
    input_shape: tuple[int, ...]
    by_hand: Callable[[dict[str, Any], Any], Any]
    weights: dict[str, tuple[int, ...]]
    connections: int

    def network(self, pool: px.Hint | None = None) -> type[px.Network[None]]:
        """The network: linear units unless a layer says otherwise, SGD on a
        squared error. `pool` replaces the hint of the sketch's pool.
        """
        topology = self.topology() if pool is None else Sketch(ROWS, pool)
        return nets.network(topology, self.input_shape, learns=True)

    @property
    def x(self) -> np.ndarray:
        return np.random.default_rng(0).normal(size=self.input_shape).astype(f32)

    def loss(self, p: dict[str, Any], x: Any) -> Any:
        return 0.5 * jnp.sum((self.by_hand(p, x) - T2) ** 2)


# conv1 of the strided network: same padding at stride 2 pads one row and one
# column of an 8x8 grid, so of its 16 windows 9 are whole, 6 have 6 taps and 1 has 4.
STRIDED_TAPS = 9 * 9 + 6 * 6 + 4
# A convolution of the sketch: a 3x3 window on a 6x6 grid with one ring of padding
# has 16 whole windows, 16 of 6 taps and 4 of 4.
SKETCH_TAPS = 16 * 9 + 16 * 6 + 4 * 4
SKETCH_UNITS = 6 * 6 * 3  # of each convolution
SKETCH_WEIGHTS = {
    "conv1.weight": (3, 3, 1, 3),
    "conv1.bias_weight": (3,),
    "conv2.weight": (3, 3, 3, 3),
    "conv2.bias_weight": (3,),
    "head.weight": (2, 27),
    "head.bias_weight": (2,),
}
CNNS = {
    "strided_on_rows": Cnn(
        Strided,
        (8, 8, 1),
        strided_by_hand,
        {
            "conv1.weight": (3, 3, 1, 3),
            "conv1.bias_weight": (3,),
            "conv2.weight": (3, 3, 3, 4),
            "conv2.bias_weight": (4,),
            "head.weight": (2, 16),
            "head.bias_weight": (2,),
        },
        # conv1: a tap for each of 3 features and a bias for each of 48 units;
        # conv2: 4 positions x 4 features x 27 taps and a bias each; the head: 16
        # sources and a bias for each of 2 outputs.
        3 * STRIDED_TAPS + 48 + 4 * 4 * 27 + 16 + 2 * 16 + 2,
    ),
    "sketch_on_rows": Cnn(
        lambda: Sketch(ROWS),
        (6, 6, 1),
        sketch_by_hand,
        SKETCH_WEIGHTS,
        # Each convolution: a tap for each pair of channels and a bias for each
        # unit; the skip: a connection for each unit of the second; the pool: one
        # for each unit it reads; the head: 27 sources and a bias, twice.
        (3 * SKETCH_TAPS + SKETCH_UNITS)
        + (3 * 3 * SKETCH_TAPS + SKETCH_UNITS)
        + SKETCH_UNITS
        + SKETCH_UNITS
        + 2 * 27
        + 2,
    ),
    # Every layer hinted DENSE: two native convolutions, an elementwise skip,
    # `reduce_window` and a matrix product, with no connection rows.
    "sketch_dense": Cnn(
        lambda: Sketch(DENSE), (6, 6, 1), sketch_by_hand, SKETCH_WEIGHTS, 0
    ),
}
EACH_CNN = pytest.mark.parametrize("cnn", CNNS.values(), ids=CNNS.keys())


def parameters(cnn: Cnn, net: Any, static: Any, state: Any) -> dict[str, np.ndarray]:
    """Every trained weight of a network, by the name of its block."""
    found = read.stored(net, static, state)
    if "head.weight" not in found:  # the head is on rows, a connection for each weight
        head = net.topology.head
        weight = px.inspect.connections(net, (static, state), head.weight)
        row = np.searchsorted(px.inspect.destinations(net, head.weight), weight.dst)
        col = np.searchsorted(px.inspect.sources(net, head.weight), weight.src)
        found["head.weight"] = np.zeros(cnn.weights["head.weight"], f32)
        found["head.weight"][row, col] = weight.field(px.WEIGHT)
        bias = px.inspect.connections(net, (static, state), head.bias_weight)
        found["head.bias_weight"] = bias.field(px.WEIGHT)[np.argsort(bias.dst)]
    return {name: found[name] for name in cnn.weights}


@EACH_CNN
def test_a_cnn_on_rows_has_a_connection_per_tap_and_dense_it_has_none(cnn: Cnn) -> None:
    net = cnn.network()

    assert px.inspect.num_connections(net, net.build(KEY)) == cnn.connections


@EACH_CNN
def test_the_outputs_of_a_cnn_are_those_of_the_network_written_by_hand(
    cnn: Cnn,
) -> None:
    net = cnn.network()
    static, state = net.build(KEY)
    p = {k: jnp.asarray(v) for k, v in parameters(cnn, net, static, state).items()}
    # A convolution has a weight for each kernel entry, however many taps use it.
    assert {name: value.shape for name, value in p.items()} == cnn.weights

    result = px.make_step(net, static, outputs=True)(
        state, px.StepInputs(inputs=jnp.asarray(cnn.x), targets=jnp.asarray(T2))
    )

    np.testing.assert_allclose(
        result.outputs, np.asarray(cnn.by_hand(p, cnn.x)), rtol=1e-4, atol=1e-5
    )


@EACH_CNN
@pytest.mark.parametrize("batch", [None, 2])
def test_three_sgd_steps_of_a_cnn_are_those_of_jax_grad_on_it_written_by_hand(
    cnn: Cnn, batch: int | None
) -> None:
    net = cnn.network()
    static, state = net.build(KEY)
    before = parameters(cnn, net, static, state)
    expected = {k: jnp.asarray(v) for k, v in before.items()}
    for _ in range(STEPS):
        grads = jax.grad(cnn.loss)(expected, cnn.x)
        expected = {k: expected[k] - LR * grads[k] for k in expected}

    # A batch of one sample twice: the mean gradient is the sample's.
    x = cnn.x if batch is None else np.stack([cnn.x] * batch)
    target = T2 if batch is None else np.stack([T2] * batch)
    step = px.make_step(net, static, batch_size=batch)
    given = px.StepInputs(inputs=jnp.asarray(x), targets=jnp.asarray(target))
    for _ in range(STEPS):
        state = step(state, given).state

    got = parameters(cnn, net, static, state)
    for name, value in expected.items():
        # Every layer is trained: in the sketch, the first through the skip and
        # through the pool. For inputs with no ties the pool's backward rule is
        # the gradient of `reduce_window`.
        assert not np.allclose(before[name], np.asarray(value)), name
        np.testing.assert_allclose(
            got[name], np.asarray(value), rtol=2e-4, atol=1e-5, err_msg=name
        )


@functools.cache
def trained_around_a_pool(layout: str, pool: px.Hint) -> dict[str, np.ndarray]:
    """The sketch's weights after three batched steps run in the given layout.

    Every layer is on rows but the pool, which has the hint `pool`. Kept, so that
    the pass run sample by sample is trained once for each pool.
    """
    cnn = CNNS["sketch_on_rows"]
    net = cnn.network(pool)
    run = nets.Run(net, batch=2, layout=layout)
    run.step(np.stack([cnn.x, 0.5 * cnn.x]), np.stack([T2, -T2]), STEPS)
    return parameters(cnn, net, *run.built)


@pytest.mark.parametrize("pool", [ROWS, DENSE], ids=["pool_on_rows", "pool_dense"])
@pytest.mark.parametrize("layout", ["triton", "csr"])
def test_a_batched_pass_that_is_products_around_a_pool_trains_as_sample_by_sample(
    layout: str, pool: px.Hint
) -> None:
    # The convolutions, the skip and the head are on rows and are run as sparse
    # products over the batch; the pool is not a product, on rows or dense.
    # "edge_list" runs every sample connection by connection; "triton" is the XLA
    # product off an NVIDIA GPU, and "csr" the cuSPARSE one.
    expected = trained_around_a_pool("edge_list", pool)

    for name, value in trained_around_a_pool(layout, pool).items():
        np.testing.assert_allclose(
            value, expected[name], rtol=1e-4, atol=1e-6, err_msg=name
        )
