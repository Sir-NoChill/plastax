"""A small convolutional network, trained, against the same network as a pure function.

Plan `plans/20261130T231655Z-shared-convolution.md` (workspace root), stage 5. Two
convolutions with ReLU and a dense head, stored as connection rows; SGD on a squared
error. Every weight after three steps is that of `jax.grad` on the network written with
`jax.lax.conv_general_dilated`. The sketch's residual sum and pooling are not built, so
the second convolution is strided where the sketch pools.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import Conv, Dense
from plastax.layers._growth import store_spans

from . import test_shared_weights as sw

KEY = jax.random.key(0)
LR = 0.05
STEPS = 3
SHAPE = (8, 8, 1)
X = np.random.default_rng(0).normal(size=SHAPE).astype(np.float32)
TARGET = np.array([0.5, -1.0], np.float32)


class ReluSum:
    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, jnp.maximum(acc, 0.0)))


class ReluGrad:
    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        on = (u[px.ACTIVATION, i] > 0.0).astype(jnp.float32)
        return px.UnitWrite.of((sw.GRAD, (acc + u[sw.SEED, i]) * on))


RELU = {
    "forward": px.policies.Forward(unit=ReluSum()),
    "backward": px.policies.Backward(unit=ReluGrad()),
}


class Cnn(pxl.Module):
    def setup(self) -> None:
        self.conv1 = Conv(3, 3, stride=2, padding="same", **RELU)  # (4, 4, 3)
        self.conv2 = Conv(4, 3, **RELU)  # (2, 2, 4)
        self.head = Dense(2)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        return self.head(self.conv2(self.conv1(x)).flatten())


def network() -> type[px.Network[None]]:
    fields = {
        "topology": Cnn(),
        "input_shape": SHAPE,
        "forward": px.policies.Forward(conn=sw.LinearForward(), unit=sw.WeightedSum()),
        "backward": px.policies.Backward(conn=sw.SendGrad(), unit=sw.KeepGrad()),
        "loss": sw.SquaredError(),
        "optimizer": px.optim.sgd(LR, sw.GRAD),
        "extra_unit_fields": (sw.GRAD, sw.SEED),
        "batch_reduction": px.policies.MeanFloatFirstRest(),
    }
    return type("Net", (px.Network,), fields)


SHAPES = {
    ("conv1", "weight"): (3, 3, 1, 3),
    ("conv1", "bias_weight"): (3,),
    ("conv2", "weight"): (3, 3, 3, 4),
    ("conv2", "bias_weight"): (4,),
}


def parameters(net: Any, static: Any, state: Any) -> dict[str, np.ndarray]:
    """Every weight of the network, read out of the store and the head's rows."""
    record = pxl.trace(net.topology, {"x": SHAPE})
    spans = {record.blocks[k].path: span for k, span in store_spans(record).items()}
    store = np.asarray(state.shared["weight"])
    read = {}
    for path, shape in SHAPES.items():
        first, count = spans[path]
        read[".".join(path)] = store[first : first + count].reshape(shape)
    head = px.inspect.connections(net, (static, state), net.topology.head)
    out = int(head.dst.min())
    weights = head.field(px.WEIGHT)
    bias = head.src == head.src.max()  # the unit that is always 1 is made last
    first_source = int(head.src[~bias].min())
    matrix = np.zeros((2, 16), np.float32)
    matrix[head.dst[~bias] - out, head.src[~bias] - first_source] = weights[~bias]
    read["head.weight"] = matrix
    read["head.bias_weight"] = weights[bias][np.argsort(head.dst[bias])]
    return read


def forward(p: dict[str, Any], x: Any) -> Any:
    def conv(h: Any, name: str, **how: Any) -> Any:
        out = jax.lax.conv_general_dilated(
            h[None],
            p[f"{name}.weight"],
            how.get("stride", (1, 1)),
            how.get("padding", "VALID"),
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )[0]
        return jnp.maximum(out + p[f"{name}.bias_weight"], 0.0)

    h = conv(jnp.asarray(x), "conv1", stride=(2, 2), padding="SAME")
    h = conv(h, "conv2")
    return p["head.weight"] @ h.reshape(-1) + p["head.bias_weight"]


def loss(p: dict[str, Any], x: Any) -> Any:
    return 0.5 * jnp.sum((forward(p, x) - TARGET) ** 2)


def test_the_network_has_a_connection_per_tap_and_a_weight_per_kernel_entry() -> None:
    static, state = network().build(KEY)

    live = int(sum((~np.asarray(bucket["dead"])).sum() for bucket in state.conns))
    # conv1: 16 positions x 3 features, a 3x3 window cut by the edges (same padding
    # at stride 2 pads one row and one column: 9 full windows, 6 of 6 taps, 1 of 4),
    # and a bias each; conv2: 4 positions x 4 features x 27 taps, and a bias each;
    # the head: 16 sources and a bias for each of 2 outputs.
    taps = 9 * 9 + 6 * 6 + 4
    assert live == 3 * taps + 48 + 4 * 4 * 27 + 16 + 2 * 16 + 2
    assert static.num_shared == 27 + 3 + 108 + 4


@pytest.mark.parametrize("batch", [None, 2])
def test_three_sgd_steps_are_those_of_the_pure_function(batch: int | None) -> None:
    net = network()
    static, state = net.build(KEY)
    expected = {k: jnp.asarray(v) for k, v in parameters(net, static, state).items()}
    for _ in range(STEPS):
        grads = jax.grad(loss)(expected, X)
        expected = {k: expected[k] - LR * grads[k] for k in expected}

    step = px.make_step(net, static, batch_size=batch)
    x = X if batch is None else np.stack([X] * batch)
    t = TARGET if batch is None else np.stack([TARGET] * batch)
    for _ in range(STEPS):
        state = step(
            state, px.StepInputs(inputs=jnp.asarray(x), targets=jnp.asarray(t))
        ).state

    got = parameters(net, static, state)
    for name, value in expected.items():
        np.testing.assert_allclose(
            got[name], np.asarray(value), rtol=2e-4, atol=1e-5, err_msg=name
        )


def test_the_outputs_are_those_of_the_pure_function() -> None:
    net = network()
    static, state = net.build(KEY)
    p = {k: jnp.asarray(v) for k, v in parameters(net, static, state).items()}

    result = px.make_step(net, static)(
        state, px.StepInputs(inputs=jnp.asarray(X), targets=jnp.asarray(TARGET))
    )

    ids = np.asarray(static.output_ids)
    out = np.asarray(result.state.units["activation"])[ids]
    np.testing.assert_allclose(out, np.asarray(forward(p, X)), rtol=1e-4, atol=1e-5)
