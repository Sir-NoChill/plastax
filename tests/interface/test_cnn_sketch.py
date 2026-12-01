"""The CNN of the design's sketch, small, against the same network as a pure function.

Plan `plans/20261201T000257Z-residual-sum-and-max-pool.md` (workspace root), stage 3;
`docs/design/sketches/mnist_cnn_residual.py`. Two same-padded convolutions with ReLU,
the first's units added to the second's sum (`px.layers.Skip`, so the ReLU is over the
sum), a 2x2 max pool and a dense head. SGD on a squared error. Every weight after three
steps is that of `jax.grad` on the network written with `jax.lax`: for inputs with no
ties, the pooling's backward rule is the gradient of `reduce_window`.

On connection rows, and with every layer hinted `DENSE`: two native convolutions, an
elementwise skip, `reduce_window` and a matrix product, with no connection rows.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import Conv, Dense, MaxPool, Skip
from plastax.phases import build_batched_phases

from . import test_cnn as cnn
from . import test_max_pool as mp
from . import test_shared_weights as sw

KEY = jax.random.key(0)
LR = 0.05
STEPS = 3
DENSE = px.Hint(format=px.Format.DENSE)
# A pool is a tensor operation unless it is told a format; this one is rows.
ROWS = px.Hint(format=px.Format.COO)
HINTS = pytest.mark.parametrize("hint", [ROWS, DENSE], ids=["rows", "dense"])
SHAPE = (6, 6, 1)
FEATURES = 3
X = np.random.default_rng(0).normal(size=SHAPE).astype(np.float32)
TARGET = np.array([0.5, -1.0], np.float32)


class Sketch(pxl.Module):
    """conv -> relu -> [conv + skip] -> relu -> max pool -> dense."""

    def __init__(self, hint: px.Hint | None = ROWS) -> None:
        self.hint = hint

    def setup(self) -> None:
        hint = self.hint
        self.conv1 = Conv(FEATURES, 3, padding="same", hint=hint, **cnn.RELU)
        self.conv2 = Conv(FEATURES, 3, padding="same", hint=hint, **cnn.RELU)
        self.skip = Skip(hint=hint)
        self.pool = MaxPool(2, grad=sw.GRAD, hint=hint)
        self.head = Dense(2, hint=hint)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        h1 = self.conv1(x)  # (6, 6, 3)
        h2 = self.skip(h1, self.conv2(h1))  # relu(conv2(h1) + h1)
        return self.head(self.pool(h2).flatten())  # (3, 3, 3) -> (27,) -> (2,)


def forward(p: dict[str, Any], x: Any) -> Any:
    def conv(h: Any, name: str) -> Any:
        out = jax.lax.conv_general_dilated(
            h[None],
            p[f"{name}.weight"],
            (1, 1),
            "SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )[0]
        return out + p[f"{name}.bias_weight"]

    h1 = jnp.maximum(conv(jnp.asarray(x), "conv1"), 0.0)
    h2 = jnp.maximum(conv(h1, "conv2") + h1, 0.0)
    pooled = jax.lax.reduce_window(
        h2, -jnp.inf, jax.lax.max, (2, 2, 1), (2, 2, 1), "VALID"
    )
    return p["head.weight"] @ pooled.reshape(-1) + p["head.bias_weight"]


def loss(p: dict[str, Any], x: Any) -> Any:
    return 0.5 * jnp.sum((forward(p, x) - TARGET) ** 2)


SHAPES = {
    "conv1.weight": (3, 3, 1, FEATURES),
    "conv1.bias_weight": (FEATURES,),
    "conv2.weight": (3, 3, FEATURES, FEATURES),
    "conv2.bias_weight": (FEATURES,),
    "head.weight": (2, 3 * 3 * FEATURES),
    "head.bias_weight": (2,),
}


def test_the_network_on_rows_has_a_row_per_tap_and_dense_it_has_none() -> None:
    static_r, state_r = mp.network(Sketch(), SHAPE).build(KEY)
    static_d, state_d = mp.network(Sketch(DENSE), SHAPE).build(KEY)

    # A 3x3 window on a 6x6 grid with one ring of padding: 16 whole windows, 16 of 6
    # taps, 4 of 4. Each convolution has that many taps for each pair of channels and
    # a bias for each unit; the skip has a connection for each unit of the second;
    # the pool one for each unit it reads; the head 27 sources and a bias, twice.
    taps = 16 * 9 + 16 * 6 + 4 * 4
    units = 6 * 6 * FEATURES
    convs = taps * FEATURES + units + taps * FEATURES * FEATURES + units
    assert mp.live(state_r) == convs + units + units + 2 * 27 + 2
    assert mp.live(state_d) == 0
    assert [block.path for block in static_d.dense] == [
        ("conv1", "weight"),
        ("conv1", "bias_weight"),
        ("conv2", "weight"),
        ("conv2", "bias_weight"),
        ("skip", "weight"),
        ("pool", "weight"),
        ("head", "weight"),
        ("head", "bias_weight"),
    ]
    assert static_r.dense == ()


@HINTS
def test_the_outputs_are_those_of_the_pure_function(hint: Any) -> None:
    net = mp.network(Sketch(hint), SHAPE)
    static, state = net.build(KEY)
    p = {k: jnp.asarray(v) for k, v in mp.parameters(net, static, state).items()}
    assert {name: value.shape for name, value in p.items()} == SHAPES

    result = px.make_step(net, static)(
        state, px.StepInputs(inputs=jnp.asarray(X), targets=jnp.asarray(TARGET))
    )

    ids = np.asarray(static.output_ids)
    out = np.asarray(result.state.units["activation"])[ids]
    np.testing.assert_allclose(out, np.asarray(forward(p, X)), rtol=1e-4, atol=1e-5)


@HINTS
@pytest.mark.parametrize("batch", [None, 2])
def test_three_sgd_steps_are_those_of_the_pure_function(
    hint: Any, batch: int | None
) -> None:
    net = mp.network(Sketch(hint), SHAPE)
    static, state = net.build(KEY)
    before = {k: jnp.asarray(v) for k, v in mp.parameters(net, static, state).items()}
    expected = dict(before)
    for _ in range(STEPS):
        grads = jax.grad(loss)(expected, X)
        expected = {k: expected[k] - LR * grads[k] for k in expected}

    static, state = mp.stepped(net, X, TARGET, batch)

    got = mp.parameters(net, static, state)
    assert set(got) == set(SHAPES)
    for name, value in expected.items():
        # Every layer is trained, the first through the skip and through the pool.
        assert not np.allclose(np.asarray(before[name]), np.asarray(value)), name
        np.testing.assert_allclose(
            got[name], np.asarray(value), rtol=2e-4, atol=1e-5, err_msg=name
        )


# --------------------------------------------------------------------------- #
# A batched pass that is products for some layers and per connection for others
# --------------------------------------------------------------------------- #
def batched(net: Any, layout: str) -> dict[str, np.ndarray]:
    static, state = net.build(KEY)
    step = px.make_step(net, static, batch_size=2, layout=layout)
    given = px.StepInputs(
        inputs=jnp.asarray(np.stack([X, 0.5 * X])),
        targets=jnp.asarray(np.stack([TARGET, -TARGET])),
    )
    for _ in range(STEPS):
        state = step(state, given).state
    return mp.parameters(net, static, state)


@pytest.mark.parametrize("pool", [ROWS, DENSE], ids=["pool_on_rows", "pool_dense"])
def test_a_pass_with_a_pool_still_runs_its_other_layers_as_products(pool: Any) -> None:
    class Mixed(Sketch):
        def setup(self) -> None:
            super().setup()
            self.pool = MaxPool(2, grad=sw.GRAD, hint=pool)

    net = mp.network(Mixed(ROWS), SHAPE)
    static, _ = net.build(KEY)

    # The convolutions, the skip and the head are on rows and are products; the
    # pool is not one, on rows or dense. Both passes are built over the batch.
    phases = build_batched_phases(net, static, engine="xla")
    assert phases.csr_forward is not None and phases.csr_backward is not None


@pytest.mark.parametrize("pool", [ROWS, DENSE], ids=["pool_on_rows", "pool_dense"])
@pytest.mark.parametrize("layout", ["triton", "csr"])
def test_the_mixed_pass_trains_as_the_pass_run_sample_by_sample(
    layout: str, pool: Any
) -> None:
    class Mixed(Sketch):
        def setup(self) -> None:
            super().setup()
            self.pool = MaxPool(2, grad=sw.GRAD, hint=pool)

    # "edge_list" runs every sample on the edge list; "triton" is the XLA product
    # off an NVIDIA GPU, and "csr" the cuSPARSE one.
    expected = batched(mp.network(Mixed(ROWS), SHAPE), "edge_list")

    got = batched(mp.network(Mixed(ROWS), SHAPE), layout)

    for name, value in expected.items():
        np.testing.assert_allclose(got[name], value, rtol=1e-4, atol=1e-6, err_msg=name)
