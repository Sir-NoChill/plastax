"""Optimizers on a shared layer, against optax, at the size of an MNIST image.

The network reads a 28 x 28 image as 28 rows of 28 pixels. One shared `Dense`
applies the same 16 x 28 kernel (and the same 16 biases) to every row, a `tanh`
follows, and a private `Dense` reads all 448 hidden units into 10 outputs. The
same network is written as a pure function and trained with optax; after several
batched steps every weight of both must agree.

Images are MNIST's when the IDX cache is present (as for `test_optim.py`) and
random values of the same shape otherwise, so the test always runs.
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import Dense

# Among the long tests, with the other comparisons against optax.
pytestmark = pytest.mark.slow

ROWS, COLS, HIDDEN, CLASSES, BATCH, STEPS = 28, 28, 16, 10, 8, 5
GRAD = px.UnitField[np.float32]("grad")
SEED = px.UnitField[np.float32]("seed")
_RAW = Path("/tmp/data/MNIST/raw")


def _images() -> tuple[np.ndarray, np.ndarray]:
    """`STEPS` batches of images in [0, 1] and one-hot targets."""
    n = STEPS * BATCH
    rng = np.random.default_rng(0)
    images, labels = (
        _RAW / "train-images-idx3-ubyte.gz",
        _RAW / "train-labels-idx1-ubyte.gz",
    )
    if images.exists() and labels.exists():
        with gzip.open(images) as f:
            x = np.frombuffer(f.read(), np.uint8, offset=16)[: n * ROWS * COLS]
        with gzip.open(labels) as f:
            y = np.frombuffer(f.read(), np.uint8, offset=8)[:n]
        x = x.reshape(n, ROWS, COLS).astype(np.float32) / 255.0
    else:
        x = rng.uniform(0.0, 1.0, (n, ROWS, COLS)).astype(np.float32)
        y = rng.integers(0, CLASSES, n)
    targets = np.eye(CLASSES, dtype=np.float32)[y]
    return x.reshape(STEPS, BATCH, ROWS, COLS), targets.reshape(STEPS, BATCH, CLASSES)


def _params() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1)
    return {
        "w1": rng.normal(0, 0.2, (HIDDEN, COLS)).astype(np.float32),
        "b1": rng.normal(0, 0.1, (HIDDEN,)).astype(np.float32),
        "w2": rng.normal(0, 0.05, (CLASSES, ROWS * HIDDEN)).astype(np.float32),
        "b2": rng.normal(0, 0.1, (CLASSES,)).astype(np.float32),
    }


def _loss(p: dict[str, jax.Array], x: jax.Array, t: jax.Array) -> jax.Array:
    """The batch mean of half the squared error."""
    hidden = jnp.tanh(jnp.einsum("jc,brc->brj", p["w1"], x) + p["b1"])
    out = hidden.reshape(x.shape[0], -1) @ p["w2"].T + p["b2"]
    return jnp.mean(0.5 * jnp.sum((out - t) ** 2, axis=-1))


class WeightedSum(px.policies.ForwardConnPolicy):
    linear_input = px.ACTIVATION

    def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]


class Identity(px.policies.ForwardUnitPolicy):
    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


class Tanh(Identity):
    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, jnp.tanh(acc)))


class SendGrad(px.policies.BackwardConnPolicy):
    linear_input = GRAD

    def map(self, u: Any, src: Any, dst: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[GRAD, dst]


class KeepGrad(px.policies.BackwardUnitPolicy):
    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((GRAD, acc + u[SEED, i]))


class TanhGrad(KeepGrad):
    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        a = u[px.ACTIVATION, i]
        return px.UnitWrite.of((GRAD, (acc + u[SEED, i]) * (1.0 - a * a)))


class SquaredError(px.policies.LossPolicy):
    seed_field = SEED

    def calculate_loss(self, u: Any, outputs: Any, targets: Any, g: Any) -> Any:
        diff = u.gather(px.ACTIVATION, outputs) - targets
        return 0.5 * jnp.sum(diff * diff), diff


def _network(optimizer: Any, p: dict[str, np.ndarray]) -> type[px.Network[None]]:
    send, conn = SendGrad(), WeightedSum()

    class Rows(pxl.Module):
        def setup(self) -> None:
            self.rows = Dense(
                HIDDEN,
                shared=True,
                init=px.init.array(p["w1"]),
                bias_init=px.init.array(p["b1"]),
                forward=px.policies.Forward(conn=conn, unit=Tanh()),
                backward=px.policies.Backward(conn=send, unit=TanhGrad()),
            )
            self.head = Dense(
                CLASSES,
                init=px.init.array(p["w2"]),
                bias_init=px.init.array(p["b2"]),
            )

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.head(self.rows(x).reshape(ROWS * HIDDEN))

    class Net(px.Network[None]):
        topology = Rows()
        input_shape = (ROWS, COLS)
        forward = px.policies.Forward(conn=conn, unit=Identity())
        backward = px.policies.Backward(conn=send, unit=KeepGrad())
        loss = SquaredError()
        extra_unit_fields = (GRAD, SEED)
        batch_reduction = px.policies.MeanFloatFirstRest()

    return type("Net", (Net,), {"optimizer": optimizer})


def _trained(net: type[px.Network[None]]) -> dict[str, np.ndarray]:
    """Train `net` on the batches and read its four arrays back."""
    xs, ts = _images()
    static, state = net.build(jax.random.key(0))
    step = px.make_step(net, static, batch_size=BATCH)
    for x, t in zip(xs, ts, strict=True):
        state = step(
            state, px.StepInputs(inputs=jnp.asarray(x), targets=jnp.asarray(t))
        ).state

    # The store holds the shared layer's kernel and then its biases, block after
    # block. The head's weights are read back by their ends.
    store = np.asarray(state.shared["weight"])
    head = net.topology.head
    out = {"w1": store[: HIDDEN * COLS].reshape(HIDDEN, COLS)}
    out["b1"] = store[HIDDEN * COLS : HIDDEN * COLS + HIDDEN]
    for name, layer, shape in (
        ("w2", head.weight, (CLASSES, ROWS * HIDDEN)),
        ("b2", head.bias_weight, (CLASSES,)),
    ):
        read = px.inspect.connections(net, (static, state), layer)
        order = np.lexsort((read.src, read.dst))  # by destination, then source
        out[name] = read.field(px.WEIGHT)[order].reshape(shape)
    assert static.num_shared == HIDDEN * COLS + HIDDEN
    return out


@pytest.mark.parametrize(
    ("make", "reference"),
    [
        (lambda: px.optim.sgd(0.05, GRAD), optax.sgd(0.05)),
        (lambda: px.optim.momentum(0.05, 0.9, GRAD), optax.sgd(0.05, momentum=0.9)),
        (lambda: px.optim.adam(0.01, GRAD), optax.adam(0.01)),
        (lambda: px.optim.rmsprop(0.01, GRAD), optax.rmsprop(0.01)),
    ],
    ids=["sgd", "momentum", "adam", "rmsprop"],
)
def test_a_shared_layer_trains_as_the_same_network_in_optax(
    make: Any, reference: optax.GradientTransformation
) -> None:
    initial = _params()
    got = _trained(_network(make(), initial))

    params = {k: jnp.asarray(v) for k, v in initial.items()}
    opt_state = reference.init(params)
    xs, ts = _images()
    for x, t in zip(xs, ts, strict=True):
        grads = jax.grad(_loss)(params, jnp.asarray(x), jnp.asarray(t))
        updates, opt_state = reference.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

    for name, want in params.items():
        np.testing.assert_allclose(
            got[name], np.asarray(want), rtol=2e-3, atol=2e-5, err_msg=name
        )
        assert not np.allclose(got[name], initial[name]), f"{name} did not move"
