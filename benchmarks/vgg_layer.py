r"""One VGG-sized convolution hinted DENSE: does a batched step fit, and what it costs.

The acceptance check of card `dense-format`: a layer of 32 x 32 x 64 inputs to 64
features, 3 x 3, "same" padding, at batch 128, run as one native convolution. A dense
head of 10 outputs and softmax cross-entropy follow it, trained with SGD on random
data. The same network as one jitted JAX step, its state donated, is timed beside it.

    XLA_PYTHON_CLIENT_PREALLOCATE=false .venv-cuda13/bin/python benchmarks/vgg_layer.py

Prints one line of JSON per implementation: the peak device memory over the run, the
compiled step's own memory analysis, and the step time.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import plastax as px
import plastax.layers as pxl

GRAD = px.UnitField[np.float32]("grad")
SEED = px.UnitField[np.float32]("seed")
DENSE = px.Hint(format=px.Format.DENSE)


class WeightedSum(px.policies.ForwardConnPolicy):
    """A connection sends its weight times its source's activation."""

    linear_input = px.ACTIVATION

    def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        """The weighted input."""
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]


class Sum(px.policies.ForwardUnitPolicy):
    """A unit's activation is the sum of what it receives."""

    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        """Write the sum."""
        return px.UnitWrite.of((px.ACTIVATION, acc))


class ReluSum(Sum):
    """A ReLU of the sum."""

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        """Write the rectified sum."""
        return px.UnitWrite.of((px.ACTIVATION, jnp.maximum(acc, 0.0)))


class SendGrad(px.policies.BackwardConnPolicy):
    """A connection sends its weight times its destination's gradient."""

    linear_input = GRAD

    def map(self, u: Any, src: Any, dst: Any, c: Any, cid: Any, g: Any) -> Any:
        """The weighted gradient."""
        return c[px.WEIGHT, cid] * u[GRAD, dst]


class Grad(px.policies.BackwardUnitPolicy):
    """A unit's gradient is the sum of what it receives, and its seed."""

    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        """Write the gradient."""
        return px.UnitWrite.of((GRAD, acc + u[SEED, i]))


class ReluGrad(Grad):
    """The gradient through a ReLU."""

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        """Write the gradient where the unit is on."""
        on = (u[px.ACTIVATION, i] > 0.0).astype(jnp.float32)
        return px.UnitWrite.of((GRAD, (acc + u[SEED, i]) * on))


def network(features: int, lr: float) -> type[px.Network[None]]:
    """The VGG-sized convolution and a dense head of 10, both hinted DENSE."""
    relu = {
        "forward": px.policies.Forward(conn=WeightedSum(), unit=ReluSum()),
        "backward": px.policies.Backward(conn=SendGrad(), unit=ReluGrad()),
    }

    class Layer(pxl.Module):
        def setup(self) -> None:
            self.conv = pxl.Conv(features, 3, padding="same", hint=DENSE, **relu)
            self.head = pxl.Dense(10, hint=DENSE)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.head(self.conv(x).flatten())

    class Net(px.Network[None]):
        topology = Layer()
        input_shape = (32, 32, 64)
        forward = px.policies.Forward(conn=WeightedSum(), unit=Sum())
        backward = px.policies.Backward(conn=SendGrad(), unit=Grad())
        loss = px.policies.SoftmaxCrossEntropyLossPolicy(seed_field=SEED)
        optimizer = px.optim.sgd(lr, GRAD)
        extra_unit_fields = (GRAD, SEED)
        batch_reduction = px.policies.MeanFloatFirstRest()

    return Net


def peak_bytes() -> int:
    """The device's peak memory in use so far, or -1 when it does not say."""
    stats = jax.devices()[0].memory_stats() or {}
    return int(stats.get("peak_bytes_in_use", -1))


def analysis(compiled: Any) -> dict[str, int]:
    """The compiled step's own memory: arguments, outputs, temporaries."""
    m = compiled.memory_analysis()
    if m is None:
        return {}
    return {
        "argument_bytes": int(m.argument_size_in_bytes),
        "output_bytes": int(m.output_size_in_bytes),
        "temp_bytes": int(m.temp_size_in_bytes),
        "alias_bytes": int(m.alias_size_in_bytes),
    }


def timed(run: Any, steps: int) -> float:
    """One call to warm up, then the mean of `steps` more, in ms.

    The step is compiled before this (`lower(...).compile()`), so no call here
    traces or compiles.
    """
    run()
    t0 = time.perf_counter()
    for _ in range(steps):
        run()
    return 1e3 * (time.perf_counter() - t0) / steps


def run_plastax(args: argparse.Namespace, x: Any, y: Any) -> dict[str, Any]:
    """The plastax network, batched."""
    net = network(args.features, args.lr)
    static, state = net.build(jax.random.key(0))
    step = px.make_step(net, static, batch_size=args.batch)
    given = px.StepInputs(inputs=x, targets=y)
    compiled = step.lower(state, given).compile()
    holder = {"state": state, "loss": None}

    def run() -> None:
        result = step(holder["state"], given)
        holder["state"], holder["loss"] = result.state, result.loss
        jax.block_until_ready(holder["state"])

    ms = timed(run, args.steps)
    return {
        "dense_blocks": len(static.dense),
        "row_slots": int(sum(static.level_capacities)),
        "units": static.num_units,
        "ms_per_step": round(ms, 3),
        "loss": float(holder["loss"]),
        **analysis(compiled),
    }


def run_jax(args: argparse.Namespace, x: Any, y: Any) -> dict[str, Any]:
    """The same network as one jitted JAX step, its state donated."""
    k1, k2 = jax.random.split(jax.random.key(0))
    fan_in = 3 * 3 * 64
    params = {
        "w": jax.random.normal(k1, (3, 3, 64, args.features)) / np.sqrt(fan_in),
        "b": jnp.zeros((args.features,)),
        "v": jax.random.normal(k2, (32 * 32 * args.features, 10))
        / np.sqrt(32 * 32 * args.features),
        "c": jnp.zeros((10,)),
    }

    def loss(p: Any, x: Any, y: Any) -> Any:
        h = jax.lax.conv_general_dilated(
            x, p["w"], (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
        )
        h = jnp.maximum(h + p["b"], 0.0).reshape(x.shape[0], -1)
        logits = h @ p["v"] + p["c"]
        return -jnp.mean(jnp.sum(y * jax.nn.log_softmax(logits), axis=-1))

    def step(p: Any, x: Any, y: Any) -> Any:
        value, g = jax.value_and_grad(loss)(p, x, y)
        return jax.tree.map(lambda a, b: a - args.lr * b, p, g), value

    jitted = jax.jit(step, donate_argnums=0)
    compiled = jitted.lower(params, x, y).compile()
    holder = {"p": params, "loss": None}

    def run() -> None:
        holder["p"], holder["loss"] = jitted(holder["p"], x, y)
        jax.block_until_ready(holder["p"])

    ms = timed(run, args.steps)
    return {
        "ms_per_step": round(ms, 3),
        "loss": float(holder["loss"]),
        **analysis(compiled),
    }


def main() -> None:
    """Run one implementation and print its line of JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--impl", choices=("plastax", "jax"), default="plastax")
    parser.add_argument("--features", type=int, default=64)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.01)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((args.batch, 32, 32, 64)), jnp.float32)
    y = jax.nn.one_hot(jnp.asarray(rng.integers(0, 10, args.batch)), 10)
    run = run_plastax if args.impl == "plastax" else run_jax
    result = run(args, x, y)
    device = jax.devices()[0]
    print(
        json.dumps(
            {
                "impl": args.impl,
                "device": f"{device.platform}:{device.device_kind}",
                "batch": args.batch,
                "features": args.features,
                **result,
                "peak_bytes_in_use": peak_bytes(),
            }
        )
    )


if __name__ == "__main__":
    main()
