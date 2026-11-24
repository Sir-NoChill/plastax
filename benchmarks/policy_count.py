r"""Step time and compile time against the number of policies in one network.

A network may give its layers different policies; each policy is run over the
runs of its own layers (dispatch by the layout, no switch). This measures what
that costs: a dense network of fixed size is built with 1, 2 and 4 different
policies in every phase, assigned to the layers in turn, and timed against the
same network whose layers say nothing.

    uv run python benchmarks/policy_count.py                  # CPU
    UV_PROJECT_ENVIRONMENT=.venv-cuda13 \\
        uv run --frozen --extra cuda13 python benchmarks/policy_count.py   # GPU

Every policy computes the same thing (tanh units, a plain gradient step), so
the work per step is the same in every row and only the number of policies
differs. Two instances of one policy class are two policies to the engine.

Card `policy-dispatch`, stage 4 of the layer-policies plan (D10).
"""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import plastax as px
import plastax.layers as pxl
from plastax.phases import phase_scopes

GRAD = px.FieldSpec("grad", np.float32, 0.0)
SEED = px.FieldSpec("seed", np.float32, 0.0)
LR = 1e-3


class WeightedSum(px.policies.ForwardConnPolicy):
    """A connection sends its weight times its source's activation."""

    linear_input = px.ACTIVATION

    def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> jax.Array:
        """Weight times source activation."""
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]


class TanhSum(px.policies.ForwardUnitPolicy):
    """A unit is the tanh of the sum of what arrives."""

    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: jax.Array) -> px.UnitWrite:
        """Write the activation."""
        return px.UnitWrite.of((px.ACTIVATION, jnp.tanh(acc)))


class SendGrad(px.policies.BackwardConnPolicy):
    """A connection sends back its weight times its destination's gradient."""

    linear_input = GRAD

    def map(self, u: Any, src: Any, dst: Any, c: Any, cid: Any, g: Any) -> jax.Array:
        """Weight times destination gradient."""
        return c[px.WEIGHT, cid] * u[GRAD, dst]


class TanhGrad(px.policies.BackwardUnitPolicy):
    """The gradient at a tanh unit's pre-activation."""

    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: jax.Array) -> px.UnitWrite:
        """Write the gradient."""
        slope = 1.0 - u[px.ACTIVATION, i] ** 2
        return px.UnitWrite.of((GRAD, (acc + u[SEED, i]) * slope))


class GradientStep(px.policies.UpdateConnPolicy):
    """A plain gradient step on each weight."""

    def incoming(
        self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any
    ) -> px.ConnWrite:
        """Step the weight against its gradient."""
        step = LR * u[GRAD, dst] * u[px.ACTIVATION, src]
        return px.ConnWrite.of((px.WEIGHT, c[px.WEIGHT, cid] - step))

    def outgoing(
        self, u: Any, src: Any, dst: Any, c: Any, cid: Any, g: Any
    ) -> px.ConnWrite:
        """Write nothing."""
        return px.ConnWrite.of()


class SquaredError(px.policies.LossPolicy):
    """Half the squared error over the outputs."""

    seed_field = SEED

    def calculate_loss(
        self, u: Any, outputs: jax.Array, targets: jax.Array, g: Any
    ) -> tuple[jax.Array, jax.Array]:
        """The loss and its gradient at the outputs."""
        diff = u.gather(px.ACTIVATION, outputs) - targets
        return 0.5 * jnp.sum(diff * diff), diff


def network(width: int, depth: int, policies: int) -> type[px.Network[None]]:
    """A dense network whose layers take `policies` different policies in turn.

    Args:
        width: Units in each layer, and in the input.
        depth: Number of layers.
        policies: How many different policies each phase has: 0 for layers that
            say nothing and take the network's.

    Returns:
        The network class.
    """
    # One instance of each half per policy; an instance is a policy.
    kinds = [
        {
            "forward": px.policies.Forward(unit=TanhSum()),
            "backward": px.policies.Backward(unit=TanhGrad()),
            "update": px.policies.Update(conn=GradientStep()),
        }
        for _ in range(policies)
    ]

    class Stack(pxl.Module):
        def setup(self) -> None:
            for k in range(depth):
                own = kinds[k % policies] if policies else {}
                setattr(self, f"layer{k}", pxl.Dense(width, bias=False, **own))

        def __call__(self, x: pxl.Units) -> pxl.Units:
            for k in range(depth):
                x = getattr(self, f"layer{k}")(x)
            return x

    # The network's own policies are the first kind's, so that a network with
    # `policies` kinds has exactly that many and no more.
    first = kinds[0] if kinds else None
    fields = {
        "topology": Stack(),
        "input_shape": (width,),
        "forward": px.policies.Forward(
            conn=WeightedSum(), unit=first["forward"].unit if first else TanhSum()
        ),
        "backward": px.policies.Backward(
            conn=SendGrad(), unit=first["backward"].unit if first else TanhGrad()
        ),
        "update": first["update"] if first else px.policies.Update(conn=GradientStep()),
        "loss": SquaredError(),
        "extra_unit_fields": (GRAD, SEED),
    }
    return type(f"Stack{policies}", (px.Network,), fields)


def measure(width: int, depth: int, policies: int, steps: int) -> dict[str, Any]:
    """Build, compile and time one network.

    Args:
        width: Units in each layer.
        depth: Number of layers.
        policies: Different policies per phase (see `network`).
        steps: Timed steps after the first.

    Returns:
        What was measured, by column name.
    """
    net = network(width, depth, policies)
    static, state = net.build(jax.random.key(0))
    scopes = phase_scopes(net, static)
    step = px.make_step(net, static)
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=width), jnp.float32)
    t = jnp.asarray(rng.normal(size=width), jnp.float32)
    inputs = px.StepInputs(inputs=x, targets=t)

    start = time.perf_counter()
    state = step(state, inputs).state
    jax.block_until_ready(state.units[px.ACTIVATION.name])
    first = time.perf_counter() - start

    times = []
    for _ in range(steps):
        start = time.perf_counter()
        state = step(state, inputs).state
        jax.block_until_ready(state.units[px.ACTIVATION.name])
        times.append(time.perf_counter() - start)
    return {
        "policies": "none on layers" if policies == 0 else str(policies),
        "unit policies": len(scopes.forward.units),
        "update policies": len(scopes.update_conn),
        "first step (s)": f"{first:.2f}",
        "step, median (ms)": f"{1e3 * statistics.median(times):.2f}",
        "step, min (ms)": f"{1e3 * min(times):.2f}",
    }


def main() -> None:
    """Run the benchmark and print a Markdown table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()

    connections = args.depth * args.width * args.width
    print(f"device: {jax.devices()[0]}; jax {jax.__version__}")
    print(
        f"{args.depth} dense layers of {args.width} units, {connections:,} "
        f"connections, streaming step; {args.steps} timed steps\n"
    )
    rows = [measure(args.width, args.depth, k, args.steps) for k in (0, 1, 2, 4)]
    header = list(rows[0])
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" for _ in header) + "|")
    for row in rows:
        print("| " + " | ".join(str(row[key]) for key in header) + " |")


if __name__ == "__main__":
    main()
