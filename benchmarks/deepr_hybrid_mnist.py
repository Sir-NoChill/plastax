r"""A DeepR layer that rewires itself inside a dense MLP, on MNIST.

784 inputs, a ReLU hidden layer, a second ReLU hidden layer that is the DeepR
layer, and 10 linear outputs; softmax cross-entropy on the batch mean. The first
layer and the head are plain SGD. The DeepR layer has its own update (the SGD
step with a pull toward zero), prunes a weight that crossed zero, and regrows
random pairs of its own at zero. It starts with every pair and keeps at most
that many (`Capacity.INITIAL`), so it thins while it prunes more than it
regrows. DeepR's noise term is left out: a policy has no random numbers of its
own yet.

    python benchmarks/deepr_hybrid_mnist.py                  # hybrid
    python benchmarks/deepr_hybrid_mnist.py --format rows    # every layer on rows

With `--format hybrid` the two layers beside the DeepR layer are run as tensor
products (`px.Format.DENSE`) and the DeepR layer is stored as connection rows.
The two formats train the same network. Run it as `mnist_frameworks.py` is run
(same environment, `JAX_PLATFORMS=cpu` for the CPU). Prints one line of JSON.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
from mnist_frameworks import batches, mnist


def main() -> None:
    """Train the network and print its timings, accuracy and density."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--format", choices=("hybrid", "rows"), default="hybrid")
    parser.add_argument("--hidden", type=int, default=256, help="units per layer")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=None, help="stop after this many")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--l1", type=float, default=1e-4, help="the pull toward zero")
    parser.add_argument(
        "--proposals", type=int, default=256, help="pairs proposed for regrowth a step"
    )
    parser.add_argument("--no-growth", action="store_true", help="prune only")
    parser.add_argument("--layout", default="auto", help="the batched layout of rows")
    args = parser.parse_args()

    import jax
    import jax.numpy as jnp

    import plastax as px
    import plastax.layers as pxl

    grad = px.UnitField[np.float32]("grad")
    seed = px.UnitField[np.float32]("seed")
    crossed = px.ConnField[np.bool_]("crossed")
    lr, l1 = args.lr, args.l1

    class WeightedSum(px.policies.ForwardConnPolicy):
        linear_input = px.ACTIVATION

        def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
            return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]

    class Sum(px.policies.ForwardUnitPolicy):
        combine = px.monoid.sum_

        def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
            return px.UnitWrite.of((px.ACTIVATION, acc))

    class ReluSum(px.policies.ForwardUnitPolicy):
        combine = px.monoid.sum_

        def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
            return px.UnitWrite.of((px.ACTIVATION, jnp.maximum(acc, 0.0)))

    class SendGrad(px.policies.BackwardConnPolicy):
        linear_input = grad

        def map(self, u: Any, src: Any, dst: Any, c: Any, cid: Any, g: Any) -> Any:
            return c[px.WEIGHT, cid] * u[grad, dst]

    class Grad(px.policies.BackwardUnitPolicy):
        combine = px.monoid.sum_

        def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
            return px.UnitWrite.of((grad, acc + u[seed, i]))

    class ReluGrad(px.policies.BackwardUnitPolicy):
        combine = px.monoid.sum_

        def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
            on = (u[px.ACTIVATION, i] > 0.0).astype(jnp.float32)
            return px.UnitWrite.of((grad, (acc + u[seed, i]) * on))

    class DeepR(px.policies.UpdateConnPolicy):
        """The SGD step with a pull toward zero; notes a weight that changed sign."""

        def contribution(
            self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any
        ) -> Any:
            return u[grad, dst] * u[px.ACTIVATION, src]

        def step(self, c: Any, cid: Any, g: Any, total: Any) -> px.ConnWrite:
            w = c[px.WEIGHT, cid]
            new = w - lr * (total + l1 * jnp.sign(w))
            return px.ConnWrite.of((px.WEIGHT, new), (crossed, w * new < 0.0))

    class SignCrossed(px.policies.PruneConnPolicy):
        def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
            return c[crossed, cid]

    class RandomRegrow(px.policies.ProposeAddConnPolicy):
        """Random pairs of the layer it does not have, at zero."""

        proposer = "per_layer"
        proposals_per_proposer = args.proposals
        on_overflow = "drop"
        dedupe_live = True
        dedupe_step = True

        def propose(self, u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
            return px.policies.Proposal(
                layer.random_source(rng), layer.random_destination(rng), rng.uniform()
            )

        def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
            return px.ConnWrite.of((px.WEIGHT, 0.0))

    relu = {
        "forward": px.policies.Forward(unit=ReluSum()),
        "backward": px.policies.Backward(unit=ReluGrad()),
    }
    hint = px.Hint(format=px.Format.DENSE) if args.format == "hybrid" else None
    growth = {} if args.no_growth else {"grow": px.policies.Grow(conn=RandomRegrow())}

    class Mlp(pxl.Module):
        def setup(self) -> None:
            self.first = pxl.Dense(args.hidden, hint=hint, **relu)
            self.deepr = pxl.Dense(
                args.hidden,
                bias=False,
                update=px.policies.Update(conn=DeepR()),
                prune=px.policies.Prune(conn=SignCrossed()),
                **growth,
                **relu,
            )
            self.head = pxl.Dense(10, hint=hint)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.head(self.deepr(self.first(x)))

    class Net(px.Network[None]):
        topology = Mlp()
        input_shape = (784,)
        forward = px.policies.Forward(conn=WeightedSum(), unit=Sum())
        backward = px.policies.Backward(conn=SendGrad(), unit=Grad())
        loss = px.policies.SoftmaxCrossEntropyLossPolicy(seed_field=seed)
        optimizer = px.optim.sgd(args.lr, grad)
        extra_unit_fields = (grad, seed)
        extra_conn_fields = (crossed,)
        batch_reduction = px.policies.MeanFloatFirstRest()

    x_train, y_train, x_test, y_test = mnist()
    xb, yb = batches(x_train, y_train, args.batch, args.epochs)
    if args.steps is not None:
        xb, yb = xb[: args.steps], yb[: args.steps]
    static, state = Net.build(jax.random.key(0))
    step = px.make_step(Net, static, batch_size=args.batch, layout=args.layout)
    xs = jnp.asarray(xb)
    ys = jax.nn.one_hot(jnp.asarray(yb), 10, dtype=jnp.float32)

    layout = static.layout
    assert layout is not None
    table = Net.policy_table()
    (run,) = layout.conn_runs[table.conn_paths.index(("deepr", "weight"))]

    def live(state: Any) -> Any:
        dead = state.conns[run.bucket]["dead"][run.start : run.stop]
        return jnp.sum(~dead, dtype=jnp.int32)

    # Counted on the device, so that no step waits for the host.
    grown = jnp.int32(0)
    density: list[Any] = []
    start = time.perf_counter()
    state = step(state, px.StepInputs(inputs=xs[0], targets=ys[0])).state
    jax.block_until_ready(state.units["activation"])
    first = time.perf_counter() - start
    grown = grown + state.grown
    start = time.perf_counter()
    for k in range(1, len(xb)):
        state = step(state, px.StepInputs(inputs=xs[k], targets=ys[k])).state
        grown = grown + state.grown
        if k % 50 == 0:
            density.append(live(state))
    jax.block_until_ready(state.units["activation"])
    rest = time.perf_counter() - start

    def units_of(layer: str) -> tuple[int, int]:
        return layout.unit_runs[table.unit_paths.index((layer, "units"))]

    def matrix_of(layer: str, source: tuple[int, int]) -> tuple[Any, Any]:
        """A layer's weights as `(outputs, inputs)` and its bias, zero where absent."""
        rows = units_of(layer)
        weight = np.zeros((rows[1] - rows[0], source[1] - source[0]), np.float32)
        bias = np.zeros(rows[1] - rows[0], np.float32)
        held = {b.path: k for k, b in enumerate(static.dense)}
        for block, into in (("weight", weight), ("bias_weight", bias)):
            if (layer, block) in held:
                into[...] = np.asarray(state.dense[held[(layer, block)]]["weight"])
                continue
            if (layer, block) not in table.conn_paths:
                continue  # a layer with no bias
            for part in layout.conn_runs[table.conn_paths.index((layer, block))]:
                bucket = state.conns[part.bucket]
                cut = slice(part.start, part.stop)
                kept = ~np.asarray(bucket["dead"])[cut]
                to = np.asarray(bucket["to_id"])[cut][kept] - rows[0]
                values = np.asarray(bucket["weight"])[cut][kept]
                if block == "weight":
                    frm = np.asarray(bucket["from_id"])[cut][kept] - source[0]
                    # A pair grown twice would add: the rule never grows one.
                    np.add.at(weight, (to, frm), values)
                else:
                    np.add.at(bias, to, values)
        return weight, bias

    h = x_test
    source = (0, 784)
    for layer in ("first", "deepr", "head"):
        weight, bias = matrix_of(layer, source)
        h = h @ weight.T + bias
        if layer != "head":
            h = np.maximum(h, 0.0)
        source = units_of(layer)
    slots = run.stop - run.start
    steps = len(xb)
    report = {
        "format": args.format,
        "device": str(jax.devices()[0]),
        "hidden": args.hidden,
        "batch": args.batch,
        "steps": steps,
        "first_step_s": round(first, 3),
        "ms_per_step": round(1000 * rest / max(steps - 1, 1), 3),
        "test_accuracy": round(float((h.argmax(axis=1) == y_test).mean()), 4),
        "deepr_slots": slots,
        "deepr_live": int(live(state)),
        "deepr_density": round(int(live(state)) / slots, 4),
        "deepr_density_every_50": [round(int(n) / slots, 3) for n in density],
        "regrown": int(grown),
    }
    print(json.dumps(report))


if __name__ == "__main__":
    main()
