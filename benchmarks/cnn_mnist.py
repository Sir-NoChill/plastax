r"""A small convolutional network on MNIST: time and accuracy.

28x28x1 inputs, a 3x3 convolution with stride 2 and ReLU, a second one, and a
dense head of 10 outputs; softmax cross-entropy on the batch mean and plain SGD.
The convolutions share their kernels (`px.layers.Conv`, `shared=True`). With
`--conv rows` they are stored as connection rows: one connection for every tap
of every window, each naming the kernel entry it uses. With `--conv dense` each
is one `jax.lax.conv_general_dilated` and has no rows. The head is run as a
tensor product (`px.Format.DENSE`) unless `--head rows`.

    python benchmarks/cnn_mnist.py
    python benchmarks/cnn_mnist.py --conv dense              # native convolutions
    python benchmarks/cnn_mnist.py --prune 0.02 --regrow 8   # the kernels rewire
    python benchmarks/cnn_mnist.py --sketch --conv dense --pool dense

With `--sketch` the network is the one of `docs/design/sketches/mnist_cnn_residual.py`:
two same-padded 3x3 convolutions to the first of `--channels`, each with ReLU,
the first's units added to the second's sum (`px.layers.Skip`), a 2x2 max pool
(`px.layers.MaxPool`) and the dense head. `--pool rows` stores the pool as one
connection for each unit it reads; `--pool dense` runs it as one
`jax.lax.reduce_window`. The skip is stored as the convolutions are. `--ops`
adds the number of operations XLA leaves in the compiled step.

With `--prune t` a kernel entry whose magnitude falls under `t` is removed at
every position (`per = "weight"`), and with `--regrow n` up to `n` removed
entries of each kernel are grown back at random each step, at zero. A grown
entry is under the threshold, so it lives for one step unless its first update
carries it over: the two together show the mechanism, not a tuned method.

Without `--sketch`, strided convolutions stand in for pooling. Run it as
`mnist_frameworks.py` is run. Prints one line of JSON. The test accuracy is
computed outside plastax, with `jax.lax.conv_general_dilated` (and, for the
sketch, `+` and `jax.lax.reduce_window`) on the trained kernels, which also
checks that the network is the function it claims to be.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
from mnist_frameworks import batches, mnist


def main() -> None:
    """Train the network and print its timings, accuracy and kernel density."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--channels", type=int, nargs=2, default=(8, 16))
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=None, help="stop after this many")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--head", choices=("dense", "rows"), default="dense")
    parser.add_argument(
        "--conv",
        choices=("rows", "dense"),
        default="rows",
        help="rows: a connection for every tap; dense: one native convolution",
    )
    parser.add_argument("--prune", type=float, default=None, help="|w| under this")
    parser.add_argument("--regrow", type=int, default=None, help="entries a step")
    parser.add_argument("--layout", default="auto", help="the batched layout of rows")
    parser.add_argument(
        "--sketch",
        action="store_true",
        help="the sketch's network: same padding, a skip, a max pool",
    )
    parser.add_argument(
        "--pool",
        choices=("rows", "dense"),
        default="rows",
        help="with --sketch. rows: a connection for every unit the pool reads; "
        "dense: one reduce_window",
    )
    parser.add_argument(
        "--ops", action="store_true", help="count the compiled step's operations"
    )
    args = parser.parse_args()

    import jax
    import jax.numpy as jnp

    import plastax as px
    import plastax.layers as pxl
    from plastax.layers._growth import store_spans

    grad = px.UnitField[np.float32]("grad")
    seed = px.UnitField[np.float32]("seed")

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

    class Small:
        """Removes a kernel entry of small magnitude, at every position."""

        per = "weight"

        def predicate(self, c: Any, cid: Any, g: Any) -> Any:
            return jnp.abs(c[px.WEIGHT, cid]) < args.prune

    class RandomEntries:
        """Proposes random entries of the kernel; the free ones are grown at zero."""

        proposer = "per_layer"
        proposes = "weights"
        proposals_per_proposer = 4 * (args.regrow or 1)
        max_new_per_step = args.regrow
        on_overflow = "drop"

        def propose(self, u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
            return px.policies.WeightProposal(layer.random_weight(rng), rng.uniform())

        def init(self, c: Any, cid: Any, g: Any) -> px.ConnWrite:
            return px.ConnWrite.of((px.WEIGHT, 0.0))

    structure: dict[str, Any] = {}
    if args.prune is not None:
        structure["prune"] = px.policies.Prune(conn=Small())
    if args.regrow is not None:
        structure["grow"] = px.policies.Grow(conn=RandomEntries())
    conv = {
        "forward": px.policies.Forward(unit=ReluSum()),
        "backward": px.policies.Backward(unit=ReluGrad()),
        **structure,
    }
    hint = px.Hint(format=px.Format.DENSE) if args.head == "dense" else None
    # Run as `jax.lax.conv_general_dilated`, with no connection rows. A layer
    # run so does not prune or grow yet.
    conv_hint = px.Hint(format=px.Format.DENSE) if args.conv == "dense" else None
    # A pool is a tensor operation unless it is told a format.
    pool_hint = px.Hint(
        format=px.Format.DENSE if args.pool == "dense" else px.Format.COO
    )
    c1, c2 = args.channels
    if args.sketch:
        c2 = c1  # the skip adds the first convolution's units to the second's

    class Cnn(pxl.Module):
        def setup(self) -> None:
            self.conv1 = pxl.Conv(c1, 3, stride=2, hint=conv_hint, **conv)
            self.conv2 = pxl.Conv(c2, 3, stride=2, hint=conv_hint, **conv)
            self.head = pxl.Dense(10, hint=hint)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.head(self.conv2(self.conv1(x)).flatten())

    class Sketch(pxl.Module):
        """conv -> relu -> [conv + skip] -> relu -> max pool -> dense."""

        def setup(self) -> None:
            self.conv1 = pxl.Conv(c1, 3, padding="same", hint=conv_hint, **conv)
            self.conv2 = pxl.Conv(c1, 3, padding="same", hint=conv_hint, **conv)
            self.skip = pxl.Skip(hint=conv_hint)
            self.pool = pxl.MaxPool(2, grad=grad, hint=pool_hint)
            self.head = pxl.Dense(10, hint=hint)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            h1 = self.conv1(x)  # (28, 28, c1)
            h2 = self.skip(h1, self.conv2(h1))  # relu(conv2(h1) + h1)
            return self.head(self.pool(h2).flatten())  # (14, 14, c1) -> 10

    class Net(px.Network[None]):
        topology = Sketch() if args.sketch else Cnn()
        input_shape = (28, 28, 1)
        forward = px.policies.Forward(conn=WeightedSum(), unit=Sum())
        backward = px.policies.Backward(conn=SendGrad(), unit=Grad())
        loss = px.policies.SoftmaxCrossEntropyLossPolicy(seed_field=seed)
        optimizer = px.optim.sgd(args.lr, grad)
        extra_unit_fields = (grad, seed)
        batch_reduction = px.policies.MeanFloatFirstRest()

    x_train, y_train, x_test, y_test = mnist()
    xb, yb = batches(x_train, y_train, args.batch, args.epochs)
    if args.steps is not None:
        xb, yb = xb[: args.steps], yb[: args.steps]
    static, state = Net.build(jax.random.key(0))
    connections = int(sum((~np.asarray(b["dead"])).sum() for b in state.conns))
    step = px.make_step(Net, static, batch_size=args.batch, layout=args.layout)
    xs = jnp.asarray(xb).reshape(len(xb), args.batch, 28, 28, 1)
    ys = jax.nn.one_hot(jnp.asarray(yb), 10, dtype=jnp.float32)

    operations: dict[str, int] | None = None
    if args.ops:
        import collections

        import compiled_ops

        given = px.StepInputs(inputs=xs[0], targets=ys[0])
        entry, _ = compiled_ops.computations(
            step.lower(state, given).compile().as_text()
        )
        kinds = collections.Counter(
            kind for kind, _, _ in compiled_ops.operations(entry)
        )
        operations = dict(kinds.most_common())

    grown = jnp.int32(0)
    start = time.perf_counter()
    state = step(state, px.StepInputs(inputs=xs[0], targets=ys[0])).state
    jax.block_until_ready(state.units["activation"])
    first = time.perf_counter() - start
    grown = grown + state.grown
    start = time.perf_counter()
    for k in range(1, len(xb)):
        state = step(state, px.StepInputs(inputs=xs[k], targets=ys[k])).state
        grown = grown + state.grown
    jax.block_until_ready(state.units["activation"])
    rest = time.perf_counter() - start

    # Read the trained network back and run it as a pure function.
    record = pxl.trace(Net.topology, {"x": Net.input_shape})
    table = Net.policy_table()
    layout = static.layout
    assert layout is not None
    in_store = {record.blocks[k].path: span for k, span in store_spans(record).items()}
    store = np.asarray(state.shared["weight"]) if state.shared else np.zeros(0)

    dense_paths = {b.path: k for k, b in enumerate(static.dense)}

    def stored(layer: str, block: str, shape: tuple[int, ...]) -> np.ndarray:
        if (layer, block) in dense_paths:
            held = state.dense[dense_paths[(layer, block)]]["weight"]
            return np.asarray(held).reshape(shape)
        first_weight, count = in_store[(layer, block)]
        return store[first_weight : first_weight + count].reshape(shape)

    def alive(layer: str, shape: tuple[int, ...]) -> np.ndarray:
        """Which kernel entries still have a live use."""
        if (layer, "weight") in dense_paths:
            return np.ones(shape, bool)  # a dense layer's entries are all there
        first_weight, count = in_store[(layer, "weight")]
        (run,) = layout.conn_runs[table.conn_paths.index((layer, "weight"))]
        bucket = state.conns[run.bucket]
        cut = slice(run.start, run.stop)
        named = np.asarray(bucket["weight_index"])[cut] - first_weight
        kept = ~np.asarray(bucket["dead"])[cut]
        uses = np.bincount(named[kept], minlength=count)
        return (uses > 0).reshape(shape)

    def dense_or_rows(layer: str, block: str, shape: tuple[int, ...]) -> np.ndarray:
        held = {b.path: k for k, b in enumerate(static.dense)}
        if (layer, block) in held:
            return np.asarray(state.dense[held[(layer, block)]]["weight"]).reshape(
                shape
            )
        (run,) = layout.conn_runs[table.conn_paths.index((layer, block))]
        bucket = state.conns[run.bucket]
        cut = slice(run.start, run.stop)
        units = layout.unit_runs[table.unit_paths.index((layer, "units"))]
        values = np.zeros(shape, np.float32)
        to = np.asarray(bucket["to_id"])[cut] - units[0]
        weight = np.asarray(bucket["weight"])[cut]
        if block == "weight":
            before = ("pool" if args.sketch else "conv2", "units")
            source = layout.unit_runs[table.unit_paths.index(before)]
            values[to, np.asarray(bucket["from_id"])[cut] - source[0]] = weight
        else:
            values[to] = weight
        return values

    shapes = {"conv1": (3, 3, 1, c1), "conv2": (3, 3, c1, c2)}
    kernels, masks, biases = {}, {}, {}
    for layer, shape in shapes.items():
        masks[layer] = alive(layer, shape)
        kernels[layer] = stored(layer, "weight", shape) * masks[layer]
        biases[layer] = stored(layer, "bias_weight", (shape[-1],))
    features = 14 * 14 * c1 if args.sketch else 6 * 6 * c2
    head_w = dense_or_rows("head", "weight", (10, features))
    head_b = dense_or_rows("head", "bias_weight", (10,))

    def convolved(h: Any, layer: str, stride: int, padding: str) -> Any:
        out = jax.lax.conv_general_dilated(
            h,
            jnp.asarray(kernels[layer]),
            (stride, stride),
            padding,
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )
        return out + jnp.asarray(biases[layer])

    @jax.jit
    def predict(x: Any) -> Any:
        h = x.reshape(-1, 28, 28, 1)
        if args.sketch:
            h1 = jnp.maximum(convolved(h, "conv1", 1, "SAME"), 0.0)
            h2 = jnp.maximum(convolved(h1, "conv2", 1, "SAME") + h1, 0.0)
            h = jax.lax.reduce_window(
                h2, -jnp.inf, jax.lax.max, (1, 2, 2, 1), (1, 2, 2, 1), "VALID"
            )
        else:
            for layer in ("conv1", "conv2"):
                h = jnp.maximum(convolved(h, layer, 2, "VALID"), 0.0)
        return jnp.argmax(h.reshape(h.shape[0], -1) @ head_w.T + head_b, axis=1)

    # In parts, so that the sketch's 28x28 feature maps fit a small GPU.
    guesses = [
        np.asarray(predict(jnp.asarray(x_test[k : k + 1000])))
        for k in range(0, len(x_test), 1000)
    ]
    accuracy = float((np.concatenate(guesses) == y_test).mean())
    steps = len(xb)
    report = {
        "device": str(jax.devices()[0]),
        "network": "sketch" if args.sketch else "strided",
        "channels": [c1, c2],
        "head": args.head,
        "conv": args.conv,
        "pool": args.pool if args.sketch else None,
        "batch": args.batch,
        "steps": steps,
        "connections": connections,
        "shared_weights": static.num_shared,
        "first_step_s": round(first, 3),
        "ms_per_step": round(1000 * rest / max(steps - 1, 1), 3),
        "test_accuracy": round(accuracy, 4),
        "kernel_density": {
            layer: round(float(mask.mean()), 4) for layer, mask in masks.items()
        },
        "regrown": int(grown),
    }
    if operations is not None:
        report["operations"] = sum(operations.values())
        report["operations_by_kind"] = operations
    print(json.dumps(report))


if __name__ == "__main__":
    main()
