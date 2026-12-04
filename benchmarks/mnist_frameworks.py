r"""A plain MLP on MNIST in plastax, flax and torch: time and accuracy.

Plastax stores a network as explicit connections and is built for sparse
networks whose structure changes. A layer hinted `px.Format.DENSE` is run as one
tensor product instead (`--format dense`), and a static network is meant to
cost about what it costs in the usual frameworks. This measures both on one
small problem, with the same data, batches, learning rate and number of steps
in each.

    python benchmarks/mnist_frameworks.py --framework plastax
    python benchmarks/mnist_frameworks.py --framework flax
    python benchmarks/mnist_frameworks.py --framework torch --device cpu

Run it in an environment that has all three (`.venv-cuda13` with flax added).
Set `JAX_PLATFORMS=cpu` for the CPU with plastax and flax, and
`XLA_PYTHON_CLIENT_PREALLOCATE=false` on a shared GPU. Each run prints one line
of JSON.

The model: 784 inputs, ReLU hidden layers, 10 linear outputs, softmax
cross-entropy, plain SGD on the batch mean, one pass over the 60,000 training
images in batches (the last, short batch is dropped).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

DATA = Path(__file__).resolve().parents[1] / ".cache" / "data"


def mnist() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """MNIST as flat float32 images, normalized, and integer labels.

    Returns:
        Training images and labels, then test images and labels.
    """
    import torchvision

    def arrays(train: bool) -> tuple[np.ndarray, np.ndarray]:
        ds = torchvision.datasets.MNIST(str(DATA), train=train, download=True)
        x = ds.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
        return (x - 0.1307) / 0.3081, ds.targets.numpy().astype(np.int32)

    return (*arrays(True), *arrays(False))


def batches(x: np.ndarray, y: np.ndarray, size: int, epochs: int) -> Any:
    """The same shuffled batches for every framework.

    Args:
        x: Training images.
        y: Training labels.
        size: Batch size.
        epochs: Passes over the data.

    Returns:
        Images `(steps, size, 784)` and labels `(steps, size)`.
    """
    rng = np.random.default_rng(0)
    order = np.concatenate([rng.permutation(len(x)) for _ in range(epochs)])
    steps = len(order) // size
    order = order[: steps * size].reshape(steps, size)
    return x[order], y[order]


def accuracy(weights: list[tuple[np.ndarray, np.ndarray]], x: Any, y: Any) -> float:
    """Test accuracy of an MLP given as `(weight, bias)` per layer, in numpy.

    Args:
        weights: For each layer, a `(outputs, inputs)` matrix and a bias.
        x: Test images.
        y: Test labels.

    Returns:
        The fraction classified correctly.
    """
    h = x
    for k, (w, b) in enumerate(weights):
        h = h @ w.T + b
        if k < len(weights) - 1:
            h = np.maximum(h, 0.0)
    return float((h.argmax(axis=1) == y).mean())


def run_plastax(args: argparse.Namespace, xb: Any, yb: Any) -> dict[str, Any]:
    """Train in plastax; return the timings and the trained weights."""
    import jax
    import jax.numpy as jnp

    import plastax as px
    import plastax.layers as pxl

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

    relu = {
        "forward": px.policies.Forward(unit=ReluSum()),
        "backward": px.policies.Backward(unit=ReluGrad()),
    }

    # "dense" runs every layer as one tensor product; "rows" stores each as
    # connection rows, which `--layout` then picks the batched product for.
    hint = px.Hint(format=px.Format.DENSE) if args.format == "dense" else None

    class Mlp(pxl.Module):
        def setup(self) -> None:
            for k, width in enumerate(args.hidden):
                setattr(self, f"hidden{k}", pxl.Dense(width, hint=hint, **relu))
            self.head = pxl.Dense(10, hint=hint)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            for k in range(len(args.hidden)):
                x = getattr(self, f"hidden{k}")(x)
            return self.head(x)

    class Net(px.Network[None]):
        topology = Mlp()
        input_shape = (784,)
        forward = px.policies.Forward(conn=WeightedSum(), unit=Sum())
        backward = px.policies.Backward(conn=SendGrad(), unit=Grad())
        loss = px.policies.SoftmaxCrossEntropyLossPolicy(seed_field=seed)
        optimizer = px.optim.sgd(args.lr, grad)
        extra_unit_fields = (grad, seed)
        batch_reduction = px.policies.MeanFloatFirstRest()

    # Fewer phases, to see where a step's time goes. The weights are then not
    # trained (or not at all), and the accuracy printed is that of the start.
    off = {"forward": ("backward", "loss", "optimizer"), "backward": ("optimizer",)}
    net: Any = Net
    if args.phases in off:
        net = type("Part", (Net,), dict.fromkeys(off[args.phases]))
    static, state = net.build(jax.random.key(0))
    step = px.make_step(net, static, batch_size=args.batch, layout=args.layout)
    xs = jnp.asarray(xb)
    ys = jax.nn.one_hot(jnp.asarray(yb), 10, dtype=jnp.float32)

    def one(state: Any, k: int) -> Any:
        return step(state, px.StepInputs(inputs=xs[k], targets=ys[k])).state

    start = time.perf_counter()
    state = one(state, 0)
    jax.block_until_ready(state.units["activation"])
    first = time.perf_counter() - start
    start = time.perf_counter()
    for k in range(1, len(xb)):
        state = one(state, k)
    jax.block_until_ready(state.units["activation"])
    rest = time.perf_counter() - start

    # Read each layer's weights back as a matrix, through the layout.
    layout = static.layout
    assert layout is not None
    table = net.policy_table()

    def units_of(layer: str, block: str) -> tuple[int, int]:
        return layout.unit_runs[table.unit_paths.index((layer, block))]

    weights = []
    source = (0, 784)
    for layer in [f"hidden{k}" for k in range(len(args.hidden))] + ["head"]:
        rows = units_of(layer, "units")
        matrix = np.zeros((rows[1] - rows[0], source[1] - source[0]), np.float32)
        bias = np.zeros(rows[1] - rows[0], np.float32)
        for block, first_source in (("weight", source[0]), ("bias_weight", None)):
            held = [k for k, b in enumerate(static.dense) if b.path == (layer, block)]
            if held:
                # A dense block: its weights are the matrix, or the bias.
                values = np.asarray(state.dense[held[0]]["weight"])
                if first_source is None:
                    bias[:] = values
                else:
                    matrix[:] = values
            for run in layout.conn_runs[table.conn_paths.index((layer, block))]:
                bucket = state.conns[run.bucket]
                cut = slice(run.start, run.stop)
                dst = np.asarray(bucket["to_id"])[cut] - rows[0]
                w = np.asarray(bucket["weight"])[cut]
                if first_source is None:
                    bias[dst] = w
                else:
                    matrix[dst, np.asarray(bucket["from_id"])[cut] - first_source] = w
        weights.append((matrix, bias))
        source = rows
    connections = sum(int((~np.asarray(b["dead"])).sum()) for b in state.conns)
    connections += sum(int(np.prod(b.weight_shape)) for b in static.dense)
    return {
        "device": str(jax.devices()[0]),
        "first": first,
        "rest": rest,
        "weights": weights,
        "parameters": connections,
        "layout": args.layout if args.format == "rows" else "dense",
    }


def run_flax(args: argparse.Namespace, xb: Any, yb: Any) -> dict[str, Any]:
    """Train in flax with optax; return the timings and the trained weights."""
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    import optax

    class Mlp(nn.Module):
        @nn.compact
        def __call__(self, x: Any) -> Any:
            for width in args.hidden:
                x = nn.relu(nn.Dense(width)(x))
            return nn.Dense(10)(x)

    model = Mlp()
    params = model.init(jax.random.key(0), jnp.zeros((1, 784)))
    tx = optax.sgd(args.lr)
    opt = tx.init(params)

    @jax.jit
    def step(params: Any, opt: Any, x: Any, y: Any) -> Any:
        def loss(p: Any) -> Any:
            logits = model.apply(p, x)
            return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()

        grads = jax.grad(loss)(params)
        updates, opt = tx.update(grads, opt)
        return optax.apply_updates(params, updates), opt

    xs, ys = jnp.asarray(xb), jnp.asarray(yb)
    start = time.perf_counter()
    params, opt = step(params, opt, xs[0], ys[0])
    jax.block_until_ready(params)
    first = time.perf_counter() - start
    start = time.perf_counter()
    for k in range(1, len(xb)):
        params, opt = step(params, opt, xs[k], ys[k])
    jax.block_until_ready(params)
    rest = time.perf_counter() - start
    layers = [params["params"][f"Dense_{k}"] for k in range(len(args.hidden) + 1)]
    weights = [(np.asarray(p["kernel"]).T, np.asarray(p["bias"])) for p in layers]
    return {
        "device": str(jax.devices()[0]),
        "first": first,
        "rest": rest,
        "weights": weights,
        "parameters": sum(w.size + b.size for w, b in weights),
    }


def run_torch(args: argparse.Namespace, xb: Any, yb: Any) -> dict[str, Any]:
    """Train in torch; return the timings and the trained weights."""
    import torch

    device = torch.device(args.device)
    torch.manual_seed(0)
    sizes = [784, *args.hidden, 10]
    layers: list[Any] = []
    for k in range(len(sizes) - 1):
        layers.append(torch.nn.Linear(sizes[k], sizes[k + 1]))
        if k < len(sizes) - 2:
            layers.append(torch.nn.ReLU())
    model = torch.nn.Sequential(*layers).to(device)
    if args.compile:
        model = torch.compile(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    xs = torch.from_numpy(xb).to(device)
    ys = torch.from_numpy(yb.astype(np.int64)).to(device)

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()

    def one(k: int) -> None:
        optimizer.zero_grad(set_to_none=True)
        loss_fn(model(xs[k]), ys[k]).backward()
        optimizer.step()

    start = time.perf_counter()
    one(0)
    sync()
    first = time.perf_counter() - start
    start = time.perf_counter()
    for k in range(1, len(xb)):
        one(k)
    sync()
    rest = time.perf_counter() - start
    linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    weights = [
        (m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy())
        for m in linears
    ]
    return {
        "device": str(device),
        "first": first,
        "rest": rest,
        "weights": weights,
        "parameters": sum(w.size + b.size for w, b in weights),
    }


def main() -> None:
    """Train one framework and print one line of JSON."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--framework", choices=("plastax", "flax", "torch"))
    parser.add_argument("--hidden", type=int, nargs="*", default=[256, 256])
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--layout", default="auto", help="plastax: the batched layout")
    parser.add_argument(
        "--format",
        choices=("rows", "dense"),
        default="rows",
        help="plastax: connection rows, or every layer hinted px.Format.DENSE",
    )
    parser.add_argument(
        "--phases",
        choices=("full", "backward", "forward"),
        default="full",
        help="plastax: stop after the forward pass, or after the backward pass",
    )
    parser.add_argument("--device", default="cuda", help="torch: cuda or cpu")
    parser.add_argument("--compile", action="store_true", help="torch: torch.compile")
    args = parser.parse_args()

    train_x, train_y, test_x, test_y = mnist()
    xb, yb = batches(train_x, train_y, args.batch, args.epochs)
    run = {"plastax": run_plastax, "flax": run_flax, "torch": run_torch}
    result = run[args.framework](args, xb, yb)
    steps = len(xb)
    print(
        json.dumps(
            {
                "framework": args.framework,
                "device": result["device"],
                "layout": result.get("layout", ""),
                "format": args.format if args.framework == "plastax" else "",
                "hidden": args.hidden,
                "batch": args.batch,
                "steps": steps,
                "parameters": result["parameters"],
                "first_step_s": round(result["first"], 3),
                "train_s": round(result["rest"], 3),
                "ms_per_step": round(1e3 * result["rest"] / (steps - 1), 3),
                "test_accuracy": round(accuracy(result["weights"], test_x, test_y), 4),
            }
        )
    )


if __name__ == "__main__":
    main()
