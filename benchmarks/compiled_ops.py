r"""What XLA leaves of a compiled step: how many operations, and what each fuses.

A step is traced to many small array operations and XLA fuses some of them into
one kernel. On a GPU a network of narrow layers is bound by the number of
kernels launched and not by their size, so what fuses decides its speed. This
prints, for the benchmark network of `policy_count.py`:

- the operations left in the compiled step, by kind, and the step's time;
- with `--list`, every operation in order, and for a fusion what it contains.

    uv run python benchmarks/compiled_ops.py --depth 128 --width 64
    uv run python benchmarks/compiled_ops.py --depth 3 --only forward --list
    UV_PROJECT_ENVIRONMENT=.venv-cuda13 \
        uv run --frozen --extra cuda13 python benchmarks/compiled_ops.py --list

The CPU and the GPU compile the same step differently, so run it on both.
"""

from __future__ import annotations

import argparse
import collections
import re
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import policy_count

import plastax as px

# Operations that do no work of their own.
_PLUMBING = frozenset(
    {"parameter", "constant", "tuple", "get-tuple-element", "bitcast", "reshape"}
)


def compiled(net: type[px.Network[None]], width: int, targets: bool) -> tuple[Any, ...]:
    """Build a network, compile its step, and return the pieces to inspect.

    Args:
        net: The network class.
        width: Its input width.
        targets: Whether a step is given targets.

    Returns:
        The step, a state, the inputs, and the compiled module as text.
    """
    static, state = net.build(jax.random.key(0))
    step = px.make_step(net, static)
    x = jnp.ones(width, jnp.float32)
    inputs = px.StepInputs(inputs=x, targets=x if targets else None)
    return step, state, inputs, step.lower(state, inputs).compile().as_text()


def computations(text: str) -> tuple[str, dict[str, str]]:
    """Split a compiled module into its entry computation and the others.

    Args:
        text: The module, as `Compiled.as_text()` gives it.

    Returns:
        The body of the entry computation, and the body of every computation
        by name (a fusion names the one it calls).
    """
    bodies: dict[str, str] = {}
    entry = ""
    pattern = r"^(ENTRY )?%?([\w.\-]+) \(.*?\) -> .*? \{\n(.*?)^\}"
    for match in re.finditer(pattern, text, re.S | re.M):
        bodies[match.group(2)] = match.group(3)
        if match.group(1):
            entry = match.group(3)
    return entry, bodies


def operations(body: str) -> list[tuple[str, str, str]]:
    """The operations of one computation that do work.

    Args:
        body: The computation's body.

    Returns:
        `(kind, shape, line)` for each, in order.
    """
    found = []
    for line in body.splitlines():
        # The result's type is one word, or a tuple in parentheses with spaces
        # in it, which is what a cuDNN convolution returns.
        match = re.search(r"= (\([^=]*?\)|\S+) ([\w-]+)\(", line)
        if match and match.group(2) not in _PLUMBING:
            found.append((match.group(2), match.group(1), line))
    return found


def main() -> None:
    """Compile the benchmark network's step and report what is left of it."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=128)
    parser.add_argument("--policies", type=int, default=0)
    parser.add_argument("--only", choices=("full", "forward"), default="full")
    parser.add_argument("--list", action="store_true", help="list every operation")
    args = parser.parse_args()

    net = policy_count.network(args.width, args.depth, args.policies)
    if args.only == "forward":
        net = type("Forward", (net,), {"backward": None, "loss": None, "update": None})
    step, state, inputs, text = compiled(net, args.width, args.only == "full")
    entry, bodies = computations(text)
    ops = operations(entry)

    if args.list:
        for kind, shape, line in ops:
            if kind != "fusion":
                print(f"{kind:8s} {shape}")
                continue
            how = re.search(r"kind=(\w+)", line)
            callee = re.search(r"calls=%?([\w.\-]+)", line)
            inside = collections.Counter(
                k for k, _, _ in operations(bodies[callee.group(1)] if callee else "")
            )
            inside.pop("broadcast", None)
            print(
                f"fusion   {how.group(1) if how else '?':7s} {shape:20s} {dict(inside)}"
            )
        print()

    state = step(state, inputs).state
    times = []
    for _ in range(30):
        start = time.perf_counter()
        state = step(state, inputs).state
        jax.block_until_ready(state.units[px.ACTIVATION.name])
        times.append(time.perf_counter() - start)
    kinds = collections.Counter(kind for kind, _, _ in ops)
    source = Path(px.__file__).parents[2].name
    print(
        f"{source}, {jax.devices()[0]}, {args.only} step, {args.depth} layers of "
        f"{args.width}: {len(ops)} operations {dict(kinds.most_common())}, "
        f"{len(ops) / args.depth:.1f} per layer, step min {1e3 * min(times):.2f} ms"
    )


if __name__ == "__main__":
    main()
