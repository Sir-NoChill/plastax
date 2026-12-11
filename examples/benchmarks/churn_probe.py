"""Per-phase cost of one churn step on a synthetic three-layer sparse net (GPU).

Three layers of `--width` units; `--edges` live edges split evenly over the two
source-level buckets. Each step prunes about `--k` edges per bucket (a hash of
the pair and the step) and grows up to `--k` per bucket, so the live count
stays near `--edges`. Four net variants share one built state, so the phase
costs difference out: forward only, + prune, + add, and the full churn step.

Run on a GPU venv (see docs/development/tooling.md), e.g.:

    XLA_PYTHON_CLIENT_PREALLOCATE=false .venv-gpu/bin/python \\
        examples/benchmarks/churn_probe.py --width 158114 --edges 50000000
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

Globals = dict[str, jax.Array]


def hash01(a: jax.Array, b: jax.Array, c: jax.Array) -> jax.Array:
    """Stateless integer hash of three int scalars to a float in [0, 1)."""
    h = (a.astype(jnp.uint32) + jnp.uint32(0x9E3779B1)) * jnp.uint32(0x85EBCA77)
    h = (h ^ b.astype(jnp.uint32)) * jnp.uint32(0xC2B2AE3D)
    h = (h ^ c.astype(jnp.uint32)) * jnp.uint32(0x27D4EB2F)
    h = h ^ (h >> 15)
    h = h * jnp.uint32(0x2C1B3C6D)
    h = h ^ (h >> 13)
    return (h >> jnp.uint32(8)).astype(jnp.float32) / jnp.float32(1 << 24)


class TanhForward(px.policies.ForwardConnPolicy, px.policies.ForwardUnitPolicy):
    combine = px.monoid.sum_

    def map(
        self,
        u: px.UnitView,
        dst: px.UnitIdx,
        src: px.UnitIdx,
        c: px.ConnView,
        cid: px.ConnIdx,
        g: Globals,
    ) -> jax.Array:
        del dst, g
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]

    def apply(
        self, u: px.UnitView, i: px.UnitIdx, g: Globals, acc: jax.Array
    ) -> px.UnitWrite:
        del u, i, g
        return px.UnitWrite.of((px.ACTIVATION, jnp.tanh(acc)))


class HashPrune(px.policies.PruneConnPolicy):
    def __init__(self, kill_p: float) -> None:
        self.kill_p = kill_p

    def predicate(
        self, u: px.UnitView, c: px.ConnView, cid: px.ConnIdx, g: Globals
    ) -> jax.Array:
        del u
        h = hash01(c[px.FROM_ID, cid], c[px.TO_ID, cid], g["step"])
        return h < jnp.float32(self.kill_p)


class HashGrow(px.policies.ScoreAddConnPolicy):
    """Grid growth over a per-level top-M shortlist with a random score."""

    dedupe_live = True  # pre-L4 grid default: never regrow a live edge

    candidates = "shortlist_per_level"

    def __init__(self, k: int, m: int) -> None:
        self.max_new_per_level = k
        self.shortlist_size = m

    def importance(self, u: px.UnitView, i: px.UnitIdx, g: Globals) -> jax.Array:
        del u
        return hash01(i, g["step"], jnp.int32(7))

    def score(
        self, u: px.UnitView, src: px.UnitIdx, dst: px.UnitIdx, g: Globals
    ) -> jax.Array:
        deeper = u[px.LEVEL, dst] > u[px.LEVEL, src]
        return jnp.where(deeper, hash01(src, dst, g["step"]), -jnp.inf)

    def init(
        self, u: px.UnitView, src: px.UnitIdx, dst: px.UnitIdx, g: Globals
    ) -> px.ConnWrite:
        del u, src, dst, g
        return px.ConnWrite.of((px.WEIGHT, jnp.float32(0.01)))


class ProposeGrow(px.policies.ProposeAddConnPolicy):
    """Uniform proposals: 4k per bucket, a random (src, dst) between layers."""

    def __init__(self, k: int, width: int, *, dedupe: bool) -> None:
        self.proposer = "global"
        self.max_new_per_level = k
        self.proposals_per_proposer = 2 * 4 * k  # two buckets, 4x oversampled
        self.width = width
        # The old single flag covered both dedupe stages.
        self.dedupe_live = dedupe
        self.dedupe_step = dedupe

    def propose(
        self, u: px.UnitView, j: jax.Array, g: Globals, rng: px.rng.Rng
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        del u, rng
        layer = j % 2
        w = jnp.float32(self.width)
        src = layer * self.width + (hash01(j, g["step"], jnp.int32(1)) * w).astype(
            jnp.int32
        )
        dst = (layer + 1) * self.width + (
            hash01(j, g["step"], jnp.int32(2)) * w
        ).astype(jnp.int32)
        return src, dst, hash01(j, g["step"], jnp.int32(3))

    def init(
        self, u: px.UnitView, src: px.UnitIdx, dst: px.UnitIdx, g: Globals
    ) -> px.ConnWrite:
        del u, src, dst, g
        return px.ConnWrite.of((px.WEIGHT, jnp.float32(0.01)))


class Tick(px.policies.ResetGlobalPolicy):
    def reset(self, g: Globals) -> Globals:
        return {"step": g["step"] + 1}


def make_net(
    *,
    prune: px.policies.PruneConnPolicy | None,
    add: px.policies.ScoreAddConnPolicy | px.policies.ProposeAddConnPolicy | None,
) -> type[px.Network[Globals]]:
    """A churn-net variant; every variant shares the same field layout."""

    prune_ = prune

    class Net(px.Network[Globals]):
        forward = TanhForward()
        prune = None if prune_ is None else px.policies.Prune(conn=prune_)
        grow = None if add is None else px.policies.Grow(conn=add)
        reset_global = Tick()
        config = px.Config(propagation=px.Propagation.TOPOLOGICAL)

    return Net


def random_layers(
    width: int, edges: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Random (src, dst) pairs, half between each adjacent layer pair.

    Drawn independently, so a pair can repeat (a parallel edge) with
    probability about the density; plastax allows parallel edges, and this
    keeps host memory to the two int32 output columns (a de-duplicating draw
    needs several int64 copies of the pair ids, tens of GB at 600M edges).
    """
    per = edges // 2
    src = np.empty(2 * per, dtype=np.int32)
    dst = np.empty(2 * per, dtype=np.int32)
    for layer in range(2):
        lo = layer * per
        src[lo : lo + per] = rng.integers(0, width, per, dtype=np.int32)
        src[lo : lo + per] += layer * width
        dst[lo : lo + per] = rng.integers(0, width, per, dtype=np.int32)
        dst[lo : lo + per] += (layer + 1) * width
    return src, dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--width", type=int, default=16384)
    ap.add_argument("--edges", type=int, default=5_400_000)
    ap.add_argument("--k", type=int, default=64, help="churned edges per bucket")
    ap.add_argument("--m", type=int, default=64, help="shortlist side")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--headroom", type=float, default=0.05)
    ap.add_argument(
        "--align", type=int, default=None, help="capacity rounding (None: pow2)"
    )
    ap.add_argument("--grow", choices=("grid", "propose"), default="grid")
    ap.add_argument("--dedupe", action="store_true", help="propose: exact dedupe")
    ap.add_argument(
        "--growth",
        choices=("auto", "xla", "triton"),
        default="auto",
        help="add_conn claim engine (make_step's `growth`)",
    )
    ap.add_argument("--json", help="append one JSON line of results here")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    frm, to = random_layers(args.width, args.edges, rng)
    prune = HashPrune(args.k / (args.edges / 2))
    grow: px.policies.ScoreAddConnPolicy | px.policies.ProposeAddConnPolicy = (
        HashGrow(args.k, args.m)
        if args.grow == "grid"
        else ProposeGrow(args.k, args.width, dedupe=args.dedupe)
    )
    full = make_net(prune=prune, add=grow)
    static, state0 = px.NetworkBuilder.from_edges(
        full,
        3 * args.width,
        frm,
        to,
        weights=(rng.standard_normal(frm.shape[0]) * 0.05).astype(np.float32),
        input_ids=list(range(args.width)),
        output_ids=list(range(2 * args.width, 3 * args.width)),
        globals_={"step": jnp.int32(0)},
        capacity_headroom=args.headroom,
        capacity_align=args.align,
    )
    del frm, to
    state_gb = sum(a.nbytes for a in jax.tree.leaves(state0)) / 1e9
    print(
        f"width={args.width} edges={args.edges} k={args.k} m={args.m} "
        f"grow={args.grow}{'+dedupe' if args.dedupe else ''} growth={args.growth} "
        f"caps={static.level_capacities} state={state_gb:.2f} GB",
        flush=True,
    )
    x = jnp.asarray(rng.standard_normal(args.width).astype(np.float32))
    inputs = px.StepInputs(inputs=x, targets=None)

    def run(net: type[px.Network[Globals]]) -> float:
        step = px.make_step(net, static, growth=args.growth)
        state = jax.tree.map(lambda a: a.copy(), state0)
        state = step(state, inputs).state  # compile + one warm step
        jax.block_until_ready(state)
        t0 = time.perf_counter()
        for _ in range(args.steps):
            state = step(state, inputs).state
        jax.block_until_ready(state)
        return (time.perf_counter() - t0) / args.steps * 1e3

    variants: dict[str, type[px.Network[Globals]]] = {
        "fwd": make_net(prune=None, add=None),
        "fwd+prune": make_net(prune=prune, add=None),
        "fwd+add": make_net(prune=None, add=grow),
        "churn": full,
    }
    result: dict[str, Any] = {**vars(args), "state_gb": state_gb}
    stats = jax.devices()[0].memory_stats() or {}
    for name, net in variants.items():
        result[name] = run(net)
        print(f"  {name:10s} {result[name]:9.3f} ms/step", flush=True)
    stats = jax.devices()[0].memory_stats() or {}
    if "peak_bytes_in_use" in stats:
        # Peak over the whole run, which holds two copies of the state (the
        # template state0 plus the stepped copy) and every step's temporaries.
        result["peak_gb"] = stats["peak_bytes_in_use"] / 1e9
        print(
            f"  peak device memory {result['peak_gb']:.2f} GB "
            f"(includes the state0 template copy, {state_gb:.2f} GB)"
        )
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
