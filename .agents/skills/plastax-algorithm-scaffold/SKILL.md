---
name: plastax-algorithm-scaffold
description: >-
  Scaffold a new contribution to plastax against the exact contract it must
  satisfy — a plasticity algorithm (forward/backward pass, loss, connection
  update, prune or grow policy), an optimizer bundle, a topology generator, a
  named monoid, or (rarely) a whole new phase category. Use this whenever you
  are adding a learning rule, plasticity rule, SET/RigL-style dynamic-sparse
  policy, Hebbian/eligibility-trace update, a new optimizer (sgd/adam-like), a
  new layer/topology generator, a new reduction monoid, or wiring any of these
  into a Network subclass. It gives the Protocol signatures, which files to
  touch, a code skeleton, the reference example to copy the idiom from, and the
  test + docs + commit checklist. Prefer this over improvising the shape of a
  new trait. Load plastax-architecture first if unsure where the change goes.
---

# plastax algorithm scaffold

Add a new algorithm to plastax against its real contract, so it slots into the
declarative trait system, respects the invariants, and ships with the tests,
docs, and commit the repo requires.

**Before writing code**, make sure you have the layout and invariants: read
[`AGENTS.md`](../../../AGENTS.md) and [`.agents/architecture.md`](../../architecture.md)
(or invoke the `plastax-architecture` skill). The single most important fact:

> **A new plasticity algorithm is almost always just a new policy class
> implementing an existing Protocol, assigned as a class attribute on a
> `Network` subclass. It touches NO framework module.** You only edit
> `network.py`/`policies/`/`phases/`/`sweep.py` if you need a phase *category* that does
> not already exist.

## Step 0 — Classify the contribution

Pick the row; it decides everything downstream.

| You are adding… | Kind | Files you touch | Skeleton |
|---|---|---|---|
| A forward/backward pass, loss, connection-update rule, prune policy, or grow policy | **Policy** (existing Protocol) | a new class in your module/example; assign on a `Network` subclass | §A |
| An optimizer (sgd/adam-like weight update) | **Optimizer bundle** | `optim/_<name>.py` + `optim/__init__.py` | §B |
| A layer / connectivity generator | **Topology generator** | `topology.py` | §C |
| A new reduction for accumulators | **Named monoid** | `monoid.py` | §D |
| A phase category beyond the ten slots | **New phase** (rare, invasive) | `policies/` + `network.py` → `phases/` → maybe `sweep.py` | §E |

Confirm the classification and the commit **scope** (`docs/development/scopes.md`) with the user
before implementing if there is any ambiguity.

## The universal contract (applies to every kind)

1. **Policies are pure per-element functions.** They receive `UnitView`/
   `ConnView` for one element and return `UnitWrite`/`ConnWrite`. Never index
   raw columns, never read another element's state, never keep state on the
   instance beyond hyperparameters. (invariant #6)
2. **Reads:** `u[SPEC, idx]` / `c[SPEC, cid]` → a scalar. **Writes:**
   `UnitWrite.of((SPEC, value), …)` / `ConnWrite.of((SPEC, value), …)`. An empty
   `ConnWrite.of()` is a valid no-op.
3. **Shapes stay static; state stays donatable.** Do not introduce a data-
   dependent shape or a leaf that changes shape/dtype across a step. (invariants
   #2, #5)
4. **Extra fields** your policy needs are declared on the `Network` via
   `extra_unit_fields` / `extra_conn_fields` (tuples of `UnitField` / `ConnField`); they must
   not collide with reserved names (`from_id`, `to_id`, `dead`, `weight`,
   `activation`, `level`, `pruned`). A per-connection field defaults to its
   field `default` on a regrown edge — rely on that for zero-init.
5. **Copy the idiom from working code**, don't invent it. The canonical trait
   implementations live in `examples/mlp_xor.py` (forward/backward/loss/update),
   `examples/dst_sparse.py` (prune/grow, SET & RigL), and `optim/_adam.py`
   (a stateful update). Read the relevant one before filling a skeleton.

---

## §A — A policy implementing an existing Protocol

Signatures (from `plastax.policies`; `Acc` is your accumulator type, `GS` the network
globals type — use `object` if you never read globals):

```python
# Forward: accumulate over incoming edges into the DESTINATION unit.
# One object with map, combine and apply is the pair ForwardConnPolicy (map) +
# ForwardUnitPolicy (combine, apply); or give px.policies.Forward(conn=, unit=).
class MyForward:
    combine: MonoidTree = px.monoid.sum_  # or a (tuple/dict) product of monoids

    def map(self, u, dst, src, c, cid, g) -> Acc: ...  # per-edge contribution
    def apply(self, u, i, g, acc) -> UnitWrite: ...  # finalize unit i from acc


# Backward: same shape (BackwardConnPolicy + BackwardUnitPolicy), but accumulates
# into the SOURCE unit
class MyBackward:
    combine: MonoidTree = px.monoid.sum_

    def map(self, u, src, dst, c, cid, g) -> Acc: ...
    def apply(self, u, i, g, acc) -> UnitWrite: ...


# LossPolicy[GS]: whole-output; the framework writes `seed` into seed_field at the outputs
class MyLoss:
    seed_field = LossGrad  # a float unit column declared in extra_unit_fields

    def calculate_loss(
        self, u, outputs, targets, g
    ) -> tuple[Float[Array, ""], Float[Array, " n"]]: ...

    # read outputs with u.gather(px.ACTIVATION, outputs); return (loss, seed)
    # built-in: px.policies.SoftmaxCrossEntropyLossPolicy(seed_field)


# UpdateUnitPolicy[GS]: per-unit state update (every live unit, after backward)
class MyUnitUpdate:
    def update(self, u, i, g) -> UnitWrite: ...


# UpdateConnPolicy[Total, GS]: a contribution per use of a weight, a combine, one step
class MyUpdate:
    combine = px.monoid.sum_  # how the uses of one weight are reduced (default)

    # contribution: called for every connection that uses the weight; it must
    # return what `combine` reduces
    def contribution(self, u, dst, src, c, cid, g) -> Total: ...

    def step(
        self, c, cid, g, total
    ) -> ConnWrite: ...  # once per weight, from the combined total; reads no units


# PruneConnPolicy[GS]: tombstone by predicate
class MyPrune:
    def predicate(self, u, c, cid, g) -> Bool[Array, ""]: ...  # True ⇒ prune this edge


# PruneUnitPolicy[GS]: permanent unit pruning (needs Network.unit_capacity)
class MyUnitPrune:
    def predicate(
        self, u, i, g
    ) -> Bool[Array, ""]: ...  # True ⇒ prune unit i (I/O exempt)

    # the unit is marked PRUNED and its incident edges are tombstoned


# AddUnitPolicy[GS]: spawn children into free unit slots (needs Network.unit_capacity)
class MySpawn:
    def spawn(self, u, parent, g) -> tuple[Bool[Array, ""], Int32[Array, ""]]: ...
    #   (fires?, child level offset from the parent); the k-th parent by id takes
    #   the k-th lowest free slot; none left ⇒ dropped, state.unit_overflow set
    def init(self, u, child, parent, g) -> UnitWrite: ...  # the child's fields

    # the child has no edges until growth adds them (trigger="on_units_added")


# ScoreAddConnPolicy[GS]: growth from scored candidate pairs
class MyGrow:
    max_new_per_level: int = ...  # per source level per step (omit for selection="all")

    def score(
        self, u, src, dst, g
    ) -> Float[Array, ""]: ...  # -inf = HARD VETO (never grown)
    def init(
        self, u, src, dst, g
    ) -> ConnWrite: ...  # new edge's fields (WEIGHT + yours only)

    # optional shortlist to avoid the O(num_units^2) grid:
    # candidates = "shortlist" | "shortlist_per_level"; shortlist_size: int
    # def importance(self, u, i, g) -> Float[Array, ""]: ...
    # a boolean rule: px.predicate_add_conn(should_add, init, **knobs)


# ProposeAddConnPolicy[GS]: growth from sampled proposals (cost follows the churn)
class MyProposeGrow:
    max_new_per_level: int = ...  # grown per source level per step, at most
    proposals_per_proposer: int = ...
    proposer = "per_unit"  # the default | "per_connection" | "global"

    def propose(self, u, i, j, g, rng) -> Proposal: ...  # (src, dst, score)
    # per_connection: propose(u, c, cid, j, g, rng); global: propose(u, j, g, rng)
    # rng: this site's keyed draw stream (rng.uniform(), rng.normal(), ...)
    def init(self, u, src, dst, g) -> ConnWrite: ...


# Per-unit proposals are the default growth for networks with unit addition
# (candidates scale as num_units x P, and a new unit proposes at once);
# pick per_connection for algorithms that add no units (DeepR).

# Knobs shared by both (all optional, structural):
#   selection = "top_k" | "threshold" (def threshold(self, g)) | "all"
#   max_new_per_step: int | None; max_level_gap = 1
#   direction = "any" | "deeper" | "same_or_deeper"; allow_self_loops = False
#   dedupe_live = False (veto a live edge's copy; a sort per step)
#   dedupe_step = False (first of equal candidates in the step)
#   trigger = "every_step" | ("every", n) | "on_units_added" | "when" (def when(self, g))
#   on_overflow = "flag" | "error"
# Network.structural_interval = n runs unit addition + growth on every n-th step only
# (unit and connection pruning run every step).

# Linear passes (optional): a ForwardConnPolicy whose map is exactly
#   c[WEIGHT, cid] * u[F, src]  (BackwardConnPolicy: ... * u[F, dst]), with the
#   unit half's combine = px.monoid.sum_, may declare `linear_input = F`; batched steps can then
#   run it through the CSR layout (cuSPARSE). The declaration is trusted.


# ResetGlobalPolicy[GS]
class MyReset:
    def reset(self, g) -> GS: ...
```

Wire it onto a network:

```python
class Net(px.Network[GS]):
    forward = MyForward()  # required; the rest are optional
    backward = MyBackward()
    loss = MyLoss()
    update = px.policies.Update(conn=MyUpdate())
    prune = px.policies.Prune(conn=MyPrune())
    grow = px.policies.Grow(conn=MyGrow())
    extra_unit_fields = (MY_UNIT_FIELD,)  # UnitFields your policies read/write
    extra_conn_fields = (MY_CONN_FIELD,)
    propagation = px.Propagation.TOPOLOGICAL  # or PIPELINE for recurrent nets
```

`__init_subclass__` validates the wiring at class-definition time — a missing
required method or a reserved-name collision fails immediately.

Direction & ordering facts to get right:
- Forward `map` accumulates into `dst`; backward `map` accumulates into `src`.
  The forward signature is `(u, dst, src, c, cid, g)` and the backward one is
  `(u, src, dst, c, cid, g)`: the first unit id is always the accumulator target.
- Phase order is fixed: forward → loss → backward → update units → update
  connections → prune units → prune connections → add units → add connections →
  reset_global. So an update's `contribution` can read what `backward` wrote
  (e.g. `grad_pre_act`), connection pruning sees the update's fresh weights, and
  growth sees the units unit addition spawned in the same step.
- The connection update is one pass: `contribution` for every connection, the
  contributions reduced per weight by `combine`, then `step` once per weight.
  `step` reads no units, so whatever it needs from a unit is returned by
  `contribution` or kept as a field of the connection. Under a batched step the
  totals are averaged over the batch and `step` is called once, so a total must
  be floating.
- A `-inf` (any non-finite) `ScoreAddConnPolicy.score` or proposal score is a hard
  veto, distinct from a low finite score.
- Neither rule kind deduplicates by default: set `dedupe_live = True` to never
  regrow a live edge (and `dedupe_step = True` against within-step repeats).
  Prefer candidates that are distinct by construction.
  For dynamic-sparse (SET/RigL), read `examples/dst_sparse.py`: SET and RigL are
  the same class differing only in `score` (random hash vs delta-rule gradient).

---

## §B — An optimizer bundle (`optim/`)

An optimizer is a trait bundle satisfying the `Optimizer` Protocol
(`optim/__init__.py`), not a special object. Read `optim/_sgd.py` (stateless) as
the model, then `optim/_adam.py` (stateful, three columns) or
`optim/_momentum.py` (one column), then:

```python
# optim/_myopt.py
import dataclasses

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from plastax._types import ACTIVATION, WEIGHT, ConnField, ConnIdx, UnitField
from plastax.optim._contribution import GradientContribution
from plastax.policies import Update
from plastax.views import ConnView, ConnWrite

_STATE = ConnField(
    "opt/mystate", np.float32
)  # namespace every state column "opt/..."; default 0.0


@dataclasses.dataclass(frozen=True)
class _MyOptUpdateConn(GradientContribution):
    # `contribution` (delta rule, grad[dst] * input[src]) and `combine` (sum_) are
    # inherited; the subclass adds hyperparameters, state fields and the step
    lr: float
    state: ConnField[np.float32]

    def step(
        self, c: ConnView, cid: ConnIdx, g: object, total: Float[Array, ""]
    ) -> ConnWrite:
        del g  # one instance serves every global-state type
        # ... read c[self.state, cid], compute new_state and new_w from `total` ...
        return ConnWrite.of((WEIGHT, new_w), (self.state, new_state))


@dataclasses.dataclass(frozen=True)
class MyOpt:  # the bundle (implements Optimizer)
    lr: float
    grad: UnitField[np.float32]
    input: UnitField[np.float32] = ACTIVATION
    conn_fields: tuple[ConnField[np.generic], ...] = (_STATE,)
    unit_fields: tuple[UnitField[np.generic], ...] = ()
    needs_step_counter: bool = False  # keep False; True is the untrodden globals path

    def update(self) -> Update[object]:
        return Update(
            conn=_MyOptUpdateConn(
                grad=self.grad, input=self.input, lr=self.lr, state=_STATE
            )
        )


def myopt(
    lr: float, grad: UnitField[np.float32], *, input: UnitField[np.float32] = ACTIVATION
) -> MyOpt:  # factory
    return MyOpt(lr=lr, grad=grad, input=input)
```

Then register in `optim/__init__.py`: `from ._myopt import MyOpt, myopt` and add
both to `__all__`. Contract points:
- The contribution is the **delta rule** `grad[dst] * input[src]`, inherited from
  `GradientContribution`; `input` defaults to `ACTIVATION`. A rule whose
  contribution differs subclasses `UpdateConnPolicy` directly, and its
  `contribution` must return what its own `combine` reduces (the build checks).
- `g` is `object` and must be `del`'d — never read globals (keeps one instance
  valid for every `GS`). Only set `needs_step_counter=True` if you truly need a
  globals-carried counter, and flag it — no shipped optimizer exercises that
  path.
- State columns default 0.0 so a regrown edge starts at rest (RigL/SET
  semantics) with zero work from the growth policy — do not special-case
  regrow-init in the optimizer.
- A `Network` using it sets `optimizer = myopt(...)`; the network collects the
  optimizer's fields and takes its update.

---

## §C — A topology generator (`topology.py`)

Return a `Block`: an object with a `num_units: int` attribute and an
`edges(key, offset_in, offset_out) -> EdgeSet` method. Read `dense`/`conv2d` in
`topology.py` first.

```python
def my_layer(n_in: int, n_out: int, *, init: Initializer = _GLOROT_UNIFORM) -> Block:
    def make_edges(key, offset_in, offset_out) -> EdgeSet:
        # build int32 from_ids/to_ids USING the passed global offsets (never local 0-based ids),
        # and a float32 weights array of the same length; all host-side numpy/jax.
        return EdgeSet(from_ids=..., to_ids=..., weights=...)

    return _EdgeBlock(num_units=n_out, _make_edges=make_edges)
```

Contract points:
- **Host-side only** — pure numpy/jax array construction, no `NetworkState`, no
  jit, no per-step logic. It runs once at build time.
- Honor `offset_in`/`offset_out` — `sequential` composes blocks by concatenating
  id spaces; your block must not assume its ids start at 0.
- You set **initial** weights only (via the `Initializer`); ongoing updates are
  the optimizer/`UpdateConnPolicy`'s job — do not bake a learning rule in here.
- Compose via `topology.sequential(input_units(n), my_layer(...), …)` and pass
  to `NetworkBuilder.from_topology`.

---

## §D — A named monoid (`monoid.py`)

Only if `sum/prod/max/min` genuinely don't cover the accumulation. Extend the
`_Named` enum and each of the reducer / identity / pairwise / (if a JAX
collective exists) collective tables consistently, and export a prebuilt
instance. **Do not** un-guard the generic `(op, identity)` path — it must keep
raising `UnsupportedMonoidError` in v1 (invariant #8). A struct accumulator is a
`dict`/`tuple` of monoids (a `MonoidTree`) — usually you want that, not a new
named monoid.

---

## §E — A new phase category (rare, invasive)

Only when the algorithm needs a phase that is not one of the ten. In order:
1. `policies/`: add a `@runtime_checkable` Protocol; `network.py`: add an optional
   `Network` class attribute and extend `_validate_traits`.
2. `phases/_phases.py`: add `_build_<name>_phase`, and wire it into the
   ordered list of `build_phases` (`phases/__init__.py`) — **decide its
   position** relative to the existing ten and justify it (it changes what
   later phases can read).
3. `sweep.py`: add the low-level gather/reduce/apply helper if the phase needs
   one not already there.
4. `step.py`/`topo.py` need no change (generic over the phase list / static).

This is a design change: write it up (an issue or design note) and get the
ordering sanctioned before implementing.

---

## Step N — Tests, docs, commit (every contribution)

Do not consider the change done until:

1. **Tests** in `tests/test_<topic>.py`:
   - The right oracle tolerance for the comparison (external oracle
     `1e-4/1e-5`; internal same-order `1e-6/1e-6`; cross-mode `1e-5/1e-5`; exact
     invariant `atol=0.0`) — and a comment saying why.
   - An optimizer ⇒ an optax-parity test marked `@pytest.mark.slow` +
     `pytest.importorskip("optax")` (see `test_optim.py`), and, if it carries
     state, a regrow-zeroing test (see `test_optim_sparse.py`).
   - Ask of each test: *if the code broke, would this fail?* Seed every RNG;
     don't override `conftest.py`'s CPU/device setup.
2. **An example** (optional but preferred) in `examples/<name>.py` demonstrating
   one clear point, with a `main()` that asserts its own success criteria so it
   doubles as an acceptance test. Reuse `mlp_xor.py`'s shared traits.
3. **Docs**: update `docs/` where relevant (a new optimizer → `docs/optimizers.md`;
   a new public symbol → it must be in `src/plastax/__init__.py`'s `__all__` and
   thus `docs/api.md`). Update `.agents/architecture.md` if you changed a
   contract or the routing. Docs-in-sync is a review condition.
4. **Types & lint**: `uv run mypy --strict src` clean; `uv run ruff check` +
   `ruff format` clean; Google-style docstrings pass pydoclint. Keep the
   `UnitField` / `ConnField` generics intact.
5. **Review**: run the **`plastax-review`** skill.
6. **Commit**: `type(scope): subject` with the
   scope from Step 0. A new optimizer is `feat(optim): …`; a topology generator
   `feat(topology): …`; a public-surface break is `feat(scope)!:` + a
   `BREAKING CHANGE:` footer + a changelog entry (`docs/changelog.md`) in the
   same commit. Let the hooks run; never `--no-verify`.

## Guardrails (things that look right but aren't)

- Reaching for `lax.cond` to skip a phase or a dead element — use elision / the
  null-slot trick instead (invariants #1, #4).
- Storing a live-edge count, or returning a state leaf whose shape depends on
  live count (invariants #3, #5).
- Reading `g` in an optimizer, or making a state field non-zero-default and
  then special-casing regrow (§B).
- A topology generator that assumes local 0-based ids or sets a learning rule
  (§C).
- Putting orchestration (bucket loop, retrace) inside a policy — that lives in
  `phases/`/`driver.py`, not in your class.
- Adding to `__all__` without a docs entry, or a public break without a
  changelog entry.
