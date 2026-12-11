# AGENTS.md — plastax

Instructions for coding agents working in this repository. Read this file
first, then load the reference docs and skills it points to **before** you
write code. Everything here is binding: a rule in this file beats the style of
the surrounding code.

> This file is agent-agnostic (the `AGENTS.md` convention). Nothing here
> overrides the safety rules in your agent's system prompt.

---

## What plastax is

plastax expresses a **dynamically structured, highly sparse** neural network
(90–99 %+ of weights absent) as a set of *declarative traits* over a
**struct-of-arrays (SoA) edge arena**. A `plastax.Network` subclass declares —
as class attributes, not overridden methods — its forward/backward passes,
loss, connection-update rule, prune/grow policies, per-unit and per-edge
fields, and propagation model. At **trace time** the library assembles and
`jax.jit`-specializes the corresponding step function; the step donates the
whole state pytree and runs in place.

The claims (owner's wording, 2026-12-02; the experiments and what blocks each
are in the workspace's `experiments/claims/`):

1. **Churn.** Network step execution time grows slowly (sub-logarithmic) with
   the network churn.
2. **Memory.** Networks representable in plastax have a memory footprint
   proportional only to the number of active connections: pruned and sparse
   networks actually do decrease in memory occupancy, in contrast to other
   frameworks (mask-based dynamic sparse training, SET or RigL, keeps weights,
   gradients **and optimizer state** dense).
3. **Crossover.** Above some characteristic ratio between size and sparsity,
   plastax and sparse representations of neural networks will invariably
   perform better than their dense counterparts.
4. **Parity with expressivity.** Plastax performs comparably to existing neural
   network frameworks (jax, pytorch) when representing traditional, static
   neural networks, while simultaneously providing comparatively increased
   expressivity for neuron-centric techniques.

Claim 4 replaces the earlier position that static dense-matmul parity was an
explicit non-goal: a static network is now expected to cost about what it
costs in plain JAX.

The mental model in one line:

```
Network subclass (network.py) ──build_phases──▶  ordered pure phases (phases/)
                                    │
                              make_step (step.py): scatter inputs, run phases,
                              wrap in shard_map? then jax.jit(donate_argnums=0)
                                    │
                              Driver (driver.py) host loop: run step; on overflow
                              grow_bucket + retrace; on needs_resort (TOPOLOGICAL)
                              → topo.resort + retrace. Driver.scan: K steps in one
                              device-side while loop, same protocol per chunk
```

---

## Golden rules (non-negotiable invariants)

These are design decisions already made. Violating one is a failed change
**even if tests pass**. The full list with rationale is in
[`.agents/invariants.md`](.agents/invariants.md); the short form:

1. **Phase elision is Python-level.** An absent trait slot (`None`) contributes
   *zero* equations to the jaxpr. Never gate phase presence with `lax.cond`.
2. **All shapes static.** Leaf mutation never retraces. The *only* retrace
   events are bucket growth (`state.grow_bucket`) and level reassignment
   (`topo.resort`) — both host-side, both producing a new `NetworkStatic`.
3. **Live counts are derived** from tombstone (`DEAD`) masks, never stored.
4. **Dead slots via the null-slot trick** (redirect index to `num_units` /
   bucket capacity so `segment_reduce` with `FILL_OR_DROP` drops it). Never a
   boolean-masked gather that changes shape.
5. **The step is shape-preserving on the state pytree** so every leaf donates;
   the "donated buffers were not usable" warning is promoted to a **hard error**
   in CI (`pyproject.toml` filterwarnings).
6. **Policies are pure, vmapped, and written for one element.** They see
   `UnitView`/`ConnView` and return `UnitWrite`/`ConnWrite` records, never raw
   columns. A policy writes only its own element. It reads any unit, and any
   connection of its bucket; a connection's fields that belong to a shared
   weight are the weight's, the same through every use.
7. **Type discipline.** `mypy --strict` must pass (it is the authoritative CI
   gate; `ty` is the fast pre-commit pass). Keep `UnitField`/`ConnField` generic typing
   intact end to end.
8. **Out of v1 scope — do not implement, even partially:** the Scheme-A
   sharded path of unit pruning and addition (both raise
   `NotImplementedError` under sharding), generic `Monoid(op, identity)` lowering (raise `UnsupportedMonoidError`),
   `jax.Ref` arenas, hijax, MLIR emission. (Multi-device *Scheme-A* sharding
   *is* implemented; `shard.py` Scheme-B is host-side partitioning math only.)

---

## Module map

`src/plastax/` — each module's commit **scope** is in parentheses (see
`docs/development/scopes.md`). Detailed per-module contracts: [`.agents/architecture.md`](.agents/architecture.md).

| Module | Scope | Responsibility |
|---|---|---|
| `_types.py` | `types` | Index NewTypes (`UnitIdx`/`ConnIdx`), `UnitField`/`ConnField` SoA-column descriptors, built-in columns (`FROM_ID`/`TO_ID`/`DEAD`/`WEIGHT`/`ACTIVATION`/`LEVEL`), `Propagation`, `ShardSpec`, `Format`, `Hint`, and `Config` (a network's configuration: the plain values that are not policies, checked where it is written; `Network.config`). Dependency-graph **leaf** — no plastax imports, no JAX compute. |
| `_globals.py` | `state` | `@px.globals` and `px.Globals`: a network's global state as a frozen dataclass and pytree, with the user's values and the two the framework keeps, `step` and `seed` (`Network._globals_on_device` sets them, `step._completed` raises the step). `PerformanceWarning`. |
| `activations.py` | `policies` | `px.activations`: `Activation` (a function and the derivative used going back, each over an array of any shape) and the shipped `identity`, `relu`, `tanh`, `sigmoid`, `ltu`. An activation gives a layer's units their two unit halves: `relu.policies()` as a layer's keywords, or `relu(h)` on a handle, which sets them on the whole unit blocks the handle names (`Record._activate`). The shipped backpropagation policies and the fields `GRAD` and `SEED` are in `policies/_shipped.py`. |
| `monoid.py` | `monoid` | `Monoid[Acc]` + `MonoidTree`; named `sum/prod/max/min` lowered to `segment_*`, `combine_pairwise`, `collective` (all-reduce). Arena-agnostic pure algebra. |
| `state.py` | `state` | Two-tier state: `NetworkStatic` (hashable jit cache key) + `NetworkState[GS]` (mutable SoA pytree). `make_empty_state`, `live_conn_count`, `grow_bucket`. |
| `views.py` | `views` | `UnitView`/`ConnView` (read, indexed by `(UnitField, UnitIdx)` / `(ConnField, ConnIdx)`) and `UnitWrite`/`ConnWrite` (write records). `LayerView`: a layer's sources and destinations, static, for the layer's growth rule. Deliberately **not** pytree-registered. |
| `network.py` | `network` | `Network` base class: the phase fields (`forward`, `backward`, `loss`, `update`, `optimizer`, `prune`, `grow`, `reset_global`), `config` (a `px.Config`; a configuration value written in the class body is refused), `__init_subclass__` validation, `Network.resolved()`. For a network with a `topology`: `build` and `init` (trace, resolve, check, refuse what the engine cannot run, materialize), `policy_table()` and `faults()`. The **declarative surface**. |
| `policies/` | `policies` | The policy `Protocol`s, each ending in `Policy` (`ForwardConnPolicy`, `ForwardUnitPolicy`, `BackwardConnPolicy`, `BackwardUnitPolicy`, `UpdateConnPolicy` (a `contribution` per use of a weight, a `combine`, one `step`), `UpdateUnitPolicy`, `PruneConnPolicy`, `PruneUnitPolicy`, `AddUnitPolicy`, `ScoreAddConnPolicy`, `ProposeAddConnPolicy`, `LossPolicy`, `ResetGlobalPolicy`, `BatchReductionPolicy`) + `predicate_add_conn`, the two policies max pooling ships (`MaxReduce`, `MaxPoolBackward`), and the phase pairs (`Forward`, `Backward`, `Update`, `Prune`, `Grow`). Reachable only as `px.policies.*`, but for `@px.policy` (`_policy.py`), which is also `px.policy`: it writes a policy class's constructor from its annotated attributes (static values, fields of its own, fields handed to it), makes the policy a frozen value, gives it `self.rng(g, element)` (a stream of `plastax.rng` keyed by the seed, the step, the policy and the element), and gives it `unit_fields` and `conn_fields`, which `Network.resolved()` and `Network.fields()` add to the network's columns. |
| `sweep.py` | `sweep` | Primitive gather → vmapped map → `segment_reduce` → masked apply, one bucket at a time; conn-update sweeps (`build_conn_update`: a `contribution` for every connection, `reduce_over_uses`, one `step` per weight). The low-level engine. |
| `phases/` | `phases` | `build_phases` (`__init__.py`): compiles declared traits into the ordered phase tuple (forward → loss → backward → update units → update connections → prune units → prune connections → add units → add connections → reset_global), eliding absent slots; `build_batched_phases` picks how a batch's passes run. `StepInputs`. The package exports only those entry points; the rest is in private modules: `_walk` (passes over connection rows and whole unit columns), `dense/_passes` (dense blocks: their update, and the passes of a network with no rows by runs of units), `dense/_structure` (dense blocks: their pruning and their growth, by a mask of their weights), `_update` (connection update on rows), `_phases` (the per-phase builders), `_prune_fusion`, growth in `_claim`, `_candidates`, `_select`, `_add_conn`; `_scopes` and `_product` are shared by them. |
| `layer_growth.py` | `phases` | Connection growth that belongs to one layer: `build_layer_growth_phase` runs each `GrowScope` (`layers/_scope.py`) in turn. A layer's `propose` is called with a `LayerView`; proposals outside the layer's two ends are vetoed; the claim is `phases._claim.xla_claim` on the layer's own run of slots, and what does not fit is dropped. |
| `dense.py` | `dense` | The dense format: a block of connections with no rows, run as one tensor product (`product`, `product_transpose`, `totals`, `step`, `conn_columns`, `read`, `add_into`) over a `state.DenseBlock`: the forward and backward passes and the update, one sample or a batch. Its policies declare `linear_input` and `product_of`. A layer is put in it with `hint=px.Hint(format=px.Format.DENSE)`. A layer in which every connection has its own weight may be pruned, and grown by a rule that proposes: its block is masked (`DenseBlock.masked`), with an array `dead` beside its weights that `prune` sets and `grow` clears (at a pair's one place, `place_of`), `weights` reads every product through, and `step` leaves a dead weight's values alone. A pair left out with `where=` starts dead, and the block's growth keeps to the number it started with (`DenseBlock.capacity`). One kind of block is not a product: a max pooling (`DenseBlock.pool`), which is `pool` (`jax.lax.reduce_window`) going forward, combined into a `max` accumulator by `max_into`, and `pool_transpose` going backward. |
| `topo.py` | `topo` | Level assignment (`initial_levels`, `recompute_levels`), `resort` (rebucket after structural change), `capacity_policy`. |
| `step.py` | `step` | `make_step`: cached assembly, input scatter, jit, donation, Scheme-A `shard_map` wrap. `StepResult`. |
| `builder.py` | `builder` | Host-side eager construction: `NetworkBuilder` (`add_unit`/`add_conn`/`finalize`/`from_topology`/`from_edges`). `from_edges` is the vectorized whole-array path (no per-edge Python); `from_topology` and `finalize` route through its shared `_assemble` core. |
| `driver.py` | `driver` | Host control loop: retrace/overflow/resort protocol around one jitted step, or around a device-side chunk loop (`Driver.scan`). |
| `topology.py` | `topology` | Host-side topology DSL: `dense`, `conv2d` (unrolled per-edge), `input_units`, `sequential`, `Block`/`EdgeSet`/`Topology`. |
| `shard.py` | `shard`* | Scheme-B band-partition math (`balanced_level_cut`). Pure numpy. (*commit under `topo`/`step` per `docs/development/scopes.md` — `shard` has no dedicated scope; ask if unsure.) |
| `layers/` | `layers` | Declaring a network's structure: `Module`, handles (`Units`), the two primitives `CreateUnits` and `CreateConnections`, `Pool` (connections grown between the units of any layers; it starts empty and has a run of slots on each level of its sources), `Dense` (all-to-all, or the pairs `where=` marks; `sparse` and `pairs` in `_wiring.py` make masks from a layer's shape) and `Conv`, `Skip` and `Add` (sums written with frozen connections), `MaxPool` (units that reduce with `max` and frozen connections from each window; `_window.py` is the window arithmetic it shares with `Conv`), the build record (`trace`, `Record`), `materialize`. A layer may be given policies of its own: `resolve` gives each block's against the network's (`PolicyTable`), and `check` traces every policy with abstract values and returns the faults (`Fault`). |
| `optim/` | `optim` | Optimizer *bundles*: `sgd`, `momentum`, `adam`, `adamw`, `rmsprop`. Each = `conn_fields` and `unit_fields` (`opt/…` columns) + `update()`, an `Update` pair whose `conn` half is a `step` over the shared `GradientContribution(grad, input)`. |
| `inspect.py` | `inspect` | Reading state back out of a built network, host-side, numpy in and out: `connections` (`.src`/`.dst`/`.field`), `unit_field`, `unit_ids`, `sources`, `destinations`, `num_units`, `num_connections`. Takes a `Driver`, a `(static, state)` pair or a bare `NetworkState`. |

**Public API stability boundary** = `src/plastax/__init__.py`'s `__all__` (50
names). Breaking any of them is a `type(scope)!:` change with a
`BREAKING CHANGE:` footer and a changelog entry (`docs/changelog.md`).
Names reachable only via submodule import (`plastax.topo.*`, `plastax.shard.*`,
`plastax.state.live_conn_count`, `plastax.phases.build_phases`) are
semi-internal but tests reach into them — renaming still has blast radius.

---

## How to make a change

1. **Route the change.** Decide which module owns it — use the map above,
   [`.agents/architecture.md`](.agents/architecture.md), or invoke the
   **`plastax-architecture`** skill. Most new algorithms are a *new policy class
   implementing an existing Protocol* and touch **no framework module** — see
   the **`plastax-algorithm-scaffold`** skill.
2. **Respect the invariants** (above / `.agents/invariants.md`). If a change
   seems to require breaking one, stop and surface it — it is almost always the
   wrong approach.
3. **Write Google-style docstrings** on the public surface (see below).
4. **Add tests** in `tests/test_<topic>.py` with the right oracle tolerance and
   markers (see [`.agents/architecture.md`](.agents/architecture.md) §Testing).
   If the code broke, the test must fail.
5. **Update docs** that the change touches (`docs/`, README, `.agents/`).
   Docs-in-sync is a review condition.
6. **Review** with the **`plastax-review`** skill before committing.
7. **Commit** under the commit protocol (below). Let the hooks run.

---

## Docstrings, linting, types

- **Docstrings: Google style**, enforced on `src/plastax` by ruff `D`
  (`convention=google`) **and** pydoclint (`--style=google`). Types live in the
  signature, never duplicated in the docstring. Public dataclass fields go in
  `Attributes:`; PEP 695 type params in `Type Args:`. `__init__` docstrings are
  intentionally omitted (documented on the class; `D107` ignored, `DOC301`
  enforced). Tests and examples are exempt. `Raises:` is curated: it lists the
  exceptions that are part of the function's interface, including those raised
  by functions it calls. pydoclint's raise checking is off
  (`--skip-checking-raises=True`) because it only sees the function's own
  body. An exception raised only when the documented contract is violated need
  not be listed. Wrap and re-raise (`raise X(...) from error`) only where the
  caller adds context such as the layer's path or the network's name.
- **Lint/format: ruff** (`E/F/I/UP/B/ANN/D`), autofix + `ruff-format`. `F722`
  is disabled repo-wide — do not add `# noqa: F722` on jaxtyping string
  annotations.
- **Types: `ty` (fast, pre-commit) + `mypy --strict` (authoritative, CI /
  pre-push).** If `ty` false-positives on a load-bearing jaxtyping annotation,
  silence it with a rule-scoped ignore and explain why in a comment —
  never weaken the mypy gate.
- Full toolchain reference: `docs/development/tooling.md`.

---

## Performance-sensitive code: what XLA fuses

A step is traced to many small array operations and XLA fuses some of them into
one kernel. A network of narrow layers is bound by the **number** of compiled
operations, not their size, so how code is written decides its speed. Measured
2026-11-24 (`benchmarks/results/policy_count.md`); check a change the same way,
on **both** devices, with `benchmarks/compiled_ops.py`, which counts the
operations left in a compiled step and lists what each fusion contains.

- **The CPU and the GPU compile the same step differently, so the lowering may
  depend on the device.** On the GPU a `scatter` is a fusion root that takes in
  what feeds it (gathers, selects, the previous level's apply): about two
  kernels per level of a pass. On the CPU nothing fuses into a scatter: about
  five operations per level. A change that removes an operation on one can add
  one on the other; `phases.resets_written_accumulators` is an example, on for
  the GPU and off for the CPU.
- **Prefer an elementwise expression over a whole column** (`jnp.where(mask,
  new, old)`). On the GPU it fuses into whatever reads it and costs no kernel.
- **A slice write is a fusion boundary and a copy.** `x.at[a:b].set(v)` becomes
  a `dynamic-update-slice`: the reader after it cannot fuse through it, and the
  column is copied because it is not updated in place. Use it where the work it
  saves is large (a policy that applies to one layer's run of a shared bucket),
  not to skip a cheap elementwise function. Applying units over the runs of one
  level in place of a mask made a deep network 23 to 42% slower.
- **Mask a scatter by its indices, not its values.** An out-of-range write is
  dropped for free; an identity value is a real write. Sending identities saves
  one operation per bucket on the CPU in a dense network and loses, on both
  devices, as soon as there is dead space (card `dead-slot-targets`).
- **Never send many scatter writes to one address.** A GPU scatter-add
  serializes on a shared target: 1.5M dead slots all adding zero to unit 0 made
  the forward pass ten times slower, and spreading the same writes over the
  units removed all but a fifth of that. Dense benchmarks do not show this;
  **measure a network with dead slots too** (`examples/benchmarks/churn_probe.py`).
- **A device-dependent choice needs a proof that the result is the same**, and
  a test that runs both forms on whole steps, since CI compiles for the CPU
  only.
- Time on a quiet machine and report the minimum; medians moved by a factor of
  two under load. A `perf` commit cites its numbers.

---

## Errors

- **Every error plastax raises derives from `PlastaxError`** (owner, 2026-11-23), so a user
  can tell a framework error from a Python error. New code does not raise a bare
  `TypeError`, `ValueError` or `RuntimeError` at a user.
- **This is in progress.** The base class and the taxonomy do not exist yet: the proposal
  is `plans/20261123T151705Z-error-taxonomy.md` at the workspace root (card
  `error-taxonomy`). Until it lands, raise the nearest existing family (`BuildError`,
  `ShapeError`, `UnsupportedMonoidError`) and do not invent a new class.
- **A message says** what cannot be done, where (the layer's path, the network's name),
  what was given against what was expected, and what to do. It names what the user wrote,
  never an internal (a bucket, a column, a phase builder).
- **Refuse, never run wrong.** A network the engine cannot run as declared is refused when
  it is built, by name. It is not run with different policies.

---

## Commit & hook protocol (mandatory)

- **Every commit is `type(scope): subject`** with a **mandatory scope**, one
  scope per commit. `type` ∈ `docs/development/tags.md`, `scope` ∈ `docs/development/scopes.md`. A diff spanning
  many scopes is a signal to split the commit.
- Commit under your own configured identity (the repo ships no commit
  wrapper). Breaking public-API changes use `type(scope)!:` +
  `BREAKING CHANGE:` footer + a changelog entry in the same commit.
- **The hooks are the gate. Never use `--no-verify`.**
  - **pre-commit:** trailing-whitespace/EOF/toml/merge-conflict, ruff (autofix),
    ruff-format, pydoclint, `ty check`.
  - **commit-msg:** `scripts/check-commit-msg.sh` enforces the type(scope)
    grammar against `docs/development/tags.md`/`scopes.md` (single source of truth).
  - **pre-push:** `mypy --strict src`, then the fast tier `pytest -m "not slow"`
    in parallel over a JAX compilation cache (tiers: `docs/development/tooling.md`).
- Install (once): `uv run pre-commit install --hook-type pre-commit --hook-type commit-msg --hook-type pre-push`.

---

## Environment

All commands from the repository root. Interpreter pinned to 3.13 (`.python-version`);
`requires-python >= 3.12`.

```bash
uv sync                     # .venv + editable install + dev group
uv run pytest -m "not slow" # fast suite (what pre-push runs)
uv run pytest               # full suite (includes optax/C++ oracle parity)
```

While a feature is being built, run its own tests after each change and the rest at
the end of a stage: `uv run pytest tests/interface -q --smoke=<feature> -n 8`. A feature is
a list of test files in the `SMOKE` table of `tests/interface/conftest.py`. **When you start
a feature that has no entry, or one small enough that its tests are a few files, add an
entry for it first**, and add each new test file to it as you write it
(`tests/interface/README.md`, "Faster runs").

Tests force `JAX_PLATFORMS=cpu` and fake 4 CPU devices (`tests/conftest.py`) for
determinism and to run sharding tests without accelerators. GPU-scaled sparse
work uses a separate venv (see the sparse example docstrings).

---

## Agent tooling in this repo

Skill playbooks live in [`.agents/skills/`](.agents/skills/) (versioned in-repo,
not under `.claude/`, so they are shared). Read a skill's `SKILL.md` and follow
it; see [`.agents/README.md`](.agents/README.md) for how to make them invocable
as slash-skills on your machine.

| Skill | Use it when |
|---|---|
| **`plastax-architecture`** | You need the project layout and where a contribution goes. Start here on any unfamiliar change. |
| **`plastax-algorithm-scaffold`** | You are adding a plasticity algorithm, optimizer, phase, topology generator, or monoid. Gives the exact contract, touchpoints, template, and test/docs/commit checklist. |
| **`plastax-review`** | Before committing/pushing, or on any "review this" request. Multi-role review tailored to plastax invariants, JAX/trace contracts, and oracle parity. Powers a review pass on top of the deterministic hooks. |

Reference docs (agent-facing, deeper than this file):

- [`.agents/architecture.md`](.agents/architecture.md) — full layout, per-module
  contracts, data flow, contribution routing, testing conventions.
- [`.agents/invariants.md`](.agents/invariants.md) — the non-negotiables, with
  rationale and how each is enforced.
- [`.agents/glossary.md`](.agents/glossary.md) — arena, tombstone, monoid,
  level, bucket, phase elision, null-slot trick, retrace, Scheme-A/B, and the
  rest of the vocabulary.
- [`.agents/README.md`](.agents/README.md) — index of the above.

Human-facing contributor docs: `docs/development/` (tooling, commit tags and
scopes, releasing), published with the Read the Docs site.
