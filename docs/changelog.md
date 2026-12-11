# Changelog

All notable changes to plastax are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) -- before 1.0, a minor release may
change the API. The first release is iterated as `0.1.0rcN` candidates. Versions come from git tags (hatch-vcs); see {doc}`development/releasing`.

## [0.1.0rc3] - Unreleased

Fused Triton kernels for the streaming churn step, plus release preparation.

### Changed

- **Breaking:** `FieldSpec` is replaced by two kinds of field, `UnitField` and
  `ConnField`. The type is given once, in the subscript or as an argument:
  `px.UnitField[np.float32]("grad", default=0.0)` or
  `px.UnitField("grad", np.float32, default=0.0)`; `default` is keyword-only
  and `FieldSpec.float32`, `.int32`, `.boolean` and `.field` are gone. A unit
  view and `UnitWrite.of` take unit fields only, a connection view and
  `ConnWrite.of` connection fields only, and `extra_unit_fields`,
  `extra_conn_fields` and an optimizer's `unit_fields` and `conn_fields` refuse
  a field of the other kind when the network class is defined.
- **Breaking:** `policies.UpdateConnPolicy` is a contribution, a combine and a
  step: `contribution(u, dst, src, c, cid, g)` is called for every use of a
  weight, `combine` (a monoid, `sum_` by default) reduces the uses, and
  `step(c, cid, g, total)` is called once per weight and returns the write.
  `incoming` and `outgoing` are gone, and with them the second pass of the
  update phase; `step` reads no units. The optional `per_sample` and
  `incoming_batched` are gone too: a batched step averages every policy's
  totals over the batch and calls `step` once, so the "mean of writes"
  reduction no longer exists, and a total that is not floating is refused
  under a batch.
- **Breaking:** the optimizers' `grad_field` argument and attribute is `grad`.
  They gain `input=`, the unit field read at the source of a connection, which
  defaults to `px.ACTIVATION`.
- **Breaking:** a network declares its behaviour by phase, each phase a pair
  with a `conn` half and a `unit` half: `forward = policies.Forward(conn=,
  unit=)`, `backward = policies.Backward(...)`, `update = policies.Update(...)`,
  `prune = policies.Prune(...)` and `grow = policies.Grow(...)`. These replace
  the class fields `forward_pass`, `backward_pass`, `update_conn`,
  `update_unit`, `prune_conn`, `prune_unit`, `add_conn` and `add_unit`.
  `ForwardPass` and `BackwardPass` are each cut in two: `ForwardConnPolicy` and
  `BackwardConnPolicy` hold `map` (and `linear_input`), `ForwardUnitPolicy` and
  `BackwardUnitPolicy` hold `combine` and `apply`. One object with all three
  may still be given as `forward` or `backward`.
- **Breaking:** a network names its optimizer as `optimizer`. An optimizer's
  `state_fields` is `conn_fields`, it gains `unit_fields`, and `update_conn()`
  is `update()`, returning a `policies.Update`. The network collects the
  optimizer's fields, so `extra_conn_fields = optimizer.state_fields` is no
  longer written.
- A `linear_input` whose unit half does not combine with the additive monoid of
  one of `plastax.monoid.LINEAR_SEMIRINGS` (today `plus_times` only) now warns
  when the class is defined; it was ignored silently. A semiring is a
  `monoid.LinearSemiring(add=, mul=)`.
- **Breaking:** the policy traits moved to the new `plastax.policies`
  package and are no longer exported at the top level. Each gained the
  `Policy` suffix: `Loss` is `policies.LossPolicy`, `UpdateConn` is
  `policies.UpdateConnPolicy`, and likewise `UpdateUnit`, `PruneConn`,
  `PruneUnit`, `AddUnit`, `ScoreAddConn`, `ProposeAddConn`, `ResetGlobal`,
  `BatchReduction` and `SoftmaxCrossEntropyLoss`. `Proposal`, `Reduction`,
  `FieldReductions`, `MeanFloatFirstRest` and `predicate_add_conn` moved
  without a rename. No
  old name is kept. `plastax.traits` is gone; `Network` is defined in
  `plastax.network` and is still `plastax.Network`.
- **Breaking:** `Driver.scan` returns a `RunResult` and no longer the stacked
  records. The per-step losses are `result.loss`, and what a `record`
  function kept is `result.records` (None when no `record` is given, where
  the losses used to be returned). `Driver.step` returns a `RunResult` too,
  where it returned None.
- `Network.policy_table()`: a layer no longer takes the network's `grow` for
  its connections. The network's rule creates connections that belong to no
  layer, so the `grow` cell of a block of connections is the layer's own rule
  or none (`-`), and a `Dense` with a bias no longer counts as differing from
  a network that grows.

- `plastax.phases` is a package. It exports `build_phases`, `build_batched_phases`,
  `BatchedPhases`, `Phase` and `StepInputs`; the phases are built in private modules
  beside it (`_walk`, `dense._passes`, `_update`, `_phases`, `_prune_fusion`, `_claim`,
  `_candidates`, `_select`, `_add_conn`), which code that reached into `plastax.phases`
  for anything else now imports from. Nothing exported from `plastax` changes.

### Added

- `@px.policy`: a policy written as a class of annotated attributes. A static attribute
  (`rate: float = 0.1`) and a field (`pre: px.UnitField[np.float32] = 0.0` for one of
  the policy's own, or with no value for one handed to it) become arguments of the
  constructor. The policy is frozen and is a value: two made alike are equal, are one
  policy to the engine, and share the fields of their own. A network adds the fields
  its policies hold, its own and its layers' (`Network.fields()`), so they need not be
  listed in `extra_unit_fields`.

- The shipped policies of backpropagation: `px.policies.WeightedSum`,
  `WeightedSumBackward`, `SumThenActivate`, `ActivationBackward`, `PassThroughBackward`
  and `SquaredErrorLossPolicy`, on two shared fields, `px.policies.GRAD` (the gradient
  at a unit's pre-activation) and `px.policies.SEED` (the loss's gradient at an
  output). A network written with them lists no field. `SumThenActivate` keeps the
  pre-activation in a field of its own, `pre`, which `ActivationBackward` is handed.
- **Breaking:** `px.policies.SoftmaxCrossEntropyLossPolicy` takes its field as `seed=`
  (was `seed_field=`), defaulting to `px.policies.SEED`, and is made with
  `@px.policy`: the network adds the field, so it no longer has to be listed in
  `extra_unit_fields`. The `LossPolicy` protocol still reads `seed_field`.
- `px.activations`: `identity`, `relu`, `tanh`, `sigmoid` and `ltu`, each a function
  and the derivative used going back. They are values, so policies made with them
  compare equal.
- `driver.predict(inputs, keep=False)` runs the forward policies alone and returns the
  outputs. The driver's state is as it was unless `keep=True`, which keeps what the
  forward policies wrote. No other phase runs and the step counter does not advance.
  On the functional layer it is `px.make_step(Net, static, phases=px.Phases.FORWARD)`,
  a step that does not donate its state; `px.Phases` is exported. A batched
  forward-only step is refused.
- **Breaking:** a layer's growth rule names no proposer. Given to a layer or a pool as
  `grow=`, a `ProposeAddConnPolicy` says `candidates` (how many it proposes in a step)
  and writes `propose(self, u, where, j, g)`; a candidate's random numbers are
  `where.rng(j)`, the layer's own stream, and `j` is a `px.ProposalIdx`. `proposer =
  "per_layer"`, `on_overflow = "drop"`, `proposals_per_proposer` and the `rng` argument
  are gone from a layer's rule, and one that still has them is refused, saying what to
  remove. A layer's slots are fixed, so what does not fit is dropped with nothing said.
  The network's own rule keeps its proposers.
- `px.layers.Pool(capacity=, grow=)`: connections grown between the units of any
  layers. Called as `pool(sources=[x, h1], destinations=[h2, out])`, with a handle or a
  list of handles on each side, it starts empty and its rule may connect any source to
  any destination that is computed after it; a candidate that is not is vetoed (under
  pipeline propagation any two units may be connected). Its slots are divided between
  the levels of its sources in proportion to how many sources are on each, and a
  candidate with no free slot on its source's level is dropped. `LayerView.random_pair`
  draws a pair the layer may hold.
- A layer that grows connections may start with none. `CreateConnections(capacity=n,
  grow=rule)` called with a `where=` that is all false has `n` free slots, kept with the
  connections that leave its sources, and what it grows is sent and trained as any other
  connection, beside layers stored as rows or run dense. With no number of slots it is
  still refused. This is the first stage of connections grown between any layers.
- **Breaking:** `px.Config`, a network's configuration, given as
  `config = px.Config(...)`: `format`, `propagation`, `representation_optimization`,
  `unit_capacity`, `seed`, `capacity_headroom`, `capacity_align`, `max_levels`,
  `kahn_max_depth`, `structural_interval` and `sharding`. They are no longer attributes
  of a network: one written in the class body is refused, naming the configuration.
  Each value is checked where the `px.Config` is written. `batch_reduction` stays on the
  network. `representation_optimization=True` and `format=px.Format.DENSE` are refused
  when the network is built, since neither is built yet.
- `px.policies.SoftmaxCrossEntropyLossPolicy(axis=)`: the outputs along that axis of
  the shape the topology returns are one group, with a softmax of its own, and the loss
  of a step is the sum over the groups (`logits.reshape(tasks, classes)` with `axis=-1`
  is one softmax for each task). With no axis every output is one group, as before. Any
  loss that declares `axis` is called once for each group. An axis the outputs' shape
  does not have is refused when the network is built.
- An activation gives a layer's units their two unit halves: by keyword,
  `px.layers.Dense(64, **relu.policies())`, or on the handle the layer returns,
  `relu(self.fc(x))`, which make the same network. On a handle it is refused for part
  of a layer's units, for units whose layer gave them a forward or backward unit policy
  of its own, for units that already have an activation, and for the network's inputs.
- `@px.globals` and `px.Globals`: a network's global state as a frozen dataclass that
  JAX reads as a pytree, with the user's values (`g.hp.lr`) and two the framework keeps,
  `g.step` and `g.seed`. A policy made with `@px.policy` has `self.rng(g, element)`: a
  stream of random numbers of its own for an element and a step, from the network's
  seed. `px.PerformanceWarning` is the category of warnings about slow declarations.

- `px.layers.Dense(..., where=)`: which pairs the layer starts with, as an array of
  booleans (destinations by sources) or a function of `(features, n_in)` that returns
  one. It is the `where=` of the layer's `weight` primitive. `px.layers.sparse(fan_in=,
  density=, seed=0)` and `px.layers.pairs(src=, dst=)` make such functions; `sparse`
  draws from its own seed, so a topology traced twice has the same wiring.

- A layer hinted `px.Format.DENSE` may be pruned and grown. A dense layer in which
  every connection has its own weight, given `prune=` (or inheriting the network's)
  or `grow=` with a `"per_layer"` rule that proposes, is masked: an array `dead` of
  the weights' shape is kept beside them, pruning sets it, growth clears it at the
  pair's one place, every product reads the weights through it, and a dead weight
  keeps its value and is not stepped. Such a layer was refused when the network was
  built. `CreateConnections(..., where=)` on such a layer starts the pairs left out
  dead, and the layer grows no more than brings it back to the number it started
  with. Still refused: a dense layer that shares its weights, and a growth rule
  that scores.

- `px.layers.MaxPool(window, stride=None, padding="valid", grad=, hint=,
  forward=, backward=)`: max pooling over the spatial axes of a handle of shape
  `spatial + (channels,)`, each channel apart. `stride=None` is the window, and
  the padding and the refusals are `Conv`'s. It creates units that reduce with
  `max` and a block of connections of weight 1 that is never trained, pruned
  or regrown, a tap outside the input left out. Two policies ship with it,
  `px.policies.MaxReduce` on the units and `px.policies.MaxPoolBackward(grad)`
  on the connections: the gradient goes back to the input that holds the
  maximum, tied inputs each receive the whole of it, and no winner is stored.
  `grad=` is the unit field the network's backward policies keep the gradient
  in; a `MaxPool` given neither `grad=` nor `backward=` in a network that has a
  backward pass is refused when the network is built. A pool is run as a
  tensor operation unless it is told a format: one `jax.lax.reduce_window`,
  with no connection rows. `hint=px.Hint(format=px.Format.COO)` stores it as
  connection rows.
- `px.layers.Skip(weight=1.0, hint=)` and `px.layers.Add(weights=, hint=,
  forward=, backward=)`: sums written with connections that are never
  trained, pruned or regrown. `skip(src, dst)` connects `src` into units that
  exist, one connection for each unit, and returns `dst`: after
  `y = self.conv(h); self.skip(h, y)`, `y` is `conv(h) + h` with no extra
  units. `add(a, b)` creates units of the shape its operands broadcast to and
  a block of such connections from each operand; `weights=(1.0, -1.0)` is a
  difference, and the `unit` half of `forward` and `backward` is where an
  activation goes. The number of operands is the length of `weights`, or two.
  The connections take the network's forward and backward connection halves
  unless the layer is given its own. Hinted `px.Format.DENSE`, each block is
  one elementwise product and has no connection rows.
- `px.layers.Conv(features, kernel_size, stride=, padding=, dilation=,
  shared=True)`: a convolution on connection rows, over a handle of spatial
  axes and then channels (1D, 2D or more). The kernel is `kernel_size +
  (channels, features)`, the `HWIO` layout of `jax.lax.conv_general_dilated`,
  whose padding conventions it follows (`"valid"` by default, `"same"`, or
  pairs). A tap that falls outside the input is not created, which is an input
  padded with zeros. `shared=False` gives every tap a weight of its own. It is
  one connection for every tap of every window. With `hint=px.Hint(format=
  px.Format.DENSE)` a shared `Conv` is run as one
  `jax.lax.conv_general_dilated` and has no rows; its backward pass and its
  update are that function's transposes. A `Conv` run so is not pruned or
  grown yet.
- `CreateConnections(src, dst, where=mask)`: pairs of the handles' broadcast
  that are not created. The weights still broadcast against the whole shape.
- Pruning and growing a shared weight at all its uses. A `PruneConnPolicy` with
  `per = "weight"`, given to a layer that shares weights, takes
  `predicate(self, c, cid, g)`, is asked once for each weight, and removes a
  weight at every use of it: what pruning a kernel entry means in RigL and in
  PyTorch's pruning. A layer's growth rule with `proposes = "weights"` returns a
  `px.policies.WeightProposal` naming one of the layer's weights
  (`layer.weight(k)`, `layer.random_weight(rng)`); a weight with no live use is
  grown back at every use, with `init(self, c, cid, g)`'s value and the default
  of every other field of the weight, so an optimizer's moments start again. A
  layer is pruned and grown by the weight or by the use, not both. Pruning one
  use of a weight, as before, is what a policy without `per` does.
- `px.LayerView`: a layer's population as its growth rule will see it,
  `num_sources`, `num_destinations`, `source(k)`, `destination(k)`,
  `random_source(rng)` and `random_destination(rng)`.
- Connection growth that belongs to one layer. A layer given
  `grow=px.policies.Grow(conn=rule)`, with a `ProposeAddConnPolicy` whose
  `proposer` is `"per_layer"` and whose `on_overflow` is `"drop"`, grows
  connections from its own sources to its own destinations into the free slots
  of its own run: `propose(u, layer, j, g, rng)` is given a `px.LayerView`.
  With `capacity=px.Capacity.INITIAL` the layer keeps at most the connections
  it started with, so pruning and growth together rewire it; a number as
  capacity lets it grow up to that. What does not fit is dropped and no
  overflow is flagged. The layout, the levels and every other layer are
  unchanged. A `ScoreAddConnPolicy` may be given to a layer too: it scores
  every pair of the layer's sources and destinations, with `selection =
  "top_k"` taking its number from `max_new_per_step`; in a batched step it
  sees the units reduced over the batch. Not run yet: a layer with sources on
  several levels, growth in a layer that shares weights or is hinted `DENSE`,
  and a network's own growth beside its layers'.
- Shared weights. `layers.Dense(features, shared=True)` uses one weight for each
  pair of a destination feature and a source at every position along the
  leading axes, and one bias for each feature; `CreateConnections` takes
  `weight_shape=`, the shape of a block's weights broadcast against its
  handles. A policy reads `c[px.WEIGHT, cid]` as before. The update of a shared
  weight combines the contributions of its live uses and takes one step, and
  the fields its `step` writes (an optimizer's moments) are kept once, with the
  weight. Pruning removes one use. A shared layer is refused with a growth
  policy, under sharding, and in a network that grows connections between any
  two units.
- `plastax.inspect`: reading connections, unit fields and counts out of a built
  network on the host.

- A network may name its initial structure: `topology` (a
  `plastax.layers.Module`), `input_shape` and `globals` as class fields of a
  `Network` subclass. `Network.build(key)` traces and materializes it into
  `(static, state)`, and `Network.init(key)` returns the `Driver` that runs it.
- Declared shapes: `NetworkStatic.input_shape` and `output_shape`, set for a
  network built from a topology. `StepInputs.inputs` and `targets` are then
  given in those shapes and the step flattens them.
- `make_step(..., outputs=True)`, `Driver.step(..., outputs=True)` and
  `Driver.scan(..., outputs=True)`: the output units' activation right after
  the forward phase, as `StepResult.outputs` and `RunResult.outputs`. Not
  available for a batched step.
- `Driver.scan(inputs, record=..., steps=...)`: a chunk of K steps as one
  device-side `lax.while_loop` over the jitted step, the state donated and
  resident, a per-step `record(StepResult)` stacked as the result. The loop
  stops itself after a step that overflowed (or, TOPOLOGICAL, needs a
  resort); the host completes that step exactly as `Driver.step` does and
  re-enters the compiled loop at the next step, so the result is step for
  step what `step` produces, whatever `check_every` is. One host round trip
  per chunk instead of one per step: the imprinting learner runs 6-7x faster
  on a GPU. The example uses it (`--chunk`, default 1000; `--chunk 0` steps
  one at a time) and can pre-size its bucket (`--edge-capacity`) so a run
  regrows nothing.
- Examples: SwiftTD as traits (`examples/swifttd.py`, with the fused
  one-step-lagged update that needs no global state, a per-step termination
  control input, and the reference implementation ported for comparison),
  the imprinting learner (`examples/imprinting_learner.py`: pattern and
  memory feature generation through `add_unit` and a global-shortlist growth
  step, removal through `prune_conn` and `prune_unit`), the synthetic
  audio-like prediction stream with its GVF-shape metrics
  (`examples/imprinting_stream.py`) and the figure script
  (`examples/plot_imprinting.py`). plastax-cpp runs the same rules on the
  same stream files, feature for feature.
- Growth-rule knob `level_cap_scope` ("source_level" default, or "step"):
  whether `max_new_per_level` caps each source level's winners or the whole
  step's, in the total order across levels. The winners are listed levels
  ascending either way, and `max_new_per_step` caps that list. plastax-cpp
  (`LevelCapScope`) and the parity reference implement both, pinned by new
  pipeline, single-domain and per-level-shortlist goldens.

- `make_step(fuse_prune=...)` ("auto", "triton", "xla", "off"): a streaming
  step can evaluate the prune_conn predicate inside the forward's edge sweep,
  so each bucket's edge columns are read once instead of twice. On an NVIDIA
  GPU with `plastax[triton]`, an unsharded linear forward runs as one Triton
  kernel per bucket. "auto" fuses only then; the decision is recorded on the
  returned step as `step.prune_fusion`. Tombstones and free-slot counts match
  the two-pass step exactly.
- `make_step(growth=...)` ("auto", "xla", "triton"): selects the add_conn
  free-slot claim. "triton" claims and writes every growing bucket in one
  jax_triton kernel instead of about 20 XLA kernels per bucket; both engines
  pick the same slots. "auto" uses Triton where it can run.
- Conformance-vector scripts (`scripts/parity_vectors.py`,
  `scripts/emit_parity_goldens.py`) that emit plastax results as goldens for
  the plastax-cpp C++ library (the five `mlp_optim_*` optimizer vectors), and
  a bit-exact NumPy port of plastax-cpp's `UniformReal` pinned to the C++
  golden.
- Benchmarks: `examples/benchmarks/fused_prune_check.py`;
  `churn_probe.py --growth`; `triton_check.py` times the backward product
  and a dead-slot fraction.
- `examples/benchmarks/growth_bench.py`, `run_growth.sh` and `plot_growth.py`:
  the time of one growth phase per strategy against live units, live
  connections and P on CPU and GPU, with a per-unit N x P fit and a
  point-by-point comparison against plastax-cpp (`benchmarks/growth.md`).
- `CITATION.cff`, contributing guide, CODEOWNERS and Dependabot config; CI
  now checks docstrings with pydoclint and builds the docs with warnings as
  errors.

- Growth-rule knobs shared by `ScoreAddConn` and `ProposeAddConn`:
  `selection` ("top_k" default, "threshold" with a per-step `threshold(g)`,
  "all"), `max_new_per_step` (a cap across source levels, level-ascending),
  `direction` ("any" default, "deeper", "same_or_deeper"),
  `allow_self_loops` (default off), `trigger` ("every_step" default,
  `("every", n)`, "on_units_added", or "when" with a `when(g)` method) and
  `on_overflow` ("flag" default, or "error" to raise). Combinations are
  validated when the `Network` subclass is defined.
- `ScoreAddConn.candidates`: "exhaustive" (default), "shortlist" (the M x M
  grid of the top-`shortlist_size` units by `importance`) or
  "shortlist_per_level" (per source level: its top-M sources x the top-M
  destinations its validity window admits; topological only).
- `predicate_add_conn(should_add, init, **knobs)` adapts a boolean predicate
  to a `ScoreAddConn` (True grows, False vetoes; `selection = "all"`,
  `dedupe_step = True`).
- `NetworkState.grown` (connections the step's growth committed),
  `NetworkState.overflow` (whether it dropped any for lack of capacity) and
  `NetworkState.units_added` (units the step's unit addition placed).
- `Network.structural_interval` (default 1) runs unit addition and growth
  (and so the resort growth triggers) only on every n-th step. Connection and
  unit pruning run every step, as in plastax-cpp.
- `Network.unit_capacity` (default None): the number of unit slots. The built
  units are live and the slots above them are free, marked in the new
  built-in `PRUNED` unit column. A slot holding no live unit is skipped by
  every pass's apply and takes no part in growth. Input and output units are
  always built units and are never pruned, so the loss is unchanged. A net
  without a capacity has no `PRUNED` column and steps exactly as before.
  `Network.max_levels` (default 1024) bounds unit levels.
- `UpdateUnit` and the `Network.update_unit` slot: `update(u, i, g)` writes
  every live unit, inputs and outputs included, after the backward pass and
  before the connection update. A batched step runs it on each sample's
  units. The unit-update conformance goldens are enforced.
- `PruneUnit` and the `Network.prune_unit` slot (requires `unit_capacity`):
  `predicate(u, i, g)` is evaluated on the pre-phase state of every live unit
  except the inputs and outputs, which are never pruned. Pruning is
  permanent: a selected unit is marked `PRUNED`, its columns reset to their
  declared defaults (it keeps its level), and every connection incident to it
  is tombstoned in the same phase. It runs every step after the connection
  update and before connection pruning, and once on the batch-mean state of a
  batched step. Declaring it under Scheme-A sharding raises
  `NotImplementedError`. The unit-prune conformance goldens are enforced.
- `AddUnit` and the `Network.add_unit` slot (requires `unit_capacity`):
  `spawn(u, parent, g)` returns whether a unit live at the start of the
  phase spawns a child and the child's level offset; `init(u, child, parent,
  g)` writes the child's fields. The i-th spawning parent by ascending id
  takes the i-th lowest free slot, ids pruned earlier in the same step
  included; a spawn with no free slot left is dropped and sets the new
  `NetworkState.unit_overflow`. A child starts at its column defaults with
  the level `clamp(level(parent) + offset, 1, max_levels - 1)`, has no
  connections, and is not a parent in its own step. The phase runs after
  connection pruning and before growth, gated by `structural_interval`, once
  on the batch-mean state of a batched step; it sets
  `NetworkState.units_added`, which the "on_units_added" growth trigger reads
  in the same step. Declaring it under Scheme-A sharding raises
  `NotImplementedError`. All unit-lifecycle conformance goldens are enforced.
- All growth_v2 conformance goldens are enforced: scoring, selection, the
  validity window, triggers and growth on the batch-mean state, including
  the per-level shortlist.
- `SoftmaxCrossEntropyLoss(seed_field)`: softmax over the output activations
  with cross-entropy against a target distribution, in the max-subtracted
  log-sum-exp form, so it stays finite for logits whose exponentials
  overflow. It matches plastax-cpp's loss bit for bit on the `loss_v1`
  conformance goldens, which both libraries enforce.
- `UnitView.gather(spec, ids)` reads one field at several units.
- Per-connection proposers (`proposer = "per_connection"`) run under Scheme-A
  sharding. Each shard proposes for its own connections; their
  `(src, dst, occurrence)` ranks and rng keys are global across shards, so
  the sharded step commits exactly what the single-device step does.
  Previously this combination raised `NotImplementedError`.

### Changed

- The `Driver` never resorts a PIPELINE network. Growth still raises
  `needs_resort` on a same-level or backward edge (the flag stays raised,
  for the caller), but only a TOPOLOGICAL network acts on it, as plastax-cpp
  sorts by level only under Topological. A pipeline net's levels are
  bookkeeping, so the resort rebuilt the bucket and retraced for nothing; the
  imprinting learner resorted 145 times in 20k steps.

- **Behaviour change.** PIPELINE growth now applies `max_new_per_level` per
  source level, as TOPOLOGICAL growth, plastax-cpp and the parity reference
  do, instead of once over the single bucket's candidates. A pipeline net
  with several source levels can therefore grow up to `max_new_per_level`
  edges per level per step; set `level_cap_scope = "step"` for the previous
  whole-step cap. `max_new_per_step` on a PIPELINE net now keeps the winners
  levels ascending (as the reference specifies) rather than in the total
  order.

- **Breaking:** an overflowing growth is finished inside the same step. When
  a step's growth claim drops selected candidates for lack of room, the
  `Driver` grows the full buckets and claims exactly those candidates, in the
  total order, at the same step; forward, backward and the updates are not
  re-run, the step counter advances once, and the result equals a step whose
  buckets were large enough from the start. Previously the whole step re-ran
  as a new step, so an overflowing step applied its learning update twice.
  `StepResult.growth_remainder` carries the dropped candidates
  (`phases.GrowthRemainder`) and `make_growth_retry(net, static)` is the
  jitted claim; `state.overflow` reads False after a `Driver.step`. The
  `Driver` now takes `batch_size`, `layout`, `fuse_prune` and `growth` and
  passes them to `make_step`, so batched steps recover the same way. The
  `grow_claim_topological_regrow` golden's `retry` block is now that claim at
  the same step, plus a `step_growth` block for the whole step's growth.
- **Breaking:** a batched step no longer averages the unit state implicitly.
  How the per-sample unit columns combine before the once-per-batch phases is
  a new policy slot, `Network.batch_reduction` (`BatchReduction`), mapping
  each unit column to a `Reduction`: `MEAN`, `SUM`, `FIRST` (sample 0) or
  `NOT_BATCHED`. `make_step(..., batch_size=B)` requires one. Every column a
  per-sample phase writes (the input scatter's `ACTIVATION`, the loss's seed
  field and each column a forward, backward or unit-update rule writes) must
  be declared `MEAN`, `SUM` or `FIRST`: an undeclared or `NOT_BATCHED` one is
  rejected when the `Network` subclass is defined (`ACTIVATION`, the seed
  field) or when the batched step is first traced (rule writes). Unwritten
  columns need no declaration and keep their value. `FieldReductions`
  declares columns one by one; `MeanFloatFirstRest()` reproduces the old
  behaviour (the mean of every floating column, sample 0 of the rest) and
  gives bit-identical results. To migrate, add
  `batch_reduction = px.MeanFloatFirstRest()` to every batched net.
  `phases.batch_mean_units` is replaced by `phases.reduce_batch_units`.
- PIPELINE growth claims per source level: each level's candidates first take
  the dead slots its own former connections left, then spill to the bucket's
  never-used tail (levels ascending); a level never takes another level's
  dead slot, and `overflow` now means the tail ran out. The new
  `NetworkState.tail_start` is the bucket's high-water mark; resort compacts
  and resets it. The `Driver` grows a PIPELINE bucket whose tail ran out (it
  previously regrew only full buckets, and looped forever when other levels'
  dead slots remained). TOPOLOGICAL growth keeps its strict per-bucket claim.
  plastax-cpp claims identically (ADR-010).
- **Breaking:** the loss is whole-output. A `Loss` declares `seed_field` (the
  float unit column its gradient seed goes to) and implements
  `calculate_loss(u, outputs, targets, g) -> (loss, seed)`, called once over
  every output unit; the framework writes `seed` into `seed_field` at the
  output ids. This replaces `per_output(u, i, target, g)`, which saw one
  output at a time and so could not express losses that couple the outputs.
  Port a per-output loss by computing over `u.gather(px.ACTIVATION, outputs)`
  and returning the summed loss with the seed vector; a loss that still
  defines `per_output` fails validation with a pointer to the new shape.
  MSE-style losses ported this way produce bit-identical results.
- **Breaking:** `AddConn` is renamed `ScoreAddConn`, and growth rules
  declare `max_new_per_level` instead of `max_candidates` (including the
  examples' `make_net(max_new_per_level=...)`). The shortlist attributes are
  now `candidates = "shortlist"` / `"shortlist_per_level"` with
  `shortlist_size`, replacing `max_candidate_units` and
  `shortlist_per_level = True`. Setting a removed name raises a `TypeError`
  naming its replacement.
- **Breaking:** score rules no longer deduplicate by default. The single
  `dedupe` flag (default on) is replaced by `dedupe_live` and `dedupe_step`,
  both defaulting off as on the propose path, so a score rule regrows live
  edges as parallel edges unless it sets `dedupe_live = True`.
- **Breaking:** the per-level shortlist's destination pool is the rule's
  validity window (gap and `direction`) rather than strictly deeper units; a
  rule that relied on the old pool declares `direction = "deeper"`.
- Growth selection commits in the total order even when the budget equals
  the candidate pool. Previously such a step committed in candidate order,
  which decided which candidates an overflowing bucket dropped.
- **Breaking:** `ProposeAddConn` declares who proposes. Rules carry a
  `proposer` ("per_unit" — the default — "per_connection", or "global"), and
  `propose` takes the proposer-specific signature with a counter-based `rng`
  argument (`plastax.rng`) keyed by the network seed, the step counter and the
  proposing site, so proposal streams replay exactly and vary per step. The
  `num_proposals` attribute is now `proposals_per_proposer`, and the single
  `dedupe` flag is two opt-in stages, `dedupe_live` and `dedupe_step`, both
  defaulting off (a duplicate proposal grows a parallel edge by design).
  Existing rules: declare `proposer = "global"`, accept (and ignore) `rng`,
  and spell out the dedupe stages. A new `Proposal` NamedTuple names the
  `(src, dst, score)` triple.
- Topological networks with a growth rule now allocate a connection bucket
  for the deepest unit level, so growth can source edges there (they commit
  backward and trigger a resort), matching the C++ implementation and the
  conformance goldens. Candidates sourced at the deepest level were
  previously dropped without trace; score rules that relied on that silent
  window should veto with `-inf` (a merely-low finite score is still a
  candidate).
- Growth selection follows a deterministic total candidate order:
  `(-score, src, dst, candidate index)` ascending. Distinct scores select
  exactly as before; score ties now resolve by the lower source id, then the
  lower destination id, then the earlier candidate, instead of by candidate
  position alone — identical across backends and matching the C++
  implementation. A NaN score now sorts last (it was already vetoed at
  commit).
- **Breaking:** the growth window moved off the network onto the growth rule.
  `Network.neighbourhood` is removed; set `max_level_gap` (int, default 1, read
  structurally) on the `AddConn`/`ProposeAddConn` policy instead. A subclass
  that still sets `neighbourhood` fails validation with a pointer to the new
  name. Window semantics are unchanged.
- The add_conn phase is assembled from named, individually testable stage
  functions (`candidates_grid`/`candidates_shortlist`/`candidates_per_level`/
  `candidates_propose`, `apply_validity`, `dedupe_live`, `dedupe_step`,
  `select`); the computation is unchanged.
- `layout="auto"` keeps the Triton batched product through batch 64.
- The fused prune feeds its free-slot counts straight to the Triton claim.
- The CIFAR dynamic-sparse baseline rewires on device.
- Contributor documentation moved into the docs site (Development section).

### Fixed

- The Triton batched kernel masks dead slots and pre-reduces runs of equal
  targets in the backward product.
- jaxtyping's import hook no longer instruments the Triton edge kernel.
- A topological `topo.resort` raises `ValueError` when the live connections
  contain a cycle (growth can commit one, through an input or between
  same-level units), as plastax-cpp's level recompute does; it used to
  level the cycle units at the relaxation bound. The new `topo.has_cycle`
  makes the check. `topo.initial_levels` takes `input_ids` and keeps them at
  level 0 when an acyclic edge feeds them, as `recompute_levels` does; a
  cycle through an input still raises.

- A step under Scheme-A sharding fails no longer. Its `shard_map` was given a spec for
  each field of the state, listed by hand, and lacked the store of shared weights and
  the dense blocks' arrays added in this release; the spec is now built from the
  state's fields.

### Performance

- Growth on the GPU sorts the total candidate order with three stable
  one-key radix passes from 2^17 candidates (CUB, where the four-key sort
  ran as XLA's merge network), ranks the source levels in one pass, and
  claims every bucket's slots in one batched XLA claim. The committed edges
  are unchanged. Steady-state growth-call times on an RTX 5000 Ada: per-unit
  0.56 -> 0.36 ms at 262K candidates and 197 -> 24 ms at 32M, exhaustive
  N = 4096 98 -> 16 ms; the per-unit phase runs 72 kernels instead of 123.
- The XLA claim counts `grown` from its commits instead of reducing every
  dead mask twice: a global proposer's growth call takes 2.3x less on CPU.
- `growth_bench.py` warms up for 20 calls before timing (the GPU floor was
  overstated by up to 0.3 ms) and records the calls warmed up.

- A network whose every layer is hinted `px.Format.DENSE` runs its forward pass, loss
  and backward pass on one array for each run of consecutive units, and joins its unit
  columns once, at the end of the step; a dense block's update writes its weights in
  place; a bias is added without reading its constant unit. On a GPU, the step of a
  784-512-512-10 MLP takes 1.11 to 1.45 times as long as plain JAX's (1.35 to 2.10
  before), over hidden widths 256 to 1024 and batches 32 to 512, measured before the
  bias change, which takes off a further 1 to 4%.

## [0.1.0rc2] - 2026-10-01

Scale work: in-place structural churn at a cost that follows the churn, a
leaner and faster arena, batched steps with CSR / Triton backends, and TPU
readiness.

### Added

- `ProposeAddConn`: growth from policy-emitted proposals
  (`num_proposals`, `propose(u, j, g) -> (src, dst, score)`) instead of a
  candidate grid, so growth costs O(k) per step (plastax-cpp's sampled
  `GrowFanout`). Proposals may grow **parallel edges** unless the policy sets
  `dedupe = True` (an exact per-step check).
- Batched steps: `make_step(net, static, batch_size=B)` for feed-forward
  (TOPOLOGICAL) nets. plastax remains streaming-first; batching is a
  convenience. Optimizer bundles reduce exactly (one step on the batch-mean
  gradient, via new `per_sample` / `incoming_batched` hooks); other update
  rules average per-sample changes.
- `make_step(..., layout=)` for batched linear passes (a pass declaring
  `linear_input`): `"edge_list"`, `"csr"` (per-step CSR view + cuSPARSE on
  NVIDIA), `"triton"` (an edge-once Triton kernel via jax_triton on NVIDIA,
  an XLA edge-once product elsewhere), or `"auto"`.
- Aligned bucket capacities: `capacity_policy(align=)`, `capacity_align` on
  the builders, and `NetworkStatic.capacity_headroom` / `capacity_align`, so
  build, `grow_bucket` and `resort` size buckets with one policy.
- `Driver(check_every=N)`: read the overflow / resort flags every N steps
  instead of after every step.
- Optional extras: `cuda13`, `triton` (jax-triton), `tpu` (libtpu, also for
  ahead-of-time TPU compilation on any host).
- `examples/benchmarks/`: churn / layout / sort probes, `triton_check.py`,
  and `tpu_aot_check.py` (compile every step type for a TPU topology without
  a TPU).

### Changed

- Buckets are laid out source-major `(dead, from_id, to_id)` instead of
  destination-sorted; scatter-adds no longer serialise on one destination
  (GPU forward up to 3.3x faster). Results change only in float summation
  order.
- `Network.add_conn` is typed `AddConn | ProposeAddConn | None` (since renamed `ScoreAddConn`).
- `topo.resort` keeps the build's headroom and never shrinks a carried-over
  bucket.
- No sweep passes a sorted-segment hint any more (`indices_are_sorted`).

### Fixed

- The add_conn duplicate check overflowed int32 once `num_units > 46340`
  (distinct pairs collided).
- The forward passed `indices_are_sorted=True` on buckets that in-place churn
  had un-sorted (undefined behaviour in XLA).
- `build_add_conn_phase` materialised the `num_units^2` candidate grid for
  every policy, even proposal and shortlist ones.
- Batched mean-of-writes no longer drifts columns a rule does not write.
- Scheme-A: batched CSR products are all-reduced across shards.

### Performance

- Synthetic churn at 300M edges (k = 64 edges per level): 144 ms -> 13.7 ms
  per step on an RTX 5000 Ada; state 4.1 GB. On the plastax-cpp synthetic
  benchmark's grid (64 units churned per update) plastax is 3.7-3.9x faster than a
  tuned CSR + CUB rebuild from 50M edges up and 1.3-1.6x behind hand-written
  C++ in place.
- Free-slot claim by a two-level search; unrolled binary searches; no top_k
  when every proposal fits; faster host builds (packed-key sort).

## [0.1.0rc1]

First release candidate: the v1 core -- declarative traits over a
struct-of-arrays edge arena; pipeline and topological propagation; forward,
loss, backward, update_conn, prune_conn, add_conn and reset_global phases;
named-monoid combines; donation-based in-place state; the host driver's
grow / resort retrace protocol; Scheme-A multi-device sharding; optimizer
bundles (SGD, momentum, Adam, AdamW, RMSprop).

[0.1.0rc3]: https://github.com/Sir-NoChill/plastax/compare/v0.1.0rc2...HEAD
[0.1.0rc2]: https://github.com/Sir-NoChill/plastax/compare/v0.1.0rc1...v0.1.0rc2
[0.1.0rc1]: https://github.com/Sir-NoChill/plastax/releases/tag/v0.1.0rc1
