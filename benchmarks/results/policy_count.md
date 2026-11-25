# Step and compile time against the number of policies

`benchmarks/policy_count.py`, 2026-11-24. A dense network of fixed size with 1, 2 and 4
different policies in every phase (unit halves of forward and backward, and the connection
update), assigned to its layers in turn, against the same network whose layers say nothing.
Every policy computes the same thing, so the work per step is the same in every row.

Machine: GTX 1660 SUPER (6 GB), driver 620.73, JAX 0.12.0.1 (`cuda13` extra) for the GPU
rows; the same host's CPU for the CPU rows. Streaming step, 30 timed steps after the first.
"First step" is trace, compile and one step. Step times are the minimum of the 30: other
work was running on the machine, and the CPU medians moved by a factor of two between runs.

## The number of policies

At commit `af3fe5b` (stage 4, with the apply over unit runs).

| Network | Device | Policies | First step (s) | Step, min (ms) |
|---|---|---|---|---|
| 8 layers x 512, 2.1M connections | GPU | none on layers | 0.36 | 2.49 |
| | | 1 | 0.33 | 2.41 |
| | | 2 | 0.34 | 2.47 |
| | | 4 | 0.33 | 2.45 |
| 32 layers x 128, 0.5M connections | GPU | none on layers | 0.97 | 1.12 |
| | | 1 | 1.02 | 1.12 |
| | | 2 | 1.03 | 1.13 |
| | | 4 | 1.02 | 1.25 |
| 8 layers x 512 | CPU | none on layers | 0.22 | 10.23 |
| | | 1 | 0.20 | 8.86 |
| | | 2 | 0.20 | 8.89 |
| | | 4 | 0.19 | 8.54 |
| 32 layers x 128 | CPU | none on layers | 0.60 | 1.79 |
| | | 1 | 0.63 | 1.73 |
| | | 2 | 0.61 | 2.24 |
| | | 4 | 0.63 | 1.89 |

Neither the step nor the compile grows with the number of policies. Each policy is computed
for its own layers, and in a stack of dense layers each layer is already its own bucket, so
no sweep is added.

## The apply over unit runs (D5), before and after

Before is commit `439e4d6`: every unit policy's `apply` is computed for every unit at every
level and merged by a mask. After is `af3fe5b`: each policy is computed for its own units on
the level being finalized.

Step, minimum of 30 (ms):

| Network | Device | Policies | Before | After |
|---|---|---|---|---|
| 8 x 512 | GPU | 1 | 2.42 | 2.42 |
| | | 4 | 2.37 | 2.42 |
| 32 x 128 | GPU | 1 | 0.91 | 1.12 |
| | | 4 | 0.92 | 1.12 |
| 128 x 64 | GPU | 1 | 2.57 | 3.39 |
| | | 4 | 2.64 | 3.39 |
| 4 x 2048 | CPU | 1 | 77.56 | 77.95 |
| | | 4 | 77.69 | 77.56 |
| 32 x 128 | CPU | 1 | 1.68 | 1.78 |
| | | 4 | 2.21 | 2.01 |
| 128 x 64 | CPU | 1 | 2.59 | 3.68 |
| | | 4 | 4.55 | 3.86 |

First step (s):

| Network | Device | Policies | Before | After |
|---|---|---|---|---|
| 128 x 64 | GPU | 1 | 3.61 | 5.01 |
| | | 2 | 4.73 | 5.16 |
| | | 4 | 7.09 | 5.27 |
| 128 x 64 | CPU | 1 | 1.71 | 2.69 |
| | | 2 | 2.27 | 2.73 |
| | | 4 | 3.22 | 2.74 |

The apply over runs is slower for one policy in a deep, narrow network: by 23% (32 layers)
and 32% (128 layers) on the GPU, and by 42% at 128 layers on the CPU. It is no different in
a wide, shallow one. It is faster only with four policies on the CPU at 128 layers. It does
make compile time independent of the number of policies, at the price of a longer compile
for one.

A likely reason, not measured: the masked form is one elementwise select over whole columns
per level, which XLA fuses; the run form is a slice and an update of each written column per
run, which it does not, and on a network this narrow the step is bound by the number of
operations and not by their size.

## What XLA fuses, and why the run form lost

`benchmarks/compiled_ops.py` counts the operations left in the compiled step and lists what
each fusion contains. 128 layers of 64 units, one policy. "Masked" is `439e4d6`, "runs" is
`af3fe5b`.

| Step | Device | Form | Fusions | Copies | Per layer | Step, min (ms) |
|---|---|---|---|---|---|---|
| forward only | CPU | masked | 642 | 2 | 5.0 | 1.26 |
| | | runs | 642 | 129 | 6.0 | 1.44 |
| | GPU | masked | 227 | 2 | 1.8 | 0.99 |
| | | runs | 386 | 122 | 4.0 | 1.49 |
| full | CPU | masked | 1670 | 1 | 13.1 | 2.71 |
| | | runs | 1540 | 254 | 14.0 | 3.65 |
| | GPU | masked | 453 | 129 | 4.5 | 2.53 |
| | | runs | 769 | 375 | 8.9 | 3.35 |

A network this narrow is bound by the number of operations: about 1.6 to 2.0 microseconds
each on the CPU. Time follows the count, not the size of the arrays.

**The two backends fuse differently.** One level of the forward pass, masked form:

- CPU, five operations: the null-slot index (`select` over the bucket), the map (two
  gathers and a multiply), the `scatter`, the apply (`tanh` and a `select` over every
  unit), and the accumulator reset (a `select` over every unit). Nothing is fused into the
  scatter.
- GPU, two operations: one fusion with the `scatter` at its root that takes in the
  null-slot `select`, the gathers, the multiply **and the previous level's apply**; and
  the accumulator reset. An elementwise expression over a whole column is fused into
  whatever reads it, so the masked apply never becomes a kernel of its own.

**The run form breaks that on the GPU.** Writing a run is a `dynamic-update-slice`. It is
not fused into the next level's scatter, so the apply becomes a kernel again, and it is not
done in place, so each level also copies the column. The forward pass goes from 1.8 to 4.0
operations per layer. On the CPU the fusions are the same and the copies are added.

**Two changes tried on the masked form** (not in the code):

| Change | CPU ops | CPU step (ms) | GPU ops | GPU step (ms) |
|---|---|---|---|---|
| as it is | 1671 | 2.79 | 582 | 2.53 |
| no accumulator reset after a unit is written | 1419 | 2.42 | 707 | 2.50 |
| a dead connection sends its monoid's identity, in place of the null-slot index | 1416 | 2.64 | 582 | 2.48 |
| both | 1164 | 2.38 | 707 | 2.54 |

On the CPU each removes one operation per level and pass, 30% fewer operations and 15% less
time together. On the GPU neither helps: the index `select` was already fused into the
scatter, and dropping the reset left more operations, not fewer. In a wide network
(8 layers of 512) none of this moves the time on either device.

What this says about writing code XLA can fuse:

- Whole-column elementwise expressions (a `where` over every unit) are cheap: on the GPU
  they fuse into their reader. Prefer them to writing a slice.
- A slice write (`dynamic-update-slice`) is a fusion boundary and a copy. Use it where the
  work saved is large, not to save a cheap elementwise apply.
- A `scatter` is a fusion root on the GPU and takes its inputs in; on the CPU it stands
  alone. What feeds it costs nothing extra on the GPU and one operation each on the CPU.
- The floor for this design on the GPU is about two kernels per level and pass. Going
  below it means one kernel that gathers, maps and adds for a whole bucket, which is what
  the fused Triton kernel does for forward and prune.

## What was kept, 2026-11-24

The apply over unit runs was reverted to the masked apply. Two changes went in:

- A dead connection sends its monoid's identity in the edge sweep, for every device.
  Integer and boolean values keep the null-slot index: they have no infinity to be the
  identity of a max or a min.
- The accumulator of a written unit is not reset when the step is compiled for the CPU
  (`phases.resets_written_accumulators`). It is kept on the GPU, where XLA compiles fewer
  operations with it.

Full step, one policy, after both:

| Network | Device | Operations before | after | Step before (ms) | after |
|---|---|---|---|---|---|
| 128 layers x 64 | CPU | 1671 | 1164 | 2.79 | 2.27 |
| 8 layers x 512 | CPU | 111 | 84 | 8.84 | 7.52 |
| 128 layers x 64 | GPU | 582 | 582 | 2.53 | 2.56 |
| 8 layers x 512 | GPU | 37 | 37 | 2.44 | 2.39 |

The deep CPU figure is the minimum of three runs of 30 steps (2.26, 2.27, 2.29); the
machine's load average was 15 while these were taken, and one run in four read 4.25.

## A network that prunes and grows: the dead-connection change is a regression on the GPU

`examples/benchmarks/churn_probe.py`, 2026-11-24, GTX 1660 SUPER: three layers of 16,384
units, 5.4M live connections, about 64 pruned and 64 grown per bucket per step. "Before"
is `a344765` (the null-slot index); "after" is `e5ba6eb` (a dead connection sends its
monoid's identity and keeps its target index). ms per step:

| Dead slots | Step | Before | After |
|---|---|---|---|
| 1.5M per bucket (headroom 0.05, capacity 4.2M) | forward | 0.67 | 6.75 |
| | forward + prune | 0.97 | 5.49 |
| | forward + add | 9.27 | 12.15 |
| | full churn | 7.80 | 12.92 |
| 5.7M per bucket (headroom 1.0, capacity 8.4M) | forward | 0.88 | 20.24 |
| | forward + prune | 1.48 | 18.75 |
| | forward + add | 16.04 | 31.82 |
| | full churn | 14.00 | 31.34 |

The forward pass is 10 times slower with 1.5M dead slots in a bucket and 23 times slower
with 5.7M. The run was stopped before its CPU half, so there is no CPU figure.

The likely cause, not isolated by a further run: with the null-slot index a dead
connection's write is out of range and is dropped. With the identity it is a real
scatter-add of zero to the slot's stale target, and a slot that never held a connection
has target 0, so millions of writes land on one unit. The builder's notes record the same
effect from long runs of atomic adds at one address. The dense benchmark above could not
show this: it has no dead slots but the spare ones.

## The cause, isolated: scatter writes to one address

The scatter alone (`jax.ops.segment_sum` of 4.2M slots into 49,152 units, GTX 1660 SUPER),
timed with the dead slots' targets placed four ways. Both forms compile to two fusions, so
this is not a difference in what fuses.

| Live / dead | Dead slots point at | Null-slot index (ms) | Identity value (ms) |
|---|---|---|---|
| 2.7M / 1.5M | unit 0 (a slot never used) | 0.49 | 3.67 |
| | one unit in the middle | 0.49 | 2.82 |
| | random units | 0.70 | 0.78 |
| | spread evenly | 0.54 | 0.68 |
| 0.4M / 3.8M | unit 0 | 0.16 | 6.07 |
| | one unit in the middle | 0.25 | 6.12 |
| | random units | 0.27 | 0.62 |
| | spread evenly | 0.24 | 0.44 |

Two effects, the first much the larger:

1. **Writes to one address serialize.** Sending the identity to one unit costs 7 to 40
   times the null slot; sending the same identities to spread units costs 1.3 to 1.8 times.
2. **A dropped write is free; an identity is a write.** The null slot's time follows the
   live count (0.49 ms for 2.7M live, 0.16 for 0.4M). The identity form writes every slot.

Inside plastax, the churn network's forward pass, with the same three forms:

| Form | Forward (ms) | Forward + prune (ms) |
|---|---|---|
| null-slot index | 0.69 | 0.99 |
| identity value | 6.80 | 7.14 |
| identity value, dead targets spread over the units | 0.82 | 1.12 |

The same scatter on the CPU (fusions in the compiled function: 4 for the index, 3 for the
value):

| Live / dead | Dead slots point at | Null-slot index (ms) | Identity value (ms) |
|---|---|---|---|
| 2.7M / 1.5M | unit 0 | 6.55 | 6.09 |
| | random units | 6.49 | 4.85 |
| | spread evenly | 6.36 | 4.42 |
| 0.4M / 3.8M | unit 0 | 5.71 | 8.31 |
| | random units | 5.43 | 4.76 |
| | spread evenly | 5.44 | 3.82 |

On the CPU the identity is 25 to 30% faster when the dead targets are spread, about equal
with a third of the slots dead at one unit, and 45% slower with nine tenths dead at one
unit.

**What is in the code now** (`sweep.silences_dead_by_value`): the null-slot index when
compiled for a GPU, the identity value when compiled for the CPU. After it, the churn
network's forward pass on the GPU is 0.68 ms (0.67 before any of this) and the dense
128-layer network on the CPU keeps its 1164 operations and 2.3 ms.

Not done: giving never-used slots spread targets when a network is built, which would
remove the one case where the identity loses on the CPU. The churn probe did not finish on
the CPU in nine minutes at 0.54M connections, so there is no CPU figure for it.

## The churn probe on the CPU, small sizes

`examples/benchmarks/churn_probe.py`, 5 steps, with the dead-connection form forced each
way. One run each; the first two rows overlapped another job on the CPU. ms per step:

| Network | Step | By index (null slot) | By value (identity) |
|---|---|---|---|
| 60k connections, width 1024, headroom 0.05 | forward | 0.134 | 0.112 |
| | forward + prune | 0.239 | 0.119 |
| 60k connections, width 1024, headroom 1.0 | forward | 0.238 | 0.379 |
| | forward + prune | 0.248 | 0.327 |
| 200k connections, width 2048, headroom 0.05 | forward | 0.292 | 0.545 |
| | forward + prune | 0.358 | 0.498 |
| 200k connections, width 2048, headroom 1.0 | forward | 0.757 | 0.831 |
| | forward + prune | 0.586 | 1.172 |

By value is faster in the smallest network with little dead space and slower in the other
three, by up to a factor of two. The probe's buckets are rounded to a power of two, so
they hold many slots that never held a connection, all with target 0: the one-address
effect measured above, on the CPU. The dense benchmark, where by value wins on the CPU,
has almost no dead slots.

So the choice now in the code (by value on the CPU) is right for a dense network and wrong
for a network with much dead space, which is the kind plastax is for.
