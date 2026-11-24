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
