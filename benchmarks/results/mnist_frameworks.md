# A plain MLP on MNIST: plastax, flax and torch

## 2026-12-04: every layer dense, beside rows

Plastax at commit `5ff0de9`, the same machine, versions and problem as below (JAX
0.12.0.1, CUDA 13; flax 0.12.12; torch 2.15.0+cu132; GTX 1660 SUPER). Each plastax
network twice: on connection rows (`--format rows`, `layout="auto"`) and with every layer
hinted `px.Format.DENSE` (`--format dense`). Two runs of each GPU configuration, both
given; the CPU rows once.

| Hidden layers | Parameters | Device | Framework | First step (s) | One epoch (s) | ms per step | Test accuracy |
|---|---|---|---|---|---|---|---|
| 128 | 101,770 | GPU | torch | 0.05 | 0.10, 0.11 | 0.203, 0.226 | 94.7% |
| | | | flax | 0.17 | 0.19, 0.20 | 0.415, 0.418 | 95.3% |
| | | | plastax, dense | 0.25, 0.26 | 0.20 | 0.428, 0.431 | 94.9% |
| | | | plastax, rows | 0.41, 0.42 | 0.93, 0.94 | 1.99, 2.01 | 94.9% |
| 256, 256 | 269,322 | GPU | torch | 0.05 | 0.12 | 0.249, 0.252 | 95.0% |
| | | | flax | 0.19, 0.20 | 0.19, 0.20 | 0.414, 0.421 | 95.9% |
| | | | plastax, dense | 0.30 | 0.20 | 0.421, 0.426 | 95.7% |
| | | | plastax, rows | 0.58, 0.59 | 2.19 | 4.69, 4.70 | 95.7% |
| 512, 512, 512 | 932,362 | GPU | torch | 0.05 | 0.21 | 0.445, 0.447 | 95.1% |
| | | | flax | 0.20, 0.21 | 0.20 | 0.428, 0.431 | 96.2% |
| | | | plastax, dense | 0.34, 0.35 | 0.22, 0.23 | 0.475, 0.498 | 95.9% |
| | | | plastax, rows | 0.78, 0.81 | 5.96 | 12.76, 12.77 | 95.8% |
| 256, 256 | 269,322 | CPU | torch | 2.68 | 0.45 | 0.971 | 95.0% |
| | | | flax | 0.39 | 0.66 | 1.418 | 95.8% |
| | | | plastax, dense | 0.22 | 0.49 | 1.044 | 95.6% |
| | | | plastax, rows | 0.74 | 16.44 | 35.21 | 95.7% |

(torch's first GPU run spent 3.9 s on its first step, initializing CUDA; the 0.05 s is
the second run.)

- **Dense, plastax runs a step in the time flax does:** 1.01 to 1.04 times flax's at
  128 and at 256 x 256, and 1.11 to 1.16 times at 512 x 512 x 512, on the GPU. An epoch
  takes 0.20 to 0.23 s against flax's 0.19 to 0.20 s. On the CPU, one run, it is 0.74
  times flax's (1.04 against 1.42 ms) and 1.08 times torch's.
- **torch is faster than both on the GPU at the two smaller sizes** (0.20 to 0.25 ms
  against 0.42), and level with them at the largest (0.45 against 0.43 to 0.50). flax's
  step is 0.41 to 0.43 ms whatever the size, and so is plastax's dense one: at these
  sizes a JAX step costs about what it costs to dispatch, and the networks are too small
  to show their arithmetic. `claim5_overhead.py` (the claims experiments) compares the
  step with a plain JAX step at sizes up to 1024 x 1024 and batch 512.
- **The same network on rows** is 4.6 to 26.9 times slower than dense on the GPU and 34
  times on the CPU, as recorded below for 2026-11-24 (2.08, 4.63, 12.82 ms then; 1.99,
  4.69, 12.77 now).
- **Accuracy:** dense and rows agree to 0.12 points or better at each size (the same
  initial weights, a different summation order), and lie within the spread between torch and
  flax, which start from different weights.

## 2026-11-24: connection rows only

`benchmarks/mnist_frameworks.py`, 2026-11-24. One pass over MNIST (468 batches of 128),
ReLU hidden layers, 10 linear outputs, softmax cross-entropy, SGD at 0.1 on the batch
mean. The same batches in the same order for each framework; test accuracy is computed in
numpy from each framework's trained weights.

Machine: GTX 1660 SUPER (6 GB), JAX 0.12.0.1 (CUDA 13), flax 0.12.12, torch 2.15.0+cu132,
the same host's CPU for the CPU rows. Plastax at commit `604152a`, built from a topology
(`Dense` layers, the hidden ones given ReLU unit halves as layer policies), batched step,
`layout="auto"` unless said. No `torch.compile`. "First step" includes tracing and
compiling. One run each; the CPU rows were taken while another job used the CPU.

### Time and accuracy

| Hidden layers | Parameters | Device | Framework | First step (s) | One epoch (s) | ms per step | Test accuracy |
|---|---|---|---|---|---|---|---|
| 128 | 101,770 | GPU | torch | 0.05 | 0.09 | 0.19 | 94.7% |
| | | | flax | 0.17 | 0.16 | 0.35 | 95.3% |
| | | | plastax | 0.45 | 0.97 | 2.08 | 94.9% |
| 256, 256 | 269,322 | GPU | torch | 0.10 | 0.12 | 0.25 | 95.0% |
| | | | flax | 0.23 | 0.21 | 0.45 | 95.9% |
| | | | plastax | 0.60 | 2.16 | 4.63 | 95.6% |
| 512, 512, 512 | 932,362 | GPU | torch | 0.05 | 0.24 | 0.52 | 95.1% |
| | | | flax | 0.20 | 0.20 | 0.42 | 96.2% |
| | | | plastax | 0.80 | 5.99 | 12.82 | 95.9% |
| 256, 256 | 269,322 | CPU | torch | 0.10 | 0.33 | 0.70 | 95.0% |
| | | | flax | 0.15 | 0.37 | 0.80 | 95.8% |
| | | | plastax | 0.29 | 15.50 | 33.20 | 95.7% |

Plastax learns the same thing: its accuracy is within the spread between torch and flax,
which differ in their initial weights. It is slower by 6 to 11 times at 100k parameters,
10 to 19 times at 270k and 25 to 30 times at 930k on the GPU, and by 42 to 48 times on the
CPU. Every network trains its epoch in under 16 seconds.

Plastax's time grows with the number of connections; the dense frameworks' barely moves at
these sizes, where the GPU is not yet busy.

### Plastax's batched layouts (GPU, 256 x 256)

| Layout | ms per step |
|---|---|
| `csr` (what `auto` picks at this batch size: cuSPARSE) | 4.66 |
| `triton` (the XLA edge-once product here: jax_triton is not installed) | 6.31 |
| `edge_list` | 6.28 |

### Where plastax's step goes (GPU, 256 x 256)

| Phases run | ms per step |
|---|---|
| forward | 0.93 |
| forward, loss, backward | 1.12 |
| the full step | 4.67 |

The connection update is 3.5 of the 4.7 ms. The forward pass alone is twice flax's whole
step.

The update of an optimizer in a batched step computes, for each connection, the mean over
the batch of gradient times activation. It does so one sample at a time, in a loop of 128
iterations each gathering both ends of every connection, to keep memory at the size of the
arena and not the batch times the arena. A dense framework computes the same quantity as
one matrix product. That loop, and not the sparse product of the forward and backward
passes, is most of the distance on this problem.

Not run: a convolutional network. The interface has no tied convolution yet.
