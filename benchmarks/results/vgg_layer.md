# One VGG-sized convolution, hinted DENSE

`benchmarks/vgg_layer.py`, 2026-12-04, plastax at `ebc7624`. The acceptance check of
card `dense-format`: a 3 x 3 convolution from 32 x 32 x 64 inputs to 64 features,
"same" padding, at batch 128, run as one native convolution. A dense head of 10 outputs
(65,536 x 10) and softmax cross-entropy follow it; SGD at 0.01 on random data. The same
network as one jitted JAX step, its parameters donated, beside it.

Machine: GTX 1660 SUPER (6 GB), JAX 0.12.0.1 (CUDA 13),
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. The step is compiled first; the time is the mean
of 50 calls after one more. Two runs of each, both given.

| | ms per step | Peak device memory | Compiled step's temporaries | Its arguments |
|---|---|---|---|---|
| plastax, every layer DENSE | 7.30, 7.32 | 834 MiB | 243 MiB | 37 MiB |
| plain JAX | 5.94, 6.06 | 782 MiB | 241 MiB | 35 MiB |

- **It fits, with room:** 834 MiB at its peak on a 6 GiB card, 7% above plain JAX's.
  The step holds 131,084 units (the input grid, the convolution's output, the head and
  the bias units) and no connection rows (4 dense blocks: the kernel, its bias, the head
  and its bias).
- **It takes 1.21 to 1.24 times plain JAX's step.** Where the rest goes is not looked
  into here. A batched step reduces each unit column it writes over the batch
  (`batch_reduction`, owner's decision G1 in the claims plan); with 131,084 units and a
  batch of 128 each such column is 64 MiB, so that is the first place to look.
