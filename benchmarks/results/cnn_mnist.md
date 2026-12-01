# A convolutional network on MNIST

`benchmarks/cnn_mnist.py`, 2026-11-30, plastax at `e829487`. 28x28x1 inputs, a 3x3
convolution with stride 2 to 8 channels and ReLU (13x13x8), a second to 16 channels
(6x6x16), and a dense head of 10 outputs. The convolutions share their kernels and are
stored as connection rows: 55,568 connections for 1,248 shared weights (the two kernels
and their biases). One pass over the training images in batches of 128 (468 steps), SGD
at 0.1. The test accuracy is computed outside plastax, with
`jax.lax.conv_general_dilated` on the trained kernels.

| Run | Device | ms per step | First step, s | Test accuracy | Kernel density, conv1 / conv2 | Regrown |
|---|---|---|---|---|---|---|
| head as a tensor product | GTX 1660 SUPER | 3.05 | 0.81 | 0.9620 | 1.000 / 1.000 | 0 |
| head on rows | GTX 1660 SUPER | 3.70 | 0.87 | 0.9620 | 1.000 / 1.000 | 0 |
| `--prune 0.02 --regrow 8` | GTX 1660 SUPER | 3.23 | 1.96 | 0.9591 | 0.875 / 0.741 | 5,247 |
| head as a tensor product | CPU | 32.11 | 0.69 | 0.9619 | 1.000 / 1.000 | 0 |
| `--prune 0.02 --regrow 8` | CPU | 19.71 | 0.97 | 0.9588 | 0.875 / 0.741 | 5,253 |

- One run each, on a GPU shared with a desktop. **The two CPU rows are not comparable:**
  the first ran while the test suite was running on the same machine. Neither is a
  minimum of several.
- The accuracy being computed by `conv_general_dilated` on the kernels read back is also
  the check that the rows are that convolution, at this size.
- With `--prune 0.02 --regrow 8` a kernel entry under 0.02 in magnitude is removed at
  every position, and up to 8 removed entries of each kernel are grown back at random
  each step, at zero. A grown entry is under the threshold, so most are removed again on
  the next step: 5,250 entries were grown over 468 steps and the kernels end at 87.5%
  and 74.1% of their entries. It shows the mechanism at the size of an image, and is not
  a tuned method.
- Not measured: more than one epoch, larger channel counts, the convolution against
  Flax or PyTorch, `Driver.scan`. On rows the cost grows with taps times positions times
  channel pairs; the sketch's 16-to-16 convolution on 28x28 would be 1.8 million
  connections.

## Native convolutions, 2026-11-30 (plastax at `d258db5`)

`--conv dense`: each convolution is hinted `px.Format.DENSE` and run as one
`jax.lax.conv_general_dilated`, with its backward product and its update's totals taken
as that function's transposes. It has no connection rows.

| Convolutions | Channels | Device | Connections on rows | ms per step | First step, s | Test accuracy |
|---|---|---|---|---|---|---|
| native | 8, 16 | GTX 1660 SUPER | 0 | 0.55 | 0.66 | 0.9620 |
| rows | 8, 16 | GTX 1660 SUPER | 55,568 | 3.03 | 0.76 | 0.9620 |
| native | 16, 32 | GTX 1660 SUPER | 0 | 0.57 | 0.64 | 0.9657 |
| native | 8, 16 | CPU | 0 | 13.48 | 0.31 | 0.9616 |
| rows | 8, 16 | CPU | 55,568 | 16.58 | 0.36 | 0.9619 |

- One run each, the GPU shared with a desktop; the machine ran nothing else of ours.
- On the GPU the native convolutions are 5.5 times faster than the same network on rows,
  and doubling the channels costs 4%. The accuracy is the same to four places.
- On the CPU the gain is small. The dense format's step is known to be slow on the CPU
  (card `dense-format`: 14 to 17 times plain JAX at a large batch, not explained), and
  this does not look into it.
- Not measured: the same network in Flax or PyTorch; larger images; same padding at the
  sketch's size.

## The sketch's network: a skip and a max pool, 2026-11-30 (plastax at `ef7f621`)

`--sketch`: the network of `docs/design/sketches/mnist_cnn_residual.py`. Two same-padded
3x3 convolutions with ReLU (28x28xC each), the first's units added to the second's sum
(`px.layers.Skip`), a 2x2 max pool (`px.layers.MaxPool`, 14x14xC) and a dense head of 10
outputs. The convolutions are native (`--conv dense`), the skip is one elementwise
product and the head one matrix product. `--pool dense` runs the pool as one
`jax.lax.reduce_window` with no connection rows; `--pool rows` stores it as one
connection of weight 1 for each unit it reads. One pass over the training images in
batches of 128 (468 steps), SGD at 0.1. The test accuracy is computed outside plastax,
with `conv_general_dilated`, `+` and `reduce_window` on the weights read back. The
strided rows are the network of the sections above, run again in the same session.

| Network | Channels | Pool | Head | Device | Connections on rows | ms per step | First step, s | Test accuracy |
|---|---|---|---|---|---|---|---|---|
| sketch | 16, 16 | dense | dense | GTX 1660 SUPER | 0 | 3.20 | 1.39 | 0.9687 |
| sketch | 16, 16 | rows | dense | GTX 1660 SUPER | 12,544 | 5.73 | 1.06 | 0.9680 |
| sketch | 16, 16 | dense | dense | GTX 1660 SUPER, again | 0 | 3.14 | 0.87 | 0.9681 |
| sketch | 16, 16 | rows | dense | GTX 1660 SUPER, again | 12,544 | 5.75 | 0.85 | 0.9679 |
| sketch | 16, 16 | dense | rows | GTX 1660 SUPER | 31,370 | 5.72 | 0.87 | 0.9681 |
| sketch | 16, 16 | rows | rows | GTX 1660 SUPER | 43,914 | 8.90 | 0.84 | 0.9679 |
| sketch | 8, 8 | dense | dense | GTX 1660 SUPER | 0 | 2.02 | 1.03 | 0.9767 |
| sketch | 8, 8 | rows | dense | GTX 1660 SUPER | 6,272 | 2.40 | 0.88 | 0.9765 |
| strided | 8, 16 | none | dense | GTX 1660 SUPER | 0 | 0.52 | 0.65 | 0.9617 |
| strided | 16, 32 | none | dense | GTX 1660 SUPER | 0 | 0.69 | 0.73 | 0.9658 |
| sketch | 16, 16 | dense | dense | CPU | 0 | 98.93 | 0.46 | 0.9681 |
| sketch | 16, 16 | rows | dense | CPU | 12,544 | 100.94 | 0.45 | 0.9681 |
| strided | 8, 16 | none | dense | CPU | 0 | 4.94 | 0.32 | 0.9616 |

- **Single runs on a shared GPU** (a desktop, and possibly another agent's small
  experiments), one after the other. Not minima of several; a difference of a tenth of
  a millisecond is not a result. The two rows marked "again" are the first two run a
  second time, some minutes later: the step times repeat to 2%, and the accuracy
  differs in the fourth place, so a GPU run is not bit-for-bit repeatable.
- **What the pool on rows costs.** On the GPU at 16 channels the step is 5.7 ms with
  the pool on rows and 3.2 ms with it as `reduce_window`: 2.5 ms, or 80% more. At 8
  channels it is 0.4 ms, 19% more. On the CPU the two are within 2%.
- **Where it goes, as far as the code says** (not profiled kernel by kernel). The pool's
  units reduce with `max` and its connections go back by a comparison, so neither pass
  has the product form (`phases._linear`) and each is run from the edge list, once per
  sample. With every other layer `DENSE` the only rows are the pool's, so the cost is
  the pool's own: going forward a gather of 12,544 values and a scatter-max into the
  units, for each of 128 samples (1.6 million writes), and going backward two gathers,
  a comparison and a scatter-add of the same size. As `reduce_window` the same pool is
  one windowed reduction forward and four strided slices backward. The number of
  compiled operations hardly differs (GPU: 75 with the pool dense, 76 on rows, counted
  by `--ops`, which does not see operations that return a tuple, such as the cuDNN
  convolutions; CPU: 119 and 115). So the difference is in what the operations do, not
  in how many there are, and the scatters are the likely part.
- **Another layer on rows beside the pool.** With the head on rows too (31,370
  connections) the step is 5.7 ms with a `DENSE` pool and 8.9 ms with the pool on rows.
  The head on rows costs 2.6 ms beside a `DENSE` pool and 3.2 ms beside a pool on rows.
  What the code says about these: with a pool on rows no layer on rows is run as a
  sparse product in either pass. With a `DENSE` pool the backward pass keeps the
  product form and the forward pass does not, because the pooled units' `max`
  accumulator is reached by no connection on rows, and a pass is run as products only
  when every accumulator is known to be a sum. How much of the head's 2.6 ms is that
  lost product form was not separated: it needs the same network with no pool. The
  convolutions on rows at this size are 1.8 million connections, and were not run.
- **Against the strided network.** At 8 channels the sketch's network is 4 times slower
  a step on the GPU than the strided network at 8 and 16 (2.02 against 0.52 ms). At 16
  channels on the CPU it is 20 times slower than the strided network at 8 and 16. That
  is not the pool: both of its convolutions are unstrided at 28x28, 784 positions where
  the strided network has 169 and then 36. It is also more accurate after one epoch
  (0.977 against 0.962 at 8 channels).
- 8 channels scored higher than 16 after one epoch at this learning rate; one run each,
  not looked into.
- Not measured: the pool against the same network with a strided convolution in its
  place; more than one epoch; Flax or PyTorch on the same network.
