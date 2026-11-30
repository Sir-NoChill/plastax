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
