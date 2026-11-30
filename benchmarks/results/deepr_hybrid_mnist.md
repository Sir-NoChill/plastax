# A DeepR layer inside a dense MLP on MNIST

`benchmarks/deepr_hybrid_mnist.py`, 2026-11-30, plastax at `95935d6`. 784 inputs, 256 ReLU
units, 256 ReLU units behind the DeepR layer (65,536 connection slots, no bias), 10
outputs. One pass over the training images in batches of 128 (468 steps), learning rate
0.1, L1 pull 1e-4, 256 pairs proposed for regrowth a step. `hybrid` runs the first layer
and the head as tensor products (`px.Format.DENSE`) and keeps the DeepR layer on rows;
`rows` stores all three as rows.

| Format | Device | ms per step | First step, s | Test accuracy | DeepR density at the end | Regrown |
|---|---|---|---|---|---|---|
| hybrid | GTX 1660 SUPER | 1.93 | 1.67 | 0.9592 | 0.930 | 5,308 |
| rows | GTX 1660 SUPER | 5.02 | 1.62 | 0.9593 | 0.930 | 5,307 |
| hybrid, `--no-growth` | GTX 1660 SUPER | 1.86 | 0.42 | 0.9589 | 0.925 | 0 |
| hybrid | CPU | 18.94 | 0.70 | 0.9594 | 0.930 | 5,335 |
| rows | CPU | 38.06 | 0.80 | 0.9590 | 0.930 | 5,309 |

- One run each, on a GPU shared with a desktop and a CPU that was running nothing else of
  ours; not the minimum of several. The first-step times include whatever the compilation
  cache held.
- The two formats train the same network: the accuracy and the density agree, and the
  count regrown differs by a few connections, which is the float arithmetic of the two
  neighbours deciding a sign crossing differently.
- Growth costs about 0.07 ms a step on the GPU here (1.93 against 1.86): 256 proposals, a
  sort of the layer's 65,536 slots for `dedupe_live`, and the claim.
- The layer starts with every pair and keeps at most that many. It prunes more than it
  regrows at these settings, so it thins: 97.8% of its slots live after 50 steps, 93.0%
  after 468. With 256 proposals a step and most pairs present, few proposals are absent
  pairs; the regrowth is about 11 connections a step.
- Not measured: more than one epoch, other widths, the claim's two forms (plan
  `20261126T202354Z-layer-growth.md`, Risk 2), `Driver.scan`.
