# Optimizers as trait bundles

In plastax an optimizer is not a special object living outside the network --
it is a *trait bundle* wired in like any other policy. A bundle (the
`plastax.optim.Optimizer` protocol) is three things:

- an `Update` pair whose `conn` half is an `UpdateConnPolicy` computing the
  weight step (built by `optimizer.update()`),
- the extra state columns that step needs (`conn_fields`, and `unit_fields`
  for state kept on units), and
- whether it needs a globals step counter (`needs_step_counter`).

Because the optimizer's state lives as per-connection SoA columns -- Adam's
first and second moments, momentum's velocity -- it shards with the connections
under Scheme-A sharding with no separate optimizer-state plumbing: **a
distributed optimizer for free**.

## The gradient

An optimizer's update is a contribution, a combine and a step
(`plastax.policies.UpdateConnPolicy`). Every shipped optimizer shares the
contribution and the combine, `GradientContribution`
(`src/plastax/optim/_contribution.py`), and differs
only in `step`. The contribution of one connection is the per-edge weight
gradient by the delta rule, `dL/dw = grad[dst] * input[src]`, which is exact for
any weighted-sum layer (a dense layer or the unrolled convolution of
`plastax.topology.conv2d`); the combine is a sum, so a weight used by several
connections receives the sum of the gradients through each. `step` is called
once per weight with that total and returns the new weight and state.

You tell the optimizer which unit field your backward pass writes `dL/dz` into
via its `grad` argument. The keyword-only `input` argument names the unit field
read at the source of a connection; it defaults to `px.ACTIVATION`, which is
backpropagation.

## Wiring one in

A network names its optimizer as `optimizer`; the network collects the
optimizer's fields and its `update()` fills the update phase:

```python
import numpy as np
import plastax as px

# the unit field your backward pass writes dL/dz into (see examples/mlp_xor.py)
Delta = px.UnitField[np.float32]("grad_pre_act")


class Net(px.Network[None]):
    forward = MyForward()
    backward = MyBackward()
    loss = MyLoss()
    optimizer = px.optim.adam(1e-3, Delta)  # conn_fields: opt/m, opt/v, opt/t
    propagation = px.Propagation.TOPOLOGICAL
```

## Writing one

An optimizer's update is a subclass of `GradientContribution` that adds its
hyperparameters, its state fields and a `step`. `step` reads no units: it is
given the weight's total gradient and reads and writes the connection's own
fields (see `src/plastax/optim/_sgd.py` and `_adam.py`):

```python
import dataclasses

import jax.numpy as jnp
import plastax as px
from plastax.optim._contribution import GradientContribution
from plastax.views import ConnWrite


@dataclasses.dataclass(frozen=True)
class MySGD(GradientContribution):
    lr: float

    def step(self, c, cid, g, total):
        weight = c[px.WEIGHT, cid] - jnp.float32(self.lr) * total
        return ConnWrite.of((px.WEIGHT, weight))
```

A rule whose contribution is not the delta-rule gradient subclasses
`UpdateConnPolicy` directly: `contribution` returns what one use of a weight
adds, `combine` (a monoid, `sum_` by default) reduces the uses, and `step`
receives the result. The build refuses an update whose `contribution` does not
return what its own `combine` reduces.

Under a batched step (`make_step(..., batch_size=B)`) every policy's totals are
averaged over the batch and `step` is called once, so a total must be floating;
with `sum_` that is one step on the gradient of the batch-mean loss.

## Available optimizers

`sgd`, `momentum`, `adam`, `adamw`, and `rmsprop`. Each is validated against its
optax reference to float32 precision, online and on MNIST (`tests/test_optim.py`
and `examples/mnist_sgd.py`). optax is used only as a test oracle -- it is never
a runtime dependency.

## Sparse and dynamic connectivity

Optimizer state lives per connection, so it does the right thing under dynamic
sparse training (growing and pruning connections while training). When a
growth policy (`ScoreAddConnPolicy` or `ProposeAddConnPolicy`) grows a new edge, the framework resets that edge's untouched
fields to each field's default, so a stateful optimizer's moments start at
zero on a regrown edge -- exactly the "zero the moments for regrown weights"
that RigL and SET rely on, with no work from the growth policy. A growth policy
writes `WEIGHT` (and its own fields) only; the optimizer columns re-initialize
themselves.

## Reference

```{eval-rst}
.. automodule:: plastax.optim
   :members:
   :imported-members:
```
