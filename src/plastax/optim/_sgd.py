"""Stateless stochastic gradient descent as a plastax optimizer bundle.

SGD is the minimal instance of the optimizer protocol (see the package
docstring): no per-connection state, no globals step counter, the whole rule
living in the `UpdateConnPolicy` it builds. The per-edge weight gradient is formed
by the delta rule ``dL/dw = dL/dz[dst] * activation[src]`` -- the gradient of
a weighted-sum layer's loss with respect to one edge weight -- which is exact
for any such layer, dense or the unrolled convolution of `topology.conv2d`.
"""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from plastax._types import (
    ACTIVATION,
    WEIGHT,
    ConnField,
    ConnIdx,
    UnitField,
)
from plastax.optim._contribution import GradientContribution
from plastax.policies import Update
from plastax.views import ConnView, ConnWrite


@dataclasses.dataclass(frozen=True)
class _SGDUpdateConn(GradientContribution):
    """UpdateConnPolicy applying one SGD step to each weight.

    The contribution of one use is the gradient of the loss with respect to
    the weight through that use; the uses are summed (`combine`, inherited as
    `sum_`), and the step subtracts ``lr`` times the total. `g` is typed
    `object` so a single instance serves a network of any global state.

    Attributes:
        lr: the learning rate.
    """

    lr: float

    def step(
        self, c: ConnView, cid: ConnIdx, g: object, total: Float[Array, ""]
    ) -> ConnWrite:
        """Subtract ``lr * total`` from the weight.

        Args:
            c: the connection view.
            cid: index of the connection.
            g: the global state (unused).
            total: the weight's gradient, summed over its uses.

        Returns:
            The ConnWrite updating this connection's weight.
        """
        del g
        return ConnWrite.of((WEIGHT, c[WEIGHT, cid] - jnp.float32(self.lr) * total))


@dataclasses.dataclass(frozen=True)
class SGD:
    """Stateless SGD optimizer bundle: ``w <- w - lr * dL/dw``.

    Because SGD keeps no state, `conn_fields` is empty and
    `needs_step_counter` is False: a Network wiring this optimizer adds nothing
    to its `extra_conn_fields`. The gradient is read from the destination's
    back-propagated dL/dz and the source activation, so the Network's backward
    pass must write dL/dz into `grad` before the update phase runs (the
    phase order forward -> loss -> backward -> update_conn guarantees this).

    Attributes:
        lr: the learning rate.
        grad: the unit field a Network's backward pass writes dL/dz into
            (e.g. `mlp_xor`'s ``grad_pre_act``); read at the destination unit.
        input: the unit field read at the source unit; defaults to
            `px.ACTIVATION`, which is backpropagation.
        conn_fields: empty -- SGD is stateless.
        unit_fields: empty -- no state is kept on units.
        needs_step_counter: False -- SGD needs no globals step counter.
    """

    lr: float
    grad: UnitField[np.float32]
    input: UnitField[np.float32] = ACTIVATION
    conn_fields: tuple[ConnField[np.generic], ...] = ()
    unit_fields: tuple[UnitField[np.generic], ...] = ()
    needs_step_counter: bool = False

    def update(self) -> Update[object]:
        """Build the update pair whose connection half applies this SGD rule.

        Returns:
            An `Update` whose `conn` half is the UpdateConnPolicy
            subtracting ``lr * gradient`` from each weight.
        """
        return Update(conn=_SGDUpdateConn(grad=self.grad, input=self.input, lr=self.lr))


def sgd(
    lr: float, grad: UnitField[np.float32], *, input: UnitField[np.float32] = ACTIVATION
) -> SGD:
    """Build a stateless SGD optimizer.

    Args:
        lr: the learning rate.
        grad: the unit field carrying dL/dz at the destination unit --
            the field a Network's backward pass writes (e.g. `mlp_xor`'s
            ``grad_pre_act``).
        input: the unit field read at the source unit; defaults to
            `px.ACTIVATION`, which is backpropagation.

    Returns:
        An SGD optimizer bundle.
    """
    return SGD(lr=lr, grad=grad, input=input)
