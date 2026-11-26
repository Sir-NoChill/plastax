"""RMSProp as a plastax optimizer bundle.

One per-connection state column -- a running mean square of the gradient
(``opt/v``) -- carried as an SoA column, so it shards with the connections under
Scheme-A. No first moment and no bias correction (the classic, uncentered
RMSProp), matching ``optax.rmsprop(learning_rate, decay, eps)`` (eps *inside*
the sqrt):

    v <- decay*v + (1-decay)*g**2
    w <- w - lr * g / sqrt(v + eps)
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

# Per-connection running mean square of the gradient; default 0.0 (optax's
# initial_scale = 0), so a fresh or regrown edge starts unscaled.
_MEAN_SQ: ConnField[np.float32] = ConnField("opt/v", np.float32)


@dataclasses.dataclass(frozen=True)
class _RMSPropUpdateConn(GradientContribution):
    """UpdateConnPolicy applying one RMSProp step per connection.

    Each use contributes its gradient, the uses are summed, and `step` reads
    and rewrites the mean-square column alongside the weight. ``g`` is typed
    ``object`` so one instance serves a network of any global state.

    Attributes:
        lr: the learning rate.
        decay: the mean-square decay (rho).
        eps: the denominator epsilon, added inside the sqrt.
        mean_sq: the per-connection running-mean-square column.
    """

    lr: float
    decay: float
    eps: float
    mean_sq: ConnField[np.float32]

    def step(
        self, c: ConnView, cid: ConnIdx, g: object, total: Float[Array, ""]
    ) -> ConnWrite:
        """Advance the mean square and take the scaled step.

        Args:
            c: the connection view.
            cid: index of the connection.
            g: the global state (unused).
            total: the weight's gradient, summed over its uses.

        Returns:
            The ConnWrite updating this connection's weight and mean square.
        """
        del g
        mean_sq = jnp.float32(self.decay) * c[self.mean_sq, cid] + jnp.float32(
            1.0 - self.decay
        ) * (total * total)
        update = (
            jnp.float32(self.lr) * total / jnp.sqrt(mean_sq + jnp.float32(self.eps))
        )
        return ConnWrite.of((WEIGHT, c[WEIGHT, cid] - update), (self.mean_sq, mean_sq))


@dataclasses.dataclass(frozen=True)
class RMSProp:
    """RMSProp optimizer bundle with a per-connection running mean square.

    Stateful: it declares one per-connection column (``opt/v``) in
    `conn_fields`, which the owning Network collects from its
    `optimizer`. No step counter (`needs_step_counter` is False).

    Attributes:
        lr: the learning rate.
        grad: the unit field a Network's backward pass writes dL/dz into.
        input: the unit field read at the source unit; defaults to
            `px.ACTIVATION`, which is backpropagation.
        decay: the mean-square decay (rho); defaults to 0.9.
        eps: the denominator epsilon, added inside the sqrt.
        conn_fields: the mean-square column.
        unit_fields: empty -- no state is kept on units.
        needs_step_counter: False -- RMSProp keeps no step counter.
    """

    lr: float
    grad: UnitField[np.float32]
    input: UnitField[np.float32] = ACTIVATION
    decay: float = 0.9
    eps: float = 1e-8
    conn_fields: tuple[ConnField[np.generic], ...] = (_MEAN_SQ,)
    unit_fields: tuple[UnitField[np.generic], ...] = ()
    needs_step_counter: bool = False

    def update(self) -> Update[object]:
        """Build the update pair whose connection half applies this RMSProp rule.

        Returns:
            An `Update` whose `conn` half is the UpdateConnPolicy
            advancing each connection's mean square and weight.
        """
        return Update(
            conn=_RMSPropUpdateConn(
                grad=self.grad,
                input=self.input,
                lr=self.lr,
                decay=self.decay,
                eps=self.eps,
                mean_sq=_MEAN_SQ,
            )
        )


def rmsprop(
    lr: float,
    grad: UnitField[np.float32],
    *,
    input: UnitField[np.float32] = ACTIVATION,
    decay: float = 0.9,
    eps: float = 1e-8,
) -> RMSProp:
    """Build an RMSProp optimizer.

    Args:
        lr: the learning rate.
        grad: the unit field carrying dL/dz at the destination unit --
            the field a Network's backward pass writes (e.g. `mlp_xor`'s
            ``grad_pre_act``).
        input: the unit field read at the source unit; defaults to
            `px.ACTIVATION`, which is backpropagation.
        decay: the mean-square decay (rho); defaults to 0.9.
        eps: denominator epsilon added inside the sqrt; defaults to 1e-8.

    Returns:
        An RMSProp optimizer bundle.
    """
    return RMSProp(lr=lr, grad=grad, input=input, decay=decay, eps=eps)
