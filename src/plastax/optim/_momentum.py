"""SGD with classical (heavy-ball) momentum as a plastax optimizer bundle.

The first stateful optimizer: it carries one per-connection velocity column
(``opt/v``), exercising the optimizer's conn_fields contract and the
multi-field ConnWrite (weight and velocity written together). The velocity
trace matches ``optax.sgd(momentum=...)`` (non-Nesterov):

    v <- momentum * v + dL/dw
    w <- w - lr * v

Adam reuses this shape with a second moment column and a bias-correction step
counter carried in the globals.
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

# Per-connection optimizer state. The "opt/" prefix namespaces optimizer columns
# away from user fields; default 0.0 so a freshly
# built or grown edge starts at rest.
_VELOCITY: ConnField[np.float32] = ConnField("opt/v", np.float32)


@dataclasses.dataclass(frozen=True)
class _MomentumUpdateConn(GradientContribution):
    """UpdateConnPolicy applying one momentum-SGD step per connection.

    Each use contributes its gradient, the uses are summed, and `step` reads
    and rewrites the velocity column alongside the weight. ``g`` is typed
    ``object`` so one instance serves a network of any global state.

    Attributes:
        lr: the learning rate.
        momentum: the velocity decay (0 recovers plain SGD).
        velocity: the per-connection velocity state column.
    """

    lr: float
    momentum: float
    velocity: ConnField[np.float32]

    def step(
        self, c: ConnView, cid: ConnIdx, g: object, total: Float[Array, ""]
    ) -> ConnWrite:
        """Advance the velocity and step the weight along it.

        Args:
            c: the connection view.
            cid: index of the connection.
            g: the global state (unused).
            total: the weight's gradient, summed over its uses.

        Returns:
            The ConnWrite updating this connection's weight and velocity.
        """
        del g
        velocity = jnp.float32(self.momentum) * c[self.velocity, cid] + total
        weight = c[WEIGHT, cid] - jnp.float32(self.lr) * velocity
        return ConnWrite.of((WEIGHT, weight), (self.velocity, velocity))


@dataclasses.dataclass(frozen=True)
class Momentum:
    """Heavy-ball momentum SGD bundle: ``v <- mu*v + dL/dw``, ``w <- w - lr*v``.

    Stateful: it declares one per-connection velocity column in `conn_fields`,
    which the owning Network merges into its `extra_conn_fields`. No step
    counter is needed. The gradient is the delta rule ``dL/dw = grad[dst] *
    activation[src]``, read after the backward pass writes ``grad``.

    Attributes:
        lr: the learning rate.
        momentum: the velocity decay factor (e.g. 0.9).
        grad: the unit field a Network's backward pass writes dL/dz into.
        input: the unit field read at the source unit; defaults to
            `px.ACTIVATION`, which is backpropagation.
        conn_fields: the per-connection velocity column (``opt/v``).
        unit_fields: empty -- no state is kept on units.
        needs_step_counter: False -- momentum needs no globals step counter.
    """

    lr: float
    momentum: float
    grad: UnitField[np.float32]
    input: UnitField[np.float32] = ACTIVATION
    conn_fields: tuple[ConnField[np.generic], ...] = (_VELOCITY,)
    unit_fields: tuple[UnitField[np.generic], ...] = ()
    needs_step_counter: bool = False

    def update(self) -> Update[object]:
        """Build the update pair whose connection half applies this momentum rule.

        Returns:
            An `Update` whose `conn` half is the UpdateConnPolicy
            advancing each connection's velocity and weight.
        """
        return Update(
            conn=_MomentumUpdateConn(
                grad=self.grad,
                input=self.input,
                lr=self.lr,
                momentum=self.momentum,
                velocity=_VELOCITY,
            )
        )


def momentum(
    lr: float,
    momentum: float,
    grad: UnitField[np.float32],
    *,
    input: UnitField[np.float32] = ACTIVATION,
) -> Momentum:
    """Build a momentum-SGD optimizer.

    Args:
        lr: the learning rate.
        momentum: the velocity decay factor (e.g. 0.9); 0 recovers plain SGD.
        grad: the unit field carrying dL/dz at the destination unit --
            the field a Network's backward pass writes (e.g. `mlp_xor`'s
            ``grad_pre_act``).
        input: the unit field read at the source unit; defaults to
            `px.ACTIVATION`, which is backpropagation.

    Returns:
        A Momentum optimizer bundle.
    """
    return Momentum(lr=lr, momentum=momentum, grad=grad, input=input)
