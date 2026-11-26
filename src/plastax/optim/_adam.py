"""Adam and AdamW as plastax optimizer bundles.

Three per-connection state columns -- first moment ``opt/m``, second moment
``opt/v``, and a step counter ``opt/t`` -- carried as SoA columns, so the whole
adaptive optimizer shards with the connections under Scheme-A. The step counter
is per-connection rather than a single global (the roadmap's globals mechanism
is unbuilt, and reset_global is episode-reset, not a per-step bump): on any
dense net every edge updates every step, so ``opt/t`` equals a global count and
the optax parity is exact; for sparse regrowth later, a per-edge counter also
restarts a regrown edge's schedule, which is the intended RigL behavior.

Matches ``optax.adam(learning_rate, b1, b2, eps)`` (eps outside the sqrt,
eps_root = 0):

    m <- b1*m + (1-b1)*g;  v <- b2*v + (1-b2)*g**2;  t <- t + 1
    m_hat = m / (1 - b1**t);  v_hat = v / (1 - b2**t)
    w <- w - lr * m_hat / (sqrt(v_hat) + eps)

`adamw` sets a non-zero decoupled `weight_decay`, matching ``optax.adamw``:

    w <- w - lr * (m_hat / (sqrt(v_hat) + eps) + weight_decay * w)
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

# Per-connection optimizer state (the "opt/" prefix namespaces optimizer columns
# away from user fields); all default 0.0, so a fresh or regrown edge starts
# with zero moments and t = 0 (its first update sees t = 1).
_M: ConnField[np.float32] = ConnField("opt/m", np.float32)
_V: ConnField[np.float32] = ConnField("opt/v", np.float32)
_T: ConnField[np.float32] = ConnField("opt/t", np.float32)


@dataclasses.dataclass(frozen=True)
class _AdamUpdateConn(GradientContribution):
    """UpdateConnPolicy applying one Adam(W) step per connection.

    Each use contributes its gradient, the uses are summed, and `step` reads
    and rewrites the three state columns alongside the weight. ``g`` is typed
    ``object`` so one instance serves a network of any global state.

    Attributes:
        lr: the learning rate.
        b1: first-moment decay (beta1).
        b2: second-moment decay (beta2).
        eps: denominator epsilon, added outside the sqrt.
        weight_decay: decoupled weight decay (0 for plain Adam).
        m: the per-connection first-moment column.
        v: the per-connection second-moment column.
        t: the per-connection step-count column.
    """

    lr: float
    b1: float
    b2: float
    eps: float
    weight_decay: float
    m: ConnField[np.float32]
    v: ConnField[np.float32]
    t: ConnField[np.float32]

    def step(
        self, c: ConnView, cid: ConnIdx, g: object, total: Float[Array, ""]
    ) -> ConnWrite:
        """Advance the moments and step the weight by the bias-corrected update.

        Args:
            c: the connection view.
            cid: index of the connection.
            g: the global state (unused).
            total: the weight's gradient, summed over its uses.

        Returns:
            The ConnWrite updating this connection's weight and Adam state.
        """
        del g
        weight = c[WEIGHT, cid]
        step = c[self.t, cid] + jnp.float32(1.0)
        m = jnp.float32(self.b1) * c[self.m, cid] + jnp.float32(1.0 - self.b1) * total
        v = jnp.float32(self.b2) * c[self.v, cid] + jnp.float32(1.0 - self.b2) * (
            total * total
        )
        m_hat = m / (jnp.float32(1.0) - jnp.float32(self.b1) ** step)
        v_hat = v / (jnp.float32(1.0) - jnp.float32(self.b2) ** step)
        step_dir = m_hat / (jnp.sqrt(v_hat) + jnp.float32(self.eps))
        update = jnp.float32(self.lr) * (
            step_dir + jnp.float32(self.weight_decay) * weight
        )
        return ConnWrite.of(
            (WEIGHT, weight - update), (self.m, m), (self.v, v), (self.t, step)
        )


@dataclasses.dataclass(frozen=True)
class Adam:
    """Adam(W) optimizer bundle with per-connection moments and step counter.

    Stateful: it declares three per-connection columns (``opt/m``, ``opt/v``,
    ``opt/t``) in `conn_fields`, which the owning Network collects from its
    `optimizer`. No globals step counter is used (`needs_step_counter`
    is False); the step count is the per-connection ``opt/t`` column. A non-zero
    `weight_decay` gives AdamW (decoupled decay); use the `adamw` factory.

    Attributes:
        lr: the learning rate.
        grad: the unit field a Network's backward pass writes dL/dz into.
        input: the unit field read at the source unit; defaults to
            `px.ACTIVATION`, which is backpropagation.
        b1: first-moment decay (beta1).
        b2: second-moment decay (beta2).
        eps: denominator epsilon, added outside the sqrt.
        weight_decay: decoupled weight decay (0 for plain Adam).
        conn_fields: the moment and step-count columns.
        unit_fields: empty -- no state is kept on units.
        needs_step_counter: False -- the step count lives in ``opt/t``.
    """

    lr: float
    grad: UnitField[np.float32]
    input: UnitField[np.float32] = ACTIVATION
    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.0
    conn_fields: tuple[ConnField[np.generic], ...] = (_M, _V, _T)
    unit_fields: tuple[UnitField[np.generic], ...] = ()
    needs_step_counter: bool = False

    def update(self) -> Update[object]:
        """Build the update pair whose connection half applies this Adam(W) rule.

        Returns:
            An `Update` whose `conn` half is the UpdateConnPolicy
            advancing each connection's moments, step, and weight.
        """
        return Update(
            conn=_AdamUpdateConn(
                grad=self.grad,
                input=self.input,
                lr=self.lr,
                b1=self.b1,
                b2=self.b2,
                eps=self.eps,
                weight_decay=self.weight_decay,
                m=_M,
                v=_V,
                t=_T,
            )
        )


def adam(
    lr: float,
    grad: UnitField[np.float32],
    *,
    input: UnitField[np.float32] = ACTIVATION,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> Adam:
    """Build an Adam optimizer.

    Args:
        lr: the learning rate.
        grad: the unit field carrying dL/dz at the destination unit --
            the field a Network's backward pass writes (e.g. `mlp_xor`'s
            ``grad_pre_act``).
        input: the unit field read at the source unit; defaults to
            `px.ACTIVATION`, which is backpropagation.
        b1: first-moment decay (beta1); defaults to 0.9.
        b2: second-moment decay (beta2); defaults to 0.999.
        eps: denominator epsilon added outside the sqrt; defaults to 1e-8.

    Returns:
        An Adam optimizer bundle.
    """
    return Adam(lr=lr, grad=grad, input=input, b1=b1, b2=b2, eps=eps)


def adamw(
    lr: float,
    grad: UnitField[np.float32],
    *,
    input: UnitField[np.float32] = ACTIVATION,
    weight_decay: float = 1e-4,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> Adam:
    """Build an AdamW optimizer (Adam with decoupled weight decay).

    Args:
        lr: the learning rate.
        grad: the unit field carrying dL/dz at the destination unit.
        input: the unit field read at the source unit; defaults to
            `px.ACTIVATION`, which is backpropagation.
        weight_decay: decoupled weight-decay coefficient; defaults to 1e-4.
        b1: first-moment decay (beta1); defaults to 0.9.
        b2: second-moment decay (beta2); defaults to 0.999.
        eps: denominator epsilon added outside the sqrt; defaults to 1e-8.

    Returns:
        An Adam optimizer bundle configured with decoupled weight decay.
    """
    return Adam(
        lr=lr,
        grad=grad,
        input=input,
        b1=b1,
        b2=b2,
        eps=eps,
        weight_decay=weight_decay,
    )
