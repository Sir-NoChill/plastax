"""The shipped policies of backpropagation, and the two fields they share.

A network that learns by gradient descent is written with these and lists no field:

    summed = px.policies.SumThenActivate()

    class Net(px.Network):
        forward = px.policies.Forward(conn=px.policies.WeightedSum(), unit=summed)
        backward = px.policies.Backward(
            conn=px.policies.WeightedSumBackward(),
            unit=px.policies.ActivationBackward(pre=summed.pre),
        )
        loss = px.policies.SquaredErrorLossPolicy()
        optimizer = px.optim.sgd(0.1, px.policies.GRAD)

What each field means is fixed, and a user's own policy that reads or writes one has
to keep to it:

- `GRAD` is dL/d(pre-activation) of a unit: the gradient at its summed input, not at
  its output. A weight's gradient is `GRAD` at its destination times the activation
  of its source.
- `SEED` is dL/d(activation) of an output unit, written by the loss.

The forward and backward unit halves are not checked against each other. A backward
half is handed the forward half's field `pre` and names its own activation, whose
derivative need not be the true one.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int32

from plastax._types import ACTIVATION, WEIGHT, ConnIdx, UnitField, UnitIdx
from plastax.activations import Activation, identity
from plastax.monoid import sum_
from plastax.policies._policy import policy
from plastax.views import ConnView, UnitView, UnitWrite

GRAD: UnitField[np.float32] = UnitField("grad", np.float32)
"""dL/d(pre-activation) of a unit, written by the backward unit halves."""

SEED: UnitField[np.float32] = UnitField("seed", np.float32)
"""dL/d(activation) of an output unit, written by the loss."""


@policy
class WeightedSum:
    """A forward connection half: the weight times the source's activation.

    It declares `linear_input`, which says its `map` is exactly that product; the
    engine then runs a layer of these as one matrix product and does not call `map`.
    A subclass that changes `map` has to set `linear_input = None`, or the engine
    goes on computing the product.

    Attributes:
        linear_input: `plastax.ACTIVATION`.
    """

    linear_input = ACTIVATION

    def map(
        self,
        u: UnitView,
        dst: UnitIdx,
        src: UnitIdx,
        c: ConnView,
        cid: ConnIdx,
        g: Any,
    ) -> Float[Array, ""]:
        """Give the value a connection sends forward.

        Args:
            u: the unit view.
            dst: the destination unit (unused).
            src: the source unit.
            c: the connection view.
            cid: the connection.
            g: the global state (unused).

        Returns:
            The weight times the source's activation.
        """
        del dst, g
        return c[WEIGHT, cid] * u[ACTIVATION, src]


@policy
class WeightedSumBackward:
    """A backward connection half: the weight times the destination's gradient.

    Attributes:
        grad: the field holding dL/d(pre-activation) of the destination.
    """

    grad: UnitField[np.float32] = GRAD

    @property
    def linear_input(self) -> UnitField[np.float32]:
        """The field its `map` multiplies the weight by: `grad`.

        Returns:
            The field, which lets the engine run the pass as one matrix product.
        """
        return self.grad

    def map(
        self,
        u: UnitView,
        src: UnitIdx,
        dst: UnitIdx,
        c: ConnView,
        cid: ConnIdx,
        g: Any,
    ) -> Float[Array, ""]:
        """Give the value a connection sends back to its source.

        Args:
            u: the unit view.
            src: the source unit (unused).
            dst: the destination unit.
            c: the connection view.
            cid: the connection.
            g: the global state (unused).

        Returns:
            The weight times the gradient at the destination.
        """
        del src, g
        return c[WEIGHT, cid] * u[self.grad, dst]


@policy
class SumThenActivate:
    """A forward unit half: the activation of the sum of what the unit is sent.

    It keeps the sum in a field of its own, `pre`, for the backward half to read.
    Two made with the same activation are one policy and share that field; made with
    another activation it is another policy, with a `pre` of its own.

    Attributes:
        combine: `plastax.monoid.sum_`.
        activation: the function applied to the sum.
        pre: the field the sum is kept in: the unit's pre-activation.
    """

    combine = sum_
    activation: Activation = identity
    pre: UnitField[np.float32] = 0.0  # ty: ignore[invalid-assignment]

    def apply(
        self, u: UnitView, i: UnitIdx, g: Any, acc: Float[Array, ""]
    ) -> UnitWrite:
        """Write the unit's activation and its pre-activation.

        Args:
            u: the unit view (unused).
            i: the unit (unused).
            g: the global state (unused).
            acc: the sum of what the unit's connections sent.

        Returns:
            The write of `plastax.ACTIVATION` and of `pre`.
        """
        del u, i, g
        return UnitWrite.of((ACTIVATION, self.activation.fn(acc)), (self.pre, acc))


@policy
class ActivationBackward:
    """A backward unit half: the gradient at the unit's pre-activation.

    The unit's outgoing connections each send back a value; their sum, plus the
    loss's seed at the unit, is dL/d(activation). It is multiplied by the
    activation's derivative and written to `grad`.

    Nothing checks that `activation` and `pre` are those of the forward half of the
    same units. Hand it `forward.pre`, and name the forward half's activation unless
    another derivative is meant.

    Attributes:
        combine: `plastax.monoid.sum_`.
        pre: the field the forward half kept the pre-activation in.
        activation: the activation whose derivative is used.
        grad: the field dL/d(pre-activation) is written to.
        seed: the field the loss wrote dL/d(activation) to.
    """

    combine = sum_
    pre: UnitField[np.float32]
    activation: Activation = identity
    grad: UnitField[np.float32] = GRAD
    seed: UnitField[np.float32] = SEED

    def apply(
        self, u: UnitView, i: UnitIdx, g: Any, acc: Float[Array, ""]
    ) -> UnitWrite:
        """Write the gradient at the unit's pre-activation.

        Args:
            u: the unit view.
            i: the unit.
            g: the global state (unused).
            acc: the sum of what the unit's outgoing connections sent back.

        Returns:
            The write of `grad`.
        """
        del g
        slope = self.activation.derivative(u[self.pre, i], u[ACTIVATION, i])
        return UnitWrite.of((self.grad, (acc + u[self.seed, i]) * slope))


@policy
class PassThroughBackward:
    """A backward unit half for a unit with no activation: dL/dz is dL/da.

    What `ActivationBackward` writes for the identity, without reading a
    pre-activation.

    Attributes:
        combine: `plastax.monoid.sum_`.
        grad: the field the gradient is written to.
        seed: the field the loss wrote dL/d(activation) to.
    """

    combine = sum_
    grad: UnitField[np.float32] = GRAD
    seed: UnitField[np.float32] = SEED

    def apply(
        self, u: UnitView, i: UnitIdx, g: Any, acc: Float[Array, ""]
    ) -> UnitWrite:
        """Write the gradient at the unit.

        Args:
            u: the unit view.
            i: the unit.
            g: the global state (unused).
            acc: the sum of what the unit's outgoing connections sent back.

        Returns:
            The write of `grad`.
        """
        del g
        return UnitWrite.of((self.grad, acc + u[self.seed, i]))


@policy
class SquaredErrorLossPolicy:
    """Half the sum of squared differences between the outputs and the targets.

    With outputs `a` and targets `t`: loss `0.5 * sum((a - t)**2)`, and seed
    `dL/da = a - t`. It is a sum over the outputs, not a mean. In a batched step each
    sample has this loss and the samples' updates are averaged.

    Attributes:
        seed: the field the gradient seed is written to.
    """

    seed: UnitField[np.float32] = SEED

    @property
    def seed_field(self) -> UnitField[np.float32]:
        """The field the framework writes the seed to: `seed`.

        Returns:
            The field, under the name `LossPolicy` reads.
        """
        return self.seed

    def calculate_loss(
        self,
        u: UnitView,
        outputs: Int32[Array, " num_outputs"],
        targets: Float[Array, " num_outputs"],
        g: Any,
    ) -> tuple[Float[Array, ""], Float[Array, " num_outputs"]]:
        """Compute the loss and the gradient seed over every output.

        Args:
            u: the unit view.
            outputs: the output unit ids.
            targets: the target of every output.
            g: the global state (unused).

        Returns:
            The (loss, seed) pair.
        """
        del g
        diff = u.gather(ACTIVATION, outputs) - targets
        return 0.5 * jnp.sum(diff * diff), diff


# A field of a policy's own is named by the policy's module and class: name them by
# where a user finds them.
for _shipped in (
    WeightedSum,
    WeightedSumBackward,
    SumThenActivate,
    ActivationBackward,
    PassThroughBackward,
    SquaredErrorLossPolicy,
):
    _shipped.__module__ = "plastax.policies"
