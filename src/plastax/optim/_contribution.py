"""The contribution every shipped optimizer shares: a gradient through one use.

An optimizer is a contribution, a combine and a step
(`plastax.policies.UpdateConnPolicy`). The shipped ones differ only in the step.
Their contribution is the gradient of the loss with respect to a weight through
one connection that uses it, the delta rule
``dL/dw = dL/dz[dst] * input[src]``, and their combine is a sum: a weight used
by several connections receives the sum of the gradients through each, as a
parameter used several times does under automatic differentiation.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from jaxtyping import Array, Float

from plastax._types import ConnIdx, UnitField, UnitIdx
from plastax.policies import UpdateConnPolicy
from plastax.views import ConnView, UnitView


@dataclasses.dataclass(frozen=True)
class GradientContribution(UpdateConnPolicy[Float[Array, ""], object]):
    """The gradient through one use of a weight, summed over its uses.

    The base of every shipped optimizer's update: a subclass adds its own
    hyperparameters and state fields, and a `step`. `combine` is inherited as
    `sum_`. `g` is typed `object` so one instance serves a network of any global
    state.

    Attributes:
        grad: the unit field carrying dL/dz, read at the destination unit. A
            network's backward pass writes it.
        input: the unit field read at the source unit. `px.ACTIVATION` gives
            backpropagation; another field gives a rule whose second factor is
            something else, such as an activation kept from an earlier step.
    """

    grad: UnitField[np.float32]
    input: UnitField[np.float32]

    @property
    def product_of(self) -> tuple[UnitField[np.float32], UnitField[np.float32]]:
        """The two unit fields `contribution` is the product of.

        Declares that `contribution` is exactly `u[grad, dst] * u[input, src]`
        (see `UpdateConnPolicy`), so a layer run as a tensor product can take
        its totals as one.

        Returns:
            The field read at the destination, then the field read at the
            source.
        """
        return (self.grad, self.input)

    def contribution(
        self,
        u: UnitView,
        dst: UnitIdx,
        src: UnitIdx,
        c: ConnView,
        cid: ConnIdx,
        g: object,
    ) -> Float[Array, ""]:
        """The gradient through one use: ``grad[dst] * input[src]``.

        Args:
            u: the unit view.
            dst: index of the destination unit.
            src: index of the source unit.
            c: the connection view (unused).
            cid: index of the connection (unused).
            g: the global state (unused).

        Returns:
            This use's gradient with respect to the weight.
        """
        del c, cid, g
        return u[self.grad, dst] * u[self.input, src]
