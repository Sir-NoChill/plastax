"""The policies of max pooling: a unit that keeps a maximum, and its way back.

What `plastax.layers.MaxPool` gives its units and its connections. No winner
is stored: going back, a connection finds out whether its source won by
comparing two activations.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from plastax._types import ACTIVATION, ConnIdx, UnitField, UnitIdx
from plastax.monoid import MonoidTree, max_
from plastax.views import ConnView, UnitView, UnitWrite


class MaxReduce:
    """A forward unit half: the unit holds the largest value sent to it.

    A `ForwardUnitPolicy`. The unit's connections each send a value, the
    values are reduced with `plastax.monoid.max_`, and the maximum is written
    as the unit's activation. With connections of weight 1 under a connection
    half that sends weight times activation, the unit is the maximum of its
    sources: a pooled unit.

    Any two are equal, so the units of every pooling in a network are one
    policy's.

    Attributes:
        combine: `plastax.monoid.max_`.
    """

    combine: MonoidTree = max_

    def __eq__(self, other: object) -> bool:
        """Whether `other` is this policy: every `MaxReduce` is the same.

        Args:
            other: anything.

        Returns:
            True for another `MaxReduce`.
        """
        return type(other) is MaxReduce

    def __hash__(self) -> int:
        """Hash as the class, in line with `__eq__`.

        Returns:
            The same number for every `MaxReduce`.
        """
        return hash(MaxReduce)

    def apply(
        self, u: UnitView, i: UnitIdx, g: Any, acc: Float[Array, ""]
    ) -> UnitWrite:
        """Write the maximum as the unit's activation.

        Args:
            u: the unit view (unused).
            i: index of the unit (unused).
            g: the global state (unused).
            acc: the largest value sent to the unit.

        Returns:
            The write of `plastax.ACTIVATION`.
        """
        del u, i, g
        return UnitWrite.of((ACTIVATION, acc))


@dataclasses.dataclass(frozen=True)
class MaxPoolBackward:
    """A backward connection half: the gradient goes back to the source that won.

    A `BackwardConnPolicy` for the connections into a unit that holds the
    maximum of its sources (`MaxReduce`). A connection sends back the gradient
    at its destination where its source's activation equals its destination's,
    and 0 otherwise. Nothing is stored about which source won, so sources that
    are tied for the maximum each receive the whole gradient.

    The values are reduced at the sources by their own backward unit half,
    which sums them with what else is sent back to those units.

    Attributes:
        grad: the unit field the network's backward policies keep the
            gradient in: what is read at the destination and sent back.
    """

    grad: UnitField[np.float32]

    def map(
        self,
        u: UnitView,
        src: UnitIdx,
        dst: UnitIdx,
        c: ConnView,
        cid: ConnIdx,
        g: Any,
    ) -> Float[Array, ""]:
        """Send the destination's gradient back where the source won.

        Args:
            u: the unit view.
            src: index of the source unit, which receives the value.
            dst: index of the destination unit, the pooled unit.
            c: the connection view (unused).
            cid: index of the connection (unused).
            g: the global state (unused).

        Returns:
            The gradient at `dst` where the two activations are equal, else 0.
        """
        del c, cid, g
        won = u[ACTIVATION, src] == u[ACTIVATION, dst]
        gradient = u[self.grad, dst]
        return jnp.where(won, gradient, jnp.zeros_like(gradient))
