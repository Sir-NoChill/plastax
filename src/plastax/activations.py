"""Activations: a function of a unit's summed input, and the derivative used going back.

    tanh = px.activations.tanh
    forward = px.policies.SumThenActivate(activation=tanh)
    backward = px.policies.ActivationBackward(pre=forward.pre, activation=tanh)

An activation is a value: any two of one kind are equal, so policies made with them are
equal too. Its derivative is given both the summed input `x` and the output `y`, and
need not be the true derivative of `fn` (`ltu`).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from plastax._types import UnitField

if TYPE_CHECKING:
    from plastax.layers._units import Units
    from plastax.policies import Backward, Forward


@dataclasses.dataclass(frozen=True, repr=False)
class Activation:
    """A function applied to a unit's summed input, with the derivative used going back.

    A subclass gives `fn` and `derivative`, each applied element by element to an
    array of any shape. It is a frozen dataclass, so that a policy holding one can be
    compared and hashed.

    A layer's units are given an activation in two ways, which make the same network:

        self.fc = px.layers.Dense(64, **relu.policies())   # in `setup`
        h = relu(self.fc(x))                               # in `__call__`
    """

    def __repr__(self) -> str:
        """Its name, as it is written in a field's name.

        Returns:
            The class name in lower case.
        """
        return type(self).__name__.lower()

    def fn(self, x: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
        """The unit's output.

        Args:
            x: The summed input of the unit, its pre-activation.

        Returns:
            The activation.
        """
        raise NotImplementedError

    def derivative(
        self, x: Float[Array, "*shape"], y: Float[Array, "*shape"]
    ) -> Float[Array, "*shape"]:
        """What the gradient at the unit's output is multiplied by going back.

        Args:
            x: The summed input of the unit.
            y: The unit's output, `fn(x)`.

        Returns:
            The factor: normally d(fn)/dx at `x`.
        """
        raise NotImplementedError

    def policies(
        self,
        *,
        grad: UnitField[np.float32] | None = None,
        seed: UnitField[np.float32] | None = None,
    ) -> dict[str, Forward[object] | Backward[object]]:
        """The two unit halves that give a layer's units this activation.

        They are the keywords of a layer: `Dense(64, **relu.policies())`. The forward
        half is `SumThenActivate` with this activation, and the backward half the
        `ActivationBackward` that reads its `pre`. The connection halves are left to
        the network.

        Args:
            grad: The field the backward half writes dL/d(pre-activation) to;
                `px.policies.GRAD` when not given.
            seed: The field the loss wrote dL/d(activation) to; `px.policies.SEED`
                when not given.

        Returns:
            `forward` and `backward`, each a pair with its unit half only.
        """
        # `plastax.policies` imports this module, so it is imported when called.
        from plastax.policies import Backward, Forward  # noqa: PLC0415

        summed, going_back = self._halves(grad, seed)
        return {"forward": Forward(unit=summed), "backward": Backward(unit=going_back)}

    def _halves(
        self, grad: UnitField[np.float32] | None, seed: UnitField[np.float32] | None
    ) -> tuple[Any, Any]:
        """The forward and the backward unit half of `policies`.

        Args:
            grad: As in `policies`.
            seed: As in `policies`.

        Returns:
            The two halves.
        """
        from plastax import policies as shipped  # noqa: PLC0415 - as in `policies`

        # `@px.policy` writes these classes' constructors when they are made, which
        # a type checker does not see: they are called untyped.
        sum_then_activate: Any = shipped.SumThenActivate
        activation_backward: Any = shipped.ActivationBackward
        summed = sum_then_activate(activation=self)
        going_back = activation_backward(
            pre=summed.pre,
            activation=self,
            grad=shipped.GRAD if grad is None else grad,
            seed=shipped.SEED if seed is None else seed,
        )
        return summed, going_back

    def __call__(
        self,
        h: Units,
        *,
        grad: UnitField[np.float32] | None = None,
        seed: UnitField[np.float32] | None = None,
    ) -> Units:
        """Give the units a handle names this activation, while a topology is traced.

        The units' forward and backward unit halves become those of `policies`, so
        `relu(self.fc(x))` is the layer made with `**relu.policies()`. Nothing is
        computed and no unit is created.

        The handle has to name every unit of each layer it touches, since the units
        a layer made have one unit policy. An activation on part of a layer is
        refused; it may be allowed later, by splitting the layer's units.

        Args:
            h: The handle, in any arrangement of its units.
            grad: As in `policies`.
            seed: As in `policies`.

        Returns:
            `h` itself.

        Raises:
            TypeError: If `h` is not a handle.
            BuildError: If `h` names part of a layer's units, units a layer gave a
                forward or backward unit policy of its own, units that already have
                an activation, or units no layer made (the network's inputs); or if
                the trace that made the handle has finished.
        """
        from plastax.layers._units import Units  # noqa: PLC0415 - as in `policies`

        if not isinstance(h, Units):
            raise TypeError(
                f"the activation {self!r} is applied to a handle, got "
                f"{type(h).__name__}; `{self!r}.fn` is the function on arrays"
            )
        forward, backward = self._halves(grad, seed)
        h._record._activate(h, repr(self), forward, backward)
        return h


@dataclasses.dataclass(frozen=True, repr=False)
class Identity(Activation):
    """The summed input itself; derivative 1."""

    def fn(self, x: Float[Array, "*shape"]) -> Float[Array, "*shape"]:  # noqa: D102 - as Activation
        return x

    def derivative(  # noqa: D102 - as Activation
        self, x: Float[Array, "*shape"], y: Float[Array, "*shape"]
    ) -> Float[Array, "*shape"]:
        del y
        return jnp.ones_like(x)


@dataclasses.dataclass(frozen=True, repr=False)
class Relu(Activation):
    """`max(x, 0)`; derivative 1 where the input is above 0, and 0 at 0 and below."""

    def fn(self, x: Float[Array, "*shape"]) -> Float[Array, "*shape"]:  # noqa: D102 - as Activation
        return jnp.maximum(x, 0.0)

    def derivative(  # noqa: D102 - as Activation
        self, x: Float[Array, "*shape"], y: Float[Array, "*shape"]
    ) -> Float[Array, "*shape"]:
        del y
        return (x > 0.0).astype(x.dtype)


@dataclasses.dataclass(frozen=True, repr=False)
class Tanh(Activation):
    """`tanh(x)`; derivative `1 - y**2`."""

    def fn(self, x: Float[Array, "*shape"]) -> Float[Array, "*shape"]:  # noqa: D102 - as Activation
        return jnp.tanh(x)

    def derivative(  # noqa: D102 - as Activation
        self, x: Float[Array, "*shape"], y: Float[Array, "*shape"]
    ) -> Float[Array, "*shape"]:
        del x
        return 1.0 - y * y


@dataclasses.dataclass(frozen=True, repr=False)
class Sigmoid(Activation):
    """`1 / (1 + exp(-x))`; derivative `y * (1 - y)`."""

    def fn(self, x: Float[Array, "*shape"]) -> Float[Array, "*shape"]:  # noqa: D102 - as Activation
        return 1.0 / (1.0 + jnp.exp(-x))

    def derivative(  # noqa: D102 - as Activation
        self, x: Float[Array, "*shape"], y: Float[Array, "*shape"]
    ) -> Float[Array, "*shape"]:
        del x
        return y * (1.0 - y)


@dataclasses.dataclass(frozen=True, repr=False)
class Ltu(Activation):
    """A linear threshold unit: 1 where the input is above 0, else 0.

    Its derivative is not that of the step, which is 0 everywhere it exists: going
    back it uses the sigmoid's, `s * (1 - s)` with `s = sigmoid(x)`. This is the one
    shipped activation that needs the summed input going back.
    """

    def fn(self, x: Float[Array, "*shape"]) -> Float[Array, "*shape"]:  # noqa: D102 - as Activation
        return (x > 0.0).astype(x.dtype)

    def derivative(  # noqa: D102 - as Activation
        self, x: Float[Array, "*shape"], y: Float[Array, "*shape"]
    ) -> Float[Array, "*shape"]:
        del y
        s = 1.0 / (1.0 + jnp.exp(-x))
        return s * (1.0 - s)


identity = Identity()
relu = Relu()
tanh = Tanh()
sigmoid = Sigmoid()
ltu = Ltu()

__all__ = [
    "Activation",
    "Identity",
    "Ltu",
    "Relu",
    "Sigmoid",
    "Tanh",
    "identity",
    "ltu",
    "relu",
    "sigmoid",
    "tanh",
]
