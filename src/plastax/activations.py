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

import jax.numpy as jnp
from jaxtyping import Array, Float


@dataclasses.dataclass(frozen=True, repr=False)
class Activation:
    """A function applied to a unit's summed input, with the derivative used going back.

    A subclass gives `fn` and `derivative`, each applied element by element to an
    array of any shape. It is a frozen dataclass, so that a policy holding one can be
    compared and hashed.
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
