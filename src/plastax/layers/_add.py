"""Sums written with frozen connections: `Skip` and `Add`.

`Skip` sends one handle into units that exist; `Add` creates the units of a sum.

Helpers written with the two primitives; they use nothing a user could not. A unit
sums what all of its connections send, so a residual sum is a block of connections
of weight 1 that is never trained, pruned or regrown.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from plastax import init as px_init
from plastax._types import Hint
from plastax.layers._module import BuildError, Module, _show
from plastax.layers._policies import Given, conn_policies, split_pairs
from plastax.layers._primitives import CreateConnections, CreateUnits, check_hint
from plastax.layers._units import ShapeError, Units
from plastax.policies import (
    INHERIT,
    Backward,
    BackwardConnPolicy,
    Forward,
    ForwardConnPolicy,
)


def _number(layer: str, name: str, value: object) -> float:
    """Check one weight a layer was given.

    Args:
        layer: The layer's class name, for the message.
        name: The keyword, for the message.
        value: What the layer was given.

    Returns:
        The weight as a float.

    Raises:
        TypeError: If it is not a number.
    """
    if isinstance(value, bool) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise TypeError(
            f"{layer}({name}=...) takes the weight of its connections as a "
            f"number, got {value!r}"
        )
    return float(value)


class Skip(Module):
    """Frozen connections from one handle into units that already exist.

    Called as `skip(src, dst)`, the layer connects each unit of `src` to the unit
    of `dst` at the same place, after the two handles are broadcast against each
    other as arrays are. It creates no units. The units of `dst` then sum what
    these connections and their other connections send, which is the residual
    connection with no extra units:

    ```python
    y = self.conv(h)        # h and y have the same shape
    self.skip(h, y)         # y is now conv(h) + h
    ```

    Every connection has its own weight, which starts at `weight` and stays
    there: the layer has no update, no pruning and no growth.

    The layer is one primitive, which gives its block its path:

    - `weight`: the connections, in row-major order over the shape the two
      handles broadcast to.

    Args:
        weight: The weight of every connection.
        hint: What is predicted to run the layer best (a `plastax.Hint`), or
            None for the engine's choice. With `plastax.Format.DENSE` the layer
            is one elementwise product and has no connection rows.
        forward: The policy that maps each connection to a value for its
            destination (a `ForwardConnPolicy`): None for no policy, and not
            given to take the network's. The layer creates connections only, so
            it takes the connection policy itself, not a pair.
        backward: The same for its source (a `BackwardConnPolicy`).

    With the network's connection policies a skip sends what they compute with a
    weight of `weight`. Where that is not `weight` times the source's value,
    give the layer a `forward` and a `backward` of its own.

    Raises:
        TypeError: If `weight` is not a number, or a policy keyword is not a
            connection policy of its phase.
        BuildError: If `hint` is not a `plastax.Hint`.
    """

    def __init__(
        self,
        *,
        weight: float = 1.0,
        hint: Hint | None = None,
        forward: Given[ForwardConnPolicy[Any, Any]] = INHERIT,
        backward: Given[BackwardConnPolicy[Any, Any]] = INHERIT,
    ) -> None:
        name = type(self).__name__
        self.weight_value = _number(name, "weight", weight)
        self.hint = check_hint(name, hint)
        self.policies = conn_policies(
            name,
            forward=forward,
            backward=backward,
            update=None,
            prune=None,
            grow=None,
        )

    def setup(self) -> None:
        """Declare the primitive the layer is made of."""
        policies = self.policies
        self.weight = CreateConnections(
            init=px_init.constant(self.weight_value),
            hint=self.hint,
            forward=policies.forward,
            backward=policies.backward,
            update=None,
            prune=None,
            grow=None,
        )

    # See the note on `Dense.__call__`.
    def __call__(self, src: Units, dst: Units) -> Units:  # ty: ignore[incompatible-mutable-override]
        """Connect `src` to `dst`, unit by unit.

        Args:
            src: The source units.
            dst: The destination units, which exist already.

        Returns:
            `dst`, the same handle.

        Raises:
            TypeError: If `src` or `dst` is not a handle.
            BuildError: If the two handles come from different traces.
            ShapeError: If the two handles do not broadcast against each other.
        """
        for end in (src, dst):
            if not isinstance(end, Units):
                raise TypeError(
                    f"a Skip layer is called with two handles, a source and a "
                    f"destination; got {type(end).__name__}"
                )
        # Before anything is created: is this layer part of the trace, and is this
        # its first call in it?
        src._record._claim(self)
        self.weight(src, dst)
        return dst


class Add(Module):
    """New units that sum their operands, each through frozen connections.

    Called as `add(a, b)`, the layer creates units of the shape the operands
    broadcast to, as arrays do, and connects every operand to them: each new
    unit reads the unit of each operand at its place. The connections of operand
    `k` have the weight `weights[k]`, 1 when no weights are given, and are never
    trained, pruned or regrown.

    ```python
    self.add = px.layers.Add()                        # a + b
    self.difference = px.layers.Add(weights=(1.0, -1.0))   # a - b
    self.total = px.layers.Add(weights=(1.0, 1.0, 1.0))    # a + b + c
    ```

    The number of operands is fixed when the layer is written: as many as
    `weights` has, or two.

    The layer's primitives, which give its blocks their paths:

    - `units`: the new units.
    - `terms`: one block of connections for each operand, `terms.0` for the
      first, each in row-major order over the new units' shape.

    Args:
        weights: The weight of each operand's connections, one number for each
            operand and at least two; or None for two operands of weight 1.
        hint: What is predicted to run the layer best (a `plastax.Hint`), or
            None for the engine's choice. It is the hint of every operand's
            connections.
        forward: The layer's forward pass, as on `Dense`: a
            `plastax.policies.Forward`, or one object with `map`, `combine` and
            `apply`. The `unit` half goes to the new units, which is where an
            activation is given, and the `conn` half to every operand's
            connections. A half the pair does not give is the network's, None
            says the layer has none, and not given takes the network's.
        backward: The layer's backward pass, a `plastax.policies.Backward`,
            likewise.

    The new units take the network's update, pruning and growth.

    Raises:
        TypeError: If `weights` is not a sequence of numbers, or a policy
            keyword is not a pair of its phase.
        ValueError: If `weights` has fewer than two numbers.
        BuildError: If `hint` is not a `plastax.Hint`.
    """

    def __init__(
        self,
        *,
        weights: Sequence[float] | None = None,
        hint: Hint | None = None,
        forward: Given[Forward[Any] | ForwardConnPolicy[Any, Any]] = INHERIT,
        backward: Given[Backward[Any] | BackwardConnPolicy[Any, Any]] = INHERIT,
    ) -> None:
        name = type(self).__name__
        if weights is None:
            self.weights: tuple[float, ...] = (1.0, 1.0)
        else:
            given: object = weights
            if isinstance(given, str) or not isinstance(given, Sequence | np.ndarray):
                raise TypeError(
                    f"{name}(weights=...) takes one number for each operand, such "
                    f"as (1.0, -1.0); got {weights!r}"
                )
            self.weights = tuple(_number(name, "weights", w) for w in weights)
            if len(self.weights) < 2:
                raise ValueError(
                    f"{name}(weights=...) takes one number for each operand, and "
                    f"a sum has at least two; got {weights!r}"
                )
        self.hint = check_hint(name, hint)
        self.conn_policies, self.unit_policies = split_pairs(
            name,
            forward=forward,
            backward=backward,
            update=INHERIT,
            prune=INHERIT,
            grow=INHERIT,
        )

    def setup(self) -> None:
        """Declare the primitives the layer is made of."""
        conn, unit = self.conn_policies, self.unit_policies
        self.units = CreateUnits(forward=unit.forward, backward=unit.backward)
        # One block for each operand, so that each has a path of its own.
        self.terms = [
            CreateConnections(
                init=px_init.constant(weight),
                hint=self.hint,
                forward=conn.forward,
                backward=conn.backward,
                update=None,
                prune=None,
                grow=None,
            )
            for weight in self.weights
        ]

    # See the note on `Dense.__call__`.
    def __call__(self, *operands: Units) -> Units:  # ty: ignore[incompatible-mutable-override]
        """Create the layer's units and connect every operand to them.

        Args:
            *operands: The units to sum, as many as the layer has weights.

        Returns:
            A handle to the new units, of the shape the operands broadcast to.

        Raises:
            TypeError: If an operand is not a handle.
            BuildError: If the layer is called with another number of operands
                than it was written for, or the handles come from different
                traces.
            ShapeError: If the operands do not broadcast against each other.
        """
        for operand in operands:
            if not isinstance(operand, Units):
                raise TypeError(
                    f"an Add layer is called with handles, one for each operand; "
                    f"got {type(operand).__name__}"
                )
        if len(operands) != len(self.weights):
            ones = ", ".join(["1.0"] * max(len(operands), 2))
            where = "an Add layer" if self._path is None else _show(self._path)
            raise BuildError(
                f"{where} sums {len(self.weights)} operands and was called with "
                f"{len(operands)}. The number of operands is fixed when the layer "
                f"is written: px.layers.Add(weights=({ones})) sums "
                f"{max(len(operands), 2)}"
            )
        try:
            shape = np.broadcast_shapes(*(operand.shape for operand in operands))
        except ValueError:
            shapes = ", ".join(str(operand.shape) for operand in operands)
            raise ShapeError(
                f"an Add layer sums handles that broadcast against each other, as "
                f"arrays do; handles of shapes {shapes} do not"
            ) from None
        operands[0]._record._claim(self)

        y = self.units(shape=tuple(int(n) for n in shape))
        for term, operand in zip(self.terms, operands, strict=True):
            term(operand, y)
        return y
