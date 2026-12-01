"""Max pooling: a window of sources for every new unit, which keeps the largest.

A helper written with the two primitives; it uses nothing a user could not. On
connection rows a pooling is one connection of weight 1 for every tap of every
window, into units that reduce what they receive with `max`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

from plastax import init as px_init
from plastax._types import Format, Hint, UnitField
from plastax.layers._module import BuildError, Module
from plastax.layers._policies import Given, split_pairs
from plastax.layers._primitives import CreateConnections, CreateUnits, check_hint
from plastax.layers._record import Native
from plastax.layers._units import ShapeError, Units
from plastax.layers._window import Padding, pad_pairs, per_axis, positions, taps
from plastax.policies import (
    INHERIT,
    Backward,
    BackwardConnPolicy,
    Forward,
    ForwardConnPolicy,
    MaxPoolBackward,
    MaxReduce,
)
from plastax.state import Pooling


class MaxPool(Module):
    """New units, each the maximum of a window of its input, channel by channel.

    Called with a handle of shape `spatial + (channels,)`, the layer creates
    `out + (channels,)` units, where `out` is one length for each spatial axis.
    The unit at an output position and a channel is connected to the units of
    that channel under the window placed there, and holds the largest of their
    values. Channels are kept apart. A `(length, channels)` handle gives a 1D
    pooling and `(height, width, channels)` a 2D one.

    ```python
    self.pool = px.layers.MaxPool(2, grad=GRAD)   # 2 x 2 windows, stride 2
    p = self.pool(h)                              # (28, 28, 16) -> (14, 14, 16)
    ```

    A tap that falls outside the input, under `"same"` padding or pairs, is
    not created, so padding never wins a maximum.

    The connections have a weight of 1 and are never trained, pruned or
    regrown. Going forward they take the network's connection policy, which
    with a weight of 1 sends the source's value, and the new units reduce what
    arrives with `plastax.monoid.max_` (`plastax.policies.MaxReduce`). Going
    backward a connection sends the gradient to the source that won
    (`plastax.policies.MaxPoolBackward`): sources that are tied each receive
    the whole gradient, and no winner is stored. That policy reads the
    gradient at the pooled unit, so the layer is told which field holds it:
    `grad=`, the field the network's backward policies use. In a network that
    has a backward pass, a `MaxPool` given neither `grad=` nor `backward=` is
    refused when the network is built.

    The layer is two primitives, which give its blocks their paths:

    - `units`: the new units.
    - `weight`: the connections, in row-major order over
      `out + window + (channels,)`, the taps outside left out.

    Args:
        window: The window's length along each spatial axis: one integer for
            all of them, or one for each.
        stride: The step between windows, likewise. None, the default, for
            the window itself: windows that do not overlap.
        padding: `"valid"` (the default) for windows that lie inside the
            input, `"same"` for `ceil(n / stride)` outputs along an axis of
            length `n`, or a `(low, high)` pair for each spatial axis. The
            conventions are `jax.lax.reduce_window`'s.
        grad: The unit field the network's backward policies keep the
            gradient in, or None. With it the connections' backward policy is
            `plastax.policies.MaxPoolBackward(grad)`.
        hint: What is predicted to run the layer best (a `plastax.Hint`), or
            None. Unlike other layers, a pool is run as a tensor operation
            unless it is told otherwise: one `jax.lax.reduce_window`, with no
            connection rows (`plastax.Format.DENSE`, which None and
            `plastax.Format.AUTO` mean here). `plastax.Format.COO` or
            `plastax.Format.CSR` stores it as connection rows.
        forward: The layer's forward pass, as on `Dense`: a pair, whose `conn`
            half goes to `weight` and whose `unit` half to `units`. A unit
            half that is not given is `plastax.policies.MaxReduce()`, not the
            network's.
        backward: The layer's backward pass. A `conn` half that is not given
            is the one `grad=` makes; the `unit` half is the network's.

    The new units take the network's update, pruning and growth.

    Raises:
        TypeError: If a policy keyword is not a pair of its phase.
        BuildError: If `grad` is not a `plastax.UnitField`, if `grad` is given
            together with a `backward` that has a connection half, or `hint`
            is not a `plastax.Hint`.
    """

    def __init__(
        self,
        window: int | Sequence[int],
        *,
        stride: int | Sequence[int] | None = None,
        padding: Padding = "valid",
        grad: UnitField[Any] | None = None,
        hint: Hint | None = None,
        forward: Given[Forward[Any] | ForwardConnPolicy[Any, Any]] = INHERIT,
        backward: Given[Backward[Any] | BackwardConnPolicy[Any, Any]] = INHERIT,
    ) -> None:
        name = type(self).__name__
        self.window = window
        self.stride = stride
        self.padding = padding
        given: object = grad
        if given is not None and not isinstance(given, UnitField):
            raise BuildError(
                f"{name}(grad=...) takes the unit field the network's backward "
                f"policies keep the gradient in, a px.UnitField; got {grad!r}"
            )
        self.grad = grad
        # A pool has no weights and its connections never change, so stored
        # as rows it is a gather and a scatter for every tap and nothing more.
        # Unless it is told a format, it is a tensor operation.
        given_hint = check_hint(name, hint)
        self.hint = (
            dataclasses.replace(given_hint, format=Format.DENSE)
            if given_hint.format is Format.AUTO
            else given_hint
        )
        self.conn_policies, self.unit_policies = split_pairs(
            name,
            forward=forward,
            backward=backward,
            update=INHERIT,
            prune=INHERIT,
            grow=INHERIT,
        )
        if grad is not None and self.conn_policies.backward is not INHERIT:
            raise BuildError(
                f"{name} was given grad= and a backward= that has a connection "
                f"policy. `grad=` makes the connections' backward policy, "
                f"px.policies.MaxPoolBackward(grad); give one of the two, or "
                f"give `backward=` the unit half alone, "
                f"px.policies.Backward(unit=...)"
            )

    def setup(self) -> None:
        """Declare the primitives the layer is made of."""
        conn, unit = self.conn_policies, self.unit_policies
        self.units = CreateUnits(
            forward=MaxReduce() if unit.forward is INHERIT else unit.forward,
            backward=unit.backward,
        )
        # Not given and no `grad=`: left to the network here, and refused when
        # a network that has a backward pass is built (`Network.build`).
        backward = conn.backward
        if backward is INHERIT and self.grad is not None:
            backward = MaxPoolBackward(self.grad)
        self.weight = CreateConnections(
            init=px_init.constant(1.0),
            hint=self.hint,
            forward=conn.forward,
            backward=backward,
            update=None,
            prune=None,
            grow=None,
        )

    # See the note on `Dense.__call__`.
    def __call__(self, x: Units) -> Units:  # ty: ignore[incompatible-mutable-override]
        """Create the layer's units and connect each to its window of `x`.

        Args:
            x: The source units, of shape `spatial + (channels,)`.

        Returns:
            A handle to the new units, of shape `out + (channels,)`.

        Raises:
            TypeError: If `x` is not a handle.
            ShapeError: If `x` has fewer than two axes or no channels; if
                `window` or `stride` does not fit its spatial axes; if
                `padding` is none of its three forms; or if no window fits
                along an axis.
        """
        if not isinstance(x, Units):
            raise TypeError(
                f"a MaxPool layer is called with a handle, got {type(x).__name__}"
            )
        if x.ndim < 2:
            raise ShapeError(
                f"a MaxPool layer takes a handle of spatial axes and then "
                f"channels, and this handle has shape {x.shape}. `x[..., None]` "
                f"gives it one channel"
            )
        if x.shape[-1] == 0:
            raise ShapeError(
                f"a MaxPool layer needs at least one channel, got a handle of "
                f"shape {x.shape}"
            )
        *sizes_, channels = x.shape
        sizes = tuple(sizes_)
        axes = len(sizes)
        name = type(self).__name__
        window = per_axis(name, "window", self.window, axes)
        stride = (
            window
            if self.stride is None
            else per_axis(name, "stride", self.stride, axes)
        )
        whole = (1,) * axes  # the taps of a window are next to each other
        pads = pad_pairs(name, self.padding, sizes, window, stride, whole)
        out = positions(sizes, pads, window, stride, whole)
        if min(out) < 1:
            raise ShapeError(
                f"a MaxPool layer with window={window} and "
                f"padding={self.padding!r} has no window that fits a handle of "
                f"shape {x.shape}: it would create {out} positions"
            )
        x._record._claim(self)

        y = self.units(shape=(*out, channels))
        # The input index of every tap of every window, along `out + window`.
        index, inside = taps(sizes, pads, window, stride, whole, out)
        under = x[index]  # out + window + (channels,)
        unit = (slice(None),) * axes + (None,) * axes + (slice(None),)
        self.weight(
            under,
            y[unit],
            where=None if inside.all() else inside[..., None],
            # What the windows are, taken together: for a layer run as one
            # tensor operation.
            native=Native(Pooling(window, stride, pads), x.ids, y.ids),
        )
        return y
