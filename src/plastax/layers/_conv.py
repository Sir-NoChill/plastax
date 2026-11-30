"""The convolution: a window of sources for every new unit, with one kernel.

A helper written with the two primitives; it uses nothing a user could not. On
connection rows a convolution is one connection for every tap of every window.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from plastax import init as px_init
from plastax._types import Capacity, Format, Hint
from plastax.init import Initializer
from plastax.layers._module import BuildError, Module
from plastax.layers._policies import Given, split_pairs
from plastax.layers._primitives import (
    CreateConnections,
    CreateUnits,
    check_capacity,
    check_hint,
)
from plastax.layers._record import Native
from plastax.layers._units import ShapeError, Units
from plastax.policies import (
    INHERIT,
    Backward,
    BackwardConnPolicy,
    Forward,
    ForwardConnPolicy,
    Grow,
    Prune,
    Update,
)
from plastax.state import Convolution

type Padding = str | Sequence[tuple[int, int]]


def _per_axis(name: str, value: int | Sequence[int], axes: int) -> tuple[int, ...]:
    """One positive integer for each spatial axis, from an int or a sequence.

    Args:
        name: The argument's name, for the message.
        value: An integer, used for every axis, or one for each axis.
        axes: How many spatial axes there are.

    Returns:
        One integer per axis.

    Raises:
        ShapeError: If a sequence has another length than the number of axes,
            or a value is not an integer of at least 1.
    """
    each: tuple[Any, ...] = (
        (value,) * axes if isinstance(value, int | np.integer) else tuple(value)
    )
    if len(each) != axes:
        raise ShapeError(
            f"Conv was given {name}={value!r}, {len(each)} values, for a handle "
            f"with {axes} spatial axes; give one integer, or one for each axis"
        )
    for n in each:
        if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
            raise ShapeError(
                f"Conv takes {name} as integers of at least 1, got {value!r}"
            )
    return tuple(int(n) for n in each)


def _padding(
    padding: Padding,
    sizes: tuple[int, ...],
    kernel: tuple[int, ...],
    stride: tuple[int, ...],
    dilation: tuple[int, ...],
) -> tuple[tuple[int, int], ...]:
    """The zeros before and after each spatial axis, as `jax.lax` counts them.

    Args:
        padding: `"valid"`, `"same"`, or a `(low, high)` pair for each axis.
        sizes: The length of each spatial axis of the input.
        kernel: The kernel's length along each.
        stride: The stride along each.
        dilation: The kernel's dilation along each.

    Returns:
        The `(low, high)` pair of each axis.

    Raises:
        ShapeError: If `padding` is none of the three forms.
    """
    if padding == "valid":
        return ((0, 0),) * len(sizes)
    if padding == "same":
        pairs = []
        for n, k, s, d in zip(sizes, kernel, stride, dilation, strict=True):
            # As many outputs as `ceil(n / s)`; the smaller half goes first.
            total = max((-(-n // s) - 1) * s + d * (k - 1) + 1 - n, 0)
            pairs.append((total // 2, total - total // 2))
        return tuple(pairs)
    given: tuple[Any, ...] = () if isinstance(padding, str) else tuple(padding)

    def pair(value: object) -> bool:
        return (
            isinstance(value, tuple | list)
            and len(value) == 2
            and all(
                isinstance(n, int | np.integer) and not isinstance(n, bool) and n >= 0
                for n in value
            )
        )

    if len(given) != len(sizes) or not all(pair(value) for value in given):
        raise ShapeError(
            f'Conv takes padding as "valid", "same", or a (low, high) pair of '
            f"non-negative integers for each of the {len(sizes)} spatial axes; "
            f"got {padding!r}. Circular and reflect padding are not built"
        )
    return tuple((int(low), int(high)) for low, high in given)


class Conv(Module):
    """New units, each connected to a window of its input, with one kernel.

    Called with a handle of shape `spatial + (channels,)`, the layer creates
    `out + (features,)` units, where `out` is one length for each spatial axis.
    The unit at an output position is connected to every channel of the input
    units under the kernel placed there. A `(length, channels)` handle gives a
    1D convolution and `(height, width, channels)` a 2D one.

    With `shared=True`, the default, every position uses the same kernel: a
    convolution. The kernel is `kernel_size + (channels, features)`, which is
    the shape the initializer draws, and the layout of
    `jax.lax.conv_general_dilated`'s `HWIO`. With `shared=False` every
    connection has a weight of its own: a locally connected layer.

    A tap that falls outside the input, under `"same"` padding or pairs, is
    not created. That is the same as an input padded with zeros.

    The layer is four primitives, which give its blocks their paths:

    - `units`: the new units.
    - `weight`: the connections, in row-major order over
      `out + kernel_size + (channels, features)`, the taps outside left out.
    - `one` and `bias_weight`, with `bias=True`: one unit that is always 1 and
      a connection from it to each new unit; shared, one bias for each
      feature.

    Args:
        features: The number of channels the layer creates.
        kernel_size: The kernel's length along each spatial axis: one integer
            for all of them, or one for each.
        stride: The step between windows, likewise.
        padding: `"valid"` (the default) for windows that lie inside the
            input, `"same"` for `ceil(n / stride)` outputs along an axis of
            length `n`, or a `(low, high)` pair of zeros for each spatial axis.
            The conventions are `jax.lax.conv_general_dilated`'s.
        dilation: The step between the taps of the kernel, as `stride`.
        shared: Whether every position uses the same kernel.
        bias: Whether the layer has a bias.
        init: How the weights get their first values (see `plastax.init`), or
            None for the default.
        bias_init: The same for the bias weights. None starts them at 0.
        capacity: How many connection slots `weight` is given, as on `Dense`.
        hint: What is predicted to run the layer best (a `plastax.Hint`), or
            None. With `plastax.Format.DENSE` a shared convolution is run as
            one `jax.lax.conv_general_dilated` and has no connection rows; its
            pruning and growth are then refused, as for any dense layer.
        forward: The layer's forward pass, as on `Dense`: a pair, whose `conn`
            half goes to `weight` and whose `unit` half to `units`.
        backward: The layer's backward pass.
        update: The layer's update.
        prune: The layer's pruning. With `per = "weight"` it removes a kernel
            entry at every position.
        grow: The layer's growth. Shared, its rule proposes weights.

    Raises:
        TypeError: If `features` is not an integer, or a policy keyword is not
            a pair of its phase.
        ValueError: If `features` is less than 1.
        BuildError: If `capacity` is neither a `plastax.Capacity` nor a
            non-negative integer, `hint` is not a `plastax.Hint`, or the hint's
            format is `plastax.Format.DENSE` and the layer is not `shared`.
    """

    def __init__(
        self,
        features: int,
        kernel_size: int | Sequence[int],
        *,
        stride: int | Sequence[int] = 1,
        padding: Padding = "valid",
        dilation: int | Sequence[int] = 1,
        shared: bool = True,
        bias: bool = True,
        init: Initializer | None = None,
        bias_init: Initializer | None = None,
        capacity: int | Capacity = Capacity.INITIAL,
        hint: Hint | None = None,
        forward: Given[Forward[Any] | ForwardConnPolicy[Any, Any]] = INHERIT,
        backward: Given[Backward[Any] | BackwardConnPolicy[Any, Any]] = INHERIT,
        update: Given[Update[Any]] = INHERIT,
        prune: Given[Prune[Any]] = INHERIT,
        grow: Given[Grow[Any]] = INHERIT,
    ) -> None:
        if isinstance(features, bool) or not isinstance(features, int | np.integer):
            raise TypeError(
                f"Conv takes a number of features as an integer, "
                f"got {type(features).__name__}"
            )
        if features < 1:
            raise ValueError(
                f"Conv takes a number of features of at least 1, got {features}"
            )
        self.features = int(features)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.shared = bool(shared)
        self.bias = bias
        self.init = init
        self.bias_init = bias_init
        self.capacity = check_capacity(type(self).__name__, capacity)
        self.hint = check_hint(type(self).__name__, hint)
        if self.hint.format is Format.DENSE and not self.shared:
            raise BuildError(
                "Conv was given hint=px.Hint(format=px.Format.DENSE) and "
                "shared=False. A convolution is run as one tensor operation with "
                "one kernel; taps that each have a weight of their own are "
                "stored as connection rows. Leave the hint out, or share the "
                "kernel"
            )
        self.conn_policies, self.unit_policies = split_pairs(
            type(self).__name__,
            forward=forward,
            backward=backward,
            update=update,
            prune=prune,
            grow=grow,
        )

    def setup(self) -> None:
        """Declare the primitives the layer is made of."""
        conn, unit = self.conn_policies, self.unit_policies
        self.units = CreateUnits(
            forward=unit.forward,
            backward=unit.backward,
            update=unit.update,
            prune=unit.prune,
            grow=unit.grow,
        )
        self.weight = CreateConnections(
            init=self.init,
            capacity=self.capacity,
            hint=self.hint,
            forward=conn.forward,
            backward=conn.backward,
            update=conn.update,
            prune=conn.prune,
            grow=conn.grow,
        )
        if self.bias:
            self.one = CreateUnits(constant=1.0)
            bias_init = px_init.zeros() if self.bias_init is None else self.bias_init
            # A bias is learned as a weight is, and is never pruned or regrown.
            self.bias_weight = CreateConnections(
                init=bias_init,
                hint=self.hint,
                forward=conn.forward,
                backward=conn.backward,
                update=conn.update,
                prune=None,
                grow=None,
            )

    # See the note on `Dense.__call__`.
    def __call__(self, x: Units) -> Units:  # ty: ignore[incompatible-mutable-override]
        """Create the layer's units and connect each to its window of `x`.

        Args:
            x: The source units, of shape `spatial + (channels,)`.

        Returns:
            A handle to the new units, of shape `out + (features,)`.

        Raises:
            TypeError: If `x` is not a handle.
            ShapeError: If `x` has fewer than two axes or no channels; if
                `kernel_size`, `stride` or `dilation` does not fit its spatial
                axes; if `padding` is none of its three forms; or if no window
                fits along an axis.
        """
        if not isinstance(x, Units):
            raise TypeError(
                f"a Conv layer is called with a handle, got {type(x).__name__}"
            )
        if x.ndim < 2:
            raise ShapeError(
                f"a Conv layer takes a handle of spatial axes and then channels, "
                f"and this handle has shape {x.shape}. `x[..., None]` gives it one "
                f"channel; a layer that reads the whole of its last axis is Dense"
            )
        if x.shape[-1] == 0:
            raise ShapeError(
                f"a Conv layer needs at least one channel, got a handle of shape "
                f"{x.shape}"
            )
        *sizes_, channels = x.shape
        sizes = tuple(sizes_)
        axes = len(sizes)
        kernel = _per_axis("kernel_size", self.kernel_size, axes)
        stride = _per_axis("stride", self.stride, axes)
        dilation = _per_axis("dilation", self.dilation, axes)
        pads = _padding(self.padding, sizes, kernel, stride, dilation)
        out = tuple(
            (n + low + high - d * (k - 1) - 1) // s + 1
            for n, (low, high), k, s, d in zip(
                sizes, pads, kernel, stride, dilation, strict=True
            )
        )
        if min(out) < 1:
            raise ShapeError(
                f"a Conv layer with kernel_size={kernel}, dilation={dilation} and "
                f"padding={self.padding!r} has no window that fits a handle of "
                f"shape {x.shape}: it would create {out} positions"
            )
        x._record._claim(self)

        y = self.units(shape=(*out, self.features))
        # For each spatial axis, the input index of every tap of every window,
        # arranged along `out + kernel`: the axis's own output position and its
        # own place in the kernel vary, the others broadcast.
        index: list[np.ndarray] = []
        inside = np.ones((1,) * (2 * axes), bool)
        for a, (n, (low, _), k, s, d) in enumerate(
            zip(sizes, pads, kernel, stride, dilation, strict=True)
        ):
            at = s * np.arange(out[a])[:, None] + d * np.arange(k)[None, :] - low
            shape = [1] * (2 * axes)
            shape[a], shape[axes + a] = out[a], k
            at = at.reshape(shape)
            inside = inside & (at >= 0) & (at < n)
            # A tap outside is not created; its index only has to be one.
            index.append(np.clip(at, 0, n - 1))
        window = x[tuple(index)]  # out + kernel + (channels,)
        unit = (slice(None),) * axes + (None,) * (axes + 1) + (slice(None),)
        shared = self.shared
        self.weight(
            window[..., None],
            y[unit],
            weight_shape=(*kernel, channels, self.features) if shared else None,
            where=None if inside.all() else inside[..., None, None],
            # What the windows are, taken together: for a layer run as one
            # tensor operation.
            native=Native(Convolution(stride, pads, dilation), x.ids, y.ids),
        )
        if self.bias:
            self.bias_weight(
                self.one(shape=()),
                y,
                weight_shape=(self.features,) if shared else None,
            )
        return y
