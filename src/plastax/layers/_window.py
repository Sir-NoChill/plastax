"""Windows over a grid of units: what `Conv` and `MaxPool` share.

Both layers place a window at each output position of a grid with its channels
last, and connect the new unit there to the units under the window. This is the
arithmetic of where the windows are: the stride, the padding, how many
positions there are, and which input each tap of each window reads. The
conventions are those of `jax.lax.conv_general_dilated` and
`jax.lax.reduce_window`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from plastax.layers._units import ShapeError

type Padding = str | Sequence[tuple[int, int]]


def per_axis(
    layer: str, name: str, value: int | Sequence[int], axes: int
) -> tuple[int, ...]:
    """One positive integer for each spatial axis, from an int or a sequence.

    Args:
        layer: The layer's class name, for the message.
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
            f"{layer} was given {name}={value!r}, {len(each)} values, for a handle "
            f"with {axes} spatial axes; give one integer, or one for each axis"
        )
    for n in each:
        if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
            raise ShapeError(
                f"{layer} takes {name} as integers of at least 1, got {value!r}"
            )
    return tuple(int(n) for n in each)


def pad_pairs(
    layer: str,
    padding: Padding,
    sizes: tuple[int, ...],
    kernel: tuple[int, ...],
    stride: tuple[int, ...],
    dilation: tuple[int, ...],
) -> tuple[tuple[int, int], ...]:
    """The places before and after each spatial axis, as `jax.lax` counts them.

    Args:
        layer: The layer's class name, for the message.
        padding: `"valid"`, `"same"`, or a `(low, high)` pair for each axis.
        sizes: The length of each spatial axis of the input.
        kernel: The window's length along each.
        stride: The stride along each.
        dilation: The step between the window's taps along each.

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
            f'{layer} takes padding as "valid", "same", or a (low, high) pair of '
            f"non-negative integers for each of the {len(sizes)} spatial axes; "
            f"got {padding!r}. Circular and reflect padding are not built"
        )
    return tuple((int(low), int(high)) for low, high in given)


def positions(
    sizes: tuple[int, ...],
    pads: tuple[tuple[int, int], ...],
    kernel: tuple[int, ...],
    stride: tuple[int, ...],
    dilation: tuple[int, ...],
) -> tuple[int, ...]:
    """How many windows fit along each spatial axis.

    Args:
        sizes: The length of each spatial axis of the input.
        pads: The `(low, high)` padding of each.
        kernel: The window's length along each.
        stride: The stride along each.
        dilation: The step between the window's taps along each.

    Returns:
        The number of output positions along each axis, which is less than 1
        along an axis no window fits.
    """
    return tuple(
        (n + low + high - d * (k - 1) - 1) // s + 1
        for n, (low, high), k, s, d in zip(
            sizes, pads, kernel, stride, dilation, strict=True
        )
    )


def taps(
    sizes: tuple[int, ...],
    pads: tuple[tuple[int, int], ...],
    kernel: tuple[int, ...],
    stride: tuple[int, ...],
    dilation: tuple[int, ...],
    out: tuple[int, ...],
) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """The input each tap of each window reads, and whether it is inside.

    Args:
        sizes: The length of each spatial axis of the input.
        pads: The `(low, high)` padding of each.
        kernel: The window's length along each.
        stride: The stride along each.
        dilation: The step between the window's taps along each.
        out: The number of output positions along each (`positions`).

    Returns:
        For each spatial axis, the input index of every tap of every window,
        arranged along `out + kernel`: the axis's own output position and its
        own place in the window vary, the others broadcast, so the tuple
        indexes a handle's spatial axes to `out + kernel`. A tap outside the
        input is moved to the nearest index inside. And, in `out + kernel`
        with length 1 along the axes it is the same along, whether each tap
        is inside the input.
    """
    axes = len(sizes)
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
    return tuple(index), inside
