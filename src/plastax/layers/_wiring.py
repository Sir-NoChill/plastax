"""Which pairs a layer starts with, as a function of the layer's shape.

A layer that is not all-to-all is given `where=`: an array of booleans, or a
function that is handed the layer's `(features, n_in)` and returns one. The
functions here make such functions. They are numpy and hold their own seed: a
topology is traced more than once and without a key, so what a wiring draws
depends on its seed and the shape alone and is the same each time.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from plastax.layers._module import BuildError

type Wiring = Callable[[tuple[int, int]], np.ndarray]
"""Given `(features, n_in)`, the pairs a layer starts with: destinations by sources."""


def sparse(
    *, fan_in: int | None = None, density: float | None = None, seed: int = 0
) -> Wiring:
    """Wire a layer at random: some of its sources to each of its units.

    Give one of `fan_in` and `density`.

    Args:
        fan_in: How many distinct sources each unit starts with.
        density: The chance that a pair is there, each pair apart. A unit may
            then start with no source at all.
        seed: The seed of the draw. Two layers of one shape given wirings of
            one seed start with the same pairs.

    Returns:
        A function of `(features, n_in)` for `where=`.

    Raises:
        BuildError: If both or neither of `fan_in` and `density` are given, or
            one is out of range. When the function is called: if `fan_in` is
            more than the layer has sources.
    """
    if (fan_in is None) == (density is None):
        raise BuildError(
            f"px.layers.sparse takes one of `fan_in` and `density`; got "
            f"fan_in={fan_in!r} and density={density!r}"
        )
    if fan_in is not None and (
        isinstance(fan_in, bool) or not isinstance(fan_in, int) or fan_in < 1
    ):
        raise BuildError(
            f"px.layers.sparse takes a `fan_in` of at least 1, as an integer; "
            f"got {fan_in!r}"
        )
    if density is not None and not 0.0 < density <= 1.0:
        raise BuildError(
            f"px.layers.sparse takes a `density` above 0 and at most 1; got {density!r}"
        )

    def where(shape: tuple[int, int]) -> np.ndarray:
        features, n_in = shape
        rng = np.random.default_rng(seed)
        drawn = rng.random((features, n_in))
        if density is not None:
            mask: np.ndarray = drawn < density
            return mask
        assert fan_in is not None
        if fan_in > n_in:
            raise BuildError(
                f"px.layers.sparse(fan_in={fan_in}) was given to a layer with "
                f"{n_in} sources. A unit's sources are distinct, so `fan_in` is "
                f"at most the number of sources"
            )
        chosen = np.argsort(drawn, axis=1)[:, :fan_in]
        mask = np.zeros((features, n_in), np.bool_)
        np.put_along_axis(mask, chosen, True, axis=1)
        return mask

    return where


def pairs(*, src: np.ndarray, dst: np.ndarray) -> Wiring:
    """Wire a layer by naming its pairs.

    Args:
        src: For each pair, the place of its source among the layer's sources,
            along the last axis of the handle the layer is called with.
        dst: For each pair, the place of its destination among the layer's new
            units.

    Returns:
        A function of `(features, n_in)` for `where=`.

    Raises:
        BuildError: If `src` and `dst` are not two lists of integers of one
            length. When the function is called: if a place is outside the
            layer.
    """
    sources = np.asarray(src).reshape(-1)
    destinations = np.asarray(dst).reshape(-1)
    if sources.size != destinations.size:
        raise BuildError(
            f"px.layers.pairs takes as many sources as destinations, one of each "
            f"for a pair; got {sources.size} and {destinations.size}"
        )
    for name, ids in (("src", sources), ("dst", destinations)):
        if not np.issubdtype(ids.dtype, np.integer):
            raise BuildError(
                f"px.layers.pairs takes `{name}` as integers, the places of the "
                f"units; got an array of {ids.dtype}"
            )

    def where(shape: tuple[int, int]) -> np.ndarray:
        features, n_in = shape
        for what, ids, n, of in (
            ("source", sources, n_in, "sources"),
            ("destination", destinations, features, "units"),
        ):
            outside = ids[(ids < 0) | (ids >= n)]
            if outside.size:
                raise BuildError(
                    f"px.layers.pairs names {what} {int(outside[0])}, and the "
                    f"layer has {n} {of}: places run from 0 to {n - 1}"
                )
        mask = np.zeros((features, n_in), np.bool_)
        mask[destinations, sources] = True
        return mask

    return where
