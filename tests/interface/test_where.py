"""`CreateConnections(..., where=)`: pairs of a broadcast that are not created.

Plan `plans/20261130T231655Z-shared-convolution.md` (workspace root), C4 and stage 1.
The weights still broadcast against the whole shape, so a connection uses the weight of
its place whether or not its neighbours exist.

`px.layers.Dense(..., where=)` hands the same argument to its `weight` primitive: an
array, or a function of `(features, n_in)` such as `px.layers.sparse` and
`px.layers.pairs` give (owner, 2026-12-05).
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, CreateConnections, CreateUnits, ShapeError

KEY = jax.random.key(0)
N_IN, N_OUT = 4, 3
# Row = destination, column = source: a band, and one destination with one source.
MASK = np.array(
    [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]],
    bool,
)


def traced(where: Any = MASK, **call: Any) -> pxl.ConnBlock:
    class Net(pxl.Module):
        def setup(self) -> None:
            self.units = CreateUnits()
            self.weight = CreateConnections(**call.pop("layer", {}))

        def __call__(self, x: pxl.Units) -> pxl.Units:
            y = self.units(shape=(N_OUT,))
            self.weight(x[None, :], y[:, None], where=where, **call)
            return y

    return pxl.trace(Net(), {"x": (N_IN,)}).blocks[0]


def test_a_pair_where_the_mask_is_false_is_not_created() -> None:
    block = traced()

    # Inputs are units 0 to 3 and the new units 4 to 6.
    pairs = list(zip(block.src.tolist(), block.dst.tolist(), strict=True))
    assert pairs == [(0, 4), (1, 4), (1, 5), (2, 5), (3, 6)]
    assert block.shape == (N_OUT, N_IN)
    np.testing.assert_array_equal(block.place, np.flatnonzero(MASK))


def test_without_a_mask_a_block_is_recorded_as_before() -> None:
    assert traced(where=None).place is None
    assert traced(where=None).src.size == N_OUT * N_IN


def test_a_mask_broadcasts_to_the_handles_shape() -> None:
    by_source = np.array([True, False, True, True])

    block = traced(where=by_source)

    assert set(block.src.tolist()) == {0, 2, 3} and block.src.size == 3 * N_OUT


def test_a_connection_uses_the_weight_of_its_place() -> None:
    # One weight for each source, shared by the destinations.
    block = traced(weight_shape=(1, N_IN))

    # The kept pairs are at sources 0, 1, 1, 2, 3.
    np.testing.assert_array_equal(block.weight_index, [0, 1, 1, 2, 3])
    np.testing.assert_array_equal(block.weight_of(np.array([4, 0])), [3, 0])


def test_an_unshared_block_keeps_the_initial_values_of_its_places() -> None:
    values = np.arange(N_OUT * N_IN, dtype=np.float32).reshape(N_OUT, N_IN)

    class Net(pxl.Module):
        def setup(self) -> None:
            self.units = CreateUnits()
            self.weight = CreateConnections(init=px.init.array(values))

        def __call__(self, x: pxl.Units) -> pxl.Units:
            y = self.units(shape=(N_OUT,))
            self.weight(x[None, :], y[:, None], where=MASK)
            return y

    class WeightedSum:
        combine = px.monoid.sum_

        def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
            return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]

        def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
            return px.UnitWrite.of((px.ACTIVATION, acc))

    net = type(
        "Net",
        (px.Network,),
        {"topology": Net(), "input_shape": (N_IN,), "forward": WeightedSum()},
    )
    static, state = net.build(KEY)

    read = px.inspect.connections(net, (static, state))
    got = np.zeros((N_OUT, N_IN), np.float32)
    got[read.dst - N_IN, read.src] = read.field(px.WEIGHT)
    np.testing.assert_array_equal(got, np.where(MASK, values, 0.0))


def test_a_mask_is_an_array_of_booleans() -> None:
    with pytest.raises(BuildError, match="an array of booleans; got an array of int"):
        traced(where=MASK.astype(np.int64))


def test_a_mask_that_does_not_broadcast_is_refused() -> None:
    with pytest.raises(ShapeError, match=r"`where` of shape \(5,\) does not broadcast"):
        traced(where=np.ones(5, bool))


def test_a_shared_weight_left_with_no_connection_is_refused() -> None:
    no_first_source = MASK.copy()
    no_first_source[:, 0] = False

    with pytest.raises(BuildError) as refused:
        traced(where=no_first_source, weight_shape=(1, N_IN))

    assert "leaves 1 of them with no connection (the first at (0, 0))" in str(
        refused.value
    )


def test_a_tensor_product_that_shares_its_weights_cannot_leave_pairs_out() -> None:
    # One with a weight for every pair can: the pairs left out are dead in its
    # mask (`test_dense_masking.py`).
    with pytest.raises(BuildError, match="cannot leave pairs out"):
        traced(layer={"hint": px.Hint(format=px.Format.DENSE)}, weight_shape=(1, N_IN))
    assert traced(layer={"hint": px.Hint(format=px.Format.DENSE)}).place is not None


# --------------------------------------------------------------------------- #
# `Dense(where=)`, and the helpers that give it a mask
# --------------------------------------------------------------------------- #
def dense_block(where: Any, n_in: int = N_IN, **layer: Any) -> pxl.ConnBlock:
    """The weight block of `Dense(N_OUT, where=where)` called on `n_in` inputs."""

    class Net(pxl.Module):
        def setup(self) -> None:
            self.fc = pxl.Dense(N_OUT, bias=False, where=where, **layer)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.fc(x)

    return pxl.trace(Net(), {"x": (n_in,)}).blocks[0]


def mask_of(block: pxl.ConnBlock) -> np.ndarray:
    """A block's pairs as a mask of destinations by sources."""
    assert block.place is not None
    mask = np.zeros(block.shape, bool).reshape(-1)
    mask[block.place] = True
    return mask.reshape(block.shape)


def test_a_dense_layer_given_a_mask_creates_the_pairs_it_marks() -> None:
    block = dense_block(MASK)

    assert block.path == ("fc", "weight")
    np.testing.assert_array_equal(block.place, traced().place)
    np.testing.assert_array_equal(block.src, traced().src)
    np.testing.assert_array_equal(block.dst, traced().dst)


def test_a_dense_layer_given_no_mask_is_as_before() -> None:
    assert dense_block(None).place is None


def test_a_function_is_called_with_the_features_and_the_sources() -> None:
    seen = []

    def where(shape: tuple[int, ...]) -> np.ndarray:
        seen.append(shape)
        return MASK

    np.testing.assert_array_equal(mask_of(dense_block(where)), MASK)
    assert seen == [(N_OUT, N_IN)]


def test_the_mask_is_the_same_at_every_position() -> None:
    class Net(pxl.Module):
        def setup(self) -> None:
            self.fc = pxl.Dense(N_OUT, bias=False, where=MASK)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.fc(x)

    block = pxl.trace(Net(), {"x": (2, N_IN)}).blocks[0]

    assert block.shape == (2, N_OUT, N_IN)
    np.testing.assert_array_equal(mask_of(block), np.stack([MASK, MASK]))


def test_sparse_fan_in_gives_every_unit_that_many_distinct_sources() -> None:
    mask = mask_of(dense_block(px.layers.sparse(fan_in=3), n_in=10))

    assert mask.shape == (N_OUT, 10)
    np.testing.assert_array_equal(mask.sum(axis=1), 3)
    # Not the same three for every unit.
    assert len({tuple(row) for row in mask}) > 1


def test_sparse_wiring_is_the_same_each_time_it_is_traced() -> None:
    # A topology is traced more than once, without a key: the wiring is the seed's.
    wiring = px.layers.sparse(fan_in=3)
    again = px.layers.sparse(fan_in=3)
    other = px.layers.sparse(fan_in=3, seed=1)

    first = mask_of(dense_block(wiring, n_in=10))
    np.testing.assert_array_equal(mask_of(dense_block(wiring, n_in=10)), first)
    np.testing.assert_array_equal(mask_of(dense_block(again, n_in=10)), first)
    assert (mask_of(dense_block(other, n_in=10)) != first).any()


def test_sparse_density_gives_about_that_fraction() -> None:
    class Net(pxl.Module):
        def setup(self) -> None:
            self.fc = pxl.Dense(40, bias=False, where=px.layers.sparse(density=0.25))

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.fc(x)

    block = pxl.trace(Net(), {"x": (40,)}).blocks[0]

    assert 0.15 * 1600 < block.src.size < 0.35 * 1600


def test_pairs_are_places_among_the_sources_and_the_new_units() -> None:
    wiring = px.layers.pairs(src=np.array([0, 1, 2, 3]), dst=np.array([0, 0, 1, 1]))

    mask = mask_of(dense_block(wiring))

    expected = np.zeros((N_OUT, N_IN), bool)
    expected[[0, 0, 1, 1], [0, 1, 2, 3]] = True
    np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: px.layers.sparse(), "one of `fan_in` and `density`"),
        (lambda: px.layers.sparse(fan_in=2, density=0.5), "one of `fan_in` and"),
        (lambda: px.layers.sparse(fan_in=0), "`fan_in` of at least 1"),
        (lambda: px.layers.sparse(density=1.5), "`density` above 0 and at most 1"),
        (
            lambda: px.layers.pairs(src=np.array([0, 1]), dst=np.array([0])),
            "as many sources as destinations",
        ),
    ],
)
def test_a_wiring_that_says_nothing_usable_is_refused_where_it_is_written(
    make: Any, match: str
) -> None:
    with pytest.raises(BuildError, match=match):
        make()


def test_a_wiring_that_does_not_fit_the_layer_is_refused_when_it_is_called() -> None:
    with pytest.raises(BuildError, match="fan_in=5.*4 sources"):
        dense_block(px.layers.sparse(fan_in=5))
    with pytest.raises(BuildError, match="source 7.*4 sources"):
        dense_block(px.layers.pairs(src=np.array([7]), dst=np.array([0])))
    with pytest.raises(ShapeError, match="does not broadcast"):
        dense_block(np.ones((2, 2), bool))


def test_a_sparse_dense_layer_hinted_dense_starts_with_the_rest_dead() -> None:
    class Net(pxl.Module):
        def setup(self) -> None:
            self.fc = pxl.Dense(
                N_OUT,
                bias=False,
                where=px.layers.sparse(fan_in=2),
                hint=px.Hint(format=px.Format.DENSE),
            )

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.fc(x)

    class WeightedSum:
        combine = px.monoid.sum_
        linear_input = px.ACTIVATION

        def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
            return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]

        def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
            return px.UnitWrite.of((px.ACTIVATION, acc))

    net = type(
        "Net",
        (px.Network,),
        {"topology": Net(), "input_shape": (N_IN,), "forward": WeightedSum()},
    )
    static, state = net.build(KEY)

    (block,) = static.dense
    dead = np.asarray(state.dense[0]["dead"])
    assert block.masked and block.capacity == N_OUT * 2
    np.testing.assert_array_equal((~dead).sum(axis=1), 2)
