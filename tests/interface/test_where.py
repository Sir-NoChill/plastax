"""`CreateConnections(..., where=)`: pairs of a broadcast that are not created.

Plan `plans/20261130T231655Z-shared-convolution.md` (workspace root), C4 and stage 1.
The weights still broadcast against the whole shape, so a connection uses the weight of
its place whether or not its neighbours exist.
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
