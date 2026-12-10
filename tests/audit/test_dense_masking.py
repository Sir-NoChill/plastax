"""Domain: a layer that starts sparse (`where=`), and pruning and growth in a layer
run as a tensor product.

A `Dense` layer given `where=` creates only the pairs it marks. A layer hinted
`px.Format.DENSE` that can lose or gain connections keeps a mask beside its weights;
the rule every test here comes back to is that such a layer behaves as the same layer
on rows does.

The network is the toy of `toy.py`. Matrices are destinations by sources.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, ShapeError

from . import policies, toy
from .toy import DENSE, KEY, RandomRegrow

# A band, and one destination with a single source. Every destination has a source,
# as a layer that grows must.
START = np.array(
    [[True, False, True, False], [False, True, True, False], [True, False, False, True]]
)
FULL = toy.W2.size


def pairs_of(where: Any, **one_layer: Any) -> np.ndarray:
    """The pairs a one-layer network given `where=` is built with."""
    net = toy.one_layer(where, **one_layer)
    return toy.layer(net, *net.build(KEY), "only")["live"]


# --------------------------------------------------------------------------- #
# A sparse start: `where=`
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("where", "expected"),
    [
        pytest.param(START, START, id="a_mask"),
        pytest.param(
            np.array([True, False, True, True]),
            np.tile([True, False, True, True], (3, 1)),
            id="a_mask_that_broadcasts",
        ),
        pytest.param(lambda shape: START, START, id="a_function_of_the_shape"),
        pytest.param(
            px.layers.pairs(src=np.array([0, 1, 2, 3]), dst=np.array([0, 0, 1, 1])),
            np.array([[1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0]], bool),
            id="pairs",
        ),
    ],
)
def test_a_layer_given_where_creates_the_pairs_it_marks_and_no_others(
    where: Any, expected: np.ndarray
) -> None:
    np.testing.assert_array_equal(pairs_of(where), expected)


def test_a_connection_starts_with_the_weight_of_its_place() -> None:
    values = np.arange(12, dtype=np.float32).reshape(3, 4) + 1.0
    net = toy.one_layer(START, init=px.init.array(values))

    read = toy.layer(net, *net.build(KEY), "only")

    np.testing.assert_array_equal(read["weight"], np.where(START, values, 0.0))


def test_sparse_wiring_is_fixed_by_its_seed() -> None:
    first = pairs_of(px.layers.sparse(fan_in=3), n_in=10)

    # Every unit has that many distinct sources, and not the same ones.
    np.testing.assert_array_equal(first.sum(axis=1), 3)
    assert len({tuple(row) for row in first}) > 1
    # A topology is traced more than once: the wiring is the seed's, not the trace's.
    np.testing.assert_array_equal(pairs_of(px.layers.sparse(fan_in=3), n_in=10), first)
    assert (pairs_of(px.layers.sparse(fan_in=3, seed=1), n_in=10) != first).any()
    # By density, about that fraction of the pairs.
    by_density = pairs_of(px.layers.sparse(density=0.25), n_in=400)
    assert 0.15 < by_density.mean() < 0.35


# --------------------------------------------------------------------------- #
# The mask of a layer run as a tensor product
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("declared", "masked"),
    [
        pytest.param({"prune": None}, False, id="neither_pruned_nor_grown"),
        pytest.param({"prune": "layer"}, True, id="pruned"),
        pytest.param({"prune": "network"}, True, id="pruned_by_the_network"),
        pytest.param({"prune": None, "grow": RandomRegrow()}, True, id="grown_only"),
        pytest.param({"prune": None, "where": START}, True, id="started_sparse"),
    ],
)
def test_a_dense_layer_has_a_mask_only_when_its_connections_can_differ(
    declared: dict[str, Any], masked: bool
) -> None:
    static, state = toy.network(DENSE, **declared).build(KEY)

    dead = toy.mask_of(static, state, "middle")

    assert (dead is not None) == masked
    if dead is not None:
        np.testing.assert_array_equal(~dead, declared.get("where", True))


REWIRING: dict[str, dict[str, Any]] = {
    "pruned": {},
    "pruned_and_regrown": {"grow": RandomRegrow()},
    "started_sparse_and_rewired": {"grow": RandomRegrow(), "where": START},
}


@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize("around", [None, DENSE], ids=["beside_rows", "all_dense"])
@pytest.mark.parametrize("declared", REWIRING.values(), ids=REWIRING.keys())
def test_a_masked_layer_is_pruned_grown_and_trained_as_the_same_layer_on_rows(
    declared: dict[str, Any], around: px.Hint | None, batch: int | None
) -> None:
    on_rows = toy.Trained(toy.network(None, **declared), batch)
    masked = toy.Trained(toy.network(DENSE, around, **declared), batch)

    np.testing.assert_allclose(masked.losses, on_rows.losses, rtol=1e-4, atol=1e-6)
    assert masked.grown == on_rows.grown
    for mine, theirs in zip(masked.middle, on_rows.middle, strict=True):
        live = mine["live"]
        np.testing.assert_array_equal(live, theirs["live"])
        np.testing.assert_array_equal(mine["crossed"][live], theirs["crossed"][live])
        np.testing.assert_allclose(
            mine["weight"][live], theirs["weight"][live], rtol=1e-4, atol=1e-6
        )

    # The run did what its name says, so the comparison above compared something.
    started = int(np.sum(declared.get("where", np.ones_like(START))))
    counts = [int(step["live"].sum()) for step in masked.middle]
    assert max(counts) <= started  # it never holds more than it started with
    if "grow" in declared:
        # It grows only into what pruning freed, so growth shows both happened.
        assert sum(masked.grown) > 0
    else:
        assert counts == sorted(counts, reverse=True) and counts[-1] < started
    if "where" in declared:
        # It grew pairs it did not start with.
        assert any((step["live"] & ~START).any() for step in masked.middle)


def test_the_forward_pass_reads_a_dead_weight_as_zero() -> None:
    net = toy.network(DENSE, prune=None, where=START)
    static, state = net.build(KEY)

    result = px.make_step(net, static, outputs=True)(
        state, px.StepInputs(inputs=toy.X, targets=toy.TARGET)
    )

    w2 = np.where(START, toy.W2, 0.0)
    expected = toy.W3 @ np.tanh(w2 @ np.tanh(toy.W1 @ np.asarray(toy.X)))
    np.testing.assert_allclose(result.outputs, expected, rtol=1e-4, atol=1e-5)


def test_a_pruned_weight_holds_its_value_and_is_not_stepped() -> None:
    # The mask is applied where a weight is read, so pruning does not pay to zero it.
    masked = toy.Trained(toy.network(DENSE))

    held = 0
    for before, after in zip(masked.middle, masked.middle[1:], strict=False):
        dead = ~before["live"]
        np.testing.assert_array_equal(after["weight"][dead], before["weight"][dead])
        np.testing.assert_array_equal(after["crossed"][dead], before["crossed"][dead])
        held += int((before["weight"][dead] != 0.0).sum())

    assert held > 0


def test_a_regrown_weight_starts_as_its_rule_says_and_is_then_trained() -> None:
    rewired = toy.Trained(toy.network(DENSE, grow=RandomRegrow()))

    trained = 0
    steps = rewired.middle
    for before, after, later in zip(steps, steps[1:], steps[2:], strict=False):
        regrown = ~before["live"] & after["live"]
        # `init` writes a weight of 0 and every other field starts at its default:
        # the value the weight held while it was dead is gone.
        np.testing.assert_array_equal(after["weight"][regrown], 0.0)
        assert not after["crossed"][regrown].any()
        trained += int((later["weight"][regrown & later["live"]] != 0.0).sum())

    assert trained > 0


def test_a_rule_that_does_not_dedupe_still_gives_one_connection_for_a_pair() -> None:
    # A pair has one place in a tensor product, and only a dead place is grown. On
    # rows the same rule has to set `dedupe_live`, or a pair is connected twice.
    class Careless(RandomRegrow):
        dedupe_live = False
        dedupe_step = False

    careless = toy.Trained(toy.network(DENSE, grow=Careless()))
    careful = toy.Trained(toy.network(DENSE, grow=RandomRegrow()))

    for mine, theirs in zip(careless.middle, careful.middle, strict=True):
        np.testing.assert_array_equal(mine["live"], theirs["live"])


# --------------------------------------------------------------------------- #
# What is refused, and what the user is told
# --------------------------------------------------------------------------- #
def shared_and_sparse() -> None:
    """A tensor product with one weight for each source, given a mask."""

    class Shared(pxl.Module):
        def setup(self) -> None:
            self.units = pxl.CreateUnits()
            self.weight = pxl.CreateConnections(hint=DENSE)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            y = self.units(shape=(3,))
            self.weight(x[None, :], y[:, None], where=START, weight_shape=(1, 4))
            return y

    attributes = {
        "topology": Shared(),
        "input_shape": (4,),
        "forward": px.policies.Forward(conn=toy.WeightedSum(), unit=toy.Sum()),
    }
    type("Net", (px.Network,), attributes).build(KEY)


REFUSED: list[tuple[str, Callable[[], Any], type[Exception], str]] = [
    (
        "a_mask_of_integers",
        lambda: pairs_of(START.astype(np.int64)),
        BuildError,
        "an array of booleans; got an array of int",
    ),
    (
        "a_mask_of_another_shape",
        lambda: pairs_of(np.ones((2, 2), bool)),
        ShapeError,
        "does not broadcast",
    ),
    (
        "sparse_with_neither_argument",
        lambda: px.layers.sparse(),
        BuildError,
        "one of `fan_in` and `density`",
    ),
    (
        "sparse_with_both_arguments",
        lambda: px.layers.sparse(fan_in=2, density=0.5),
        BuildError,
        "one of `fan_in` and",
    ),
    (
        "a_fan_in_of_zero",
        lambda: px.layers.sparse(fan_in=0),
        BuildError,
        "`fan_in` of at least 1",
    ),
    (
        "a_density_above_one",
        lambda: px.layers.sparse(density=1.5),
        BuildError,
        "`density` above 0 and at most 1",
    ),
    (
        "a_fan_in_above_the_sources",
        lambda: pairs_of(px.layers.sparse(fan_in=5)),
        BuildError,
        "fan_in=5.*4 sources",
    ),
    (
        "pairs_of_unequal_length",
        lambda: px.layers.pairs(src=np.array([0, 1]), dst=np.array([0])),
        BuildError,
        "as many sources as destinations",
    ),
    (
        "a_pair_from_a_source_that_is_not_there",
        lambda: pairs_of(px.layers.pairs(src=np.array([7]), dst=np.array([0]))),
        BuildError,
        "source 7.*4 sources",
    ),
    (
        "a_mask_on_a_tensor_product_that_shares_its_weights",
        shared_and_sparse,
        BuildError,
        "cannot leave pairs out",
    ),
    (
        "growth_by_score_in_a_tensor_product",
        lambda: toy.network(DENSE, grow=policies.Scores()).build(KEY),
        BuildError,
        r"middle\.weight is hinted .*scores",
    ),
]


@pytest.mark.parametrize(
    ("declare", "error", "message"),
    [pytest.param(*row[1:], id=row[0]) for row in REFUSED],
)
def test_a_declaration_that_cannot_be_built_is_refused_with_its_reason(
    declare: Callable[[], Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        declare()
