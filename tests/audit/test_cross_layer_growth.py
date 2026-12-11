"""Connections grown between layers that are not next to each other.

A `CreateConnections` layer that is given a growth rule and a capacity may connect
any units of its two handles, whatever layers made them. It may start with no
connection at all: its slots are then kept with the connections that leave its
sources.

    x (4) -> first (3) -> head (2)
    x ------- cross ------> head        grown, none to start with
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError

from . import nets
from .nets import LR, T2, W23, W34, X4
from .policies import Positive

DENSE = px.Hint(format=px.Format.DENSE)
ALL_PAIRS = [(src, dst) for src in range(4) for dst in range(7, 9)]


class EveryPair:
    """Proposes each pair of the layer once, the first pairs first."""

    proposer = "per_layer"
    on_overflow = "drop"
    dedupe_live = True
    proposals_per_proposer = 8

    def propose(self, u: Any, layer: px.LayerView, j: Any, g: None, rng: Any) -> Any:
        return px.policies.Proposal(
            src=layer.source(j // layer.num_destinations),
            dst=layer.destination(j % layer.num_destinations),
            score=-j.astype(jnp.float32),
        )

    def init(self, u: Any, src: Any, dst: Any, g: None) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.5))


def crossed(
    capacity: Any = 8,
    *,
    hint: px.Hint | None = None,
    start: int = 0,
    **network: Any,
) -> type[px.Network[Any]]:
    """x -> first -> head, and `cross` from x to head with `start` connections.

    `capacity` is how many slots `cross` is given, and `hint` is the two dense
    layers'.
    """

    class Crossed(pxl.Module):
        def setup(self) -> None:
            self.first = nets.dense(W34, hint=hint)
            self.head = nets.dense(W23, hint=hint)
            self.cross = pxl.CreateConnections(
                capacity=capacity, grow=EveryPair(), init=px.init.zeros()
            )

        def __call__(self, x: pxl.Units) -> pxl.Units:
            out = self.head(self.first(x))
            some = np.zeros((4, 2), bool)
            some.reshape(-1)[:start] = True
            self.cross(x[:, None], out[None, :], where=some)
            return out

    return nets.network(Crossed(), (4,), **network)


FORMATS = pytest.mark.parametrize("hint", [None, DENSE], ids=["rows", "dense"])


@FORMATS
def test_a_growing_layer_may_start_with_no_connections(hint: px.Hint | None) -> None:
    run = nets.Run(crossed(hint=hint))

    assert run.pairs("cross") == []

    run.step(X4)

    # Growth is the last thing a step does: the first step ran without `cross`.
    np.testing.assert_allclose(run.outputs, W23 @ W34 @ X4, rtol=1e-5)
    assert run.grown == [8] and not any(run.overflowed)
    assert run.pairs("cross") == ALL_PAIRS


@FORMATS
def test_what_it_grows_carries_values_from_the_next_step(hint: px.Hint | None) -> None:
    run = nets.Run(crossed(hint=hint)).step(X4, times=2)

    np.testing.assert_allclose(run.outputs, W23 @ W34 @ X4 + 0.5 * X4.sum(), rtol=1e-5)
    assert run.grown == [8, 0]


@FORMATS
def test_what_it_grows_is_trained_as_any_other_connection(hint: px.Hint | None) -> None:
    run = nets.Run(crossed(hint=hint, learns=True))
    run.step(X4, T2, times=2)  # grown at the end of the first, used in the second

    weights = run.conns("cross").reshape(4, 2)

    # The second step ran with what the first trained and grew.
    # Read from a run stored as rows: a dense layer has no rows to read.
    first = nets.Run(crossed(learns=True)).step(X4, T2)
    # A layer's connections are read source by source.
    w34 = first.conns("first").reshape(4, 3).T
    w23 = first.conns("head").reshape(3, 2).T
    error = w23 @ w34 @ X4 + 0.5 * X4.sum() - T2
    np.testing.assert_allclose(weights, 0.5 - LR * np.outer(X4, error), rtol=1e-4)


def test_it_grows_no_more_than_its_capacity() -> None:
    run = nets.Run(crossed(capacity=5)).step(X4, times=2)

    assert run.grown == [5, 0] and not any(run.overflowed)
    assert run.pairs("cross") == ALL_PAIRS[:5]


def test_starting_empty_is_as_starting_with_some_once_they_are_grown() -> None:
    empty = nets.Run(crossed()).step(X4, times=3)
    some = nets.Run(crossed(start=3)).step(X4, times=3)

    assert empty.pairs("cross") == some.pairs("cross") == ALL_PAIRS
    # The three it started with have the initializer's zeros, not the rule's 0.5.
    assert sorted(some.conns("cross")) == [0.0] * 3 + [0.5] * 5


def test_under_pipeline_propagation_it_may_start_empty_too() -> None:
    net = crossed(config=px.Config(propagation=px.Propagation.PIPELINE))
    run = nets.Run(net).step(X4)

    assert run.grown == [8] and run.pairs("cross") == ALL_PAIRS


def test_with_no_capacity_given_it_has_no_slots_and_is_refused() -> None:
    with pytest.raises(BuildError) as refused:
        crossed(capacity=px.Capacity.INITIAL).build(nets.KEY)

    assert "cross grows connections (EveryPair) and starts with none" in str(
        refused.value
    )
    assert "capacity=" in str(refused.value)


# --------------------------------------------------------------------------- #
# A pool: connections between the units of several layers
#
#     x (4) -> first (3) -> head (2)
#     pool: from x or first, to first or head
# --------------------------------------------------------------------------- #
X_IDS, FIRST_IDS, HEAD_IDS = range(4), range(4, 7), range(7, 9)
# Every pair that leads from a unit to one computed after it.
DEEPER = sorted(
    [(s, d) for s in X_IDS for d in (*FIRST_IDS, *HEAD_IDS)]
    + [(s, d) for s in FIRST_IDS for d in HEAD_IDS]
)


class EveryPoolPair(EveryPair):
    """Each of the pool's 7 sources with each of its 5 destinations."""

    proposals_per_proposer = 35


class AtRandom(EveryPair):
    """Pairs the pool may hold, drawn at random."""

    proposals_per_proposer = 64
    dedupe_step = True

    def propose(self, u: Any, layer: px.LayerView, j: Any, g: None, rng: Any) -> Any:
        src, dst = layer.random_pair(rng)
        return px.policies.Proposal(src=src, dst=dst, score=rng.uniform())


def pooled(
    capacity: Any = 35,
    rule: Any = None,
    *,
    hint: px.Hint | None = None,
    ends: Any = None,
    prune: Any = None,
    **network: Any,
) -> type[px.Network[Any]]:
    """x -> first -> head, with a pool from x or first to first or head.

    `ends(x, h, out)` gives the pool's sources and destinations if they are others.
    """
    rule = EveryPoolPair() if rule is None else rule
    pruned = {} if prune is None else {"prune": prune}

    class Pooled(pxl.Module):
        def setup(self) -> None:
            self.first = nets.dense(W34, hint=hint)
            self.head = nets.dense(W23, hint=hint)
            self.pool = pxl.Pool(capacity=capacity, grow=rule, **pruned)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            h = self.first(x)
            out = self.head(h)
            if ends is None:
                self.pool(sources=[x, h], destinations=[h, out])
            else:
                self.pool(*ends(x, h, out))
            return out

    return nets.network(Pooled(), (4,), **network)


@FORMATS
def test_a_pool_starts_empty_and_grows_between_any_of_its_units(
    hint: px.Hint | None,
) -> None:
    run = nets.Run(pooled(hint=hint))
    assert run.pairs("pool") == []

    run.step(X4)

    # Every pair that leads to a unit computed later, and no other: a connection
    # from one unit of `first` to another would have no order to be computed in.
    assert sorted(run.pairs("pool")) == DEEPER
    assert run.grown == [len(DEEPER)] and not any(run.overflowed)


@FORMATS
def test_what_a_pool_grows_carries_values_at_every_level(
    hint: px.Hint | None,
) -> None:
    run = nets.Run(pooled(hint=hint)).step(X4, times=2)

    h = W34 @ X4 + 0.5 * X4.sum()
    out = W23 @ h + 0.5 * X4.sum() + 0.5 * h.sum()
    np.testing.assert_allclose(run.outputs, out, rtol=1e-5)


def test_a_pools_slots_are_divided_between_the_levels_of_its_sources() -> None:
    # 4 of its 7 sources are inputs and 3 are units of `first`: 8 slots and 6.
    run = nets.Run(pooled(capacity=14)).step(X4, times=2)

    pairs = run.pairs("pool")
    assert sum(src in X_IDS for src, _ in pairs) == 8
    assert sum(src in FIRST_IDS for src, _ in pairs) == 6
    # What does not fit on its source's level is dropped, with room elsewhere or not.
    assert run.grown == [14, 0] and not any(run.overflowed)


def test_a_pool_whose_slots_were_pruned_is_refilled() -> None:
    run = nets.Run(pooled(prune=Positive())).step(X4, times=3)

    # Every connection starts at 0.5, is pruned in the next step, and is grown again.
    assert run.grown == [len(DEEPER)] * 3
    assert sorted(run.pairs("pool")) == DEEPER


def test_random_pair_draws_only_pairs_the_pool_may_hold() -> None:
    run = nets.Run(pooled(rule=AtRandom())).step(X4, times=6)

    pairs = run.pairs("pool")
    assert set(pairs) <= set(DEEPER) and len(set(pairs)) == len(pairs)
    # No draw was wasted on a pair that is refused: 64 a step soon find all 26.
    assert sorted(pairs) == DEEPER


def test_a_pool_takes_one_handle_as_well_as_several() -> None:
    run = nets.Run(pooled(ends=lambda x, h, out: (x, out), capacity=8)).step(X4)

    assert sorted(run.pairs("pool")) == [(s, d) for s in X_IDS for d in HEAD_IDS]


def test_under_pipeline_propagation_a_pool_may_connect_in_any_direction() -> None:
    net = pooled(config=px.Config(propagation=px.Propagation.PIPELINE))
    run = nets.Run(net).step(X4)

    # All 35 but the three from a unit to itself.
    assert len(run.pairs("pool")) == 32
    assert (4, 5) in run.pairs("pool") and (4, 4) not in run.pairs("pool")


# A value of the wrong kind is refused by the annotation first under the test
# suite's runtime type checking.
POOL_REFUSED: list[tuple[str, Any, Any, str]] = [
    (
        "no_pair_that_leads_deeper",
        lambda: pooled(ends=lambda x, h, out: (out, [x, h])).build(nets.KEY),
        BuildError,
        r"pool .*no source of it is computed before any of its destinations",
    ),
    (
        "a_capacity_that_is_not_a_number_of_slots",
        lambda: pooled(capacity=0).build(nets.KEY),
        BuildError,
        r"Pool\(capacity=\.\.\.\) is the number of slots",
    ),
    (
        "no_growth_rule",
        lambda: pxl.Pool(capacity=4, grow=None),
        (BuildError, TypeCheckError),
        r"grow",
    ),
    (
        "something_that_is_not_a_handle",
        lambda: pooled(ends=lambda x, h, out: (x, [out, 3])).build(nets.KEY),
        (TypeError, TypeCheckError),
        r"Pool",
    ),
    (
        "no_destination",
        lambda: pooled(ends=lambda x, h, out: (x, [])).build(nets.KEY),
        BuildError,
        r"pool was given no destinations",
    ),
]


@pytest.mark.parametrize(
    ("build", "error", "message"),
    [pytest.param(*case[1:], id=case[0]) for case in POOL_REFUSED],
)
def test_a_pool_that_cannot_be_built_is_refused(
    build: Any, error: Any, message: str
) -> None:
    with pytest.raises(error, match=message):
        build()
