"""Domain: pruning and growing the connections of a layer stored as rows.

A prune policy's predicate removes the connections it selects, after the update of
its step. A layer given `grow=` grows connections with the rule it is given. The rule
every test here comes back to: a layer's growth is the layer's own. It joins the
layer's sources to the layer's destinations, fills the slots the layer has free,
drops what does not fit, and what it grows is the layer's to update and to prune.

Two networks are used:

- five inputs -> first (4) -> middle (3) -> head (2), all linear, with the weights of
  `toy.py` (`growing`, below). Units are numbered in that order, so `middle` joins
  units 5 to 8 to units 9 to 11: twelve pairs;
- the toy of `toy.py`, for DeepR on the middle layer beside two other layers.

What is not built yet is specified in `not_built/test_rewiring.py`.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError

from . import nets, read, toy
from .nets import DENSE, KEY
from .policies import Marks, Negative, RandomRegrow, Scores, Sum, WeightedSum

f32 = np.float32
MARK = px.ConnField[np.float32]("mark", default=3.0)

# `middle`: every pair of its two ends, and the pairs whose weight starts negative.
ALL_PAIRS = [(s, d) for s in range(5, 9) for d in range(9, 12)]
NEGATIVE = sorted((5 + s, 9 + d) for d, s in zip(*np.nonzero(toy.W2 < 0), strict=True))
# The unit of `first` that is most active on `toy.X`; the layers are linear.
LOUDEST = 5 + int(np.abs(toy.W1 @ np.asarray(toy.X)).argmax())


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #
class EveryPair:
    """Proposes each pair of the layer once, the first pairs first: (5, 9), (5, 10)...

    Proposal `j` has the score `-j`. With `dedupe_live` the proposals that survive
    are the pairs the layer does not have.
    """

    proposer = "per_layer"
    on_overflow = "drop"
    dedupe_live = True
    proposals_per_proposer = 12
    weight = 0.5

    def propose(self, u: Any, layer: px.LayerView, j: Any, g: None, rng: Any) -> Any:
        return px.policies.Proposal(
            src=layer.source(j // layer.num_destinations),
            dst=layer.destination(j % layer.num_destinations),
            score=-j.astype(jnp.float32),
        )

    def init(self, u: Any, src: Any, dst: Any, g: None) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, self.weight))


class FirstTwo(EveryPair):
    """`EveryPair`, with every proposal after the first two scored minus infinity."""

    dedupe_live = False

    def propose(self, u: Any, layer: px.LayerView, j: Any, g: None, rng: Any) -> Any:
        pair = EveryPair.propose(self, u, layer, j, g, rng)
        return pair._replace(score=jnp.where(j < 2, 1.0, -jnp.inf).astype(f32))


class Elsewhere(EveryPair):
    """Proposes four pairs that are not the layer's."""

    dedupe_live = False
    proposals_per_proposer = 4

    def propose(self, u: Any, layer: px.LayerView, j: Any, g: None, rng: Any) -> Any:
        # A unit of `first` as a destination, an input as a source, a unit that
        # does not exist, and a unit to itself.
        src = jnp.asarray([5, 0, 99, 9], jnp.int32)[j]
        dst = jnp.asarray([6, 9, 9, 9], jnp.int32)[j]
        return px.policies.Proposal(src, dst, jnp.float32(1.0))


class AtRandom:
    """Proposes random pairs of the layer, whether the layer has them or not."""

    proposer = "per_layer"
    on_overflow = "drop"
    proposals_per_proposer = 6

    def propose(self, u: Any, layer: px.LayerView, j: Any, g: None, rng: Any) -> Any:
        return px.policies.Proposal(
            layer.random_source(rng), layer.random_destination(rng), rng.uniform()
        )

    def init(self, u: Any, src: Any, dst: Any, g: None) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.5))


class HighIds:
    """Scores every pair by its ids: the highest source first, then the destination.

    A rule that scores is not asked for proposals: every pair of the layer's two
    ends is scored.
    """

    on_overflow = "drop"
    selection = "top_k"
    max_new_per_step: int | None = 2
    dedupe_live = True

    def score(self, u: Any, src: Any, dst: Any, g: None) -> Any:
        return (10 * src + dst).astype(jnp.float32)

    def init(self, u: Any, src: Any, dst: Any, g: None) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.5))


class OnlyFromUnit6(HighIds):
    selection = "all"
    max_new_per_step = None
    dedupe_live = False

    def score(self, u: Any, src: Any, dst: Any, g: None) -> Any:
        return jnp.where(src == 6, 1.0, -jnp.inf).astype(f32)


class MostActiveSource(HighIds):
    dedupe_live = False
    max_new_per_step = 3

    def score(self, u: Any, src: Any, dst: Any, g: None) -> Any:
        return jnp.abs(u[px.ACTIVATION, src])


def variant(base: type, **attributes: Any) -> Any:
    """A rule of class `base` with some of its attributes replaced."""
    return type(base.__name__, (base,), attributes)()


# --------------------------------------------------------------------------- #
# The linear network, and reading it
# --------------------------------------------------------------------------- #
def growing(
    first: dict[str, Any] | None = None,
    *,
    grow: Any = None,
    network: dict[str, Any] | None = None,
    **middle: Any,
) -> type[px.Network[None]]:
    """Inputs -> first (4) -> middle (3) -> head (2); linear, with nothing trained.

    Args:
        first: Keywords of the first layer.
        grow: The middle layer's growth rule, or None.
        network: Other attributes of the network (its `config`).
        **middle: Other keywords of the middle layer (`prune=`, `capacity=`, ...).

    Returns:
        The network class.
    """
    if grow is not None:
        middle["grow"] = px.policies.Grow(conn=grow)

    return nets.network(
        toy.three_layers(first, middle),
        (toy.N_IN,),
        extra_conn_fields=(MARK,),
        **(network or {}),
    )


PRUNE = px.policies.Prune(conn=Negative())


def refilling(rule: Any = None, **middle: Any) -> type[px.Network[None]]:
    """`middle` prunes its negative weights and grows by `rule`: every absent pair."""
    return growing(prune=PRUNE, grow=EveryPair() if rule is None else rule, **middle)


def twice(found: list[tuple[int, int]]) -> set[tuple[int, int]]:
    """The pairs that are connected twice."""
    return {pair for pair, count in Counter(found).items() if count == 2}


class Stepped(nets.Run):
    """A built network that is stepped on `toy.X`."""

    def __init__(self, net: type[px.Network[None]], batch: int | None = None) -> None:
        super().__init__(net, batch=batch)

    def step(self, times: int = 1) -> Stepped:
        super().step(toy.X, times=times)
        # What does not fit is dropped: a layer's growth never asks for room.
        assert not any(self.overflowed)
        return self


# --------------------------------------------------------------------------- #
# A layer's growth: what a step does
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("a_step", [None, 1], ids=["all_at_once", "one_a_step"])
def test_a_layer_refills_the_slots_its_pruning_freed(a_step: int | None) -> None:
    net = refilling(variant(EveryPair, max_new_per_step=a_step))
    stepped = Stepped(net)
    short = len(NEGATIVE)
    assert 2 <= short < 12  # the case is not vacuous

    counts = [len(stepped.step().pairs("middle")) for _ in range(short + 2)]

    # The first step prunes the negative weights. Each step grows as many of the
    # absent pairs as its rule allows, and none once the layer is whole again.
    each = [short if a_step is None else 1] * (short if a_step else 1)
    assert stepped.grown == each + [0] * (short + 2 - len(each))
    assert counts == list(np.minimum(12 - short + np.cumsum(stepped.grown), 12))
    assert stepped.pairs("middle") == ALL_PAIRS  # every pair, and none twice
    weights = stepped.conns("middle")
    assert (weights >= 0).all() and int((weights == 0.5).sum()) == short


def test_a_grown_connection_starts_as_init_says_and_is_then_updated() -> None:
    stepped = Stepped(
        refilling(update=px.policies.Update(conn=Marks((MARK, 9.0))))
    ).step()

    weights, marks = stepped.conns("middle"), stepped.conns("middle", MARK)
    grown = weights == 0.5  # what `init` wrote
    assert grown.any() and not grown.all()
    # A field `init` does not write starts at its default. The update ran before
    # the pruning freed the slot: the 9 it wrote there is not kept.
    np.testing.assert_array_equal(marks[grown], 3.0)
    np.testing.assert_array_equal(marks[~grown], 9.0)

    stepped.step()

    # On the next step the layer's update runs for it, as for the rest of the layer.
    np.testing.assert_array_equal(stepped.conns("middle", MARK), 9.0)
    np.testing.assert_array_equal(stepped.conns("first", MARK), 3.0)


def test_a_layers_growth_joins_its_own_units_and_leaves_the_others_alone() -> None:
    plain = Stepped(growing(prune=PRUNE)).step(3)
    grows = Stepped(growing(prune=PRUNE, grow=AtRandom())).step(3)

    assert sum(grows.grown) > 0
    assert set(grows.pairs("middle")) <= set(ALL_PAIRS)
    for name in ("first", "head"):
        assert grows.pairs(name) == plain.pairs(name)
        np.testing.assert_array_equal(grows.conns(name), plain.conns(name))

    # A proposal that is not from one of the layer's sources to one of its
    # destinations is not grown, though the layer has room for it.
    outside = Stepped(growing(grow=Elsewhere(), capacity=20)).step()
    assert outside.grown == [0] and outside.pairs("middle") == ALL_PAIRS


def test_a_layer_grows_up_to_its_capacity_and_then_drops() -> None:
    # Twelve proposals a step and, with a capacity of 20, eight free slots.
    again = variant(EveryPair, dedupe_live=False)
    stepped = Stepped(growing(grow=again, capacity=20)).step(3)

    # Eight are taken in the order of the scores and four are dropped; no overflow
    # is flagged (`Stepped.step`).
    assert stepped.grown == [8, 0, 0]
    found = stepped.pairs("middle")
    assert len(found) == 20
    # Without `dedupe_live` a pair the layer has is grown again.
    assert found.count((5, 9)) == 2 and found.count((8, 11)) == 1


# Each rule is given to `middle` with room for eight more connections, and stepped
# once. None dedupes, so what a step took is read as the pairs now connected twice.
TAKEN: list[tuple[str, Any, int, set[tuple[int, int]] | None]] = [
    (
        "the_best_scores_under_top_k",
        variant(EveryPair, dedupe_live=False, selection="top_k", max_new_per_step=2),
        2,
        {(5, 9), (5, 10)},
    ),
    (
        "the_scores_at_or_above_a_threshold",
        variant(
            EveryPair,
            dedupe_live=False,
            selection="threshold",
            threshold=lambda self, g: -2.0,
        ),
        3,  # the scores 0, -1 and -2
        None,
    ),
    ("no_proposal_scored_minus_infinity", FirstTwo(), 2, None),
    (
        "the_best_pairs_of_a_rule_that_scores",
        variant(HighIds, dedupe_live=False),
        2,
        {(8, 11), (8, 10)},
    ),
    (
        "no_pair_a_rule_that_scores_gives_minus_infinity",
        OnlyFromUnit6(),
        3,
        {(6, 9), (6, 10), (6, 11)},
    ),
    (
        # A score reads the units as the step left them. Equal scores are taken in
        # the order of the pairs.
        "the_pairs_of_the_most_active_source",
        MostActiveSource(),
        3,
        {(LOUDEST, 9), (LOUDEST, 10), (LOUDEST, 11)},
    ),
]


@pytest.mark.parametrize(
    ("rule", "count", "which"), [pytest.param(*row[1:], id=row[0]) for row in TAKEN]
)
def test_a_step_takes(rule: Any, count: int, which: set[tuple[int, int]]) -> None:
    stepped = Stepped(growing(grow=rule, capacity=20)).step()

    assert stepped.grown == [count]
    if which is not None:  # the source test of the other rows counted only
        assert twice(stepped.pairs("middle")) == which


@pytest.mark.parametrize("selection", ["top_k", "all"])
def test_a_rule_that_scores_and_dedupes_grows_the_best_pairs_the_layer_lacks(
    selection: str,
) -> None:
    number = 2 if selection == "top_k" else None
    rule = variant(HighIds, selection=selection, max_new_per_step=number)
    assert len(NEGATIVE) > 2  # the case is not vacuous

    stepped = Stepped(refilling(rule)).step()

    # The step pruned the negative weights; `HighIds` scores a pair 10 * src + dst.
    best = sorted(NEGATIVE, key=lambda pair: 10 * pair[0] + pair[1], reverse=True)
    grown = best[:number]
    assert stepped.grown == [len(grown)]
    kept = set(ALL_PAIRS) - set(NEGATIVE)
    assert stepped.pairs("middle") == sorted(kept | set(grown))


ONE_A_STEP = variant(EveryPair, dedupe_live=False, max_new_per_step=1)
FIRES: list[tuple[str, Any, dict[str, Any], int | None, list[int]]] = [
    (
        "every_other_step",  # the step counter starts at 0
        variant(ONE_A_STEP.__class__, trigger=("every", 2)),
        {},
        None,
        [1, 0, 1, 0, 1],
    ),
    (
        "on_the_networks_structural_interval",
        ONE_A_STEP,
        {"config": px.Config(structural_interval=3)},
        None,
        [1, 0, 0, 1, 0],
    ),
    (
        "a_rule_that_scores",
        variant(HighIds, dedupe_live=False, trigger=("every", 2)),
        {},
        None,
        [2, 0, 2, 0],
    ),
    (
        "a_rule_that_scores_under_a_batch",
        variant(HighIds, dedupe_live=False, trigger=("every", 2)),
        {},
        2,
        [2, 0, 2, 0],
    ),
]


@pytest.mark.parametrize(
    ("rule", "attributes", "batch", "grown"),
    [pytest.param(*row[1:], id=row[0]) for row in FIRES],
)
def test_a_rule_fires_on_the_steps_of_its_trigger_only(
    rule: Any, attributes: dict[str, Any], batch: int | None, grown: list[int]
) -> None:
    net = growing(grow=rule, capacity=20, network=attributes)

    assert Stepped(net, batch).step(len(grown)).grown == grown


# --------------------------------------------------------------------------- #
# Several layers, the random stream, a batch and a scan
# --------------------------------------------------------------------------- #
def two_growing(rule_first: Any, rule_middle: Any) -> type[px.Network[None]]:
    """`first` (20 pairs, room for 40) and `middle` (12, room for 20) both grow."""
    first = {"grow": px.policies.Grow(conn=rule_first), "capacity": 40}
    return growing(first, grow=rule_middle, capacity=20)


def test_two_layers_with_two_rules_each_fill_their_own_slots() -> None:
    one = variant(EveryPair, dedupe_live=False, max_new_per_step=1)
    three = variant(EveryPair, dedupe_live=False, max_new_per_step=3)

    stepped = Stepped(two_growing(one, three)).step(2)

    assert stepped.grown == [4, 4]
    assert len(stepped.pairs("first")) == 20 + 2
    assert len(stepped.pairs("middle")) == 12 + 6
    assert {s for s, _ in stepped.pairs("first")} <= set(range(5))
    assert {s for s, _ in stepped.pairs("middle")} <= set(range(5, 9))


def test_what_is_drawn_is_the_seeds_and_each_layer_draws_apart() -> None:
    def seeded(seed: int) -> Stepped:
        net = growing(
            grow=AtRandom(), capacity=20, network={"config": px.Config(seed=seed)}
        )
        return Stepped(net).step(3)

    one, two, other = seeded(1), seeded(1), seeded(2)

    assert one.grown == two.grown and sum(one.grown) > 0
    assert one.pairs("middle") == two.pairs("middle")
    assert one.pairs("middle") != other.pairs("middle")

    # One rule given to two layers: each layer's grown pairs, as positions among
    # its own sources and destinations. The same draws would give the same ones.
    shared = variant(AtRandom, proposals_per_proposer=1)
    both = Stepped(two_growing(shared, shared)).step(6)
    in_first = twice([(s, d - 5) for s, d in both.pairs("first")])
    in_middle = twice([(s - 5, d - 9) for s, d in both.pairs("middle")])
    assert in_first and in_middle and in_first != in_middle


@pytest.mark.parametrize("how", ["a_batch", "a_scan"])
def test_growth_is_the_same_under(how: str) -> None:
    net = growing(prune=PRUNE, grow=AtRandom(), capacity=20)
    stepped = Stepped(net).step(4)
    assert sum(stepped.grown) > 0

    if how == "a_batch":
        batched = Stepped(net, batch=3).step(4)
        assert batched.grown == stepped.grown
        state = batched.built
    else:
        driver = net.init(KEY)
        driver.scan(px.StepInputs(inputs=jnp.stack([toy.X] * 4), targets=None))
        state = driver.static, driver.state

    assert read.pairs(net, *state, "middle") == stepped.pairs("middle")
    np.testing.assert_array_equal(
        read.conns(net, *state, "middle"), stepped.conns("middle")
    )


# --------------------------------------------------------------------------- #
# What a rule reads through its view of the layer
# --------------------------------------------------------------------------- #
class Recorded:
    """A sound rule that keeps the view `propose` is given."""

    proposer = "per_layer"
    proposals_per_proposer = 4
    on_overflow = "drop"

    def __init__(self) -> None:
        self.views: list[px.LayerView] = []

    def propose(self, u: Any, layer: px.LayerView, j: Any, g: None, rng: Any) -> Any:
        self.views.append(layer)
        return px.policies.Proposal(
            layer.random_source(rng), layer.random_destination(rng), rng.uniform()
        )

    def init(self, u: Any, src: Any, dst: Any, g: None) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))


def every_other(rule: Any) -> type[px.Network[None]]:
    """Five hidden units, of which `join` reads every other one: units 5, 7 and 9."""

    class EveryOther(pxl.Module):
        def setup(self) -> None:
            self.hidden = pxl.CreateUnits()
            self.feed = pxl.CreateConnections()
            self.out = pxl.CreateUnits()
            self.join = pxl.CreateConnections(grow=rule)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            hidden = self.hidden(shape=(5,))
            self.feed(x[:, None], hidden[None, :])
            out = self.out(shape=(2,))
            self.join(hidden[::2][:, None], out[None, :])
            return out

    return nets.network(EveryOther(), (toy.N_IN,))


@pytest.mark.parametrize(
    ("declare", "sources", "destinations"),
    [
        pytest.param(
            lambda rule: growing(grow=rule), [5, 6, 7, 8], [9, 10, 11], id="a_dense"
        ),
        pytest.param(every_other, [5, 7, 9], [10, 11], id="units_that_are_not_a_run"),
    ],
)
def test_propose_is_given_a_view_of_its_own_layers_two_ends(
    declare: Callable[[Any], Any], sources: list[int], destinations: list[int]
) -> None:
    rule = Recorded()

    # `faults` runs every policy on abstract values, before anything is built.
    assert declare(rule).faults() == []

    (view,) = rule.views
    # The counts are Python ints: a rule may use them in shapes and loops.
    assert (view.num_sources, view.num_destinations) == (
        len(sources),
        len(destinations),
    )
    assert type(view.num_sources) is int and type(view.num_destinations) is int
    # A position gives a unit id, in ascending order: an int32 scalar.
    here = range(len(sources))
    assert [int(view.source(jnp.int32(k))) for k in here] == sources
    there = range(len(destinations))
    assert [int(view.destination(jnp.int32(k))) for k in there] == destinations
    unit = view.source(jnp.int32(1))
    assert unit.dtype == jnp.int32 and unit.shape == ()
    # The view is static, so compiled code closes over it.
    assert int(jax.jit(view.source)(jnp.int32(1))) == sources[1]

    # A random end is one of the layer's units, and every one of them is reached.
    def draw(j: jax.Array) -> tuple[jax.Array, jax.Array]:
        stream = px.rng.Rng.for_site(0, jnp.int32(3), 1, jnp.uint32(5), j)
        return view.random_source(stream), view.random_destination(stream)

    src, dst = jax.vmap(draw)(jnp.arange(256, dtype=jnp.int32))
    assert set(np.asarray(src).tolist()) == set(sources)
    assert set(np.asarray(dst).tolist()) == set(destinations)


# --------------------------------------------------------------------------- #
# DeepR on one layer, beside two others
# --------------------------------------------------------------------------- #
def test_a_deepr_layer_rewires_within_its_own_pairs_while_the_network_learns() -> None:
    # The two layers beside it are run as tensor products; it is on rows.
    net = toy.network(None, DENSE, grow=RandomRegrow())
    static, state = net.build(KEY)
    step = px.make_step(net, static)
    losses, grown, counts = [], [], []

    for _ in range(toy.STEPS):
        result = step(state, px.StepInputs(inputs=toy.X, targets=toy.TARGET))
        state = result.state
        losses.append(float(result.loss))
        grown.append(int(state.grown))
        found = read.pairs(net, static, state, "middle")
        counts.append(len(found))
        # Every connection is one of the layer's own pairs, and none is there twice.
        assert set(found) <= set(ALL_PAIRS) and len(set(found)) == len(found)

    assert sum(grown) > 12  # more was regrown than the layer holds
    assert max(counts) <= 12 and min(counts) < 12  # some steps prune more
    assert losses[-1] < 0.5 * losses[0]


@pytest.mark.parametrize("batch", [None, 2])
def test_a_rewiring_layer_trains_the_same_beside_rows_and_beside_tensor_products(
    batch: int | None,
) -> None:
    on_rows = toy.Trained(toy.network(None, None, grow=RandomRegrow()), batch)
    as_dense = toy.Trained(toy.network(None, DENSE, grow=RandomRegrow()), batch)

    np.testing.assert_allclose(as_dense.losses, on_rows.losses, rtol=1e-4, atol=1e-6)
    assert as_dense.grown == on_rows.grown and sum(as_dense.grown) > 0
    for mine, theirs in zip(as_dense.middle, on_rows.middle, strict=True):
        np.testing.assert_array_equal(mine["live"], theirs["live"])
        np.testing.assert_array_equal(mine["crossed"], theirs["crossed"])
        np.testing.assert_allclose(
            mine["weight"], theirs["weight"], rtol=1e-4, atol=1e-6
        )


# --------------------------------------------------------------------------- #
# What is refused, and what the user is told
# --------------------------------------------------------------------------- #
class Regrow:
    """A layer's rule that proposes: random pairs of the layer's ends."""

    proposer = "per_layer"
    proposals_per_proposer = 4
    on_overflow = "drop"

    def propose(self, u: Any, layer: px.LayerView, j: Any, g: None, rng: Any) -> Any:
        return px.policies.Proposal(
            src=layer.random_source(rng),
            dst=layer.random_destination(rng),
            score=rng.uniform(),
        )

    def init(self, u: Any, src: Any, dst: Any, g: None) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))


def made(base: type, **attributes: Any) -> Any:
    """`Regrow` or `Scores` with attributes set or, given None, left out."""
    body = {**vars(base), **attributes}
    kept = {k: v for k, v in body.items() if v is not None and k != "__dict__"}
    return type(base.__name__, (), kept)()


def given(base: type, **attributes: Any) -> Callable[[], Any]:
    """A function that builds the network whose middle layer has that rule."""
    return lambda: growing(grow=made(base, **attributes)).build(KEY)


def proposing(body: Callable[..., Any]) -> Any:
    """`Regrow` whose `propose` is `body(layer, rng)`."""
    return variant(Regrow, propose=lambda self, u, layer, j, g, rng: body(layer, rng))


def a_rule_that_proposes_for_a_layer_given_to_the_network() -> None:
    class Net(px.Network):
        input_shape = (toy.N_IN,)
        forward = px.policies.Forward(conn=WeightedSum(), unit=Sum())
        grow = px.policies.Grow(conn=Regrow())


def sources_on_two_levels() -> None:
    """`head` grows, and reads four units: two fed by the input and two by nothing."""

    class Split(pxl.Module):
        def setup(self) -> None:
            self.hidden = pxl.CreateUnits()
            self.feed = pxl.CreateConnections()
            self.out = pxl.CreateUnits()
            self.head = pxl.CreateConnections(grow=Regrow())

        def __call__(self, x: pxl.Units) -> pxl.Units:
            hidden = self.hidden(shape=(4,))
            self.feed(x[:, None], hidden[None, :2])
            out = self.out(shape=(2,))
            self.head(hidden[:, None], out[None, :])
            return out

    nets.network(Split(), (toy.N_IN,)).build(KEY)


CANNOT_RUN = r"(?s)Net has a growth rule on a layer that a layer cannot run\..*"
REFUSED: list[tuple[str, Callable[[], Any], type[Exception], str]] = [
    (
        "a_rule_with_no_proposer",
        given(Regrow, proposer=None),
        BuildError,
        CANNOT_RUN + r"middle\.weight  \(connections\).*Regrow\s+proposer is "
        r"'per_unit'.*set `proposer = \"per_layer\"`.*px\.LayerView",
    ),
    (
        "a_rule_that_proposes_for_the_whole_network",
        given(Regrow, proposer="global"),
        BuildError,
        r"Regrow\s+proposer is 'global'",
    ),
    (
        "a_propose_that_does_not_take_the_layer",
        given(Regrow, propose=lambda self, u, j, g, rng: None),
        BuildError,
        r"(?s)propose takes 4 arguments after self.*"
        r"propose\(self, u, layer, j, g, rng\)",
    ),
    (
        "a_rule_that_does_not_say_what_overflows",
        given(Regrow, on_overflow=None),
        BuildError,
        r"(?s)Regrow\s+on_overflow is 'flag'.*set `on_overflow = \"drop\"`",
    ),
    (
        "a_rule_that_raises_on_overflow",
        given(Regrow, on_overflow="error"),
        BuildError,
        r"Regrow\s+on_overflow is 'error'",
    ),
    (
        "a_window_by_level",
        given(Regrow, max_level_gap=1),
        BuildError,
        r"(?s)Regrow\s+sets max_level_gap.*takes the place of the window by level"
        r".*Remove the attribute\.",
    ),
    (
        "a_ban_on_self_loops",
        given(Regrow, allow_self_loops=False),
        BuildError,
        r"(?s)Regrow\s+sets allow_self_loops.*takes the place of the window by level",
    ),
    (
        "a_cap_by_level",
        given(Regrow, max_new_per_level=4),
        BuildError,
        r"(?s)Regrow\s+sets max_new_per_level.*`max_new_per_step` caps",
    ),
    (
        "no_proposals",
        given(Regrow, proposals_per_proposer=0),
        BuildError,
        "proposals_per_proposer is 0",
    ),
    (
        "a_selection_that_does_not_exist",
        given(Regrow, selection="best"),
        BuildError,
        "selection is 'best'",
    ),
    (
        "top_k_without_a_number",
        given(Regrow, selection="top_k"),
        BuildError,
        'selection is "top_k" with no max_new_per_step',
    ),
    (
        "a_threshold_without_its_method",
        given(Regrow, selection="threshold"),
        BuildError,
        r"with no threshold\(g\) method",
    ),
    (
        "at_most_no_connection_a_step",
        given(Regrow, max_new_per_step=0),
        BuildError,
        "max_new_per_step is 0",
    ),
    (
        "a_trigger_every_zero_steps",
        given(Regrow, trigger=("every", 0)),
        BuildError,
        r"trigger is \('every', 0\)",
    ),
    (
        "a_trigger_without_its_method",
        given(Regrow, trigger="when"),
        BuildError,
        r"trigger is 'when' with no when\(g\) method",
    ),
    (
        "a_dedupe_that_is_not_a_bool",
        given(Regrow, dedupe_live=1),
        BuildError,
        "dedupe_live is 1, not a bool",
    ),
    (
        "a_scoring_rule_that_does_not_say_what_overflows",
        given(Scores, on_overflow=None),
        BuildError,
        CANNOT_RUN + r"Scores\s+on_overflow is 'flag'.*`on_overflow = \"drop\"`",
    ),
    (
        "a_scoring_rule_with_no_number_to_take",
        given(Scores, max_new_per_step=None),
        BuildError,
        r"(?s)Scores\s+selection is \"top_k\" with no max_new_per_step"
        r".*not one the attribute takes",
    ),
    (
        "a_scoring_rule_with_a_shortlist",
        given(Scores, candidates="shortlist"),
        BuildError,
        r"(?s)Scores\s+candidates is 'shortlist'.*A shortlist is for",
    ),
    (
        "a_scoring_rule_with_a_shortlist_size",
        given(Scores, shortlist_size=4),
        BuildError,
        r"(?s)Scores\s+sets shortlist_size.*A shortlist is for",
    ),
    (
        "a_scoring_rule_with_an_importance",
        given(Scores, importance=lambda self, u, i, g: 1.0),
        BuildError,
        r"(?s)Scores\s+sets importance.*shortlist",
    ),
    (
        "a_scoring_rule_with_a_window_by_level",
        given(Scores, max_level_gap=3),
        BuildError,
        r"(?s)Scores\s+sets max_level_gap.*window by level",
    ),
    (
        "a_rule_that_proposes_for_a_layer_given_to_the_network",
        a_rule_that_proposes_for_a_layer_given_to_the_network,
        TypeError,
        r"(?s)Net\.grow\.conn\.proposer is \"per_layer\".*Give the rule to that layer",
    ),
    (
        "a_growing_layer_with_sources_on_two_levels",
        sources_on_two_levels,
        BuildError,
        r"(?s)head grows connections \(Regrow\).*its sources are on 2 levels "
        r"\(0, 1\).*Give each level's sources a layer of its own",
    ),
    (
        "a_propose_with_a_fault",
        lambda: growing(grow=proposing(lambda layer, rng: None)).build(KEY),
        BuildError,
        "Net has 1 fault in its policies",
    ),
]


@pytest.mark.parametrize(
    ("declare", "error", "message"),
    [pytest.param(*row[1:], id=row[0]) for row in REFUSED],
)
def test_a_growth_rule_a_layer_cannot_run_is_refused_with_its_reason(
    declare: Callable[[], Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        declare()


def test_a_refusal_lists_every_problem_of_every_layer_once() -> None:
    bad = made(Regrow, on_overflow="flag", max_level_gap=2, direction="deeper")
    net = growing(
        {"grow": px.policies.Grow(conn=bad)}, grow=made(Regrow, on_overflow=None)
    )

    with pytest.raises(BuildError) as refused:
        net.build(KEY)

    message = str(refused.value)
    assert message.count("first.weight  (connections)") == 1
    assert message.count("middle.weight  (connections)") == 1
    assert message.count("on_overflow is 'flag'") == 2
    # What to do is said once for each kind of problem, not once for each layer.
    assert message.count('set `on_overflow = "drop"`') == 1
    assert message.count("Remove the attribute.") == 1


FAULTY: list[tuple[str, Callable[..., Any], list[tuple[str, str]]]] = [
    (
        "raises",
        lambda layer, rng: layer.sources,  # a view has no such attribute
        [("trace", "AttributeError")],
    ),
    (
        "returns_no_proposal",
        lambda layer, rng: (layer.random_source(rng), layer.random_destination(rng)),
        [
            (
                "proposal",
                r"(?s)returns  tuple.*px\.policies\.Proposal\(src=, dst=, score=\)",
            )
        ],
    ),
    (
        "proposes_what_is_not_two_units_and_a_float",
        lambda layer, rng: px.policies.Proposal(
            src=rng.uniform(), dst=jnp.zeros(2, jnp.int32), score=jnp.int32(1)
        ),
        [
            ("proposal", "proposes as `src`  one value of float32"),
            ("proposal", r"proposes as `dst`  an array of shape \(2,\) of int32"),
            ("proposal", "proposes as `score`  one value of int32"),
        ],
    ),
]


@pytest.mark.parametrize(
    ("body", "expected"), [pytest.param(*row[1:], id=row[0]) for row in FAULTY]
)
def test_a_propose_is_a_fault_found_before_anything_is_built_when_it(
    body: Callable[..., Any], expected: list[tuple[str, str]]
) -> None:
    found = growing(grow=proposing(body)).faults()

    assert [fault.kind for fault in found] == [kind for kind, _ in expected]
    for fault, (_, message) in zip(found, expected, strict=True):
        assert (fault.where, fault.policy) == ("middle.weight, grow", "Regrow.propose")
        assert re.search(message, fault.message)
