"""Connection growth inside one layer, run.

Plan `plans/20261126T202354Z-layer-growth.md` (workspace root), stage 3. A layer given a
rule that proposes for the layer grows connections from its own sources to its own
destinations, into the free slots of its own run. What does not fit is dropped.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layer_growth import member, proposer_key
from plastax.layers import Dense, Units
from plastax.phases import build_phases
from plastax.state import UnitRun

KEY = jax.random.key(0)
X = jnp.linspace(-1.0, 1.0, 5)
MARK = px.ConnField[np.float32]("mark", default=3.0)


class WeightedSum:
    combine = px.monoid.sum_

    def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


class Negative:
    """Prunes a connection whose weight is negative."""

    def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] < 0.0


class Marks(px.policies.UpdateConnPolicy):
    """Writes 9 to `mark` on every connection it is run for."""

    def contribution(
        self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any
    ) -> jax.Array:
        return jnp.float32(0.0)

    def step(self, c: Any, cid: Any, g: Any, total: Any) -> px.ConnWrite:
        return px.ConnWrite.of((MARK, 9.0))


class EveryPair:
    """Proposes each pair of the layer once, the first pairs first.

    With `dedupe_live` the proposals that survive are the pairs the layer does not
    have, so a step fills as many free slots as there are absent pairs.
    """

    proposer = "per_layer"
    on_overflow = "drop"
    dedupe_live = True
    proposals_per_proposer = 12
    weight = 0.5

    def propose(self, u: Any, layer: px.LayerView, j: Any, g: Any, rng: Any) -> Any:
        return px.policies.Proposal(
            src=layer.source(j // layer.num_destinations),
            dst=layer.destination(j % layer.num_destinations),
            score=-j.astype(jnp.float32),
        )

    def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, self.weight))


class AtRandom:
    """Proposes random pairs of the layer: the rule the plan writes for DeepR."""

    proposer = "per_layer"
    on_overflow = "drop"
    proposals_per_proposer = 6

    def propose(self, u: Any, layer: px.LayerView, j: Any, g: Any, rng: Any) -> Any:
        return px.policies.Proposal(
            layer.random_source(rng), layer.random_destination(rng), rng.uniform()
        )

    def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.5))


def rule(base: type, **attributes: Any) -> Any:
    return type(base.__name__, (base,), attributes)()


def grow(policy: Any) -> px.policies.Grow[Any]:
    return px.policies.Grow(conn=policy)


PRUNE = px.policies.Prune(conn=Negative())


def three_layers(first: dict[str, Any] | None = None, **middle: Any) -> pxl.Module:
    """Five inputs, then `first` (4 units), `middle` (3) and `head` (2); no biases."""

    class ThreeLayers(pxl.Module):
        def setup(self) -> None:
            self.first = Dense(4, bias=False, **(first or {}))
            self.middle = Dense(3, bias=False, **middle)
            self.head = Dense(2, bias=False)

        def __call__(self, x: Units) -> Units:
            return self.head(self.middle(self.first(x)))

    return ThreeLayers()


def network(topology: pxl.Module, **attributes: Any) -> type[px.Network[None]]:
    fields = {
        "topology": topology,
        "input_shape": (5,),
        "forward": WeightedSum(),
        "extra_conn_fields": (MARK,),
        "config": px.Config(capacity_align=64),
        "batch_reduction": px.policies.MeanFloatFirstRest(),
        **attributes,
    }
    return type("Net", (px.Network,), fields)


class Built:
    """A built network, stepped and read block by block."""

    def __init__(self, net: type[px.Network[None]], batch: int | None = None) -> None:
        self.net = net
        self.static, self.state = net.build(KEY)
        assert self.static.layout is not None
        self.layout = self.static.layout
        self.paths = net.policy_table().conn_paths
        self._step = px.make_step(net, self.static, batch_size=batch)
        self._x = X if batch is None else jnp.stack([X] * batch)
        self.grown: list[int] = []

    def step(self, times: int = 1) -> Built:
        for _ in range(times):
            result = self._step(self.state, px.StepInputs(inputs=self._x, targets=None))
            self.state = result.state
            self.grown.append(int(self.state.grown))
            assert not bool(self.state.overflow)
            assert not bool(self.state.needs_resort)
        return self

    def rows(self, layer: str, column: str = "weight") -> np.ndarray:
        """A column of one layer's live connections, in slot order."""
        (run,) = self.layout.conn_runs[self.paths.index((layer, "weight"))]
        bucket = self.state.conns[run.bucket]
        live = ~np.asarray(bucket["dead"])[run.start : run.stop]
        return np.asarray(bucket[column])[run.start : run.stop][live]

    def pairs(self, layer: str) -> list[tuple[int, int]]:
        ends = zip(self.rows(layer, "from_id"), self.rows(layer, "to_id"), strict=True)
        return sorted((int(s), int(d)) for s, d in ends)

    def columns(self, layer: str) -> dict[str, np.ndarray]:
        """Every column of a layer's run, dead slots included."""
        (run,) = self.layout.conn_runs[self.paths.index((layer, "weight"))]
        bucket = self.state.conns[run.bucket]
        return {k: np.asarray(v)[run.start : run.stop] for k, v in bucket.items()}


# `middle` reads units 5 to 8 and makes 9 to 11: twelve pairs.
ALL_PAIRS = [(s, d) for s in range(5, 9) for d in range(9, 12)]


def refilling(**middle: Any) -> type[px.Network[None]]:
    """`middle` prunes its negative weights and regrows every absent pair."""
    given = {"prune": PRUNE, "grow": grow(EveryPair()), **middle}
    return network(three_layers(**given))


# --------------------------------------------------------------------------- #
# What a step does
# --------------------------------------------------------------------------- #
def test_a_layer_refills_the_slots_its_pruning_freed() -> None:
    built = Built(refilling())
    negative = int((built.rows("middle") < 0).sum())
    assert 0 < negative < 12

    built.step()

    assert built.grown == [negative]
    assert built.pairs("middle") == ALL_PAIRS
    weights = built.rows("middle")
    assert (weights >= 0).all() and int((weights == 0.5).sum()) == negative


def test_the_count_is_kept_while_the_layer_prunes_and_grows_every_step() -> None:
    # What is grown has a negative weight, so it is pruned on the next step and
    # grown again.
    built = Built(refilling(grow=grow(rule(EveryPair, weight=-1.0))))
    start = int((built.rows("middle") < 0).sum())

    for _ in range(4):
        built.step()
        assert len(built.rows("middle")) == 12

    assert built.grown[0] == start and built.grown[1] >= start
    assert built.grown[1:] == [built.grown[1]] * 3


def test_what_is_grown_joins_the_layers_own_units_and_leaves_the_others_alone() -> None:
    plain = Built(network(three_layers(prune=PRUNE))).step(3)
    built = Built(network(three_layers(prune=PRUNE, grow=grow(AtRandom())))).step(3)

    assert sum(built.grown) > 0
    assert set(built.pairs("middle")) <= set(ALL_PAIRS)
    for layer in ("first", "head"):
        mine, theirs = built.columns(layer), plain.columns(layer)
        for name in ("from_id", "to_id", "dead", "weight", "mark"):
            np.testing.assert_array_equal(mine[name], theirs[name])


def test_the_layout_is_the_one_the_network_was_built_with() -> None:
    plain = Built(network(three_layers(prune=PRUNE)))
    built = Built(refilling()).step(3)

    assert built.static.layout == plain.static.layout


def test_with_dedupe_live_no_pair_is_in_the_layer_twice() -> None:
    built = Built(refilling(capacity=20)).step(3)

    pairs = built.pairs("middle")
    assert len(pairs) == len(set(pairs)) == 12


def test_without_dedupe_live_a_pair_may_be_grown_again() -> None:
    always = rule(EveryPair, dedupe_live=False, proposals_per_proposer=1)
    built = Built(network(three_layers(grow=grow(always), capacity=20))).step(2)

    assert built.grown == [1, 1]
    assert built.pairs("middle").count((5, 9)) == 3


def test_a_grown_connection_has_inits_values_and_the_default_of_the_rest() -> None:
    update = px.policies.Update(conn=Marks())
    built = Built(refilling(update=update)).step()

    weights, marks = built.rows("middle"), built.rows("middle", "mark")
    grown = weights == 0.5
    assert grown.any() and not grown.all()
    # The update ran before the pruning freed the slot: its 9 is not kept.
    np.testing.assert_array_equal(marks[grown], 3.0)
    np.testing.assert_array_equal(marks[~grown], 9.0)


def test_a_grown_connection_is_updated_by_its_layer_on_the_next_step() -> None:
    update = px.policies.Update(conn=Marks())
    built = Built(refilling(update=update)).step(2)

    np.testing.assert_array_equal(built.rows("middle", "mark"), 9.0)
    np.testing.assert_array_equal(built.rows("first", "mark"), 3.0)


def test_one_connection_a_step_refills_a_shortfall_over_later_steps() -> None:
    slow = rule(EveryPair, max_new_per_step=1)
    built = Built(refilling(grow=grow(slow)))
    short = int((built.rows("middle") < 0).sum())
    assert short >= 2

    counts = [len(built.step().rows("middle")) for _ in range(short + 2)]

    assert counts == [*range(12 - short + 1, 13), 12, 12]
    assert built.grown == [1] * short + [0, 0]


def test_a_layer_grows_up_to_its_capacity_and_then_drops() -> None:
    twice = rule(EveryPair, dedupe_live=False)
    built = Built(network(three_layers(grow=grow(twice), capacity=20))).step(3)

    # Twelve proposals a step, and eight free slots: eight are taken in the order
    # of the scores, four are dropped, and no overflow is flagged (`Built.step`).
    assert built.grown == [8, 0, 0]
    assert len(built.rows("middle")) == 20
    assert built.pairs("middle").count((5, 9)) == 2
    assert built.pairs("middle").count((8, 11)) == 1


def test_a_proposal_outside_the_layer_is_not_grown() -> None:
    class Elsewhere(EveryPair):
        dedupe_live = False
        proposals_per_proposer = 4

        def propose(self, u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
            # A unit of `first` as a destination, an input as a source, a unit
            # that does not exist, and a unit to itself.
            src = jnp.asarray([5, 0, 99, 9], jnp.int32)[j]
            dst = jnp.asarray([6, 9, 9, 9], jnp.int32)[j]
            return px.policies.Proposal(src, dst, jnp.float32(1.0))

    built = Built(network(three_layers(grow=grow(Elsewhere()), capacity=20))).step()

    assert built.grown == [0] and built.pairs("middle") == ALL_PAIRS


def test_a_score_of_minus_infinity_is_a_veto() -> None:
    class Vetoed(EveryPair):
        dedupe_live = False

        def propose(self, u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
            pair = EveryPair.propose(self, u, layer, j, g, rng)
            score = jnp.where(j < 2, jnp.float32(1.0), jnp.float32(-jnp.inf))
            return pair._replace(score=score)

    built = Built(network(three_layers(grow=grow(Vetoed()), capacity=20))).step()

    assert built.grown == [2]


# --------------------------------------------------------------------------- #
# Selection and triggers
# --------------------------------------------------------------------------- #
def test_top_k_takes_the_best_scores() -> None:
    best = rule(EveryPair, dedupe_live=False, selection="top_k", max_new_per_step=2)
    built = Built(network(three_layers(grow=grow(best), capacity=20))).step()

    # The score falls with j, so the first two pairs are the best.
    assert built.grown == [2]
    assert built.pairs("middle").count((5, 9)) == 2
    assert built.pairs("middle").count((5, 10)) == 2


def test_a_threshold_keeps_the_scores_at_or_above_it() -> None:
    above = rule(
        EveryPair,
        dedupe_live=False,
        selection="threshold",
        threshold=lambda self, g: -2.0,
    )
    built = Built(network(three_layers(grow=grow(above), capacity=20))).step()

    assert built.grown == [3]  # the scores 0, -1 and -2


def test_a_rule_fires_on_the_steps_of_its_trigger_only() -> None:
    every_other = rule(
        EveryPair, dedupe_live=False, max_new_per_step=1, trigger=("every", 2)
    )
    built = Built(network(three_layers(grow=grow(every_other), capacity=20))).step(5)

    assert built.grown == [1, 0, 1, 0, 1]  # the step counter starts at 0


def test_the_networks_structural_interval_gates_a_layers_rule_too() -> None:
    one = rule(EveryPair, dedupe_live=False, max_new_per_step=1)
    net = network(
        three_layers(grow=grow(one), capacity=20),
        config=px.Config(capacity_align=64, structural_interval=3),
    )

    assert Built(net).step(5).grown == [1, 0, 0, 1, 0]


# --------------------------------------------------------------------------- #
# Several layers, and the random stream
# --------------------------------------------------------------------------- #
def two_growing(policy_first: Any, policy_middle: Any) -> type[px.Network[None]]:
    return network(
        three_layers(
            first={"grow": grow(policy_first), "capacity": 40},
            grow=grow(policy_middle),
            capacity=20,
        )
    )


def test_two_layers_with_two_rules_each_fill_their_own_run() -> None:
    one = rule(EveryPair, dedupe_live=False, max_new_per_step=1)
    three = rule(EveryPair, dedupe_live=False, max_new_per_step=3)
    built = Built(two_growing(one, three)).step(2)

    assert built.grown == [4, 4]
    assert len(built.rows("first")) == 20 + 2
    assert len(built.rows("middle")) == 12 + 6
    assert {s for s, _ in built.pairs("first")} <= set(range(5))
    assert {s for s, _ in built.pairs("middle")} <= set(range(5, 9))


def test_one_rule_on_two_layers_draws_for_each_layer_apart() -> None:
    assert proposer_key(("first", "weight")) != proposer_key(("middle", "weight"))
    assert proposer_key(("first", "weight")) == proposer_key(("first", "weight"))

    shared = rule(AtRandom, proposals_per_proposer=1)
    built = Built(two_growing(shared, shared)).step(6)
    # Each layer's grown pairs, as positions among its own sources and
    # destinations: the same draws would give the same positions.
    first = [(s, d - 5) for s, d in built.pairs("first")]
    middle = [(s - 5, d - 9) for s, d in built.pairs("middle")]
    grown_first = [p for p in set(first) if first.count(p) > 1]
    grown_middle = [p for p in set(middle) if middle.count(p) > 1]

    assert grown_first and grown_middle and sorted(grown_first) != sorted(grown_middle)


def test_the_same_seed_grows_the_same_connections() -> None:
    net = network(three_layers(grow=grow(AtRandom()), capacity=20))

    one, two = Built(net).step(3), Built(net).step(3)

    assert one.grown == two.grown and sum(one.grown) > 0
    for name, column in one.columns("middle").items():
        np.testing.assert_array_equal(column, two.columns("middle")[name])


def test_another_seed_grows_other_connections() -> None:
    def grown(seed: int) -> list[tuple[int, int]]:
        net = network(
            three_layers(grow=grow(AtRandom()), capacity=20),
            config=px.Config(capacity_align=64, seed=seed),
        )
        return Built(net).step(3).pairs("middle")

    assert grown(1) != grown(2)


# --------------------------------------------------------------------------- #
# A batch, a scan, and a network with none
# --------------------------------------------------------------------------- #
def test_a_batched_step_grows_what_a_step_of_one_sample_grows() -> None:
    one = Built(refilling()).step(2)
    batched = Built(refilling(), batch=3).step(2)

    assert batched.grown == one.grown
    assert batched.pairs("middle") == one.pairs("middle")
    np.testing.assert_array_equal(batched.rows("middle"), one.rows("middle"))


def test_a_scan_grows_what_the_same_steps_grow() -> None:
    net = network(three_layers(prune=PRUNE, grow=grow(AtRandom()), capacity=20))
    stepped = Built(net).step(4)

    driver = net.init(KEY)
    driver.scan(px.StepInputs(inputs=jnp.stack([X] * 4), targets=None))

    (run,) = stepped.layout.conn_runs[stepped.paths.index(("middle", "weight"))]
    for name, column in stepped.columns("middle").items():
        scanned = np.asarray(driver.state.conns[run.bucket][name])
        np.testing.assert_array_equal(scanned[run.start : run.stop], column)


def test_a_network_no_layer_of_which_grows_has_no_growth_phase() -> None:
    def names(net: type[px.Network[None]]) -> list[str]:
        static, _ = net.build(KEY)
        return [phase.__name__ for phase in build_phases(net, static)]

    plain = names(network(three_layers(prune=PRUNE)))
    grown = names(refilling())

    assert "layer_growth_phase" not in plain
    assert grown == [*plain, "layer_growth_phase"]


# --------------------------------------------------------------------------- #
# Membership
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("population", [UnitRun(4, (2, 3)), (4, 5, 6, 7, 8, 9)])
def test_a_run_and_its_ids_have_the_same_members(population: Any) -> None:
    units = jnp.arange(-2, 14, dtype=jnp.int32)

    inside = np.asarray(member(population, units))

    np.testing.assert_array_equal(inside, (units >= 4) & (units <= 9))


def test_ids_with_gaps_have_only_themselves_as_members() -> None:
    inside = np.asarray(member((2, 7, 9), jnp.arange(12, dtype=jnp.int32)))

    assert np.flatnonzero(inside).tolist() == [2, 7, 9]


# --------------------------------------------------------------------------- #
# A rule that scores: every pair of the layer's two ends
# --------------------------------------------------------------------------- #
class HighIds:
    """Scores a pair by its ids, the highest source first, then the destination."""

    on_overflow = "drop"
    selection = "top_k"
    max_new_per_step = 2
    dedupe_live = True

    def score(self, u: Any, src: Any, dst: Any, g: Any) -> Any:
        return (10 * src + dst).astype(jnp.float32)

    def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.5))


def test_a_scoring_rule_grows_the_best_pairs_the_layer_does_not_have() -> None:
    built = Built(refilling(grow=grow(HighIds())))
    weights = built.rows("middle")
    ends = zip(
        built.rows("middle", "from_id"),
        built.rows("middle", "to_id"),
        weights,
        strict=True,
    )
    absent = [(int(s), int(d)) for s, d, w in ends if w < 0]
    assert len(absent) > 2

    built.step()

    best = sorted(absent, key=lambda pair: 10 * pair[0] + pair[1], reverse=True)[:2]
    assert built.grown == [2]
    assert set(built.pairs("middle")) == (set(ALL_PAIRS) - set(absent)) | set(best)


def test_a_scoring_rule_with_selection_all_fills_every_free_slot() -> None:
    everything = rule(HighIds, selection="all", max_new_per_step=None)
    built = Built(refilling(grow=grow(everything)))
    negative = int((built.rows("middle") < 0).sum())

    built.step()

    assert built.grown == [negative] and built.pairs("middle") == ALL_PAIRS


def test_a_scoring_rule_without_dedupe_live_grows_a_pair_it_has() -> None:
    again = rule(HighIds, dedupe_live=False)
    built = Built(network(three_layers(grow=grow(again), capacity=20))).step()

    # The two best of all twelve pairs, whether the layer has them or not.
    assert built.grown == [2]
    assert built.pairs("middle").count((8, 11)) == 2
    assert built.pairs("middle").count((8, 10)) == 2


def test_a_score_reads_the_units_of_the_step() -> None:
    class Active(HighIds):
        """Grows from the source that is most active, to each destination."""

        dedupe_live = False
        max_new_per_step = 3

        def score(self, u: Any, src: Any, dst: Any, g: Any) -> Any:
            return jnp.abs(u[px.ACTIVATION, src])

    built = Built(network(three_layers(grow=grow(Active()), capacity=20))).step()

    activation = np.abs(np.asarray(built.state.units["activation"])[5:9])
    loudest = 5 + int(activation.argmax())
    assert built.grown == [3]
    # Equal scores are taken in the order of the grid: the destinations ascending.
    assert [built.pairs("middle").count((loudest, d)) for d in (9, 10, 11)] == [2] * 3


def test_a_score_of_minus_infinity_vetoes_a_pair() -> None:
    class OneSource(HighIds):
        selection = "all"
        max_new_per_step = None
        dedupe_live = False

        def score(self, u: Any, src: Any, dst: Any, g: Any) -> Any:
            return jnp.where(src == 6, jnp.float32(1.0), jnp.float32(-jnp.inf))

    built = Built(network(three_layers(grow=grow(OneSource()), capacity=20))).step()

    assert built.grown == [3]
    assert [built.pairs("middle").count((6, d)) for d in (9, 10, 11)] == [2] * 3


def test_a_scoring_rule_fires_on_its_trigger_and_under_a_batch() -> None:
    sometimes = rule(HighIds, dedupe_live=False, trigger=("every", 2))
    net = network(three_layers(grow=grow(sometimes), capacity=20))

    assert Built(net).step(4).grown == [2, 0, 2, 0]
    assert Built(net, batch=2).step(4).grown == [2, 0, 2, 0]
