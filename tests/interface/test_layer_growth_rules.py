"""What a layer's growth rule may say, checked when the network is built.

Plan `plans/20261126T202354Z-layer-growth.md` (workspace root), L1, L6, L9 and stage 1.
A layer's rule is a `ProposeAddConnPolicy` that names no proposer. A rule that
passes these checks builds; what it then grows is in `test_layer_growth.py`.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, Dense, Units

KEY = jax.random.key(0)


class WeightedSum:
    combine = px.monoid.sum_

    def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


class Regrow:
    """A layer's rule as the plan writes it: random pairs of the layer's ends."""

    candidates = 4

    def propose(
        self, u: Any, layer: px.LayerView, j: Any, g: Any
    ) -> px.policies.Proposal:
        rng = layer.rng(j)
        return px.policies.Proposal(
            src=layer.random_source(rng),
            dst=layer.random_destination(rng),
            score=rng.uniform(),
        )

    def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))


def rule(**attributes: Any) -> Any:
    """`Regrow` with attributes set or, given `None`, removed."""
    body = {**vars(Regrow), **attributes}
    kept = {k: v for k, v in body.items() if v is not None and k != "__dict__"}
    return type("Regrow", (), kept)()


def network(*, network_grow: Any = None, **middle: Any) -> type[px.Network[None]]:
    class Topology(pxl.Module):
        def setup(self) -> None:
            self.first = Dense(4, bias=False)
            self.middle = Dense(3, bias=False, **middle)

        def __call__(self, x: Units) -> Units:
            return self.middle(self.first(x))

    attributes = {
        "topology": Topology(),
        "input_shape": (5,),
        "forward": WeightedSum(),
        "grow": network_grow,
    }
    return type("Net", (px.Network,), attributes)


def refusal(grow: Any) -> str:
    with pytest.raises(BuildError) as refused:
        network(grow=px.policies.Grow(conn=grow)).build(KEY)
    return str(refused.value)


def builds(grow: Any) -> bool:
    static, _ = network(grow=px.policies.Grow(conn=grow)).build(KEY)
    return static.layout is not None


def test_a_rule_a_layer_can_run_builds() -> None:
    assert builds(Regrow())


@pytest.mark.parametrize("proposer", ["per_unit", "per_connection", "global"])
def test_a_layers_rule_names_no_proposer(proposer: str) -> None:
    message = refusal(rule(proposer=proposer))

    assert "Net has a growth rule on a layer that a layer cannot run." in message
    assert "middle.weight  (connections)" in message
    assert f"grow     Regrow   proposer is {proposer!r}" in message
    assert "names no proposer" in message and "px.LayerView" in message


def test_a_layers_propose_takes_the_layer_and_not_its_random_numbers() -> None:
    def propose(self: Any, u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
        raise AssertionError

    message = refusal(rule(propose=propose))

    assert "propose takes 5 arguments after self" in message
    assert "propose(self, u, where, j, g)" in message and "where.rng(j)" in message


def test_a_layers_rule_says_its_number_of_candidates() -> None:
    message = refusal(rule(candidates=None, proposals_per_proposer=4))

    assert "grow     Regrow   sets proposals_per_proposer" in message
    assert "as `candidates`" in message


@pytest.mark.parametrize("overflow", ["drop", "flag", "error"])
def test_a_layers_rule_does_not_say_what_overflows(overflow: str) -> None:
    message = refusal(rule(on_overflow=overflow))

    assert f"grow     Regrow   on_overflow is {overflow!r}" in message
    assert "drops what does not fit" in message and "Remove `on_overflow`" in message


@pytest.mark.parametrize(
    ("attribute", "value", "advice"),
    [
        ("max_level_gap", 1, "takes the place of the window by level"),
        ("direction", "deeper", "takes the place of the window by level"),
        ("allow_self_loops", False, "takes the place of the window by level"),
        ("max_new_per_level", 4, "`max_new_per_step` caps"),
        ("level_cap_scope", "step", "`max_new_per_step` caps"),
    ],
)
def test_an_attribute_that_places_growth_by_level_is_refused(
    attribute: str, value: object, advice: str
) -> None:
    message = refusal(rule(**{attribute: value}))

    assert f"grow     Regrow   sets {attribute}" in message
    assert advice in message and "Remove the attribute." in message


@pytest.mark.parametrize(
    ("attributes", "said"),
    [
        ({"candidates": 0}, "candidates is 0"),
        ({"selection": "best"}, "selection is 'best'"),
        ({"selection": "top_k"}, 'selection is "top_k" with no max_new_per_step'),
        ({"selection": "threshold"}, "with no threshold(g) method"),
        ({"max_new_per_step": 0}, "max_new_per_step is 0"),
        ({"trigger": ("every", 0)}, "trigger is ('every', 0)"),
        ({"trigger": "when"}, "trigger is 'when' with no when(g) method"),
        ({"dedupe_live": 1}, "dedupe_live is 1, not a bool"),
    ],
)
def test_an_attribute_a_layer_reads_has_to_have_a_value_it_takes(
    attributes: dict[str, Any], said: str
) -> None:
    assert said in refusal(rule(**attributes))


@pytest.mark.parametrize(
    "attributes",
    [
        {"selection": "top_k", "max_new_per_step": 2},
        {"selection": "threshold", "threshold": lambda self, g: 0.5},
        {"trigger": ("every", 3), "dedupe_live": True, "dedupe_step": True},
        {"trigger": "when", "when": lambda self, g: True},
    ],
)
def test_the_attributes_a_layer_reads_are_accepted(attributes: dict[str, Any]) -> None:
    assert builds(rule(**attributes))


def test_every_problem_of_every_layer_is_listed_once() -> None:
    class Topology(pxl.Module):
        def setup(self) -> None:
            bad = rule(on_overflow="flag", max_level_gap=2, direction="deeper")
            self.first = Dense(4, bias=False, grow=px.policies.Grow(conn=bad))
            self.middle = Dense(
                3, bias=False, grow=px.policies.Grow(conn=rule(on_overflow="flag"))
            )

        def __call__(self, x: Units) -> Units:
            return self.middle(self.first(x))

    net = type(
        "Net",
        (px.Network,),
        {"topology": Topology(), "input_shape": (5,), "forward": WeightedSum()},
    )
    with pytest.raises(BuildError) as refused:
        net.build(KEY)
    message = str(refused.value)

    assert message.count("first.weight  (connections)") == 1
    assert message.count("middle.weight  (connections)") == 1
    assert message.count("on_overflow is 'flag'") == 2
    assert message.count("Remove `on_overflow`.") == 1
    assert message.count("Remove the attribute.") == 1


class Scores:
    """A scoring rule a layer can run: the best two pairs a step."""

    max_new_per_step = 2

    def score(self, u: Any, src: Any, dst: Any, g: Any) -> Any:
        return jnp.float32(1.0)

    def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))


def scoring(**attributes: Any) -> Any:
    body = {**vars(Scores), **attributes}
    kept = {k: v for k, v in body.items() if v is not None and k != "__dict__"}
    return type("Scores", (), kept)()


def test_a_scoring_rule_a_layer_can_run_builds() -> None:
    assert builds(Scores())


@pytest.mark.parametrize(
    ("attributes", "said", "advice"),
    [
        ({"on_overflow": "flag"}, "on_overflow is 'flag'", "Remove `on_overflow`"),
        (
            {"max_new_per_step": None},
            'selection is "top_k" with no max_new_per_step',
            "not one the attribute takes",
        ),
        (
            {"candidates": "shortlist"},
            "candidates is 'shortlist'",
            "A shortlist is for",
        ),
        ({"shortlist_size": 4}, "sets shortlist_size", "A shortlist is for"),
        ({"importance": lambda self, u, i, g: 1.0}, "sets importance", "shortlist"),
        ({"max_level_gap": 3}, "sets max_level_gap", "window by level"),
        ({"max_new_per_level": 3}, "sets max_new_per_level", "`max_new_per_step` caps"),
    ],
)
def test_what_a_layers_scoring_rule_may_not_say(
    attributes: dict[str, Any], said: str, advice: str
) -> None:
    message = refusal(scoring(**attributes))

    assert "Net has a growth rule on a layer that a layer cannot run." in message
    assert f"grow     Scores   {said}" in message and advice in message


def test_a_scoring_rule_with_selection_all_needs_no_number() -> None:
    assert builds(scoring(selection="all", max_new_per_step=None))


def test_a_layers_rule_is_not_the_networks_own() -> None:
    with pytest.raises(TypeError) as refused:
        network(network_grow=px.policies.Grow(conn=rule(max_new_per_level=1)))
    message = str(refused.value)

    assert "Net.grow.conn says `candidates`, as a layer's rule does" in message
    assert "Give the rule to that layer" in message


# --------------------------------------------------------------------------- #
# What a layer's rule proposes, found by `Net.faults()` before anything is built
# --------------------------------------------------------------------------- #


def faults(grow: Any) -> list[pxl.Fault]:
    return network(grow=px.policies.Grow(conn=grow)).faults()


def proposing(body: Any) -> Any:
    return rule(propose=lambda self, u, layer, j, g: body(u, layer, j, g, layer.rng(j)))


def test_a_sound_rule_has_no_fault() -> None:
    assert faults(Regrow()) == []


def test_propose_is_given_a_view_of_its_own_layer() -> None:
    seen: list[px.LayerView] = []

    def body(u: Any, layer: px.LayerView, j: Any, g: Any, rng: Any) -> Any:
        seen.append(layer)
        return px.policies.Proposal(
            layer.random_source(rng), layer.random_destination(rng), rng.uniform()
        )

    assert faults(proposing(body)) == []
    (layer,) = seen
    # `middle` reads the four units of `first` (ids 5 to 8) and makes three.
    assert (layer.num_sources, layer.num_destinations) == (4, 3)
    assert int(layer.source(jnp.int32(0))) == 5
    assert int(layer.destination(jnp.int32(0))) == 9


def test_a_propose_that_raises_is_a_fault() -> None:
    def body(u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
        return layer.sources

    (fault,) = faults(proposing(body))

    assert (fault.kind, fault.where) == ("trace", "middle.weight, grow")
    assert fault.policy == "Regrow.propose"
    assert "AttributeError" in fault.message


def test_a_propose_that_returns_no_proposal_is_a_fault() -> None:
    def body(u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
        return layer.random_source(rng), layer.random_destination(rng)

    (fault,) = faults(proposing(body))

    assert (fault.kind, fault.where) == ("proposal", "middle.weight, grow")
    assert "returns  tuple" in fault.message
    assert "px.policies.Proposal(src=, dst=, score=)" in fault.message


def test_a_proposal_is_two_units_and_a_float() -> None:
    def body(u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
        return px.policies.Proposal(
            src=rng.uniform(), dst=jnp.zeros(2, jnp.int32), score=jnp.int32(1)
        )

    found = faults(proposing(body))

    assert [f.kind for f in found] == ["proposal"] * 3
    assert "proposes as `src`  one value of float32" in found[0].message
    assert "proposes as `dst`  an array of shape (2,) of int32" in found[1].message
    assert "proposes as `score`  one value of int32" in found[2].message


def test_a_rule_that_is_not_a_layers_is_not_traced() -> None:
    def propose(self: Any, u: Any, i: Any, j: Any, g: Any, rng: Any) -> Any:
        raise AssertionError("called")

    assert faults(rule(proposer="per_unit", propose=propose)) == []


def test_a_fault_in_propose_stops_the_build() -> None:
    def body(u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
        return None

    with pytest.raises(BuildError, match="Net has 1 fault in its policies"):
        network(grow=px.policies.Grow(conn=proposing(body))).build(KEY)
