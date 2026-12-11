"""Growing a shared weight back at all its uses.

Plan `plans/20261130T230126Z-whole-weight-prune-grow.md` (workspace root), K5 to K7 and
stages 2 and 3. In a layer that shares weights the unit of growth is the weight: one
with no live use is free, and growing it makes every use of it live again, with its
fields in the store starting over.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
from plastax.layers import BuildError, Dense
from plastax.layers._scope import scopes
from plastax.state import UnitRun
from plastax.views import LayerView

from . import test_shared_weight_pruning as pruning
from . import test_shared_weights as sw

POSITIONS, D_IN, D_OUT = sw.POSITIONS, sw.D_IN, sw.D_OUT
WEIGHTS = D_OUT * D_IN
HEAVY = sw.W > 0.15  # what `pruning.Heavier(0.15)` removes


class Back:
    """Proposes every weight of the layer, the first of the kernel first, at zero."""

    proposer = "per_layer"
    proposes = "weights"
    proposals_per_proposer = WEIGHTS
    on_overflow = "drop"

    def propose(self, u: Any, layer: px.LayerView, j: Any, g: Any, rng: Any) -> Any:
        return px.policies.WeightProposal(layer.weight(j), -j.astype(jnp.float32))

    def init(self, c: Any, cid: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))


def rule(base: type = Back, **attributes: Any) -> Any:
    body = {**vars(base), **attributes}
    kept = {k: v for k, v in body.items() if v is not None and k != "__dict__"}
    return type(base.__name__, (), kept)()


def grow(policy: Any = None) -> px.policies.Grow[Any]:
    return px.policies.Grow(conn=Back() if policy is None else policy)


PRUNE = px.policies.Prune(conn=pruning.Heavier(0.15))


def rewired(**layer: Any) -> type[px.Network[None]]:
    """A shared layer that removes its heavy weights and grows weights back."""
    given = {"prune": PRUNE, "grow": grow(), **layer}
    return sw.network(
        sw.shared_layer(**given), batch_reduction=px.policies.MeanFloatFirstRest()
    )


# --------------------------------------------------------------------------- #
# The view and the scope
# --------------------------------------------------------------------------- #
def test_a_view_names_the_weights_of_a_layer_that_shares() -> None:
    view = LayerView(UnitRun(0, (4,)), UnitRun(4, (2,)), (10, 8))

    assert view.num_weights == 8 and type(view.num_weights) is int
    assert [int(view.weight(jnp.int32(k))) for k in (0, 3, 7)] == [10, 13, 17]
    drawn = {
        int(
            view.random_weight(
                px.rng.Rng.for_site(0, jnp.int32(0), 1, jnp.uint32(0), j)
            )
        )
        for j in jnp.arange(64, dtype=jnp.int32)
    }
    assert drawn == set(range(10, 18))


def test_a_layer_that_shares_nothing_has_no_weight_to_name() -> None:
    view = LayerView(UnitRun(0, (4,)), UnitRun(4, (2,)))

    assert view.num_weights == 0
    with pytest.raises(Exception, match="shares no weights"):
        view.weight(jnp.int32(0))


def test_a_growth_scope_holds_where_the_layers_weights_are() -> None:
    second = Dense(1, shared=True, bias=False, grow=grow())
    net = sw.network(sw.shared_layer(grow=grow()), second)
    static, state = net.build(sw.KEY)

    first_scope, second_scope = scopes(net, static).grow_conn

    assert first_scope.weights == (0, WEIGHTS)
    assert second_scope.weights == (WEIGHTS, D_OUT)
    # The rows of the second layer name the weights of its span.
    run = second_scope.runs[0]
    named = np.asarray(state.conns[run.bucket]["weight_index"])[run.start : run.stop]
    assert set(named.tolist()) == set(range(WEIGHTS, WEIGHTS + D_OUT))


# --------------------------------------------------------------------------- #
# What a step does
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("batch", [None, 2])
def test_a_removed_weight_comes_back_at_every_use(batch: int | None) -> None:
    net = rewired()
    x = sw.X if batch is None else np.stack([sw.X] * batch)

    static, state = sw.stepped(net, x)

    # Removed and grown back in the same step: every use is live again, and the
    # weight has `init`'s value.
    np.testing.assert_array_equal(pruning.uses_left(net, static, state), POSITIONS)
    np.testing.assert_array_equal(sw.kernel(state), np.where(HEAVY, 0.0, sw.W))
    assert int(state.grown) == int(HEAVY.sum())  # counted in weights
    assert not bool(state.overflow) and not bool(state.needs_resort)


def test_a_weight_with_a_live_use_is_not_grown() -> None:
    net = sw.network(sw.shared_layer(grow=grow()))

    static, state = sw.stepped(net, steps=2)

    assert int(state.grown) == 0
    np.testing.assert_array_equal(sw.kernel(state), sw.W)
    np.testing.assert_array_equal(pruning.uses_left(net, static, state), POSITIONS)


def test_the_best_free_weights_are_grown_up_to_the_cap() -> None:
    net = rewired(grow=grow(rule(max_new_per_step=1)))
    assert HEAVY.sum() >= 2

    static, state = sw.stepped(net)

    # The score falls along the kernel, so the first removed weight is the best.
    first = np.flatnonzero(HEAVY.reshape(-1))[0]
    expected = np.where(HEAVY, 0, POSITIONS).reshape(-1)
    expected[first] = POSITIONS
    np.testing.assert_array_equal(
        pruning.uses_left(net, static, state).reshape(-1), expected
    )
    assert int(state.grown) == 1


def test_a_weight_proposed_twice_in_a_step_is_grown_once() -> None:
    class Same(Back):
        def propose(self, u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
            heavy = int(np.flatnonzero(HEAVY.reshape(-1))[0])
            return px.policies.WeightProposal(
                layer.weight(jnp.int32(heavy)), jnp.float32(1.0)
            )

    _, state = sw.stepped(rewired(grow=grow(Same())))

    assert int(state.grown) == 1


def test_a_weight_that_is_not_the_layers_is_not_grown() -> None:
    class Elsewhere(Back):
        def propose(self, u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
            # Past the end of the layer's weights, and before its start.
            other = jnp.where(j % 2 == 0, WEIGHTS + j, -1 - j)
            return px.policies.WeightProposal(other, jnp.float32(1.0))

    net = rewired(grow=grow(Elsewhere()))

    static, state = sw.stepped(net)

    assert int(state.grown) == 0
    np.testing.assert_array_equal(
        pruning.uses_left(net, static, state), np.where(HEAVY, 0, POSITIONS)
    )


def test_a_rule_fires_on_the_steps_of_its_trigger_only() -> None:
    net = rewired(grow=grow(rule(trigger=("every", 2))))
    static, state = net.build(sw.KEY)
    step = px.make_step(net, static)
    given = px.StepInputs(inputs=jnp.asarray(sw.X), targets=None)

    grown = []
    for _ in range(3):
        state = step(state, given).state
        grown.append(int(state.grown))

    # Step 0 fires and grows what the same step removed; nothing is free after.
    assert grown == [int(HEAVY.sum()), 0, 0]


def trained(**layer: Any) -> type[px.Network[None]]:
    """`sw.trained` with Adam, the shared layer given `layer`."""
    return sw.network(
        sw.shared_layer(**layer),
        Dense(1, bias=False, init=px.init.array(sw.W2)),
        forward=px.policies.Forward(conn=sw.LinearForward(), unit=sw.WeightedSum()),
        backward=px.policies.Backward(conn=sw.SendGrad(), unit=sw.KeepGrad()),
        loss=sw.SquaredError(),
        optimizer=px.optim.adam(sw.LR, sw.GRAD),
        extra_unit_fields=(sw.GRAD, sw.SEED),
        batch_reduction=px.policies.MeanFloatFirstRest(),
    )


def test_a_grown_weight_starts_with_fresh_optimizer_state() -> None:
    # After Adam's first step every weight has moved by about LR; the two that
    # end up heaviest are removed and grown back in that step.
    plain = sw.kernel(sw.stepped(trained(), targets=sw.TARGET)[1])
    ordered = np.sort(plain.ravel())
    threshold = float((ordered[-2] + ordered[-3]) / 2)
    back = plain > threshold
    net = trained(prune=px.policies.Prune(conn=pruning.Heavier(threshold)), grow=grow())

    _, state = sw.stepped(net, targets=sw.TARGET)

    def field(name: str) -> np.ndarray:
        return np.asarray(state.shared[name])[:WEIGHTS].reshape(D_OUT, D_IN)

    assert int(state.grown) == 2
    np.testing.assert_array_equal(field("weight")[back], 0.0)
    np.testing.assert_allclose(field("weight")[~back], plain[~back], rtol=1e-6)
    # The moments and the step count of a grown weight are those of a new one.
    for name in ("opt/m", "opt/v", "opt/t"):
        np.testing.assert_array_equal(field(name)[back], 0)
    np.testing.assert_array_equal(field("opt/t")[~back], 1)
    assert (field("opt/v")[~back] > 0).all()


def test_a_scan_grows_what_the_same_steps_grow() -> None:
    net = trained(prune=px.policies.Prune(conn=pruning.Heavier(0.2)), grow=grow())
    _, stepped = sw.stepped(net, targets=sw.TARGET, steps=4)

    driver = net.init(sw.KEY)
    driver.scan(
        px.StepInputs(
            inputs=jnp.stack([jnp.asarray(sw.X)] * 4),
            targets=jnp.stack([jnp.asarray(sw.TARGET)] * 4),
        )
    )

    for name in stepped.shared:
        np.testing.assert_array_equal(
            np.asarray(driver.state.shared[name]), np.asarray(stepped.shared[name])
        )
    for mine, theirs in zip(driver.state.conns, stepped.conns, strict=True):
        np.testing.assert_array_equal(
            np.asarray(mine["dead"]), np.asarray(theirs["dead"])
        )


# --------------------------------------------------------------------------- #
# What is refused, and the faults of a rule
# --------------------------------------------------------------------------- #
class Pairs:
    """A layer's rule that proposes pairs of units."""

    proposer = "per_layer"
    proposals_per_proposer = 2
    on_overflow = "drop"

    def propose(self, u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
        return px.policies.Proposal(
            layer.random_source(rng), layer.random_destination(rng), rng.uniform()
        )

    def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))


def refusal(net: type[px.Network[None]]) -> str:
    with pytest.raises(BuildError) as refused:
        net.build(sw.KEY)
    return str(refused.value)


def test_a_rule_that_proposes_pairs_is_refused_in_a_layer_that_shares() -> None:
    message = refusal(sw.network(sw.shared_layer(grow=grow(Pairs()))))

    assert "grow     Pairs   proposes pairs, in a layer that shares weights" in message
    assert 'Set `proposes = "weights"`' in message and "WeightProposal" in message


def test_a_rule_that_scores_is_refused_in_a_layer_that_shares() -> None:
    class Scores:
        on_overflow = "drop"
        max_new_per_step = 1

        def score(self, u: Any, src: Any, dst: Any, g: Any) -> Any:
            return jnp.float32(1.0)

        def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
            return px.ConnWrite.of((px.WEIGHT, 0.0))

    message = refusal(sw.network(sw.shared_layer(grow=grow(Scores()))))

    assert "scores, in a layer that shares weights" in message


def test_proposing_weights_in_a_layer_that_shares_nothing_is_refused() -> None:
    private = Dense(D_OUT, bias=False, grow=grow())

    message = refusal(sw.network(private))

    assert 'grow     Back   proposes is "weights"' in message
    assert "shares no weights" in message


@pytest.mark.parametrize(
    ("layer", "said"),
    [
        ({"grow": grow(rule(dedupe_live=True))}, "sets dedupe_live"),
        ({"grow": grow(), "capacity": 100}, "the layer has capacity=100"),
    ],
)
def test_what_has_no_meaning_for_weights_is_refused(
    layer: dict[str, Any], said: str
) -> None:
    message = refusal(sw.network(sw.shared_layer(**layer)))

    assert said in message and "the weights it started with" in message


def test_a_layer_is_pruned_and_grown_by_the_weight_or_by_the_use() -> None:
    per_use = px.policies.Prune(conn=sw.HeavierThan(0.15))

    message = refusal(sw.network(sw.shared_layer(prune=per_use, grow=grow())))

    assert "fc/weight shares weights and grows them back (Back)" in message
    assert "removes one use at a time" in message
    assert 'set `per = "weight"` on the pruning' in message


def test_a_rule_that_returns_a_pair_for_a_weight_is_a_fault() -> None:
    class Wrong(Back):
        def propose(self, u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
            return px.policies.Proposal(
                layer.random_source(rng), layer.random_destination(rng), rng.uniform()
            )

    (fault,) = sw.network(sw.shared_layer(grow=grow(Wrong()))).faults()

    assert (fault.kind, fault.where) == ("proposal", "fc.weight, grow")
    assert "returns  Proposal" in fault.message
    assert "px.policies.WeightProposal(weight=, score=)" in fault.message


def test_a_sound_rule_has_no_fault_and_its_init_is_given_no_units() -> None:
    seen: list[int] = []

    class Counts(Back):
        def init(self, c: Any, cid: Any, g: Any) -> px.ConnWrite:
            seen.append(1)
            return px.ConnWrite.of((px.WEIGHT, 0.5 * c[px.WEIGHT, cid]))

    assert sw.network(sw.shared_layer(grow=grow(Counts()))).faults() == []
    assert seen == [1]


def test_a_weight_proposal_is_exported() -> None:
    proposal = px.policies.WeightProposal(jnp.int32(1), jnp.float32(0.0))

    assert int(proposal.weight) == 1 and float(proposal.score) == 0.0
