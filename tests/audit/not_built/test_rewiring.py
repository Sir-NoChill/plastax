"""Domain: pruning and growing connections. What is not built.

The specification of the rewiring that is not built yet, written in the networks of
the design document, which `support.py` builds. Every test here is marked
`not_built` and waits for the names its mark lists:

- pruning by a predicate (`px.policies.SumThenActivate`, `px.policies.GRAD`,
  `px.Config`): a prune policy's predicate removes the connections it selects,
  after the update of its step;
- a sparse layer that rewires and keeps its count, `Capacity.INITIAL` (also
  `px.Proposer`, `px.Overflow`, `px.Proposal`, `px.ProposalIdx`);
- the network's own growth, which may join any two units (also `px.UnitRef`).

What is built is in `../test_rewiring.py`.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px

from .. import support
from ..nets import T2, W23, W34, X4
from ..test_rewiring import f32

BORN = px.ConnField[np.int32]("born", default=-1)  # the step a connection was grown


# --------------------------------------------------------------------------- #
# Pruning by a predicate, in the networks of the design document
# --------------------------------------------------------------------------- #
PRUNING = ("px.policies.SumThenActivate", "px.policies.GRAD", "px.Config")
LR = 0.1


def non_negative(weights: np.ndarray) -> np.ndarray:
    """The weights a layer is left with once its negative ones are pruned."""
    return np.where(weights >= 0, weights, 0.0)


def negative_weights() -> Any:
    """`Prune`: a connection with a negative weight is pruned."""

    @px.policy
    class NegativeWeight(px.policies.PruneConnPolicy[px.Globals]):
        def predicate(
            self, u: px.UnitView, c: px.ConnView, cid: px.ConnIdx, g: px.Globals
        ) -> Any:
            return c[px.WEIGHT, cid] < 0.0

    return px.policies.Prune(conn=NegativeWeight())


def pruned_layer(
    weights: np.ndarray, optimizer: Any = None, **layer: Any
) -> tuple[support.Runner, Any]:
    """Four inputs -> `fc` (3); the network prunes, and trains only by `optimizer`."""
    fc = px.layers.Dense(3, bias=False, init=px.init.array(weights), **layer)
    model = support.topology(lambda m, x: m.fc(x), fc=fc)
    net = support.network(
        model, input_shape=(4,), optimizer=optimizer, prune=negative_weights()
    )
    return support.Runner(net), fc


@pytest.mark.not_built(*PRUNING)
@pytest.mark.parametrize(
    ("fmt", "weights"),
    [
        pytest.param("COO", W34, id="coo"),
        pytest.param("CSR", W34, id="csr"),
        # A unit that loses every input outputs zero.
        pytest.param("COO", -np.abs(W34) - 0.1, id="every_connection"),
    ],
)
def test_a_predicate_removes_the_connections_it_selects_and_no_others(
    fmt: str, weights: np.ndarray
) -> None:
    r, fc = pruned_layer(weights, hint=px.Hint(format=getattr(px.Format, fmt)))

    result = r.step(X4, np.zeros(3, f32))

    # Pruning runs after the forward pass of its step, which read every weight.
    support.close(result.outputs, weights @ X4)
    assert len(r.pairs(fc)) == int((weights >= 0).sum())
    support.close(r.weights(fc), non_negative(weights))
    # A pruned connection no longer contributes.
    support.close(r.predict(X4).outputs, non_negative(weights) @ X4)


@pytest.mark.not_built(*PRUNING)
def test_pruning_runs_after_the_update_of_its_step() -> None:
    start = np.abs(W34)
    sgd = px.optim.sgd(lr=LR, grad=px.policies.GRAD)
    r, fc = pruned_layer(start, optimizer=sgd)
    target = np.array([5.0, -5.0, 0.0], f32)

    r.step(X4, target)

    # A weight the update carries below zero is removed in that same step.
    updated = start - LR * np.outer(start @ X4 - target, X4)
    assert (updated < 0).any()  # the case is not vacuous
    support.close(r.weights(fc), non_negative(updated))
    assert len(r.pairs(fc)) == int((updated >= 0).sum())


@pytest.mark.not_built(*PRUNING)
def test_no_gradient_passes_through_a_pruned_connection() -> None:
    # The head is not trained, and prunes its negative weights in the first step.
    fc1 = px.layers.Dense(3, bias=False, init=px.init.array(W34))
    fc2 = px.layers.Dense(
        2,
        bias=False,
        init=px.init.array(W23),
        update=None,
        prune=negative_weights(),
    )
    model = support.topology(lambda m, x: m.fc2(m.fc1(x)), fc1=fc1, fc2=fc2)
    r = support.Runner(support.network(model, input_shape=(4,), **support.learned(LR)))

    r.step(X4, T2)
    r.step(X4, T2)

    def sgd(w1: Any, w2: np.ndarray) -> Any:
        grad = jax.grad(lambda w: 0.5 * jnp.sum((w2 @ (w @ X4) - T2) ** 2))(w1)
        return w1 - LR * grad

    # The second step's gradient is that of the network without them.
    expected = sgd(sgd(jnp.asarray(W34), W23), non_negative(W23))
    support.close(r.weights(fc1), expected, rtol=1e-4)
    support.close(r.weights(fc2), non_negative(W23))


@pytest.mark.not_built(*PRUNING)
def test_a_layer_given_no_prune_policy_is_not_pruned_by_the_networks() -> None:
    fc1 = px.layers.Dense(3, bias=False, init=px.init.array(W34))
    fc2 = px.layers.Dense(2, bias=False, init=px.init.array(W23), **support.fixed())
    model = support.topology(lambda m, x: m.fc2(m.fc1(x)), fc1=fc1, fc2=fc2)
    net = support.network(
        model, input_shape=(4,), optimizer=None, prune=negative_weights()
    )
    r = support.Runner(net)

    r.step(X4, T2)

    support.close(r.weights(fc1), non_negative(W34))
    support.close(r.weights(fc2), W23)


# --------------------------------------------------------------------------- #
# A sparse layer that keeps its count (`Capacity.INITIAL`)
# --------------------------------------------------------------------------- #
REWIRING = (*PRUNING, "px.Proposer", "px.Overflow", "px.Proposal", "px.ProposalIdx")
N_IN, N_HIDDEN, FAN_IN = 8, 4, 3
INITIAL = N_HIDDEN * FAN_IN
X8 = np.array([1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0], f32)
GROWN_WEIGHT = 0.5


def rewired(*, proposals: int = 64, update: Any = None) -> dict[str, Any]:
    """Layer keywords: pruned and refilled; trained only by `update`.

    The layer prunes a connection the topology made whose source is negative, and
    leaves grown ones alone: with a fixed input all pruning is in the first step.
    Its rule proposes random pairs of the layer and notes the step in `born`.
    """

    @px.policy
    class OriginalFromNegativeSource(px.policies.PruneConnPolicy[px.Globals]):
        def predicate(
            self, u: px.UnitView, c: px.ConnView, cid: px.ConnIdx, g: px.Globals
        ) -> Any:
            return (c[BORN, cid] < 0) & (u[px.ACTIVATION, c[px.FROM_ID, cid]] < 0.0)

    @px.policy
    class Refill(px.policies.ProposeAddConnPolicy[px.Globals]):
        proposer = px.Proposer.PER_LAYER
        proposals_per_proposer: int = 64
        dedupe_live = True
        dedupe_step = True
        on_overflow = px.Overflow.DROP

        def propose(
            self, u: px.UnitView, layer: px.LayerView, j: px.ProposalIdx, g: px.Globals
        ) -> Any:
            rng = self.rng(g, j)
            return px.Proposal(
                src=layer.random_source(rng),
                dst=layer.random_destination(rng),
                score=rng.uniform(),
            )

        def init(
            self, u: px.UnitView, src: px.UnitIdx, dst: px.UnitIdx, g: px.Globals
        ) -> Any:
            return px.ConnWrite.of((px.WEIGHT, GROWN_WEIGHT), (BORN, g.step))

    p = px.policies
    return {
        "update": None if update is None else p.Update(conn=update),
        "prune": p.Prune(conn=OriginalFromNegativeSource()),
        "grow": p.Grow(conn=Refill(proposals_per_proposer=proposals)),
    }


def rewiring_network(
    policies: dict[str, Any], fmt: str = "COO"
) -> tuple[support.Runner, Any, Any]:
    """x (8) -> hidden (4, three sources each, rewired) -> out (2, fixed)."""
    hidden = px.layers.Dense(
        N_HIDDEN,
        where=px.layers.sparse(fan_in=FAN_IN),
        capacity=px.Capacity.INITIAL,
        bias=False,
        init=px.init.constant(1.0),
        hint=px.Hint(format=getattr(px.Format, fmt)),
        **policies,
    )
    out = px.layers.Dense(2, bias=False, **support.fixed())
    model = support.topology(lambda m, x: m.out(m.hidden(x)), hidden=hidden, out=out)
    net = support.network(model, input_shape=(N_IN,), optimizer=None)
    return support.Runner(net), hidden, out


@pytest.mark.not_built(*REWIRING)
@pytest.mark.parametrize("fmt", ["COO", "CSR"])
def test_a_sparse_layer_that_rewires_keeps_its_count_and_its_own_pairs(
    fmt: str,
) -> None:
    r, hidden, out = rewiring_network(rewired(), fmt)
    sources = np.asarray(px.inspect.sources(r.net, hidden)).reshape(-1).tolist()
    dests = np.asarray(px.inspect.destinations(r.net, hidden)).reshape(-1).tolist()
    negative = {s for s, x in zip(sources, X8, strict=True) if x < 0}
    to_prune = sum(src in negative for src, _ in r.pairs(hidden))
    assert len(r.pairs(hidden)) == INITIAL and to_prune > 0  # not vacuous

    for _ in range(5):
        r.step(X8, np.zeros(2, f32))
        assert len(r.pairs(hidden)) == INITIAL

    # Everything pruned was regrown, between the layer's own units, no pair twice.
    assert (r.conn_field(hidden, BORN) >= 0).sum() == to_prune
    found = r.pairs(hidden)
    assert all(src in sources and dst in dests for src, dst in found)
    assert len(set(found)) == len(found)
    # The other layer has no growth of its own.
    assert len(r.pairs(out)) == N_HIDDEN * 2
    assert r.num_connections() == INITIAL + N_HIDDEN * 2


@pytest.mark.not_built(*REWIRING)
def test_a_connection_grown_at_a_step_is_trained_by_the_layer_that_grew_it() -> None:
    r, hidden, _ = rewiring_network(rewired())
    r.step(X8, np.zeros(2, f32))

    born, weight = r.conn_field(hidden, BORN), r.conn_field(hidden, px.WEIGHT)
    assert (born >= 0).any()
    support.close(weight[born >= 0], np.full(int((born >= 0).sum()), GROWN_WEIGHT, f32))
    support.close(weight[born < 0], np.ones(int((born < 0).sum()), f32))
    assert len(set(born[born >= 0].tolist())) == 1  # `init` read the step from `g`

    # The same layer with an update of its own: it trains what its growth created.
    sgd = px.optim.sgd(lr=0.1, grad=px.policies.GRAD)
    r, hidden, _ = rewiring_network(rewired(update=sgd))
    r.step(X8, np.array([10.0, -10.0], f32))
    first_step = r.conn_field(hidden, BORN).max()
    r.step(X8, np.array([10.0, -10.0], f32))

    born, weight = r.conn_field(hidden, BORN), r.conn_field(hidden, px.WEIGHT)
    grown_first = born == first_step
    assert grown_first.any()
    assert not np.allclose(weight[grown_first], GROWN_WEIGHT)


# --------------------------------------------------------------------------- #
# The network's own growth, which may join any two units
# --------------------------------------------------------------------------- #
NETWORK_GROWTH = (*REWIRING, "px.UnitRef")
LOUD = np.array([10.0, 20.0, 30.0], f32)  # the inputs: the only units above 5
W_HIDDEN = np.full((2, 3), 1e-3, f32)
W_OUT = np.array([[1.0, -1.0]], f32)
SKIP_WEIGHT = 2.0
SKIP_LR = 1e-5  # small, so training never makes a hidden unit loud
WITH_SKIPS = W_OUT @ (W_HIDDEN @ LOUD) + SKIP_WEIGHT * LOUD.sum()


def skip_network(
    *, target: str = "out", trained: bool = False, fmt: str = "COO"
) -> tuple[support.Runner, Any, Any]:
    """x (3, loud) -> hidden (2, quiet) -> out (1), and `lone` (1) beside them.

    The network's rule: every unit whose activation is above 5 proposes a
    connection of weight 2 to one unit, the output unit or (`target="lone"`) the
    unit of `lone`. The network trains nothing; with `trained` the layers have an
    update of their own.

    Returns:
        The runner, and the layers `hidden` and `out`.
    """
    aim = px.UnitRef("target")

    @px.policy
    class LoudUnitsToTarget(px.policies.ProposeAddConnPolicy[px.Globals]):
        proposer = px.Proposer.PER_UNIT
        proposals_per_proposer = 1
        max_level_gap = 8
        dedupe_live = True
        target: px.UnitRef

        def propose(
            self, u: px.UnitView, i: px.UnitIdx, j: px.ProposalIdx, g: px.Globals
        ) -> Any:
            loud = u[px.ACTIVATION, i] > 5.0
            score = np.where(loud, 1.0, -np.inf)
            return px.Proposal(src=i, dst=self.target, score=score)

        def init(
            self, u: px.UnitView, src: px.UnitIdx, dst: px.UnitIdx, g: px.Globals
        ) -> Any:
            return px.ConnWrite.of((px.WEIGHT, SKIP_WEIGHT))

    sgd = px.optim.sgd(lr=SKIP_LR, grad=px.policies.GRAD)
    own: dict[str, Any] = {"update": px.policies.Update(conn=sgd)} if trained else {}
    hidden = px.layers.Dense(2, bias=False, init=px.init.array(W_HIDDEN), **own)
    out = px.layers.Dense(1, bias=False, init=px.init.array(W_OUT), **own)

    def call(m: Any, x: Any) -> Any:
        lone = m.lone(x)
        y = m.out(m.hidden(x))
        (y if target == "out" else lone).bind(aim)
        return y

    model = support.topology(
        call,
        hidden=hidden,
        out=out,
        lone=px.layers.Dense(1, bias=False, init=px.init.constant(1e-3), **own),
    )
    net = support.network(
        model,
        input_shape=(3,),
        optimizer=None,
        grow=px.policies.Grow(conn=LoudUnitsToTarget(target=aim)),
        config=px.Config(
            format=getattr(px.Format, fmt),
            propagation=px.Propagation.TOPOLOGICAL,
            seed=0,
        ),
    )
    return support.Runner(net), hidden, out


@pytest.mark.not_built(*NETWORK_GROWTH)
@pytest.mark.parametrize(
    "fmt",
    [
        "COO",
        pytest.param(
            "DENSE",
            marks=pytest.mark.open_question(
                "A connection grown between units that a dense block does not cover "
                "is stored in a sparse format beside it. How that is laid out is "
                "undecided; the result must not depend on it."
            ),
        ),
    ],
)
def test_the_networks_growth_joins_units_no_layer_joins_and_does_not_repeat_itself(
    fmt: str,
) -> None:
    r, _, _ = skip_network(fmt=fmt)
    before = r.num_connections()

    r.step(LOUD, np.zeros(1, f32))

    # One skip from each of the three inputs to the output unit.
    assert r.num_connections() == before + 3
    support.close(r.predict(LOUD).outputs, WITH_SKIPS)

    r.step(LOUD, np.zeros(1, f32))

    assert r.num_connections() == before + 3  # `dedupe_live`


@pytest.mark.not_built(*NETWORK_GROWTH)
@pytest.mark.open_question(
    "`creates=` was removed. Written to the working answer for network growth (plan "
    "Q4, the network case, not confirmed): a connection the network's `grow` creates "
    "has the network's policies, here no update, and the layers override `update`."
)
def test_what_the_networks_growth_creates_has_the_networks_policies() -> None:
    r, hidden, out = skip_network(trained=True)
    r.step(LOUD, np.zeros(1, f32))  # the skips are made
    w_out = r.weights(out)

    r.step(LOUD, np.zeros(1, f32))  # a training step with the skips in place

    # The layers were trained and the skips, which are the network's, were not.
    assert not np.allclose(r.weights(out), w_out)
    through_hidden = r.weights(out) @ (r.weights(hidden) @ LOUD)
    expected = through_hidden + SKIP_WEIGHT * LOUD.sum()
    support.close(r.predict(LOUD).outputs, expected, rtol=1e-4)


@pytest.mark.not_built(*NETWORK_GROWTH)
@pytest.mark.open_question(
    "`into=` was removed, so nothing here marks `lone` as a unit the rule may not "
    "connect into: the only refusal the layer-policies plan names is a unit that "
    "cannot reduce the network's connection. What this test should refuse is to be "
    "decided. How the error queue is held and read is undecided too; "
    "`result.errors.refused_growth` is a guess."
)
def test_a_proposal_the_network_may_not_grow_is_refused_and_reported() -> None:
    r, _, _ = skip_network(target="lone")
    before = r.num_connections()

    result = r.step(LOUD, np.zeros(1, f32))

    assert r.num_connections() == before
    assert int(result.errors.refused_growth) == 3
