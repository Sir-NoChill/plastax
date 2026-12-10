"""Domain: units removed and created while a network runs, and imprinting as the use
of both. The specification of what is not built.

A unit is created by the `unit` half of `grow`, and the rule every test here comes
back to is that a unit and its connections go together: a created unit is wired and
runs in the step that creates it, and a removed unit takes its connections with it.
Removing the units of a layer is built, and is in `tests/audit/test_units.py`.

Creating units is not built: these tests are the specification (design document
sections 2.2, 2.7 and 3.10), written on the mechanics of
`docs/design/sketches/imprinting_learner.py`. They wait for `px.UnitsRef`,
`px.UnitRef`, `px.Input`, `px.Config`, `px.Candidates`, `px.Selection`, `px.Trigger`,
`px.policies.SumThenActivate`, `px.policies.PassThroughBackward`, `with_policies`,
`unit_field_init=` and policy fields. Nothing that is not built is named outside a
function, so this file always imports.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px

from .. import support

f32 = np.float32


# --------------------------------------------------------------------------- #
# Creating units (not built)
#
# Three inputs and one output. In a step, every input above 0.5 spawns one child,
# and a growth rule triggered by new units wires each child to its parent with a
# weight of 3. A child outputs ten times its weighted input.
# --------------------------------------------------------------------------- #
LIFECYCLE = pytest.mark.not_built(
    "px.UnitsRef, px.Config, px.Candidates, px.Selection, px.Trigger, "
    "px.policies.SumThenActivate"
)
REDUCE_ALL = pytest.mark.open_question(
    "Which units `ReduceAll` counts as features is not written down. Assumed: the "
    "inputs and every unit created at run time, not its own units."
)

SPAWNING = np.array([1.0, -1.0, 2.0], f32)  # inputs 0 and 2 spawn
QUIET = np.array([0.4, 0.0, 0.3], f32)  # nothing spawns
NO_TARGET = np.zeros(1, f32)
WIRE_WEIGHT = 3.0
N_INITIAL_UNITS = 4  # three inputs and the output


def rules() -> SimpleNamespace:
    """The fields and policies of the growing network."""
    p = px.policies
    born = px.UnitField[np.int32]("born", default=-1)  # the step a unit was created
    parent = px.UnitField[np.int32]("parent", default=-1)

    @px.policy
    class TenTimes(p.ForwardUnitPolicy[Any, px.Globals]):
        combine = px.monoid.sum_

        def apply(self, u: Any, i: Any, g: Any, acc: Any) -> Any:
            return px.UnitWrite.of((px.ACTIVATION, 10.0 * acc))

    @px.policy
    class SpawnFromLoudInputs(p.AddUnitPolicy[px.Globals]):
        """A unit the topology made spawns a child when its activation is above 0.5."""

        def spawn(self, u: Any, parent_: Any, g: Any) -> Any:
            return (u[born, parent_] < 0) & (u[px.ACTIVATION, parent_] > 0.5)

        def init(self, u: Any, child: Any, parent_: Any, g: Any) -> Any:
            return px.UnitWrite.of((born, g.step), (parent, parent_))

    @px.policy
    class WireChildToParent(p.ScoreAddConnPolicy[px.Globals]):
        """Connects each unit created this step to its parent."""

        candidates = px.Candidates.EXHAUSTIVE
        selection = px.Selection.ALL
        trigger = px.Trigger.ON_UNITS_ADDED
        max_level_gap = 8

        def score(self, u: Any, src: Any, dst: Any, g: Any) -> Any:
            wanted = (u[born, dst] == g.step) & (src == u[parent, dst])
            return jnp.where(wanted, 0.0, -jnp.inf)

        def init(self, u: Any, src: Any, dst: Any, g: Any) -> Any:
            return px.ConnWrite.of((px.WEIGHT, WIRE_WEIGHT))

    @px.policy
    class BornBeforeThisStep(p.PruneUnitPolicy[px.Globals]):
        """Removes a created unit, but not in the step it was created."""

        def predicate(self, u: Any, i: Any, g: Any) -> Any:
            return (u[born, i] >= 0) & (u[born, i] < g.step)

    @px.policy
    class FromLoudSource(p.PruneConnPolicy[px.Globals]):
        def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
            return u[px.ACTIVATION, c[px.FROM_ID, cid]] > 10.0

    return SimpleNamespace(
        born=born,
        parent=parent,
        child_forward=p.Forward(conn=p.WeightedSum(), unit=TenTimes()),
        spawn=p.Grow(conn=WireChildToParent(), unit=SpawnFromLoudInputs()),
        prune_children=p.Prune(unit=BornBeforeThisStep()),
        from_loud_source=FromLoudSource(),
    )


def readout_policies(prune: Any = None) -> dict[str, Any]:
    """Layer keywords for the readout: fixed connections into a summing unit.

    The readout's unit is not a child, so both its unit halves replace the network's
    and it is never pruned. `prune` is a connection half, for its connections.
    """
    p = px.policies
    summed = p.SumThenActivate()
    return {
        "forward": p.Forward(unit=summed),
        "backward": p.Backward(unit=p.ActivationBackward(pre=summed.pre)),
        "update": None,
        "prune": None if prune is None else p.Prune(conn=prune, unit=None),
        "grow": None,
    }


class Growing:
    """The growing network. What the network's `grow` creates has the network's
    policies, so the network's policies are a child's and the readout says where it
    differs, as in the sketch.
    """

    def __init__(
        self,
        *,
        prune_children: bool = False,
        unit_capacity: int = 16,
        readout: Callable[[SimpleNamespace], Any] | None = None,
    ) -> None:
        p = px.policies
        self.rules = rules()
        self.inputs = px.UnitsRef("inputs")
        if readout is None:
            self.out = px.layers.Dense(
                1, bias=False, init=px.init.constant(1.0), **readout_policies()
            )
        else:
            self.out = readout(self.rules)
        model = support.topology(lambda m, x: m.out(x.bind(self.inputs)), out=self.out)
        net = support.network(
            model,
            input_shape=(3,),
            forward=self.rules.child_forward,
            backward=p.Backward(
                conn=p.WeightedSumBackward(), unit=p.PassThroughBackward()
            ),
            optimizer=None,
            prune=self.rules.prune_children if prune_children else None,
            grow=self.rules.spawn,
            config=px.Config(
                propagation=px.Propagation.TOPOLOGICAL,
                unit_capacity=unit_capacity,
                seed=0,
            ),
        )
        self.runner = support.Runner(net)

    def children(self, field: Any) -> np.ndarray:
        """A field over the created units, in unit order."""
        born = self.runner.field(self.rules.born, None)
        return self.runner.field(field, None)[born >= 0]


def reduce_all(prune: Callable[[SimpleNamespace], Any] | None = None) -> Any:
    """A readout over every unit, including those created later."""

    def readout(r: SimpleNamespace) -> Any:
        policies = readout_policies(None if prune is None else prune(r))
        return px.layers.ReduceAll(1, init=px.init.constant(1.0), **policies)

    return readout


@LIFECYCLE
def test_each_parent_that_asks_spawns_one_child_and_a_child_does_not_spawn() -> None:
    r = Growing().runner
    assert r.num_units() == N_INITIAL_UNITS

    r.step(SPAWNING, NO_TARGET)
    assert r.num_units() == N_INITIAL_UNITS + 2

    # No input asks, and a child, though above 0.5, is not a unit the topology made.
    for _ in range(3):
        r.step(QUIET, NO_TARGET)
    assert r.num_units() == N_INITIAL_UNITS + 2


@LIFECYCLE
def test_a_child_has_the_fields_its_init_wrote_and_is_wired_in_the_same_step() -> None:
    network = Growing()
    r = network.runner
    connections, initial_pairs = r.num_connections(), set(r.pairs())

    r.step(SPAWNING, NO_TARGET)

    parents = {int(i) for i in r.unit_ids(network.inputs)[[0, 2]]}
    assert set(network.children(network.rules.parent).tolist()) == parents
    assert len(network.children(network.rules.parent)) == 2
    assert len(set(network.children(network.rules.born).tolist())) == 1
    # One new connection for each child, from its parent.
    assert r.num_connections() == connections + 2
    new_pairs = set(r.pairs()) - initial_pairs
    assert {src for src, _ in new_pairs} == parents
    assert len({dst for _, dst in new_pairs}) == 2


@LIFECYCLE
@pytest.mark.open_question(
    "`child=` was removed. Written to the working answer for network growth (plan Q4, "
    "the network case, not confirmed): a unit the network's `grow` creates has the "
    "network's policies."
)
def test_a_child_runs_the_networks_policies() -> None:
    """A child is not an input like its parent: it has the network's forward."""
    network = Growing()
    r = network.runner
    r.step(SPAWNING, NO_TARGET)

    r.predict(QUIET, keep=True)

    # Children of inputs 0 and 2: ten times the wire weight times the parent's value.
    expected = sorted([10.0 * WIRE_WEIGHT * QUIET[0], 10.0 * WIRE_WEIGHT * QUIET[2]])
    support.close(np.sort(network.children(px.ACTIVATION)), np.array(expected, f32))


@LIFECYCLE
def test_unit_capacity_bounds_how_many_units_exist() -> None:
    r = Growing(unit_capacity=N_INITIAL_UNITS + 1).runner

    r.step(SPAWNING, NO_TARGET)  # two ask, and there is room for one

    assert r.num_units() == N_INITIAL_UNITS + 1


@LIFECYCLE
def test_a_created_unit_outlives_its_first_step_and_takes_its_connections() -> None:
    r = Growing(prune_children=True).runner
    connections = r.num_connections()

    # The rule spares a unit in the step that creates it.
    r.step(SPAWNING, NO_TARGET)
    assert r.num_units() == N_INITIAL_UNITS + 2

    r.step(QUIET, NO_TARGET)
    assert r.num_units() == N_INITIAL_UNITS
    assert r.num_connections() == connections


@LIFECYCLE
def test_the_slots_of_removed_units_are_used_again() -> None:
    # With room for two created units, two are created again after two are removed.
    r = Growing(prune_children=True, unit_capacity=N_INITIAL_UNITS + 2).runner

    for _ in range(4):
        r.step(SPAWNING, NO_TARGET)  # removes last step's pair, creates a new one

        assert r.num_units() == N_INITIAL_UNITS + 2


@LIFECYCLE
@REDUCE_ALL
def test_reduce_all_reads_every_unit_there_is_and_each_unit_created_later() -> None:
    network = Growing(readout=reduce_all())
    r = network.runner
    assert len(r.pairs(network.out)) == 3
    support.close(r.predict(QUIET).outputs, [QUIET.sum()])

    r.step(SPAWNING, NO_TARGET)

    assert len(r.pairs(network.out)) == 3 + 2
    children = 10.0 * WIRE_WEIGHT * (QUIET[0] + QUIET[2])
    support.close(r.predict(QUIET).outputs, [QUIET.sum() + children])


@LIFECYCLE
@REDUCE_ALL
def test_a_pruned_reduce_all_connection_is_never_restored() -> None:
    """A unit whose readout connection was pruned stays, unread by the readout."""
    network = Growing(readout=reduce_all(prune=lambda r: r.from_loud_source))
    r = network.runner
    r.step(SPAWNING, NO_TARGET)
    assert len(r.pairs(network.out)) == 5

    # With QUIET the child of input 0 reaches 12, above the rule's 10; the child of
    # input 2 reaches 9. One readout connection is pruned.
    r.step(QUIET, NO_TARGET)
    assert len(r.pairs(network.out)) == 4
    for _ in range(3):
        r.step(QUIET, NO_TARGET)

    assert len(r.pairs(network.out)) == 4
    assert r.num_units() == N_INITIAL_UNITS + 2  # the unit itself is still there


# --------------------------------------------------------------------------- #
# Imprinting: the TD-error loss (not built)
#
# The loss of the imprinting learner reads a referenced unit (the discount) and the
# readout's previous prediction: delta = reward + gamma * v - v_old.
# --------------------------------------------------------------------------- #
W_READOUT = np.array([[0.5, -1.0, 2.0]], f32)


def predictor() -> SimpleNamespace:
    """A fixed linear readout of a frame, beside one unit carrying the discount."""
    p = px.policies
    frame, gamma = px.Input("frame"), px.Input("gamma")
    v_old = px.UnitField[f32]("v_old", default=0.0)
    delta = px.UnitField[f32]("delta", default=0.0)
    readout = px.UnitsRef("readout")

    @px.policy
    class RememberPrediction(p.UpdateUnitPolicy[px.Globals]):
        def update(self, u: Any, i: Any, g: Any) -> Any:
            return px.UnitWrite.of((v_old, u[px.ACTIVATION, i]))

    @px.policy
    class TDErrorLoss(p.LossPolicy[px.Globals]):
        """delta = r + gamma_t * v - v_old, written to the readout."""

        gamma: px.UnitRef
        seed: px.UnitField[f32]

        def calculate_loss(self, u: Any, outputs: Any, targets: Any, g: Any) -> Any:
            v = u.gather(px.ACTIVATION, outputs)
            error = targets + u[px.ACTIVATION, self.gamma] * v
            error = error - u.gather(v_old, outputs)
            return jnp.sum(0.5 * error * error), error

    class Predictor(px.layers.Module):
        def setup(self) -> None:
            self.readout = px.layers.Dense(1, bias=False, init=px.init.array(W_READOUT))

        def __call__(self, frame: Any, gamma: Any) -> Any:
            return (
                self.readout(frame)
                .with_policies(
                    forward=p.SumThenActivate(),
                    backward=p.PassThroughBackward(),
                    update=RememberPrediction(),
                )
                .bind(readout)
            )

    net = support.network(
        Predictor(),
        inputs={frame: (3,), gamma: ()},
        optimizer=None,
        loss=TDErrorLoss(gamma=gamma, seed=delta),
    )
    return SimpleNamespace(
        runner=support.Runner(net),
        frame=frame,
        gamma=gamma,
        v_old=v_old,
        delta=delta,
        readout=readout,
    )


@pytest.mark.not_built(
    "px.Input, px.UnitRef, px.UnitsRef, px.policies.SumThenActivate, with_policies"
)
def test_the_td_error_reads_the_discount_unit_and_the_previous_prediction() -> None:
    frames = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]], f32)
    rewards = np.array([1.0, -0.5, 2.0], f32)
    gammas = np.array([0.9, 0.5, 0.0], f32)
    td = predictor()
    r = td.runner

    v_old = 0.0
    for k, (frame, reward, gamma) in enumerate(
        zip(frames, rewards, gammas, strict=True)
    ):
        result = r.step({td.frame: frame, td.gamma: gamma}, np.array([reward], f32))

        v = float(W_READOUT[0] @ frame)
        delta = reward + gamma * v - v_old
        support.close(result.outputs, [v])
        support.close(result.loss, 0.5 * delta * delta)
        if k == 0:
            # The error is written to the readout, which then remembers its
            # prediction for the next step.
            support.close(r.field(td.delta, td.readout), [delta])
            support.close(r.field(td.v_old, td.readout), [v])
        v_old = v


# --------------------------------------------------------------------------- #
# Imprinting: the feature unit (not built)
#
# One policy holds two behaviours, chosen by a field of the unit. A pattern fires
# when at least `thresh` of its inputs are active. A memory is a shift register:
# bit 0 is "active now", and an active input reloads the pulse.
# --------------------------------------------------------------------------- #
FEATURE = pytest.mark.not_built(
    "unit_field_init=, px.Config, px.policies.PassThroughBackward, policy fields"
)
UNIT_INIT = pytest.mark.open_question(
    "A feature's threshold and pulse are fields of the unit. In the sketch a spawning "
    "policy writes them; here the topology makes the unit, which needs initial unit "
    "field values. That was `px.policies.Unit(init=...)`, a guess, and the sets are "
    "removed; `unit_field_init=` on the layer is a new guess. Where a unit's initial "
    "field values are written is to be decided."
)


def feature_policies() -> SimpleNamespace:
    p = px.policies

    @px.policy
    class ImprintForward(p.ForwardConnPolicy[Any, px.Globals]):
        """Contributes (its source's activation, 1)."""

        def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
            a = u[px.ACTIVATION, src]
            return (a, a * 0.0 + 1.0)

    @px.policy
    class FeatureForward(p.ForwardUnitPolicy[Any, px.Globals]):
        combine = (px.monoid.sum_, px.monoid.sum_)  # (active inputs, inputs)
        is_mem: px.UnitField[np.bool_] = False
        thresh: px.UnitField[f32] = 0.0
        pulse: px.UnitField[np.uint32] = 0
        pulse_pattern: px.UnitField[np.uint32] = 0  # ((1 << k1) - 1) << k2

        def apply(self, u: Any, i: Any, g: Any, acc: Any) -> Any:
            active, count = acc
            is_mem = u[self.is_mem, i]
            fires = (count > 0.0) & (active >= u[self.thresh, i] * count)
            pulse = u[self.pulse, i]
            reload = jnp.where(active > 0.0, u[self.pulse_pattern, i], np.uint32(0))
            now = jnp.where(is_mem, (pulse & 1).astype(f32), fires.astype(f32))
            return px.UnitWrite.of(
                (px.ACTIVATION, now),
                (self.pulse, jnp.where(is_mem, (pulse >> 1) | reload, pulse)),
            )

    return SimpleNamespace(conn=ImprintForward(), unit=FeatureForward())


def feature_layer(policies: SimpleNamespace, wiring: Any = None, **fields: Any) -> Any:
    """One feature unit with the given field values, imprinted on by what it reads."""
    p = px.policies
    unit = policies.unit
    return px.layers.Dense(
        1,
        bias=False,
        init=px.init.constant(1.0),
        forward=p.Forward(conn=policies.conn, unit=unit),
        backward=p.Backward(unit=p.PassThroughBackward()),
        unit_field_init={getattr(unit, name): value for name, value in fields.items()},
        **support.fixed(),
        **({} if wiring is None else {"connectivity": wiring}),
    )


def feature_network(n_inputs: int, wiring: Any = None, **fields: Any) -> support.Runner:
    fc = feature_layer(feature_policies(), wiring, **fields)
    model = support.topology(lambda m, x: m.fc(x), fc=fc)
    return support.Runner(support.network(model, input_shape=(n_inputs,)))


@FEATURE
@UNIT_INIT
@pytest.mark.parametrize(
    ("thresh", "inputs", "connected", "fires"),
    [
        pytest.param(0.6, [1, 1, 1, 0], True, True, id="three_of_four_over_0.6"),
        pytest.param(0.6, [1, 1, 0, 0], True, False, id="two_of_four_under_0.6"),
        pytest.param(0.5, [1, 1, 0, 0], True, True, id="exactly_at_the_threshold"),
        pytest.param(0.9, [1, 1, 1, 1], True, True, id="all_active"),
        pytest.param(0.9, [0, 0, 0, 0], True, False, id="none_active"),
        pytest.param(0.0, [0, 0, 0, 0], True, True, id="a_threshold_of_zero_is_met"),
        # All of its imprint connections are gone: the count is zero.
        pytest.param(0.0, [1, 1, 1, 1], False, False, id="no_inputs_never_fires"),
    ],
)
def test_a_pattern_fires_when_enough_of_its_inputs_are_active(
    thresh: float, inputs: list[int], connected: bool, fires: bool
) -> None:
    none = None
    if not connected:
        none = px.layers.pairs(src=np.array([], np.int64), dst=np.array([], np.int64))
    r = feature_network(4, wiring=none, is_mem=False, thresh=thresh)

    out = r.predict(np.array(inputs, f32)).outputs

    support.close(out, [1.0 if fires else 0.0])


@FEATURE
@UNIT_INIT
@pytest.mark.parametrize(
    ("triggers", "k1", "k2", "active"),
    [
        # Triggered at step 0 with length 2 and delay 1: active at steps 2 and 3.
        pytest.param([1, 0, 0, 0, 0, 0], 2, 1, [0, 0, 1, 1, 0, 0], id="after_a_delay"),
        pytest.param([1, 0, 0, 0, 0], 3, 0, [0, 1, 1, 1, 0], id="with_no_delay"),
        # Triggers at steps 0 and 1 overlap: active at steps 2, 3 and 4.
        pytest.param(
            [1, 1, 0, 0, 0, 0], 2, 1, [0, 0, 1, 1, 1, 0], id="triggered_again_extends"
        ),
        pytest.param([0, 0, 0, 0], 2, 1, [0, 0, 0, 0], id="never_triggered"),
    ],
)
def test_a_memory_is_active_for_k1_steps_after_a_delay_of_k2(
    triggers: list[int], k1: int, k2: int, active: list[int]
) -> None:
    pattern = np.uint32(((1 << k1) - 1) << k2)
    r = feature_network(1, is_mem=True, pulse_pattern=pattern)

    seen = [
        float(r.predict(np.array([t], f32), keep=True).outputs[0]) for t in triggers
    ]

    assert seen == active


@FEATURE
@UNIT_INIT
def test_one_policy_serves_a_pattern_and_a_memory_side_by_side() -> None:
    """Two feature units read the same input; `is_mem` alone tells them apart."""
    policies = feature_policies()
    model = support.topology(
        lambda m, x: (m.pattern(x), m.memory(x)),
        pattern=feature_layer(policies, is_mem=False, thresh=1.0),
        memory=feature_layer(policies, is_mem=True, pulse_pattern=np.uint32(0b1)),
    )
    r = support.Runner(support.network(model, input_shape=(1,)))

    seen = [r.predict(np.array([t], f32), keep=True).outputs for t in (1, 0, 0)]

    assert [float(pattern[0]) for pattern, _ in seen] == [1, 0, 0]  # with its input
    assert [float(memory[0]) for _, memory in seen] == [0, 1, 0]  # one step after
