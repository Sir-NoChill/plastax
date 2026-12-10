"""`@px.globals`, `px.Globals` and a policy's `self.rng(g, element)`.

Design document section 3.5. Global state is the user's values and two the framework
keeps: `g.step`, the number of steps completed, and `g.seed`, the network's seed. A
policy made with `@px.policy` draws random numbers from a stream of its own, for an
element and a step.
"""

from __future__ import annotations

import dataclasses
import types
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, Dense, Units

KEY = jax.random.key(0)
f32 = np.float32
UNITS = 256
X = np.array([1.0, -2.0, 3.0, 0.5], f32)
W = (np.arange(12, dtype=f32).reshape(3, 4) - 5.0) / 10.0

# Appended to each time `Scaled.apply` is traced. A compiled step does not run it again.
TRACES: list[str] = []


@dataclasses.dataclass(frozen=True)
class Params:
    scale: float = 2.0


@px.globals
class Globals:
    hp: Params


@px.globals
class Counting:
    hp: Params
    resets: int = 0


class WeightedSum(px.policies.ForwardConnPolicy):
    def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]


class Summed(px.policies.ForwardUnitPolicy):
    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


@px.policy
class Scaled(px.policies.ForwardUnitPolicy):
    """Outputs hp.scale * factor * sum, and notes the step it ran in."""

    combine = px.monoid.sum_
    factor: float = 1.0
    step_seen: px.UnitField[np.int32] = -1

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        TRACES.append("apply")
        return px.UnitWrite.of(
            (px.ACTIVATION, g.hp.scale * self.factor * acc), (self.step_seen, g.step)
        )


class CountResets(px.policies.ResetGlobalPolicy):
    def reset(self, g: Any) -> Any:
        return dataclasses.replace(g, resets=g.resets + 1)


def network(unit: Any, features: int = 3, **attributes: Any) -> type[px.Network[Any]]:
    """x -> one Dense layer of `features` units whose forward unit half is `unit`."""
    init = {"init": px.init.array(W)} if features == 3 else {}

    class Topology(pxl.Module):
        def setup(self) -> None:
            self.fc = Dense(
                features, bias=False, forward=px.policies.Forward(unit=unit), **init
            )

        def __call__(self, x: Units) -> Units:
            return self.fc(x)

    fields = {
        "topology": Topology(),
        "input_shape": (4,),
        "forward": px.policies.Forward(conn=WeightedSum(), unit=Summed()),
        **attributes,
    }
    return type("Net", (px.Network,), fields)


def run(net: Any, globals: Any, steps: int = 1) -> tuple[Any, list[Any]]:
    """Build and step a network; the static and the state after each step."""
    static, state = net.build(KEY, globals=globals)
    step = px.make_step(net, static)
    states = []
    for _ in range(steps):
        state = step(state, px.StepInputs(inputs=jnp.asarray(X), targets=None)).state
        # Copied out: the next step consumes the state.
        states.append(
            types.SimpleNamespace(
                units={name: np.asarray(col) for name, col in state.units.items()},
                globals_=jax.tree.map(np.asarray, state.globals_),
                step=int(state.step),
            )
        )
    return static, states


def column(static: Any, state: Any, field: Any) -> np.ndarray:
    start, stop = static.layout.unit_runs[0]
    return np.asarray(state.units[field.name])[start:stop]


# --------------------------------------------------------------------------- #
# The class
# --------------------------------------------------------------------------- #
def test_the_plain_global_state_has_a_step_and_a_seed() -> None:
    g = px.Globals()

    assert int(g.step) == 0 and g.seed == 0
    # The step is a value of the compiled step; the seed is fixed.
    assert len(jax.tree_util.tree_leaves(g)) == 1


def test_a_class_of_globals_takes_the_users_values() -> None:
    g = Globals(hp=Params(scale=3.0))

    assert g.hp.scale == 3.0 and int(g.step) == 0
    # The dataclass named in the annotation is read as its fields.
    assert len(jax.tree_util.tree_leaves(g)) == 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        g.hp = Params()  # type: ignore[misc]


def test_step_and_seed_are_the_frameworks_names() -> None:
    with pytest.raises(TypeError, match="declares step, which the framework keeps"):

        @px.globals
        class Mine:
            step: int = 0


# --------------------------------------------------------------------------- #
# In a network
# --------------------------------------------------------------------------- #
def test_a_policy_reads_a_hyperparameter_from_the_globals() -> None:
    policy = Scaled(factor=0.5)
    static, (state,) = run(network(policy), Globals(hp=Params(scale=4.0)))

    np.testing.assert_allclose(
        column(static, state, px.ACTIVATION), 4.0 * 0.5 * (W @ X), rtol=1e-5
    )


def test_changing_a_hyperparameter_does_not_compile_the_step_again() -> None:
    policy = Scaled()
    net = network(policy)
    static, first = net.build(KEY, globals=Globals(hp=Params(scale=2.0)))
    _, second = net.build(KEY, globals=Globals(hp=Params(scale=-3.0)))
    step = px.make_step(net, static)
    inputs = px.StepInputs(inputs=jnp.asarray(X), targets=None)

    one = step(first, inputs).state
    traced = len(TRACES)
    other = step(second, inputs).state

    assert len(TRACES) == traced  # the same compiled step
    np.testing.assert_allclose(
        column(static, other, px.ACTIVATION),
        -1.5 * column(static, one, px.ACTIVATION),
        rtol=1e-5,
    )


def test_the_step_counter_is_the_number_of_steps_completed() -> None:
    policy = Scaled()
    static, states = run(network(policy), Globals(hp=Params()), steps=3)

    # A policy called during a step reads the number completed before it.
    seen = [int(column(static, state, policy.step_seen)[0]) for state in states]
    assert seen == [0, 1, 2]
    assert [int(state.globals_.step) for state in states] == [1, 2, 3]
    assert [int(state.step) for state in states] == [1, 2, 3]


def test_the_seed_is_the_networks() -> None:
    static, (state,) = run(
        network(Scaled(), config=px.Config(seed=41)), Globals(hp=Params())
    )

    assert state.globals_.seed == 41


def test_reset_global_returns_a_new_global_state_and_the_step_goes_on() -> None:
    net = network(Scaled(), reset_global=CountResets())

    _, states = run(net, Counting(hp=Params()), steps=3)

    assert [int(state.globals_.resets) for state in states] == [1, 2, 3]
    assert [int(state.globals_.step) for state in states] == [1, 2, 3]


def test_a_network_with_other_globals_runs_as_before() -> None:
    @px.policy
    class Plain(px.policies.ForwardUnitPolicy):
        combine = px.monoid.sum_

        def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
            return px.UnitWrite.of((px.ACTIVATION, g["gain"] * acc))

    static, (state,) = run(network(Plain()), {"gain": 2.0})

    np.testing.assert_allclose(
        column(static, state, px.ACTIVATION), 2.0 * (W @ X), rtol=1e-5
    )
    assert int(state.step) == 1


# --------------------------------------------------------------------------- #
# Random numbers
# --------------------------------------------------------------------------- #
@px.policy
class Draws(px.policies.ForwardUnitPolicy):
    """Writes two uniform draws and a normal draw for its unit, each step."""

    combine = px.monoid.sum_
    tag: int = 0
    first: px.UnitField[f32] = -1.0
    second: px.UnitField[f32] = -1.0
    normal: px.UnitField[f32] = 0.0
    again: px.UnitField[f32] = -1.0

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        rng = self.rng(g, i)
        return px.UnitWrite.of(
            (px.ACTIVATION, acc),
            (self.first, rng.uniform()),
            (self.second, rng.uniform()),
            (self.normal, rng.normal()),
            # Asked for again, the stream starts again.
            (self.again, self.rng(g, i).uniform()),
        )


def draws(policy: Draws, *, seed: int = 0, steps: int = 1) -> dict[str, np.ndarray]:
    net = network(policy, features=UNITS, config=px.Config(seed=seed))
    static, states = run(net, px.Globals(), steps=steps)
    return {
        name: column(static, states[-1], getattr(policy, name))
        for name in ("first", "second", "normal", "again")
    }


def test_draws_are_uniform_and_normal() -> None:
    drawn = draws(Draws())

    assert drawn["first"].min() >= 0.0 and drawn["first"].max() < 1.0
    assert 0.4 < drawn["first"].mean() < 0.6
    assert abs(drawn["normal"].mean()) < 0.25 and 0.8 < drawn["normal"].std() < 1.2


def test_draws_replay_exactly_for_the_same_seed() -> None:
    np.testing.assert_array_equal(
        draws(Draws(), seed=3)["first"], draws(Draws(), seed=3)["first"]
    )


def test_draws_differ_between_seeds_steps_elements_and_draws() -> None:
    base = draws(Draws(), seed=3)

    assert not np.array_equal(base["first"], draws(Draws(), seed=4)["first"])
    assert not np.array_equal(base["first"], draws(Draws(), seed=3, steps=2)["first"])
    assert len(np.unique(base["first"])) > 0.99 * UNITS
    assert not np.array_equal(base["first"], base["second"])


def test_asking_again_starts_the_stream_again() -> None:
    drawn = draws(Draws())

    np.testing.assert_array_equal(drawn["again"], drawn["first"])


def test_two_policies_have_streams_of_their_own() -> None:
    assert not np.array_equal(
        draws(Draws(tag=0))["first"], draws(Draws(tag=1))["first"]
    )
    # Two made alike are one policy, and draw the same numbers.
    np.testing.assert_array_equal(
        draws(Draws(tag=1))["first"], draws(Draws(tag=1))["first"]
    )


def test_drawing_needs_the_frameworks_globals() -> None:
    net = network(Draws(), features=UNITS)

    with pytest.raises(BuildError, match=r"rng\(g, element\) draws from the network"):
        net.build(KEY, globals={"gain": 1.0})
