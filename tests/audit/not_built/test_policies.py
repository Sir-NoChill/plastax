"""Domain: fields, policies made with `@px.policy`, global state, a policy's random
numbers, the checks a network's policies pass when it is built, and initializers.

This is the domain's specification of what is not built: every test here is expected
to fail. It waits for the `PerformanceWarning` of a network with a `reset_global`;
for a run of the forward policies alone that leaves the step counter where it was
(`px.UnitsRef`, `px.Config`, `px.Phases`, `px.Writes`, `Units.with_policies`); and
for the initial values of a layer's other fields (`Dense(field_init=)`,
`Dense(unit_field_init=)`, `px.policies.SumThenActivate`).

The policies, the global state and the one-layer network are those of
`tests/audit/test_policies.py`. Matrices are destinations by sources.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
from plastax.layers import Dense

from .. import support
from ..nets import KEY, W34, X4
from ..test_policies import (
    Counting,
    CountResets,
    Globals,
    OutputsResets,
    Params,
    Scaled,
    f32,
    single,
)


# --------------------------------------------------------------------------- #
# Global state: `reset_global`, and the step counter
# --------------------------------------------------------------------------- #
@pytest.mark.not_built("the PerformanceWarning of a network with a `reset_global`")
def test_reset_global_warns_when_the_network_is_built() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        single(Scaled()).build(KEY, globals=Globals(hp=Params()))

    net = single(OutputsResets(), reset_global=CountResets())
    with pytest.warns(px.PerformanceWarning, match="reset_global"):
        net.build(KEY, globals=Counting(hp=Params()))


@pytest.mark.not_built(
    "px.UnitsRef", "px.Config", "px.Phases", "px.Writes", "Units.with_policies"
)
def test_a_forward_only_run_does_not_advance_the_step_counter() -> None:
    policy = Scaled()
    out = px.UnitsRef("out")
    passes = px.policies.PassThroughBackward()
    model = support.topology(
        lambda m, x: m.fc(x).with_policies(forward=policy, backward=passes).bind(out),
        fc=Dense(3, bias=False, init=px.init.array(W34)),
    )
    r = support.Runner(
        support.network(model, input_shape=(4,)), globals=Globals(hp=Params())
    )
    r.step(X4, np.zeros(3, f32))
    before = int(r.field(policy.step_seen, out)[0])

    r.predict(X4)  # the forward policies only, their writes discarded
    r.step(X4, np.zeros(3, f32))

    assert int(r.field(policy.step_seen, out)[0]) == before + 1


# --------------------------------------------------------------------------- #
# The initial values of a layer's other fields
# --------------------------------------------------------------------------- #
# Fields with no policy behind them, set only when the network is built.
SIGN = px.ConnField[f32]("sign", default=0.0)
LOG_STEP = px.ConnField[f32]("log_step", default=0.0)
TAG = px.ConnField[np.int32]("tag", default=0)
BIAS_TOWARD = px.UnitField[f32]("bias_toward", default=0.0)


@dataclasses.dataclass(frozen=True)
class Rates:
    alpha_init: float = 0.01


@px.globals
class WithRates:
    hp: Rates


def sign_of_the_weight(g: Any, w: Any) -> dict[Any, Any]:
    return {SIGN: jnp.sign(w)}


def log_of_a_hyperparameter(g: Any, w: Any) -> dict[Any, Any]:
    return {LOG_STEP: jnp.log(g.hp.alpha_init)}


@pytest.mark.open_question(
    "A connection policy set's `init=` was removed with the sets. `field_init=` on the "
    "layer is the placeholder `docs/design/sketches/imprinting_learner.py` uses; where "
    "the initial values of a connection's other fields are written is to be decided."
)
@pytest.mark.not_built("Dense(field_init=)", "px.Config", "px.policies.SumThenActivate")
@pytest.mark.parametrize(
    ("field_init", "field", "expected"),
    [
        pytest.param({TAG: 7, LOG_STEP: -2.0}, TAG, lambda w: 7, id="a_fixed_value"),
        pytest.param(
            {TAG: 7, LOG_STEP: -2.0}, LOG_STEP, lambda w: -2.0, id="another_beside_it"
        ),
        pytest.param({TAG: 7}, LOG_STEP, lambda w: 0.0, id="left_out_its_default"),
        pytest.param(sign_of_the_weight, SIGN, np.sign, id="from_the_drawn_weight"),
        pytest.param(
            log_of_a_hyperparameter,
            LOG_STEP,
            lambda w: np.log(0.05),
            id="from_a_hyperparameter",
        ),
    ],
)
def test_field_init_gives_a_connections_other_fields_their_first_values(
    field_init: Any, field: Any, expected: Callable[[np.ndarray], Any]
) -> None:
    fc = Dense(
        3, bias=False, init=px.init.array(W34), field_init=field_init, **support.fixed()
    )
    model = support.topology(lambda m, x: m.fc(x), fc=fc)
    net = support.network(model, input_shape=(4,))
    r = support.Runner(net, globals=WithRates(hp=Rates(alpha_init=0.05)))

    weights = r.conn_field(fc, px.WEIGHT)
    support.close(r.conn_field(fc, field), np.full(12, expected(weights), field.dtype))
    support.close(r.weights(fc), W34)  # the weight still comes from the layer


@pytest.mark.open_question(
    "The sketches' feature units need initial unit fields (a threshold per unit). "
    "This was `px.policies.Unit(init=...)`, a guess, and the sets are removed. "
    "`unit_field_init=` on the layer is a new guess, by analogy with `field_init=`; "
    "where a unit's initial field values are written is to be decided."
)
@pytest.mark.not_built("Dense(unit_field_init=)", "px.UnitsRef", "px.Config")
def test_unit_field_init_gives_a_layers_units_their_first_values() -> None:
    out = px.UnitsRef("out")
    p = px.policies
    fc = Dense(
        3,
        bias=False,
        backward=p.Backward(unit=p.PassThroughBackward()),
        unit_field_init={BIAS_TOWARD: 0.75},
    )
    model = support.topology(lambda m, x: m.fc(x).bind(out), fc=fc)
    r = support.Runner(support.network(model, input_shape=(4,)))

    support.close(r.field(BIAS_TOWARD, out), np.full(3, 0.75, f32))
