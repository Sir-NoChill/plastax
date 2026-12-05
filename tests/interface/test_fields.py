"""Fields: namespaced to a policy, shared between policies, read by another policy.

Design document section 3.4.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from jaxtyping import Array, Float

import plastax as px

from . import support

Scalar = Float[Array, ""]
f32 = np.float32

X = np.array([1.0, -2.0, 3.0, 0.5], np.float32)
W1 = (np.arange(12, dtype=np.float32).reshape(3, 4) - 5.0) / 10.0
W2 = np.array([[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]], np.float32)

# One module-level object, used by the policy that writes it and the one that reads it.
TRACE = px.UnitField[f32]("trace", default=0.0)


@px.policy
class Keeps(px.policies.ForwardUnitPolicy[Scalar, px.Globals]):
    """Outputs its sum and keeps `sign * sum` in a field of its own called `pre`."""

    combine = px.monoid.sum_
    sign: float = 1.0
    pre: px.UnitField[f32] = -7.0
    count: px.UnitField[np.int32] = 0
    seen: px.UnitField[np.bool_] = False

    def apply(self, u: px.UnitView, i: px.UnitIdx, g: px.Globals, acc: Scalar) -> Any:
        return px.UnitWrite.of(
            (px.ACTIVATION, acc),
            (self.pre, self.sign * acc),
            (self.count, u[self.count, i] + 1),
            (self.seen, True),
        )


@px.policy
class WritesTrace(px.policies.UpdateUnitPolicy[px.Globals]):
    """Writes the shared field, which it holds as an attribute: a network adds the
    fields its policies hold.
    """

    trace: px.UnitField[f32] = TRACE

    def update(self, u: px.UnitView, i: px.UnitIdx, g: px.Globals) -> Any:
        return px.UnitWrite.of((self.trace, 10.0 * u[px.ACTIVATION, i]))


@px.policy
class CopiesAnothersField(px.policies.UpdateUnitPolicy[px.Globals]):
    """Reads a field that belongs to another policy, handed to it as an attribute."""

    source: px.UnitField[f32]
    copy: px.UnitField[f32] = 0.0

    def update(self, u: px.UnitView, i: px.UnitIdx, g: px.Globals) -> Any:
        return px.UnitWrite.of((self.copy, u[self.source, i]))


def unit_halves(forward: Any, **more: Any) -> dict[str, Any]:
    """The unit halves a handle is given: `forward`, a pass-through backward, `more`."""
    return {
        "forward": forward,
        "backward": px.policies.PassThroughBackward(),
        **more,
    }


def two_groups(
    halves_a: dict[str, Any], halves_b: dict[str, Any]
) -> tuple[support.Runner, Any, Any]:
    """x -> fc1 (units with halves_a) -> fc2 (units with halves_b), after one forward
    pass.
    """
    a, b = px.UnitsRef("a"), px.UnitsRef("b")

    def call(m: Any, x: Any) -> Any:
        h = m.fc1(x).with_policies(**halves_a).bind(a)
        return m.fc2(h).with_policies(**halves_b).bind(b)

    model = support.topology(
        call,
        fc1=px.layers.Dense(3, bias=False, init=px.init.array(W1)),
        fc2=px.layers.Dense(2, bias=False, init=px.init.array(W2)),
    )
    r = support.Runner(support.network(model, input_shape=(4,)))
    r.predict(X, keep=True)
    return r, a, b


def test_two_policies_may_each_declare_a_field_of_the_same_name() -> None:
    plus, minus = Keeps(sign=1.0), Keeps(sign=-1.0)
    r, a, b = two_groups(unit_halves(plus), unit_halves(minus))

    assert plus.pre is not minus.pre
    support.close(r.field(plus.pre, a), W1 @ X)
    support.close(r.field(minus.pre, b), -(W2 @ W1 @ X))


def test_field_keeps_its_default_where_its_policy_does_not_run() -> None:
    plus, minus = Keeps(sign=1.0), Keeps(sign=-1.0)
    r, a, b = two_groups(unit_halves(plus), unit_halves(minus))

    # `plus` runs on group a only, so its field is untouched on group b.
    support.close(r.field(plus.pre, b), np.full(2, -7.0, f32))
    support.close(r.field(minus.pre, a), np.full(3, -7.0, f32))


def test_fields_keep_their_declared_type() -> None:
    keeps = Keeps()
    r, a, _ = two_groups(unit_halves(keeps), unit_halves(Keeps()))
    r.predict(X, keep=True)

    count, seen = r.field(keeps.count, a), r.field(keeps.seen, a)
    assert count.dtype == np.int32
    assert seen.dtype == np.bool_
    np.testing.assert_array_equal(count, [2, 2, 2])  # two forward passes were kept
    assert seen.all()


def test_shared_field_is_one_column_for_every_policy_that_uses_it() -> None:
    reader = CopiesAnothersField(source=TRACE)
    with_trace = unit_halves(px.policies.SumThenActivate(), update=WritesTrace())
    a = px.UnitsRef("a")
    fc = px.layers.Dense(3, bias=False, init=px.init.array(W1))
    model = support.topology(
        lambda m, x: m.fc(x).with_policies(**with_trace).bind(a), fc=fc
    )
    r = support.Runner(support.network(model, input_shape=(4,)))
    r.step(X, np.zeros(3, f32))

    assert reader.source is TRACE
    support.close(r.field(TRACE, a), 10.0 * (W1 @ X))


def test_policy_reads_another_policys_field_passed_to_it() -> None:
    """Pass the field when only the other policy's state is needed."""
    keeps = Keeps(sign=3.0)
    copier = CopiesAnothersField(source=keeps.pre)
    a = px.UnitsRef("a")
    fc = px.layers.Dense(3, bias=False, init=px.init.array(W1))
    model = support.topology(
        lambda m, x: m.fc(x).with_policies(**unit_halves(keeps, update=copier)).bind(a),
        fc=fc,
    )
    r = support.Runner(support.network(model, input_shape=(4,)))
    r.step(X, np.zeros(3, f32))

    support.close(r.field(copier.copy, a), 3.0 * (W1 @ X))


@pytest.mark.open_question(
    "`ActivationBackward(forward=...)`, a backward half that held the forward half and "
    "called its activation's derivative, was removed: the backward half is now passed "
    "the field `pre` and the activation. Whether a policy may still be passed to "
    "another for its behaviour, and what shows it, is to be decided."
)
def test_policy_uses_another_policys_behaviour_passed_to_it() -> None:
    """Pass the policy when its behaviour is needed: the backward policy calls the
    forward policy's activation derivative.
    """
    p = px.policies
    tanh = px.activations.tanh
    forward = p.SumThenActivate(activation=tanh)
    backward = p.ActivationBackward(pre=forward.pre, activation=tanh)
    hidden = px.UnitsRef("hidden")
    fc1 = px.layers.Dense(3, bias=False, init=px.init.array(W1))
    fc2 = px.layers.Dense(2, bias=False, init=px.init.array(W2))
    model = support.topology(
        lambda m, x: m.fc2(
            m.fc1(x).with_policies(forward=forward, backward=backward).bind(hidden)
        ),
        fc1=fc1,
        fc2=fc2,
    )
    r = support.Runner(support.network(model, input_shape=(4,)))
    target = np.array([0.5, -1.0], f32)
    r.step(X, target)

    z = W1 @ X
    seed = W2 @ np.tanh(z) - target
    support.close(r.field(forward.pre, hidden), z)
    support.close(r.field(p.GRAD, hidden), (W2.T @ seed) * (1 - np.tanh(z) ** 2))
