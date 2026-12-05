"""`@px.policy`: a policy as a class of typed attributes, and a value.

Design document section 3.4. An annotated attribute is a static value or a field. A
field written with a number is the policy's own, named by the policy; one written with
no value is handed to it. Two policies made alike are equal and share their fields. A
network adds the fields its policies hold, its own and its layers'.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, Dense, Units
from plastax.phases._scopes import phase_scopes

KEY = jax.random.key(0)
f32 = np.float32
X = np.array([1.0, -2.0, 3.0, 0.5], f32)
W1 = (np.arange(12, dtype=f32).reshape(3, 4) - 5.0) / 10.0
W2 = np.array([[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]], f32)

# One module-level object, for the policies that share it.
TRACE = px.UnitField[f32]("trace", default=0.0)
AGE = px.ConnField[np.int32]("age", default=0)


class WeightedSum(px.policies.ForwardConnPolicy):
    def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]


class Summed(px.policies.ForwardUnitPolicy):
    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


@px.policy
class Keeps(px.policies.ForwardUnitPolicy):
    """Outputs its sum and keeps `sign * sum` in a field of its own called `pre`."""

    combine = px.monoid.sum_
    sign: float = 1.0
    pre: px.UnitField[f32] = -7.0
    count: px.UnitField[np.int32] = 0

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of(
            (px.ACTIVATION, acc),
            (self.pre, self.sign * acc),
            (self.count, u[self.count, i] + 1),
        )


@px.policy
class Copies(px.policies.UpdateUnitPolicy):
    """Reads a field handed to it and writes it to a field of its own."""

    source: px.UnitField[f32]
    copy: px.UnitField[f32] = 0.0

    def update(self, u: Any, i: Any, g: Any) -> px.UnitWrite:
        return px.UnitWrite.of((self.copy, u[self.source, i]))


@px.policy
class Ages(px.policies.PruneConnPolicy):
    """A connection policy: a static limit, and a connection field handed to it."""

    limit: int
    age: px.ConnField[np.int32] = AGE

    def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[self.age, cid] > self.limit


# --------------------------------------------------------------------------- #
# The constructor
# --------------------------------------------------------------------------- #
def test_a_static_attribute_is_an_argument_with_its_default() -> None:
    assert Keeps().sign == 1.0
    assert Keeps(sign=-2.0).sign == -2.0
    assert Keeps(-2.0).sign == -2.0  # by position, in the order written


def test_a_policy_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        Keeps().sign = 3.0  # type: ignore[misc]


def test_an_attribute_with_no_value_is_required() -> None:
    with pytest.raises(TypeError, match="source"):
        Copies()  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="limit"):
        Ages()  # type: ignore[call-arg]


def test_an_attribute_that_is_not_annotated_is_left_alone() -> None:
    assert Keeps.combine is px.monoid.sum_
    with pytest.raises(TypeError):
        Keeps(combine=px.monoid.max_)  # type: ignore[call-arg]


# --------------------------------------------------------------------------- #
# Fields
# --------------------------------------------------------------------------- #
def test_a_field_written_with_a_number_is_the_policys_own() -> None:
    keeps = Keeps()

    assert isinstance(keeps.pre, px.UnitField)
    assert keeps.pre.dtype == np.float32 and keeps.pre.default == f32(-7.0)
    assert keeps.count.dtype == np.int32 and keeps.count.default == 0
    # Named by the policy and the attribute.
    assert keeps.pre.name.endswith("Keeps(sign=1.0).pre")
    assert "test_policy_decorator" in keeps.pre.name


def test_two_policies_may_each_have_a_field_of_one_name() -> None:
    plus, minus = Keeps(sign=1.0), Keeps(sign=-1.0)

    assert plus.pre != minus.pre and plus.pre.name != minus.pre.name
    assert plus.pre != plus.count


def test_a_field_handed_to_a_policy_is_that_field() -> None:
    keeps = Keeps()
    copies = Copies(source=keeps.pre)

    assert copies.source is keeps.pre
    assert Copies(source=TRACE).source is TRACE
    # Named by what it was handed, too.
    assert Copies(source=TRACE).copy != copies.copy


def test_a_field_attribute_may_default_to_a_field() -> None:
    assert Ages(limit=3).age is AGE
    mine = px.ConnField[np.int32]("mine")
    assert Ages(3, mine).age is mine


def test_a_field_of_its_own_may_be_replaced_by_one_handed_in() -> None:
    assert Keeps(pre=TRACE).pre is TRACE


def test_a_policy_lists_the_fields_it_holds() -> None:
    keeps = Keeps()
    copies = Copies(source=keeps.pre)

    assert keeps.unit_fields == (keeps.pre, keeps.count)
    assert keeps.conn_fields == ()
    assert copies.unit_fields == (keeps.pre, copies.copy)
    assert Ages(limit=3).conn_fields == (AGE,)
    assert Ages(limit=3).unit_fields == ()


# --------------------------------------------------------------------------- #
# A policy is a value
# --------------------------------------------------------------------------- #
def test_two_policies_made_alike_are_equal_and_share_their_fields() -> None:
    one, other = Keeps(sign=2.0), Keeps(sign=2.0)

    assert one is not other
    assert one == other and hash(one) == hash(other)
    assert one.pre == other.pre
    assert one != Keeps(sign=3.0)
    assert Copies(source=TRACE) == Copies(source=TRACE)
    assert Copies(source=TRACE) != Copies(source=one.pre)


def test_a_policy_of_another_class_is_never_equal() -> None:
    @px.policy
    class Other(px.policies.ForwardUnitPolicy):
        combine = px.monoid.sum_
        sign: float = 1.0

    assert Other() != Keeps()


# --------------------------------------------------------------------------- #
# What is refused
# --------------------------------------------------------------------------- #
def test_a_class_with_its_own_init_is_refused() -> None:
    with pytest.raises(BuildError, match="defines `__init__`"):

        @px.policy
        class Written:
            def __init__(self) -> None:
                pass


def test_a_field_attribute_given_the_wrong_field_is_refused() -> None:
    with pytest.raises(BuildError, match="source is declared as UnitField"):
        Copies(source=AGE)  # a connection field
    with pytest.raises(BuildError, match="source is declared as UnitField"):
        Copies(source=px.UnitField[np.int32]("whole"))  # another type


def test_a_field_attribute_given_a_bad_default_is_refused() -> None:
    with pytest.raises(BuildError, match="neither a field nor a default"):
        Keeps(count=0.5)  # type: ignore[arg-type]


def test_a_static_attribute_that_cannot_be_hashed_is_refused() -> None:
    with pytest.raises(BuildError, match="cannot be hashed"):
        Keeps(sign=np.ones(2))  # type: ignore[arg-type]


def test_a_required_attribute_after_one_with_a_default_is_refused() -> None:
    with pytest.raises(BuildError, match="comes before"):

        @px.policy
        class Backwards:
            rate: float = 0.1
            source: px.UnitField[f32]


def test_an_annotation_that_cannot_be_read_is_refused() -> None:
    with pytest.raises(BuildError, match="cannot read the annotations"):

        @px.policy
        class Unknown:
            rate: NotAName  # type: ignore[name-defined]  # noqa: F821


# --------------------------------------------------------------------------- #
# Inheritance
# --------------------------------------------------------------------------- #
def test_a_policy_made_from_another_has_its_attributes_first() -> None:
    @px.policy
    class KeepsMore(Keeps):
        extra: px.UnitField[f32] = 0.0
        gain: float = 2.0

    more = KeepsMore(sign=-1.0, gain=3.0)

    assert (more.sign, more.gain) == (-1.0, 3.0)
    assert more.unit_fields == (more.pre, more.count, more.extra)
    assert "KeepsMore(sign=-1.0, gain=3.0).pre" in more.pre.name
    assert more.pre != Keeps(sign=-1.0).pre


# --------------------------------------------------------------------------- #
# In a network
# --------------------------------------------------------------------------- #
def network(first: Any, second: Any, **attributes: Any) -> type[px.Network[None]]:
    """x -> fc1 (3 units, forward unit half `first`) -> fc2 (2 units, `second`)."""

    def halves(unit: Any) -> dict[str, Any]:
        return {} if unit is None else {"forward": px.policies.Forward(unit=unit)}

    class Topology(pxl.Module):
        def setup(self) -> None:
            self.fc1 = Dense(3, bias=False, init=px.init.array(W1), **halves(first))
            self.fc2 = Dense(2, bias=False, init=px.init.array(W2), **halves(second))

        def __call__(self, x: Units) -> Units:
            return self.fc2(self.fc1(x))

    fields = {
        "topology": Topology(),
        "input_shape": (4,),
        "forward": px.policies.Forward(conn=WeightedSum(), unit=Summed()),
        **attributes,
    }
    return type("Net", (px.Network,), fields)


def stepped(net: type[px.Network[None]], steps: int = 1) -> tuple[Any, Any]:
    static, state = net.build(KEY)
    step = px.make_step(net, static)
    for _ in range(steps):
        state = step(state, px.StepInputs(inputs=jnp.asarray(X), targets=None)).state
    return static, state


def column(static: Any, state: Any, field: Any, block: int) -> np.ndarray:
    start, stop = static.layout.unit_runs[block]
    return np.asarray(state.units[field.name])[start:stop]


def test_a_network_adds_the_fields_of_its_layers_policies() -> None:
    plus, minus = Keeps(sign=1.0), Keeps(sign=-1.0)
    net = network(plus, minus)

    static, state = stepped(net)

    assert net.extra_unit_fields == ()  # the user listed nothing
    assert {plus.pre, plus.count, minus.pre, minus.count} <= set(static.unit_fields)
    np.testing.assert_allclose(column(static, state, plus.pre, 0), W1 @ X, rtol=1e-5)
    np.testing.assert_allclose(
        column(static, state, minus.pre, 1), -(W2 @ W1 @ X), rtol=1e-5
    )


def test_a_field_keeps_its_default_where_its_policy_does_not_run() -> None:
    plus, minus = Keeps(sign=1.0), Keeps(sign=-1.0)
    static, state = stepped(network(plus, minus))

    np.testing.assert_array_equal(column(static, state, plus.pre, 1), -7.0)
    np.testing.assert_array_equal(column(static, state, minus.pre, 0), -7.0)


def test_a_field_keeps_its_type_in_the_state() -> None:
    keeps = Keeps()
    static, state = stepped(network(keeps, None), steps=2)

    count = column(static, state, keeps.count, 0)
    assert count.dtype == np.int32
    np.testing.assert_array_equal(count, [2, 2, 2])


def test_a_network_adds_the_fields_of_its_own_policies() -> None:
    keeps = Keeps(sign=3.0)
    net = network(
        None, None, forward=px.policies.Forward(conn=WeightedSum(), unit=keeps)
    )

    static, state = stepped(net)

    assert keeps.pre in net.resolved().unit_fields
    np.testing.assert_allclose(
        column(static, state, keeps.pre, 0), 3.0 * (W1 @ X), rtol=1e-5
    )


def test_a_policy_reads_the_field_of_another_that_was_handed_to_it() -> None:
    keeps = Keeps(sign=3.0)
    copies = Copies(source=keeps.pre)
    net = network(keeps, None, update=px.policies.Update(unit=copies))

    static, state = stepped(net)

    np.testing.assert_allclose(
        column(static, state, copies.copy, 0), 3.0 * (W1 @ X), rtol=1e-5
    )


def test_a_field_listed_and_held_is_one_column() -> None:
    net = network(Keeps(pre=TRACE), None, extra_unit_fields=(TRACE,))

    static, _ = net.build(KEY)

    assert [field.name for field in static.unit_fields].count("trace") == 1


def test_two_different_fields_of_one_name_are_refused() -> None:
    other = px.UnitField[f32]("trace", default=1.0)
    net = network(Keeps(pre=TRACE), Keeps(sign=2.0, pre=other))

    with pytest.raises(BuildError, match="Two different fields are named 'trace'"):
        net.build(KEY)


def test_two_layers_given_policies_made_alike_are_one_policy() -> None:
    alike = network(Keeps(sign=2.0), Keeps(sign=2.0))
    apart = network(Keeps(sign=2.0), Keeps(sign=-2.0))

    def forward_unit_policies(net: type[px.Network[None]]) -> int:
        static, _ = net.build(KEY)
        return len(phase_scopes(net, static).forward.units)

    # The network's own, which the input units keep, and the layers'.
    assert forward_unit_policies(alike) == 2
    assert forward_unit_policies(apart) == 3
