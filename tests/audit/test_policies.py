"""Domain: fields, policies made with `@px.policy`, global state, a policy's random
numbers, the checks a network's policies pass when it is built, and initializers.

A field is a column of unit state or of connection state, and which of the two is part
of what it is. The rule every test of a policy comes back to is that a policy is a
value: what it is made from says which fields are its own, which policy it is equal
to, and which random numbers it draws. Global state is the user's values and two the
framework keeps, `g.step` and `g.seed`.

The networks are small chains of `Dense` layers that sum, made with `nets.py` from the
policies of `policies.py`. Matrices are destinations by sources.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

import plastax as px
import plastax.init as init
import plastax.layers as pxl
from plastax.init import Distribution, FanMode, Fans, Initializer
from plastax.layers import BuildError, Dense

from . import nets, toy
from .nets import KEY, W23, W34, X4
from .policies import GRAD, Marks, Never, Sum, WeightedSum, Writes

f32 = np.float32
# One module-level object each, for the policies that share it.
TRACE = px.UnitField[f32]("trace", default=0.0)
AGE = px.ConnField[np.int32]("age", default=0)

# What refuses a field of the wrong kind. A user gets a `BuildError`. Under the test
# suite the run-time type checker (`--jaxtyping-packages`) reads the same annotations
# and refuses first.
WRONG_KIND = (BuildError, TypeCheckError)


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #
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
# Networks
# --------------------------------------------------------------------------- #
def chain(first: Any, second: Any, **attributes: Any) -> type[px.Network[Any]]:
    """x (4) -> fc1 (3 units, weights W34) -> fc2 (2 units, weights W23).

    `first` and `second` are the layers' forward unit halves; None leaves a layer
    with the network's, which sums.
    """

    def halves(unit: Any) -> dict[str, Any]:
        return {} if unit is None else {"forward": px.policies.Forward(unit=unit)}

    topology = nets.chain(
        fc1=nets.dense(W34, **halves(first)), fc2=nets.dense(W23, **halves(second))
    )
    return nets.network(topology, (4,), **attributes)


def single(unit: Any, features: int = 3, **attributes: Any) -> type[px.Network[Any]]:
    """x (4) -> fc, `features` units whose forward unit half is `unit`.

    With 3 units the weights are W34; with another number they are drawn.
    """
    drawn = {"init": px.init.array(W34)} if features == 3 else {}
    fc = Dense(features, bias=False, forward=px.policies.Forward(unit=unit), **drawn)
    return nets.network(nets.chain(fc=fc), (4,), **attributes)


# --------------------------------------------------------------------------- #
# A field: its kind, its name, its type and its default
# --------------------------------------------------------------------------- #
def test_a_field_is_written_with_its_kind_its_name_and_its_type() -> None:
    grad = px.UnitField[np.float32]("grad", default=0.5)
    age = px.ConnField("age", np.int32, default=3)

    assert type(grad) is px.UnitField and type(age) is px.ConnField
    assert (grad.name, grad.dtype, grad.default) == ("grad", np.dtype(f32), f32(0.5))
    assert (age.name, age.dtype, age.default) == ("age", np.dtype(np.int32), 3)
    assert repr(px.UnitField[np.float32]("grad")) == (
        "UnitField[float32]('grad', default=np.float32(0.0))"
    )
    # The type in the subscript or as an argument: the same field either way.
    assert px.UnitField[np.float32]("grad") == px.UnitField("grad", np.float32)
    assert hash(px.UnitField[np.float32]("grad")) == hash(
        px.UnitField("grad", np.float32)
    )
    # The kind is part of the field, and the engine's columns have theirs.
    assert px.UnitField[np.float32]("x") != px.ConnField[np.float32]("x")
    for field in (px.ACTIVATION, px.LEVEL, px.PRUNED):
        assert type(field) is px.UnitField
    for field in (px.WEIGHT, px.FROM_ID, px.TO_ID, px.DEAD):
        assert type(field) is px.ConnField
    # Subscripted with something that is not a concrete type, it is an annotation
    # still: nothing is built.
    unit_field: Any = px.UnitField
    for item in (Any, np.generic, np.floating):
        assert not isinstance(unit_field[item], px.UnitField)
        assert unit_field[item].__origin__ is px.UnitField


@pytest.mark.parametrize(
    ("dtype", "given", "default"),
    [
        pytest.param(np.float32, {}, 0.0, id="float_left_out"),
        pytest.param(np.int32, {}, 0, id="int_left_out"),
        pytest.param(np.bool_, {}, False, id="bool_left_out"),
        pytest.param(np.complex64, {}, 0j, id="complex_left_out"),
        pytest.param(np.float32, {"default": 1}, 1.0, id="an_int_given_for_a_float"),
    ],
)
def test_a_default_is_the_zero_of_the_type_or_the_value_given_in_that_type(
    dtype: Any, given: dict[str, Any], default: Any
) -> None:
    field = px.ConnField("x", dtype, **given)

    assert field.default == default
    assert field.default.dtype == np.dtype(dtype)


def test_a_field_is_read_and_written_only_through_the_views_of_its_kind() -> None:
    unit: Any = px.UnitField[np.float32]("seen")
    conn: Any = px.ConnField[np.float32]("mark")
    columns = {"seen": jnp.zeros(3), "mark": jnp.zeros(3)}
    zero: Any = jnp.int32(0)

    assert px.UnitView(columns)[unit, zero] == 0.0
    assert px.ConnView(columns)[conn, zero] == 0.0
    assert set(px.UnitWrite.of((unit, 1.0)).fields) == {"seen"}
    assert set(px.ConnWrite.of((conn, 1.0)).fields) == {"mark"}
    crossed: list[Callable[[], Any]] = [
        lambda: px.UnitView(columns)[conn, zero],
        lambda: px.UnitView(columns).gather(conn, jnp.arange(2)),
        lambda: px.ConnView(columns)[unit, zero],
        lambda: px.UnitWrite.of((conn, 1.0)),
        lambda: px.ConnWrite.of((unit, 1.0)),
    ]
    for through_the_other_kind in crossed:
        with pytest.raises(WRONG_KIND):
            through_the_other_kind()


# --------------------------------------------------------------------------- #
# `@px.policy`: a class of typed attributes, and a value
# --------------------------------------------------------------------------- #
def test_an_annotated_attribute_is_an_argument_of_the_constructor() -> None:
    assert Keeps().sign == 1.0
    assert Keeps(sign=-2.0).sign == -2.0
    assert Keeps(-2.0).sign == -2.0  # by position, in the order written
    # An attribute that is not annotated is left alone.
    assert Keeps.combine is px.monoid.sum_

    # A policy made from another has that one's attributes first, then its own.
    @px.policy
    class KeepsMore(Keeps):
        extra: px.UnitField[f32] = 0.0
        gain: float = 2.0

    more = KeepsMore(sign=-1.0, gain=3.0)
    assert (more.sign, more.gain) == (-1.0, 3.0)
    assert more.unit_fields == (more.pre, more.count, more.extra)
    assert "KeepsMore(sign=-1.0, gain=3.0).pre" in more.pre.name
    assert more.pre != Keeps(sign=-1.0).pre


def test_a_field_attribute_is_the_policys_own_or_a_field_handed_to_it() -> None:
    keeps = Keeps()
    copies = Copies(source=keeps.pre)

    # Written with a number, it is the policy's own, with that default, named by the
    # module, the policy and the attribute.
    assert isinstance(keeps.pre, px.UnitField)
    assert keeps.pre.dtype == np.float32 and keeps.pre.default == f32(-7.0)
    assert keeps.count.dtype == np.int32 and keeps.count.default == 0
    assert keeps.pre.name.endswith("Keeps(sign=1.0).pre")
    assert "test_policies" in keeps.pre.name
    assert keeps.pre != keeps.count
    # So two policies may each have a field of one name.
    other = Keeps(sign=-1.0)
    assert keeps.pre != other.pre and keeps.pre.name != other.pre.name
    assert Copies(source=TRACE).copy != copies.copy  # named by what it was handed, too
    # Handed a field, in place of no value, of a default field or of its own, the
    # attribute is that field.
    assert copies.source is keeps.pre
    assert Ages(limit=3).age is AGE
    mine = px.ConnField[np.int32]("mine")
    assert Ages(3, mine).age is mine
    assert Keeps(pre=TRACE).pre is TRACE
    # A policy lists the fields it holds, of each kind.
    assert (keeps.unit_fields, keeps.conn_fields) == ((keeps.pre, keeps.count), ())
    assert copies.unit_fields == (keeps.pre, copies.copy)
    assert (Ages(limit=3).unit_fields, Ages(limit=3).conn_fields) == ((), (AGE,))


def test_two_policies_made_alike_are_equal_and_share_their_fields() -> None:
    one, other = Keeps(sign=2.0), Keeps(sign=2.0)

    assert one is not other
    assert one == other and hash(one) == hash(other)
    assert one.pre == other.pre
    assert one != Keeps(sign=3.0)
    assert Copies(source=TRACE) == Copies(source=TRACE)
    assert Copies(source=TRACE) != Copies(source=one.pre)

    # A policy of another class is never equal.
    @px.policy
    class Other(px.policies.ForwardUnitPolicy):
        combine = px.monoid.sum_
        sign: float = 1.0

    assert Other() != Keeps()


# --------------------------------------------------------------------------- #
# A policy's fields in a network
# --------------------------------------------------------------------------- #
def test_a_field_of_a_layers_policy_is_written_where_that_policy_runs() -> None:
    plus, minus = Keeps(sign=1.0), Keeps(sign=-1.0)
    net = chain(plus, minus)

    run = nets.Run(net).step(X4, times=2)

    assert net.extra_unit_fields == ()  # the user listed nothing
    assert {plus.pre, plus.count, minus.pre, minus.count} <= set(net.fields()[0])
    np.testing.assert_allclose(run.units("fc1", plus.pre), W34 @ X4, rtol=1e-5)
    np.testing.assert_allclose(
        run.units("fc2", minus.pre), -(W23 @ W34 @ X4), rtol=1e-5
    )
    # Where its policy does not run, a field keeps its default.
    np.testing.assert_array_equal(run.units("fc2", plus.pre), -7.0)
    np.testing.assert_array_equal(run.units("fc1", minus.pre), -7.0)
    # A field keeps its type in the state: two steps were counted, in integers.
    count = run.units("fc1", plus.count)
    assert count.dtype == np.int32
    np.testing.assert_array_equal(count, [2, 2, 2])


def test_a_network_adds_the_fields_of_its_own_policies_each_once() -> None:
    keeps = Keeps(sign=3.0)
    net = chain(None, None, forward=px.policies.Forward(conn=WeightedSum(), unit=keeps))

    run = nets.Run(net).step(X4)

    assert keeps.pre in net.resolved().unit_fields
    np.testing.assert_allclose(run.units("fc1", keeps.pre), 3.0 * (W34 @ X4), rtol=1e-5)
    # A field the user lists and a policy holds is one column.
    listed = chain(Keeps(pre=TRACE), None, extra_unit_fields=(TRACE,))
    static, _ = listed.build(KEY)
    assert [field.name for field in static.unit_fields].count("trace") == 1


def test_a_policy_reads_the_field_of_another_that_was_handed_to_it() -> None:
    keeps = Keeps(sign=3.0)
    copies = Copies(source=keeps.pre)
    net = chain(keeps, None, update=px.policies.Update(unit=copies))

    run = nets.Run(net).step(X4)

    np.testing.assert_allclose(
        run.units("fc1", copies.copy), 3.0 * (W34 @ X4), rtol=1e-5
    )


# --------------------------------------------------------------------------- #
# Global state: `@px.globals`, `px.Globals`, `reset_global`
# --------------------------------------------------------------------------- #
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


@px.policy
class OutputsResets(px.policies.ForwardUnitPolicy):
    """Outputs the number of resets it reads in the global state."""

    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc * 0.0 + g.resets))


class CountResets(px.policies.ResetGlobalPolicy):
    def reset(self, g: Any) -> Any:
        return dataclasses.replace(g, resets=g.resets + 1)


def test_global_state_is_the_users_values_and_a_step_and_a_seed() -> None:
    plain = px.Globals()
    mine = Globals(hp=Params(scale=3.0))

    assert int(plain.step) == 0 and plain.seed == 0
    assert mine.hp.scale == 3.0 and int(mine.step) == 0
    # The step is a value of the compiled step and the seed is fixed; a dataclass
    # named in an annotation is read as its fields, which are values too.
    assert len(jax.tree_util.tree_leaves(plain)) == 1
    assert len(jax.tree_util.tree_leaves(mine)) == 2


def test_a_hyperparameter_is_read_from_the_globals_and_changed_without_compiling() -> (
    None
):
    # `factor` is a static attribute: fixed when the step is compiled.
    net = single(Scaled(factor=0.5))
    static, first = net.build(KEY, globals=Globals(hp=Params(scale=4.0)))
    _, second = net.build(KEY, globals=Globals(hp=Params(scale=-3.0)))
    step = px.make_step(net, static, outputs=True)

    one = step(first, nets.inputs(X4)).outputs
    traced = len(TRACES)
    other = step(second, nets.inputs(X4)).outputs

    assert traced > 0 and len(TRACES) == traced  # the same compiled step
    np.testing.assert_allclose(one, 4.0 * 0.5 * (W34 @ X4), rtol=1e-5)
    np.testing.assert_allclose(other, -3.0 * 0.5 * (W34 @ X4), rtol=1e-5)


def test_g_step_is_the_number_of_steps_completed_and_g_seed_is_the_networks() -> None:
    policy = Scaled()
    run = nets.Run(
        single(policy, config=px.Config(seed=41)), globals=Globals(hp=Params())
    )

    seen, in_globals, in_state = [], [], []
    for _ in range(3):
        run.step(X4)
        seen.append(int(run.units("fc", policy.step_seen)[0]))
        in_globals.append(int(run.state.globals_.step))
        in_state.append(int(run.state.step))

    # A policy called during a step reads the number completed before it.
    assert seen == [0, 1, 2]
    assert in_globals == [1, 2, 3] and in_state == [1, 2, 3]
    assert run.state.globals_.seed == 41


def test_reset_global_returns_a_new_global_state_last_in_every_step() -> None:
    net = single(OutputsResets(), reset_global=CountResets())
    run = nets.Run(net, globals=Counting(hp=Params()))

    outputs, resets, steps = [], [], []
    for _ in range(3):
        run.step(X4)
        outputs.append(float(run.outputs[0]))
        resets.append(int(run.state.globals_.resets))
        steps.append(int(run.state.globals_.step))

    # The forward pass of step n sees the resets of the n steps before it.
    assert outputs == [0.0, 1.0, 2.0]
    assert resets == [1, 2, 3]
    assert steps == [1, 2, 3]  # the framework's step goes on through the replacement


def test_globals_that_are_not_the_frameworks_are_handed_to_a_policy_as_they_are() -> (
    None
):
    @px.policy
    class Plain(px.policies.ForwardUnitPolicy):
        combine = px.monoid.sum_

        def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
            return px.UnitWrite.of((px.ACTIVATION, g["gain"] * acc))

    run = nets.Run(single(Plain()), globals={"gain": 2.0}).step(X4)

    np.testing.assert_allclose(run.outputs, 2.0 * (W34 @ X4), rtol=1e-5)
    assert int(run.state.step) == 1


# --------------------------------------------------------------------------- #
# A policy's random numbers: `self.rng(g, element)`
# --------------------------------------------------------------------------- #
UNITS = 256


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


@px.policy
class DrawsTwice(px.policies.UpdateConnPolicy):
    """`contribution` and `step` each take the first draw of this policy's stream."""

    combine = px.monoid.sum_
    in_contribution: px.ConnField[f32] = -1.0
    in_step: px.ConnField[f32] = -1.0

    def contribution(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return self.rng(g, cid).uniform()

    def step(self, c: Any, cid: Any, g: Any, total: Any) -> px.ConnWrite:
        return px.ConnWrite.of(
            (self.in_contribution, total), (self.in_step, self.rng(g, cid).uniform())
        )


def draws(policy: Draws, *, seed: int = 0, steps: int = 1) -> dict[str, np.ndarray]:
    """What `policy` drew for each of `UNITS` units in the last of `steps` steps."""
    net = single(policy, features=UNITS, config=px.Config(seed=seed))
    run = nets.Run(net, globals=px.Globals()).step(X4, times=steps)
    return {
        name: run.units("fc", getattr(policy, name))
        for name in ("first", "second", "normal", "again")
    }


def test_draws_are_uniform_and_normal() -> None:
    drawn = draws(Draws())

    assert drawn["first"].min() >= 0.0 and drawn["first"].max() < 1.0
    assert 0.4 < drawn["first"].mean() < 0.6
    assert abs(drawn["first"].std() - np.sqrt(1 / 12)) < 0.05
    assert abs(drawn["normal"].mean()) < 0.25 and 0.8 < drawn["normal"].std() < 1.2


def test_a_stream_is_fixed_by_the_seed_the_step_the_policy_and_the_element() -> None:
    base = draws(Draws(), seed=3)

    # Draws replay exactly, and two policies made alike are one policy.
    np.testing.assert_array_equal(draws(Draws(), seed=3)["first"], base["first"])
    assert not np.array_equal(base["first"], draws(Draws(), seed=4)["first"])
    assert not np.array_equal(base["first"], draws(Draws(), seed=3, steps=2)["first"])
    assert not np.array_equal(base["first"], draws(Draws(tag=1), seed=3)["first"])
    assert len(np.unique(base["first"])) > 0.99 * UNITS  # one element from another
    # Within a stream one draw differs from the next, and asked for again, the
    # stream starts again.
    assert not np.array_equal(base["first"], base["second"])
    np.testing.assert_array_equal(base["again"], base["first"])


def test_two_methods_of_one_policy_get_the_same_stream() -> None:
    # A weight used once: `step` sees in `total` the draw `contribution` made, and
    # its own first draw from the same stream is the same number.
    update = DrawsTwice()
    net = toy.one_layer(update=px.policies.Update(conn=update))

    run = nets.Run(net, globals=px.Globals(), outputs=False).step(X4)

    in_contribution = run.conns("only", update.in_contribution)
    assert len(np.unique(in_contribution)) == 3 * 4
    np.testing.assert_array_equal(in_contribution, run.conns("only", update.in_step))


# --------------------------------------------------------------------------- #
# The checks a network's policies pass when it is built
# --------------------------------------------------------------------------- #
SEEN = px.UnitField[np.float32]("seen")
FLAG = px.UnitField[np.bool_]("flag")
MARK = px.ConnField[np.bool_]("mark")
sum_, max_ = px.monoid.sum_, px.monoid.max_
pair = (sum_, sum_)
Forward, Backward, Update = (
    px.policies.Forward,
    px.policies.Backward,
    px.policies.Update,
)


class Sends(px.policies.ForwardConnPolicy, px.policies.BackwardConnPolicy):
    """A connection half whose `map` returns `shape(x)` for a scalar `x`."""

    def __init__(self, shape: Callable[[jax.Array], Any]) -> None:
        self.shape = shape

    def map(self, u: Any, a: Any, b: Any, c: Any, cid: Any, g: Any) -> Any:
        return self.shape(c[px.WEIGHT, cid] * u[px.ACTIVATION, b])


class Reduces(px.policies.ForwardUnitPolicy, px.policies.BackwardUnitPolicy):
    """A unit half that reduces with `combine` and writes `field`."""

    def __init__(self, combine: Any, field: px.UnitField[Any] = px.ACTIVATION) -> None:
        self.combine = combine
        self.field = field

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((self.field, u[self.field, i]))


class Contributes(px.policies.UpdateConnPolicy):
    """A connection update whose contribution and combine a test chooses."""

    def __init__(self, returns: Any, combine: Any = sum_) -> None:
        self.returns = returns
        self.combine = combine

    def contribution(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return self.returns(u[px.ACTIVATION, src])

    def step(self, c: Any, cid: Any, g: Any, total: Any) -> px.ConnWrite:
        first = total[0] if isinstance(total, tuple) else total
        return px.ConnWrite.of((px.WEIGHT, c[px.WEIGHT, cid] + first))


def one(x: jax.Array) -> Any:
    return x


def two(x: jax.Array) -> Any:
    return (x, x)


def broken(x: jax.Array) -> Any:
    raise RuntimeError("no such thing")


def checked(
    a: dict[str, Any] | None = None, b: dict[str, Any] | None = None, **fields: Any
) -> type[px.Network[None]]:
    """inputs (5) -> `a` (4) -> `b` (3), two dense layers, each given keywords.

    By default a connection sends one scalar forward and a unit sums; nothing goes
    backward and nothing is updated. The network has the fields GRAD, SEEN, FLAG on
    its units and MARK on its connections.
    """

    class TwoLayers(pxl.Module):
        def setup(self) -> None:
            self.a = Dense(4, bias=False, **(a or {}))
            self.b = Dense(3, bias=False, **(b or {}))

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.b(self.a(x))

    class Net(px.Network[None]):
        topology = TwoLayers()
        input_shape = (5,)
        forward = fields.pop("forward", Forward(conn=Sends(one), unit=Reduces(sum_)))
        backward = fields.pop("backward", None)
        update = fields.pop("update", None)
        extra_unit_fields = (GRAD, SEEN, FLAG)
        extra_conn_fields = (MARK,)

    assert not fields
    return Net


def sends_back(a: dict[str, Any] | None = None, b: dict[str, Any] | None = None) -> Any:
    """`checked`, with one scalar sent backward and summed into GRAD."""
    return checked(a, b, backward=Backward(conn=Sends(one), unit=Reduces(sum_, GRAD)))


# `a`'s units combine a pair going backward. The connections that start at `a`'s units
# are `b`'s, so it is `b` that must send a pair, and `a`'s own, which start at the
# inputs, that must not.
A_COMBINES_A_PAIR = {"backward": Backward(unit=Reduces(pair, GRAD))}
SENDS_A_PAIR_BACK = {"backward": Backward(conn=Sends(two))}

SOUND: dict[str, Callable[[], Any]] = {
    "a_pair_sent_to_units_that_combine_a_pair": lambda: checked(
        forward=Forward(conn=Sends(two), unit=Reduces(pair))
    ),
    "a_dict_sent_to_units_that_combine_its_keys": lambda: checked(
        forward=Forward(
            conn=Sends(lambda x: {"w": x, "n": x}), unit=Reduces({"w": sum_, "n": max_})
        )
    ),
    "a_pair_sent_back_to_the_units_it_starts_from": lambda: sends_back(
        A_COMBINES_A_PAIR, SENDS_A_PAIR_BACK
    ),
    "a_layer_that_sends_nothing_back": lambda: sends_back(
        b={"backward": Backward(conn=None)}
    ),
    "a_map_sent_to_units_with_no_half": lambda: checked(
        a={"backward": Backward(unit=None)},
        backward=Backward(conn=Sends(two), unit=Reduces(pair, GRAD)),
    ),
    "python_numbers_written_to_fields_of_their_kind": lambda: checked(
        update=Update(unit=Writes((SEEN, 0.0), (FLAG, False)))
    ),
    "the_engines_own_columns_written": lambda: checked(
        update=Update(conn=Marks((px.DEAD, True), (MARK, True)))
    ),
    "a_pair_contributed_where_a_pair_is_combined": lambda: checked(
        update=Update(conn=Contributes(two, (sum_, max_)))
    ),
}


@pytest.mark.parametrize("declare", SOUND.values(), ids=SOUND.keys())
def test_policies_that_agree_with_each_other_and_their_fields_have_no_faults(
    declare: Callable[[], Any],
) -> None:
    assert declare().faults() == []


# (id, the network, whether the fault is the only one, what the fault is, what its
# message says). A row asserts what the test it came from asserted.
FAULTS: list[tuple[str, Callable[[], Any], bool, dict[str, str], list[str]]] = [
    (
        "one_scalar_sent_to_units_that_combine_two",
        lambda: checked(forward=Forward(conn=Sends(one), unit=Reduces(pair))),
        False,  # both layers' connections are mismatched
        {"kind": "accumulator", "where": "a.weight, forward", "policy": "Sends.map"},
        ["one scalar", "a tuple of 2 monoids", "the units of `a.units`"],
    ),
    (
        "a_dict_with_other_keys",
        lambda: checked(
            forward=Forward(
                conn=Sends(lambda x: {"w": x, "count": x}),
                unit=Reduces({"w": sum_, "n": sum_}),
            )
        ),
        False,
        {"kind": "accumulator"},
        ["keys count, w", "keys n, w"],
    ),
    (
        "a_vector_where_a_scalar_is_combined",
        lambda: checked(
            forward=Forward(conn=Sends(lambda x: jnp.stack([x, x])), unit=Reduces(sum_))
        ),
        False,
        {},
        ["an array of shape (2,)"],
    ),
    (
        "a_backward_map_against_the_units_it_starts_from",
        lambda: sends_back(A_COMBINES_A_PAIR),
        True,
        {"where": "b.weight, backward"},
        ["the units of `a.units`", "starts from"],
    ),
    (
        "connections_from_the_inputs_against_the_networks_backward_half",
        lambda: sends_back(SENDS_A_PAIR_BACK),
        True,
        {"where": "a.weight, backward"},
        ["the inputs"],
    ),
    (
        "a_float_written_to_a_bool_field",
        lambda: checked(update=Update(unit=Writes((FLAG, jnp.float32(1.0))))),
        True,
        {"kind": "write", "where": "the network, update", "policy": "Writes.update"},
        ["float32", "`flag`  bool"],
    ),
    (
        "a_python_float_written_to_a_bool_field",
        lambda: checked(update=Update(unit=Writes((FLAG, 1.0)))),
        True,
        {"kind": "write"},
        [],
    ),
    (
        "a_write_to_a_field_the_units_do_not_have",
        lambda: checked(
            update=Update(unit=Writes((px.UnitField[np.float32]("missing"), 0.0)))
        ),
        True,
        {},
        ["`missing`", "activation, flag, grad, level, seen"],  # those they have
    ),
    (
        "a_write_to_a_field_the_connections_do_not_have",
        lambda: checked(
            update=Update(conn=Marks((px.ConnField[np.float32]("missing"), 1.0)))
        ),
        True,
        {"kind": "write", "policy": "Marks.step"},
        [],
    ),
    (
        "a_fault_in_a_layers_policy",
        lambda: checked(b={"update": Update(unit=Writes((FLAG, jnp.float32(1.0))))}),
        True,
        {"where": "b.units, update"},  # it names the layer
        [],
    ),
    (
        "a_field_written_under_another_fields_name",
        lambda: checked(
            update=Update(unit=Writes((px.UnitField[np.int32]("seen"), jnp.int32(1))))
        ),
        True,
        {"kind": "field"},
        ["Two different fields have one name"],
    ),
    (
        "a_map_that_raises",
        lambda: checked(forward=Forward(conn=Sends(broken), unit=Reduces(sum_))),
        True,
        {"kind": "trace", "policy": "Sends.map"},
        ["RuntimeError: no such thing"],  # it carries the policy's error
    ),
    (
        "a_pair_contributed_where_one_scalar_is_combined",
        lambda: checked(update=Update(conn=Contributes(two))),
        True,
        {
            "kind": "total",
            "where": "the network, update",
            "policy": "Contributes.contribution",
        },
        ["Contributes.combine"],
    ),
    (
        "one_scalar_contributed_where_a_pair_is_combined",
        lambda: checked(update=Update(conn=Contributes(one, (sum_, max_)))),
        True,
        {"kind": "total"},
        [],
    ),
    (
        "a_contribution_that_raises",
        lambda: checked(update=Update(conn=Contributes(broken))),
        True,  # `step`, which would be handed its total, is not traced
        {"kind": "trace", "policy": "Contributes.contribution"},
        [],
    ),
]


@pytest.mark.parametrize(
    ("declare", "alone", "expected", "says"),
    [pytest.param(*row[1:], id=row[0]) for row in FAULTS],
)
def test_a_fault_names_its_kind_its_place_its_policy_and_what_disagrees(
    declare: Callable[[], Any], alone: bool, expected: dict[str, str], says: list[str]
) -> None:
    faults = declare().faults()

    fault = faults[0]
    assert len(faults) == 1 or not alone
    assert {name: getattr(fault, name) for name in expected} == expected
    for part in says:
        assert part in fault.message


def test_every_fault_is_found_and_one_error_reports_them_all() -> None:
    net = checked(
        forward=Forward(conn=Sends(one), unit=Reduces(pair)),
        update=Update(unit=Writes((FLAG, jnp.float32(1.0)))),
    )

    # Both layers' connections are mismatched, and the update writes a wrong dtype.
    assert [fault.kind for fault in net.faults()] == [
        "accumulator",
        "accumulator",
        "write",
    ]
    with pytest.raises(BuildError) as refused:
        net.init(KEY)
    message = str(refused.value)
    assert "Net has 3 faults in its policies" in message
    assert "a.weight, forward: Sends.map" in message
    assert "b.weight, forward: Sends.map" in message
    assert "the network, update: Writes.update" in message
    assert "Net.faults()" in message


# --------------------------------------------------------------------------- #
# Initializers, called with a hand-made `Fans`
# --------------------------------------------------------------------------- #
N = 20_000  # weights per draw in the tests of a distribution
FAN_IN, FAN_OUT = 10, 90  # different, so that reading the wrong one shows


def fans(*shape: int) -> Fans:
    """A block of the given shape in which every connection has fans of 1."""
    return Fans(shape, np.ones(shape, np.int64), np.ones(shape, np.int64))


def drawn(make: Initializer, *shape: int) -> np.ndarray:
    return np.asarray(make(jax.random.key(0), fans(*shape)))


def scaled(
    make: Initializer, fan_in: int = FAN_IN, fan_out: int = FAN_OUT
) -> np.ndarray:
    """`N` weights drawn for connections that all have the given fans."""
    block = Fans((N,), np.full(N, fan_in), np.full(N, fan_out))
    return np.asarray(make(jax.random.key(0), block))


def test_an_initializer_of_given_values_fills_the_block_with_them() -> None:
    np.testing.assert_array_equal(drawn(init.ones(), 3, 4), np.ones((3, 4), f32))

    # `array` does not follow the array it was given.
    values = np.zeros((2, 2), f32)
    make = init.array(values)
    values[0, 0] = 9.0
    assert drawn(make, 2, 2)[0, 0] == 0.0


def test_a_drawn_weight_has_the_spread_and_the_range_of_its_distribution() -> None:
    normal = drawn(init.normal(0.3), N)
    truncated = drawn(init.truncated_normal(0.3), N)
    uniform = drawn(init.uniform(-0.5, 1.5), N)

    assert normal.dtype == truncated.dtype == uniform.dtype == np.float32
    np.testing.assert_allclose(normal.std(), 0.3, rtol=0.03)
    assert abs(normal.mean()) < 0.01
    assert np.abs(normal).max() > 2 * 0.3  # not cut off
    # Cut off at two standard deviations, which narrows it.
    assert 1.9 * 0.3 < np.abs(truncated).max() <= 2 * 0.3
    np.testing.assert_allclose(truncated.std(), 0.88 * 0.3, rtol=0.03)
    # The whole range between its bounds, the upper one left out.
    assert -0.5 <= uniform.min() < -0.49
    assert 1.49 < uniform.max() < 1.5
    np.testing.assert_allclose(uniform.mean(), 0.5, atol=0.02)


@pytest.mark.parametrize(
    ("scale", "mode", "distribution", "fan"),
    [
        pytest.param(3.0, FanMode.FAN_IN, Distribution.NORMAL, 10, id="fan_in"),
        pytest.param(3.0, FanMode.FAN_OUT, Distribution.NORMAL, 90, id="fan_out"),
        pytest.param(3.0, FanMode.FAN_AVG, Distribution.NORMAL, 50, id="fan_avg"),
        # The uniform bound and the correction of the truncated normal are both right.
        pytest.param(1.0, FanMode.FAN_IN, Distribution.UNIFORM, 10, id="uniform"),
        pytest.param(
            1.0, FanMode.FAN_IN, Distribution.TRUNCATED_NORMAL, 10, id="truncated"
        ),
    ],
)
def test_variance_scaling_has_the_variance_of_its_scale_over_its_fan(
    scale: float, mode: FanMode, distribution: Distribution, fan: int
) -> None:
    w = scaled(init.variance_scaling(scale, mode, distribution))

    assert w.dtype == np.float32
    np.testing.assert_allclose(w.var(), scale / fan, rtol=0.05)
    assert abs(w.mean()) < 0.02


def test_each_connection_is_drawn_for_its_own_fans_and_a_fan_of_zero_is_one() -> None:
    # Half the block feeds units with 4 inputs, half units with 400.
    fan_in = np.repeat([4, 400], N).reshape(2, N)
    block = Fans((2, N), fan_in, np.ones((2, N), np.int64))

    few, many = np.asarray(init.lecun_uniform()(jax.random.key(0), block))

    assert 0.99 * np.sqrt(3 / 4) < np.abs(few).max() <= np.sqrt(3 / 4)
    assert np.abs(many).max() <= np.sqrt(3 / 400)
    np.testing.assert_allclose(few.var(), 1 / 4, rtol=0.05)
    np.testing.assert_allclose(many.var(), 1 / 400, rtol=0.05)
    # A fan of zero is read as one.
    for mode, fan_in_, fan_out in [(FanMode.FAN_IN, 0, 7), (FanMode.FAN_OUT, 7, 0)]:
        make = init.variance_scaling(1.0, mode, Distribution.NORMAL)
        np.testing.assert_allclose(scaled(make, fan_in_, fan_out).var(), 1.0, rtol=0.05)


# The variance each name stands for, written from its definition and not from the
# module: LeCun 1 / fan_in, Glorot 2 / (fan_in + fan_out), He 2 / fan_in.
NAMED = [
    (init.lecun_uniform, 1 / FAN_IN, True),
    (init.lecun_normal, 1 / FAN_IN, False),
    (init.glorot_uniform, 2 / (FAN_IN + FAN_OUT), True),
    (init.glorot_normal, 2 / (FAN_IN + FAN_OUT), False),
    (init.he_uniform, 2 / FAN_IN, True),
    (init.he_normal, 2 / FAN_IN, False),
]


@pytest.mark.parametrize(
    ("factory", "variance", "is_uniform"), NAMED, ids=[n[0].__name__ for n in NAMED]
)
def test_a_named_initializer_has_the_variance_of_its_definition(
    factory: Callable[[], Initializer], variance: float, is_uniform: bool
) -> None:
    w = scaled(factory())

    np.testing.assert_allclose(w.var(), variance, rtol=0.05)
    # A uniform weight lies within sqrt(3) standard deviations; a normal one does not.
    assert (np.abs(w).max() <= np.sqrt(3 * variance)) == is_uniform


# --------------------------------------------------------------------------- #
# What is refused, and what the user is told
# --------------------------------------------------------------------------- #
class NoUpdate:
    """A hand-written optimizer whose update changes nothing."""

    def __init__(self, unit_fields: Any, conn_fields: Any) -> None:
        self.unit_fields = unit_fields
        self.conn_fields = conn_fields
        self.needs_step_counter = False

    def update(self) -> px.policies.Update[Any]:
        return px.policies.Update(unit=Writes((px.ACTIVATION, 0.0)))


def network_listing(**lists: Any) -> None:
    """A network class with the given field lists or optimizer."""
    forward = Forward(conn=WeightedSum(), unit=Sum())
    type("Net", (px.Network,), {"forward": forward, **lists})


def policy_with_its_own_init() -> None:
    @px.policy
    class Written:
        def __init__(self) -> None:
            pass


def policy_with_a_required_attribute_after_a_default() -> None:
    @px.policy
    class Backwards:
        rate: float = 0.1
        source: px.UnitField[f32]


def policy_with_an_annotation_that_cannot_be_read() -> None:
    @px.policy
    class Unknown:
        rate: NotAName  # type: ignore[name-defined]  # noqa: F821


def globals_that_declare_step() -> None:
    @px.globals
    class Mine:
        step: int = 0


def update_with_no_combine() -> None:
    class Bare:
        def contribution(
            self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any
        ) -> Any:
            return jnp.float32(0.0)

        def step(self, c: Any, cid: Any, g: Any, total: Any) -> px.ConnWrite:
            return px.ConnWrite.of()

    update: Any = Bare()
    checked(update=Update(conn=update))


def unit_pruning_on_a_layer(update: Any) -> None:
    """Pruning the units of one layer, which the engine cannot run yet."""
    prune = px.policies.Prune(unit=Never())
    checked(b={"update": Update(unit=update), "prune": prune}).init(KEY)


def write_to(array: np.ndarray) -> None:
    array[0, 0] = 9.0


UNIT_FIELD: Any = px.UnitField  # as a user who gets it wrong writes it
ANY = None  # the source asserts the error and no message

REFUSED: list[tuple[str, Callable[[], Any], Any, str | None]] = [
    # ---- a field ----
    (
        "a_type_given_twice",
        lambda: UNIT_FIELD[np.float32]("grad", np.float32),
        BuildError,
        "twice",
    ),
    ("no_type", lambda: UNIT_FIELD("grad"), BuildError, "no type"),
    (
        "a_fraction_as_the_default_of_integers",
        lambda: px.UnitField("x", np.int32, default=0.5),
        BuildError,
        "default",
    ),
    (
        "a_boolean_as_the_default_of_floats",
        lambda: px.UnitField("x", np.float32, default=True),
        BuildError,
        "default",
    ),
    (
        "a_boolean_as_the_default_of_integers",
        lambda: px.UnitField("x", np.int32, default=True),
        BuildError,
        "default",
    ),
    (
        "an_integer_as_the_default_of_booleans",
        lambda: px.UnitField("x", np.bool_, default=1),
        BuildError,
        "default",
    ),
    (
        "a_default_of_several_values",
        lambda: UNIT_FIELD("x", np.float32, default=[0.0, 1.0]),
        WRONG_KIND,
        ANY,
    ),
    # A field's values have a size known when the network is built.
    (
        "a_python_type_in_the_subscript",
        lambda: UNIT_FIELD[float],
        BuildError,
        "not a field type",
    ),
    (
        "a_container_in_the_subscript",
        lambda: UNIT_FIELD[list],
        BuildError,
        "not a field type",
    ),
    ("a_python_type_as_the_type", lambda: UNIT_FIELD("x", float), BuildError, ANY),
    ("a_type_with_no_fixed_size", lambda: UNIT_FIELD("x", np.str_), BuildError, ANY),
    # ---- a network's and an optimizer's lists of fields ----
    (
        "a_unit_field_in_extra_conn_fields",
        lambda: network_listing(extra_conn_fields=(GRAD,)),
        BuildError,
        r"Net\.extra_conn_fields holds .*'grad'",
    ),
    (
        "a_connection_field_in_extra_unit_fields",
        lambda: network_listing(extra_unit_fields=(AGE,)),
        BuildError,
        "list it in extra_conn_fields",
    ),
    (
        "a_name_in_place_of_a_field",
        lambda: network_listing(extra_unit_fields=("grad",)),
        BuildError,
        "not a field",
    ),
    (
        "a_unit_field_in_an_optimizers_conn_fields",
        lambda: network_listing(optimizer=NoUpdate((), (GRAD,))),
        BuildError,
        r"optimizer \(NoUpdate\)\.conn_fields .*list it in unit_fields",
    ),
    (
        "two_different_fields_of_one_name",
        lambda: chain(
            Keeps(pre=TRACE),
            Keeps(sign=2.0, pre=px.UnitField[f32]("trace", default=1.0)),
        ).build(KEY),
        BuildError,
        "Two different fields are named 'trace'",
    ),
    # ---- `@px.policy` ----
    (
        "a_policy_class_with_its_own_init",
        policy_with_its_own_init,
        BuildError,
        "defines `__init__`",
    ),
    (
        "a_required_attribute_after_one_with_a_default",
        policy_with_a_required_attribute_after_a_default,
        BuildError,
        "comes before",
    ),
    (
        "an_annotation_that_cannot_be_read",
        policy_with_an_annotation_that_cannot_be_read,
        BuildError,
        "cannot read the annotations",
    ),
    ("a_required_field_left_out", lambda: Copies(), TypeError, "source"),
    ("a_required_static_value_left_out", lambda: Ages(), TypeError, "limit"),
    (
        "an_attribute_that_is_not_annotated_given_as_an_argument",
        lambda: Keeps(combine=px.monoid.max_),
        TypeError,
        ANY,
    ),
    (
        "a_connection_field_handed_for_a_unit_field",
        lambda: Copies(source=AGE),
        BuildError,
        "source is declared as UnitField",
    ),
    (
        "a_field_of_another_type_handed",
        lambda: Copies(source=px.UnitField[np.int32]("whole")),
        BuildError,
        "source is declared as UnitField",
    ),
    (
        "a_default_of_another_kind_for_a_field_of_its_own",
        lambda: Keeps(count=0.5),
        BuildError,
        "neither a field nor a default",
    ),
    (
        "a_static_value_that_cannot_be_hashed",
        lambda: Keeps(sign=np.ones(2)),
        BuildError,
        "cannot be hashed",
    ),
    (
        "an_attribute_of_a_policy_set_afterwards",
        lambda: setattr(Keeps(), "sign", 3.0),
        dataclasses.FrozenInstanceError,
        ANY,
    ),
    # ---- global state and random numbers ----
    (
        "globals_that_declare_step",
        globals_that_declare_step,
        TypeError,
        "declares step, which the framework keeps",
    ),
    (
        "a_value_of_the_globals_set_afterwards",
        lambda: setattr(Globals(hp=Params()), "hp", Params()),
        dataclasses.FrozenInstanceError,
        ANY,
    ),
    (
        "drawing_with_globals_that_are_not_the_frameworks",
        lambda: single(Draws(), features=UNITS).build(KEY, globals={"gain": 1.0}),
        BuildError,
        r"rng\(g, element\) draws from the network",
    ),
    # ---- the checks ----
    (
        "one_field_twice_in_a_write",
        lambda: px.UnitWrite.of((SEEN, 0.0), (SEEN, 1.0)),
        ValueError,
        "the field 'seen' twice",
    ),
    (
        "an_update_with_no_combine",
        update_with_no_combine,
        TypeError,
        "combine, contribution, step",
    ),
    # A fault is reported before what the engine cannot run; with the fault fixed,
    # what is left is that the engine cannot run it.
    (
        "a_fault_in_a_network_the_engine_cannot_run",
        lambda: unit_pruning_on_a_layer(Writes((FLAG, jnp.float32(1.0)))),
        BuildError,
        "1 fault in its policies",
    ),
    (
        "a_sound_network_the_engine_cannot_run",
        lambda: unit_pruning_on_a_layer(Writes((FLAG, True))),
        BuildError,
        "cannot be run yet",
    ),
    # ---- initializers ----
    (
        # The same number of weights in another arrangement is refused too.
        "an_array_for_a_block_of_another_shape",
        lambda: init.array(np.zeros((3, 4)))(jax.random.key(0), fans(12)),
        ValueError,
        r"shape \(3, 4\) for a block of shape",
    ),
    (
        "writing_to_what_array_returned",
        lambda: write_to(drawn(init.array(np.zeros((2, 2))), 2, 2)),
        ValueError,
        "read-only",
    ),
    (
        "a_uniform_range_that_is_empty",
        lambda: init.uniform(1.0, 1.0),
        ValueError,
        "low < high",
    ),
    (
        "variance_scaling_with_a_scale_of_zero",
        lambda: init.variance_scaling(0.0, FanMode.FAN_IN, Distribution.UNIFORM),
        ValueError,
        "positive scale",
    ),
]


@pytest.mark.parametrize(
    ("declare", "error", "message"),
    [pytest.param(*row[1:], id=row[0]) for row in REFUSED],
)
def test_a_declaration_that_cannot_be_built_is_refused_with_its_reason(
    declare: Callable[[], Any], error: Any, message: str | None
) -> None:
    with pytest.raises(error, match=message):
        declare()
