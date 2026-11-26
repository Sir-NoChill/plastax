"""The connection update in its three parts: contribution, combine, step.

Design document section 3.3. Every weight here is used by one connection, the case
of one use: its total is its one contribution. The same parts with a weight shared
between connections are in `test_update_and_shared_weights.py`.

The rules are deliberately not gradient rules, so each part is visible in the
weights afterwards.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.init as init
import plastax.layers as pxl
from plastax.layers import Dense

f32 = np.float32
KEY = jax.random.key(0)
W = np.array([[1.0, -2.0, 3.0], [0.5, 4.0, -1.0]], f32)
X = np.array([1.0, -2.0, 0.5], f32)
BATCH = np.stack([X, 3.0 * X, -1.0 * X, X + 1.0])

STEPS = px.ConnField[np.int32]("steps")  # how many times `step` ran for the weight
LAST = px.ConnField[np.float32]("last")  # the last total `step` was given
PEAK = px.ConnField[np.float32]("peak")


class WeightedSum(px.policies.ForwardConnPolicy):
    def map(
        self,
        u: px.UnitView,
        dst: px.UnitIdx,
        src: px.UnitIdx,
        c: px.ConnView,
        cid: px.ConnIdx,
        g: Any,
    ) -> jax.Array:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]


class Summed(px.policies.ForwardUnitPolicy):
    combine = px.monoid.sum_

    def apply(
        self, u: px.UnitView, i: px.UnitIdx, g: Any, acc: jax.Array
    ) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


class Accumulate(px.policies.UpdateConnPolicy):
    """w <- w + (the source's activation), counting its steps."""

    def contribution(
        self,
        u: px.UnitView,
        dst: px.UnitIdx,
        src: px.UnitIdx,
        c: px.ConnView,
        cid: px.ConnIdx,
        g: Any,
    ) -> jax.Array:
        return u[px.ACTIVATION, src]

    def step(
        self, c: px.ConnView, cid: px.ConnIdx, g: Any, total: jax.Array
    ) -> px.ConnWrite:
        return px.ConnWrite.of(
            (px.WEIGHT, c[px.WEIGHT, cid] + total),
            (STEPS, c[STEPS, cid] + 1),
            (LAST, total),
        )


class Ends(Accumulate):
    """The contribution is ten times the destination's index plus the source's."""

    def contribution(
        self,
        u: px.UnitView,
        dst: px.UnitIdx,
        src: px.UnitIdx,
        c: px.ConnView,
        cid: px.ConnIdx,
        g: Any,
    ) -> jax.Array:
        return jnp.asarray(10 * dst + src, jnp.float32)


class Pair(px.policies.UpdateConnPolicy):
    """A total of two parts, each with its own monoid."""

    combine = (px.monoid.sum_, px.monoid.max_)

    def contribution(
        self,
        u: px.UnitView,
        dst: px.UnitIdx,
        src: px.UnitIdx,
        c: px.ConnView,
        cid: px.ConnIdx,
        g: Any,
    ) -> tuple[jax.Array, jax.Array]:
        act = u[px.ACTIVATION, src]
        return act, 2.0 * act

    def step(
        self,
        c: px.ConnView,
        cid: px.ConnIdx,
        g: Any,
        total: tuple[jax.Array, jax.Array],
    ) -> px.ConnWrite:
        added, peak = total
        return px.ConnWrite.of((px.WEIGHT, c[px.WEIGHT, cid] + added), (PEAK, peak))


class Flags(Accumulate):
    """A contribution that is not a floating value."""

    def contribution(
        self,
        u: px.UnitView,
        dst: px.UnitIdx,
        src: px.UnitIdx,
        c: px.ConnView,
        cid: px.ConnIdx,
        g: Any,
    ) -> jax.Array:
        return u[px.ACTIVATION, src] > 0.0

    def step(
        self, c: px.ConnView, cid: px.ConnIdx, g: Any, total: jax.Array
    ) -> px.ConnWrite:
        return px.ConnWrite.of((STEPS, c[STEPS, cid] + 1))


class OneLayer(pxl.Module):
    def setup(self) -> None:
        self.fc = Dense(2, bias=False, init=init.array(W))

    def __call__(self, x: pxl.Units) -> pxl.Units:
        return self.fc(x)


def network(update: Any) -> type[px.Network[None]]:
    fields = {
        "topology": OneLayer(),
        "input_shape": (3,),
        "forward": px.policies.Forward(conn=WeightedSum(), unit=Summed()),
        "update": px.policies.Update(conn=update),
        "extra_conn_fields": (STEPS, LAST, PEAK),
        "batch_reduction": px.policies.MeanFloatFirstRest(),
    }
    return type("Net", (px.Network,), fields)


class Run:
    """A built network, stepped, with its connections read as arrays."""

    def __init__(self, update: Any) -> None:
        self.net = network(update)
        self.static, self.state = self.net.build(KEY)
        self.before = self.column("weight")

    def step(self, inputs: np.ndarray = X) -> Run:
        batch = None if inputs.ndim == 1 else inputs.shape[0]
        step = px.make_step(self.net, self.static, batch_size=batch)
        given = px.StepInputs(inputs=jnp.asarray(inputs), targets=None)
        self.state = step(self.state, given).state
        return self

    def column(self, name: str) -> np.ndarray:
        """A connection column over every slot, dead ones included."""
        return np.concatenate([np.asarray(b[name]) for b in self.state.conns])

    @property
    def live(self) -> np.ndarray:
        return ~self.column("dead")

    def unit(self, name: str) -> np.ndarray:
        return np.asarray(self.state.units[name])


def test_a_private_weight_is_the_case_of_one_use() -> None:
    r = Run(Accumulate()).step()

    source = r.unit("activation")[r.column("from_id")]
    np.testing.assert_allclose(
        r.column("weight")[r.live], (r.before + source)[r.live], rtol=1e-6
    )
    assert sorted(set(source[r.live].tolist())) == sorted(set(X.tolist()))


def test_contribution_is_given_the_destination_then_the_source() -> None:
    r = Run(Ends()).step()

    expected = 10.0 * r.column("to_id") + r.column("from_id")
    np.testing.assert_array_equal(r.column("last")[r.live], expected[r.live])
    assert len(set(expected[r.live].tolist())) == W.size  # every pair is distinct


def test_step_may_write_several_fields() -> None:
    r = Run(Accumulate()).step()

    np.testing.assert_array_equal(r.column("steps")[r.live], 1)
    source = r.unit("activation")[r.column("from_id")]
    np.testing.assert_array_equal(r.column("last")[r.live], source[r.live])
    assert not np.allclose(r.column("weight")[r.live], r.before[r.live])


def test_step_reads_the_fields_it_wrote_last_step() -> None:
    r = Run(Accumulate()).step().step()

    np.testing.assert_array_equal(r.column("steps")[r.live], 2)
    source = r.unit("activation")[r.column("from_id")]
    np.testing.assert_allclose(
        r.column("weight")[r.live], (r.before + 2.0 * source)[r.live], rtol=1e-6
    )


def test_a_dead_connection_is_not_stepped() -> None:
    r = Run(Accumulate()).step()
    dead = ~r.live

    assert dead.any()  # the bucket has room beyond its connections
    np.testing.assert_array_equal(r.column("steps")[dead], 0)
    np.testing.assert_array_equal(r.column("weight")[dead], r.before[dead])


def test_a_struct_total_reaches_step_whole() -> None:
    r = Run(Pair()).step()

    source = r.unit("activation")[r.column("from_id")]
    np.testing.assert_allclose(
        r.column("weight")[r.live], (r.before + source)[r.live], rtol=1e-6
    )
    np.testing.assert_allclose(
        r.column("peak")[r.live], 2.0 * source[r.live], rtol=1e-6
    )


def test_combine_is_sum_unless_the_policy_says_otherwise() -> None:
    assert Accumulate().combine is px.monoid.sum_
    assert Pair().combine == (px.monoid.sum_, px.monoid.max_)


# --------------------------------------------------------------------------- #
# Under a batch: the totals are averaged, and step runs once
# --------------------------------------------------------------------------- #
def test_a_batch_takes_one_step_on_the_mean_total() -> None:
    r = Run(Accumulate()).step(BATCH)

    from_id = r.column("from_id")
    first_input = min(from_id[r.live])  # the inputs are the layer's sources
    mean_source = BATCH.mean(axis=0)[from_id[r.live] - first_input]
    np.testing.assert_array_equal(r.column("steps")[r.live], 1)
    np.testing.assert_allclose(r.column("last")[r.live], mean_source, rtol=1e-6)
    np.testing.assert_allclose(
        r.column("weight")[r.live], r.before[r.live] + mean_source, rtol=1e-6
    )


def test_a_batch_of_one_is_the_unbatched_step() -> None:
    batched = Run(Accumulate()).step(X[None, :])
    single = Run(Accumulate()).step(X)

    for name in ("weight", "steps", "last"):
        np.testing.assert_allclose(batched.column(name), single.column(name), rtol=1e-6)


def test_a_total_that_is_not_floating_is_refused_under_a_batch() -> None:
    r = Run(Flags())
    with pytest.raises(pxl.BuildError, match="floating"):
        r.step(BATCH)


def test_a_total_that_is_not_floating_is_accepted_one_sample_at_a_time() -> None:
    r = Run(Flags()).step()

    np.testing.assert_array_equal(r.column("steps")[r.live], 1)


# --------------------------------------------------------------------------- #
# An optimizer's contribution: a gradient field times a source field
# --------------------------------------------------------------------------- #
GRAD = px.UnitField[np.float32]("grad")
HALF = px.UnitField[np.float32]("half")
LR = 0.1


class Prepare(px.policies.UpdateUnitPolicy):
    """Every unit's gradient is 1 and its `half` is half its activation."""

    def update(self, u: px.UnitView, i: px.UnitIdx, g: Any) -> px.UnitWrite:
        return px.UnitWrite.of((GRAD, 1.0), (HALF, 0.5 * u[px.ACTIVATION, i]))


def optimized(optimizer: Any) -> Run:
    fields = {
        "topology": OneLayer(),
        "input_shape": (3,),
        "forward": px.policies.Forward(conn=WeightedSum(), unit=Summed()),
        "optimizer": optimizer,
        "update": px.policies.Update(unit=Prepare()),  # runs before the connections
        "extra_unit_fields": (GRAD, HALF),
    }
    run = Run.__new__(Run)
    run.net = type("Net", (px.Network,), fields)
    run.static, run.state = run.net.build(KEY)
    run.before = run.column("weight")
    return run


def test_an_optimizer_reads_the_activation_at_the_source_unless_told_otherwise() -> (
    None
):
    r = optimized(px.optim.sgd(LR, GRAD)).step()

    source = r.unit("activation")[r.column("from_id")]
    np.testing.assert_allclose(
        r.column("weight")[r.live], (r.before - LR * source)[r.live], rtol=1e-6
    )


def test_an_optimizer_given_another_source_field_reads_that_field() -> None:
    r = optimized(px.optim.sgd(LR, GRAD, input=HALF)).step()

    source = r.unit("activation")[r.column("from_id")]
    np.testing.assert_allclose(
        r.column("weight")[r.live], (r.before - LR * 0.5 * source)[r.live], rtol=1e-6
    )


@pytest.mark.parametrize(
    "make", [px.optim.sgd, px.optim.adam, px.optim.adamw, px.optim.rmsprop]
)
def test_every_optimizer_takes_grad_and_input_by_name(make: Any) -> None:
    bundle = make(LR, grad=GRAD, input=HALF)

    assert (bundle.grad, bundle.input) == (GRAD, HALF)
    assert make(LR, GRAD).input is px.ACTIVATION
    assert px.optim.momentum(LR, 0.9, grad=GRAD, input=HALF).input is HALF


def test_the_first_adam_step_on_another_source_field() -> None:
    """Adam's first step is lr * g / (|g| + eps), whatever the size of g."""
    r = optimized(px.optim.adam(LR, GRAD, input=HALF)).step()

    grad = 0.5 * r.unit("activation")[r.column("from_id")]
    expected = r.before - LR * grad / (np.abs(grad) + 1e-8)
    np.testing.assert_allclose(r.column("weight")[r.live], expected[r.live], rtol=1e-5)
