"""A layer of shared weights that rewires itself, weight by weight.

Plan `plans/20261130T230126Z-whole-weight-prune-grow.md` (workspace root), stage 4. The
DeepR step on a shared layer: a weight that crosses zero is removed at every use, and a
free weight is grown back at zero. Between structural changes the network is the same
layer as a pure function with the removed kernel entries masked, which is what this
checks, step by step, against numpy and `jax.grad`.

The plan names SET for this test. SET removes the smallest weights, and a weight grown
at zero is the smallest there is: it needs a pruning that fires less often than every
step, which a pruning policy cannot say yet. DeepR's sign crossing has no such need.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
from plastax.layers import Dense

from . import test_shared_weight_growth as growth
from . import test_shared_weight_pruning as pruning
from . import test_shared_weights as sw

L1 = 1.0  # a strong pull toward zero, so that weights cross it within a few steps
STEPS = 8
CROSSED = px.ConnField[np.bool_]("crossed")


class DeepR(px.policies.UpdateConnPolicy):
    """The gradient step with a pull toward zero; notes a weight that changed sign."""

    def contribution(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return u[sw.GRAD, dst] * u[px.ACTIVATION, src]

    def step(self, c: Any, cid: Any, g: Any, total: Any) -> px.ConnWrite:
        w = c[px.WEIGHT, cid]
        new = w - sw.LR * (total + L1 * jnp.sign(w))
        return px.ConnWrite.of((px.WEIGHT, new), (CROSSED, w * new < 0.0))


class SignCrossed:
    per = "weight"

    def predicate(self, c: Any, cid: Any, g: Any) -> Any:
        return c[CROSSED, cid]


def network(regrown_a_step: int | None, **head: Any) -> type[px.Network[None]]:
    """A shared DeepR layer, then a private head trained by SGD."""
    rule = growth.rule(max_new_per_step=regrown_a_step)
    return sw.network(
        sw.shared_layer(
            update=px.policies.Update(conn=DeepR()),
            prune=px.policies.Prune(conn=SignCrossed()),
            grow=px.policies.Grow(conn=rule),
        ),
        Dense(1, bias=False, init=px.init.array(sw.W2), **head),
        forward=px.policies.Forward(conn=sw.LinearForward(), unit=sw.WeightedSum()),
        backward=px.policies.Backward(conn=sw.SendGrad(), unit=sw.KeepGrad()),
        loss=sw.SquaredError(),
        optimizer=px.optim.sgd(sw.LR, sw.GRAD),
        extra_unit_fields=(sw.GRAD, sw.SEED),
        extra_conn_fields=(CROSSED,),
        batch_reduction=px.policies.MeanFloatFirstRest(),
    )


def in_numpy(regrown_a_step: int | None) -> list[tuple[np.ndarray, np.ndarray]]:
    """The same training written out: the kernel and which entries are alive."""
    w, w2 = sw.W.copy(), sw.W2.copy()
    alive = np.ones_like(w, bool)
    history = []
    for _ in range(STEPS):
        g_w, g_w2 = jax.grad(sw.loss_of, argnums=(0, 1))(
            jnp.asarray(w * alive), jnp.asarray(w2)
        )
        w2 = w2 - sw.LR * np.asarray(g_w2)
        stepped = w - sw.LR * (np.asarray(g_w) + L1 * np.sign(w))
        crossed = alive & (w * stepped < 0.0)
        w = np.where(alive, stepped, w)  # a removed weight is not stepped
        alive = alive & ~crossed
        # The rule proposes the kernel's entries in order: the first free ones.
        free = np.flatnonzero(~alive.reshape(-1))
        back = free if regrown_a_step is None else free[:regrown_a_step]
        w.reshape(-1)[back] = 0.0
        alive.reshape(-1)[back] = True
        history.append((w.copy(), alive.copy()))
    return history


@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize("regrown_a_step", [None, 1])
def test_a_shared_layer_rewires_as_the_masked_pure_function(
    regrown_a_step: int | None, batch: int | None
) -> None:
    net = network(regrown_a_step)
    static, state = net.build(sw.KEY)
    step = px.make_step(net, static, batch_size=batch)
    x = sw.X if batch is None else np.stack([sw.X] * batch)
    t = sw.TARGET if batch is None else np.stack([sw.TARGET] * batch)
    given = px.StepInputs(inputs=jnp.asarray(x), targets=jnp.asarray(t))
    expected = in_numpy(regrown_a_step)
    removed = sum(int((~alive).sum()) for _, alive in expected)
    if regrown_a_step == 1:
        assert removed > 0  # at one a step, some weights wait to be grown back

    for kernel, alive in expected:
        state = step(state, given).state

        uses = pruning.uses_left(net, static, state)
        np.testing.assert_array_equal(uses, np.where(alive, sw.POSITIONS, 0))
        np.testing.assert_allclose(
            sw.kernel(state)[alive], kernel[alive], rtol=2e-4, atol=1e-6
        )
        assert not bool(state.overflow) and not bool(state.needs_resort)


def test_the_weights_cross_zero_and_are_grown_back() -> None:
    # What the comparison above rests on: the run does remove and regrow weights.
    history = in_numpy(None)
    zeros = sum(int((kernel == 0.0).sum()) for kernel, _ in history)

    assert zeros >= 2
    assert all(alive.all() for _, alive in history)


def test_a_shared_layer_and_a_private_layer_rewire_side_by_side() -> None:
    class Negative(px.policies.PruneConnPolicy):
        def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
            return c[px.WEIGHT, cid] < 0.0

    pairs = growth.Pairs()
    net = network(
        None,
        prune=px.policies.Prune(conn=Negative()),
        grow=px.policies.Grow(conn=pairs),
    )
    static, state = net.build(sw.KEY)
    step = px.make_step(net, static)
    given = px.StepInputs(inputs=jnp.asarray(sw.X), targets=jnp.asarray(sw.TARGET))
    head = net.topology.more[0]
    start = px.inspect.connections(net, (static, state), head).src.size

    grown = 0
    for _ in range(STEPS):
        state = step(state, given).state
        grown += int(state.grown)
        # The shared layer grows back every weight it removes; the head never
        # holds more connections than it started with.
        np.testing.assert_array_equal(
            pruning.uses_left(net, static, state), sw.POSITIONS
        )
        assert px.inspect.connections(net, (static, state), head).src.size <= start

    assert grown > 0
