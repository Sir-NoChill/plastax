"""Removing a shared weight at all its uses: a pruning that says `per = "weight"`.

Plan `plans/20261130T230126Z-whole-weight-prune-grow.md` (workspace root), K1 to K4 and
stage 1. In RigL, SET and PyTorch's pruning a weight of a shared layer is one entry of
the kernel, and removing it removes it at every position. A network that has done so
computes what the same layer does as a pure function with that entry masked.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
from plastax.layers import BuildError, Dense
from plastax.phases._prune_fusion import plan_prune_fusion

from . import test_shared_weights as sw

POSITIONS, D_IN, D_OUT = sw.POSITIONS, sw.D_IN, sw.D_OUT


class Heavier:
    """Removes a weight above a threshold, at every use."""

    per = "weight"

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    def predicate(self, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] > self.threshold


class FromFirstPosition:
    """Asks about one use: is its source one of the first position's inputs?"""

    per = "weight"

    def predicate(self, c: Any, cid: Any, g: Any) -> Any:
        return c[px.FROM_ID, cid] < D_IN


def live(net: Any, static: Any, state: Any) -> Any:
    return px.inspect.connections(net, (static, state), net.topology.fc)


def uses_left(net: Any, static: Any, state: Any) -> np.ndarray:
    """How many uses each weight of the kernel still has, as `(D_OUT, D_IN)`."""
    read = live(net, static, state)
    first_out = int(read.dst.min()) if read.dst.size else 0
    counts = np.zeros((D_OUT, D_IN), np.int64)
    np.add.at(counts, ((read.dst - first_out) % D_OUT, read.src % D_IN), 1)
    return counts


@pytest.mark.parametrize("batch", [None, 2])
def test_a_weight_the_predicate_holds_for_loses_every_use(batch: int | None) -> None:
    net = sw.network(sw.shared_layer(), prune=px.policies.Prune(conn=Heavier(0.15)))
    x = sw.X if batch is None else np.stack([sw.X] * batch)
    extra = (
        {} if batch is None else {"batch_reduction": px.policies.MeanFloatFirstRest()}
    )
    net = type("Net", (net,), extra)

    static, state = sw.stepped(net, x)

    removed = sw.W > 0.15
    assert 0 < removed.sum() < removed.size
    np.testing.assert_array_equal(
        uses_left(net, static, state), np.where(removed, 0, POSITIONS)
    )
    # A weight is alive when one of its uses is: the store is not written.
    np.testing.assert_array_equal(sw.kernel(state), sw.W)


def test_the_layer_then_computes_the_kernel_with_those_entries_masked() -> None:
    net = sw.network(sw.shared_layer(), prune=px.policies.Prune(conn=Heavier(0.15)))
    static, state = sw.stepped(net)

    result = px.make_step(net, static)(
        state, px.StepInputs(inputs=jnp.asarray(sw.X), targets=None)
    )
    ids = np.asarray(static.output_ids)
    out = np.asarray(result.state.units["activation"])[ids].reshape(POSITIONS, D_OUT)

    masked = np.where(sw.W > 0.15, 0.0, sw.W)
    np.testing.assert_allclose(out, sw.X @ masked.T, rtol=1e-6, atol=1e-6)


def test_a_weight_is_given_one_answer_whatever_its_uses_would_say() -> None:
    # Asked of each use, this predicate holds for the first position's uses alone.
    # Asked of a weight, the answer is that of its lowest live use, which is in the
    # first position for every weight: every weight goes, at every position.
    net = sw.network(
        sw.shared_layer(), prune=px.policies.Prune(conn=FromFirstPosition())
    )

    static, state = sw.stepped(net)

    assert live(net, static, state).src.size == 0


def test_the_same_predicate_per_use_removes_those_uses_alone() -> None:
    class PerUse(px.policies.PruneConnPolicy):
        def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
            return c[px.FROM_ID, cid] < D_IN

    net = sw.network(sw.shared_layer(), prune=px.policies.Prune(conn=PerUse()))

    static, state = sw.stepped(net)

    np.testing.assert_array_equal(uses_left(net, static, state), POSITIONS - 1)


def pruned_and_trained(threshold: float) -> type[px.Network[None]]:
    """`sw.trained` with SGD, the shared layer removing its heavy weights."""
    head = Dense(1, bias=False, init=px.init.array(sw.W2))
    return sw.network(
        sw.shared_layer(prune=px.policies.Prune(conn=Heavier(threshold))),
        head,
        forward=px.policies.Forward(conn=sw.LinearForward(), unit=sw.WeightedSum()),
        backward=px.policies.Backward(conn=sw.SendGrad(), unit=sw.KeepGrad()),
        loss=sw.SquaredError(),
        optimizer=px.optim.sgd(sw.LR, sw.GRAD),
        extra_unit_fields=(sw.GRAD, sw.SEED),
        batch_reduction=px.policies.MeanFloatFirstRest(),
    )


@pytest.mark.parametrize("batch", [None, 2])
def test_training_goes_on_as_the_pure_function_with_the_entries_masked(
    batch: int | None,
) -> None:
    """Two SGD steps; the heavy weights are removed at the end of the first."""
    grads = jax.grad(sw.loss_of, argnums=(0, 1))
    w, w2 = jnp.asarray(sw.W), jnp.asarray(sw.W2)
    g_w, g_w2 = grads(w, w2)
    w1, w21 = w - sw.LR * g_w, w2 - sw.LR * g_w2
    # Between the second and the third largest weight after the first step.
    ordered = np.sort(np.asarray(w1).ravel())
    threshold = float((ordered[-2] + ordered[-3]) / 2)
    keep = np.asarray(w1) <= threshold
    assert (~keep).sum() == 2
    g_w, _ = grads(w1 * keep, w21)
    expected = np.where(keep, np.asarray(w1 - sw.LR * g_w), np.asarray(w1))

    net = pruned_and_trained(threshold)
    x = sw.X if batch is None else np.stack([sw.X] * batch)
    t = sw.TARGET if batch is None else np.stack([sw.TARGET] * batch)
    static, state = sw.stepped(net, x, targets=t, steps=2)

    # A weight that is left is stepped by the gradient of the masked function; a
    # removed weight has no live use, is not stepped, and keeps its last value.
    np.testing.assert_allclose(sw.kernel(state), expected, rtol=1e-4, atol=1e-6)
    np.testing.assert_array_equal(
        uses_left(net, static, state), np.where(keep, POSITIONS, 0)
    )


def test_a_pruning_per_weight_is_not_fused_into_the_forward_sweep() -> None:
    net = sw.network(sw.shared_layer(), prune=px.policies.Prune(conn=Heavier(0.15)))
    static, state = net.build(sw.KEY)

    plan = plan_prune_fusion(net, static, state.globals_, engine="xla")

    assert not plan.fused and "whole shared weights" in plan.reason


# --------------------------------------------------------------------------- #
# What is refused when the network is built
# --------------------------------------------------------------------------- #
def refusal(net: type[px.Network[None]]) -> str:
    with pytest.raises(BuildError) as refused:
        net.build(sw.KEY)
    return str(refused.value)


def test_per_weight_on_a_layer_that_does_not_share_is_refused() -> None:
    private = Dense(D_OUT, bias=False, prune=px.policies.Prune(conn=Heavier(0.1)))

    message = refusal(sw.network(private))

    assert 'Heavier (the pruning of fc/weight) has per = "weight"' in message
    assert "does not share weights" in message
    assert "predicate(self, u, c, cid, g)" in message


def test_a_network_wide_pruning_per_weight_needs_every_layer_to_share() -> None:
    net = sw.network(
        sw.shared_layer(),
        Dense(1, bias=False),
        prune=px.policies.Prune(conn=Heavier(0.1)),
    )

    message = refusal(net)

    assert "(the pruning of more/0/weight)" in message
    assert "does not share weights" in message


def test_a_predicate_per_weight_takes_no_units() -> None:
    class WithUnits:
        per = "weight"

        def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
            return c[px.WEIGHT, cid] > 0.0

    message = refusal(
        sw.network(sw.shared_layer(), prune=px.policies.Prune(conn=WithUnits()))
    )

    assert "its predicate takes 4 arguments after self" in message
    assert "`predicate(self, c, cid, g)`" in message


def test_per_is_use_or_weight() -> None:
    class Odd(px.policies.PruneConnPolicy):
        per = "kernel"

        def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
            return c[px.WEIGHT, cid] > 0.0

    message = refusal(
        sw.network(sw.shared_layer(), prune=px.policies.Prune(conn=Odd()))
    )

    assert "has per = 'kernel'" in message and '"use"' in message
