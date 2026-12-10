"""Domain: the shipped policies of backpropagation, and the activations.

A network written with `px.policies.WeightedSum`, `SumThenActivate`, their backward
halves and `SquaredErrorLossPolicy` lists no field of its own, and learns as the same
network written as a function and differentiated by `jax.grad`. That is the rule
every test here comes back to.

The network is 4 inputs -> `hidden` (3 units, the activation under test) -> `out`
(2 units, no activation), with the weights of `nets.py`. Matrices are destinations
by sources.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl

from . import nets
from .nets import DENSE, LR, T2, W23, W34, X4

P = px.policies
STEPS = 3
# A second sample, so that a batch has two that differ.
X4_B = np.array([-0.5, 1.5, 0.25, -1.0], np.float32)
T2_B = np.array([1.0, 0.5], np.float32)

SMOOTH = {
    "identity": px.activations.identity,
    "relu": px.activations.relu,
    "tanh": px.activations.tanh,
    "sigmoid": px.activations.sigmoid,
}


def network(
    activation: px.activations.Activation,
    hint: px.Hint | None = None,
    *,
    derivative_of: px.activations.Activation | None = None,
    **fields: Any,
) -> type[px.Network[Any]]:
    """The network, written with the shipped policies and nothing else.

    `derivative_of` is the activation the hidden layer's backward half names, when
    it is not the forward half's. `fields` are fields the policies are handed in
    place of `px.policies.GRAD` and `SEED`.
    """
    grad = fields.get("grad", P.GRAD)
    hidden = P.SumThenActivate(activation=activation)
    out = P.SumThenActivate()
    going_back = P.ActivationBackward(
        pre=hidden.pre, activation=derivative_of or activation, **fields
    )
    topology = nets.chain(
        hidden=nets.dense(
            W34,
            hint=hint,
            forward=P.Forward(unit=hidden),
            backward=P.Backward(unit=going_back),
        ),
        out=nets.dense(W23, hint=hint),
    )
    attributes = {
        "topology": topology,
        "input_shape": (4,),
        "forward": P.Forward(conn=P.WeightedSum(), unit=out),
        "backward": P.Backward(
            conn=P.WeightedSumBackward(grad=grad),
            unit=P.ActivationBackward(pre=out.pre, **fields),
        ),
        "loss": P.SquaredErrorLossPolicy(
            **({"seed": fields["seed"]} if "seed" in fields else {})
        ),
        "optimizer": px.optim.sgd(LR, grad),
        "batch_reduction": P.MeanFloatFirstRest(),
    }
    return type("Net", (px.Network,), attributes)


def loss_of(
    weights: tuple[Any, Any], x: Any, t: Any, activation: px.activations.Activation
) -> jax.Array:
    """The same network as a function: half the squared error of one sample."""
    w1, w2 = weights
    diff = w2 @ activation.fn(w1 @ x) - t
    return 0.5 * jnp.sum(diff * diff)


def descended(
    activation: px.activations.Activation, xs: np.ndarray, ts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The weights after `STEPS` steps of gradient descent on the mean loss."""

    def mean_loss(weights: tuple[Any, Any]) -> jax.Array:
        return jnp.mean(
            jax.vmap(lambda x, t: loss_of(weights, x, t, activation))(xs, ts)
        )

    weights = (jnp.asarray(W34), jnp.asarray(W23))
    for _ in range(STEPS):
        g1, g2 = jax.grad(mean_loss)(weights)
        weights = (weights[0] - LR * g1, weights[1] - LR * g2)
    return np.asarray(weights[0]), np.asarray(weights[1])


# --------------------------------------------------------------------------- #
# Learning
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize("hint", [None, DENSE], ids=["rows", "dense"])
@pytest.mark.parametrize("activation", SMOOTH.values(), ids=SMOOTH.keys())
def test_a_network_of_shipped_policies_learns_as_jax_grad_says(
    activation: px.activations.Activation, hint: px.Hint | None, batch: int | None
) -> None:
    if batch is None:
        xs, ts = X4[None], T2[None]
        run = nets.Run(network(activation, hint)).step(X4, T2, STEPS)
    else:
        xs, ts = np.stack([X4, X4_B]), np.stack([T2, T2_B])
        run = nets.Run(network(activation, hint), batch=batch).step(xs, ts, STEPS)

    w1, w2 = descended(activation, xs, ts)

    assert not np.allclose(w1, W34)  # the hidden layer was trained too
    np.testing.assert_allclose(run.layer("hidden")["weight"], w1, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(
        run.layer("out", "hidden")["weight"], w2, rtol=1e-4, atol=1e-6
    )


def test_the_loss_is_half_the_sum_of_squares_and_its_seed_the_difference() -> None:
    run = nets.Run(network(px.activations.tanh)).step(X4, T2)

    out = W23 @ np.tanh(W34 @ X4)
    np.testing.assert_allclose(run.losses[0], 0.5 * np.sum((out - T2) ** 2), rtol=1e-5)
    np.testing.assert_allclose(run.units("out", P.SEED), out - T2, rtol=1e-5)


# --------------------------------------------------------------------------- #
# What the fields hold
# --------------------------------------------------------------------------- #
def test_pre_holds_the_sum_and_grad_the_gradient_at_it() -> None:
    run = nets.Run(network(px.activations.tanh)).step(X4, T2)
    # A policy made alike is the same policy, so this is the hidden layer's field.
    pre = P.SumThenActivate(activation=px.activations.tanh).pre

    z = W34 @ X4
    seed = W23 @ np.tanh(z) - T2
    np.testing.assert_allclose(run.units("hidden", pre), z, rtol=1e-5)
    # At an output with no activation the gradient is the loss's seed. At a hidden
    # unit it is what came back times the derivative: dL/dz, not dL/da.
    np.testing.assert_allclose(run.units("out", P.GRAD), seed, rtol=1e-5)
    np.testing.assert_allclose(
        run.units("hidden", P.GRAD), (W23.T @ seed) * (1 - np.tanh(z) ** 2), rtol=1e-5
    )


def test_a_backward_half_uses_the_derivative_of_the_activation_it_names() -> None:
    # The derivative need not be the true one. LTU is a step going forward; going
    # back it uses a sigmoid's derivative, read at the pre-activation.
    run = nets.Run(network(px.activations.ltu)).step(X4, T2)

    z = W34 @ X4
    stepped = (z > 0).astype(np.float32)
    seed = W23 @ stepped - T2
    s = 1 / (1 + np.exp(-z))
    np.testing.assert_array_equal(run.units("hidden"), stepped)
    np.testing.assert_allclose(
        run.units("hidden", P.GRAD), (W23.T @ seed) * s * (1 - s), rtol=1e-5
    )


def test_the_two_halves_of_a_layer_are_not_checked_against_each_other() -> None:
    # A tanh layer whose backward half names relu builds and runs, with relu's slope.
    net = network(px.activations.tanh, derivative_of=px.activations.relu)
    run = nets.Run(net).step(X4, T2)

    z = W34 @ X4
    seed = W23 @ np.tanh(z) - T2
    np.testing.assert_allclose(
        run.units("hidden", P.GRAD), (W23.T @ seed) * (z > 0), rtol=1e-5
    )


def test_a_network_of_shipped_policies_lists_no_field() -> None:
    net = network(px.activations.tanh)

    names = {field.name for field in net.fields()[0]}

    # `grad` and `seed` are shared by every policy that was not handed another; each
    # distinct forward half has a `pre` of its own.
    assert {"grad", "seed"} <= names
    assert {name for name in names if name.endswith(".pre")} == {
        "plastax.policies.SumThenActivate(activation=tanh).pre",
        "plastax.policies.SumThenActivate(activation=identity).pre",
    }
    assert P.SumThenActivate() == P.SumThenActivate()
    assert P.SumThenActivate().pre is not P.SumThenActivate(px.activations.tanh).pre


def test_the_policies_can_be_handed_other_fields_than_grad_and_seed() -> None:
    mine = px.UnitField[np.float32]("my_grad")
    seeded = px.UnitField[np.float32]("my_seed")
    net = network(px.activations.tanh, grad=mine, seed=seeded)

    run = nets.Run(net).step(X4, T2, STEPS)

    w1, w2 = descended(px.activations.tanh, X4[None], T2[None])
    np.testing.assert_allclose(run.layer("hidden")["weight"], w1, rtol=1e-4, atol=1e-6)
    names = {field.name for field in net.fields()[0]}
    assert {"my_grad", "my_seed"} <= names and not {"grad", "seed"} & names


# --------------------------------------------------------------------------- #
# Activations
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("activation", SMOOTH.values(), ids=SMOOTH.keys())
def test_a_shipped_derivative_is_the_derivative_of_its_function(
    activation: px.activations.Activation,
) -> None:
    # Away from 0, where relu has no derivative.
    xs = jnp.asarray([-2.0, -0.5, 0.3, 1.7], jnp.float32)

    ys = jax.vmap(activation.fn)(xs)

    np.testing.assert_allclose(
        jax.vmap(activation.derivative)(xs, ys),
        jax.vmap(jax.grad(activation.fn))(xs),
        rtol=1e-5,
    )


def test_an_activation_is_a_value() -> None:
    assert px.activations.Tanh() == px.activations.tanh
    assert hash(px.activations.Tanh()) == hash(px.activations.tanh)
    assert px.activations.tanh != px.activations.relu
    assert repr(px.activations.tanh) == "tanh"


# --------------------------------------------------------------------------- #
# What is refused
# --------------------------------------------------------------------------- #
def test_a_backward_half_cannot_be_made_without_the_pre_activation_it_reads() -> None:
    with pytest.raises(TypeError, match="required.*'pre'"):
        P.ActivationBackward(activation=px.activations.tanh)


# --------------------------------------------------------------------------- #
# An activation on a layer, and on a handle
# --------------------------------------------------------------------------- #
class Handled(pxl.Module):
    """4 inputs -> `hidden` -> `out`, with `on_hidden` applied to `hidden`'s handle."""

    def __init__(self, on_hidden: Any, **hidden: Any) -> None:
        self.on_hidden = on_hidden
        self.hidden_given = hidden

    def setup(self) -> None:
        self.hidden = nets.dense(W34, **self.hidden_given)
        self.out = nets.dense(W23)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        return self.out(self.on_hidden(self.hidden(x)))


def handled(topology: pxl.Module, **fields: Any) -> type[px.Network[Any]]:
    """The network of `network`, over a topology that gives `hidden` its halves."""
    grad = fields.get("grad", P.GRAD)
    out = P.SumThenActivate()
    attributes = {
        "topology": topology,
        "input_shape": (4,),
        "forward": P.Forward(conn=P.WeightedSum(), unit=out),
        "backward": P.Backward(
            conn=P.WeightedSumBackward(grad=grad),
            unit=P.ActivationBackward(pre=out.pre, **fields),
        ),
        "loss": P.SquaredErrorLossPolicy(
            **({"seed": fields["seed"]} if "seed" in fields else {})
        ),
        "optimizer": px.optim.sgd(LR, grad),
        "batch_reduction": P.MeanFloatFirstRest(),
    }
    return type("Net", (px.Network,), attributes)


def hidden_units(topology: pxl.Module) -> pxl.UnitBlock:
    """The block of units `hidden` made, as the topology's record holds it."""
    record = pxl.trace(topology, {"x": (4,)})
    (block,) = [b for b in record.unit_blocks if b.path[0] == "hidden"]
    return block


@pytest.mark.parametrize("activation", SMOOTH.values(), ids=SMOOTH.keys())
def test_an_activation_gives_the_two_unit_halves_of_a_layer(
    activation: px.activations.Activation,
) -> None:
    summed = P.SumThenActivate(activation=activation)

    assert activation.policies() == {
        "forward": P.Forward(unit=summed),
        "backward": P.Backward(
            unit=P.ActivationBackward(pre=summed.pre, activation=activation)
        ),
    }


@pytest.mark.parametrize("activation", SMOOTH.values(), ids=SMOOTH.keys())
def test_an_activation_on_a_handle_is_the_layer_given_its_policies(
    activation: px.activations.Activation,
) -> None:
    on_the_handle = hidden_units(Handled(activation))
    by_keyword = hidden_units(Handled(lambda h: h, **activation.policies()))

    assert on_the_handle.policies == by_keyword.policies
    assert on_the_handle.policies.forward == P.SumThenActivate(activation=activation)


@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize("hint", [None, DENSE], ids=["rows", "dense"])
@pytest.mark.parametrize("activation", SMOOTH.values(), ids=SMOOTH.keys())
def test_a_network_with_an_activation_on_a_handle_learns_as_jax_grad_says(
    activation: px.activations.Activation, hint: px.Hint | None, batch: int | None
) -> None:
    net = handled(Handled(activation, hint=hint))
    if batch is None:
        xs, ts = X4[None], T2[None]
        run = nets.Run(net).step(X4, T2, STEPS)
    else:
        xs, ts = np.stack([X4, X4_B]), np.stack([T2, T2_B])
        run = nets.Run(net, batch=batch).step(xs, ts, STEPS)

    w1, w2 = descended(activation, xs, ts)

    assert not np.allclose(w1, W34)
    np.testing.assert_allclose(run.layer("hidden")["weight"], w1, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(
        run.layer("out", "hidden")["weight"], w2, rtol=1e-4, atol=1e-6
    )


def test_an_activation_returns_the_handle_it_was_given() -> None:
    seen: list[tuple[pxl.Units, pxl.Units]] = []

    def apply(h: pxl.Units) -> pxl.Units:
        seen.append((h, px.activations.tanh(h)))
        return seen[-1][1]

    pxl.trace(Handled(apply), {"x": (4,)})

    assert seen[0][0] is seen[0][1]


def test_an_activation_reaches_a_layer_through_another_arrangement_of_its_units() -> (
    None
):
    tanh = px.activations.tanh

    block = hidden_units(Handled(lambda h: tanh(h.reshape(3, 1)).flatten()))

    assert block.policies.forward == P.SumThenActivate(activation=tanh)


def test_an_activation_on_a_handle_can_be_handed_other_fields() -> None:
    grad = px.UnitField("my_grad", np.float32)
    seed = px.UnitField("my_seed", np.float32)
    tanh = px.activations.tanh
    net = handled(
        Handled(lambda h: tanh(h, grad=grad, seed=seed)), grad=grad, seed=seed
    )

    run = nets.Run(net).step(X4, T2, STEPS)

    w1, _ = descended(tanh, X4[None], T2[None])
    np.testing.assert_allclose(run.layer("hidden")["weight"], w1, rtol=1e-4, atol=1e-6)
    assert tanh.policies(grad=grad, seed=seed)["backward"].unit.grad is grad


# What an activation on a handle refuses, each by the layer's name: (what is done to
# `hidden`'s handle, what `hidden` was given, what the message says).
relu, tanh = px.activations.relu, px.activations.tanh
REFUSED: dict[str, tuple[Callable[[pxl.Units], pxl.Units], dict[str, Any], str]] = {
    # A block of units has one unit policy, so an activation is on all of it.
    "part_of_a_layer": (
        lambda h: relu(h[:2]),
        {},
        r"2 of the 3 units of hidden\.units",
    ),
    "a_layer_with_unit_halves_of_its_own": (
        relu,
        {"forward": P.Forward(unit=P.SumThenActivate())},
        r"hidden\.units was given a forward unit policy of its own",
    ),
    "a_layer_given_an_activation_by_keyword": (
        relu,
        tanh.policies(),
        r"hidden\.units was given a forward unit policy of its own",
    ),
    "a_second_activation": (
        lambda h: relu(tanh(h)),
        {},
        r"the units of hidden\.units already have the activation tanh",
    ),
}


@pytest.mark.parametrize(
    ("on_hidden", "given", "message"), REFUSED.values(), ids=REFUSED.keys()
)
def test_an_activation_on_a_handle_refuses_what_a_block_of_units_cannot_have(
    on_hidden: Callable[[pxl.Units], pxl.Units], given: dict[str, Any], message: str
) -> None:
    with pytest.raises(pxl.BuildError, match=message):
        pxl.trace(Handled(on_hidden, **given), {"x": (4,)})


def test_an_activation_is_not_applied_to_the_inputs() -> None:
    class OnInputs(pxl.Module):
        def setup(self) -> None:
            self.fc = nets.dense(W34)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.fc(relu(x))

    with pytest.raises(pxl.BuildError, match="no layer made"):
        pxl.trace(OnInputs(), {"x": (4,)})


def test_an_activation_is_applied_to_a_handle_and_nothing_else() -> None:
    with pytest.raises(TypeError, match="a handle"):
        relu(np.zeros(3, np.float32))  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# A loss over groups of outputs: `axis=`
# --------------------------------------------------------------------------- #
# 4 inputs -> 6 units, returned as a (2, 3) grid. With `axis=-1` each row is a group
# with a softmax of its own, with `axis=0` each column, and with no axis the six
# outputs are one group. The loss of a step is the sum over its groups.
V6 = (np.arange(24, dtype=np.float32).reshape(6, 4) - 11.0) / 20.0
GRID_T = np.array([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3]], np.float32)
GRID_T_B = np.array([[0.1, 0.1, 0.8], [0.5, 0.4, 0.1]], np.float32)


def distributions(t: np.ndarray, axis: int | None) -> np.ndarray:
    """`t` scaled to sum to 1 in each group: the loss is given distributions."""
    return t / t.sum(axis=axis, keepdims=True)


class Grid(pxl.Module):
    """One layer of six units, returned in `shape`, or as `parts` handles."""

    def __init__(
        self, shape: tuple[int, ...] = (2, 3), hint: px.Hint | None = None
    ) -> None:
        self.shape = shape
        self.hint = hint

    def setup(self) -> None:
        self.fc = nets.dense(V6, hint=self.hint)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        return self.fc(x).reshape(self.shape)


def grouped(topology: pxl.Module, axis: int | None) -> type[px.Network[Any]]:
    """A network of shipped policies whose loss is a softmax along `axis`."""
    out = P.SumThenActivate()
    attributes = {
        "topology": topology,
        "input_shape": (4,),
        "forward": P.Forward(conn=P.WeightedSum(), unit=out),
        "backward": P.Backward(
            conn=P.WeightedSumBackward(), unit=P.ActivationBackward(pre=out.pre)
        ),
        "loss": P.SoftmaxCrossEntropyLossPolicy(axis=axis),
        "optimizer": px.optim.sgd(LR, P.GRAD),
        "batch_reduction": P.MeanFloatFirstRest(),
    }
    return type("Net", (px.Network,), attributes)


def grouped_loss(w: Any, x: Any, t: Any, axis: int | None) -> jax.Array:
    """The same loss written out: the cross-entropy of each group, summed."""
    logits = (w @ x).reshape(2, 3)
    return -jnp.sum(t * jax.nn.log_softmax(logits, axis=axis))


@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize("hint", [None, DENSE], ids=["rows", "dense"])
@pytest.mark.parametrize("axis", [-1, 0, 1, None])
def test_a_loss_with_an_axis_is_one_softmax_for_each_group_along_it(
    axis: int | None, hint: px.Hint | None, batch: int | None
) -> None:
    net = grouped(Grid(hint=hint), axis)
    t, t_b = distributions(GRID_T, axis), distributions(GRID_T_B, axis)
    if batch is None:
        xs, ts = X4[None], t[None]
        run = nets.Run(net).step(X4, t, STEPS)
    else:
        xs, ts = np.stack([X4, X4_B]), np.stack([t, t_b])
        run = nets.Run(net, batch=batch).step(xs, ts, STEPS)

    def mean_loss(w: Any) -> jax.Array:
        return jnp.mean(jax.vmap(lambda x, t: grouped_loss(w, x, t, axis))(xs, ts))

    w = jnp.asarray(V6)
    first = float(mean_loss(w))
    for _ in range(STEPS):
        w = w - LR * jax.grad(mean_loss)(w)

    np.testing.assert_allclose(run.losses[0], first, rtol=1e-5)
    np.testing.assert_allclose(run.layer("fc")["weight"], w, rtol=1e-4, atol=1e-6)


def test_the_groups_of_a_loss_differ_from_one_group_of_every_output() -> None:
    t = distributions(GRID_T, -1)
    by_row = nets.Run(grouped(Grid(), -1)).step(X4, t)
    as_one = nets.Run(grouped(Grid(), None)).step(X4, t / 2.0)

    assert not np.isclose(by_row.losses[0], as_one.losses[0])
    # A group's seeds sum to the softmax's 1 less its targets' 1.
    seed = by_row.units("fc", P.SEED).reshape(2, 3)
    np.testing.assert_allclose(seed.sum(axis=-1), 0.0, atol=1e-6)


# (the topology, the loss's axis, what the message says)
NO_SUCH_AXIS: dict[str, tuple[Callable[[], pxl.Module], int, str]] = {
    "an_axis_past_the_last": (Grid, 2, r"axis=2.*shape \(2, 3\)"),
    "an_axis_before_the_first": (Grid, -3, r"axis=-3.*shape \(2, 3\)"),
    "an_axis_of_flat_outputs": (lambda: Grid((6,)), 1, r"axis=1.*shape \(6,\)"),
}


@pytest.mark.parametrize(
    ("topology", "axis", "message"), NO_SUCH_AXIS.values(), ids=NO_SUCH_AXIS.keys()
)
def test_a_loss_axis_the_outputs_do_not_have_is_refused_when_the_network_is_built(
    topology: Callable[[], pxl.Module], axis: int, message: str
) -> None:
    with pytest.raises(pxl.BuildError, match=message):
        grouped(topology(), axis).build(nets.KEY)


def test_a_loss_axis_is_refused_for_outputs_that_have_no_shape() -> None:
    # A topology that returns several handles is refused before its loss is read,
    # so outputs with no shape are those of a network built without a topology.
    from plastax.policies._loss import group_positions

    loss = P.SoftmaxCrossEntropyLossPolicy(axis=-1)

    with pytest.raises(pxl.BuildError, match="the outputs have no shape"):
        group_positions(loss, 6, None, "Net")
