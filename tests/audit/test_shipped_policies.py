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

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px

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
