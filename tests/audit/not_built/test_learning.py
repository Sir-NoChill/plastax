"""Domain: learning. Its specification of what is not built: the backward pass of the
shipped policies and SGD against `jax.grad`, and losses and outputs.

Every test here is marked `not_built` and waits for the missing pieces its mark names:
the topology written as a call over handles and the shipped policies (`px.activations`,
`px.Config`, `px.Phases`, `px.Writes`, `px.policies.SumThenActivate`, `WeightedSum`,
`WeightedSumBackward`, `ActivationBackward`, `SquaredErrorLossPolicy`), `px.UnitsRef`,
the fields `px.policies.GRAD` and `px.policies.SEED`, a loss given to a handle,
`px.NO_LOSS` and `px.ShapeError`. What is built of this domain is in
`tests/audit/test_learning.py`.

The input, target and weights are those of `nets.py`. Matrices are destinations by
sources.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px

from .. import nets, support
from ..nets import T2, W23, W34, X4
from ..test_learning import LR, f32

# --------------------------------------------------------------------------- #
# Not built: the backward pass of the shipped policies, against `jax.grad`
# --------------------------------------------------------------------------- #
# The loss is squared error, 0.5 * sum((y - t)^2), so the seed at the outputs is y - t.
# Plastax does not differentiate policies: these check that the backward policies it
# ships, and its SGD, produce the gradient.
# The input, target and two layers of weights are those of `nets.py`: `X4`, `T2`, `W34`
# (3 by 4) and `W23` (2 by 3). `V6` is six units over the same input.
V6 = (np.arange(24, dtype=f32).reshape(6, 4) - 11.0) / 20.0
SHIPPED = (
    "px.activations, px.Config, px.Phases, px.Writes, px.policies.SumThenActivate, "
    "WeightedSum, WeightedSumBackward, ActivationBackward, SquaredErrorLossPolicy"
)


def two_tanh_layers() -> tuple[Any, ...]:
    tanh = px.activations.tanh
    fc1, fc2 = nets.dense(W34), nets.dense(W23)
    model = support.topology(lambda m, x: m.fc2(tanh(m.fc1(x))), fc1=fc1, fc2=fc2)
    return model, X4, [fc1, fc2], (W34, W23), lambda a, b, x: b @ jnp.tanh(a @ x)


def a_bias() -> tuple[Any, ...]:
    fc = nets.dense(W23, bias=True, bias_init=px.init.constant(0.5))
    model = support.topology(lambda m, x: m.fc(x), fc=fc)
    # The bias is read through the outputs: d/db of the loss is the seed itself.
    start = (W23, np.full(2, 0.5, f32))
    return model, X4[:3], [fc], start, lambda a, b, x: a @ x + b


def a_residual_connection() -> tuple[Any, ...]:
    tanh = px.activations.tanh
    w_a = np.eye(4, dtype=f32) * 0.5 + 0.1
    w_b = (np.arange(16, dtype=f32).reshape(4, 4) - 8.0) / 20.0
    w_out = np.array([[1.0, -1.0, 0.5, 2.0], [0.0, 0.5, -0.5, 1.0]], f32)
    fa, fb, out = nets.dense(w_a), nets.dense(w_b), nets.dense(w_out)

    def call(m: Any, x: Any) -> Any:
        h = tanh(m.fa(x))
        return m.out(tanh(m.fb(h) + h))

    def f(a: jax.Array, b: jax.Array, o: jax.Array, x: jax.Array) -> jax.Array:
        h = jnp.tanh(a @ x)
        return o @ jnp.tanh(b @ h + h)

    model = support.topology(call, fa=fa, fb=fb, out=out)
    return model, X4, [fa, fb, out], (w_a, w_b, w_out), f


@pytest.mark.not_built(SHIPPED)
@pytest.mark.parametrize(
    "declare",
    [two_tanh_layers, a_bias, a_residual_connection],
    ids=lambda f: f.__name__,
)
def test_one_step_of_the_shipped_policies_is_the_gradient_step_of_jax_grad(
    declare: Callable[[], tuple[Any, ...]],
) -> None:
    model, x, layers, start, f = declare()
    net = support.network(model, input_shape=x.shape, **support.learned(LR))
    r = support.Runner(net)
    result = r.step(x, T2)

    grads = jax.grad(lambda p: 0.5 * jnp.sum((f(*p, x) - T2) ** 2))(start)
    stepped = [np.asarray(p - LR * g) for p, g in zip(start, grads, strict=True)]
    # The outputs of a step come from before its update.
    support.close(result.outputs, f(*start, x))
    for layer, expected in zip(layers, stepped, strict=False):
        support.close(r.weights(layer), expected)
    # What the layers do not show (a bias; the weight 1 of the connections that `+`
    # wrote, which are not trained) the next forward pass does.
    support.close(r.predict(x).outputs, f(*stepped, x))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


# The activation's value, and the derivative its backward half uses. LTU is a 0/1 step
# forward and the sigmoid's derivative backward: it need not be the true one.
ACTIVATIONS: dict[str, tuple[Callable[..., Any], Callable[..., Any]]] = {
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "ltu": (lambda z: (z > 0).astype(f32), lambda z: sigmoid(z) * (1.0 - sigmoid(z))),
}


@pytest.mark.not_built(SHIPPED, "px.UnitsRef", "px.policies.GRAD")
@pytest.mark.parametrize("name", ACTIVATIONS)
def test_the_grad_field_is_the_gradient_at_the_pre_activation(name: str) -> None:
    activation = getattr(px.activations, name)
    value, derivative = ACTIVATIONS[name]
    hidden, out = px.UnitsRef("hidden"), px.UnitsRef("out")
    fc1, fc2 = nets.dense(W34), nets.dense(W23)

    def call(m: Any, x: Any) -> Any:
        return m.fc2(activation(m.fc1(x)).bind(hidden)).bind(out)

    model = support.topology(call, fc1=fc1, fc2=fc2)
    r = support.Runner(support.network(model, input_shape=(4,), **support.learned(LR)))
    r.step(X4, T2)

    z1 = W34 @ X4
    seed = W23 @ value(z1) - T2
    at_hidden = (W23.T @ seed) * derivative(z1)
    support.close(r.field(px.policies.GRAD, out), seed)
    support.close(r.field(px.policies.GRAD, hidden), at_hidden)
    support.close(r.weights(fc2), W23 - LR * np.outer(seed, value(z1)))
    support.close(r.weights(fc1), W34 - LR * np.outer(at_hidden, X4))


# --------------------------------------------------------------------------- #
# Not built: losses and outputs
# --------------------------------------------------------------------------- #
# A loss sees a group of units. For a regular grid of groups the handle's shape gives
# the groups and the loss runs over its last axis; otherwise a loss is applied to each
# handle and targets are matched by position.
def cross_entropy(logits: Any, target: Any) -> jax.Array:
    return -jnp.sum(target * jax.nn.log_softmax(logits, axis=-1))


def one_group() -> tuple[Any, ...]:
    fc = nets.dense(W34)
    model = support.topology(lambda m, x: m.fc(x), fc=fc)
    loss = px.policies.SoftmaxCrossEntropyLossPolicy(seed=px.policies.SEED)
    target = np.array([0.0, 1.0, 0.0], f32)
    return model, loss, [fc], (W34,), target, lambda w: cross_entropy(w @ X4, target)


def a_grid_of_groups_over_the_last_axis() -> tuple[Any, ...]:
    fc = nets.dense(V6)
    model = support.topology(lambda m, x: m.fc(x).reshape(2, 3), fc=fc)
    loss = px.policies.SoftmaxCrossEntropyLossPolicy(seed=px.policies.SEED, axis=-1)
    target = np.array([[0, 1, 0], [1, 0, 0]], f32)

    def reference(w: jax.Array) -> jax.Array:
        return cross_entropy((w @ X4).reshape(2, 3), target)

    return model, loss, [fc], (V6,), target, reference


def a_loss_on_each_handle_with_targets_by_position() -> tuple[Any, ...]:
    identity = px.activations.identity
    ce = px.policies.SoftmaxCrossEntropyLossPolicy(seed=px.policies.SEED)
    head_a, head_b = nets.dense(V6[:3]), nets.dense(V6[3:5])

    def call(m: Any, x: Any) -> Any:
        return identity(m.a(x), loss=ce), identity(m.b(x), loss=ce)

    model = support.topology(call, a=head_a, b=head_b)
    targets = (np.array([0, 0, 1], f32), np.array([1, 0], f32))

    def reference(a: jax.Array, b: jax.Array) -> jax.Array:
        return cross_entropy(a @ X4, targets[0]) + cross_entropy(b @ X4, targets[1])

    # The network's own loss is None: every output handle supplies its own.
    return model, None, [head_a, head_b], (V6[:3], V6[3:5]), targets, reference


@pytest.mark.not_built(SHIPPED, "px.policies.SEED", "a loss given to a handle")
@pytest.mark.parametrize(
    "declare",
    [
        one_group,
        a_grid_of_groups_over_the_last_axis,
        a_loss_on_each_handle_with_targets_by_position,
    ],
    ids=lambda f: f.__name__,
)
def test_softmax_cross_entropy_is_one_softmax_for_each_group_of_outputs(
    declare: Callable[[], tuple[Any, ...]],
) -> None:
    model, loss, layers, start, targets, reference = declare()
    net = support.network(model, input_shape=(4,), **support.learned(LR), loss=loss)
    r = support.Runner(net)
    result = r.step(X4, targets)

    support.close(result.loss, reference(*start))
    grads = jax.grad(lambda p: reference(*p))(tuple(jnp.asarray(w) for w in start))
    for layer, w, g in zip(layers, start, grads, strict=True):
        support.close(r.weights(layer), w - LR * np.asarray(g))


@pytest.mark.not_built(SHIPPED)
@pytest.mark.parametrize("returned", ["a_reshaped_handle", "several_handles"])
def test_outputs_have_the_shape_the_topology_returned(returned: str) -> None:
    if returned == "a_reshaped_handle":
        model = support.topology(lambda m, x: m.fc(x).reshape(2, 3), fc=nets.dense(V6))
        expected: Any = (V6 @ X4).reshape(2, 3)
    else:
        model = support.topology(
            lambda m, x: (m.a(x), m.b(x)), a=nets.dense(V6[:3]), b=nets.dense(V6[3:5])
        )
        expected = (V6[:3] @ X4, V6[3:5] @ X4)
    outputs = (
        support.Runner(support.network(model, input_shape=(4,))).predict(X4).outputs
    )

    if returned == "several_handles":
        assert isinstance(outputs, tuple)
    jax.tree.map(support.close, outputs, expected)


@pytest.mark.not_built(SHIPPED, "px.UnitsRef", "px.policies.SEED")
def test_a_custom_loss_sees_the_output_units_and_writes_its_seed_there() -> None:
    @px.policy
    class ErrorTimesTwo(px.policies.LossPolicy[px.Globals]):
        """loss = sum((y - t)^2); the value it returns as the seed is 2 * (y - t)."""

        seed: px.UnitField[np.float32]

        def calculate_loss(
            self, u: Any, outputs: Any, targets: Any, g: Any
        ) -> tuple[Any, Any]:
            error = u.gather(px.ACTIVATION, outputs) - targets
            return jnp.sum(error * error), 2.0 * error

    seed = px.policies.SEED
    hidden, out = px.UnitsRef("hidden"), px.UnitsRef("out")
    fc1, fc2 = nets.dense(V6[:3]), nets.dense(W23)
    model = support.topology(
        lambda m, x: m.fc2(m.fc1(x).bind(hidden)).bind(out), fc1=fc1, fc2=fc2
    )
    net = support.network(
        model, input_shape=(4,), **support.learned(LR), loss=ErrorTimesTwo(seed=seed)
    )
    r = support.Runner(net)
    result = r.step(X4, T2)

    error = W23 @ V6[:3] @ X4 - T2
    support.close(result.loss, np.sum(error**2))
    support.close(r.field(seed, out), 2.0 * error)
    support.close(r.field(seed, hidden), np.zeros(3, f32))  # at the outputs only
    support.close(r.weights(fc2), W23 - LR * np.outer(2.0 * error, V6[:3] @ X4))


@pytest.mark.not_built(SHIPPED, "px.NO_LOSS")
@pytest.mark.open_question(
    "How a network says it has no loss at all (a reservoir). `loss = None` already "
    "means 'every output handle supplies its own'. `px.NO_LOSS` is a guess."
)
def test_a_network_with_no_loss_runs_forward_and_has_no_loss_value() -> None:
    model = support.topology(lambda m, x: m.fc(x), fc=nets.dense(V6))
    net = support.network(model, input_shape=(4,), optimizer=None, loss=px.NO_LOSS)
    result = support.Runner(net).step(X4)

    support.close(result.outputs, V6 @ X4)
    assert result.loss is None


# --------------------------------------------------------------------------- #
# What is refused, and what the user is told
# --------------------------------------------------------------------------- #
def targets_of_the_wrong_shape() -> None:
    model = support.topology(lambda m, x: m.fc(x).reshape(2, 3), fc=nets.dense(V6))
    support.Runner(support.network(model, input_shape=(4,))).step(X4, np.zeros(6, f32))


# (id, declaration, error type, message, the names it waits for when it is not built)
REFUSED: list[
    tuple[str, Callable[[], Any], type[Exception], str | None, str | None]
] = [
    (
        "targets_of_the_wrong_shape_at_the_step",
        targets_of_the_wrong_shape,
        Exception,  # px.ShapeError, which is not a name yet
        "targets",
        f"px.ShapeError, {SHIPPED}",
    ),
]


@pytest.mark.parametrize(
    ("declare", "error", "message"),
    [
        pytest.param(
            *row[1:4],
            id=row[0],
            marks=[pytest.mark.not_built(row[4])] if row[4] else [],
        )
        for row in REFUSED
    ],
)
def test_a_declaration_that_cannot_run_is_refused_with_its_reason(
    declare: Callable[[], Any], error: type[Exception], message: str | None
) -> None:
    with pytest.raises(error, match=message) as refused:
        declare()
    if error is Exception:
        assert isinstance(refused.value, px.ShapeError)
