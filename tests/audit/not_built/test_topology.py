"""Domain: what a topology creates, and the notation it is written in.

This is the specification of what is not built yet, on the helpers of `support.py`;
what runs today is in `tests/audit/test_topology.py`. The rule is the same: a handle
names units and holds no values, and the network that is built computes what the
same lines compute in numpy. Each test names what it waits for:

- arithmetic on handles (`+`, `-`, `*`, `sum`, `mean`), `px.activations`,
  `px.policies.SumThenActivate` and `px.Config`;
- named inputs (`px.Input`) and policies on them (`px.policy`,
  `Units.with_policies`);
- references to units (`px.UnitRef`, `px.UnitsRef`, `Units.bind`).

Matrices are destinations by sources.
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

from .. import support
from ..nets import W34, X4

# --------------------------------------------------------------------------- #
# Not built yet: arithmetic and activations on handles
#
# Two operands `a` and `b` are made from the single input by two dense layers with
# fixed weights, so their values are known: a = W34 @ X4 and b = WB4 @ X4.
# --------------------------------------------------------------------------- #
ARITHMETIC = (
    "arithmetic on handles (+, -, *, sum, mean), px.activations, "
    "px.policies.SumThenActivate, px.Config"
)
WB4 = np.array(
    [[0.5, -1.0, 2.0, 0.0], [1.5, 0.25, -0.75, 1.0], [0.0, 1.0, 0.5, -2.0]], np.float32
)
A, B = W34 @ X4, WB4 @ X4
GRID = np.outer(A, B)


def operands() -> dict[str, Any]:
    return {
        "fa": pxl.Dense(3, bias=False, init=px.init.array(W34)),
        "fb": pxl.Dense(3, bias=False, init=px.init.array(WB4)),
    }


def runner(call: Callable[..., Any], shape: tuple[int, ...], **layers: Any) -> Any:
    model = support.topology(call, **layers)
    return support.Runner(support.network(model, input_shape=shape))


def value(call: Callable[..., Any]) -> Any:
    """The output of `call(a, b)` on the two operand handles."""
    return runner(lambda m, x: call(m.fa(x), m.fb(x)), (4,), **operands()).predict(X4)


def softmax(s: Any, axis: int) -> Any:
    e = px.activations.exp(s)
    return e * px.activations.reciprocal(e.sum(axis=axis, keepdims=True))


def layer_norm(x: Any) -> Any:
    centred = x - x.mean(axis=-1, keepdims=True)
    variance = (centred * centred).mean(axis=-1, keepdims=True)
    return centred * px.activations.rsqrt(eps=1e-5)(variance)


def numpy_softmax(s: np.ndarray) -> np.ndarray:
    e = np.exp(s)
    return e / e.sum(axis=-1, keepdims=True)


def numpy_layer_norm(x: np.ndarray) -> np.ndarray:
    centred = x - x.mean(-1, keepdims=True)
    return centred / np.sqrt((centred**2).mean(-1, keepdims=True) + 1e-5)


VALUES: list[tuple[str, Callable[..., Any], Any]] = [
    ("add", lambda a, b: a + b, A + B),
    ("subtract", lambda a, b: a - b, A - B),
    ("multiply", lambda a, b: a * b, A * B),
    ("multiply_broadcast", lambda a, b: a[:, None] * b[None, :], GRID),
    ("add_broadcast", lambda a, b: a[:, None] + b[None, :], A[:, None] + B[None, :]),
    ("sum", lambda a, b: a.sum(axis=0), np.sum(A)),
    ("mean", lambda a, b: a.mean(axis=0), np.mean(A)),
    ("sum_scaled", lambda a, b: a.sum(axis=0, scale=0.25), 0.25 * np.sum(A)),
    ("sum_keepdims", lambda a, b: a.sum(axis=0, keepdims=True), A.sum(keepdims=True)),
    (
        "sum_of_product",
        lambda a, b: (a[:, None] * b[None, :]).sum(axis=-1),
        GRID.sum(-1),
    ),
    (
        "mean_of_product",
        lambda a, b: (a[:, None] * b[None, :]).mean(axis=0),
        GRID.mean(0),
    ),
    ("centre", lambda a, b: a - a.mean(axis=0, keepdims=True), A - A.mean()),
    ("square", lambda a, b: a * a, A * A),
    # An activation is applied to a handle, also to the result of an operation.
    ("exp_of_difference", lambda a, b: px.activations.exp(a - b), np.exp(A - B)),
    ("reciprocal", lambda a, b: px.activations.reciprocal(a), 1.0 / A),
    ("tanh", lambda a, b: px.activations.tanh(a), np.tanh(A)),
    ("relu", lambda a, b: px.activations.relu(a), np.maximum(A, 0.0)),
    # rsqrt adds its epsilon first.
    (
        "rsqrt",
        lambda a, b: px.activations.rsqrt(eps=1e-2)(a * a),
        1.0 / np.sqrt(A * A + 1e-2),
    ),
    # Compositions, from docs/design/sketches/toy_transformer.py.
    (
        "softmax",
        lambda a, b: softmax(a[:, None] + b[None, :], axis=-1),
        numpy_softmax(A[:, None] + B[None, :]),
    ),
    (
        "layer_norm",
        lambda a, b: layer_norm(a[:, None] * b[None, :]),
        numpy_layer_norm(GRID),
    ),
]


@pytest.mark.not_built(ARITHMETIC)
@pytest.mark.parametrize(
    ("call", "expected"), [pytest.param(*row[1:], id=row[0]) for row in VALUES]
)
def test_arithmetic_on_handles_computes_what_numpy_computes(
    call: Callable[..., Any], expected: Any
) -> None:
    # `close` compares shapes too: the result has the shape numpy broadcasts to.
    support.close(value(call).outputs, np.asarray(expected, np.float32), rtol=1e-4)


def jax_layer_norm(a: Any, b: Any) -> Any:
    centred = a - a.mean()
    return centred * jax.lax.rsqrt((centred**2).mean() + 1e-5)


ONES, ZEROS = np.ones(3, np.float32), np.zeros(3, np.float32)
GRADIENTS: list[tuple[str, Callable[..., Any], Callable[..., Any], np.ndarray]] = [
    ("add", lambda a, b: a + b, lambda a, b: a + b, ZEROS),
    ("subtract", lambda a, b: a - b, lambda a, b: a - b, ZEROS),
    ("multiply", lambda a, b: a * b, lambda a, b: a * b, ONES),
    ("square", lambda a, b: a * a, lambda a, b: a * a, ONES),
    (
        "sum_of_product",
        lambda a, b: (a[:, None] * b[None, :]).sum(axis=-1, scale=0.5),
        lambda a, b: 0.5 * jnp.outer(a, b).sum(-1),
        ONES,
    ),
    (
        "centre",
        lambda a, b: a - a.mean(axis=0, keepdims=True),
        lambda a, b: a - a.mean(),
        ONES,
    ),
    (
        "softmax",
        lambda a, b: softmax(a + b, axis=0),
        lambda a, b: jax.nn.softmax(a + b),
        np.array([1.0, 0.0, 0.0], np.float32),
    ),
    (
        "layer_norm",
        lambda a, b: layer_norm(a),
        jax_layer_norm,
        np.array([1.0, 0.0, -1.0], np.float32),
    ),
]


@pytest.mark.not_built(ARITHMETIC)
@pytest.mark.parametrize(
    ("call", "f", "target"), [pytest.param(*row[1:], id=row[0]) for row in GRADIENTS]
)
def test_one_sgd_step_through_arithmetic_on_handles_is_that_of_jax_grad(
    call: Callable[..., Any], f: Callable[..., Any], target: np.ndarray
) -> None:
    lr = 0.1
    layers = operands()
    model = support.topology(lambda m, x: call(m.fa(x), m.fb(x)), **layers)
    net = support.network(model, input_shape=(4,), **support.learned(lr))
    r = support.Runner(net)

    r.step(X4, target)

    def loss(params: tuple[Any, Any]) -> Any:
        wa, wb = params
        return 0.5 * jnp.sum((f(wa @ X4, wb @ X4) - target) ** 2)

    ga, gb = jax.grad(loss)((jnp.asarray(W34), jnp.asarray(WB4)))
    support.close(r.weights(layers["fa"]), W34 - lr * np.asarray(ga), rtol=1e-4)
    support.close(r.weights(layers["fb"]), WB4 - lr * np.asarray(gb), rtol=1e-4)


def sum_that_no_operand_can_absorb(m: Any, x: Any) -> Any:
    a = m.fa(x)
    b = px.activations.relu(m.fb(x))
    return a + b, a


@pytest.mark.not_built(ARITHMETIC)
@pytest.mark.parametrize(
    ("call", "shape", "units", "connections"),
    [
        # One unit for each element of the broadcast shape, with a left and a right
        # factor.
        pytest.param(
            lambda m, x: x[:, None, :] * x[None, :, :],
            (2, 3),
            6 + 2 * 2 * 3,
            2 * (2 * 2 * 3),
            id="a_product",
        ),
        pytest.param(
            lambda m, x: x.sum(axis=-1), (2, 3), 6 + 2, 6, id="a_sum_over_an_axis"
        ),
        # Neither `fa(x)` nor `fb(x)` is read elsewhere, so `+` adds no units.
        pytest.param(
            lambda m, x: m.fa(x) + m.fb(x),
            (4,),
            4 + 3 + 3,
            None,
            id="a_sum_merged_into_an_operand",
        ),
        # `a` is also returned and `b` has an activation: neither can absorb it.
        pytest.param(
            sum_that_no_operand_can_absorb,
            (4,),
            4 + 3 + 3 + 3,
            None,
            id="a_sum_no_operand_can_absorb",
        ),
    ],
)
def test_arithmetic_on_handles_creates_only_the_units_it_needs(
    call: Callable[..., Any], shape: tuple[int, ...], units: int, connections: int
) -> None:
    r = runner(call, shape, **operands())

    assert r.num_units() == units
    if connections is not None:
        assert r.num_connections() == connections


@pytest.mark.not_built(ARITHMETIC)
@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["add", "subtract"])
def test_a_sum_never_changes_its_operands(sign: float) -> None:
    """A unit read by a sum and by something else keeps its own value."""

    def call(m: Any, x: Any) -> Any:
        a, b = m.fa(x), m.fb(x)
        return (a + b if sign > 0 else a - b), a

    combined, a = runner(call, (4,), **operands()).predict(X4).outputs

    support.close(a, A)
    support.close(combined, A + sign * B)


@pytest.mark.not_built(ARITHMETIC)
def test_connections_made_by_arithmetic_on_handles_are_not_trained() -> None:
    """The +1, -1 and 1/n weights stay what the topology set them to."""
    layers = operands()

    def call(m: Any, x: Any) -> Any:
        return (m.fa(x) - m.fb(x)).mean(axis=0, keepdims=True)

    r = runner(call, (4,), **layers)
    r.step(X4, np.ones(1, np.float32))

    # The layers were trained; the output is still the mean of their difference.
    wa, wb = r.weights(layers["fa"]), r.weights(layers["fb"])
    support.close(r.predict(X4).outputs, [np.mean(wa @ X4 - wb @ X4)])


@pytest.mark.not_built(ARITHMETIC)
def test_single_head_attention_is_written_with_products_sums_and_a_softmax() -> None:
    """scores = q k^T / sqrt(d), weights = softmax(scores), out = weights v."""
    length, d = 3, 4
    rng = np.random.default_rng(0)
    x = rng.normal(size=(length, d)).astype(np.float32)
    wq, wk, wv = (rng.normal(size=(d, d)).astype(np.float32) * 0.5 for _ in range(3))

    def call(m: Any, x: Any) -> Any:
        q, k, v = m.query(x), m.key(x), m.value(x)
        scores = (q[:, None, :] * k[None, :, :]).sum(axis=-1, scale=d**-0.5)
        weights = softmax(scores, axis=-1)
        return (weights[:, :, None] * v[None, :, :]).sum(axis=1)

    def shared(w: np.ndarray) -> pxl.Dense:
        return pxl.Dense(d, shared=True, bias=False, init=px.init.array(w))

    r = runner(call, x.shape, query=shared(wq), key=shared(wk), value=shared(wv))

    q, k, v = x @ wq.T, x @ wk.T, x @ wv.T
    expected = numpy_softmax(q @ k.T / np.sqrt(d)) @ v
    support.close(r.predict(x).outputs, expected, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- #
# Not built yet: named inputs, and references to units
# --------------------------------------------------------------------------- #
FRAME_VALUE = X4


def frame_layer(**given: Any) -> pxl.Dense:
    return pxl.Dense(3, bias=False, init=px.init.array(W34), **given)


@pytest.mark.not_built("px.Input", "px.Config")
def test_named_inputs_reach_the_arguments_of_their_name_and_hold_what_is_fed() -> None:
    frame = px.Input("frame")
    gain = px.Input("gain")  # declared, given a unit, and otherwise unused

    class TwoInputs(pxl.Module):
        def setup(self) -> None:
            self.fc = frame_layer()

        def __call__(self, gain: Any, frame: Any) -> Any:  # not the order declared
            return self.fc(frame)

    r = support.Runner(support.network(TwoInputs(), inputs={frame: (4,), gain: ()}))

    out = r.predict({frame: FRAME_VALUE, gain: 7.0}, keep=True).outputs

    support.close(out, W34 @ FRAME_VALUE)
    support.close(r.field(px.ACTIVATION, frame), FRAME_VALUE)
    support.close(r.field(px.ACTIVATION, gain), np.float32(7.0))


@pytest.mark.not_built("px.Input", "px.policy", "Units.with_policies")
def test_an_input_unit_runs_the_policies_it_is_given() -> None:
    """An input unit is an ordinary unit; only its activation comes from data."""
    frame = px.Input("frame")

    @px.policy
    class RemembersActivation(px.policies.UpdateUnitPolicy[px.Globals]):
        remembered: px.UnitField[np.float32] = 0.0

        def update(self, u: Any, i: Any, g: Any) -> Any:
            return px.UnitWrite.of((self.remembered, u[px.ACTIVATION, i]))

    remembers = RemembersActivation()

    class Watched(pxl.Module):
        def setup(self) -> None:
            self.fc = frame_layer()

        def __call__(self, frame: Any) -> Any:
            return self.fc(frame.with_policies(update=remembers))

    r = support.Runner(support.network(Watched(), inputs={frame: (4,)}))
    r.step({frame: FRAME_VALUE}, np.zeros(3, np.float32))

    support.close(r.field(remembers.remembered, frame), FRAME_VALUE)


def scaled_by(ref: Any) -> dict[str, Any]:
    """Layer keywords: fixed connections whose forward value is scaled by `ref`."""

    @px.policy
    class TimesReferencedUnit(px.policies.ForwardConnPolicy[Any, px.Globals]):
        """A weighted sum scaled by the activation of one particular unit."""

        scale_by: px.UnitRef

        def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
            scale = u[px.ACTIVATION, self.scale_by]
            return c[px.WEIGHT, cid] * u[px.ACTIVATION, src] * scale

    forward = px.policies.Forward(conn=TimesReferencedUnit(scale_by=ref))
    return {"forward": forward, **support.fixed()}


W_PICK = np.array([[1.0, 0.0, 0.0, 2.0]], np.float32)
PICKED_VALUE = float(W_PICK[0] @ FRAME_VALUE)
SAME_STEP = pytest.mark.open_question(
    "A policy reads a referenced unit that is computed in the same step. Nothing tells "
    "the topological order that the reader depends on it; here both sit one level "
    "after the input. Either a reference adds an ordering dependency or this is an "
    "error."
)


@pytest.mark.not_built("px.Input", "px.UnitRef", "px.policy", "Units.bind")
@pytest.mark.parametrize(
    "bound",
    [
        # An input of a single unit is itself a reference to that unit.
        pytest.param("an_input", id="a_single_unit_input"),
        pytest.param("a_layer", id="a_unit_bound_in_the_topology", marks=SAME_STEP),
        # The reference is a name, not a position.
        pytest.param(
            "a_layer_after_another",
            id="a_unit_bound_after_an_unrelated_layer",
            marks=SAME_STEP,
        ),
    ],
)
def test_a_policy_reads_the_unit_its_reference_names(bound: str) -> None:
    frame, gain, picked = px.Input("frame"), px.Input("gain"), px.UnitRef("picked")

    class Gained(pxl.Module):
        def setup(self) -> None:
            self.fc = frame_layer(**scaled_by(gain))

        def __call__(self, frame: Any, gain: Any) -> Any:
            return self.fc(frame)

    class Picks(pxl.Module):
        def setup(self) -> None:
            if bound == "a_layer_after_another":
                self.unrelated = pxl.Dense(5, bias=False)
            self.pick = pxl.Dense(1, bias=False, init=px.init.array(W_PICK))
            self.fc = frame_layer(**scaled_by(picked))

        def __call__(self, frame: Any) -> Any:
            if bound == "a_layer_after_another":
                self.unrelated(frame)
            self.pick(frame).bind(picked)
            return self.fc(frame)

    if bound == "an_input":
        r = support.Runner(support.network(Gained(), inputs={frame: (4,), gain: ()}))
        fed = [({frame: FRAME_VALUE, gain: scale}, scale) for scale in (2.0, -0.5)]
    else:
        net = support.network(Picks(), inputs={frame: (4,)}, optimizer=None)
        r = support.Runner(net)
        fed = [({frame: FRAME_VALUE}, PICKED_VALUE)]

    for inputs, scale in fed:
        support.close(r.predict(inputs).outputs, scale * (W34 @ FRAME_VALUE))


@pytest.mark.not_built("px.UnitsRef", "Units.bind", "px.Config")
def test_a_reference_bound_to_a_handle_names_its_units_in_the_handles_shape() -> None:
    grid = px.UnitsRef("grid")
    flat = px.UnitsRef("flat")

    def call(m: Any, x: Any) -> Any:  # x: (2, 3)
        x.bind(grid)
        return x.reshape(3, 2).flatten().bind(flat)

    r = runner(call, (2, 3))

    grid_ids, flat_ids_ = r.unit_ids(grid), r.unit_ids(flat)
    assert grid_ids.shape == (2, 3)
    np.testing.assert_array_equal(flat_ids_, grid_ids.reshape(-1))
