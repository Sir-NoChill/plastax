"""Domain: running a network and reading its state. What is not built.

The specification of the part of the domain that is not built yet; every test here is
marked `not_built` and fails until what it waits for exists. What is built is in
`tests/audit/test_running.py`.

The first section is evaluation and propagation modes: a network run forward only,
with its writes discarded or kept, a full step, and the topological and pipeline
propagation modes. It waits for `px.Config`, `px.Phases`, `px.Writes`, `px.UnitsRef`
and `px.policies.SumThenActivate`. The second is what a user is told when a
declaration cannot be built. It waits for `px.BuildError`, `px.ShapeError`,
`px.Config`, `px.Input`, `px.UnitRef` and `px.policies.SumThenActivate`.

Matrices are destinations by sources.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from jaxtyping import Array, Bool, Float

import plastax as px
import plastax.layers as pxl
from plastax.layers import Dense

from .. import support
from ..nets import T2, W23, W34, X4
from ..test_running import f32

Scalar = Float[Array, ""]
Flag = Bool[Array, ""]


# --------------------------------------------------------------------------- #
# Evaluation and propagation (not built)
# --------------------------------------------------------------------------- #
# x (4) -> fc1 (3) -> fc2 (2), no bias, linear units, squared error, SGD at 0.1.
# The input, target and weights are `X4`, `T2`, `W34` and `W23` of `nets.py`.
RUN_OUT = W23 @ W34 @ X4

MODES = "px.Config, px.Phases, px.Writes, px.UnitsRef, px.policies.SumThenActivate"


@px.policy
class CountsForwardPasses(px.policies.ForwardUnitPolicy[Scalar, px.Globals]):
    """A unit whose state advances on every forward pass."""

    combine = px.monoid.sum_
    passes: px.UnitField[np.int32] = 0

    def apply(self, u: px.UnitView, i: px.UnitIdx, g: px.Globals, acc: Scalar) -> Any:
        return px.UnitWrite.of(
            (px.ACTIVATION, acc), (self.passes, u[self.passes, i] + 1)
        )


def two_layers(
    *, counter: Any = None, propagation: str = "TOPOLOGICAL"
) -> tuple[support.Runner, Any, Any, Any]:
    """x -> fc1 -> fc2. Returns (runner, fc1, fc2, ref to the hidden units)."""
    hidden = px.UnitsRef("hidden")
    fc1 = px.layers.Dense(3, bias=False, init=px.init.array(W34))
    fc2 = px.layers.Dense(2, bias=False, init=px.init.array(W23))

    def call(m: Any, x: Any) -> Any:
        h = m.fc1(x)
        if counter is not None:
            h = h.with_policies(
                forward=counter, backward=px.policies.PassThroughBackward()
            )
        return m.fc2(h.bind(hidden))

    net = support.network(
        support.topology(call, fc1=fc1, fc2=fc2),
        input_shape=(4,),
        config=px.Config(
            propagation=getattr(px.Propagation, propagation),
            representation_optimization=False,
            seed=0,
        ),
    )
    return support.Runner(net), fc1, fc2, hidden


@pytest.mark.not_built(MODES)
def test_a_forward_only_run_returns_the_outputs_and_leaves_the_state_as_it_was() -> (
    None
):
    counter = CountsForwardPasses()
    r, fc1, fc2, hidden = two_layers(counter=counter)

    for _ in range(3):
        outputs = r.predict(X4).outputs

    support.close(outputs, RUN_OUT)
    # Writes are discarded unless asked for: not even the activations are kept.
    np.testing.assert_array_equal(r.field(counter.passes, hidden), 0)
    support.close(r.field(px.ACTIVATION, hidden), np.zeros(3, f32))
    support.close(r.weights(fc1), W34)
    support.close(r.weights(fc2), W23)


@pytest.mark.not_built(MODES)
def test_a_forward_only_run_told_to_keep_its_writes_advances_the_state() -> None:
    counter = CountsForwardPasses()
    r, fc1, fc2, hidden = two_layers(counter=counter)

    for _ in range(3):
        r.predict(X4, keep=True)

    np.testing.assert_array_equal(r.field(counter.passes, hidden), 3)
    support.close(r.field(px.ACTIVATION, hidden), W34 @ X4)
    # Only the forward policies ran: nothing was trained.
    support.close(r.weights(fc1), W34)
    support.close(r.weights(fc2), W23)


@pytest.mark.not_built(MODES)
def test_a_full_step_runs_the_forward_policies_once_and_trains() -> None:
    counter = CountsForwardPasses()
    r, fc1, fc2, hidden = two_layers(counter=counter)

    r.step(X4, T2)

    np.testing.assert_array_equal(r.field(counter.passes, hidden), 1)
    assert not np.allclose(r.weights(fc1), W34)
    assert not np.allclose(r.weights(fc2), W23)


@pytest.mark.not_built(MODES)
@pytest.mark.parametrize(
    ("propagation", "steps"),
    [
        pytest.param("TOPOLOGICAL", 1, id="topological_in_one_step"),
        pytest.param("PIPELINE", 4, id="pipeline_once_it_has_settled"),
    ],
)
def test_a_constant_input_reaches_the_output_in_either_propagation_mode(
    propagation: str, steps: int
) -> None:
    r, _, _, _ = two_layers(propagation=propagation)

    for _ in range(steps):
        outputs = r.predict(X4, keep=True).outputs

    support.close(outputs, RUN_OUT)


@pytest.mark.not_built(MODES)
@pytest.mark.open_question(
    "In pipeline mode every unit reads the previous step's values. Assumed: a unit "
    "that reads an input sees the value fed in this step, so the delay is one step "
    "per layer after the first."
)
def test_pipeline_mode_carries_an_input_one_layer_per_step() -> None:
    r, _, _, hidden = two_layers(propagation="PIPELINE")

    first = r.predict(X4, keep=True).outputs
    support.close(first, np.zeros(2, f32))  # the hidden units had not fired yet
    support.close(r.field(px.ACTIVATION, hidden), W34 @ X4)

    second = r.predict(X4, keep=True).outputs
    support.close(second, RUN_OUT)


# --------------------------------------------------------------------------- #
# Declarations that cannot be built (not built)
# --------------------------------------------------------------------------- #
# The error types are not decided: `px.BuildError` is assumed for what is refused when
# the network is built and `px.ShapeError` for a shape that does not fit, and one word
# of the message that names what the user got wrong is matched.
ERRORS = (
    "px.BuildError, px.ShapeError, px.Config, px.Input, px.UnitRef, "
    "px.policies.SumThenActivate"
)


def build(model: Any, **attrs: Any) -> support.Runner:
    if "inputs" not in attrs:
        attrs.setdefault("input_shape", (4,))
    return support.Runner(support.network(model, **attrs))


def single(**layer_args: Any) -> Any:
    """x -> fc."""
    fc = px.layers.Dense(3, bias=False, **layer_args)
    return support.topology(lambda m, x: m.fc(x), fc=fc)


@px.policy
class PairForward(px.policies.ForwardConnPolicy[tuple[Scalar, Scalar], px.Globals]):
    """A connection that hands its unit a pair."""

    def map(
        self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: px.Globals
    ) -> tuple[Scalar, Scalar]:
        a = u[px.ACTIVATION, src]
        return (a, a)


@px.policy
class Always(px.policies.PruneUnitPolicy[px.Globals]):
    def predicate(self, u: px.UnitView, i: px.UnitIdx, g: px.Globals) -> Flag:
        return u[px.ACTIVATION, i] == u[px.ACTIVATION, i]


@px.policy
class SpawnAlways(px.policies.AddUnitPolicy[px.Globals]):
    def spawn(self, u: px.UnitView, parent: px.UnitIdx, g: px.Globals) -> Flag:
        return u[px.ACTIVATION, parent] == u[px.ACTIVATION, parent]

    def init(
        self, u: px.UnitView, child: px.UnitIdx, parent: px.UnitIdx, g: px.Globals
    ) -> Any:
        return px.UnitWrite.of((px.ACTIVATION, 0.0))


class TakesFrame(pxl.Module):
    def setup(self) -> None:
        self.fc = Dense(3, bias=False)

    def __call__(self, frame: Any) -> Any:
        return self.fc(frame)


class TakesFrameAndExtra(pxl.Module):
    def setup(self) -> None:
        self.fc = Dense(3, bias=False)

    def __call__(self, frame: Any, extra: Any) -> Any:
        return self.fc(frame)


def adds_handles_of_different_shapes() -> Any:
    model = support.topology(
        lambda m, x: m.a(x) + m.b(x),
        a=px.layers.Dense(3, bias=False),
        b=px.layers.Dense(2, bias=False),
    )
    return build(model)


def reshapes_to_a_different_number_of_units() -> Any:
    return build(support.topology(lambda m, x: x.reshape(3, 2)))


def convolves_a_handle_with_no_grid() -> Any:
    conv = px.layers.Conv(2, 3, padding="same")
    return build(support.topology(lambda m, x: m.conv(x), conv=conv))


def reads_a_reference(
    bind: Callable[[Any, Any, Any], Any] | None, **layers: Any
) -> Any:
    """x -> fc, whose connections read the one unit a reference names.

    `bind(m, x, ref)` binds the reference in the topology; None leaves it unbound.
    """
    ref = px.UnitRef("ref")

    @px.policy
    class ReadsRef(px.policies.ForwardConnPolicy[Scalar, px.Globals]):
        ref: px.UnitRef

        def map(
            self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: px.Globals
        ) -> Scalar:
            return u[px.ACTIVATION, src] * u[px.ACTIVATION, self.ref]

    def call(m: Any, x: Any) -> Any:
        if bind is not None:
            bind(m, x, ref)
        return m.fc(x)

    fc = px.layers.Dense(
        3,
        bias=False,
        forward=px.policies.Forward(conn=ReadsRef(ref=ref)),
        **support.fixed(),
    )
    return build(support.topology(call, fc=fc, **layers))


def binds_twice(m: Any, x: Any, ref: Any) -> None:
    m.one(x).bind(ref)
    m.other(x).bind(ref)


def binds_a_unit_that_can_be_pruned(m: Any, x: Any, ref: Any) -> None:
    m.one(x).with_policies(
        forward=px.policies.SumThenActivate(),
        backward=px.policies.PassThroughBackward(),
        prune=Always(),
    ).bind(ref)


def one_unit() -> Any:
    return px.layers.Dense(1, bias=False)


OPEN_DEFAULT = (
    "`{0}` was removed: a network no longer has one {1} default that can be None. "
    "Which missing phase half a network is refused for, and what the message names, "
    "is to be decided; the row is left in the removed spelling."
)

# (id, declaration, error, a word of the message or None, marks)
UNBUILDABLE: list[tuple[str, Callable[[], Any], str, str | None, Any]] = [
    # Shapes.
    (
        "adding_handles_of_different_shapes",
        adds_handles_of_different_shapes,
        "ShapeError",
        None,
        (),
    ),
    (
        "a_reshape_to_a_different_number_of_units",
        reshapes_to_a_different_number_of_units,
        "ShapeError",
        "reshape",
        (),
    ),
    (
        "a_convolution_over_a_handle_with_no_grid",
        convolves_a_handle_with_no_grid,
        "ShapeError",
        None,
        (),
    ),
    (
        "an_initializer_array_of_the_wrong_shape",
        lambda: build(single(init=px.init.array(np.zeros((2, 4), f32)))),
        "ShapeError",
        None,
        (),
    ),
    # Policy defaults.
    (
        "no_loss_and_an_output_handle_that_has_none",
        lambda: build(single(), loss=None),
        "BuildError",
        "loss",
        (),
    ),
    (
        "no_connection_default_and_a_layer_that_names_none",
        lambda: build(single(), conn_policy=None),
        "BuildError",
        "conn_policy",
        pytest.mark.open_question(OPEN_DEFAULT.format("conn_policy", "connection")),
    ),
    (
        "no_unit_default_and_a_handle_that_names_none",
        lambda: build(single(), unit_policy=None),
        "BuildError",
        "unit_policy",
        pytest.mark.open_question(OPEN_DEFAULT.format("unit_policy", "unit")),
    ),
    # Inputs and references.
    (
        "an_input_declared_with_no_matching_argument",
        lambda: build(
            TakesFrame(), inputs={px.Input("frame"): (4,), px.Input("extra"): (2,)}
        ),
        "BuildError",
        "extra",
        (),
    ),
    (
        "an_argument_with_no_declared_input",
        lambda: build(TakesFrameAndExtra(), inputs={px.Input("frame"): (4,)}),
        "BuildError",
        "extra",
        (),
    ),
    (
        "a_reference_that_is_never_bound",
        lambda: reads_a_reference(None),
        "BuildError",
        "ref",
        (),
    ),
    (
        "a_reference_bound_twice",
        lambda: reads_a_reference(binds_twice, one=one_unit(), other=one_unit()),
        "BuildError",
        "ref",
        (),
    ),
    (
        "a_reference_bound_to_more_than_one_unit",
        lambda: reads_a_reference(
            lambda m, x, ref: m.many(x).bind(ref), many=px.layers.Dense(2, bias=False)
        ),
        "BuildError",
        "ref",
        (),
    ),
    (
        "a_referenced_unit_that_its_policies_can_prune",
        lambda: reads_a_reference(binds_a_unit_that_can_be_pruned, one=one_unit()),
        "BuildError",
        "prune",
        (),
    ),
    # Accumulators, losses, capacity.
    (
        "connections_that_hand_a_pair_to_units_that_sum_a_scalar",
        lambda: build(
            single(forward=px.policies.Forward(conn=PairForward()), **support.fixed())
        ),
        "BuildError",
        "accumulator",
        (),
    ),
    (
        "a_loss_over_an_axis_the_outputs_do_not_have",
        lambda: build(
            single(),
            loss=px.policies.SoftmaxCrossEntropyLossPolicy(
                seed=px.policies.SEED, axis=2
            ),
        ),
        "BuildError",
        "axis",
        (),
    ),
    (
        "adding_units_with_no_room_to_add_them",
        lambda: build(
            single(),
            grow=px.policies.Grow(unit=SpawnAlways()),
            config=px.Config(
                propagation=px.Propagation.TOPOLOGICAL, unit_capacity=4 + 3, seed=0
            ),
        ),
        "BuildError",
        "capacity",
        (),
    ),
]


@pytest.mark.not_built(ERRORS)
@pytest.mark.parametrize(
    ("declare", "error", "message"),
    [pytest.param(*row[1:4], id=row[0], marks=row[4]) for row in UNBUILDABLE],
)
def test_a_network_that_cannot_be_built_is_refused_by_what_the_user_got_wrong(
    declare: Callable[[], Any], error: str, message: str | None
) -> None:
    with pytest.raises(getattr(px, error), match=message):
        declare()


@pytest.mark.not_built(ERRORS)
@pytest.mark.parametrize(
    "declare",
    [adds_handles_of_different_shapes, reshapes_to_a_different_number_of_units],
    ids=["adding_handles", "a_reshape"],
)
def test_a_shape_that_does_not_fit_is_raised_at_the_line_that_wrote_it(
    declare: Callable[[], Any],
) -> None:
    with pytest.raises(px.ShapeError) as raised:
        declare()

    # The traceback passes through the topology's own code, here in this file.
    assert any(str(entry.path) == __file__ for entry in raised.traceback)
