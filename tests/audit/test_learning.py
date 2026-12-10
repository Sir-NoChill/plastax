"""Domain: learning. The update in its parts, the phase pairs, policies given to one
layer in place of the network's, and the backward pass.

Two rules govern every test here. A phase is computed for the elements that have its
policy, and for no other: a layer given a policy runs its own, a layer given None runs
none, and a layer that says nothing runs the network's. And what a phase computes is
checked against the same arithmetic written out: `jax.grad` of the same function for a
gradient, numpy for a rule that is not one.

The three-layer network is the toy's (`toy.py`): its weights, inputs and targets.
The policies are those of `policies.py`. Matrices are destinations by sources.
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
from plastax.layers import BuildError
from plastax.policies import Backward, Forward, Prune, Update

from . import nets, policies, read, toy
from .nets import KEY
from .policies import GRAD, LAST, SEED, STEPS, Accumulate, Halve, Negative, Positive
from .toy import TARGET, W1, W2, W3

f32 = np.float32
X = np.asarray(toy.X)


# --------------------------------------------------------------------------- #
# The connection update in its parts: contribution, combine, step
# --------------------------------------------------------------------------- #
# One layer of 2 units over 3 inputs. The rules are deliberately not gradient rules,
# so each part is visible in the state afterwards. Every weight here has one use, so
# its total is its one contribution.
WS = np.array([[1.0, -2.0, 3.0], [0.5, 4.0, -1.0]], f32)
XS = np.array([1.0, -2.0, 0.5], f32)
BATCH = np.stack([XS, 3.0 * XS, -1.0 * XS, XS + 1.0])

PEAK = px.ConnField[np.float32]("peak")
HALF = px.UnitField[np.float32]("half")


class Ends(Accumulate):
    """The contribution is ten times the destination's index plus the source's."""

    def contribution(
        self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: None
    ) -> Any:
        return jnp.asarray(10 * dst + src, jnp.float32)


class Pair(px.policies.UpdateConnPolicy):
    """A total of two parts, each with its own monoid."""

    combine = (px.monoid.sum_, px.monoid.max_)

    def contribution(
        self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: None
    ) -> Any:
        act = u[px.ACTIVATION, src]
        return act, 2.0 * act

    def step(self, c: Any, cid: Any, g: None, total: Any) -> px.ConnWrite:
        added, peak = total
        return px.ConnWrite.of((px.WEIGHT, c[px.WEIGHT, cid] + added), (PEAK, peak))


class Flags(Accumulate):
    """A contribution that is not a floating value."""

    def contribution(
        self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: None
    ) -> Any:
        return u[px.ACTIVATION, src] > 0.0

    def step(self, c: Any, cid: Any, g: None, total: Any) -> px.ConnWrite:
        return px.ConnWrite.of((STEPS, c[STEPS, cid] + 1))


class Prepare(px.policies.UpdateUnitPolicy):
    """Every unit's gradient is 1 and its `half` is half its activation."""

    def update(self, u: Any, i: Any, g: None) -> px.UnitWrite:
        return px.UnitWrite.of((GRAD, 1.0), (HALF, 0.5 * u[px.ACTIVATION, i]))


def one_layer(**attributes: Any) -> type[px.Network[None]]:
    """Inputs (3) -> `fc`, a `Dense(2, bias=False)` that sums, with weights `WS`."""
    return nets.network(
        nets.chain(fc=nets.dense(WS)),
        (3,),
        extra_conn_fields=(STEPS, LAST, PEAK),
        extra_unit_fields=(GRAD, HALF),
        **attributes,
    )


class Stepped:
    """A one-layer network after `steps` steps, read connection by connection.

    Attributes:
        src: The source unit of each connection.
        dst: The destination unit of each connection.
        before: The weight each connection was built with.
        activation: The activation of every unit, by unit id.
    """

    def __init__(
        self, net: type[px.Network[None]], inputs: np.ndarray = XS, steps: int = 1
    ) -> None:
        self.net = net
        self.before = px.inspect.connections(net, net.build(KEY)).field(px.WEIGHT)
        batch = None if inputs.ndim == 1 else inputs.shape[0]
        run = nets.Run(net, batch=batch, outputs=False)
        self.given = run.step(inputs, times=steps).built
        conns = px.inspect.connections(net, self.given)
        self.src, self.dst, self.field = conns.src, conns.dst, conns.field
        self.activation = px.inspect.unit_field(net, self.given, px.ACTIVATION)


def updated_by(rule: Any, inputs: np.ndarray = XS, steps: int = 1) -> Stepped:
    return Stepped(one_layer(update=Update(conn=rule)), inputs, steps)


def test_step_writes_several_fields_and_reads_them_back_the_next_step() -> None:
    once, twice = (
        updated_by(Accumulate()),
        updated_by(Accumulate(), steps=2),
    )
    source = once.activation[once.src]

    # Every input reaches some connection, so the test has something to show.
    assert sorted(set(source.tolist())) == sorted(set(XS.tolist()))
    np.testing.assert_array_equal(once.field(STEPS), 1)
    np.testing.assert_array_equal(once.field(LAST), source)
    np.testing.assert_allclose(once.field(px.WEIGHT), once.before + source, rtol=1e-6)
    # The second step starts from what the first wrote.
    np.testing.assert_array_equal(twice.field(STEPS), 2)
    np.testing.assert_allclose(
        twice.field(px.WEIGHT), twice.before + 2.0 * source, rtol=1e-6
    )


@pytest.mark.parametrize(
    ("rule", "field", "expected"),
    [
        pytest.param(
            Ends(),
            LAST,
            lambda r: 10.0 * r.dst + r.src,
            id="its_destination_then_its_source",
        ),
        pytest.param(
            Pair(),
            PEAK,
            lambda r: 2.0 * r.activation[r.src],
            id="a_struct_with_a_monoid_for_each_part",
        ),
        pytest.param(
            Flags(),
            STEPS,
            lambda r: np.ones(WS.size),
            id="a_value_that_is_not_floating",
        ),
    ],
)
def test_step_is_handed_what_contribution_returned(
    rule: Any, field: px.ConnField[Any], expected: Callable[[Stepped], np.ndarray]
) -> None:
    r = updated_by(rule)

    np.testing.assert_allclose(r.field(field), expected(r), rtol=1e-6)
    if isinstance(rule, Ends):
        assert len(set(expected(r).tolist())) == WS.size  # every pair is distinct
    if isinstance(rule, Pair):
        # The other part of the struct arrived too.
        np.testing.assert_allclose(
            r.field(px.WEIGHT), r.before + r.activation[r.src], rtol=1e-6
        )


def test_a_batch_takes_one_step_on_the_mean_of_its_totals() -> None:
    r = updated_by(Accumulate(), BATCH)

    mean_source = BATCH.mean(axis=0)[r.src - r.src.min()]  # the sources are the inputs
    np.testing.assert_array_equal(r.field(STEPS), 1)
    np.testing.assert_allclose(r.field(LAST), mean_source, rtol=1e-6)
    np.testing.assert_allclose(r.field(px.WEIGHT), r.before + mean_source, rtol=1e-6)
    # A batch of one is the step without a batch.
    of_one, single = (
        updated_by(Accumulate(), XS[None, :]),
        updated_by(Accumulate()),
    )
    for name in (px.WEIGHT, STEPS, LAST):
        np.testing.assert_allclose(of_one.field(name), single.field(name), rtol=1e-6)


# --------------------------------------------------------------------------- #
# The optimizer, and a phase as a pair of halves
# --------------------------------------------------------------------------- #
LR = 0.1


@pytest.mark.parametrize(
    ("optimizer", "expected"),
    [
        pytest.param(
            px.optim.sgd(LR, GRAD),
            lambda before, activation: before - LR * activation,
            id="the_activation_unless_told_otherwise",
        ),
        pytest.param(
            px.optim.sgd(LR, GRAD, input=HALF),
            lambda before, activation: before - LR * 0.5 * activation,
            id="another_field_when_given_one",
        ),
        pytest.param(
            px.optim.adam(LR, GRAD, input=HALF),
            # Adam's first step is lr * g / (|g| + eps), whatever the size of g.
            lambda before, activation: before - LR * np.sign(0.5 * activation),
            id="another_field_under_adam",
        ),
    ],
)
def test_an_optimizer_multiplies_the_gradient_by_a_field_of_the_source(
    optimizer: Any, expected: Callable[[np.ndarray, np.ndarray], np.ndarray]
) -> None:
    # `Prepare` is the unit half of the update, beside the optimizer's connection
    # half; it runs first and writes a gradient of 1 at every unit.
    r = Stepped(one_layer(optimizer=optimizer, update=Update(unit=Prepare())))

    np.testing.assert_allclose(
        r.field(px.WEIGHT), expected(r.before, r.activation[r.src]), rtol=1e-5
    )


def test_an_optimizer_brings_its_fields_and_both_halves_of_its_update() -> None:
    count = px.ConnField[np.float32]("opt/count")
    seen = px.UnitField[np.float32]("opt/seen")

    class CountConn(px.policies.UpdateConnPolicy):
        def contribution(
            self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: None
        ) -> Any:
            return jnp.float32(0.0)  # this rule needs nothing from its units

        def step(self, c: Any, cid: Any, g: None, total: Any) -> px.ConnWrite:
            return px.ConnWrite.of((count, c[count, cid] + 1.0))

    class CountUnit(px.policies.UpdateUnitPolicy):
        def update(self, u: Any, i: Any, g: None) -> px.UnitWrite:
            return px.UnitWrite.of((seen, u[seen, i] + 1.0))

    class Counting:
        """An optimizer with state on connections and on units."""

        conn_fields = (count,)
        unit_fields = (seen,)
        needs_step_counter = False

        def update(self) -> Update[Any]:
            return Update(conn=CountConn(), unit=CountUnit())

    # The network names neither field: they are the optimizer's.
    r = Stepped(one_layer(optimizer=Counting()), steps=2)

    np.testing.assert_array_equal(px.inspect.unit_field(r.net, r.given, seen), 2.0)
    np.testing.assert_array_equal(r.field(count), 2.0)


class Both(policies.WeightedSum, policies.Sum):
    """One object with `map`, `combine` and `apply`."""


@pytest.mark.parametrize("given_to", ["the_network", "a_layer"])
def test_one_object_with_both_halves_stands_for_the_pair(given_to: str) -> None:
    both = Both()
    mine = {"forward": both} if given_to == "a_layer" else {}
    # Given to the layer, it replaces a network's pass whose units would take tanh.
    network = Forward(conn=policies.WeightedSum(), unit=policies.TanhOfSum())
    forward = both if given_to == "the_network" else network
    net = nets.network(nets.chain(fc=nets.dense(WS, **mine)), (3,), forward=forward)
    outputs = nets.outputs(net, XS)

    if given_to == "the_network":
        assert net.forward == Forward(conn=both, unit=both)
    np.testing.assert_allclose(outputs, WS @ XS, rtol=1e-6)


# --------------------------------------------------------------------------- #
# A policy given to one layer: update and prune
# --------------------------------------------------------------------------- #
SEEN = px.UnitField[np.float32]("seen")


class Quarter(Halve):
    """A second, different connection update: every weight is quartered."""

    factor = 0.25


class Count(px.policies.UpdateUnitPolicy):
    def update(self, u: Any, i: Any, g: None) -> px.UnitWrite:
        return px.UnitWrite.of((SEEN, u[SEEN, i] + 1.0))


class CountTwo(px.policies.UpdateUnitPolicy):
    def update(self, u: Any, i: Any, g: None) -> px.UnitWrite:
        return px.UnitWrite.of((SEEN, u[SEEN, i] + 2.0))


def chain(
    network: dict[str, Any] | None = None,
    *,
    hidden: dict[str, Any] | None = None,
    bias: bool = False,
    **middle: Any,
) -> type[px.Network[None]]:
    """Inputs (5) -> first (4) -> middle (3) -> head (2), with the toy's weights.

    Every unit sums what arrives and nothing else is declared, so that a test
    declares what it is about.

    Args:
        network: Attributes of the network class, beside its forward pass.
        hidden: Keywords given to `first` and to `middle`.
        bias: Whether the three layers have a bias.
        **middle: Keywords given to `middle` alone.

    Returns:
        The network class.
    """
    # A bias starts below zero, so that halving it and pruning what is negative
    # would both show.
    init = {"bias_init": px.init.constant(-0.5)}
    both = {**init, **(hidden or {})}
    topology = toy.three_layers(both, {**both, **middle}, init, bias=bias)
    fields = (GRAD, SEED, SEEN)
    return nets.network(
        topology, (toy.N_IN,), extra_unit_fields=fields, **(network or {})
    )


def run(
    net: type[px.Network[None]], batch: int | None = None, layout: str = "auto"
) -> tuple[Any, Any]:
    """The network after one step on the toy's input, as `net.build` returns it."""
    target = None if net.loss is None else TARGET
    stepped = nets.Run(net, batch=batch, layout=layout, outputs=False)
    return stepped.step(toy.X, target).built


# (the layer's update, the network's, [the factor on the middle layer's weights, on
# every other layer's], [the count at the middle layer's units, at every other unit])
UPDATES: dict[str, tuple[Any, Any, tuple[float, float], tuple[float, float]]] = {
    "given_to_one_layer": (
        Update(conn=Halve(), unit=Count()),
        None,
        (0.5, 1.0),
        (1.0, 0.0),
    ),
    "none_on_one_layer": (
        None,
        Update(conn=Halve(), unit=Count()),
        (1.0, 0.5),
        (0.0, 1.0),
    ),
    "a_layers_own_beside_the_networks": (
        Update(conn=Quarter(), unit=CountTwo()),
        Update(conn=Halve(), unit=Count()),
        (0.25, 0.5),
        (2.0, 1.0),
    ),
    # Two `Halve()` are two policies, each run on its own layers.
    "two_instances_of_one_rule": (
        Update(conn=Halve()),
        Update(conn=Halve()),
        (0.5, 0.5),
        (0.0, 0.0),
    ),
}


@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize("declared", UPDATES.values(), ids=UPDATES.keys())
def test_an_update_runs_for_the_layers_that_have_it_and_no_other(
    declared: tuple[Any, Any, tuple[float, float], tuple[float, float]],
    batch: int | None,
) -> None:
    of_layer, of_network, factor, count = declared
    net = chain({"update": of_network}, bias=True, update=of_layer)
    before, after = net.build(KEY), run(net, batch)

    # `Dense` gives the connection half to its weights and to its bias, and the
    # unit half to its units.
    for layer in ("first", "middle", "head"):
        by = factor[0] if layer == "middle" else factor[1]
        for part in ("weight", "bias_weight"):
            was = read.conns(net, *before, f"{layer}.{part}")
            assert was.any()
            # A batched update averages each sample's change, which rounds in the
            # last bit; a weight nothing updates is the same bit for bit.
            rtol = 0.0 if by == 1.0 else 1e-6
            np.testing.assert_allclose(
                read.conns(net, *after, f"{layer}.{part}"), by * was, rtol=rtol
            )
    seen = px.inspect.unit_field(net, after, SEEN)
    np.testing.assert_array_equal(read.units(net, *after, "middle", SEEN), count[0])
    # Every other unit, the inputs included.
    assert seen.sum() == count[0] * 3 + count[1] * (seen.size - 3)


def keeps_all(w: np.ndarray) -> np.ndarray:
    return np.ones(w.shape, bool)


def not_negative(w: np.ndarray) -> np.ndarray:
    return w >= 0


def not_positive(w: np.ndarray) -> np.ndarray:
    return w <= 0


# (the layer's pruning, the network's, what the middle layer keeps, what the others do)
PRUNINGS: dict[str, tuple[Any, Any, Any, Any]] = {
    "given_to_one_layer": (
        Prune(conn=Negative()),
        None,
        not_negative,
        keeps_all,
    ),
    "none_on_one_layer": (
        None,
        Prune(conn=Negative()),
        keeps_all,
        not_negative,
    ),
    "a_layers_own_beside_the_networks": (
        Prune(conn=Positive()),
        Prune(conn=Negative()),
        not_positive,
        not_negative,
    ),
}


@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize("declared", PRUNINGS.values(), ids=PRUNINGS.keys())
def test_pruning_removes_connections_of_the_layers_that_have_it_and_no_other(
    declared: tuple[Any, Any, Any, Any], batch: int | None
) -> None:
    of_layer, of_network, middle_keeps, others_keep = declared
    net = chain({"prune": of_network}, bias=True, prune=of_layer)
    before, after = net.build(KEY), run(net, batch)

    for layer in ("first", "middle", "head"):
        keeps = middle_keeps if layer == "middle" else others_keep
        was = read.conns(net, *before, f"{layer}.weight")
        assert (was < 0).any() and (was > 0).any()  # the test has something to show
        np.testing.assert_array_equal(
            read.conns(net, *after, f"{layer}.weight"), was[keeps(was)]
        )
    # A bias is never pruned, whatever its layer says.
    if of_network is None:
        np.testing.assert_array_equal(
            read.conns(net, *after, "middle.bias_weight"),
            read.conns(net, *before, "middle.bias_weight"),
        )


def test_the_policy_table_lists_and_prints_the_blocks_that_differ() -> None:
    halve, count = Halve(), Count()
    network = Forward(conn=policies.WeightedSum(), unit=policies.Sum())

    def overrides(net: type[px.Network[None]]) -> list[tuple[Any, ...]]:
        found = net.policy_table().overrides()
        return [(o.path, o.kind, o.phase, o.policy) for o in found]

    # A layer that says nothing, or names the network's own policy, differs nowhere.
    assert overrides(chain({"optimizer": px.optim.sgd(LR, GRAD)}, bias=True)) == []
    assert overrides(chain({"forward": network}, forward=network)) == []
    assert overrides(chain(bias=True, update=Update(conn=halve, unit=count))) == [
        (("middle", "weight"), "connections", "update", halve),
        (("middle", "bias_weight"), "connections", "update", halve),
        (("middle", "units"), "units", "update", count),
    ]

    # Printed, it is a markdown table: the network's two rows, then one row for each
    # block that differs, with `.` for the network's policy and `-` for none.
    net = chain({"optimizer": px.optim.sgd(LR, GRAD)}, update=Update(conn=halve))
    lines = str(net.policy_table()).splitlines()
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    assert cells[0] == [
        "layer",
        "elements",
        "forward",
        "backward",
        "update",
        "prune",
        "grow",
    ]
    assert set(lines[1]) == {"|", "-"}
    assert cells[2][:5] == [
        "(network)",
        "connections",
        "WeightedSum",
        "-",
        "_SGDUpdateConn",
    ]
    assert cells[3][:5] == ["(network)", "units", "Sum", "-", "-"]
    # The growth of connections is not inherited, so that cell is `-`, not `.`.
    assert cells[4:] == [["middle.weight", "connections", ".", ".", "Halve", ".", "-"]]


# --------------------------------------------------------------------------- #
# A policy given to one layer: the forward and the backward pass
# --------------------------------------------------------------------------- #
KEEP = policies.KeepGrad()
BACKWARD = Backward(conn=policies.SendGrad(), unit=KEEP)
TRAINED = {"backward": BACKWARD, "loss": policies.SquaredError()}
# One sample; a batch on rows; a batch as a sparse product.
WAYS = [(None, "auto"), (2, "edge_list"), (2, "triton")]
LAYERS = ("first", "middle", "head")


def reference(
    hidden: Callable[[Any], Any] = lambda z: z,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Each layer's activations, and dL/d(pre-activation) as `jax.grad` gives it.

    For the chain with squared error, its two hidden layers applying `hidden`.
    """

    def run(h1: jax.Array, h2: jax.Array, h3: jax.Array) -> tuple[jax.Array, Any]:
        # Each layer's sum with a zero added, so its gradient can be asked for.
        a1 = hidden(W1 @ X + h1)
        a2 = hidden(W2 @ a1 + h2)
        y = W3 @ a2 + h3
        return 0.5 * jnp.sum((y - TARGET) ** 2), (a1, a2, y)

    zeros = (jnp.zeros(4), jnp.zeros(3), jnp.zeros(2))
    grads, acts = jax.grad(run, argnums=(0, 1, 2), has_aux=True)(*zeros)
    return (
        dict(zip(LAYERS, map(np.asarray, acts), strict=True)),
        dict(zip(LAYERS, map(np.asarray, grads), strict=True)),
    )


# (the network's attributes, the middle layer's keywords, the layers whose units hold
# the gradient of `jax.grad`; the units of every other layer hold zero)
BACKWARD_PASSES: dict[str, tuple[dict[str, Any], dict[str, Any], tuple[str, ...]]] = {
    "on_every_layer": (TRAINED, {}, LAYERS),
    # The middle's units are written nothing, and the first layer receives nothing,
    # because the middle's connections send nothing back.
    "none_on_one_layer_stops_the_gradient": (TRAINED, {"backward": None}, ("head",)),
    # The middle's units are handed nothing (the head sends nothing back) and have no
    # seed, so they are written zero; no other unit is written at all.
    "on_one_layer_alone": ({**TRAINED, "backward": None}, {"backward": BACKWARD}, ()),
    # Two instances of one rule: two policies, each over its own layers.
    "a_layers_own_beside_the_networks": (
        TRAINED,
        {"backward": Backward(conn=policies.SendGrad(), unit=KEEP)},
        LAYERS,
    ),
}


@pytest.mark.parametrize(("batch", "layout"), WAYS)
@pytest.mark.parametrize(
    "declared", BACKWARD_PASSES.values(), ids=BACKWARD_PASSES.keys()
)
def test_the_backward_pass_writes_the_gradient_of_jax_grad_where_it_runs(
    declared: tuple[dict[str, Any], dict[str, Any], tuple[str, ...]],
    batch: int | None,
    layout: str,
) -> None:
    network, middle, reached = declared
    net = chain(network, **middle)
    after = run(net, batch, layout)

    _, gradient = reference()
    for layer in LAYERS:
        expected = gradient[layer] if layer in reached else 0.0
        # With no tolerance but the relative one, a zero is exactly zero.
        np.testing.assert_allclose(
            read.units(net, *after, layer, GRAD), expected, rtol=1e-5
        )


@pytest.mark.parametrize(("batch", "layout"), WAYS)
def test_tanh_units_beside_linear_units_match_jax_grad(
    batch: int | None, layout: str
) -> None:
    # Two unit policies in each pass: the hidden layers' own, and the network's.
    net = chain(TRAINED, hidden=policies.tanh_units())
    after = run(net, batch, layout)

    activation, gradient = reference(jnp.tanh)
    for layer in LAYERS:
        np.testing.assert_allclose(
            read.units(net, *after, layer, px.ACTIVATION),
            activation[layer],
            rtol=1e-5,
            atol=1e-6,  # one activation is a sum that nearly cancels
        )
        np.testing.assert_allclose(
            read.units(net, *after, layer, GRAD), gradient[layer], rtol=1e-4, atol=1e-6
        )


# What each case expects of a (layer, unit field).
NO_FORWARD_HALF: dict[str, tuple[Forward[Any], dict[tuple[str, Any], Any]]] = {
    # Units nothing computes hold what they were built with, here zero, and the head
    # reads them as they are.
    "units_keep_their_value": (
        Forward(unit=None),
        {
            ("first", px.ACTIVATION): W1 @ X,
            ("middle", px.ACTIVATION): 0.0,
            ("head", px.ACTIVATION): 0.0,
        },
    ),
    # Connections used going backward only, as feedback weights are. Nothing arrives
    # at the middle's units, so the head's output is zero and its seed is -TARGET;
    # going backward the same connections still carry the gradient to the first layer.
    "connections_send_nothing_forward": (
        Forward(conn=None),
        {
            ("middle", px.ACTIVATION): 0.0,
            ("first", GRAD): W2.T @ (W3.T @ -np.asarray(TARGET)),
        },
    ),
}


@pytest.mark.parametrize(("batch", "layout"), WAYS)
@pytest.mark.parametrize(
    "declared", NO_FORWARD_HALF.values(), ids=NO_FORWARD_HALF.keys()
)
def test_a_layer_with_no_forward_half(
    declared: tuple[Forward[Any], dict[tuple[str, Any], Any]],
    batch: int | None,
    layout: str,
) -> None:
    forward, expected = declared
    net = chain(TRAINED, forward=forward)
    after = run(net, batch, layout)

    for (layer, field), value in expected.items():
        np.testing.assert_allclose(
            read.units(net, *after, layer, field), value, rtol=1e-5
        )


@pytest.mark.parametrize(("batch", "layout"), WAYS)
def test_units_that_reduce_differently_are_fed_by_one_map(
    batch: int | None, layout: str
) -> None:
    # The hidden units take the largest input; the head adds. `map` is the network's.
    net = chain(
        {"loss": policies.SquaredError()},
        hidden={"forward": Forward(unit=policies.Max())},
    )
    after = run(net, batch, layout)

    a1 = (W1 * X).max(axis=1)
    a2 = (W2 * a1).max(axis=1)
    for layer, expected in zip(LAYERS, (a1, a2, W3 @ a2), strict=True):
        np.testing.assert_allclose(
            read.units(net, *after, layer, px.ACTIVATION), expected, rtol=1e-5
        )


def test_the_toy_trains_as_the_same_arithmetic_written_out() -> None:
    # SGD on the first layer and the head (the network's optimizer); DeepR and its
    # pruning on the middle layer, in place of the optimizer's update.
    trained = nets.Run(toy.network())
    w1, w2, w3 = W1.copy(), W2.copy(), W3.copy()
    alive = np.ones_like(w2, bool)
    removed = 0

    def loss(a: jax.Array, b: jax.Array, c: jax.Array) -> jax.Array:
        y = c @ jnp.tanh(b @ jnp.tanh(a @ X))
        return 0.5 * jnp.sum((y - TARGET) ** 2)

    for _ in range(6):
        trained.step(toy.X, TARGET)

        # A removed connection sends nothing: the gradient is that of a zero weight.
        g1, g2, g3 = jax.grad(loss, argnums=(0, 1, 2))(w1, w2 * alive, w3)
        w1, w3 = w1 - nets.LR * np.asarray(g1), w3 - nets.LR * np.asarray(g3)
        stepped = w2 - nets.LR * (np.asarray(g2) + toy.L1 * np.sign(w2))
        crossed = alive & (w2 * stepped < 0.0)
        w2 = np.where(alive, stepped, w2)
        alive &= ~crossed
        removed += int(crossed.sum())

        first = trained.layer("first")
        middle = trained.layer("middle", "first")
        head = trained.layer("head", "middle")
        np.testing.assert_allclose(first["weight"], w1, rtol=2e-4)
        np.testing.assert_allclose(middle["weight"], w2 * alive, rtol=2e-4, atol=1e-6)
        np.testing.assert_allclose(head["weight"], w3, rtol=2e-4)

    # The test has something to show: the middle layer lost connections, and only it.
    assert removed > 0
    np.testing.assert_array_equal(middle["live"], alive)
    assert first["live"].all() and head["live"].all()


# --------------------------------------------------------------------------- #
# What is refused, and what the user is told
# --------------------------------------------------------------------------- #
def declared(**attributes: Any) -> Callable[[], Any]:
    """Declaring a network class named `Net` with these attributes."""
    return lambda: type("Net", (px.Network,), attributes)


def counting() -> Any:
    """An optimizer that brings a unit half of the update and the field `seen`."""

    class Counting:
        conn_fields = ()
        unit_fields = (SEEN,)
        needs_step_counter = False

        def update(self) -> Update[Any]:
            return Update(unit=Count())

    return Counting()


SUMS = Forward(conn=policies.WeightedSum(), unit=policies.Sum())

# (id, declaration, error type, message)
REFUSED: list[tuple[str, Callable[[], Any], type[Exception], str | None]] = [
    (
        "a_pass_that_is_one_bare_half",
        declared(forward=policies.WeightedSum()),
        TypeError,
        "forward must be a plastax.policies.Forward",
    ),
    (
        "a_network_pass_with_one_half_of_its_pair",
        declared(forward=Forward(conn=policies.WeightedSum())),
        TypeError,
        r"Net\.forward has no `unit` policy",
    ),
    (
        "a_unit_policy_as_the_conn_half",
        declared(forward=Forward(conn=policies.Sum(), unit=policies.Sum())),
        TypeError,
        r"forward\.conn must satisfy",
    ),
    (
        "a_pair_with_neither_half",
        lambda: Prune(),
        ValueError,
        "neither a conn nor a unit",
    ),
    (
        "a_half_given_by_both_the_optimizer_and_update",
        declared(forward=SUMS, optimizer=counting(), update=Update(unit=Count())),
        TypeError,
        "unit update is given by both",
    ),
    (
        "a_field_named_by_both_the_network_and_the_optimizer",
        declared(forward=SUMS, optimizer=counting(), extra_unit_fields=(SEEN,)),
        ValueError,
        "duplicate",
    ),
    # A layer refuses a policy of the wrong kind. The test run's own argument check
    # (jaxtyping) raises before the layer's, so no message is read here.
    (
        "a_unit_policy_given_to_connections",
        lambda: pxl.CreateConnections(forward=policies.Sum()),
        TypeError,
        None,
    ),
    (
        "a_bare_policy_given_to_dense_in_place_of_a_pair",
        lambda: pxl.Dense(3, update=Halve()),
        TypeError,
        None,
    ),
    (
        "unit_pruning_on_a_layer_of_a_network_with_no_unit_capacity",
        lambda: chain(prune=Prune(unit=policies.Every())).build(KEY),
        BuildError,
        r"(?s)Net cannot be run yet.*middle\.units  \(units\).*prune.*Every"
        r".*the network has none.*unit_capacity.*Net\.policy_table\(\)",
    ),
    (
        "a_total_that_is_not_floating_under_a_batch",
        lambda: updated_by(Flags(), BATCH),
        BuildError,
        "floating",
    ),
]


@pytest.mark.parametrize(
    ("declare", "error", "message"),
    [pytest.param(*row[1:], id=row[0]) for row in REFUSED],
)
def test_a_declaration_that_cannot_run_is_refused_with_its_reason(
    declare: Callable[[], Any], error: type[Exception], message: str | None
) -> None:
    with pytest.raises(error, match=message) as refused:
        declare()
    if error is Exception:
        assert isinstance(refused.value, px.ShapeError)
