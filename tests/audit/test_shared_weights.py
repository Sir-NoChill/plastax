"""Domain: a weight used by several connections.

`Dense(shared=True)` on an input with leading axes uses one kernel at every position;
`weight_shape=` on `CreateConnections` says the same for any block. The rule every
test here comes back to is that a shared weight is one weight: every use reads the
same value, an update combines what its live uses contribute and steps it once, and
what the step writes (an optimizer's moments included) is the weight's.

A use is one connection and can be pruned alone. A pruning that says `per = "weight"`
removes a weight at every use, and growth in a layer that shares is of whole weights.

The layer under test is `fc`: `Dense(D_OUT, shared=True)` on a (POSITIONS, D_IN)
input. A layer is read as (positions, features, sources), through its connections.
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
from plastax.layers import BuildError, Dense, ShapeError

from . import nets, policies, toy
from .nets import KEY, LR
from .policies import GRAD, STEPS, Heavier

POSITIONS, D_IN, D_OUT = 3, 4, 2
USES = (POSITIONS, D_OUT, D_IN)
W = (np.arange(D_OUT * D_IN, dtype=np.float32).reshape(D_OUT, D_IN) - 3.0) / 10.0
B = np.array([0.25, -0.5], np.float32)
X1 = np.array([1.0, -2.0, 3.0, 0.5], np.float32)
X = np.stack([X1, 2.0 * X1, -0.5 * X1])  # (POSITIONS, D_IN)
LOUD = X.copy()
LOUD[0, 0] = 1000.0  # position 0's first input
# A private head after the shared layer, and its target: the loss reaches the kernel
# through every position.
W2 = (
    np.arange(POSITIONS * D_OUT, dtype=np.float32).reshape(POSITIONS, 1, D_OUT) - 2.0
) / 4.0
TARGET = np.array([[0.5], [-1.0], [0.25]], np.float32)
HEAVY = W > 0.15  # what `Heavier(0.15)` removes


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #
class AccumulateMax(policies.Accumulate):
    combine = px.monoid.max_


class FromLoudSource(px.policies.PruneConnPolicy):
    """True for a use whose source's activation is above 100."""

    def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
        return u[px.ACTIVATION, c[px.FROM_ID, cid]] > 100.0


class HeavyUse(px.policies.PruneConnPolicy):
    """True for a use whose weight is above 0.35: asked of every use."""

    def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] > 0.35


class FirstPositionUse(px.policies.PruneConnPolicy):
    """True for a use whose source is one of the first position's inputs."""

    def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.FROM_ID, cid] < D_IN


class FirstPosition:
    """`FirstPositionUse`, asked once for the weight."""

    per = "weight"

    def predicate(self, c: Any, cid: Any, g: Any) -> Any:
        return c[px.FROM_ID, cid] < D_IN


class SignCrossed:
    """Removes a weight that `toy.DeepR` noted as having changed sign."""

    per = "weight"

    def predicate(self, c: Any, cid: Any, g: Any) -> Any:
        return c[toy.CROSSED, cid]


class Back:
    """Proposes every weight of the layer, the first of the kernel first, at zero."""

    proposer = "per_layer"
    proposes = "weights"
    proposals_per_proposer = D_OUT * D_IN
    on_overflow = "drop"

    def propose(self, u: Any, layer: px.LayerView, j: Any, g: Any, rng: Any) -> Any:
        return px.policies.WeightProposal(layer.weight(j), -j.astype(jnp.float32))

    def init(self, c: Any, cid: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))


class OneAStep(Back):
    max_new_per_step = 1


class TheSameWeight(Back):
    """Every proposal of a step names the first heavy weight."""

    def propose(self, u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
        heavy = int(np.flatnonzero(HEAVY.reshape(-1))[0])
        return px.policies.WeightProposal(
            layer.weight(jnp.int32(heavy)), jnp.float32(1.0)
        )


class NotTheLayers(Back):
    """Names weights past the end of the layer's, and before their start."""

    def propose(self, u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
        other = jnp.where(j % 2 == 0, D_OUT * D_IN + j, -1 - j)
        return px.policies.WeightProposal(other, jnp.float32(1.0))


class Pairs:
    """A rule that proposes pairs of units, as a layer that shares nothing takes."""

    proposer = "per_layer"
    proposals_per_proposer = 2
    on_overflow = "drop"

    def propose(self, u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
        return px.policies.Proposal(
            layer.random_source(rng), layer.random_destination(rng), rng.uniform()
        )

    def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))


def prune(policy: Any) -> px.policies.Prune[Any]:
    return px.policies.Prune(conn=policy)


def grow(policy: Any = None) -> px.policies.Grow[Any]:
    return px.policies.Grow(conn=Back() if policy is None else policy)


# --------------------------------------------------------------------------- #
# The networks
# --------------------------------------------------------------------------- #
def shared_layer(**given: Any) -> Dense:
    return nets.dense(W, shared=True, **given)


def network(
    fc: Any = None, *more: Any, input_shape: tuple[int, ...] = X.shape, **fields: Any
) -> type[px.Network[None]]:
    """`fc` (the shared layer when not given) and then each of `more`, summing."""

    class Topology(pxl.Module):
        def setup(self) -> None:
            self.fc = shared_layer() if fc is None else fc
            self.more = list(more)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            x = self.fc(x)
            for layer in self.more:
                x = layer(x)
            return x

    return nets.network(Topology(), input_shape, **fields)


def updated(update: Any, fc: Any = None, **fields: Any) -> type[px.Network[None]]:
    """The network with `update` as its connection update, which counts its steps."""
    return network(
        fc,
        update=px.policies.Update(conn=update),
        extra_conn_fields=(STEPS, policies.LAST),
        **fields,
    )


def trained(optimizer: Any, **layer: Any) -> type[px.Network[None]]:
    """The shared layer given `layer`, then a private head, trained on squared error."""
    return network(
        shared_layer(**layer),
        nets.dense(W2),
        learns=True,
        optimizer=optimizer,
        extra_conn_fields=(toy.CROSSED,),
    )


def loss_of(w: Any, w2: Any) -> Any:
    """What `trained` computes, as a function of the kernel and the head's weights."""
    out = jnp.einsum("pkj,pj->pk", w2, jnp.asarray(X) @ w.T)
    return 0.5 * jnp.sum((out - TARGET) ** 2)


def stepped(
    net: type[px.Network[None]],
    x: np.ndarray = X,
    *,
    steps: int = 1,
    targets: np.ndarray | None = None,
    batch: int | None = None,
    layout: str = "auto",
) -> tuple[Any, Any]:
    """Build `net` and step it; `batch` copies of the sample when it is given."""
    return nets.Run(net, batch=batch, layout=layout).step(x, targets, steps).built


def uses(
    net: type[px.Network[None]],
    built: tuple[Any, Any],
    field: px.ConnField[Any] = px.WEIGHT,
    shape: tuple[int, int, int] = USES,
) -> tuple[np.ndarray, np.ndarray]:
    """The connections of `fc` by place: (positions, features, sources).

    Returns:
        `live`, True where the connection is there, and what `field` reads through
        each connection (0 where there is none).
    """
    fc = net.topology.fc
    read = px.inspect.connections(net, built, fc)
    row = np.searchsorted(px.inspect.destinations(net, fc), read.dst)
    col = np.searchsorted(px.inspect.sources(net, fc), read.src)
    _, d_out, d_in = shape
    assert (row // d_out == col // d_in).all()  # a connection stays in its position
    place = (row // d_out, row % d_out, col % d_in)
    values = read.field(field)
    live, value = np.zeros(shape, bool), np.zeros(shape, values.dtype)
    live[place], value[place] = True, values
    return live, value


def at_every_position(kernel: Any) -> np.ndarray:
    return np.broadcast_to(np.asarray(kernel), USES)


# --------------------------------------------------------------------------- #
# Which connections use one weight
# --------------------------------------------------------------------------- #
def wired(
    given: tuple[int, ...] = (POSITIONS, D_IN),
    made: tuple[int, ...] = (POSITIONS, D_OUT),
    **call: Any,
) -> type[px.Network[None]]:
    """Every source of `given` to every unit of `made`, position by position.

    `call` is what the block is given: `weight_shape=`, `where=`, and `init=`.
    """
    init = call.pop("init", None)

    class Wired(pxl.Module):
        def setup(self) -> None:
            self.units = pxl.CreateUnits()
            self.weight = pxl.CreateConnections(init=init)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            y = self.units(shape=made)
            self.weight(x[..., None, :], y[..., :, None], **call)
            return y

    return network(Wired(), input_shape=given)


# Pairs left out. Every unit keeps a connection, as reading the block by place needs.
LEFT_OUT = np.ones(USES, bool)
LEFT_OUT[0, 0, 0] = False
LEFT_OUT[1, 0, :3] = False
LEFT_OUT[2, 1, 1:] = False


@pytest.mark.parametrize(
    ("weight_shape", "where"),
    [
        pytest.param((POSITIONS, 1, 1), None, id="one_weight_for_each_position"),
        pytest.param((POSITIONS, 1, D_IN), None, id="an_axis_of_one_is_shared_along"),
        pytest.param((D_OUT, D_IN), None, id="a_leading_axis_left_out_is_shared_along"),
        pytest.param((), None, id="one_weight_for_the_whole_block"),
        pytest.param((1, 1, D_IN), LEFT_OUT, id="whichever_neighbours_are_left_out"),
    ],
)
def test_a_connection_uses_the_weight_its_place_broadcasts_to(
    weight_shape: tuple[int, ...], where: np.ndarray | None
) -> None:
    # Each weight starts at a value of its own, so a connection shows which it uses.
    size = int(np.prod(weight_shape, dtype=np.int64))
    values = (np.arange(size, dtype=np.float32) + 1.0).reshape(weight_shape)
    net = wired(weight_shape=weight_shape, where=where, init=px.init.array(values))

    live, weight = uses(net, net.build(KEY))

    np.testing.assert_array_equal(live, True if where is None else where)
    np.testing.assert_array_equal(weight[live], at_every_position(values)[live])


@pytest.mark.parametrize(
    "leading",
    [
        pytest.param((POSITIONS,), id="positions"),
        pytest.param((), id="one_position"),
        pytest.param((2, POSITIONS), id="two_leading_axes"),
    ],
)
def test_a_shared_dense_layer_has_one_kernel_used_at_every_position(
    leading: tuple[int, ...],
) -> None:
    net = network(input_shape=(*leading, D_IN))
    positions = int(np.prod(leading, dtype=np.int64))

    live, weight = uses(net, net.build(KEY), shape=(positions, D_OUT, D_IN))

    # A connection for each use, as the layer that shares nothing has.
    assert live.all()
    np.testing.assert_array_equal(weight, np.broadcast_to(W, weight.shape))


def test_a_shared_layers_initializer_draws_its_weight_shape() -> None:
    seen: list[Any] = []

    def initializer(key: Any, fans: Any) -> np.ndarray:
        seen.append(fans)
        return np.zeros(fans.shape, np.float32)

    network(Dense(D_OUT, shared=True, bias=False, init=initializer)).build(KEY)

    (fans,) = seen
    assert fans.shape == (D_OUT, D_IN)
    # Counted as for a kernel: each weight's fan is that of one of its uses.
    np.testing.assert_array_equal(fans.fan_in, np.full((D_OUT, D_IN), D_IN))
    np.testing.assert_array_equal(fans.fan_out, np.full((D_OUT, D_IN), D_OUT))


W3 = ((np.arange(POSITIONS * 3 * D_OUT, dtype=np.float32) - 7.0) / 5.0).reshape(
    POSITIONS, 3, D_OUT
)


@pytest.mark.parametrize(
    ("layers", "expected"),
    [
        pytest.param((shared_layer(),), X @ W.T, id="the_kernel"),
        pytest.param(
            (
                Dense(
                    D_OUT,
                    shared=True,
                    init=px.init.array(W),
                    bias_init=px.init.array(B),
                ),
            ),
            X @ W.T + B,  # one bias for each feature
            id="the_kernel_and_a_shared_bias",
        ),
        pytest.param(
            (shared_layer(), nets.dense(W3)),
            np.einsum("pkj,pj->pk", W3, X @ W.T),  # the second keeps its own weights
            id="then_a_layer_that_shares_nothing",
        ),
    ],
)
def test_the_forward_pass_uses_the_one_kernel_at_every_position(
    layers: tuple[Dense, ...], expected: np.ndarray
) -> None:
    net = network(*layers)

    np.testing.assert_allclose(nets.outputs(net, X), expected, rtol=1e-5)


# --------------------------------------------------------------------------- #
# The update: every use contributes, the uses are combined, one step is taken
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("update", "fc", "batch_of", "expected"),
    [
        pytest.param(
            policies.Accumulate(),
            None,
            None,
            W + X.sum(axis=0),
            id="the_sum_over_its_uses",
        ),
        pytest.param(
            AccumulateMax(), None, None, W + X.max(axis=0), id="another_monoid"
        ),
        pytest.param(
            policies.Accumulate(),
            None,
            (1.0, 3.0),  # two samples, the second three times the first
            W + 2.0 * X.sum(axis=0),
            id="a_batch_takes_one_step_on_the_mean_of_each_samples_sum",
        ),
        pytest.param(
            policies.Accumulate(),
            nets.dense(np.stack([W] * POSITIONS)),
            None,
            W + X[:, None, :],
            id="a_weight_that_is_not_shared_is_the_case_of_one_use",
        ),
    ],
)
def test_a_weight_is_stepped_once_with_what_its_uses_contribute_combined(
    update: Any, fc: Dense | None, batch_of: tuple[float, ...] | None, expected: Any
) -> None:
    net = updated(update, fc)
    static, state = net.build(KEY)
    if batch_of is None:
        step, x = px.make_step(net, static), X
    else:
        step = px.make_step(net, static, batch_size=len(batch_of))
        x = np.stack([scale * X for scale in batch_of])

    built = (
        static,
        step(state, px.StepInputs(inputs=jnp.asarray(x), targets=None)).state,
    )

    _, weight = uses(net, built)
    np.testing.assert_allclose(weight, at_every_position(expected), rtol=1e-6)
    # What the step writes is the weight's: read through any use, it ran once.
    np.testing.assert_array_equal(uses(net, built, STEPS)[1], 1)


WAYS = [(None, "auto"), (2, "edge_list"), (2, "triton")]  # triton: the XLA product here


@pytest.mark.parametrize(("batch", "layout"), WAYS)
def test_sgd_on_a_shared_layer_takes_the_gradient_summed_over_its_uses(
    batch: int | None, layout: str
) -> None:
    net = trained(px.optim.sgd(LR, GRAD))

    built = stepped(net, targets=TARGET, batch=batch, layout=layout)

    g_w, g_w2 = jax.grad(loss_of, argnums=(0, 1))(jnp.asarray(W), jnp.asarray(W2))
    np.testing.assert_allclose(
        uses(net, built)[1], at_every_position(W - LR * g_w), rtol=1e-4, atol=1e-6
    )
    # The head shares nothing, and the same optimizer steps each of its weights.
    head = px.inspect.connections(net, built, net.topology.more[0])
    expected = (W2 - LR * np.asarray(g_w2)).reshape(-1)
    np.testing.assert_allclose(
        np.sort(head.field(px.WEIGHT)), np.sort(expected), rtol=1e-4, atol=1e-6
    )


def test_adam_on_a_shared_layer_equals_adam_on_the_one_kernel() -> None:
    """The moments are the weight's: three steps, against Adam written out."""
    steps, b1, b2, eps = 3, 0.9, 0.999, 1e-8
    net = trained(px.optim.adam(LR, GRAD))

    built = stepped(net, targets=TARGET, steps=steps)

    params = [jnp.asarray(W), jnp.asarray(W2)]
    m = [jnp.zeros_like(p) for p in params]
    v = [jnp.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        grads = jax.grad(loss_of, argnums=(0, 1))(*params)
        for i, g in enumerate(grads):
            m[i] = b1 * m[i] + (1 - b1) * g
            v[i] = b2 * v[i] + (1 - b2) * g * g
            direction = (m[i] / (1 - b1**t)) / (jnp.sqrt(v[i] / (1 - b2**t)) + eps)
            params[i] = params[i] - LR * direction
    np.testing.assert_allclose(
        uses(net, built)[1], at_every_position(params[0]), rtol=1e-4, atol=1e-5
    )


# --------------------------------------------------------------------------- #
# Pruning: by the use, or the weight at every use
# --------------------------------------------------------------------------- #
def test_pruning_one_use_leaves_the_weight_and_its_other_uses() -> None:
    net = network(prune=prune(FromLoudSource()))
    run = nets.Run(net).step(LOUD)

    live, weight = uses(net, run.built)
    expected = np.ones(USES, bool)
    expected[0, :, 0] = False  # position 0 has lost its first input, the others none
    np.testing.assert_array_equal(live, expected)
    np.testing.assert_array_equal(weight[live], at_every_position(W)[live])
    # A second step, quiet.
    out = run.step(X).outputs
    np.testing.assert_allclose(out[0], W[:, 1:] @ X[0, 1:], rtol=1e-6)
    np.testing.assert_allclose(out[1:], X[1:] @ W.T, rtol=1e-6)


def test_after_a_use_is_pruned_the_update_sums_the_uses_that_are_left() -> None:
    """Updated, then pruned, in each step: the second step has one use fewer."""
    net = updated(policies.Accumulate(), prune=prune(FromLoudSource()))
    built = stepped(net, LOUD, steps=2)

    first = LOUD.sum(axis=0)  # every use, the loud one included
    second = first.copy()
    second[0] -= LOUD[0, 0]  # position 0 no longer uses the weights of input 0
    live, weight = uses(net, built)
    np.testing.assert_allclose(
        weight[live], at_every_position(W + first + second)[live], rtol=1e-5
    )
    np.testing.assert_array_equal(uses(net, built, STEPS)[1][live], 2)


@pytest.mark.parametrize(
    ("policy", "left"),
    [
        # Only the largest weight is above 0.35, and every use reads that value.
        pytest.param(
            HeavyUse(), np.where(W > 0.35, 0, POSITIONS), id="of_every_use_the_weight"
        ),
        pytest.param(
            FirstPositionUse(),
            np.full(W.shape, POSITIONS - 1),
            id="of_every_use_its_source",
        ),
        pytest.param(
            Heavier(0.15), np.where(HEAVY, 0, POSITIONS), id="once_for_the_weight"
        ),
        # A weight's one answer is that of its lowest live use, which is in the
        # first position for every weight: every weight goes, at every position.
        pytest.param(
            FirstPosition(),
            np.zeros(W.shape, int),
            id="once_for_the_weight_whatever_its_uses_would_say",
        ),
    ],
)
def test_a_predicate_is_asked_of_every_use_or_once_for_the_weight(
    policy: Any, left: np.ndarray
) -> None:
    net = network(prune=prune(policy))

    live, _ = uses(net, stepped(net))

    assert 0 < HEAVY.sum() < HEAVY.size and (W > 0.35).sum() == 1
    np.testing.assert_array_equal(live.sum(axis=0), left)


@pytest.mark.parametrize("batch", [None, 2])
def test_a_layer_with_weights_removed_trains_as_the_kernel_with_them_masked(
    batch: int | None,
) -> None:
    """Two SGD steps; the heavy weights are removed at the end of the first."""
    grads = jax.grad(loss_of, argnums=(0, 1))
    g_w, g_w2 = grads(jnp.asarray(W), jnp.asarray(W2))
    w1, w21 = W - LR * g_w, W2 - LR * g_w2
    # Between the second and the third largest weight after the first step.
    ordered = np.sort(np.asarray(w1).ravel())
    threshold = float((ordered[-2] + ordered[-3]) / 2)
    keep = np.asarray(w1) <= threshold
    assert (~keep).sum() == 2
    g_w, _ = grads(w1 * keep, w21)

    net = trained(px.optim.sgd(LR, GRAD), prune=prune(Heavier(threshold)))
    live, weight = uses(net, stepped(net, targets=TARGET, steps=2, batch=batch))

    # A removed weight has no use left at any position; a weight that is left is
    # stepped by the gradient of the masked function.
    np.testing.assert_array_equal(live, at_every_position(keep))
    np.testing.assert_allclose(
        weight[live], at_every_position(w1 - LR * g_w)[live], rtol=1e-4, atol=1e-6
    )


# --------------------------------------------------------------------------- #
# Growth: a weight with no live use is free, and comes back at every use
# --------------------------------------------------------------------------- #
FIRST_HEAVY = np.zeros(W.size, bool)
FIRST_HEAVY[np.flatnonzero(HEAVY.reshape(-1))[0]] = True
FIRST_HEAVY = FIRST_HEAVY.reshape(W.shape)

# id, the layer's rules, batch, steps, weights grown in the last step, and the
# weights that have their uses afterwards (None: not looked at).
GROWTH: list[tuple[str, dict[str, Any], int | None, int, int, Any]] = [
    (
        "a_removed_weight_comes_back_at_every_use",
        {"prune": Heavier(0.15), "grow": Back()},
        None,
        1,
        int(HEAVY.sum()),
        np.ones(W.shape, bool),
    ),
    (
        "in_a_batch_too",
        {"prune": Heavier(0.15), "grow": Back()},
        2,
        1,
        int(HEAVY.sum()),
        np.ones(W.shape, bool),
    ),
    (
        "a_weight_with_a_live_use_is_not_grown",
        {"grow": Back()},
        None,
        2,
        0,
        np.ones(W.shape, bool),
    ),
    (
        # The score falls along the kernel, so the first removed weight is the best.
        "the_best_free_weights_up_to_the_cap",
        {"prune": Heavier(0.15), "grow": OneAStep()},
        None,
        1,
        1,
        ~HEAVY | FIRST_HEAVY,
    ),
    (
        "a_weight_proposed_twice_in_a_step_is_grown_once",
        {"prune": Heavier(0.15), "grow": TheSameWeight()},
        None,
        1,
        1,
        None,
    ),
    (
        "a_weight_that_is_not_the_layers_is_not_grown",
        {"prune": Heavier(0.15), "grow": NotTheLayers()},
        None,
        1,
        0,
        ~HEAVY,
    ),
]


@pytest.mark.parametrize(
    ("rules", "batch", "steps", "grown", "back"),
    [pytest.param(*row[1:], id=row[0]) for row in GROWTH],
)
def test_growth_in_a_layer_that_shares_is_of_whole_weights(
    rules: dict[str, Any], batch: int | None, steps: int, grown: int, back: Any
) -> None:
    assert HEAVY.sum() >= 2
    layer = {
        kind: px.policies.Prune(conn=rule) if kind == "prune" else grow(rule)
        for kind, rule in rules.items()
    }
    net = network(shared_layer(**layer))

    static, state = stepped(net, steps=steps, batch=batch)

    assert int(state.grown) == grown  # counted in weights, not in connections
    if back is not None:
        live, weight = uses(net, (static, state))
        np.testing.assert_array_equal(live, at_every_position(back))
        # Removed and grown back in one step, a weight has the value `init` wrote.
        removed = HEAVY if "prune" in rules else np.zeros_like(HEAVY)
        np.testing.assert_array_equal(
            weight[live], at_every_position(np.where(removed, 0.0, W))[live]
        )


def test_a_grown_weight_starts_with_fresh_optimizer_state() -> None:
    # After Adam's first step every weight has moved by about LR; the two that
    # end up heaviest are removed and grown back in that step.
    plain_net = trained(px.optim.adam(LR, GRAD))
    plain = uses(plain_net, stepped(plain_net, targets=TARGET))[1][0]
    ordered = np.sort(plain.ravel())
    threshold = float((ordered[-2] + ordered[-3]) / 2)
    back = at_every_position(plain > threshold)
    net = trained(px.optim.adam(LR, GRAD), prune=prune(Heavier(threshold)), grow=grow())

    static, state = stepped(net, targets=TARGET)

    def read(field: str, dtype: Any = np.float32) -> np.ndarray:
        # Adam's columns, read through the uses of each weight.
        return uses(net, (static, state), px.ConnField[dtype](field))[1]

    assert int(state.grown) == 2
    np.testing.assert_array_equal(read("weight")[back], 0.0)
    np.testing.assert_allclose(
        read("weight")[~back], at_every_position(plain)[~back], rtol=1e-6
    )
    # The moments and the step count of a grown weight are those of a new one.
    for name in ("opt/m", "opt/v", "opt/t"):
        np.testing.assert_array_equal(read(name)[back], 0)
    np.testing.assert_array_equal(read("opt/t")[~back], 1)
    assert (read("opt/v")[~back] > 0).all()


REWIRING_STEPS = 8


def rewired_in_numpy(regrown_a_step: int | None) -> list[tuple[np.ndarray, np.ndarray]]:
    """`toy.DeepR` on the kernel, written out: the kernel and which entries are alive.

    A weight that changes sign is removed; `Back` grows the first free ones at zero.
    """
    w, w2 = W.copy(), W2.copy()
    alive = np.ones_like(w, bool)
    history = []
    for _ in range(REWIRING_STEPS):
        g_w, g_w2 = jax.grad(loss_of, argnums=(0, 1))(
            jnp.asarray(w * alive), jnp.asarray(w2)
        )
        w2 = w2 - LR * np.asarray(g_w2)
        new = w - LR * (np.asarray(g_w) + toy.L1 * np.sign(w))
        crossed = alive & (w * new < 0.0)
        w = np.where(alive, new, w)  # a removed weight is not stepped
        alive = alive & ~crossed
        free = np.flatnonzero(~alive.reshape(-1))
        back = free if regrown_a_step is None else free[:regrown_a_step]
        w.reshape(-1)[back] = 0.0
        alive.reshape(-1)[back] = True
        history.append((w.copy(), alive.copy()))
    return history


@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize(
    "regrown_a_step", [None, 1], ids=["all_regrown", "one_regrown_a_step"]
)
def test_a_shared_layer_rewires_as_the_kernel_with_its_removed_entries_masked(
    regrown_a_step: int | None, batch: int | None
) -> None:
    net = trained(
        px.optim.sgd(LR, GRAD),
        update=px.policies.Update(conn=toy.DeepR()),
        prune=prune(SignCrossed()),
        grow=grow(Back() if regrown_a_step is None else OneAStep()),
    )
    static, state = net.build(KEY)
    step = px.make_step(net, static, batch_size=batch)
    expected = rewired_in_numpy(regrown_a_step)
    # The run does remove and regrow weights, and at one a step some wait.
    assert sum(int((kernel == 0.0).sum()) for kernel, _ in expected) >= 2
    if regrown_a_step == 1:
        assert sum(int((~alive).sum()) for _, alive in expected) > 0

    for kernel, alive in expected:
        state = step(state, nets.inputs(X, TARGET, batch)).state

        live, weight = uses(net, (static, state))
        np.testing.assert_array_equal(live, at_every_position(alive))
        np.testing.assert_allclose(
            weight[live], at_every_position(kernel)[live], rtol=2e-4, atol=1e-6
        )
        assert not bool(state.overflow)


# --------------------------------------------------------------------------- #
# What is refused, and what the user is told
# --------------------------------------------------------------------------- #
def more_weights_than_connections() -> None:
    """(3, 4) broadcast against a block of (3, 1) would be (3, 4): not its shape."""

    class Net(pxl.Module):
        def setup(self) -> None:
            self.units = pxl.CreateUnits()
            self.weight = pxl.CreateConnections()

        def __call__(self, x: pxl.Units) -> pxl.Units:
            y = self.units(shape=(POSITIONS, 1))
            self.weight(x, y, weight_shape=(POSITIONS, 4))
            return y

    network(Net(), input_shape=(POSITIONS, 1)).build(KEY)


def a_weight_with_no_connection() -> None:
    """One weight for each of 4 sources, shared by 3 units; no pair of source 0."""
    where = np.ones((3, 4), bool)
    where[:, 0] = False
    wired((4,), (3,), where=where, weight_shape=(1, 4)).build(KEY)


class WithUnits:
    per = "weight"

    def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] > 0.0


class PerKernel(px.policies.PruneConnPolicy):
    per = "kernel"

    def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] > 0.0


class DedupesLive(Back):
    dedupe_live = True


def built(fc: Any, *more: Any, **fields: Any) -> Callable[[], Any]:
    return lambda: network(fc, *more, **fields).build(KEY)


REFUSED: list[tuple[str, Callable[[], Any], type[Exception], str]] = [
    (
        "weights_that_do_not_broadcast",
        lambda: wired(weight_shape=(5,)).build(KEY),
        ShapeError,
        "does not broadcast",
    ),
    (
        "weights_with_more_axes_than_the_block",
        lambda: wired(weight_shape=(1, POSITIONS, D_OUT, D_IN)).build(KEY),
        ShapeError,
        "does not broadcast",
    ),
    (
        "weights_that_would_need_more_connections",
        more_weights_than_connections,
        ShapeError,
        r"\(3, 1\)",
    ),
    (
        "a_negative_axis",
        lambda: wired(weight_shape=(D_OUT, -1)).build(KEY),
        BuildError,
        "non-negative integers",
    ),
    (
        "a_shared_weight_left_with_no_connection",
        a_weight_with_no_connection,
        BuildError,
        r"leaves 1 of them with no connection \(the first at \(0, 0\)\)",
    ),
    (
        "initial_values_for_each_use_and_not_for_each_weight",
        built(
            Dense(
                D_OUT,
                shared=True,
                bias=False,
                init=px.init.array(np.zeros(USES, np.float32)),
            )
        ),
        BuildError,
        "fc/weight",
    ),
    (
        "a_pruning_per_weight_on_a_layer_that_does_not_share",
        built(Dense(D_OUT, bias=False, prune=prune(Heavier(0.1)))),
        BuildError,
        r'(?s)Heavier \(the pruning of fc/weight\) has per = "weight".*'
        r"does not share weights.*predicate\(self, u, c, cid, g\)",
    ),
    (
        "a_network_wide_pruning_per_weight_with_a_layer_that_does_not_share",
        built(shared_layer(), Dense(1, bias=False), prune=prune(Heavier(0.1))),
        BuildError,
        r"(?s)\(the pruning of more/0/weight\).*does not share weights",
    ),
    (
        "a_predicate_per_weight_that_takes_units",
        built(shared_layer(prune=prune(WithUnits()))),
        BuildError,
        r"(?s)its predicate takes 4 arguments after self.*"
        r"`predicate\(self, c, cid, g\)`",
    ),
    (
        "a_per_that_is_neither_use_nor_weight",
        built(shared_layer(prune=prune(PerKernel()))),
        BuildError,
        r"""(?s)has per = 'kernel'.*"use\"""",
    ),
    (
        "a_growth_rule_that_proposes_pairs",
        built(shared_layer(grow=grow(Pairs()))),
        BuildError,
        r"(?s)grow     Pairs   proposes pairs, in a layer that shares weights.*"
        r'Set `proposes = "weights"`.*WeightProposal',
    ),
    (
        "a_growth_rule_that_scores",
        built(shared_layer(grow=grow(policies.Scores()))),
        BuildError,
        "scores, in a layer that shares weights",
    ),
    (
        "proposing_weights_in_a_layer_that_shares_nothing",
        built(Dense(D_OUT, bias=False, grow=grow())),
        BuildError,
        r'(?s)grow     Back   proposes is "weights".*shares no weights',
    ),
    (
        "dedupe_live_which_has_no_meaning_for_weights",
        built(shared_layer(grow=grow(DedupesLive()))),
        BuildError,
        r"(?s)sets dedupe_live.*the weights it started with",
    ),
    (
        "a_capacity_which_has_no_meaning_for_weights",
        built(shared_layer(grow=grow(), capacity=100)),
        BuildError,
        r"(?s)the layer has capacity=100.*the weights it started with",
    ),
    (
        "pruning_by_the_use_in_a_layer_that_grows_weights_back",
        built(shared_layer(prune=prune(HeavyUse()), grow=grow())),
        BuildError,
        r"(?s)fc/weight shares weights and grows them back \(Back\).*"
        r'removes one use at a time.*set `per = "weight"` on the pruning',
    ),
]


@pytest.mark.parametrize(
    ("declare", "error", "message"),
    [pytest.param(*row[1:], id=row[0]) for row in REFUSED],
)
def test_a_declaration_that_cannot_be_built_is_refused_with_its_reason(
    declare: Callable[[], Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        declare()
