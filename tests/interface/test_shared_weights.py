"""Shared weights: one weight used by many connections.

Design document section 3.8; plan `plans/20261126T174611Z-shared-weight-connections.md`
(workspace root). This branch tries the alternative to an index per connection: the
weights have a shape that broadcasts against the handles, and which weight a
connection uses follows from its place in the block (`ConnBlock.weight_of`).

So far: what a sharing layer writes in the build record.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, CreateConnections, CreateUnits, Dense, ShapeError

POSITIONS, D_IN, D_OUT = 3, 4, 2


def traced(fc: Dense, shape: tuple[int, ...] = (POSITIONS, D_IN)) -> pxl.Record:
    class Net(pxl.Module):
        def setup(self) -> None:
            self.fc = fc

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.fc(x)

    return pxl.trace(Net(), {"x": shape})


def wired(**call: Any) -> pxl.Record:
    """Every unit of a (3, 4) input to a new (3, 2) layer, position by position."""

    class Net(pxl.Module):
        def setup(self) -> None:
            self.units = CreateUnits()
            self.weight = CreateConnections()

        def __call__(self, x: pxl.Units) -> pxl.Units:
            y = self.units(shape=(POSITIONS, D_OUT))
            self.weight(x[..., None, :], y[..., :, None], **call)
            return y

    return pxl.trace(Net(), {"x": (POSITIONS, D_IN)})


def used(block: pxl.ConnBlock) -> np.ndarray:
    """The weight every connection of a block uses, in block order."""
    return block.weight_of(np.arange(block.src.size))


# --------------------------------------------------------------------------- #
# What a shared Dense layer writes down
# --------------------------------------------------------------------------- #
def test_a_shared_layer_has_one_connection_for_each_use() -> None:
    private = traced(Dense(D_OUT, bias=False)).blocks[0]
    shared = traced(Dense(D_OUT, shared=True, bias=False)).blocks[0]

    assert shared.src.shape == (POSITIONS * D_OUT * D_IN,)
    np.testing.assert_array_equal(shared.src, private.src)
    np.testing.assert_array_equal(shared.dst, private.dst)


def test_a_private_layer_says_nothing_about_sharing() -> None:
    block = traced(Dense(D_OUT, bias=False)).blocks[0]

    assert block.weight_shape is None
    np.testing.assert_array_equal(used(block), np.arange(block.src.size))


def test_a_shared_layer_stores_nothing_for_each_connection() -> None:
    """The record holds the weights' shape; every array in it is a private one's."""
    private = traced(Dense(D_OUT, bias=False)).blocks[0]
    shared = traced(Dense(D_OUT, shared=True, bias=False)).blocks[0]

    arrays = {k for k, v in vars(shared).items() if isinstance(v, np.ndarray)}
    assert arrays == {k for k, v in vars(private).items() if isinstance(v, np.ndarray)}


def test_a_shared_layer_has_one_weight_for_each_feature_and_source() -> None:
    block = traced(Dense(D_OUT, shared=True, bias=False)).blocks[0]

    assert block.weight_shape == (D_OUT, D_IN)
    assert sorted(set(used(block).tolist())) == list(range(D_OUT * D_IN))


def test_every_position_uses_the_same_weight_for_the_same_pair() -> None:
    """Connection (p, j, i) uses weight (j, i), whatever the position p."""
    block = traced(Dense(D_OUT, shared=True, bias=False)).blocks[0]

    by_position = used(block).reshape(POSITIONS, D_OUT, D_IN)
    kernel = np.arange(D_OUT * D_IN).reshape(D_OUT, D_IN)
    for position in by_position:
        np.testing.assert_array_equal(position, kernel)


def test_a_weights_uses_are_one_at_each_position() -> None:
    record = traced(Dense(D_OUT, shared=True, bias=False))
    block = record.blocks[0]
    x = record.inputs["x"]
    out = record.outputs[0]

    for j in range(D_OUT):
        for i in range(D_IN):
            uses = used(block) == j * D_IN + i
            np.testing.assert_array_equal(block.src[uses], x[:, i])
            np.testing.assert_array_equal(block.dst[uses], out[:, j])


def test_a_shared_layers_bias_is_one_weight_for_each_feature() -> None:
    record = traced(Dense(D_OUT, shared=True))
    bias = next(b for b in record.blocks if b.path == ("fc", "bias_weight"))
    out = record.outputs[0]

    assert bias.weight_shape == (D_OUT,)
    assert bias.src.shape == (POSITIONS * D_OUT,)
    for j in range(D_OUT):
        np.testing.assert_array_equal(bias.dst[used(bias) == j], out[:, j])


def test_a_shared_layer_on_one_position_has_one_use_of_each_weight() -> None:
    block = traced(Dense(D_OUT, shared=True, bias=False), (D_IN,)).blocks[0]

    np.testing.assert_array_equal(used(block), np.arange(D_OUT * D_IN))


def test_a_shared_layer_over_two_leading_axes() -> None:
    record = traced(Dense(D_OUT, shared=True, bias=False), (2, POSITIONS, D_IN))
    block = record.blocks[0]

    assert block.weight_shape == (D_OUT, D_IN)
    kernel = np.arange(D_OUT * D_IN).reshape(D_OUT, D_IN)
    np.testing.assert_array_equal(
        used(block).reshape(2, POSITIONS, D_OUT, D_IN),
        np.broadcast_to(kernel, (2, POSITIONS, D_OUT, D_IN)),
    )


# --------------------------------------------------------------------------- #
# Giving a block of connections shared weights
# --------------------------------------------------------------------------- #
def test_the_weights_broadcast_like_the_handles() -> None:
    """Weight (j, i) for connection (p, j, i): the index array a broadcast gives."""
    block = wired(weight_shape=(D_OUT, D_IN)).blocks[0]
    index = np.arange(D_OUT * D_IN).reshape(D_OUT, D_IN)

    np.testing.assert_array_equal(
        used(block), np.broadcast_to(index, (POSITIONS, D_OUT, D_IN)).reshape(-1)
    )


def test_an_axis_of_one_shares_along_it() -> None:
    """One weight for each position, used by all eight of its connections."""
    block = wired(weight_shape=(POSITIONS, 1, 1)).blocks[0]

    for position, weights in enumerate(used(block).reshape(POSITIONS, D_OUT * D_IN)):
        np.testing.assert_array_equal(weights, position)


def test_a_middle_axis_may_be_shared() -> None:
    """One weight for each (position, source), the same for every feature."""
    block = wired(weight_shape=(POSITIONS, 1, D_IN)).blocks[0]
    index = np.arange(POSITIONS * D_IN).reshape(POSITIONS, 1, D_IN)

    np.testing.assert_array_equal(
        used(block), np.broadcast_to(index, (POSITIONS, D_OUT, D_IN)).reshape(-1)
    )


def test_one_weight_for_the_whole_block() -> None:
    block = wired(weight_shape=()).blocks[0]

    np.testing.assert_array_equal(used(block), np.zeros(POSITIONS * D_OUT * D_IN))


def test_a_weight_is_found_for_any_connection_alone() -> None:
    """The rule needs the block's shapes and the connection's place, nothing else."""
    block = wired(weight_shape=(D_OUT, D_IN)).blocks[0]

    k = np.array([[23, 0], [9, 14]])
    np.testing.assert_array_equal(block.weight_of(k), k % (D_OUT * D_IN))


def test_the_index_of_every_connection_is_what_the_engine_is_given() -> None:
    block = traced(Dense(D_OUT, shared=True, bias=False)).blocks[0]

    index = block.weight_index
    assert index is not None
    assert index.dtype == np.int32
    assert index.shape == block.src.shape
    np.testing.assert_array_equal(index, block.weight_of(np.arange(block.src.size)))
    for position in index.reshape(POSITIONS, D_OUT * D_IN):
        np.testing.assert_array_equal(position, np.arange(D_OUT * D_IN))


def test_a_private_block_has_no_index() -> None:
    assert traced(Dense(D_OUT, bias=False)).blocks[0].weight_index is None


def test_weights_that_do_not_broadcast_are_refused() -> None:
    with pytest.raises(ShapeError, match="does not broadcast"):
        wired(weight_shape=(5,))


def test_weights_with_more_axes_than_the_block_are_refused() -> None:
    with pytest.raises(ShapeError, match="does not broadcast"):
        wired(weight_shape=(1, POSITIONS, D_OUT, D_IN))


def test_weights_that_would_need_more_connections_are_refused() -> None:
    """(3, 4) broadcast against a block of (3, 1) would be (3, 4): not its shape."""

    class Net(pxl.Module):
        def setup(self) -> None:
            self.units = CreateUnits()
            self.weight = CreateConnections()

        def __call__(self, x: pxl.Units) -> pxl.Units:
            y = self.units(shape=(POSITIONS, 1))
            self.weight(x, y, weight_shape=(POSITIONS, 4))
            return y

    with pytest.raises(ShapeError, match=r"\(3, 1\)"):
        pxl.trace(Net(), {"x": (POSITIONS, 1)})


def test_a_negative_axis_is_refused() -> None:
    with pytest.raises(BuildError, match="non-negative integers"):
        wired(weight_shape=(D_OUT, -1))


# --------------------------------------------------------------------------- #
# In a built network: the store, and reading through it
# --------------------------------------------------------------------------- #
W = (np.arange(D_OUT * D_IN, dtype=np.float32).reshape(D_OUT, D_IN) - 3.0) / 10.0
B = np.array([0.25, -0.5], np.float32)
X1 = np.array([1.0, -2.0, 3.0, 0.5], np.float32)
X = np.stack([X1, 2.0 * X1, -0.5 * X1])  # (POSITIONS, D_IN)
KEY = jax.random.key(0)


class WeightedSum:
    """Units that sum their weighted inputs."""

    combine = px.monoid.sum_

    def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


class Halve(px.policies.UpdateConnPolicy):
    def contribution(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return u[px.ACTIVATION, src]

    def step(self, c: Any, cid: Any, g: Any, total: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.5 * c[px.WEIGHT, cid]))


class Never(px.policies.PruneConnPolicy):
    def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] > 1e9


def network(fc: Dense, *more: Dense, **fields: Any) -> type[px.Network[None]]:
    """A network of `fc` and then each of `more`, on a (POSITIONS, D_IN) input."""

    class Topology(pxl.Module):
        def setup(self) -> None:
            self.fc = fc
            self.more = list(more)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            x = self.fc(x)
            for layer in self.more:
                x = layer(x)
            return x

    attributes = {
        "topology": Topology(),
        "input_shape": (POSITIONS, D_IN),
        "forward": WeightedSum(),
        **fields,
    }
    return type("Net", (px.Network,), attributes)


def outputs(net: type[px.Network[None]], x: np.ndarray = X) -> np.ndarray:
    """The network's outputs after one step, in the shape the topology returned."""
    static, state = net.build(KEY)
    result = px.make_step(net, static)(
        state, px.StepInputs(inputs=jnp.asarray(x), targets=None)
    )
    ids = np.asarray(static.output_ids)
    assert static.output_shape is not None
    return np.asarray(result.state.units["activation"])[ids].reshape(
        static.output_shape
    )


def shared_layer(**given: Any) -> Dense:
    return Dense(D_OUT, shared=True, bias=False, init=px.init.array(W), **given)


def test_the_store_holds_one_value_for_each_shared_weight() -> None:
    static, state = network(shared_layer()).build(KEY)

    assert static.num_shared == D_OUT * D_IN
    assert set(state.shared) == {"weight"}
    np.testing.assert_array_equal(np.asarray(state.shared["weight"]), W.reshape(-1))


def test_every_use_reads_the_same_weight() -> None:
    net = network(shared_layer())
    built = net.build(KEY)
    fc = net.topology.fc

    read = px.inspect.connections(net, built, fc)
    weights = read.field(px.WEIGHT)
    sources, destinations = (
        px.inspect.sources(net, fc),
        px.inspect.destinations(net, fc),
    )
    feature = (np.searchsorted(destinations, read.dst)) % D_OUT
    source = (np.searchsorted(sources, read.src)) % D_IN

    assert weights.shape == (POSITIONS * D_OUT * D_IN,)
    np.testing.assert_array_equal(weights, W[feature, source])


def test_the_forward_pass_uses_the_one_kernel_at_every_position() -> None:
    np.testing.assert_allclose(outputs(network(shared_layer())), X @ W.T, rtol=1e-6)


def test_a_shared_bias_is_added_at_every_position() -> None:
    fc = Dense(D_OUT, shared=True, init=px.init.array(W), bias_init=px.init.array(B))

    np.testing.assert_allclose(outputs(network(fc)), X @ W.T + B, rtol=1e-6)


def test_a_private_layer_after_a_shared_one_keeps_its_own_weights() -> None:
    """Both kinds in one network, read through one view."""
    w2 = (np.arange(POSITIONS * 3 * D_OUT, dtype=np.float32) - 7.0) / 5.0
    w2 = w2.reshape(POSITIONS, 3, D_OUT)
    second = Dense(3, bias=False, init=px.init.array(w2))

    hidden = X @ W.T
    expected = np.einsum("pkj,pj->pk", w2, hidden)
    np.testing.assert_allclose(
        outputs(network(shared_layer(), second)), expected, rtol=1e-5
    )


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


def test_an_initializer_of_the_wrong_shape_is_refused() -> None:
    per_use = np.zeros((POSITIONS, D_OUT, D_IN), np.float32)
    fc = Dense(D_OUT, shared=True, bias=False, init=px.init.array(per_use))

    with pytest.raises(BuildError, match="fc/weight"):
        network(fc).build(KEY)


def test_a_network_that_shares_nothing_has_no_store_and_no_index() -> None:
    private = Dense(D_OUT, bias=False, init=px.init.array(np.stack([W] * POSITIONS)))
    static, state = network(private).build(KEY)

    assert static.num_shared == 0
    assert state.shared == {}
    assert "weight_index" not in state.conns[0]
    assert [f.name for f in static.conn_fields] == [
        "from_id",
        "to_id",
        "dead",
        "weight",
    ]


def test_a_shared_and_a_private_layer_of_the_same_weights_agree() -> None:
    private = Dense(D_OUT, bias=False, init=px.init.array(np.stack([W] * POSITIONS)))

    np.testing.assert_allclose(
        outputs(network(shared_layer())), outputs(network(private)), rtol=1e-6
    )


# --------------------------------------------------------------------------- #
# Refused, by name, until it is built
# --------------------------------------------------------------------------- #
def test_a_shared_layer_given_no_update_is_built_beside_one_that_has_it() -> None:
    second = Dense(3, bias=False)
    net = network(
        shared_layer(update=None), second, update=px.policies.Update(conn=Halve())
    )

    static, _ = net.build(KEY)

    assert static.num_shared == D_OUT * D_IN


def test_pruning_in_a_shared_layer_is_refused() -> None:
    net = network(shared_layer(), prune=px.policies.Prune(conn=Never()))

    with pytest.raises(BuildError, match="fc/weight shares weights.*prune policy"):
        net.build(KEY)


# --------------------------------------------------------------------------- #
# The update: every use contributes, the uses are combined, one step is taken
# --------------------------------------------------------------------------- #
STEPS = px.ConnField[np.int32]("steps")  # how many times `step` ran for the weight
LAST = px.ConnField[np.float32]("last")  # the last total `step` was given


class Accumulate(px.policies.UpdateConnPolicy):
    """w <- w + combine(the source activations of the weight's uses)."""

    def contribution(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return u[px.ACTIVATION, src]

    def step(self, c: Any, cid: Any, g: Any, total: Any) -> px.ConnWrite:
        return px.ConnWrite.of(
            (px.WEIGHT, c[px.WEIGHT, cid] + total),
            (STEPS, c[STEPS, cid] + 1),
            (LAST, total),
        )


class AccumulateMax(Accumulate):
    combine = px.monoid.max_


def updated(update: Any, *layers: Dense, **fields: Any) -> type[px.Network[None]]:
    layers = layers or (shared_layer(),)
    return network(
        *layers,
        update=px.policies.Update(conn=update),
        extra_conn_fields=(STEPS, LAST),
        batch_reduction=px.policies.MeanFloatFirstRest(),
        **fields,
    )


def stepped(
    net: type[px.Network[None]],
    x: np.ndarray = X,
    *,
    steps: int = 1,
    targets: np.ndarray | None = None,
    layout: str = "auto",
    kill: Any = None,
) -> tuple[Any, Any]:
    """Build `net` and step it. `x` with one more axis than the input is a batch."""
    static, state = net.build(KEY)
    if kill is not None:
        state = kill(state)
    batch = None if x.ndim == 2 else x.shape[0]
    step = px.make_step(net, static, batch_size=batch, layout=layout)
    given = px.StepInputs(
        inputs=jnp.asarray(x), targets=None if targets is None else jnp.asarray(targets)
    )
    for _ in range(steps):
        state = step(state, given).state
    return static, state


def kernel(state: Any) -> np.ndarray:
    """The shared layer's weights, which are the first in the store."""
    return np.asarray(state.shared["weight"])[: D_OUT * D_IN].reshape(D_OUT, D_IN)


def test_a_shared_weight_receives_the_sum_over_its_uses() -> None:
    _, state = stepped(updated(Accumulate()))

    np.testing.assert_allclose(kernel(state), W + X.sum(axis=0)[None, :], rtol=1e-6)


def test_combine_may_be_another_monoid() -> None:
    _, state = stepped(updated(AccumulateMax()))

    np.testing.assert_allclose(kernel(state), W + X.max(axis=0)[None, :], rtol=1e-6)


def test_step_runs_once_for_a_weight_and_not_once_for_each_use() -> None:
    _, state = stepped(updated(Accumulate()))

    np.testing.assert_array_equal(np.asarray(state.shared["steps"]), 1)
    np.testing.assert_allclose(
        np.asarray(state.shared["last"]).reshape(D_OUT, D_IN),
        np.broadcast_to(X.sum(axis=0), (D_OUT, D_IN)),
        rtol=1e-6,
    )


def test_the_fields_an_update_writes_belong_to_the_weight() -> None:
    """Read through any use, they are the weight's one value; no use keeps its own."""
    net = updated(Accumulate())
    static, state = stepped(net, steps=2)

    assert set(state.shared) == {"weight", "steps", "last"}
    read = px.inspect.connections(net, (static, state), net.topology.fc)
    np.testing.assert_array_equal(read.field(STEPS), 2)
    for bucket in state.conns:
        np.testing.assert_array_equal(np.asarray(bucket["steps"]), 0)
        np.testing.assert_array_equal(np.asarray(bucket["weight"]), 0.0)


def test_one_update_steps_a_shared_layer_and_a_private_layer() -> None:
    """The private layer's weights each see their own source; the kernel sees all."""
    w2 = np.ones((POSITIONS, 3, D_OUT), np.float32)
    second = Dense(3, bias=False, init=px.init.array(w2))
    net = updated(Accumulate(), shared_layer(), second)
    static, state = stepped(net)

    np.testing.assert_allclose(kernel(state), W + X.sum(axis=0)[None, :], rtol=1e-6)
    hidden = X @ W.T  # the private layer's sources, as they were in the step
    read = px.inspect.connections(net, (static, state), second)
    sources = px.inspect.sources(net, second)
    np.testing.assert_allclose(
        read.field(px.WEIGHT),
        1.0 + hidden.reshape(-1)[np.searchsorted(sources, read.src)],
        rtol=1e-5,
    )
    np.testing.assert_array_equal(read.field(STEPS), 1)


def test_a_batch_takes_one_step_on_the_mean_of_each_samples_sum() -> None:
    batch = np.stack([X, 3.0 * X])

    _, state = stepped(updated(Accumulate()), batch)

    np.testing.assert_allclose(
        kernel(state), W + 2.0 * X.sum(axis=0)[None, :], rtol=1e-6
    )
    np.testing.assert_array_equal(np.asarray(state.shared["steps"]), 1)


def dead_where(uses: Any) -> Any:
    """Tombstone the connections whose index in the store `uses` selects."""

    def kill(state: Any) -> Any:
        conns = tuple(
            {**b, "dead": b["dead"] | jnp.asarray(uses(np.asarray(b["weight_index"])))}
            for b in state.conns
        )
        return state.__class__(**{**vars(state), "conns": conns})

    return kill


def test_a_dead_use_contributes_nothing() -> None:
    """One use of weight 0 is dead: the weight is stepped with the other two."""

    def first_use_of_weight_zero(index: np.ndarray) -> np.ndarray:
        chosen = np.zeros(index.shape, bool)
        chosen[np.flatnonzero(index == 0)[:1]] = True
        return chosen

    net = updated(Accumulate())
    static, state = stepped(net, kill=dead_where(first_use_of_weight_zero))

    read = px.inspect.connections(net, (static, state), net.topology.fc)
    assert read.src.shape == (POSITIONS * D_OUT * D_IN - 1,)
    np.testing.assert_array_equal(np.asarray(state.shared["steps"]), 1)
    total = float(np.asarray(state.shared["last"])[0])
    assert any(np.isclose(total, X[:, 0].sum() - x) for x in X[:, 0])
    np.testing.assert_allclose(
        kernel(state).reshape(-1)[1:], (W + X.sum(axis=0)[None, :]).reshape(-1)[1:]
    )


def test_a_weight_with_no_live_use_is_not_stepped() -> None:
    _, state = stepped(updated(Accumulate()), kill=dead_where(lambda index: index == 0))

    steps = np.asarray(state.shared["steps"])
    assert steps[0] == 0
    np.testing.assert_array_equal(steps[1:], 1)
    assert kernel(state).reshape(-1)[0] == W.reshape(-1)[0]


# --------------------------------------------------------------------------- #
# Gradients: the backward pass through a shared layer, and an optimizer on it
# --------------------------------------------------------------------------- #
GRAD = px.UnitField[np.float32]("grad")
SEED = px.UnitField[np.float32]("seed")
LR = 0.05
W2 = (
    np.arange(POSITIONS * D_OUT, dtype=np.float32).reshape(POSITIONS, 1, D_OUT) - 2.0
) / 4.0
TARGET = np.array([[0.5], [-1.0], [0.25]], np.float32)


class LinearForward(WeightedSum):
    linear_input = px.ACTIVATION


class SendGrad(px.policies.BackwardConnPolicy):
    linear_input = GRAD

    def map(self, u: Any, src: Any, dst: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[GRAD, dst]


class KeepGrad(px.policies.BackwardUnitPolicy):
    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((GRAD, acc + u[SEED, i]))


class SquaredError(px.policies.LossPolicy):
    seed_field = SEED

    def calculate_loss(self, u: Any, outputs: Any, targets: Any, g: Any) -> Any:
        diff = u.gather(px.ACTIVATION, outputs) - targets
        return 0.5 * jnp.sum(diff * diff), diff


def trained(optimizer: Any) -> type[px.Network[None]]:
    """A shared layer, then a private head: the loss reaches the kernel through both."""
    head = Dense(1, bias=False, init=px.init.array(W2))
    return network(
        shared_layer(),
        head,
        forward=px.policies.Forward(conn=LinearForward(), unit=WeightedSum()),
        backward=px.policies.Backward(conn=SendGrad(), unit=KeepGrad()),
        loss=SquaredError(),
        optimizer=optimizer,
        extra_unit_fields=(GRAD, SEED),
        batch_reduction=px.policies.MeanFloatFirstRest(),
    )


def loss_of(w: Any, w2: Any, x: Any = X) -> Any:
    hidden = x @ w.T
    out = jnp.einsum("pkj,pj->pk", w2, hidden)
    return 0.5 * jnp.sum((out - TARGET) ** 2)


WAYS = [(None, "auto"), (2, "edge_list"), (2, "triton")]  # triton: the XLA product here


@pytest.mark.parametrize(("batch", "layout"), WAYS)
def test_sgd_on_a_shared_layer_takes_the_gradient_summed_over_its_uses(
    batch: int | None, layout: str
) -> None:
    net = trained(px.optim.sgd(LR, GRAD))
    x = X if batch is None else np.stack([X] * batch)
    t = TARGET if batch is None else np.stack([TARGET] * batch)

    static, state = stepped(net, x, targets=t, layout=layout)

    g_w, g_w2 = jax.grad(loss_of, argnums=(0, 1))(jnp.asarray(W), jnp.asarray(W2))
    np.testing.assert_allclose(
        kernel(state), W - LR * np.asarray(g_w), rtol=1e-4, atol=1e-6
    )
    head = net.topology.more[0]
    read = px.inspect.connections(net, (static, state), head)
    expected = (W2 - LR * np.asarray(g_w2)).reshape(-1)
    np.testing.assert_allclose(
        np.sort(read.field(px.WEIGHT)), np.sort(expected), rtol=1e-4, atol=1e-6
    )


def test_adam_on_a_shared_layer_equals_adam_on_the_one_kernel() -> None:
    """The moments are the weight's: three steps, against Adam written out."""
    steps, b1, b2, eps = 3, 0.9, 0.999, 1e-8
    net = trained(px.optim.adam(LR, GRAD))

    _, state = stepped(net, targets=TARGET, steps=steps)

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
        kernel(state), np.asarray(params[0]), rtol=1e-4, atol=1e-5
    )
    assert {"opt/m", "opt/v", "opt/t"} <= set(state.shared)
    np.testing.assert_array_equal(
        np.asarray(state.shared["opt/t"])[: D_OUT * D_IN], steps
    )
