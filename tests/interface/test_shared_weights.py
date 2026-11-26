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
def test_an_update_of_a_shared_layer_is_refused() -> None:
    net = network(shared_layer(), update=px.policies.Update(conn=Halve()))

    with pytest.raises(BuildError, match="fc/weight shares weights.*update policy"):
        net.build(KEY)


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


def test_a_batched_step_over_shared_weights_is_refused() -> None:
    net = network(shared_layer(), batch_reduction=px.policies.MeanFloatFirstRest())
    static, _ = net.build(KEY)

    with pytest.raises(BuildError, match="shares weights"):
        px.make_step(net, static, batch_size=2)
