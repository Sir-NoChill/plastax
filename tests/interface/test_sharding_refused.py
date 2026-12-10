"""A network built from a topology is not sharded.

Each layer's connections are kept at fixed positions, which a layer's policies, shared
weights, the dense format and layer growth all rely on, and sharding does not keep them.
So sharding is refused by name wherever it meets such a network: `Network.build` and
`Network.init`, `plastax.layers.materialize`, `px.make_step` (and so `px.Driver`) and
`px.distribute_state`. A network built with `NetworkBuilder` is sharded as before.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, Dense

KEY = jax.random.key(0)
SHARDS = px.ShardSpec(axis_name="shards", num_shards=2)
REFUSED = "{name} cannot be sharded. It is built from a topology"


class WeightedSum:
    """Units that sum their weighted inputs."""

    combine = px.monoid.sum_

    def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


class Topology(pxl.Module):
    def setup(self) -> None:
        self.fc = Dense(3)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        return self.fc(x)


class Net(px.Network[None]):
    topology = Topology()
    input_shape = (4,)
    forward = WeightedSum()


class ShardedNet(Net):
    config = px.Config(sharding=SHARDS)


def refused(name: str) -> Any:
    return pytest.raises(BuildError, match=REFUSED.format(name=name))


def test_without_sharding_the_network_builds_and_steps() -> None:
    driver = Net.init(KEY)
    result = driver.step(px.StepInputs(inputs=jnp.ones(4), targets=None))
    assert np.isfinite(np.asarray(result.loss)).all()


def test_message_says_why_and_what_to_do() -> None:
    with pytest.raises(BuildError) as raised:
        ShardedNet.build(KEY)
    message = str(raised.value)
    assert message.startswith("ShardedNet cannot be sharded.")
    assert "each layer's connections at fixed positions" in message
    assert "Build it without sharding" in message


def test_build_and_init_refuse_a_sharded_class() -> None:
    with refused("ShardedNet"):
        ShardedNet.build(KEY)
    with refused("ShardedNet"):
        ShardedNet.init(KEY)


def test_materialize_refuses_a_sharded_class() -> None:
    record = pxl.trace(ShardedNet.topology, {"x": (4,)})
    with refused("ShardedNet"):
        pxl.materialize(record, ShardedNet, KEY, globals_=None)


def test_make_step_and_driver_refuse_a_sharded_static() -> None:
    static, state = Net.build(KEY)
    assert static.layout is not None
    sharded = dataclasses.replace(static, sharding=SHARDS)
    with refused("Net"):
        px.make_step(Net, sharded)
    with refused("Net"):
        px.Driver(Net, sharded, state)


def test_distribute_state_refuses_a_sharded_static() -> None:
    static, state = Net.build(KEY)
    sharded = dataclasses.replace(static, sharding=SHARDS)
    with refused("This network"):
        px.distribute_state(sharded, state)
    assert px.distribute_state(static, state) is state


def test_a_network_with_no_topology_is_still_sharded() -> None:
    class Legacy(px.Network[None]):
        forward = WeightedSum()

    static, state = px.NetworkBuilder.from_topology(
        Legacy,
        px.topology.sequential(px.topology.input_units(4), px.topology.dense(4, 4)),
        KEY,
        globals_=None,
        sharding=SHARDS,
    )
    assert static.layout is None and static.sharding == SHARDS
    px.make_step(Legacy, static)
    px.distribute_state(static, state)
