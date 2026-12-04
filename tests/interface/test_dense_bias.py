"""A bias's constant `one` is known at build and not read in a step.

Plan `plans/20261202T200706Z-claims-worklist-checks-blockers.md` (workspace root), W5.
A dense block whose sources are all one constant unit records the value
(`DenseBlock.src_constant`), and the step uses it in place of the activation it would
read: the forward product and the update's totals. The oracle is the same step with
the value cleared, which reads the column as before.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px

from . import test_dense_walk as walk
from . import test_max_pool as mp

KEY = jax.random.key(0)

NETWORKS = {
    **walk.NETWORKS,
    # The first layer on rows: the walk over whole columns, with dense layers after.
    "mlp-after-rows": lambda: mp.network(walk.Mlp(walk.DENSE, first=mp.ROWS), (6,)),
}


def is_bias(block: Any) -> bool:
    return block.path[-1] == "bias_weight"


@pytest.mark.parametrize("name", sorted(walk.NETWORKS))
def test_a_bias_block_knows_its_constant_and_no_other_block_has_one(
    name: str,
) -> None:
    static, _ = walk.NETWORKS[name]().build(KEY)

    assert any(is_bias(block) for block in static.dense)
    for block in static.dense:
        assert block.src_constant == (1.0 if is_bias(block) else None)


def after_step(net: Any, static: Any, state: Any, batch: int | None) -> Any:
    lead = () if batch is None else (batch,)
    rng = np.random.default_rng(2)
    x_shape = static.input_shape or (len(static.input_ids),)
    t_shape = static.output_shape or (len(static.output_ids),)
    x = rng.normal(size=(*lead, *x_shape)).astype(np.float32)
    t = rng.normal(size=(*lead, *t_shape)).astype(np.float32)
    run = px.make_step(net, static, batch_size=batch)
    given = px.StepInputs(inputs=jnp.asarray(x), targets=jnp.asarray(t))
    return run(state, given).state


@pytest.mark.parametrize("batch", [None, 4])
@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_a_step_using_the_constant_is_the_step_reading_it(
    name: str, batch: int | None
) -> None:
    net = NETWORKS[name]()
    static, state = net.build(KEY)
    cleared = dataclasses.replace(
        static,
        dense=tuple(
            dataclasses.replace(block, src_constant=None) for block in static.dense
        ),
    )

    # A step donates the state it is given.
    def fresh() -> Any:
        return jax.tree.map(jnp.copy, state)

    got = after_step(net, static, fresh(), batch)
    want = after_step(net, cleared, fresh(), batch)

    biases = [k for k, block in enumerate(static.dense) if is_bias(block)]
    assert biases
    for k in biases:  # the biases learned
        moved = got.dense[k]["weight"] - state.dense[k]["weight"]
        assert np.abs(np.asarray(moved)).max() > 0
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-7)
