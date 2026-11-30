"""`px.LayerView`: a layer's population, as its growth rule sees it.

Design document section 2.7; plan `plans/20261126T202354Z-layer-growth.md` (workspace
root), L4 and stage 1. The view is static and holds two populations, each a run of
consecutive unit ids or the ids themselves.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import plastax as px
from plastax.state import UnitRun
from plastax.views import LayerView

RUNS = LayerView(UnitRun(4, (2, 3)), UnitRun(10, (5,)))
IDS = LayerView((9, 2, 7), (30, 11))


def rng(j: int) -> px.rng.Rng:
    return px.rng.Rng.for_site(0, jnp.int32(0), 1, jnp.uint32(0), jnp.int32(j))


def test_it_is_exported() -> None:
    assert px.LayerView is LayerView


def test_the_counts_are_python_ints() -> None:
    assert (RUNS.num_sources, RUNS.num_destinations) == (6, 5)
    assert (IDS.num_sources, IDS.num_destinations) == (3, 2)
    assert type(RUNS.num_sources) is int and type(IDS.num_destinations) is int


def test_a_run_is_counted_from_its_first_id() -> None:
    assert [int(RUNS.source(jnp.int32(k))) for k in range(6)] == [4, 5, 6, 7, 8, 9]
    assert [int(RUNS.destination(jnp.int32(k))) for k in range(5)] == [
        10,
        11,
        12,
        13,
        14,
    ]


def test_ids_are_counted_in_ascending_order() -> None:
    assert [int(IDS.source(jnp.int32(k))) for k in range(3)] == [2, 7, 9]
    assert [int(IDS.destination(jnp.int32(k))) for k in range(2)] == [11, 30]


def test_a_unit_is_an_int32_scalar() -> None:
    for view in (RUNS, IDS):
        unit = view.source(jnp.int32(1))
        assert unit.dtype == jnp.int32 and unit.shape == ()


def test_a_random_end_is_the_drawn_position() -> None:
    for view in (RUNS, IDS):
        for j in range(8):
            k = rng(j).uniform_int(view.num_sources).astype(jnp.int32)
            assert int(view.random_source(rng(j))) == int(view.source(k))
            k = rng(j).uniform_int(view.num_destinations).astype(jnp.int32)
            assert int(view.random_destination(rng(j))) == int(view.destination(k))


def test_random_ends_stay_in_the_population_and_reach_all_of_it() -> None:
    def draw(j: jax.Array) -> tuple[jax.Array, jax.Array]:
        stream = px.rng.Rng.for_site(0, jnp.int32(3), 1, jnp.uint32(5), j)
        return IDS.random_source(stream), IDS.random_destination(stream)

    src, dst = jax.vmap(draw)(jnp.arange(256, dtype=jnp.int32))
    assert set(np.asarray(src).tolist()) == {2, 7, 9}
    assert set(np.asarray(dst).tolist()) == {11, 30}


def test_a_view_is_closed_over_by_a_compiled_function() -> None:
    picked = jax.jit(lambda k: (RUNS.source(k), IDS.destination(k)))(jnp.int32(1))
    assert [int(p) for p in picked] == [5, 30]
