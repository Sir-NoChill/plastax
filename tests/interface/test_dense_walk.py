"""The forward pass of a network with no connection rows, a value for each run of units.

Plan `plans/20261202T200706Z-claims-worklist-checks-blockers.md` (workspace root), W2,
stages 1 and 2. A network whose every layer is hinted `DENSE` has its unit ids in a few
consecutive runs (`NetworkStatic.unit_runs`), and its batched forward pass may hold a
unit column as one array for each run (`build_dense_forward`) in place of one array
over every unit. The oracle is the walk over the whole column (`build_csr_forward`):
the two give the same columns. The same for the backward pass (`build_dense_backward`
against `build_csr_backward`), and for the forward pass, the loss and the backward pass
in one (`build_dense_passes`), which is what a batched step of such a network runs.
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
from plastax import dense
from plastax.layers import Conv, Dense
from plastax.phases import build_batched_phases
from plastax.phases._walk import build_csr_backward, build_csr_forward
from plastax.phases.dense._passes import (
    build_dense_backward,
    build_dense_forward,
    build_dense_passes,
)
from plastax.state import UnitRun, UnitRuns

from . import test_cnn as cnn
from . import test_cnn_sketch as sketch
from . import test_max_pool as mp

KEY = jax.random.key(0)
DENSE = px.Hint(format=px.Format.DENSE)
BATCH = 4


class Mlp(pxl.Module):
    """Two ReLU layers and a linear head, each with a bias."""

    def __init__(
        self, hint: px.Hint | None = DENSE, first: px.Hint | None = None
    ) -> None:
        self.hint, self.first = hint, first or hint

    def setup(self) -> None:
        self.h0 = Dense(7, hint=self.first, **cnn.RELU)
        self.h1 = Dense(5, hint=self.hint, **cnn.RELU)
        self.head = Dense(3, hint=self.hint)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        return self.head(self.h1(self.h0(x)))


class Strided(pxl.Module):
    """`test_cnn.Cnn` with every layer hinted `DENSE`."""

    def setup(self) -> None:
        self.conv1 = Conv(3, 3, stride=2, padding="same", hint=DENSE, **cnn.RELU)
        self.conv2 = Conv(4, 3, hint=DENSE, **cnn.RELU)
        self.head = Dense(2, hint=DENSE)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        return self.head(self.conv2(self.conv1(x)).flatten())


NETWORKS = {
    "mlp": lambda: mp.network(Mlp(), (6,)),
    "strided-cnn": lambda: mp.network(Strided(), cnn.SHAPE),
    "sketch-cnn": lambda: mp.network(sketch.Sketch(DENSE), sketch.SHAPE),
}


def batched_units(static: Any, state: Any) -> dict[str, Any]:
    """The unit columns a batched step hands its forward pass, on random inputs."""
    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.normal(size=(BATCH, len(static.input_ids))), jnp.float32)
    units = {
        name: jnp.broadcast_to(column, (BATCH, *column.shape))
        for name, column in state.units.items()
    }
    units["activation"] = dense.set_at(units["activation"], static.input_ids, x)
    return units


# --------------------------------------------------------------------------- #
# The runs
# --------------------------------------------------------------------------- #


def test_a_network_with_no_rows_has_its_units_in_runs() -> None:
    static, state = NETWORKS["mlp"]().build(KEY)
    runs = static.unit_runs

    assert runs is not None
    assert runs.bounds[0] == 0 and runs.bounds[-1] == static.num_units
    assert list(runs.bounds) == sorted(set(runs.bounds))
    levels = np.asarray(state.units["level"])
    for k, level in enumerate(runs.levels):
        assert (levels[runs.bounds[k] : runs.bounds[k + 1]] == level).all()
    # Every end of every block is one whole run.
    for block in static.dense:
        for end in (block.src, block.dst):
            assert isinstance(end, UnitRun)
            k = runs.of(end)
            size = int(np.prod(end.shape))
            assert (runs.bounds[k], runs.bounds[k + 1]) == (end.start, end.start + size)


def test_a_network_with_a_layer_on_rows_has_no_runs() -> None:
    static, _ = mp.network(Mlp(DENSE, first=mp.ROWS), (6,)).build(KEY)

    assert static.dense and static.unit_runs is None


def test_a_network_on_rows_has_no_runs() -> None:
    static, _ = mp.network(Mlp(mp.ROWS), (6,)).build(KEY)

    assert static.unit_runs is None


def test_an_end_that_is_not_a_run_is_refused_by_of() -> None:
    runs = UnitRuns(bounds=(0, 4, 9), levels=(0, 1))

    assert runs.of(UnitRun(4, (5,))) == 1
    with pytest.raises(ValueError, match="not one of the runs"):
        runs.of(UnitRun(4, (3,)))


# --------------------------------------------------------------------------- #
# A column as its runs
# --------------------------------------------------------------------------- #


def test_a_column_split_into_its_runs_joins_back() -> None:
    runs = UnitRuns(bounds=(0, 2, 5, 6), levels=(0, 1, 2))
    column = jnp.arange(12.0).reshape(2, 6)

    parts = dense.split(column, runs)

    assert [part.shape for part in parts] == [(2, 2), (2, 3), (2, 1)]
    np.testing.assert_array_equal(dense.join(parts), column)


def test_a_part_is_read_in_the_shape_of_its_end_and_added_to_alone() -> None:
    runs = UnitRuns(bounds=(0, 2, 6), levels=(0, 1))
    parts = dense.split(jnp.arange(6.0), runs)
    end = UnitRun(2, (2, 2))

    read = dense.read_part(parts, runs, end, (2, 2))
    added = dense.add_part(parts, runs, end, jnp.ones((2, 2)))

    np.testing.assert_array_equal(read, [[2.0, 3.0], [4.0, 5.0]])
    np.testing.assert_array_equal(dense.join(added), [0.0, 1.0, 3.0, 4.0, 5.0, 6.0])


# --------------------------------------------------------------------------- #
# The forward pass
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", list(NETWORKS))
def test_the_forward_pass_over_runs_is_the_pass_over_the_whole_column(
    name: str,
) -> None:
    net = NETWORKS[name]()
    static, state = net.build(KEY)
    units = batched_units(static, state)

    whole = build_csr_forward(net, static, engine="xla")(state, units)
    by_run = build_dense_forward(net, static)(state, units)

    assert set(by_run) == set(whole)
    for column in whole:
        np.testing.assert_allclose(
            by_run[column], whole[column], rtol=1e-6, atol=1e-6, err_msg=column
        )
    # The pass did something: the outputs are not what they started as.
    out = np.asarray(static.output_ids)
    assert not np.allclose(by_run["activation"][:, out], units["activation"][:, out])


def test_a_network_with_a_layer_on_rows_has_no_pass_over_runs() -> None:
    net = mp.network(Mlp(DENSE, first=mp.ROWS), (6,))
    static, _ = net.build(KEY)

    with pytest.raises(ValueError, match="has no runs"):
        build_dense_forward(net, static)


# --------------------------------------------------------------------------- #
# The backward pass, and the three in one
# --------------------------------------------------------------------------- #


def same(got: dict[str, Any], want: dict[str, Any]) -> None:
    assert set(got) == set(want)
    for column in want:
        np.testing.assert_allclose(
            got[column], want[column], rtol=1e-6, atol=1e-6, err_msg=column
        )


@pytest.mark.parametrize("name", list(NETWORKS))
def test_the_backward_pass_over_runs_is_the_pass_over_the_whole_column(
    name: str,
) -> None:
    net = NETWORKS[name]()
    static, state = net.build(KEY)
    units = build_csr_forward(net, static, engine="xla")(
        state, batched_units(static, state)
    )
    # A seed at every unit: a pass that read one off its run would show.
    seed = np.random.default_rng(2).normal(size=units["seed"].shape)
    units["seed"] = jnp.asarray(seed, jnp.float32)

    whole = build_csr_backward(net, static, engine="xla")(state, units)
    by_run = build_dense_backward(net, static)(state, units)

    same(by_run, whole)
    assert not np.allclose(by_run["grad"], units["grad"])


def in_turn(
    net: Any, static: Any, state: Any, units: dict[str, Any], targets: Any
) -> tuple[dict[str, Any], Any]:
    """The forward pass, each sample's loss and the backward pass, on whole columns."""
    loss = build_batched_phases(net, static).loss
    assert loss is not None

    def one(sample: dict[str, Any], t: Any) -> tuple[dict[str, Any], Any]:
        out, value = loss(
            dataclasses.replace(state, units=sample), px.StepInputs(inputs=t, targets=t)
        )
        return out.units, value

    whole = build_csr_forward(net, static, engine="xla")(state, units)
    whole, losses = jax.vmap(one)(whole, targets)
    return build_csr_backward(net, static, engine="xla")(state, whole), losses


@pytest.mark.parametrize("name", list(NETWORKS))
def test_the_three_passes_in_one_are_the_three_in_turn(name: str) -> None:
    net = NETWORKS[name]()
    static, state = net.build(KEY)
    units = batched_units(static, state)
    targets = jnp.asarray(
        np.random.default_rng(3).normal(size=(BATCH, len(static.output_ids))),
        jnp.float32,
    )
    inputs = px.StepInputs(inputs=units["activation"], targets=targets)
    whole, losses = in_turn(net, static, state, units, targets)
    by_run, losses_by_run = build_dense_passes(net, static)(state, units, inputs)

    same(by_run, whole)
    np.testing.assert_allclose(losses_by_run, losses, rtol=1e-6, atol=1e-6)
    assert float(np.abs(np.asarray(losses)).sum()) > 0.0


def test_a_batched_step_of_a_network_with_no_rows_runs_the_three_in_one() -> None:
    net = NETWORKS["mlp"]()
    static, _ = net.build(KEY)
    rows = mp.network(Mlp(mp.ROWS), (6,))

    assert build_batched_phases(net, static).dense_passes is not None
    assert build_batched_phases(rows, rows.build(KEY)[0]).dense_passes is None


def test_a_loss_whose_outputs_are_not_one_run_is_still_the_loss() -> None:
    """The first two of three outputs: part of a run, read and seeded by their ids."""
    net = NETWORKS["mlp"]()
    static, state = net.build(KEY)
    static = dataclasses.replace(static, output_ids=static.output_ids[:2])
    units = batched_units(static, state)
    targets = jnp.ones((BATCH, 2), jnp.float32)
    inputs = px.StepInputs(inputs=units["activation"], targets=targets)

    whole, losses = in_turn(net, static, state, units, targets)
    by_run, losses_by_run = build_dense_passes(net, static)(state, units, inputs)

    same(by_run, whole)
    np.testing.assert_allclose(losses_by_run, losses, rtol=1e-6, atol=1e-6)
