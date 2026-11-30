"""A DeepR layer that rewires itself, between two layers run as tensor products.

Plan `plans/20261126T202354Z-layer-growth.md` (workspace root), stage 4 and L12. The toy
of `test_layer_phases.py` with its connection growth: tanh, tanh, linear; SGD on the
first layer and the head; on the middle layer the DeepR step, pruning of a weight that
crossed zero, and regrowth at random among the layer's own pairs. The layer starts
with every pair and keeps at most that many (`Capacity.INITIAL`).

Which pairs are drawn is the random stream's, so the growth is checked by what it
conserves and not against numpy step by step. That the two neighbours are stored as
rows or run as tensor products (`px.Format.DENSE`) must change nothing.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import Dense, Units

from . import test_layer_phases as toy

KEY = jax.random.key(0)
DENSE = px.Hint(format=px.Format.DENSE)
STEPS = 30


class RandomRegrow:
    """DeepR's regrowth: random pairs of the layer it does not have, at zero."""

    proposer = "per_layer"
    proposals_per_proposer = 8
    on_overflow = "drop"
    dedupe_live = True
    dedupe_step = True

    def propose(self, u: Any, layer: px.LayerView, j: Any, g: Any, rng: Any) -> Any:
        return px.policies.Proposal(
            layer.random_source(rng), layer.random_destination(rng), rng.uniform()
        )

    def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))


def network(hint: px.Hint | None, grows: bool = True) -> type[px.Network[None]]:
    """The toy; `hint` is given to the two layers beside the DeepR layer."""

    class Toy(pxl.Module):
        def setup(self) -> None:
            tanh = {"forward": toy._tanh, "backward": toy._tanh_grad}
            growth = {"grow": px.policies.Grow(conn=RandomRegrow())} if grows else {}
            self.first = Dense(
                4, bias=False, init=px.init.array(toy.W1), hint=hint, **tanh
            )
            self.middle = Dense(
                3,
                bias=False,
                init=px.init.array(toy.W2),
                **tanh,
                update=px.policies.Update(conn=toy.DeepR()),
                prune=px.policies.Prune(conn=toy.SignCrossed()),
                **growth,
            )
            self.head = Dense(2, bias=False, init=px.init.array(toy.W3), hint=hint)

        def __call__(self, x: Units) -> Units:
            return self.head(self.middle(self.first(x)))

    return toy.network(
        Toy(),
        forward=px.policies.Forward(conn=toy.LinearForward(), unit=toy.Summed()),
        backward=toy.BACKWARD,
        loss=toy.SquaredError(),
        optimizer=px.optim.sgd(toy.LR, toy.GRAD),
        extra_unit_fields=(toy.GRAD, toy.SEED, toy.SEEN),
        extra_conn_fields=(toy.SLOT, toy.CROSSED),
    )


class Trained:
    """The toy trained for `STEPS` steps, with what each step left."""

    def __init__(self, net: type[px.Network[None]], batch: int | None = None) -> None:
        static, state = net.build(KEY)
        assert static.layout is not None
        self.static = static
        paths = net.policy_table().conn_paths
        (self.run,) = static.layout.conn_runs[paths.index(("middle", "weight"))]
        step = px.make_step(net, static, batch_size=batch)
        x = toy.X if batch is None else jnp.stack([toy.X] * batch)
        y = toy.TARGET if batch is None else jnp.stack([toy.TARGET] * batch)
        self.losses: list[float] = []
        self.grown: list[int] = []
        self.middle: list[dict[str, np.ndarray]] = []
        for _ in range(STEPS):
            result = step(state, px.StepInputs(inputs=x, targets=y))
            state = result.state
            assert not bool(state.overflow) and not bool(state.needs_resort)
            self.losses.append(float(np.mean(result.loss)))
            self.grown.append(int(state.grown))
            self.middle.append(self.columns(state))
        self.state = state

    def columns(self, state: Any) -> dict[str, np.ndarray]:
        bucket = state.conns[self.run.bucket]
        cut = slice(self.run.start, self.run.stop)
        return {name: np.asarray(column)[cut] for name, column in bucket.items()}


@pytest.fixture(scope="module")
def rows() -> Trained:
    return Trained(network(None))


@pytest.fixture(scope="module")
def hybrid() -> Trained:
    return Trained(network(DENSE))


def test_the_neighbours_are_tensor_products_and_the_deepr_layer_is_rows(
    hybrid: Trained, rows: Trained
) -> None:
    assert [block.path[0] for block in hybrid.static.dense] == ["first", "head"]
    assert rows.static.dense == ()
    # Twelve slots for the twelve pairs the layer starts with, and no more.
    assert hybrid.run.stop - hybrid.run.start == 12


def test_the_layer_rewires_and_never_holds_more_than_it_started_with(
    hybrid: Trained,
) -> None:
    live = [int((~step["dead"]).sum()) for step in hybrid.middle]

    assert sum(hybrid.grown) > 12  # more was regrown than the layer holds
    assert max(live) <= 12 and min(live) < 12  # some steps prune more than regrows
    for step in hybrid.middle:
        kept = ~step["dead"]
        pairs = list(zip(step["from_id"][kept], step["to_id"][kept], strict=True))
        # Every connection joins one of the layer's sources (units 5 to 8) to one
        # of its destinations (9 to 11), and no pair is there twice.
        assert all(5 <= s <= 8 and 9 <= d <= 11 for s, d in pairs)
        assert len(set(pairs)) == len(pairs)


def test_a_regrown_connection_starts_at_zero_and_is_then_trained(
    hybrid: Trained,
) -> None:
    trained = 0
    for before, after, later in zip(
        hybrid.middle, hybrid.middle[1:], hybrid.middle[2:], strict=False
    ):
        regrown = before["dead"] & ~after["dead"]
        np.testing.assert_array_equal(after["weight"][regrown], 0.0)
        assert not after["crossed"][regrown].any()
        trained += int((later["weight"][regrown & ~later["dead"]] != 0.0).sum())

    assert trained > 0


def test_the_network_learns_while_the_layer_rewires(hybrid: Trained) -> None:
    assert hybrid.losses[-1] < 0.5 * hybrid.losses[0]


def test_without_its_growth_the_layer_only_loses_connections() -> None:
    pruned = Trained(network(DENSE, grows=False))
    live = [int((~step["dead"]).sum()) for step in pruned.middle]

    assert pruned.grown == [0] * STEPS
    assert live == sorted(live, reverse=True) and live[-1] < 12


@pytest.mark.parametrize("batch", [None, 2])
def test_dense_neighbours_train_as_the_same_neighbours_on_rows(
    batch: int | None, request: pytest.FixtureRequest
) -> None:
    if batch is None:
        on_rows, as_dense = (request.getfixturevalue(n) for n in ("rows", "hybrid"))
    else:
        on_rows, as_dense = (
            Trained(network(None), batch),
            Trained(network(DENSE), batch),
        )

    np.testing.assert_allclose(as_dense.losses, on_rows.losses, rtol=1e-4, atol=1e-6)
    assert as_dense.grown == on_rows.grown
    for mine, theirs in zip(as_dense.middle, on_rows.middle, strict=True):
        for name in ("from_id", "to_id", "dead", "crossed"):
            np.testing.assert_array_equal(mine[name], theirs[name])
        np.testing.assert_allclose(
            mine["weight"], theirs["weight"], rtol=1e-4, atol=1e-6
        )
