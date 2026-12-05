"""Pruning and growth inside a layer run as a tensor product, by a mask of its weights.

Plan `plans/20261205T181518Z-dense-masking.md` (workspace root), stages 1, 2 and 4.
The toy of `test_deepr_hybrid.py`: tanh, tanh, linear; on the middle layer the DeepR
step, the pruning of a weight that crossed zero and, where a test says so, regrowth at
random among the layer's own pairs. The middle layer hinted `px.Format.DENSE` has no
connection rows: it has an array `dead` of its weights' shape beside them, which pruning
sets, growth clears and every product reads through. A layer started with some pairs
left out (`where=`) starts with those dead.

That the layer is rows or a masked tensor product must change nothing: the same
connections are pruned and grown at the same steps, and the ones that live hold the same
weights. A pruned weight keeps the value it had until its place is grown again (M2 of
the plan).
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax import dense
from plastax.layers import BuildError, CreateConnections, CreateUnits, Dense, Units
from plastax.phases import build_batched_phases
from plastax.state import UnitRun

from . import test_layer_phases as toy
from .test_deepr_hybrid import RandomRegrow

KEY = jax.random.key(0)
DENSE = px.Hint(format=px.Format.DENSE)
STEPS = 30
MIDDLE = ("middle", "weight")


class DeepR(toy.DeepR):
    """The toy's DeepR step, declared as the product a dense layer totals."""

    product_of = (toy.GRAD, px.ACTIVATION)


def network(
    middle: px.Hint | None,
    around: px.Hint | None = None,
    grow: Any = None,
    **attributes: Any,
) -> type[px.Network[None]]:
    """The toy; `middle` is the DeepR layer's hint, `around` its neighbours'.

    `grow` is the DeepR layer's growth rule, or None for a layer that is only pruned.
    """
    growth = {} if grow is None else {"grow": px.policies.Grow(conn=grow)}

    class Toy(pxl.Module):
        def setup(self) -> None:
            tanh = {"forward": toy._tanh, "backward": toy._tanh_grad}
            self.first = Dense(
                4, bias=False, init=px.init.array(toy.W1), hint=around, **tanh
            )
            self.middle = Dense(
                3,
                bias=False,
                init=px.init.array(toy.W2),
                hint=middle,
                **tanh,
                update=px.policies.Update(conn=DeepR()),
                prune=px.policies.Prune(conn=toy.SignCrossed()),
                **growth,
            )
            self.head = Dense(2, bias=False, init=px.init.array(toy.W3), hint=around)

        def __call__(self, x: Units) -> Units:
            return self.head(self.middle(self.first(x)))

    fields: dict[str, Any] = {
        "forward": px.policies.Forward(conn=toy.LinearForward(), unit=toy.Summed()),
        "backward": toy.BACKWARD,
        "loss": toy.SquaredError(),
        "optimizer": px.optim.sgd(toy.LR, toy.GRAD),
        "extra_unit_fields": (toy.GRAD, toy.SEED, toy.SEEN),
        "extra_conn_fields": (toy.SLOT, toy.CROSSED),
        **attributes,
    }
    return toy.network(Toy(), **fields)


class Trained:
    """The toy trained for `STEPS` steps; the middle layer after each, as matrices.

    Each matrix is destinations by sources, whether the layer is rows or a tensor
    product, so the two are compared entry by entry.
    """

    def __init__(self, net: type[px.Network[None]], batch: int | None = None) -> None:
        static, state = net.build(KEY)
        self.net, self.static = net, static
        # Where each layer on rows is, read before a step frees a slot: its first
        # destination, its first source and its shape.
        self.frames: dict[str, tuple[int, int, tuple[int, int]]] = {}
        if static.layout is not None:
            paths = net.policy_table().conn_paths
            for path, runs in zip(paths, static.layout.conn_runs, strict=True):
                if len(runs) != 1 or path[-1] != "weight":
                    continue
                bucket, cut = (
                    state.conns[runs[0].bucket],
                    slice(runs[0].start, runs[0].stop),
                )
                src, dst = (
                    np.asarray(bucket["from_id"])[cut],
                    np.asarray(bucket["to_id"])[cut],
                )
                self.frames[path[0]] = (
                    int(dst.min()),
                    int(src.min()),
                    (int(np.ptp(dst)) + 1, int(np.ptp(src)) + 1),
                )
        step = self.step = px.make_step(net, static, batch_size=batch)
        x = toy.X if batch is None else jnp.stack([toy.X] * batch)
        y = toy.TARGET if batch is None else jnp.stack([toy.TARGET] * batch)
        self.losses: list[float] = []
        self.grown: list[int] = []
        self.middle: list[dict[str, np.ndarray]] = []
        for _ in range(STEPS):
            result = step(state, px.StepInputs(inputs=x, targets=y))
            state = result.state
            self.losses.append(float(np.mean(result.loss)))
            self.grown.append(int(state.grown))
            self.middle.append(self.matrices(state))
        self.state = state

    def matrices(self, state: Any) -> dict[str, np.ndarray]:
        paths = [block.path for block in self.static.dense]
        if MIDDLE in paths:
            arrays = state.dense[paths.index(MIDDLE)]
            return {name: np.asarray(array) for name, array in arrays.items()}
        return {
            name: self.rows_of(state, "middle", name)
            for name in ("weight", "dead", "crossed")
        }

    def rows_of(self, state: Any, layer: str, column: str = "weight") -> np.ndarray:
        """A column of a layer on rows, as a matrix of destinations by sources."""
        assert self.static.layout is not None
        paths = self.net.policy_table().conn_paths
        (run,) = self.static.layout.conn_runs[paths.index((layer, "weight"))]
        bucket = state.conns[run.bucket]
        cut = slice(run.start, run.stop)
        src = np.asarray(bucket["from_id"])[cut]
        dst = np.asarray(bucket["to_id"])[cut]
        values = np.asarray(bucket[column])[cut]
        first_dst, first_src, shape = self.frames[layer]
        # A pair whose slot was taken by another pair has no row: it is dead.
        matrix = np.full(shape, column == "dead", values.dtype)
        # A pair pruned in one slot and grown again in another has two rows: the
        # live one is written last.
        order = np.argsort(~np.asarray(bucket["dead"])[cut], kind="stable")
        matrix[(dst - first_dst)[order], (src - first_src)[order]] = values[order]
        return matrix


@pytest.fixture(scope="module")
def rows() -> Trained:
    return Trained(network(None))


@pytest.fixture(scope="module")
def masked() -> Trained:
    return Trained(network(DENSE))


def test_a_pruned_dense_layer_has_a_mask_and_no_rows() -> None:
    static, state = network(DENSE).build(KEY)
    (block,) = static.dense
    (arrays,) = state.dense

    assert block.path == MIDDLE and block.masked
    assert set(arrays) == {"weight", "dead", "crossed"}
    assert arrays["dead"].shape == toy.W2.shape and arrays["dead"].dtype == np.bool_
    assert not np.asarray(arrays["dead"]).any()


def test_a_dense_layer_with_no_pruning_has_no_mask() -> None:
    static, state = network(None, around=DENSE).build(KEY)

    assert [block.path[0] for block in static.dense] == ["first", "head"]
    assert not any(block.masked for block in static.dense)
    assert all(set(arrays) == {"weight"} for arrays in state.dense)


def test_the_layer_only_loses_connections(masked: Trained) -> None:
    live = [int((~step["dead"]).sum()) for step in masked.middle]

    assert live == sorted(live, reverse=True)
    assert live[0] <= 12 and live[-1] < 12


@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize("around", [None, DENSE], ids=["beside_rows", "all_dense"])
def test_it_is_pruned_and_trained_as_the_same_layer_on_rows(
    batch: int | None, around: px.Hint | None, request: pytest.FixtureRequest
) -> None:
    if batch is None and around is None:
        on_rows, as_dense = (request.getfixturevalue(n) for n in ("rows", "masked"))
    else:
        on_rows = Trained(network(None), batch)
        as_dense = Trained(network(DENSE, around), batch)

    np.testing.assert_allclose(as_dense.losses, on_rows.losses, rtol=1e-4, atol=1e-6)
    for mine, theirs in zip(as_dense.middle, on_rows.middle, strict=True):
        np.testing.assert_array_equal(mine["dead"], theirs["dead"])
        live = ~mine["dead"]
        np.testing.assert_array_equal(mine["crossed"][live], theirs["crossed"][live])
        np.testing.assert_allclose(
            mine["weight"][live], theirs["weight"][live], rtol=1e-4, atol=1e-6
        )


def test_a_pruned_weight_holds_its_value_and_is_not_stepped(masked: Trained) -> None:
    held = 0
    for before, after in zip(masked.middle, masked.middle[1:], strict=False):
        dead = before["dead"]
        np.testing.assert_array_equal(after["weight"][dead], before["weight"][dead])
        np.testing.assert_array_equal(after["crossed"][dead], before["crossed"][dead])
        held += int((before["weight"][dead] != 0.0).sum())

    assert held > 0  # the value is kept, not zeroed


def test_the_forward_pass_is_that_of_the_masked_matrices() -> None:
    masked = Trained(network(DENSE))  # its own: the step below consumes the state
    state = masked.state
    w1, w3 = masked.rows_of(state, "first"), masked.rows_of(state, "head")
    middle = masked.matrices(state)
    assert middle["dead"].any()
    w2 = np.where(middle["dead"], 0.0, middle["weight"])

    result = masked.step(state, px.StepInputs(inputs=toy.X, targets=toy.TARGET))

    expected = w3 @ np.tanh(w2 @ np.tanh(w1 @ np.asarray(toy.X)))
    outputs = np.asarray(result.state.units["activation"])[
        np.asarray(masked.static.output_ids)
    ]
    np.testing.assert_allclose(outputs, expected, rtol=1e-4, atol=1e-5)


def test_a_network_of_dense_layers_with_a_masked_one_is_run_by_runs_of_units() -> None:
    net = network(DENSE, around=DENSE)
    static, _ = net.build(KEY)

    assert static.unit_runs is not None
    assert [block.masked for block in static.dense] == [False, True, False]
    assert build_batched_phases(net, static).dense_passes is not None


def test_a_dense_layer_is_masked_by_the_pruning_it_inherits() -> None:
    # N1 of the plan: pruning is inherited from the network, and a dense layer that
    # is not told otherwise is pruned by it, as the same layer on rows is.
    class Chain(pxl.Module):
        def setup(self) -> None:
            self.only = Dense(3, bias=False, hint=DENSE)

        def __call__(self, x: Units) -> Units:
            return self.only(x)

    net = toy.network(
        Chain(),
        forward=px.policies.Forward(conn=toy.LinearForward(), unit=toy.Summed()),
        prune=px.policies.Prune(conn=toy.SignCrossed()),
        extra_conn_fields=(toy.SLOT, toy.CROSSED),
    )
    static, state = net.build(KEY)

    assert static.dense[0].masked
    assert "dead" in state.dense[0]


# --------------------------------------------------------------------------- #
# Growth (stage 2)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def rewired() -> Trained:
    return Trained(network(DENSE, grow=RandomRegrow()))


def test_a_pair_of_units_has_one_place_in_a_dense_layer() -> None:
    static, _ = network(DENSE, grow=RandomRegrow()).build(KEY)
    (block,) = static.dense
    assert isinstance(block.src, UnitRun) and isinstance(block.dst, UnitRun)
    n_out, n_in = toy.W2.shape
    src = jnp.asarray([block.src.start, block.src.start + 3, block.src.start + 1])
    dst = jnp.asarray([block.dst.start, block.dst.start + 2, block.dst.start + 1])

    place, joined = dense.place_of(block, src, dst)

    # The weights are destinations by sources, in row-major order.
    np.testing.assert_array_equal(place, [0, 2 * n_in + 3, 1 * n_in + 1])
    assert np.asarray(joined).all()


def test_the_layer_rewires_and_never_holds_more_than_it_started_with(
    rewired: Trained,
) -> None:
    live = [int((~step["dead"]).sum()) for step in rewired.middle]
    regrown = sum(
        int((before["dead"] & ~after["dead"]).sum())
        for before, after in zip(rewired.middle, rewired.middle[1:], strict=False)
    )

    assert regrown > 0
    assert max(live) <= 12 and min(live) < 12


def test_a_regrown_weight_starts_as_its_rule_says_and_is_then_trained(
    rewired: Trained,
) -> None:
    trained = 0
    for before, after, later in zip(
        rewired.middle, rewired.middle[1:], rewired.middle[2:], strict=False
    ):
        regrown = before["dead"] & ~after["dead"]
        # `init` writes a weight of 0, and every other field starts at its default:
        # the value the weight held while it was dead is gone.
        np.testing.assert_array_equal(after["weight"][regrown], 0.0)
        assert not after["crossed"][regrown].any()
        trained += int((later["weight"][regrown & ~later["dead"]] != 0.0).sum())

    assert trained > 0


@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize("around", [None, DENSE], ids=["beside_rows", "all_dense"])
def test_it_rewires_as_the_same_layer_on_rows(
    batch: int | None, around: px.Hint | None
) -> None:
    on_rows = Trained(network(None, grow=RandomRegrow()), batch)
    as_dense = Trained(network(DENSE, around, grow=RandomRegrow()), batch)

    np.testing.assert_allclose(as_dense.losses, on_rows.losses, rtol=1e-4, atol=1e-6)
    # What a dense layer grows is counted as what a layer on rows grows is.
    assert as_dense.grown == on_rows.grown and sum(as_dense.grown) > 0
    for mine, theirs in zip(as_dense.middle, on_rows.middle, strict=True):
        np.testing.assert_array_equal(mine["dead"], theirs["dead"])
        live = ~mine["dead"]
        np.testing.assert_array_equal(mine["crossed"][live], theirs["crossed"][live])
        np.testing.assert_allclose(
            mine["weight"][live], theirs["weight"][live], rtol=1e-4, atol=1e-6
        )


def test_a_rule_that_does_not_dedupe_still_gives_one_connection_for_a_pair() -> None:
    # M4 of the plan: a pair has one place, and only a dead place is grown.
    class Careless(RandomRegrow):
        dedupe_live = False
        dedupe_step = False

    careless = Trained(network(DENSE, grow=Careless()))
    careful = Trained(network(DENSE, grow=RandomRegrow()))

    for mine, theirs in zip(careless.middle, careful.middle, strict=True):
        np.testing.assert_array_equal(mine["dead"], theirs["dead"])


def test_a_network_of_dense_layers_that_rewires_is_run_by_runs_of_units() -> None:
    net = network(DENSE, around=DENSE, grow=RandomRegrow())
    static, _ = net.build(KEY)

    assert static.unit_runs is not None
    assert build_batched_phases(net, static).dense_passes is not None


def test_a_dense_layer_that_only_grows_is_masked_too() -> None:
    class Chain(pxl.Module):
        def setup(self) -> None:
            self.first = Dense(4, bias=False)
            self.only = Dense(
                3, bias=False, hint=DENSE, grow=px.policies.Grow(conn=RandomRegrow())
            )

        def __call__(self, x: Units) -> Units:
            return self.only(self.first(x))

    net = toy.network(
        Chain(),
        forward=px.policies.Forward(conn=toy.LinearForward(), unit=toy.Summed()),
    )
    static, state = net.build(KEY)

    assert static.dense[0].masked and "dead" in state.dense[0]


class ScoreAll(px.policies.ScoreAddConnPolicy):
    max_new_per_step = 2
    on_overflow = "drop"

    def score(self, u: Any, src: Any, dst: Any, g: Any) -> Any:
        return jnp.float32(1.0)

    def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))


def test_a_rule_that_scores_is_refused_on_a_dense_layer_for_now() -> None:
    with pytest.raises(BuildError, match=r"middle\.weight is hinted .*scores"):
        network(DENSE, grow=ScoreAll()).build(KEY)


# --------------------------------------------------------------------------- #
# A sparse start (stage 4)
# --------------------------------------------------------------------------- #
# Destinations by sources. Every destination starts with a source, as a layer that
# grows must.
START = np.array(
    [[True, False, True, False], [False, True, True, False], [True, False, False, True]]
)


def sparse(
    middle: px.Hint | None, around: px.Hint | None = None, rewires: bool = True
) -> type[px.Network[None]]:
    """The toy with its middle layer started on the pairs of `START` alone."""
    policies: dict[str, Any] = {}
    if rewires:
        policies = {
            "update": DeepR(),
            "prune": toy.SignCrossed(),
            "grow": RandomRegrow(),
        }

    class Middle(pxl.Module):
        def setup(self) -> None:
            self.units = CreateUnits(forward=toy.TanhSum(), backward=toy.TanhGrad())
            self.weight = CreateConnections(
                init=px.init.array(toy.W2), hint=middle, **policies
            )

        def __call__(self, x: Units) -> Units:
            y = self.units(shape=(3,))
            self.weight(x[None, :], y[:, None], where=START)
            return y

    class Toy(pxl.Module):
        def setup(self) -> None:
            tanh = {"forward": toy._tanh, "backward": toy._tanh_grad}
            self.first = Dense(
                4, bias=False, init=px.init.array(toy.W1), hint=around, **tanh
            )
            self.middle = Middle()
            self.head = Dense(2, bias=False, init=px.init.array(toy.W3), hint=around)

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


def test_a_dense_layer_started_sparse_starts_with_the_rest_dead() -> None:
    static, state = sparse(DENSE).build(KEY)
    (block,) = static.dense
    (arrays,) = state.dense

    assert block.masked and block.capacity == int(START.sum())
    np.testing.assert_array_equal(arrays["dead"], ~START)
    # A pair that is there has the weight rows would give it; one that is not, 0.
    np.testing.assert_array_equal(arrays["weight"], np.where(START, toy.W2, 0.0))


def test_a_dense_layer_started_full_has_no_count_to_keep() -> None:
    static, _ = network(DENSE, grow=RandomRegrow()).build(KEY)

    assert static.dense[0].capacity is None


def test_a_sparse_start_with_no_pruning_is_the_masked_matrix() -> None:
    net = sparse(DENSE, rewires=False)
    static, state = net.build(KEY)
    assert static.dense[0].masked  # the pairs left out are dead, and stay so

    result = px.make_step(net, static)(
        state, px.StepInputs(inputs=toy.X, targets=toy.TARGET)
    )

    w2 = np.where(START, toy.W2, 0.0)
    expected = toy.W3 @ np.tanh(w2 @ np.tanh(toy.W1 @ np.asarray(toy.X)))
    outputs = np.asarray(result.state.units["activation"])[
        np.asarray(static.output_ids)
    ]
    np.testing.assert_allclose(outputs, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("batch", [None, 2])
@pytest.mark.parametrize("around", [None, DENSE], ids=["beside_rows", "all_dense"])
def test_started_sparse_it_rewires_as_the_same_layer_on_rows(
    batch: int | None, around: px.Hint | None
) -> None:
    on_rows = Trained(sparse(None), batch)
    as_dense = Trained(sparse(DENSE, around), batch)

    np.testing.assert_allclose(as_dense.losses, on_rows.losses, rtol=1e-4, atol=1e-6)
    assert as_dense.grown == on_rows.grown and sum(as_dense.grown) > 0
    new_pairs = 0
    for mine, theirs in zip(as_dense.middle, on_rows.middle, strict=True):
        np.testing.assert_array_equal(mine["dead"], theirs["dead"])
        live = ~mine["dead"]
        # The layer never holds more than it started with: `Capacity.INITIAL`.
        assert live.sum() <= START.sum()
        new_pairs += int((live & ~START).sum())
        np.testing.assert_array_equal(mine["crossed"][live], theirs["crossed"][live])
        np.testing.assert_allclose(
            mine["weight"][live], theirs["weight"][live], rtol=1e-4, atol=1e-6
        )

    assert new_pairs > 0  # it grew pairs it did not start with


def test_a_dense_layer_that_shares_its_weights_cannot_leave_pairs_out() -> None:
    class Shared(pxl.Module):
        def setup(self) -> None:
            self.units = CreateUnits()
            self.weight = CreateConnections(hint=DENSE)

        def __call__(self, x: Units) -> Units:
            y = self.units(shape=(3,))
            self.weight(x[None, :], y[:, None], where=START, weight_shape=(1, 4))
            return y

    net = toy.network(
        Shared(),
        input_shape=(4,),
        forward=px.policies.Forward(conn=toy.LinearForward(), unit=toy.Summed()),
    )
    with pytest.raises(BuildError, match="shares its weights.*cannot leave pairs out"):
        net.build(KEY)
