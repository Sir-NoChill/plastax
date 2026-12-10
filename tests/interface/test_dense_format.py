"""The dense format: a layer run as one tensor product, with no connection rows.

Design document sections 3.10 and 4; plan `plans/20261126T193513Z-dense-format.md`
(workspace root), stages 3 to 5: the forward and backward passes and the update, one
sample or a batch. The oracle is the same network with the hint left out, which
stores the layer as connection rows.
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
from plastax import dense
from plastax.layers import BuildError, CreateConnections, CreateUnits, Dense
from plastax.state import DenseBlock, UnitRun, live_conn_count

DENSE = px.Hint(format=px.Format.DENSE)
KEY = jax.random.key(0)
RNG = np.random.default_rng(0)


class Linear:
    """Units that sum their weighted inputs, and say so."""

    combine = px.monoid.sum_
    linear_input = px.ACTIVATION

    def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, jnp.tanh(acc)))


class Undeclared(Linear):
    """The same `map`, which the engine cannot see into."""

    linear_input = None


class Largest(Linear):
    combine = px.monoid.max_


def network(
    call: Callable[[Any, pxl.Units], pxl.Units],
    shape: tuple[int, ...],
    layers: dict[str, Any],
    **fields: Any,
) -> type[px.Network[None]]:
    """A network whose topology has `layers` and is `call(module, x)`."""

    class Topology(pxl.Module):
        def setup(self) -> None:
            for name, layer in layers.items():
                setattr(self, name, layer)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return call(self, x)

    attributes = {
        "topology": Topology(),
        "input_shape": shape,
        "forward": Linear(),
        **fields,
    }
    return type("Net", (px.Network,), attributes)


def chain(shape: tuple[int, ...], *layers: Dense, **fields: Any) -> Any:
    """`layers` one after another, named `fc0`, `fc1`, and so on."""

    def call(module: Any, x: pxl.Units) -> pxl.Units:
        for k in range(len(layers)):
            x = getattr(module, f"fc{k}")(x)
        return x

    named = {f"fc{k}": layer for k, layer in enumerate(layers)}
    return network(call, shape, named, **fields)


def outputs(net: Any, x: np.ndarray) -> np.ndarray:
    static, state = net.build(KEY)
    step = px.make_step(net, static, outputs=True)
    return np.asarray(
        step(state, px.StepInputs(inputs=jnp.asarray(x), targets=None)).outputs
    )


def sample(shape: tuple[int, ...]) -> np.ndarray:
    return RNG.normal(size=shape).astype(np.float32)


# --------------------------------------------------------------------------- #
# The forward pass equals the same layer on rows
# --------------------------------------------------------------------------- #
@pytest.mark.serial
@pytest.mark.parametrize("shape", [(4,), (3, 4), (2, 3, 4)])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_dense_layers_compute_what_the_same_layers_on_rows_do(
    shape: tuple[int, ...], shared: bool, bias: bool
) -> None:
    def net(hint: px.Hint | None) -> Any:
        ones = px.init.ones()
        first = Dense(5, shared=shared, bias=bias, bias_init=ones, hint=hint)
        return chain(shape, first, Dense(2, shared=shared, bias=bias, hint=hint))

    x = sample(shape)

    np.testing.assert_allclose(outputs(net(DENSE), x), outputs(net(None), x), 1e-5)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_a_dense_layer_among_layers_on_rows(which: int) -> None:
    def net(hint: px.Hint | None) -> Any:
        hints = [hint if k == which else None for k in range(3)]
        return chain((3, 4), *(Dense(5, hint=h) for h in hints))

    x = sample((3, 4))

    # An output near zero differs by a few 1e-8 with the summation order.
    np.testing.assert_allclose(
        outputs(net(DENSE), x), outputs(net(None), x), rtol=1e-5, atol=1e-6
    )


@pytest.mark.serial
def test_a_unit_fed_by_a_dense_block_and_by_rows_gets_both() -> None:
    def call(module: Any, x: pxl.Units) -> pxl.Units:
        h = module.hidden(x)
        y = module.units(shape=(3,))
        module.wide(h[None, :], y[:, None])
        module.skip(h[:3], y)
        return y

    def net(hint: px.Hint | None) -> Any:
        layers = {
            "hidden": Dense(4),
            "units": CreateUnits(),
            "wide": CreateConnections(hint=hint),
            "skip": CreateConnections(),
        }
        return network(call, (4,), layers)

    x = sample((4,))

    np.testing.assert_allclose(outputs(net(DENSE), x), outputs(net(None), x), 1e-5)


@pytest.mark.serial
def test_a_handle_that_is_not_a_run_of_units_is_read_by_its_ids() -> None:
    def call(module: Any, x: pxl.Units) -> pxl.Units:
        y = module.units(shape=(3,))
        module.weight(x[::-1][None, :], y[::-1][:, None])
        return y

    def net(hint: px.Hint | None) -> Any:
        layers = {"units": CreateUnits(), "weight": CreateConnections(hint=hint)}
        return network(call, (4,), layers)

    x = sample((4,))
    static, _ = net(DENSE).build(KEY)

    assert not isinstance(static.dense[0].src, UnitRun)
    assert not isinstance(static.dense[0].dst, UnitRun)
    np.testing.assert_allclose(outputs(net(DENSE), x), outputs(net(None), x), 1e-5)


# --------------------------------------------------------------------------- #
# The product
# --------------------------------------------------------------------------- #
def block(
    src: tuple[int, ...], dst: tuple[int, ...], weight: tuple[int, ...] | None = None
) -> DenseBlock:
    shape = np.broadcast_shapes(src, dst)
    return DenseBlock(
        path=("fc",),
        shape=shape,
        src=UnitRun(0, src),
        src_shape=src,
        dst=UnitRun(100, dst),
        dst_shape=dst,
        weight_shape=shape if weight is None else weight,
        level=0,
    )


PRODUCTS = {
    "one position": (block((1, 4), (3, 1)), "b,ab->a"),
    "positions": (block((2, 1, 4), (2, 3, 1)), "ac,abc->ab"),
    "shared over positions": (block((2, 1, 4), (2, 3, 1), (3, 4)), "ac,bc->ab"),
    "a bias": (block((), (2, 3)), ",ab->ab"),
    "a bias shared over positions": (block((), (2, 3), (3,)), ",b->b"),
    "one to one": (block((2, 3), (2, 3)), "ab,ab->ab"),
    "one weight for each position": (block((2, 1, 4), (2, 3, 1), (2, 1, 1)), "ac,a->a"),
}


@pytest.mark.serial
@pytest.mark.parametrize("name", PRODUCTS)
def test_the_product_is_the_sum_over_what_the_destinations_do_not_vary_along(
    name: str,
) -> None:
    b, subscripts = PRODUCTS[name]
    w, x = sample(b.weight_shape), sample(b.src_shape)

    # Written out: every connection's term, summed over the axes the destinations lack.
    terms = np.broadcast_to(w, b.shape) * np.broadcast_to(x, b.shape)
    padded = (1,) * (len(b.shape) - len(b.dst_shape)) + b.dst_shape
    summed = tuple(k for k, n in enumerate(padded) if n == 1)
    expected = terms.sum(axis=summed, keepdims=True).reshape(b.dst_shape)

    assert dense.subscripts_of(b) == subscripts
    got = dense.product(b, jnp.asarray(w), jnp.asarray(x))
    np.testing.assert_allclose(got, expected, rtol=1e-5)


# --------------------------------------------------------------------------- #
# What is built
# --------------------------------------------------------------------------- #
def test_a_dense_layer_has_one_array_of_weights_and_no_rows() -> None:
    w = sample((3, 5, 4))
    net = chain((3, 4), Dense(5, bias=False, init=px.init.array(w), hint=DENSE))

    static, state = net.build(KEY)

    (described,) = static.dense
    assert described.path == ("fc0", "weight")
    assert described.shape == described.weight_shape == (3, 5, 4)
    assert described.src == UnitRun(0, (3, 1, 4))
    assert isinstance(described.dst, UnitRun)
    assert described.dst.shape == (3, 5, 1)
    assert described.level == 0
    np.testing.assert_array_equal(state.dense[0]["weight"], w)
    assert int(live_conn_count(state)) == 0
    assert static.layout is not None
    assert static.layout.conn_runs == ((),)


def test_a_shared_dense_layers_weights_are_its_kernel_and_not_in_the_store() -> None:
    net = chain((3, 4), Dense(5, shared=True, hint=DENSE))

    static, state = net.build(KEY)

    assert [b.weight_shape for b in static.dense] == [(5, 4), (5,)]
    assert [tuple(a["weight"].shape) for a in state.dense] == [(5, 4), (5,)]
    assert static.num_shared == 0
    assert state.shared == {}


def test_a_dense_layer_draws_the_weights_it_would_draw_on_rows() -> None:
    seen: dict[str, np.ndarray] = {}

    def initializer(name: str) -> Any:
        def draw(key: Any, fans: Any) -> np.ndarray:
            seen[name] = np.asarray(px.init.lecun_normal()(key, fans))
            return seen[name]

        return draw

    chain((3, 4), Dense(5, bias=False, init=initializer("rows"))).build(KEY)
    net = chain((3, 4), Dense(5, bias=False, init=initializer("dense"), hint=DENSE))
    _, state = net.build(KEY)

    np.testing.assert_array_equal(seen["dense"], seen["rows"])
    np.testing.assert_array_equal(state.dense[0]["weight"], seen["dense"])


def test_units_behind_a_dense_layer_are_levelled_as_on_rows() -> None:
    def levels(hint: px.Hint | None) -> np.ndarray:
        _, state = chain((4,), Dense(5, hint=hint), Dense(2, hint=hint)).build(KEY)
        return np.asarray(state.units[px.LEVEL.name])

    np.testing.assert_array_equal(levels(DENSE), levels(None))


# --------------------------------------------------------------------------- #
# What is refused, naming the layer
# --------------------------------------------------------------------------- #
class Halve(px.policies.UpdateConnPolicy):
    def contribution(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return u[px.ACTIVATION, src]

    def step(self, c: Any, cid: Any, g: Any, total: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.5 * c[px.WEIGHT, cid]))


class Heavy(px.policies.PruneConnPolicy):
    def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] > 100.0


def refused(net: Any, match: str) -> None:
    with pytest.raises(BuildError, match=match):
        net.build(KEY)


def test_a_forward_policy_that_declares_no_product_is_refused() -> None:
    net = chain((4,), Dense(3, hint=DENSE), forward=Undeclared())

    refused(net, r"fc0\.weight is hinted px\.Format\.DENSE.*does not declare")


def test_units_that_do_not_sum_are_refused() -> None:
    net = chain((4,), Dense(3, hint=DENSE), forward=Largest())

    refused(net, r"fc0\.weight .* do not combine .*px\.monoid\.sum_")


def test_an_update_that_declares_no_product_is_refused() -> None:
    update = px.policies.Update(conn=Halve())

    refused(
        chain((4,), Dense(3, bias=False, hint=DENSE, update=update)),
        r"fc0\.weight .* update policy Halve does not declare `product_of`",
    )


def test_a_dense_layer_with_a_pruning_is_masked() -> None:
    # Its behaviour is in `test_dense_masking.py`.
    prune = px.policies.Prune(conn=Heavy())

    static, state = chain((4,), Dense(3, bias=False, hint=DENSE, prune=prune)).build(
        KEY
    )

    assert static.dense[0].masked and "dead" in state.dense[0]


def test_pruning_a_dense_layer_that_shares_its_weights_is_refused() -> None:
    prune = px.policies.Prune(conn=Heavy())

    refused(
        chain((4,), Dense(3, bias=False, shared=True, hint=DENSE, prune=prune)),
        r"fc0\.weight .* has the prune policy Heavy; pruning in a dense layer is "
        r"built only for a layer in which every connection has its own weight",
    )


def test_a_dense_layer_beside_pruning_runs_unfused_and_says_it_is_not_built() -> None:
    # Fusing the prune into the forward beside a dense layer would compute the
    # same; the fused forward does not send dense blocks yet. Asked for, it is
    # not refused: the step runs two passes and its record says why.
    prune = px.policies.Prune(conn=Heavy())
    net = chain((4,), Dense(3, prune=prune), Dense(2, hint=DENSE))
    static, state = net.build(KEY)
    step = px.make_step(net, static, fuse_prune="xla")
    step(state, px.StepInputs(inputs=jnp.asarray(sample((4,))), targets=None))

    plan = step.prune_fusion.plan  # type: ignore[attr-defined]
    assert not plan.fused
    assert plan.reason.startswith("not built:")


def test_a_capacity_on_a_dense_layer_is_refused() -> None:
    net = chain((4,), Dense(3, bias=False, hint=DENSE, capacity=40))

    refused(net, r"fc0\.weight .* capacity=40.*no connection slots")


def test_a_dense_layer_under_pipeline_propagation_is_refused() -> None:
    net = chain(
        (4,),
        Dense(3, hint=DENSE),
        config=px.Config(propagation=px.Propagation.PIPELINE),
    )

    refused(net, r"fc0\.weight .* pipeline propagation")


def test_sources_on_two_levels_are_refused() -> None:
    def call(module: Any, x: pxl.Units) -> pxl.Units:
        h = module.hidden(x)
        both = pxl.Units(np.concatenate([x.ids, h.ids]), x._record)
        y = module.units(shape=(2,))
        module.weight(both[None, :], y[:, None])
        return y

    layers = {
        "hidden": Dense(3),
        "units": CreateUnits(),
        "weight": CreateConnections(hint=DENSE),
    }

    refused(network(call, (4,), layers), r"weight .* sources are on 2 levels \(0, 1\)")


# --------------------------------------------------------------------------- #
# The backward pass, and a batch
# --------------------------------------------------------------------------- #
GRAD = px.UnitField[np.float32]("grad")
SEED = px.UnitField[np.float32]("seed")


class SendGrad(px.policies.BackwardConnPolicy):
    linear_input = GRAD

    def map(self, u: Any, src: Any, dst: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[GRAD, dst]


class SendGradUndeclared(SendGrad):
    linear_input = None


class KeepGrad(px.policies.BackwardUnitPolicy):
    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((GRAD, acc + u[SEED, i]))


class KeepLargest(KeepGrad):
    combine = px.monoid.max_


class SquaredError(px.policies.LossPolicy):
    seed_field = SEED

    def calculate_loss(self, u: Any, outputs: Any, targets: Any, g: Any) -> Any:
        diff = u.gather(px.ACTIVATION, outputs) - targets
        return 0.5 * jnp.sum(diff * diff), diff


class Identity(Linear):
    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


def learning(**fields: Any) -> dict[str, Any]:
    """Network attributes: a loss and a backward pass that leaves `GRAD` on units."""
    return {
        "forward": Identity(),
        "backward": px.policies.Backward(conn=SendGrad(), unit=KeepGrad()),
        "loss": SquaredError(),
        "extra_unit_fields": (GRAD, SEED),
        "batch_reduction": px.policies.MeanFloatFirstRest(),
        **fields,
    }


def units_after(
    net: Any, x: np.ndarray, t: np.ndarray, *, batch: int | None = None, **step: Any
) -> dict[str, np.ndarray]:
    """Every unit field after one step, one sample or a batch."""
    static, state = net.build(KEY)
    run = px.make_step(net, static, batch_size=batch, **step)
    given = px.StepInputs(inputs=jnp.asarray(x), targets=jnp.asarray(t))
    return {k: np.asarray(v) for k, v in run(state, given).state.units.items()}


def same_units(got: dict[str, np.ndarray], want: dict[str, np.ndarray]) -> None:
    assert got.keys() == want.keys()
    assert np.abs(want[GRAD.name]).max() > 0  # the pass ran
    for name in want:
        np.testing.assert_allclose(got[name], want[name], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("shape", [(4,), (3, 4)])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_gradients_through_dense_layers_equal_those_on_rows(
    shape: tuple[int, ...], shared: bool, bias: bool
) -> None:
    def net(hint: px.Hint | None) -> Any:
        layers = [Dense(n, shared=shared, bias=bias, hint=hint) for n in (5, 3, 2)]
        return chain(shape, *layers, **learning())

    x, t = sample(shape), sample((*shape[:-1], 2))

    same_units(units_after(net(DENSE), x, t), units_after(net(None), x, t))


@pytest.mark.parametrize("which", [0, 1, 2])
def test_gradients_through_a_dense_layer_among_layers_on_rows(which: int) -> None:
    def net(hint: px.Hint | None) -> Any:
        hints = [hint if k == which else None for k in range(3)]
        return chain((3, 4), *(Dense(5, hint=h) for h in hints), **learning())

    x, t = sample((3, 4)), sample((3, 5))

    same_units(units_after(net(DENSE), x, t), units_after(net(None), x, t))


@pytest.mark.serial
def test_the_gradient_at_a_hidden_unit_is_the_derivative_of_the_loss() -> None:
    w1, w2 = sample((3, 4)), sample((2, 3))
    x, t = sample((4,)), sample((2,))
    first = Dense(3, bias=False, init=px.init.array(w1), hint=DENSE)
    second = Dense(2, bias=False, init=px.init.array(w2), hint=DENSE)
    net = chain((4,), first, second, **learning())

    def loss(h: Any) -> Any:
        return 0.5 * jnp.sum((w2 @ h - t) ** 2)

    expected = jax.grad(loss)(jnp.asarray(w1 @ x))
    static, _ = net.build(KEY)
    hidden = dense.ids_of(static.dense[0].dst)

    got = units_after(net, x, t)[GRAD.name][hidden]
    np.testing.assert_allclose(got, expected, rtol=1e-5)


@pytest.mark.parametrize("name", PRODUCTS)
def test_the_backward_product_is_the_transpose_of_the_forward_one(name: str) -> None:
    b, _ = PRODUCTS[name]
    w = jnp.asarray(sample(b.weight_shape))
    x, g = jnp.asarray(sample(b.src_shape)), jnp.asarray(sample(b.dst_shape))

    # Written out: every connection's term, summed over the axes the sources lack.
    terms = np.broadcast_to(w, b.shape) * np.broadcast_to(g, b.shape)
    padded = (1,) * (len(b.shape) - len(b.src_shape)) + b.src_shape
    summed = tuple(k for k, n in enumerate(padded) if n == 1)
    expected = terms.sum(axis=summed, keepdims=True).reshape(b.src_shape)

    back = dense.product_transpose(b, w, g)
    np.testing.assert_allclose(back, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        jnp.sum(dense.product(b, w, x) * g), jnp.sum(x * back), rtol=1e-4
    )


# On the CPU "csr" is the generic BCSR lowering and "triton" the XLA product.
# cuSPARSE and the Triton kernel beside a dense layer are run by no fast check.
@pytest.mark.parametrize("layout", ["edge_list", "csr", "triton", "auto"])
@pytest.mark.parametrize("which", [(0, 1, 2), (1,), (0, 2)])
def test_a_batched_step_over_dense_layers_equals_the_same_on_rows(
    layout: str, which: tuple[int, ...]
) -> None:
    def net(hint: px.Hint | None) -> Any:
        hints = [hint if k in which else None for k in range(3)]
        return chain((3, 4), *(Dense(5, hint=h) for h in hints), **learning())

    x, t = sample((6, 3, 4)), sample((6, 3, 5))

    got = units_after(net(DENSE), x, t, batch=6, layout=layout)
    same_units(got, units_after(net(None), x, t, batch=6, layout="edge_list"))


def test_a_backward_policy_that_declares_no_product_is_refused() -> None:
    backward = px.policies.Backward(conn=SendGradUndeclared(), unit=KeepGrad())
    net = chain((4,), Dense(3), Dense(2, hint=DENSE), **learning(backward=backward))

    refused(net, r"fc1\.weight .* backward policy SendGradUndeclared does not declare")


def test_units_that_do_not_sum_going_backward_are_refused() -> None:
    backward = px.policies.Backward(conn=SendGrad(), unit=KeepLargest())
    net = chain((4,), Dense(3), Dense(2, hint=DENSE), **learning(backward=backward))

    refused(net, r"fc1\.weight .* backward pass do not combine")


# --------------------------------------------------------------------------- #
# The update
# --------------------------------------------------------------------------- #
OPTIMIZERS = {
    "sgd": px.optim.sgd(lr=0.05, grad=GRAD),
    "momentum": px.optim.momentum(lr=0.05, momentum=0.9, grad=GRAD),
    "adam": px.optim.adam(lr=0.01, grad=GRAD),
    "adamw": px.optim.adamw(lr=0.01, grad=GRAD),
    "rmsprop": px.optim.rmsprop(lr=0.01, grad=GRAD),
}


def trained(
    net: Any, x: np.ndarray, t: np.ndarray, *, batch: int | None = None, **step: Any
) -> tuple[np.ndarray, dict[str, np.ndarray], Any]:
    """Four steps on one input: the losses, every unit field, and the state."""
    static, state = net.build(KEY)
    run = px.make_step(net, static, batch_size=batch, **step)
    given = px.StepInputs(inputs=jnp.asarray(x), targets=jnp.asarray(t))
    losses = []
    for _ in range(4):
        result = run(state, given)
        state = result.state
        losses.append(float(result.loss))
    units = {k: np.asarray(v) for k, v in state.units.items()}
    return np.asarray(losses), units, state


def same_training(got: Any, want: Any) -> None:
    assert want[0][-1] < want[0][0]  # it learned
    np.testing.assert_allclose(got[0], want[0], rtol=1e-4)
    for name in want[1]:
        np.testing.assert_allclose(got[1][name], want[1][name], rtol=1e-3, atol=1e-5)


@pytest.mark.serial
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("batch", [None, 5])
def test_training_dense_layers_equals_training_the_same_layers_on_rows(
    optimizer: str, shared: bool, batch: int | None
) -> None:
    def net(hint: px.Hint | None) -> Any:
        layers = [Dense(n, shared=shared, hint=hint) for n in (5, 2)]
        return chain((3, 4), *layers, **learning(optimizer=OPTIMIZERS[optimizer]))

    lead = () if batch is None else (batch,)
    x, t = sample((*lead, 3, 4)), sample((*lead, 3, 2))

    same_training(
        trained(net(DENSE), x, t, batch=batch), trained(net(None), x, t, batch=batch)
    )


@pytest.mark.parametrize("layout", ["edge_list", "csr", "triton", "auto"])
@pytest.mark.parametrize("which", [(1,), (0, 2)])
def test_training_a_network_of_dense_layers_and_layers_on_rows(
    layout: str, which: tuple[int, ...]
) -> None:
    def net(hint: px.Hint | None) -> Any:
        hints = [hint if k in which else None for k in range(3)]
        layers = [Dense(5, hint=h) for h in hints]
        return chain((3, 4), *layers, **learning(optimizer=OPTIMIZERS["adam"]))

    x, t = sample((6, 3, 4)), sample((6, 3, 5))

    got = trained(net(DENSE), x, t, batch=6, layout=layout)
    same_training(got, trained(net(None), x, t, batch=6, layout="edge_list"))


class Halved(Identity):
    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, 0.5 * acc))


def own_policies(hints: list[px.Hint | None]) -> Any:
    """Three layers, each with policies of its own beside the network's.

    The network's are identity units and adam. The first layer has tanh units,
    the second its own update (sgd), the third units that halve their input.
    """
    layers = [
        Dense(
            5, hint=hints[0], forward=px.policies.Forward(conn=Linear(), unit=Linear())
        ),
        Dense(
            5,
            hint=hints[1],
            update=px.policies.Update(conn=OPTIMIZERS["sgd"].update().conn),
        ),
        Dense(
            5, hint=hints[2], forward=px.policies.Forward(conn=Linear(), unit=Halved())
        ),
    ]
    return chain((3, 4), *layers, **learning(optimizer=OPTIMIZERS["adam"]))


# Stage 6 of the dense format: a network that mixes formats, each layer with its
# own policies, equals the same network on rows. On the CPU "csr" is the generic
# BCSR lowering; on a GPU it is cuSPARSE (run 2026-12-04, not by a fast check).
@pytest.mark.parametrize(
    ("batch", "layout"),
    [(None, "auto"), (6, "edge_list"), (6, "csr"), (6, "triton"), (6, "auto")],
)
@pytest.mark.parametrize("which", [(1,), (0, 2), (0, 1, 2)])
def test_layers_with_their_own_policies_train_as_on_rows_in_any_format(
    batch: int | None, layout: str, which: tuple[int, ...]
) -> None:
    hints = [DENSE if k in which else None for k in range(3)]
    lead = () if batch is None else (batch,)
    x, t = sample((*lead, 3, 4)), sample((*lead, 3, 5))

    got = trained(own_policies(hints), x, t, batch=batch, layout=layout)
    want = trained(own_policies([None] * 3), x, t, batch=batch, layout="edge_list")

    same_training(got, want)


def test_a_dense_layer_keeps_its_optimizers_state_in_arrays_of_its_own() -> None:
    net = chain((3, 4), Dense(5, hint=DENSE), **learning(optimizer=OPTIMIZERS["adam"]))
    _, state = net.build(KEY)

    weight, bias = state.dense
    assert sorted(weight) == ["opt/m", "opt/t", "opt/v", "weight"]
    assert {tuple(a.shape) for a in weight.values()} == {(3, 5, 4)}
    assert {tuple(a.shape) for a in bias.values()} == {(3, 5)}
    assert not np.asarray(weight["opt/m"]).any()


@pytest.mark.serial
def test_adam_on_a_dense_layer_the_size_of_an_mnist_image_equals_optax() -> None:
    optax = pytest.importorskip("optax")
    w0 = (sample((10, 784)) * 0.05).astype(np.float32)
    x, t = sample((8, 784)), sample((8, 10))
    layer = Dense(10, bias=False, init=px.init.array(w0), hint=DENSE)
    net = chain((784,), layer, **learning(optimizer=OPTIMIZERS["adam"]))

    def loss(w: Any) -> Any:
        return jnp.mean(0.5 * jnp.sum((x @ w.T - t) ** 2, axis=-1))

    reference = optax.adam(0.01)
    w = jnp.asarray(w0)
    held = reference.init(w)
    for _ in range(4):
        updates, held = reference.update(jax.grad(loss)(w), held)
        w = optax.apply_updates(w, updates)

    _, _, state = trained(net, x, t, batch=8)
    np.testing.assert_allclose(state.dense[0]["weight"], w, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("name", PRODUCTS)
def test_the_totals_are_each_weights_sum_over_its_uses(name: str) -> None:
    b, _ = PRODUCTS[name]
    g, x = sample((2, *b.dst_shape)), sample((2, *b.src_shape))

    def written_out(g1: np.ndarray, x1: np.ndarray) -> np.ndarray:
        terms = np.broadcast_to(g1, b.shape) * np.broadcast_to(x1, b.shape)
        padded = (1,) * (len(b.shape) - len(b.weight_shape)) + b.weight_shape
        summed = tuple(k for k, n in enumerate(padded) if n == 1)
        return terms.sum(axis=summed, keepdims=True).reshape(b.weight_shape)

    one = dense.totals(b, jnp.asarray(g[0]), jnp.asarray(x[0]))
    both = dense.totals(b, jnp.asarray(g), jnp.asarray(x))

    np.testing.assert_allclose(one, written_out(g[0], x[0]), rtol=1e-5, atol=1e-6)
    expected = written_out(g[0], x[0]) + written_out(g[1], x[1])
    np.testing.assert_allclose(both, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("shared", [False, True])
def test_a_dense_layer_reads_as_connections_with_the_ends_of_each_weight(
    shared: bool,
) -> None:
    net = chain((3, 4), Dense(5, shared=shared, bias=False, hint=DENSE))
    static, state = net.build(KEY)
    record = pxl.trace(net.topology, {"x": (3, 4)})
    (block,) = record.blocks
    # A weight's row has the ends of its first use.
    _, first = np.unique(block.weight_of(np.arange(block.src.size)), return_index=True)

    columns = dense.conn_columns(static.dense[0], state.dense[0])

    np.testing.assert_array_equal(columns[px.FROM_ID.name], block.src[first])
    np.testing.assert_array_equal(columns[px.TO_ID.name], block.dst[first])
    assert not np.asarray(columns[px.DEAD.name]).any()
    np.testing.assert_array_equal(
        columns["weight"], np.asarray(state.dense[0]["weight"]).reshape(-1)
    )


class PullBySource(px.policies.UpdateConnPolicy):
    """A step that reads the connection's source: its id scales a pull to zero."""

    product_of = (GRAD, px.ACTIVATION)

    def contribution(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return u[GRAD, dst] * u[px.ACTIVATION, src]

    def step(self, c: Any, cid: Any, g: Any, total: Any) -> px.ConnWrite:
        pull = 0.0005 * c[px.FROM_ID, cid].astype(jnp.float32) * c[px.WEIGHT, cid]
        return px.ConnWrite.of((px.WEIGHT, c[px.WEIGHT, cid] - 0.05 * total - pull))


class Largest2(PullBySource):
    combine = px.monoid.max_


class Kills(PullBySource):
    def step(self, c: Any, cid: Any, g: Any, total: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.DEAD, total > 0.0))


def test_a_step_reads_the_ends_of_a_dense_layers_connections() -> None:
    def net(hint: px.Hint | None) -> Any:
        update = px.policies.Update(conn=PullBySource())
        layers = [Dense(n, bias=False, hint=hint, update=update) for n in (5, 2)]
        return chain((4,), *layers, **learning())

    x, t = sample((4,)), sample((2,))

    same_training(trained(net(DENSE), x, t), trained(net(None), x, t))


def test_an_update_that_does_not_sum_is_refused() -> None:
    update = px.policies.Update(conn=Largest2())
    net = chain((4,), Dense(3, bias=False, hint=DENSE, update=update), **learning())

    refused(net, r"fc0\.weight .* update policy Largest2 does not combine")


def test_a_step_that_writes_a_connections_liveness_is_refused() -> None:
    update = px.policies.Update(conn=Kills())
    net = chain((4,), Dense(3, bias=False, hint=DENSE, update=update), **learning())

    refused(net, r"fc0\.weight .* update policy Kills writes dead")


# --------------------------------------------------------------------------- #
# A bucket of rows that is provably empty has no slots, and nothing is run for it
# --------------------------------------------------------------------------- #
def test_a_level_whose_connections_are_all_dense_has_a_bucket_with_no_slots() -> None:
    rows, _ = chain((4,), Dense(5), Dense(5), Dense(2)).build(KEY)
    mixed, _ = chain((4,), Dense(5), Dense(5, hint=DENSE), Dense(2)).build(KEY)
    dense_only, _ = chain(
        (4,), Dense(5, hint=DENSE), Dense(5, hint=DENSE), Dense(2, hint=DENSE)
    ).build(KEY)

    assert all(capacity > 0 for capacity in rows.level_capacities)
    # The bias of every layer is a connection from a unit on level 0, so a
    # network with a bias on rows keeps bucket 0.
    assert [capacity > 0 for capacity in mixed.level_capacities] == [True, False, True]
    assert dense_only.level_capacities == (0, 0, 0)


def test_only_a_bucket_no_block_can_ever_use_is_given_no_slots() -> None:
    from plastax.builder import BlockSpan, NetworkBuilder

    net = chain((4,), Dense(2))
    nothing = np.zeros(0, np.int32)

    def capacities(**blocks: Any) -> tuple[int, ...]:
        static, _ = NetworkBuilder.from_edges(
            net,
            3,
            nothing,
            nothing,
            input_ids=(0,),
            output_ids=(2,),
            globals_=None,
            **blocks,
        )
        return static.level_capacities

    # Without blocks nothing says where a connection may be put: the bucket stays.
    assert capacities()[0] > 0
    assert capacities(blocks=[BlockSpan(0)]) == (0,)


def test_nothing_is_compiled_for_a_bucket_with_no_slots() -> None:
    layers = [Dense(5, hint=DENSE), Dense(2, hint=DENSE)]
    net = chain((4,), *layers, **learning(optimizer=OPTIMIZERS["sgd"]))
    static, state = net.build(KEY)
    step = px.make_step(net, static, batch_size=3)
    given = px.StepInputs(
        inputs=jnp.asarray(sample((3, 4))), targets=jnp.asarray(sample((3, 2)))
    )

    traced = str(jax.make_jaxpr(step)(state, given))
    on_rows = chain((4,), Dense(5), Dense(2), **learning(optimizer=OPTIMIZERS["sgd"]))
    rows_static, rows_state = on_rows.build(KEY)
    rows_step = px.make_step(on_rows, rows_static, batch_size=3)

    # The batched update of rows loops over the samples; with no rows, no loop.
    def loops(text: str) -> bool:
        return "while[" in text or "scan[" in text

    assert loops(str(jax.make_jaxpr(rows_step)(rows_state, given)))
    assert not loops(traced)


# --------------------------------------------------------------------------- #
# A product is added at a run of units by a scatter or by a slice write
# --------------------------------------------------------------------------- #
# Which one is traced depends on the device (`dense.adds_runs_by_slice`), and the
# fast checks compile for the CPU only, so both are run here on whole steps. They
# are the same operation, so the results are compared exactly.
@pytest.mark.parametrize("batch", [None, 5])
@pytest.mark.parametrize("which", [(0, 1, 2), (1,)])
@pytest.mark.parametrize("shared", [False, True])
def test_adding_at_a_run_by_slice_or_by_scatter_gives_the_same_steps(
    monkeypatch: pytest.MonkeyPatch,
    batch: int | None,
    which: tuple[int, ...],
    shared: bool,
) -> None:
    lead = () if batch is None else (batch,)
    x, t = sample((*lead, 3, 4)), sample((*lead, 3, 5))

    def after(by_slice: bool) -> tuple[Any, ...]:
        monkeypatch.setattr(dense, "adds_runs_by_slice", lambda: by_slice)
        hints = [DENSE if k in which else None for k in range(3)]
        layers = [Dense(5, shared=shared, hint=h) for h in hints]
        net = chain((3, 4), *layers, **learning(optimizer=OPTIMIZERS["adam"]))
        losses, units, state = trained(net, x, t, batch=batch)
        arrays = [np.asarray(a) for block in state.dense for a in block.values()]
        return losses, units, arrays

    by_scatter, by_slice = after(False), after(True)

    np.testing.assert_array_equal(by_slice[0], by_scatter[0])
    for name in by_scatter[1]:
        np.testing.assert_array_equal(by_slice[1][name], by_scatter[1][name])
    for got, want in zip(by_slice[2], by_scatter[2], strict=True):
        np.testing.assert_array_equal(got, want)


def test_a_slice_write_is_only_traced_for_a_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dense, "adds_runs_by_slice", lambda: True)
    acc, values = jnp.zeros(8), jnp.arange(1.0, 4.0)

    def traced(end: Any) -> str:
        return str(jax.make_jaxpr(lambda a, v: dense.add_into(a, end, v))(acc, values))

    # JAX traces both as a scatter-add. The slice is one index with the whole
    # run as its window; the ids are one index for each value.
    assert "update_window_dims=(0,)" in traced(UnitRun(2, (3,)))
    assert "update_window_dims=()" in traced((4, 2, 3))
    np.testing.assert_array_equal(
        dense.add_into(acc, UnitRun(2, (3,)), values), [0, 0, 1, 2, 3, 0, 0, 0]
    )
    np.testing.assert_array_equal(
        dense.add_into(acc, (4, 2, 3), values), [0, 0, 2, 3, 1, 0, 0, 0]
    )
