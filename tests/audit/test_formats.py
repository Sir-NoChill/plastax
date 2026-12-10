"""Domain: formats and hints, and the connections a `Dense` layer writes.

`hint=px.Hint(format=...)` on a layer predicts how its connections are best stored:
as rows (`COO`, `CSR`, or the engine's choice, `AUTO`) or as one tensor product with
no rows (`DENSE`). The rule every test here comes back to is that a hint changes how
a layer is stored and never what it computes: the forward pass, the gradients and
the update are those of the same layer on rows. A layer that cannot be run as a
tensor product is refused when the network is built, by name.

Pruning and growth in a tensor product are in `test_dense_masking.py`. The policies
are those of `policies.py`. Matrices are destinations by sources.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, Dense, ShapeError

from . import nets, policies, read, support, toy
from .nets import DENSE, KEY
from .policies import GRAD, SEED

ROW_FORMATS = [px.Format.AUTO, px.Format.COO, px.Format.CSR]
RNG = np.random.default_rng(0)
TANH: dict[str, Any] = policies.tanh_units(whole=True)  # a network's passes
OPTIMIZERS = {
    "sgd": px.optim.sgd(lr=0.05, grad=GRAD),
    "momentum": px.optim.momentum(lr=0.05, momentum=0.9, grad=GRAD),
    "adam": px.optim.adam(lr=0.01, grad=GRAD),
    "adamw": px.optim.adamw(lr=0.01, grad=GRAD),
    "rmsprop": px.optim.rmsprop(lr=0.01, grad=GRAD),
}


def sample(*shape: int) -> np.ndarray:
    return RNG.normal(size=shape).astype(np.float32)


@pytest.fixture(autouse=True)
def _the_same_draws_for_every_test() -> None:
    """Start the generator again, so a test's data does not depend on what ran first."""
    RNG.bit_generator.state = np.random.default_rng(0).bit_generator.state


def network(
    call: Callable[[Any, pxl.Units], Any],
    shape: tuple[int, ...],
    layers: dict[str, Any],
    **attributes: Any,
) -> type[px.Network[Any]]:
    """A network whose topology has `layers` and is `call(module, x)`.

    It goes backward, as `nets.network` with `learns=True` does, and nothing is
    trained unless `attributes` names an optimizer.
    """
    topology = support.topology(call, **layers)
    attributes = {"optimizer": None, **attributes}
    return nets.network(topology, shape, learns=True, **attributes)


def hinted(which: tuple[int, ...], hint: px.Hint | None) -> list[px.Hint | None]:
    """Three layers' hints: `hint` for the layers in `which`, none for the rest."""
    return [hint if k in which else None for k in range(3)]


def same(got: nets.Run, want: nets.Run, *, rtol: float, atol: float) -> None:
    """Assert two runs gave the same outputs, losses and unit fields."""
    assert np.abs(want.units(None, GRAD)).max() > 0  # the backward pass ran
    if want.outputs is not None:
        np.testing.assert_allclose(got.outputs, want.outputs, rtol=rtol, atol=atol)
    np.testing.assert_allclose(got.losses, want.losses, rtol=1e-4)
    for field in (px.ACTIVATION, px.LEVEL, GRAD, SEED):
        np.testing.assert_allclose(
            got.units(None, field),
            want.units(None, field),
            rtol=rtol,
            atol=atol,
            err_msg=field.name,
        )


def same_training(got: nets.Run, want: nets.Run) -> None:
    assert want.losses[-1] < want.losses[0]  # it learned
    same(got, want, rtol=1e-3, atol=1e-5)


# --------------------------------------------------------------------------- #
# A hint
# --------------------------------------------------------------------------- #
def test_a_hint_is_a_frozen_value_that_names_one_of_four_formats() -> None:
    assert [f.name for f in px.Format] == ["AUTO", "COO", "CSR", "DENSE"]
    # With nothing given, the format is left to the engine.
    assert px.Hint().format is px.Format.AUTO
    assert px.Hint(format=px.Format.DENSE) == DENSE
    assert hash(px.Hint(format=px.Format.DENSE)) == hash(DENSE)
    with pytest.raises(dataclasses.FrozenInstanceError):
        DENSE.format = px.Format.CSR  # type: ignore[misc]  # ty: ignore[invalid-assignment]


def blocks_of(module: pxl.Module, shape: tuple[int, ...]) -> dict[Any, pxl.ConnBlock]:
    """The blocks of connections a topology writes, by path."""
    return {block.path: block for block in pxl.trace(module, {"x": shape}).blocks}


@pytest.mark.parametrize("fmt", list(px.Format), ids=lambda f: f.name)
def test_a_layers_hint_is_the_hint_of_every_block_of_connections_it_writes(
    fmt: px.Format,
) -> None:
    hint = px.Hint(format=fmt)

    def call(module: Any, x: pxl.Units) -> pxl.Units:
        y = module.units(shape=(3,))
        module.wide(x[None, :], y[:, None])
        return module.unhinted(module.fc(y))

    layers = {
        "units": pxl.CreateUnits(),
        "wide": pxl.CreateConnections(hint=hint),
        "fc": Dense(3, hint=hint),
        "unhinted": Dense(2),
    }
    blocks = blocks_of(support.topology(call, **layers), (4,))

    # A `Dense` layer's hint is the hint of its weights and of its bias.
    for path in [("wide",), ("fc", "weight"), ("fc", "bias_weight")]:
        assert blocks[path].hint == hint
    # A layer given no hint has the engine's choice.
    assert blocks["unhinted", "weight"].hint == px.Hint()
    assert blocks["unhinted", "bias_weight"].hint == px.Hint()


@pytest.mark.parametrize("fmt", ROW_FORMATS, ids=lambda f: f.name)
def test_a_row_format_on_a_layer_builds_as_the_layer_without_it(
    fmt: px.Format,
) -> None:
    # Only DENSE is honoured so far: the three row formats are stored alike.
    def net(fc: Dense) -> Any:
        return nets.network(nets.chain(fc), (4,), learns=True, optimizer=None)

    plain_static, _ = net(Dense(3)).build(KEY)
    static, _ = net(Dense(3, hint=px.Hint(format=fmt))).build(KEY)

    assert static == plain_static


# --------------------------------------------------------------------------- #
# The connections a `Dense` layer writes
# --------------------------------------------------------------------------- #
# Read on the record `px.layers.trace` returns. No literal unit id is asserted: the
# order in which a call numbers its units is not specified.
def traced(fc: Dense, shape: tuple[int, ...]) -> tuple[pxl.Record, Any, Any]:
    """Trace `fc` over one input: the record, the input ids and the output ids."""
    module = support.topology(lambda m, x: m.fc(x), fc=fc)
    record = pxl.trace(module, {"x": shape})
    return record, record.inputs["x"], record.outputs[0]


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((4,), id="a_vector"),
        pytest.param((2, 3, 4), id="leading_axes"),
        pytest.param((0, 4), id="a_leading_axis_of_length_zero"),
    ],
)
def test_a_dense_layer_connects_each_position_all_to_all_along_the_last_axis(
    shape: tuple[int, ...],
) -> None:
    features = 3
    record, x, out = traced(Dense(features, bias=False), shape)
    (block,) = record.blocks
    weights = (*shape[:-1], features, shape[-1])

    # The layer's units are new, one set of `features` for each position.
    assert out.shape == (*shape[:-1], features)
    assert record.num_units == x.size + out.size
    assert np.intersect1d(x, out).size == 0
    assert record.constants.size == 0
    # A weight array of shape `lead + (features, n_in)`, flattened, is in block order.
    assert block.path == ("fc", "weight")
    assert block.shape == weights
    np.testing.assert_array_equal(
        block.src.reshape(weights), np.broadcast_to(x[..., None, :], weights)
    )
    np.testing.assert_array_equal(
        block.dst.reshape(weights), np.broadcast_to(out[..., :, None], weights)
    )


def test_a_bias_is_a_connection_to_each_unit_from_one_constant_unit_of_the_layer() -> (
    None
):
    record, _, out = traced(Dense(3), (5, 4))
    bias = record.blocks[1]

    assert record.constants.shape == (1,)
    assert bias.path == ("fc", "bias_weight")
    assert bias.shape == (5, 3)
    np.testing.assert_array_equal(bias.src, np.full(15, record.constants[0]))
    np.testing.assert_array_equal(bias.dst, out.reshape(-1))


class TwoLayers(pxl.Module):
    def setup(self) -> None:
        self.hidden = Dense(8)
        self.out = Dense(2)

    def __call__(self, x: pxl.Units) -> pxl.Units:
        self.h = self.hidden(x)
        return self.out(self.h)


def test_a_second_layer_reads_the_first_layers_units_and_has_its_own_constant() -> None:
    module = TwoLayers()
    record = pxl.trace(module, {"x": (4,)})
    by_path = {block.path: block for block in record.blocks}
    hidden = set(module.h.ids.tolist())

    assert set(by_path) == {
        ("hidden", "weight"),
        ("hidden", "bias_weight"),
        ("out", "weight"),
        ("out", "bias_weight"),
    }
    assert set(by_path["hidden", "weight"].dst.tolist()) == hidden
    assert set(by_path["out", "weight"].src.tolist()) == hidden
    hidden_one = by_path["hidden", "bias_weight"].src[0]
    out_one = by_path["out", "bias_weight"].src[0]
    assert hidden_one != out_one
    assert set(record.constants.tolist()) == {hidden_one, out_one}
    assert record.num_units == 4 + 8 + 1 + 2 + 1


def test_a_capacity_goes_to_the_weights_and_never_to_the_bias() -> None:
    def capacities(fc: Dense) -> dict[str, Any]:
        record, _, _ = traced(fc, (4,))
        return {block.path[-1]: block.capacity for block in record.blocks}

    initial = px.Capacity.INITIAL  # exactly what the layer starts with

    assert capacities(Dense(3)) == {"weight": initial, "bias_weight": initial}
    assert capacities(Dense(3, capacity=40)) == {"weight": 40, "bias_weight": initial}


def test_a_topology_is_traced_again_to_the_same_record_and_after_an_error_too() -> None:
    module = TwoLayers()
    first = pxl.trace(module, {"x": (3, 4)})
    second = pxl.trace(module, {"x": (3, 4)})

    assert len(first.blocks) == len(second.blocks) == 4
    for a, b in zip(first.blocks, second.blocks, strict=True):
        assert a.path == b.path
        np.testing.assert_array_equal(a.src, b.src)
        np.testing.assert_array_equal(a.dst, b.dst)
    np.testing.assert_array_equal(first.constants, second.constants)

    # A trace that failed leaves the layer usable.
    fc = Dense(4, bias=False)
    twice = support.topology(lambda m, x: m.fc(m.fc(x)), fc=fc)
    with pytest.raises(NotImplementedError):
        pxl.trace(twice, {"x": (4,)})
    once = support.topology(lambda m, x: m.fc(x), fc=fc)
    assert len(pxl.trace(once, {"x": (4,)}).blocks) == 1


# --------------------------------------------------------------------------- #
# A layer computes the same in every format
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", list(px.Format), ids=lambda f: f.name)
def test_every_format_gives_the_forward_pass_and_the_gradient_written_out_by_hand(
    fmt: px.Format,
) -> None:
    hint = px.Hint(format=fmt)
    net = toy.network(hint, hint, prune=None)
    static, state = net.build(KEY)

    result = px.make_step(net, static, outputs=True)(
        state, px.StepInputs(inputs=toy.X, targets=toy.TARGET)
    )

    def loss(pre: Any) -> Any:
        # Of the middle layer's sums: the rest of the network, then squared error.
        return 0.5 * jnp.sum((toy.W3 @ jnp.tanh(pre) - toy.TARGET) ** 2)

    pre = toy.W2 @ np.tanh(toy.W1 @ np.asarray(toy.X))
    np.testing.assert_allclose(
        result.outputs, toy.W3 @ np.tanh(pre), rtol=1e-4, atol=1e-5
    )
    grad = px.inspect.unit_field(net, result.state, GRAD, net.topology.middle)
    np.testing.assert_allclose(grad, jax.grad(loss)(jnp.asarray(pre)), rtol=1e-5)


@pytest.mark.parametrize(
    ("shape", "which", "layer"),
    [
        pytest.param((4,), (0, 1, 2), {"bias": False}, id="a_vector"),
        pytest.param((4,), (0, 1, 2), {}, id="a_vector_with_a_bias"),
        pytest.param((3, 4), (0, 1, 2), {}, id="a_leading_axis"),
        pytest.param((2, 3, 4), (0, 1, 2), {}, id="two_leading_axes"),
        pytest.param(
            (3, 4), (0, 1, 2), {"shared": True}, id="weights_shared_over_positions"
        ),
        pytest.param((3, 4), (0,), {}, id="the_first_layer_only"),
        pytest.param((3, 4), (1,), {}, id="the_middle_layer_only"),
        pytest.param((3, 4), (2,), {}, id="the_last_layer_only"),
    ],
)
def test_tensor_products_give_the_outputs_and_gradients_the_same_layers_on_rows_do(
    shape: tuple[int, ...], which: tuple[int, ...], layer: dict[str, Any]
) -> None:
    def net(hint: px.Hint | None) -> Any:
        layers = [
            # A bias of one, so that a bias left out would show.
            Dense(n, hint=h, bias_init=px.init.ones(), **layer)
            for n, h in zip((5, 3, 2), hinted(which, hint), strict=True)
        ]
        return nets.network(
            nets.chain(*layers), shape, learns=True, optimizer=None, **TANH
        )

    x, t = sample(*shape), sample(*shape[:-1], 2)

    # An output near zero differs by a few 1e-8 with the summation order.
    got, want = nets.Run(net(DENSE)).step(x, t), nets.Run(net(None)).step(x, t)
    same(got, want, rtol=1e-5, atol=1e-6)


def fed_by_a_product_and_by_rows(hint: px.Hint | None) -> Any:
    def call(module: Any, x: pxl.Units) -> pxl.Units:
        h = module.hidden(x)
        y = module.units(shape=(3,))
        module.wide(h[None, :], y[:, None])
        module.skip(h[:3], y)
        return y

    layers = {
        "hidden": Dense(4),
        "units": pxl.CreateUnits(),
        "wide": pxl.CreateConnections(hint=hint),
        "skip": pxl.CreateConnections(),
    }
    return network(call, (4,), layers, **TANH)


def handles_in_another_order(hint: px.Hint | None) -> Any:
    def call(module: Any, x: pxl.Units) -> pxl.Units:
        y = module.units(shape=(3,))
        module.weight(x[::-1][None, :], y[::-1][:, None])
        return y

    layers = {"units": pxl.CreateUnits(), "weight": pxl.CreateConnections(hint=hint)}
    return network(call, (4,), layers, **TANH)


@pytest.mark.parametrize(
    "net",
    [
        pytest.param(
            fed_by_a_product_and_by_rows, id="a_unit_fed_by_a_product_and_rows"
        ),
        pytest.param(handles_in_another_order, id="ends_that_are_not_a_run_of_units"),
    ],
)
def test_a_tensor_product_written_with_the_primitives_computes_as_on_rows(
    net: Callable[[px.Hint | None], Any],
) -> None:
    x, t = sample(4), sample(3)

    got, want = nets.Run(net(DENSE)).step(x, t), nets.Run(net(None)).step(x, t)

    np.testing.assert_allclose(got.outputs, want.outputs, rtol=1e-5)


def test_a_tensor_product_draws_the_weights_it_would_draw_on_rows() -> None:
    seen: dict[str, np.ndarray] = {}

    def initializer(name: str) -> Any:
        def draw(key: Any, fans: Any) -> np.ndarray:
            seen[name] = np.asarray(px.init.lecun_normal()(key, fans))
            return seen[name]

        return draw

    def net(fc: Dense) -> Any:
        return nets.network(nets.chain(fc), (3, 4), learns=True, optimizer=None)

    net(Dense(5, bias=False, init=initializer("rows"))).build(KEY)
    dense = net(Dense(5, bias=False, init=initializer("dense"), hint=DENSE))
    held = read.layer(dense, *dense.build(KEY), "fc0")["weight"]

    np.testing.assert_array_equal(seen["dense"], seen["rows"])
    np.testing.assert_array_equal(held, seen["dense"])


# --------------------------------------------------------------------------- #
# A layer is trained the same in every format
# --------------------------------------------------------------------------- #
TRAINED: dict[str, tuple[str, dict[str, Any]]] = {
    **{name: (name, {}) for name in OPTIMIZERS},
    "adam_on_weights_shared_over_positions": ("adam", {"shared": True}),
}


@pytest.mark.parametrize("batch", [None, 5], ids=["one_sample", "a_batch"])
@pytest.mark.parametrize("declared", TRAINED.values(), ids=TRAINED.keys())
def test_tensor_products_are_trained_as_the_same_layers_on_rows(
    declared: tuple[str, dict[str, Any]], batch: int | None
) -> None:
    optimizer, layer = declared

    def net(hint: px.Hint | None) -> Any:
        layers = [Dense(n, hint=hint, **layer) for n in (5, 2)]
        return nets.network(
            nets.chain(*layers), (3, 4), learns=True, optimizer=OPTIMIZERS[optimizer]
        )

    lead = () if batch is None else (batch,)
    x, t = sample(*lead, 3, 4), sample(*lead, 3, 2)

    same_training(
        nets.Run(net(DENSE), batch=batch).step(x, t, 4),
        nets.Run(net(None), batch=batch).step(x, t, 4),
    )


class Halved(policies.Sum):
    def apply(self, u: Any, i: Any, g: None, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, 0.5 * acc))


def own_policies(hints: list[px.Hint | None]) -> Any:
    """Three layers, each with policies of its own beside the network's.

    The network's are units that sum, and adam. The first layer has tanh units, the
    second its own update (sgd), the third units that halve their sum.
    """
    halved = px.policies.Forward(conn=policies.WeightedSum(), unit=Halved())
    sgd = px.policies.Update(conn=OPTIMIZERS["sgd"].update().conn)
    layers = [
        Dense(5, hint=hints[0], forward=TANH["forward"]),
        Dense(5, hint=hints[1], update=sgd),
        Dense(5, hint=hints[2], forward=halved),
    ]
    return nets.network(
        nets.chain(*layers), (3, 4), learns=True, optimizer=OPTIMIZERS["adam"]
    )


# `layout=` is how a batch's rows are run. On the CPU "csr" is the generic BCSR
# lowering and "triton" the XLA product; cuSPARSE and the Triton kernel beside a
# tensor product are run by no fast check.
@pytest.mark.parametrize(
    ("batch", "layout"),
    [
        pytest.param(None, "auto", id="one_sample"),
        pytest.param(6, "edge_list", id="a_batch_by_edge_list"),
        pytest.param(6, "csr", id="a_batch_by_csr"),
        pytest.param(6, "triton", id="a_batch_by_triton"),
        pytest.param(6, "auto", id="a_batch_by_the_engines_choice"),
    ],
)
@pytest.mark.parametrize(
    "which",
    [
        pytest.param((1,), id="a_product_between_rows"),
        pytest.param((0, 2), id="rows_between_products"),
        pytest.param((0, 1, 2), id="all_products"),
    ],
)
def test_a_network_that_mixes_formats_and_policies_trains_as_it_does_on_rows(
    which: tuple[int, ...], batch: int | None, layout: str
) -> None:
    lead = () if batch is None else (batch,)
    x, t = sample(*lead, 3, 4), sample(*lead, 3, 5)

    mixed, rows = own_policies(hinted(which, DENSE)), own_policies([None] * 3)
    got = nets.Run(mixed, batch=batch, layout=layout).step(x, t, 4)
    want = nets.Run(rows, batch=batch, layout="edge_list").step(x, t, 4)

    same_training(got, want)


class PullBySource(px.policies.UpdateConnPolicy):
    """A step that reads the connection's source: its id scales a pull to zero."""

    product_of = (GRAD, px.ACTIVATION)

    def contribution(
        self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: None
    ) -> Any:
        return u[GRAD, dst] * u[px.ACTIVATION, src]

    def step(self, c: Any, cid: Any, g: None, total: Any) -> px.ConnWrite:
        pull = 0.0005 * c[px.FROM_ID, cid].astype(jnp.float32) * c[px.WEIGHT, cid]
        return px.ConnWrite.of((px.WEIGHT, c[px.WEIGHT, cid] - 0.05 * total - pull))


def test_an_update_reads_the_ends_of_a_connection_in_a_tensor_product() -> None:
    # A tensor product has no rows, and so no stored ends: they are still read.
    def net(hint: px.Hint | None) -> Any:
        update = px.policies.Update(conn=PullBySource())
        layers = [Dense(n, bias=False, hint=hint, update=update) for n in (5, 2)]
        return nets.network(nets.chain(*layers), (4,), learns=True, optimizer=None)

    x, t = sample(4), sample(2)

    same_training(nets.Run(net(DENSE)).step(x, t, 4), nets.Run(net(None)).step(x, t, 4))


def test_adam_on_a_tensor_product_the_size_of_an_mnist_layer_equals_optax() -> None:
    optax = pytest.importorskip("optax")
    w0 = (sample(10, 784) * 0.05).astype(np.float32)
    x, t = sample(8, 784), sample(8, 10)
    layer = Dense(10, bias=False, init=px.init.array(w0), hint=DENSE)
    net = nets.network(
        nets.chain(layer), (784,), learns=True, optimizer=OPTIMIZERS["adam"]
    )

    def loss(w: Any) -> Any:
        return jnp.mean(0.5 * jnp.sum((x @ w.T - t) ** 2, axis=-1))

    reference = optax.adam(0.01)
    w = jnp.asarray(w0)
    held = reference.init(w)
    for _ in range(4):
        updates, held = reference.update(jax.grad(loss)(w), held)
        w = optax.apply_updates(w, updates)

    trained = nets.Run(net, batch=8).step(x, t, 4).layer("fc0")
    np.testing.assert_allclose(trained["weight"], w, rtol=1e-4, atol=1e-6)


# --------------------------------------------------------------------------- #
# What is refused, and what the user is told
# --------------------------------------------------------------------------- #
class Undeclared(policies.WeightedSum):
    """The same `map`, which the engine cannot see into."""

    linear_input = None


class SendGradUndeclared(policies.SendGrad):
    linear_input = None


class KeepLargest(policies.KeepGrad):
    combine = px.monoid.max_


class TakesLargest(PullBySource):
    combine = px.monoid.max_


class Kills(PullBySource):
    def step(self, c: Any, cid: Any, g: None, total: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.DEAD, total > 0.0))


class Heavy(px.policies.PruneConnPolicy):
    def predicate(self, u: Any, c: Any, cid: Any, g: None) -> Any:
        return c[px.WEIGHT, cid] > 100.0


def product(**declared: Any) -> Callable[[], Any]:
    """Build inputs -> `fc0`, a tensor product: `declared` is the layer's, but for
    `forward`, `backward` and `config`, which are the network's.
    """
    of_network = {
        name: declared.pop(name)
        for name in ("forward", "backward", "config")
        if name in declared
    }

    def build() -> Any:
        fc = Dense(3, bias=False, hint=DENSE, **declared)
        net = nets.network(
            nets.chain(fc), (4,), learns=True, optimizer=None, **of_network
        )
        return net.build(KEY)

    return build


def unchecked_hint(given: object) -> Callable[[], Any]:
    """`Dense(3, hint=given)` past the run-time type checker: see `read.check_hint`."""
    return lambda: read.check_hint("Dense", given)


def format_that_is_not_a_format() -> px.Hint:
    hint = object.__new__(px.Hint)  # past the type checker, as an unchecked user is
    object.__setattr__(hint, "format", "dense")
    return hint


def one_layer(fc: Dense, shape: tuple[int, ...] = (4,)) -> Callable[[], Any]:
    return lambda: traced(fc, shape)


def a_layer_used_wrongly(call: Callable[[Any, Any, Any], Any]) -> Callable[[], Any]:
    """Trace a topology with one layer, `fc`, that is `call(module, x, stray)`."""
    stray = Dense(2)
    module = support.topology(lambda m, x: call(m, x, stray), fc=Dense(4))
    return lambda: pxl.trace(module, {"x": (4,)})


def a_layer_called_after_its_trace_returned() -> None:
    module = TwoLayers()
    pxl.trace(module, {"x": (4,)})
    module.out(module.h)


REFUSED: list[tuple[str, Callable[[], Any], type[Exception], str | None]] = [
    # ---- a hint ----
    (
        "a_hint_that_is_not_a_hint",
        unchecked_hint(px.Format.DENSE),
        BuildError,
        r"Dense\(hint=\.\.\.\) takes a px\.Hint",
    ),
    (
        "a_hint_whose_format_is_not_a_format",
        unchecked_hint(format_that_is_not_a_format()),
        BuildError,
        r"takes a px\.Format.*got 'dense'",
    ),
    # ---- a layer that cannot be run as a tensor product ----
    (
        "a_forward_policy_that_declares_no_product",
        product(forward=px.policies.Forward(conn=Undeclared(), unit=policies.Sum())),
        BuildError,
        r"fc0\.weight is hinted px\.Format\.DENSE.*does not declare",
    ),
    (
        "units_that_do_not_sum",
        product(
            forward=px.policies.Forward(
                conn=policies.WeightedSum(), unit=policies.Max()
            )
        ),
        BuildError,
        r"fc0\.weight .* do not combine .*px\.monoid\.sum_",
    ),
    (
        "a_backward_policy_that_declares_no_product",
        product(
            backward=px.policies.Backward(
                conn=SendGradUndeclared(), unit=policies.KeepGrad()
            )
        ),
        BuildError,
        r"fc0\.weight .* backward policy SendGradUndeclared does not declare",
    ),
    (
        "units_that_do_not_sum_going_backward",
        product(
            backward=px.policies.Backward(conn=policies.SendGrad(), unit=KeepLargest())
        ),
        BuildError,
        r"fc0\.weight .* backward pass do not combine",
    ),
    (
        "an_update_that_declares_no_product",
        product(update=px.policies.Update(conn=policies.Halve())),
        BuildError,
        r"fc0\.weight .* update policy Halve does not declare `product_of`",
    ),
    (
        "an_update_that_does_not_sum",
        product(update=px.policies.Update(conn=TakesLargest())),
        BuildError,
        r"fc0\.weight .* update policy TakesLargest does not combine",
    ),
    (
        "an_update_that_writes_a_connections_liveness",
        product(update=px.policies.Update(conn=Kills())),
        BuildError,
        r"fc0\.weight .* update policy Kills writes dead",
    ),
    (
        "pruning_a_tensor_product_that_shares_its_weights",
        product(shared=True, prune=px.policies.Prune(conn=Heavy())),
        BuildError,
        r"fc0\.weight .* has the prune policy Heavy; pruning in a dense layer is "
        r"built only for a layer in which every connection has its own weight",
    ),
    (
        "a_capacity_on_a_tensor_product",
        product(capacity=40),
        BuildError,
        r"fc0\.weight .* capacity=40.*no connection slots",
    ),
    (
        "a_tensor_product_under_pipeline_propagation",
        product(config=px.Config(propagation=px.Propagation.PIPELINE)),
        BuildError,
        r"fc0\.weight .* pipeline propagation",
    ),
    # ---- a `Dense` layer, in any format ----
    (
        "a_capacity_below_the_layers_weights",
        one_layer(Dense(3, capacity=5)),
        BuildError,
        r"fc\.weight creates 12 .* capacity=5",
    ),
    (
        "a_negative_capacity",
        lambda: Dense(3, capacity=-1),
        BuildError,
        r"Dense\(capacity=\.\.\.\).*negative",
    ),
    ("no_features", lambda: Dense(0), ValueError, "at least 1"),
    # No message: the run-time type checker raises its own TypeError first.
    ("features_that_are_not_an_integer", lambda: Dense(True), TypeError, None),
    ("an_input_with_no_axes", one_layer(Dense(3), ()), ShapeError, "last axis"),
    (
        "a_last_axis_of_length_zero",
        one_layer(Dense(3), (4, 0)),
        ShapeError,
        "at least one source",
    ),
    (
        "a_layer_called_twice",
        a_layer_used_wrongly(lambda m, x, stray: m.fc(m.fc(x))),
        NotImplementedError,
        "Dense at fc .* second time",
    ),
    (
        "a_layer_that_is_not_in_the_topology",
        a_layer_used_wrongly(lambda m, x, stray: stray(m.fc(x))),
        BuildError,
        "not part of the topology",
    ),
    (
        "a_layer_called_after_its_trace_returned",
        a_layer_called_after_its_trace_returned,
        BuildError,
        "finished",
    ),
]


@pytest.mark.filterwarnings("ignore:.*declares linear_input:UserWarning")
@pytest.mark.parametrize(
    ("declare", "error", "message"),
    [pytest.param(*row[1:], id=row[0]) for row in REFUSED],
)
def test_a_declaration_that_cannot_be_built_is_refused_with_its_reason(
    declare: Callable[[], Any], error: type[Exception], message: str | None
) -> None:
    with pytest.raises(error, match=message):
        declare()
