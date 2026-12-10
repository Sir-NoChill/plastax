"""Domain: the forward pass. The specification of what is not built.

The rule is that of `tests/audit/test_forward.py`: the outputs of a step are the
arithmetic of the layers written out in numpy. These tests state it for what does
not exist yet, and each is marked `not_built` with the pieces it waits for:
`px.Config` and `px.policies.SumThenActivate` (a network declared with a
configuration and the default weighted sum), `px.activations`, `px.UnitsRef` (a name
for a layer's units, to read their fields), `px.policies.PassThroughBackward` and
`px.policies.GRAD`. Accumulators that are not one sum also wait for fields declared
on a policy.

The numpy arithmetic, the grids and the weights are those of the built file. Weights
are given through the layers' initializers, so every expected value is written in the
test.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import plastax as px
from plastax.layers import Conv, Dense, MaxPool

from .. import support
from ..nets import W23, W34, X4
from ..test_forward import GRID, at, convolved, data, f32, pooled, tied

# --------------------------------------------------------------------------- #
# Dense: a matrix product
# --------------------------------------------------------------------------- #
# (what the topology does to its input, its layers, the input, the outputs). The
# layers are made in the test, since some of what they name is not built.
MATRIX_PRODUCTS: dict[str, tuple[Callable[..., Any], Callable[[], Any], Any, Any]] = {
    "one_layer": (
        lambda m, x: m.fc(x),
        lambda: {"fc": Dense(3, bias=False, init=px.init.array(W34))},
        X4,
        W34 @ X4,
    ),
    "an_activation_on_each_unit": (
        lambda m, x: px.activations.relu(m.fc(x)),
        lambda: {"fc": Dense(3, bias=False, init=px.init.array(W34))},
        X4,
        np.maximum(W34 @ X4, 0.0),
    ),
    # Sorted topologically, a signal crosses every layer in one step.
    "two_layers_in_one_step": (
        lambda m, x: m.fc2(px.activations.tanh(m.fc1(x))),
        lambda: {
            "fc1": Dense(3, bias=False, init=px.init.array(W34)),
            "fc2": Dense(2, bias=False, init=px.init.array(W23)),
        },
        X4,
        W23 @ np.tanh(W34 @ X4),
    ),
    "a_bias": (
        lambda m, x: m.fc(x),
        lambda: {
            "fc": Dense(
                3, bias=True, init=px.init.array(W34), bias_init=px.init.constant(0.5)
            )
        },
        X4,
        W34 @ X4 + 0.5,
    ),
    "shared_weights_at_every_position": (
        lambda m, x: m.fc(x),
        lambda: {"fc": Dense(3, shared=True, bias=False, init=px.init.array(W34))},
        np.stack([X4, 2 * X4, -X4]),
        np.stack([X4, 2 * X4, -X4]) @ W34.T,
    ),
    "a_grid_flattened_first": (
        lambda m, x: m.fc(x.flatten()),
        lambda: {"fc": Dense(3, bias=False, init=px.init.array(W34))},
        X4.reshape(2, 2),
        W34 @ X4,
    ),
}


@pytest.mark.not_built("px.Config, px.policies.SumThenActivate, px.activations")
@pytest.mark.parametrize(
    ("call", "layers", "x", "expected"),
    MATRIX_PRODUCTS.values(),
    ids=MATRIX_PRODUCTS.keys(),
)
def test_a_dense_layer_is_a_matrix_product(
    call: Callable[..., Any], layers: Callable[[], Any], x: Any, expected: Any
) -> None:
    net = support.network(support.topology(call, **layers()), input_shape=x.shape)

    support.close(support.Runner(net).predict(x).outputs, expected)


@pytest.mark.not_built("px.Config, px.policies.SumThenActivate")
def test_a_layer_given_pairs_sums_only_what_they_connect() -> None:
    wiring = px.layers.pairs(src=np.array([0, 1, 2, 3]), dst=np.array([0, 0, 1, 1]))
    fc = Dense(2, where=wiring, bias=False, init=px.init.constant(2.0))
    net = support.network(
        support.topology(lambda m, x: m.fc(x), fc=fc), input_shape=(4,)
    )

    out = support.Runner(net).predict(X4).outputs

    support.close(out, [2.0 * (X4[0] + X4[1]), 2.0 * (X4[2] + X4[3])])


@pytest.mark.not_built("px.Config, px.policies.SumThenActivate")
def test_a_sparse_layer_sums_only_its_connections() -> None:
    fc = Dense(
        5, where=px.layers.sparse(fan_in=2), bias=False, init=px.init.constant(1.0)
    )
    net = support.network(
        support.topology(lambda m, x: m.fc(x), fc=fc), input_shape=(4,)
    )
    r = support.Runner(net)

    support.close(r.predict(X4).outputs, r.weights(fc) @ X4)
    assert np.all((r.weights(fc) != 0).sum(axis=1) == 2)


# --------------------------------------------------------------------------- #
# Accumulators: what passes from a connection's `map` to a unit's `apply`
# --------------------------------------------------------------------------- #
def accumulating() -> dict[str, Any]:
    """Policies whose accumulator is not one sum. Made in a test: fields declared
    on a policy are not built.
    """

    @px.policy
    class ValueAndCount(px.policies.ForwardConnPolicy):
        """Contributes (weighted value, 1)."""

        def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
            a = u[px.ACTIVATION, src]
            return (c[px.WEIGHT, cid] * a, a * 0.0 + 1.0)

    @px.policy
    class Mean(px.policies.ForwardUnitPolicy):
        """Outputs the mean of its inputs' weighted values; keeps both sums."""

        combine = (px.monoid.sum_, px.monoid.sum_)
        total: px.UnitField[f32] = 0.0  # ty: ignore[invalid-assignment]
        count: px.UnitField[f32] = 0.0  # ty: ignore[invalid-assignment]

        def apply(self, u: Any, i: Any, g: Any, acc: Any) -> Any:
            total, count = acc
            return px.UnitWrite.of(
                (px.ACTIVATION, total / count), (self.total, total), (self.count, count)
            )

    @px.policy
    class Largest(px.policies.ForwardUnitPolicy):
        """Outputs the largest of its inputs' weighted values."""

        combine = px.monoid.max_

        def apply(self, u: Any, i: Any, g: Any, acc: Any) -> Any:
            return px.UnitWrite.of((px.ACTIVATION, acc))

    @px.policy
    class WeightAndReader(px.policies.BackwardConnPolicy):
        """Sends back (this connection's weight, 1) to its source."""

        def map(self, u: Any, src: Any, dst: Any, c: Any, cid: Any, g: Any) -> Any:
            w = c[px.WEIGHT, cid]
            return (w, w * 0.0 + 1.0)

    @px.policy
    class Mirror(px.policies.BackwardUnitPolicy):
        """A unit learns the sum of its outgoing weights and how many read it."""

        combine = (px.monoid.sum_, px.monoid.sum_)
        weight_out: px.UnitField[f32] = 0.0  # ty: ignore[invalid-assignment]
        readers: px.UnitField[f32] = 0.0  # ty: ignore[invalid-assignment]

        def apply(self, u: Any, i: Any, g: Any, acc: Any) -> Any:
            return px.UnitWrite.of((self.weight_out, acc[0]), (self.readers, acc[1]))

    return {
        "ValueAndCount": ValueAndCount,
        "Mean": Mean,
        "Largest": Largest,
        "WeightAndReader": WeightAndReader,
        "Mirror": Mirror,
    }


def frozen(forward: Any, *, conn: Any = None) -> dict[str, Any]:
    """Layer keywords: units that reduce with `forward`, connections nothing changes.

    The connections map with `conn` going forward, or as the network's do when it is
    not given. Going backward the units pass through.
    """
    p = px.policies
    halves = {"unit": forward} if conn is None else {"conn": conn, "unit": forward}
    return {
        "forward": p.Forward(**halves),
        "backward": p.Backward(unit=p.PassThroughBackward()),
        **support.fixed(),
    }


@pytest.mark.not_built("px.UnitsRef, px.Config, px.policies.PassThroughBackward")
def test_an_accumulator_may_be_a_struct_of_monoids() -> None:
    own = accumulating()
    mean, out = own["Mean"](), px.UnitsRef("out")
    fc = Dense(
        3,
        bias=False,
        init=px.init.array(W34),
        **frozen(mean, conn=own["ValueAndCount"]()),
    )
    model = support.topology(lambda m, x: m.fc(x).bind(out), fc=fc)
    r = support.Runner(support.network(model, input_shape=(4,)))

    result = r.predict(X4, keep=True)

    support.close(result.outputs, (W34 @ X4) / 4.0)
    support.close(r.field(mean.total, out), W34 @ X4)
    support.close(r.field(mean.count, out), np.full(3, 4.0, f32))


@pytest.mark.not_built("px.Config, px.policies.PassThroughBackward")
def test_layers_with_different_accumulators_share_a_network() -> None:
    # A mean layer (a pair of sums), a summing layer, a max layer and product units.
    own = accumulating()
    w3 = np.array([[1.0, -2.0], [0.5, 3.0]], f32)

    def call(m: Any, x: Any) -> Any:
        largest = m.largest(m.summed(m.mean(x)))
        return largest * largest

    model = support.topology(
        call,
        mean=Dense(
            3,
            bias=False,
            init=px.init.array(W34),
            **frozen(own["Mean"](), conn=own["ValueAndCount"]()),
        ),
        summed=Dense(2, bias=False, init=px.init.array(W23)),
        largest=Dense(
            2, bias=False, init=px.init.array(w3), **frozen(own["Largest"]())
        ),
    )

    out = support.Runner(support.network(model, input_shape=(4,))).predict(X4).outputs

    summed = W23 @ ((W34 @ X4) / 4.0)
    largest = (w3 * summed[None, :]).max(axis=1)
    support.close(out, largest * largest)


@pytest.mark.not_built("px.UnitsRef, px.Config")
def test_a_backward_accumulator_is_reduced_at_the_source() -> None:
    # Each hidden unit collects (weight, 1) from the connections that read it.
    own = accumulating()
    mirror, hidden = own["Mirror"](), px.UnitsRef("hidden")
    fc1 = Dense(
        3,
        bias=False,
        init=px.init.array(W34),
        backward=px.policies.Backward(unit=mirror),
    )
    fc2 = Dense(
        2,
        bias=False,
        init=px.init.array(W23),
        backward=px.policies.Backward(conn=own["WeightAndReader"]()),
        **support.fixed(),
    )
    model = support.topology(
        lambda m, x: m.fc2(m.fc1(x).bind(hidden)), fc1=fc1, fc2=fc2
    )
    r = support.Runner(support.network(model, input_shape=(4,), optimizer=None))

    r.step(X4, np.zeros(2, f32))

    support.close(r.field(mirror.weight_out, hidden), W23.sum(axis=0))
    support.close(r.field(mirror.readers, hidden), np.full(3, 2.0, f32))


@pytest.mark.not_built("px.Config, px.policies.SumThenActivate")
@pytest.mark.open_question(
    "What a unit with no incoming connections is handed. Assumed: the identity of its "
    "monoid, so a sum gives 0, a max gives -inf and a product unit gives 1."
)  # Accepted
@pytest.mark.parametrize(("monoid", "expected"), [("sum", 0.0), ("max", -np.inf)])
def test_a_unit_with_no_incoming_connections_gets_the_identity_of_its_monoid(
    monoid: str, expected: float
) -> None:
    wiring = px.layers.pairs(src=np.array([0, 1]), dst=np.array([0, 0]))
    largest = accumulating()["Largest"]
    forward = px.policies.SumThenActivate() if monoid == "sum" else largest()
    fc = Dense(
        2, where=wiring, bias=False, init=px.init.constant(1.0), **frozen(forward)
    )
    model = support.topology(lambda m, x: m.fc(x), fc=fc)

    out = support.Runner(support.network(model, input_shape=(4,))).predict(X4).outputs

    assert float(out[1]) == expected


# --------------------------------------------------------------------------- #
# Convolution
# --------------------------------------------------------------------------- #
@pytest.mark.not_built("px.Config, px.policies.SumThenActivate")
@pytest.mark.parametrize(
    ("shape", "features", "how"),
    [
        pytest.param((4, 4, 1), 1, {"padding": "same"}, id="same_padding"),
        pytest.param(
            (5, 5, 2), 3, {"stride": 2, "padding": "valid"}, id="strided_two_channels"
        ),
    ],
)
def test_a_convolution_given_shared_is_its_kernel_summed_over_every_window(
    shape: tuple[int, ...], features: int, how: dict[str, Any]
) -> None:
    x, kernel = data(shape, features, (3, 3))
    conv = Conv(features, 3, shared=True, bias=False, init=px.init.array(kernel), **how)
    net = support.network(
        support.topology(lambda m, x: m.conv(x), conv=conv), input_shape=shape
    )

    out = support.Runner(net).predict(x).outputs

    support.close(out, convolved(x, kernel, **how), rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- #
# Max pooling
# --------------------------------------------------------------------------- #
@pytest.mark.not_built("px.UnitsRef, px.Config, px.policies.GRAD")
@pytest.mark.parametrize(
    ("grid", "target", "expected"),
    [
        pytest.param(
            GRID[..., 0],
            [1.0, 2.0, 3.0, 4.0],
            at((4, 4), {(0, 1): 4.0, (1, 2): 7.0, (2, 0): -4.0, (3, 3): 4.0}),
            id="the_input_that_won",
        ),
        pytest.param(
            tied()[..., 0],
            [1.0, 0.0, 0.0, 0.0],
            at((4, 4), {(0, 0): 2.0, (1, 1): 2.0}),
            id="tied_inputs_each_in_full",
        ),
    ],
)
def test_a_pool_given_only_its_window_pools_and_sends_the_gradient_back(
    grid: np.ndarray, target: list[float], expected: np.ndarray
) -> None:
    # The pool is not told the gradient's field: it is the network's.
    cells = px.UnitsRef("cells")
    pre = Dense(16, bias=False, init=px.init.array(np.eye(16, dtype=f32)))

    def call(m: Any, x: Any) -> Any:
        return m.pool(m.pre(x).bind(cells).reshape(4, 4, 1)).flatten()

    model = support.topology(call, pre=pre, pool=MaxPool(2))
    r = support.Runner(support.network(model, input_shape=(16,)))

    result = r.step(grid.reshape(-1), np.asarray(target, f32))

    support.close(result.outputs, pooled(grid[..., None], 2).reshape(-1))
    support.close(r.field(px.policies.GRAD, cells), expected.reshape(-1))
