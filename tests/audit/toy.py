"""The toy network of the audit tests.

    5 inputs -> first (4, tanh) -> middle (3, tanh) -> head (2, linear)

No bias, squared error, SGD. The middle layer is the one under test: it takes the
DeepR step (the gradient step with a pull toward zero), prunes a weight that changed
sign and, where a test says so, grows random pairs of its own back at zero.

`three_layers` is the same three layers with nothing declared on them, for a test
that declares what it is about. The policies every network shares are in
`policies.py`, the network class and the runner in `nets.py`, and the readers in
`read.py`; their names are also this module's, so that `toy.Sum` and `toy.layer`
read as they did before those modules were split off.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

import plastax as px
import plastax.layers as pxl

from . import nets
from .nets import DENSE as DENSE
from .nets import KEY as KEY
from .nets import LR as LR
from .policies import GRAD as GRAD
from .policies import SEED as SEED
from .policies import KeepGrad as KeepGrad
from .policies import RandomRegrow as RandomRegrow
from .policies import SendGrad as SendGrad
from .policies import SquaredError as SquaredError
from .policies import Sum as Sum
from .policies import TanhGrad as TanhGrad
from .policies import TanhOfSum as TanhOfSum
from .policies import WeightedSum as WeightedSum
from .policies import tanh_units
from .read import layer as layer
from .read import mask_of as mask_of

STEPS = 30
L1 = 1.0  # a strong pull toward zero, so that weights cross it within a few steps

N_IN = 5
X = jnp.asarray(np.random.default_rng(0).normal(size=N_IN), jnp.float32)
TARGET = jnp.asarray([0.5, -1.0], jnp.float32)
# Destinations by sources.
W1 = np.random.default_rng(1).normal(size=(4, N_IN)).astype(np.float32)
W2 = np.random.default_rng(2).normal(size=(3, 4)).astype(np.float32)
W3 = np.random.default_rng(3).normal(size=(2, 3)).astype(np.float32)

CROSSED = px.ConnField[np.bool_]("crossed")


# --------------------------------------------------------------------------- #
# The middle layer's rule
# --------------------------------------------------------------------------- #
class DeepR(px.policies.UpdateConnPolicy):
    """The gradient step with a pull toward zero; notes a weight that changed sign."""

    product_of = (GRAD, px.ACTIVATION)  # what a dense layer totals as one product

    def contribution(
        self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: None
    ) -> Any:
        return u[GRAD, dst] * u[px.ACTIVATION, src]

    def step(self, c: Any, cid: Any, g: None, total: Any) -> px.ConnWrite:
        w = c[px.WEIGHT, cid]
        new = w - LR * (total + L1 * jnp.sign(w))
        return px.ConnWrite.of((px.WEIGHT, new), (CROSSED, w * new < 0.0))


class SignCrossed(px.policies.PruneConnPolicy):
    def predicate(self, u: Any, c: Any, cid: Any, g: None) -> Any:
        return c[CROSSED, cid]


# --------------------------------------------------------------------------- #
# The network
# --------------------------------------------------------------------------- #
def three_layers(
    first: dict[str, Any] | None = None,
    middle: dict[str, Any] | None = None,
    head: dict[str, Any] | None = None,
    *,
    bias: bool = False,
    drawn: bool = False,
) -> pxl.Module:
    """The toy's topology: first (4) -> middle (3) -> head (2), each a `Dense`.

    Args:
        first: Keywords of the first layer.
        middle: Keywords of the middle layer.
        head: Keywords of the head.
        bias: Whether the three layers have a bias.
        drawn: Whether the weights are drawn by the layers' own initializer. They
            are `W1`, `W2` and `W3` otherwise.

    Returns:
        The topology, for `nets.network(toy.three_layers(), (toy.N_IN,))`.
    """

    def dense(features: int, weights: np.ndarray, given: dict[str, Any] | None) -> Any:
        start = {} if drawn else {"init": px.init.array(weights)}
        return pxl.Dense(features, **{"bias": bias, **start, **(given or {})})

    class ThreeLayers(pxl.Module):
        def setup(self) -> None:
            self.first = dense(4, W1, first)
            self.middle = dense(3, W2, middle)
            self.head = dense(2, W3, head)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.head(self.middle(self.first(x)))

    return ThreeLayers()


def network(
    middle: px.Hint | None = None,
    around: px.Hint | None = None,
    *,
    prune: str | None = "layer",
    grow: Any = None,
    where: Any = None,
) -> type[px.Network[None]]:
    """The toy.

    Args:
        middle: The middle layer's hint: None for rows, `DENSE` for a tensor product.
        around: The hint of the two layers beside it.
        prune: Where the pruning is declared: on the middle "layer", on the
            "network" (the middle layer inherits it), or None for no pruning.
        grow: The middle layer's growth rule, or None.
        where: The pairs the middle layer starts with, or None for all of them.

    Returns:
        The network class.
    """
    tanh = tanh_units()  # one pair of unit halves, over both hidden layers
    rule: dict[str, Any] = {"update": px.policies.Update(conn=DeepR())}
    if prune == "layer":
        rule["prune"] = px.policies.Prune(conn=SignCrossed())
    if grow is not None:
        rule["grow"] = px.policies.Grow(conn=grow)
    topology = three_layers(
        first={"hint": around, **tanh},
        middle={"hint": middle, "where": where, **tanh, **rule},
        head={"hint": around},
    )
    of_network: dict[str, Any] = {"extra_conn_fields": (CROSSED,)}
    if prune == "network":
        of_network["prune"] = px.policies.Prune(conn=SignCrossed())
    return nets.network(topology, (N_IN,), learns=True, **of_network)


def one_layer(
    where: Any = None, *, n_in: int | tuple[int, ...] = 4, **layer: Any
) -> type[px.Network[None]]:
    """Inputs -> `only`, a `Dense(3, bias=False, where=where, **layer)` that sums."""
    only = pxl.Dense(3, bias=False, where=where, **layer)
    shape = n_in if isinstance(n_in, tuple) else (n_in,)
    return nets.network(nets.chain(only=only), shape)


class Trained:
    """The toy trained for `STEPS` steps, with its middle layer read after each.

    Attributes:
        losses: The loss of each step.
        grown: How many connections each step grew.
        middle: The middle layer after each step, as `layer` gives it.
    """

    def __init__(self, net: type[px.Network[None]], batch: int | None = None) -> None:
        run = nets.Run(net, batch=batch)
        self.middle: list[dict[str, np.ndarray]] = []
        for _ in range(STEPS):
            run.step(X, TARGET)
            self.middle.append(run.layer("middle", "first", CROSSED))
        self.losses, self.grown = run.losses, run.grown
