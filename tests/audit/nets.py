"""How an audit test makes a network and runs it.

    net = nets.network(nets.chain(fc=nets.dense(W34)), (4,))
    run = nets.Run(net).step(X4)
    run.outputs, run.layer("fc")["weight"]

`network` is weighted sums into units that sum, over any topology; `learns=True` adds
the backward pass, a squared error and SGD. `chain` is layers one after another. `Run`
builds a network, steps it and reads it. The policies are those of `policies.py` and
the readers those of `read.py`.

The three-layer toy and its weights are in `toy.py`. The small data here is the pair
of layers the design document's examples use: 4 inputs -> 3 units -> 2 units.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import plastax as px
import plastax.layers as pxl

from . import read
from .policies import GRAD, SEED, KeepGrad, SendGrad, SquaredError, Sum, WeightedSum

KEY = jax.random.key(0)
DENSE = px.Hint(format=px.Format.DENSE)  # a layer run as one tensor product
ROWS = px.Hint(format=px.Format.COO)  # a layer told to be stored as rows
LR = 0.05

# 4 inputs -> 3 units -> 2 units. Destinations by sources; `W34` has five negative
# weights and `W23` two.
X4 = np.array([1.0, -2.0, 3.0, 0.5], np.float32)
T2 = np.array([0.5, -1.0], np.float32)
W34 = (np.arange(12, dtype=np.float32).reshape(3, 4) - 5.0) / 10.0
W23 = np.array([[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]], np.float32)


# --------------------------------------------------------------------------- #
# Making a network
# --------------------------------------------------------------------------- #
def dense(weights: np.ndarray, **layer: Any) -> pxl.Dense:
    """A `Dense` layer with no bias that starts with the given weights.

    `weights` is destinations by sources, so it has a unit for each of its rows.
    """
    features = weights.shape[-2]
    return pxl.Dense(features, **{"bias": False, **layer}, init=px.init.array(weights))


def chain(*layers: Any, **named: Any) -> pxl.Module:
    """A topology of layers one after another.

    Layers given by position are named `fc0`, `fc1`, and so on; layers given by
    keyword keep their names and come after them.
    """
    every = {**{f"fc{k}": layer for k, layer in enumerate(layers)}, **named}

    class Chain(pxl.Module):
        def setup(self) -> None:
            for name, layer in every.items():
                setattr(self, name, layer)

        def __call__(self, x: pxl.Units) -> pxl.Units:
            for name in every:
                x = getattr(self, name)(x)
            return x

    return Chain()


def network(
    topology: pxl.Module,
    shape: tuple[int, ...],
    *,
    learns: bool = False,
    **attributes: Any,
) -> type[px.Network[Any]]:
    """A network class named `Net`: weighted sums into units that sum.

    Args:
        topology: The network's topology.
        shape: The shape of its input.
        learns: Whether it goes backward and is trained: `SendGrad` and `KeepGrad`,
            a squared error, SGD at `LR`, and the unit fields `GRAD` and `SEED`.
            Without it the network only runs forward.
        **attributes: Attributes of the network class, which replace any of this.

    Returns:
        The network class.
    """
    declared: dict[str, Any] = {
        "topology": topology,
        "input_shape": shape,
        "forward": px.policies.Forward(conn=WeightedSum(), unit=Sum()),
        # Read by a batched step only: how the samples' unit fields become one.
        "batch_reduction": px.policies.MeanFloatFirstRest(),
    }
    if learns:
        declared.update(
            backward=px.policies.Backward(conn=SendGrad(), unit=KeepGrad()),
            loss=SquaredError(),
            optimizer=px.optim.sgd(LR, GRAD),
            extra_unit_fields=(GRAD, SEED),
        )
    return type("Net", (px.Network,), {**declared, **attributes})


# --------------------------------------------------------------------------- #
# Running a network
# --------------------------------------------------------------------------- #
def inputs(x: Any, target: Any = None, batch: int | None = None) -> px.StepInputs:
    """What a step is given: one sample, or `batch` copies of it."""
    if batch is not None:
        x = np.stack([np.asarray(x)] * batch)
        target = None if target is None else np.stack([np.asarray(target)] * batch)
    return px.StepInputs(
        inputs=jnp.asarray(x), targets=None if target is None else jnp.asarray(target)
    )


class Run:
    """A network built and stepped, and read after any step.

    A step consumes the state it is given, so a `Run` holds the one state there is.

    Attributes:
        net: The network class.
        static: What `net.build` returned beside the state.
        state: The state after the last step.
        losses: The loss of each step (its mean over a batch; 0 with no loss).
        grown: How many connections each step grew.
        overflowed: Whether each step's growth asked for more room than there was.
        outputs: The outputs of the last step, or None: a batched step keeps none.
    """

    def __init__(
        self,
        net: type[px.Network[Any]],
        *,
        batch: int | None = None,
        globals: Any = None,
        key: Any = KEY,
        **how: Any,
    ) -> None:
        """Build `net` with `key` and compile its step.

        `batch` is the step's batch size and `how` what else `px.make_step` is
        given (`layout=`, `growth=`). `globals` is the network's global state.
        """
        self.net = net
        self.static, self.state = net.build(key, globals=globals)
        self._batch = batch
        how = {"outputs": batch is None, **how}
        self._step = px.make_step(net, self.static, batch_size=batch, **how)
        self.losses: list[float] = []
        self.grown: list[int] = []
        self.overflowed: list[bool] = []
        self.outputs: np.ndarray | None = None

    def step(self, x: Any, target: Any = None, times: int = 1) -> Run:
        """Step `times` times on the same input, and return this run.

        In a batched run one sample is repeated to fill the batch; an array that
        already has the batch's axis is used as it is.
        """
        one_sample = np.ndim(x) == len(self.static.input_shape)
        given = inputs(x, target, self._batch if one_sample else None)
        for _ in range(times):
            result = self._step(self.state, given)
            self.state = result.state
            self.losses.append(float(np.mean(result.loss)))
            self.grown.append(int(self.state.grown))
            self.overflowed.append(bool(np.any(result.overflow)))
            if result.outputs is not None:
                self.outputs = np.asarray(result.outputs)
        return self

    # ---- reading: the functions of `read.py`, on the state as it is now ----
    @property
    def built(self) -> tuple[Any, Any]:
        """`(static, state)`, as `px.inspect` and `read` take them."""
        return self.static, self.state

    def layer(
        self, name: str, after: str | None = None, *fields: px.ConnField[Any]
    ) -> dict[str, np.ndarray]:
        return read.layer(self.net, *self.built, name, after, *fields)

    def units(
        self, path: str | None = None, field: px.UnitField[Any] = px.ACTIVATION
    ) -> np.ndarray:
        return read.units(self.net, *self.built, path, field)

    def conns(self, path: str, field: px.ConnField[Any] = px.WEIGHT) -> np.ndarray:
        return read.conns(self.net, *self.built, path, field)

    def pairs(self, path: str) -> list[tuple[int, int]]:
        return read.pairs(self.net, *self.built, path)


def outputs(
    net: type[px.Network[Any]], x: Any, target: Any = None, steps: int = 1
) -> np.ndarray:
    """What the forward pass of the last of `steps` steps gave, from a fresh build."""
    out = Run(net).step(x, target, steps).outputs
    assert out is not None
    return out
