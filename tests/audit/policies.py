"""The policies the audit tests share, each written out in full.

A network of the audit tests is weighted sums into units that sum, trained on a
squared error: `WeightedSum` and `Sum` going forward, `SendGrad` and `KeepGrad` going
backward, `SquaredError`. A unit that is not linear replaces the two unit halves
(`tanh_units`, `relu_units`). The rest are the small rules a test gives a layer to see
a phase happen: an update that halves or marks, a predicate that removes what is
negative, a growth rule that proposes at random.

A test's arithmetic can be checked against this file alone. A policy that one test
file needs stays in that file.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

import plastax as px

GRAD = px.UnitField[np.float32]("grad")  # dL/d(pre-activation), left by a backward pass
SEED = px.UnitField[np.float32]("seed")  # dL/d(output), written by the loss
STEPS = px.ConnField[np.int32]("steps")  # how many times `step` ran for the weight
LAST = px.ConnField[np.float32]("last")  # the last total `step` was given


# --------------------------------------------------------------------------- #
# The forward pass
# --------------------------------------------------------------------------- #
class WeightedSum(px.policies.ForwardConnPolicy):
    linear_input = px.ACTIVATION  # `map` is weight * activation

    def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]


class Sum(px.policies.ForwardUnitPolicy):
    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


class Max(px.policies.ForwardUnitPolicy):
    """A unit that takes the largest of what arrives, where the others add."""

    combine = px.monoid.max_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


class TanhOfSum(px.policies.ForwardUnitPolicy):
    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, jnp.tanh(acc)))


class ReluOfSum(px.policies.ForwardUnitPolicy):
    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, jnp.maximum(acc, 0.0)))


# --------------------------------------------------------------------------- #
# The backward pass and the loss
# --------------------------------------------------------------------------- #
class SendGrad(px.policies.BackwardConnPolicy):
    linear_input = GRAD

    def map(self, u: Any, src: Any, dst: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[GRAD, dst]


class KeepGrad(px.policies.BackwardUnitPolicy):
    """The gradient of a linear unit: what arrives, and its seed where it is an
    output.
    """

    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((GRAD, acc + u[SEED, i]))


class TanhGrad(px.policies.BackwardUnitPolicy):
    """dL/d(pre-activation) of a tanh unit, from its activation."""

    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        slope = 1.0 - u[px.ACTIVATION, i] ** 2
        return px.UnitWrite.of((GRAD, (acc + u[SEED, i]) * slope))


class ReluGrad(px.policies.BackwardUnitPolicy):
    """dL/d(pre-activation) of a relu unit, from its activation."""

    combine = px.monoid.sum_

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        on = (u[px.ACTIVATION, i] > 0.0).astype(jnp.float32)
        return px.UnitWrite.of((GRAD, (acc + u[SEED, i]) * on))


class SquaredError(px.policies.LossPolicy):
    """0.5 * sum((output - target)^2), so the seed at an output is output - target."""

    seed_field = SEED

    def calculate_loss(
        self, u: Any, outputs: Any, targets: Any, g: Any
    ) -> tuple[Any, Any]:
        diff = u.gather(px.ACTIVATION, outputs) - targets
        return 0.5 * jnp.sum(diff * diff), diff


def tanh_units(*, whole: bool = False) -> dict[str, Any]:
    """Layer keywords: units that are the tanh of their sum, going both ways.

    The connection halves are left to the network. With `whole` they are named too
    (`WeightedSum`, `SendGrad`), as the passes of a network must be.
    """
    conn = {"conn": WeightedSum()}, {"conn": SendGrad()}
    forward, backward = conn if whole else ({}, {})
    return {
        "forward": px.policies.Forward(unit=TanhOfSum(), **forward),
        "backward": px.policies.Backward(unit=TanhGrad(), **backward),
    }


def relu_units(*, whole: bool = False) -> dict[str, Any]:
    """Layer keywords: units that are the relu of their sum. See `tanh_units`."""
    conn = {"conn": WeightedSum()}, {"conn": SendGrad()}
    forward, backward = conn if whole else ({}, {})
    return {
        "forward": px.policies.Forward(unit=ReluOfSum(), **forward),
        "backward": px.policies.Backward(unit=ReluGrad(), **backward),
    }


# --------------------------------------------------------------------------- #
# Updates. None is a gradient rule, so that what ran shows in the state.
# --------------------------------------------------------------------------- #
class Accumulate(px.policies.UpdateConnPolicy):
    """w <- w + (the source activations of the weight's uses, combined).

    Counts its steps in `STEPS` and keeps the total it was given in `LAST`: the
    network lists both in `extra_conn_fields`.
    """

    def contribution(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return u[px.ACTIVATION, src]

    def step(self, c: Any, cid: Any, g: Any, total: Any) -> px.ConnWrite:
        return px.ConnWrite.of(
            (px.WEIGHT, c[px.WEIGHT, cid] + total),
            (STEPS, c[STEPS, cid] + 1),
            (LAST, total),
        )


class Halve(px.policies.UpdateConnPolicy):
    """Every weight it is run for is halved."""

    factor = 0.5

    def contribution(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return jnp.float32(0.0)  # this rule needs nothing from its units

    def step(self, c: Any, cid: Any, g: Any, total: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, self.factor * c[px.WEIGHT, cid]))


class Marks(px.policies.UpdateConnPolicy):
    """A connection update that writes what a test gives it: `Marks((MARK, 9.0))`."""

    def __init__(self, *pairs: tuple[px.ConnField[Any], Any]) -> None:
        self.pairs = pairs

    def contribution(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return jnp.float32(0.0)  # this rule needs nothing from its units

    def step(self, c: Any, cid: Any, g: Any, total: Any) -> px.ConnWrite:
        return px.ConnWrite.of(*self.pairs)


class Writes(px.policies.UpdateUnitPolicy):
    """A unit update that writes what a test gives it: `Writes((SEEN, 0.0))`."""

    def __init__(self, *pairs: tuple[px.UnitField[Any], Any]) -> None:
        self.pairs = pairs

    def update(self, u: Any, i: Any, g: Any) -> px.UnitWrite:
        return px.UnitWrite.of(*self.pairs)


# --------------------------------------------------------------------------- #
# Pruning
# --------------------------------------------------------------------------- #
class Negative(px.policies.PruneConnPolicy):
    """Prunes a connection whose weight is negative."""

    def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] < 0.0


class Positive(px.policies.PruneConnPolicy):
    """Prunes a connection whose weight is positive."""

    def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] > 0.0


class Heavier:
    """Removes a shared weight above a threshold, at every use. It is given no units."""

    per = "weight"

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    def predicate(self, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] > self.threshold


class Every(px.policies.PruneUnitPolicy):
    """Selects every unit it is asked about."""

    def predicate(self, u: Any, i: Any, g: Any) -> Any:
        return jnp.bool_(True)


class Never(px.policies.PruneUnitPolicy):
    """Selects no unit."""

    def predicate(self, u: Any, i: Any, g: Any) -> Any:
        return jnp.bool_(False)


# --------------------------------------------------------------------------- #
# Growth
# --------------------------------------------------------------------------- #
class RandomRegrow(px.policies.ProposeAddConnPolicy):
    """DeepR's regrowth: random pairs of the layer it does not have, at zero."""

    proposer = "per_layer"
    proposals_per_proposer = 8
    on_overflow = "drop"
    dedupe_live = True
    dedupe_step = True

    def propose(self, u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
        return px.policies.Proposal(
            layer.random_source(rng), layer.random_destination(rng), rng.uniform()
        )

    def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))


class Scores:
    """A layer's rule that scores: every pair scores the same, two are taken a step.

    A plain class, with every attribute its own: a test of what is refused rebuilds
    it attribute by attribute.
    """

    on_overflow = "drop"
    max_new_per_step = 2

    def score(self, u: Any, src: Any, dst: Any, g: Any) -> Any:
        return jnp.float32(1.0)

    def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))


class Anywhere(px.policies.ScoreAddConnPolicy):
    """Growth declared on the network: any two units, deeper only."""

    max_new_per_level = 1

    def score(self, u: Any, src: Any, dst: Any, g: Any) -> Any:
        return jnp.where(u[px.LEVEL, dst] > u[px.LEVEL, src], 1.0, -jnp.inf)

    def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))
