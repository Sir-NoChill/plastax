"""The loss trait and the shipped losses."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int32

from plastax._types import (
    ACTIVATION,
    UnitField,
)
from plastax.policies._policy import policy
from plastax.policies._shipped import SEED
from plastax.views import UnitView


@runtime_checkable
class LossPolicy[GS](Protocol):
    """Whole-output loss policy: one call sees every output unit.

    `calculate_loss` reads the output units (any field, through the unit view)
    and the targets, and returns the scalar loss together with the gradient
    seed dL/d(output) of every output. The framework writes the seed into the
    unit column the policy declares as `seed_field`, at the output ids only;
    the loss writes nothing else. A whole-output signature is what makes losses
    that couple the outputs expressible, e.g. softmax cross-entropy
    (`SoftmaxCrossEntropyLossPolicy`).

    The backward accumulator is not writable by any policy: it reaches a rule
    only as `BackwardPass.apply`'s `acc` argument, read-only. The backward pass
    picks the seed up from `seed_field` (the output level's own `acc` is the
    identity, since no edge sources from the deepest level).

    Type Args:
        GS: the global state type threaded through the network.

    A loss is written for one group of outputs. A loss with no `axis`, or with
    `axis = None`, sees every output as one group. One that declares `axis` as
    an integer is called once for each group along that axis of the outputs'
    shape (the shape of the handle the topology returns), and the loss of a
    step is the sum over the groups (`whole_output_loss`).

    Attributes:
        seed_field: the float unit column the gradient seed is written to; one
            of the network's unit columns (normally an `extra_unit_fields`
            entry).
    """

    seed_field: UnitField[np.float32]

    def calculate_loss(
        self,
        u: UnitView,
        outputs: Int32[Array, " num_outputs"],
        targets: Float[Array, " num_outputs"],
        g: GS,
    ) -> tuple[Float[Array, ""], Float[Array, " num_outputs"]]:
        """Compute the scalar loss and the gradient seed over every output.

        Args:
            u: the unit view.
            outputs: the output unit ids, in the builder's output order;
                `targets[k]` is the target of unit `outputs[k]`.
            targets: the target value of every output.
            g: the global state.

        Returns:
            A (loss, seed) pair: the scalar loss and the `(num_outputs,)`
            gradient seed, aligned with `outputs`.
        """
        ...


@policy
class SoftmaxCrossEntropyLossPolicy:
    """Softmax over the output activations, cross-entropy against the targets.

    The targets are a distribution over the outputs (one-hot or soft). With
    logits ``a``, ``m = max(a)``, ``z = a - m`` and ``s = sum(exp(z))``:

    - loss ``L = sum(t * (log(s) - z))``, the max-subtracted log-sum-exp form
      of ``-sum(t * log(softmax(a)))``, finite for any finite logits;
    - seed ``dL/da = exp(z) / s - t``, written to `seed`.

    Matches plastax-cpp's `SoftmaxCrossEntropyLossPolicy` operation for operation in
    float32 (max, then the shifted exponentials and their sum, then the
    per-output quotient and the target-weighted log-sum-exp).

    With `axis`, the outputs along that axis of their shape are one group, with a
    softmax of its own, and the loss is the sum over the groups: a topology that
    returns `logits.reshape(tasks, classes)` with `axis=-1` has one softmax for
    each task.

    Attributes:
        seed: the unit field the gradient seed is written to. The network adds it
            to its fields.
        axis: the axis of the outputs' shape a group lies along, or None for one
            group of every output.
    """

    seed: UnitField[np.float32] = SEED
    axis: int | None = None

    @property
    def seed_field(self) -> UnitField[np.float32]:
        """The field the framework writes the seed to: `seed`.

        Returns:
            The field, under the name `LossPolicy` reads.
        """
        return self.seed

    def calculate_loss(
        self,
        u: UnitView,
        outputs: Int32[Array, " num_outputs"],
        targets: Float[Array, " num_outputs"],
        g: object,
    ) -> tuple[Float[Array, ""], Float[Array, " num_outputs"]]:
        """Compute the cross-entropy and the softmax-minus-target seed.

        Args:
            u: the unit view.
            outputs: the output unit ids.
            targets: the target distribution over the outputs.
            g: the global state (unused).

        Returns:
            The (loss, seed) pair.
        """
        del g
        logits = u.gather(ACTIVATION, outputs)
        z = logits - jnp.max(logits)
        shifted = jnp.exp(z)
        total = jnp.sum(shifted)
        seed = shifted / total - targets
        loss = jnp.sum(targets * (jnp.log(total) - z))
        return loss, seed


def group_positions(
    loss: object,
    num_outputs: int,
    output_shape: tuple[int, ...] | None,
    network: str,
    no_shape: str = "it was not built from a topology that returns one handle",
) -> np.ndarray | None:
    """Where each group of a loss's outputs is, among the outputs in their order.

    Args:
        loss: the loss policy; its `axis` is read, and None when it has none.
        num_outputs: how many outputs the network has.
        output_shape: the shape of the handle the topology returned, or None.
        network: the network's name, for the message.
        no_shape: why there is no output shape, for the message.

    Returns:
        None for a loss with no axis: every output is one group. Otherwise a
        `(groups, n)` integer array: row `k` holds the positions, among the
        outputs in row-major order, of the `n` outputs of group `k`.

    Raises:
        BuildError: if the loss has an axis and the outputs have no shape, or
            their shape has no such axis.
    """
    from plastax.layers._module import BuildError  # noqa: PLC0415 - layers import this

    axis = getattr(loss, "axis", None)
    if axis is None:
        return None
    name = type(loss).__name__
    if output_shape is None:
        raise BuildError(
            f"{network} cannot be built. Its loss {name} has axis={axis}, which "
            f"is an axis of the shape of the outputs, and the outputs have no "
            f"shape: {no_shape}. Return one handle in the shape whose axis is "
            f"meant, or give the loss no axis"
        )
    if not isinstance(axis, int) or not -len(output_shape) <= axis < len(output_shape):
        raise BuildError(
            f"{network} cannot be built. Its loss {name} has axis={axis!r}, and "
            f"the outputs have shape {output_shape}, which has no such axis. "
            f"The axis is one of the shape the topology returns: reshape the "
            f"returned handle, or give another axis"
        )
    positions = np.arange(num_outputs, dtype=np.int32).reshape(output_shape)
    return np.moveaxis(positions, axis, -1).reshape(-1, output_shape[axis])


def whole_output_loss[GS](
    loss: LossPolicy[GS], positions: np.ndarray | None
) -> Callable[
    [UnitView, Int32[Array, " num_outputs"], Float[Array, " num_outputs"], GS],
    tuple[Float[Array, ""], Float[Array, " num_outputs"]],
]:
    """A loss over every output, from a loss that may be over groups of them.

    Args:
        loss: the loss policy.
        positions: what `group_positions` returned for it.

    Returns:
        `loss.calculate_loss` itself when the outputs are one group. Otherwise a
        function of the same arguments that calls it once for each group and
        returns the sum of the groups' losses and every output's seed, in the
        order of the outputs.
    """
    if positions is None:
        return loss.calculate_loss
    where = jnp.asarray(positions)
    # The place of each output among the groups' outputs laid end to end.
    back = jnp.asarray(np.argsort(positions.reshape(-1)).astype(np.int32))

    def calculate(
        u: UnitView,
        outputs: Int32[Array, " num_outputs"],
        targets: Float[Array, " num_outputs"],
        g: GS,
    ) -> tuple[Float[Array, ""], Float[Array, " num_outputs"]]:
        values, seeds = jax.vmap(lambda o, t: loss.calculate_loss(u, o, t, g))(
            outputs[where], targets[where]
        )
        return jnp.sum(values), seeds.reshape(-1)[back]

    return calculate
