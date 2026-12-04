"""What every phase module shares.

The phase type, the step's inputs, the scopes of a network's policies, and
small helpers over buckets and batches.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import jax
from jaxtyping import Array, Float

from plastax import monoid
from plastax._types import (
    DEAD,
    UnitField,
)
from plastax.network import Network
from plastax.policies import (
    BatchReductionPolicy,
    Reduction,
)
from plastax.state import (
    Columns,
    NetworkState,
    NetworkStatic,
    Span,
)

if TYPE_CHECKING:
    from plastax.layers._scope import Scopes

# PEP 695 generic alias: lazily evaluated, so the NetworkState/StepInputs
# forward references need no quoting. Every phase also returns a scalar loss
# contribution: globals_ is a fully opaque user pytree (GS may be None,
# plain dict, ...), so the loss phase's reduced scalar has no generic slot
# to land in inside NetworkState; thread it out as a second return so
# make_step can fold it into StepResult.loss (sibling to `overflow`, itself
# a framework-computed, state-external signal) instead of assuming
# globals_ has a loss field. Non-loss phases return 0.0.
type Phase[GS] = Callable[
    [NetworkState[GS], StepInputs], tuple[NetworkState[GS], Float[Array, ""]]
]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class StepInputs:
    """Clamped inputs + targets for one step; fixed pytree structure.

    A network that declares its shapes (`NetworkStatic.input_shape` and
    `output_shape`, set when it is built from a topology) is given both in
    those shapes, and the step flattens them. Any other network takes the
    flat vectors.

    Attributes:
        inputs: the (num_inputs,) values scattered to input unit ids, or the
            values in the declared input shape; with a leading (B,) axis for a
            batched step (make_step's batch_size).
        targets: the (num_outputs,) loss targets, or the targets in the
            declared output shape -- with a leading (B,) axis when batched --
            or None when the net has no loss phase.
    """

    # The two shapes are named apart: with declared shapes the leading axes of
    # the inputs and of the targets are not the same.
    inputs: Float[Array, "*input_shape"]
    targets: Float[Array, "*output_shape"] | None


def phase_scopes(net: type[Network[Any]], static: NetworkStatic) -> Scopes:
    """Where each update and prune policy of a network applies.

    A layer may have its own update or pruning, or none, so a phase is built
    for the one policy of its scope and the runs it applies to, and not for the
    network's own policy alone. See `plastax.layers._scope.scopes`. Cached: the
    answer depends only on the class and the static configuration.

    Args:
        net: the network's trait class.
        static: static network configuration, holding the layout.

    Returns:
        The scope of each phase, None for a phase no element has.
    """
    # A class is hashable, which mypy does not grant a `type[Network[GS]]`.
    key: Any = net
    return _cached_scopes(key, static)


@functools.cache
def _cached_scopes(net: Any, static: NetworkStatic) -> Scopes:
    # Imported here: plastax.layers imports the builder, which imports this
    # module's own dependencies.
    from plastax.layers._scope import scopes

    return scopes(net, static)


def reduce_batch_units(
    policy: BatchReductionPolicy,
    fields: Sequence[UnitField[Any]],
    units_b: Columns,
    units: Columns,
) -> Columns:
    """Reduce batched unit columns `(B, num_units)` to one `(num_units,)` view.

    Each column is reduced by the `Reduction` the policy declares for it:
    MEAN, SUM, or FIRST (sample 0). A column declared NOT_BATCHED, or not
    declared at all, is one no per-sample phase writes (the batched step
    checks this), and keeps its unbatched value from `units`.

    Args:
        policy: the network's batch-reduction policy.
        fields: the network's unit columns (`NetworkStatic.unit_fields`).
        units_b: Unit columns with a leading batch axis.
        units: The unbatched unit columns the batch started from.

    Returns:
        The unbatched unit columns.
    """
    specs = {spec.name: spec for spec in fields}
    out: Columns = {}
    for name, col in units_b.items():
        red = policy.reduction(specs[name])
        if red is Reduction.MEAN:
            out[name] = col.mean(axis=0).astype(col.dtype)
        elif red is Reduction.SUM:
            out[name] = col.sum(axis=0).astype(col.dtype)
        elif red is Reduction.FIRST:
            out[name] = col[0]
        else:
            out[name] = units[name]
    return out


def _store(state: NetworkState[Any]) -> Columns | None:
    """The network's store of shared weights, or None when it has none.

    None, and not an empty store, so that a network with no shared weight is
    traced exactly as one that could not have any.

    Args:
        state: the network's state.

    Returns:
        `state.shared`, or None if it is empty.
    """
    return state.shared or None


def _bucket_spans(
    spans: tuple[tuple[Span, ...], ...] | None, index: int, bucket: Columns
) -> tuple[Span, ...]:
    """The runs of one bucket a connection phase covers.

    Args:
        spans: the phase's spans for every bucket (`ConnScope.spans`), or None
            for every slot.
        index: the bucket.
        bucket: its columns.

    Returns:
        The bucket's runs: the whole bucket as one run when `spans` is None,
        and no run at all for a bucket the phase does not apply in, which then
        traces nothing.
    """
    capacity = bucket[DEAD.name].shape[0]
    if capacity == 0:
        # A bucket with no slots is provably empty (see the builder): no run.
        return ()
    if spans is None:
        return ((0, capacity),)
    return spans[index]


def _swept[GS](
    sweep: Callable[..., Columns],
    units: Columns,
    bucket: Columns,
    g: GS,
    spans: tuple[tuple[Span, ...], ...] | None,
    index: int,
) -> Columns:
    """Run a connection-update sweep over the runs of one bucket it covers.

    Args:
        sweep: a `sweep.ConnUpdateSweep`.
        units: the unit columns.
        bucket: the bucket's columns.
        g: the globals.
        spans: the phase's spans for every bucket, or None for every slot.
        index: the bucket.

    Returns:
        The bucket's columns after the sweep; the same columns, untouched, for
        a bucket the phase does not apply in.
    """
    if bucket[DEAD.name].shape[0] == 0:
        return bucket  # No slots: provably empty (see the builder).
    if spans is None:
        return sweep(units, bucket, g)
    return sweep(units, bucket, g, spans[index]) if spans[index] else bucket


def _shard_sum(static: NetworkStatic) -> Callable[[jax.Array], jax.Array]:
    """All-reduce a per-shard partial under Scheme-A; identity when unsharded.

    Each shard's CSR view covers only its slice of the bucket's edges, so the
    sparse products are partial sums, combined exactly like the edge-list
    sweep's segment reductions.
    """
    axis = _shard_axis(static)
    if axis is None:
        return lambda x: x
    return lambda x: monoid.sum_.collective(x, axis)


def _shard_axis(static: NetworkStatic) -> str | None:
    """Return the Scheme-A mesh axis name, or None when unsharded."""
    return static.sharding.axis_name if static.sharding is not None else None
