"""The forward and backward passes over connection rows and whole unit columns.

A level walk: each level's buckets send into the accumulators, then the
units of the next level are written by their policies. Dense blocks in a
network with rows send here too (`_Walk.send_dense`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float

from plastax import dense, monoid
from plastax._types import (
    ACTIVATION,
    FROM_ID,
    LEVEL,
    TO_ID,
    WEIGHT,
    ConnField,
    UnitField,
)
from plastax.network import Network
from plastax.state import (
    Columns,
    DenseBlock,
    NetworkState,
    NetworkStatic,
    Span,
    cut,
)
from plastax.sweep import (
    build_backward_accumulate,
    build_backward_apply,
    build_forward_accumulate,
    build_forward_apply,
    identity_accumulator,
    unit_id_mask,
)

if TYPE_CHECKING:
    pass
from plastax.phases._product import (
    bucket_csr,
    linear_input_field,
    triton_bucket_product,
    xla_bucket_product,
)
from plastax.phases._scopes import (
    bucket_spans,
    phase_scopes,
    shard_axis_of,
    shard_sum,
    shared_store,
)


def has_product(pass_: Any) -> bool:
    """Whether a batched pass is worth running as sparse products.

    A connection policy has the product form when it declares a linear input
    and the units it is sent to add what arrives. A pass is run bucket by
    bucket over the whole batch when at least one of its connection policies
    has it: those are computed as one sparse product per bucket, and every
    other policy of the pass per connection, into the accumulators of its own
    units. A pass none of whose connection policies has the form gains nothing
    from that and is run sample by sample.

    Args:
        pass_: the pass (a `plastax.layers._scope.Pass`), or None.

    Returns:
        True when one connection policy of the pass has the product form.
    """
    if pass_ is None:
        return False
    return any(
        linear_input_field(send.policy, pass_.reducer(send.into)) is not None
        for send in pass_.sends
    )


def _batched_identities(walk: _Walk, batch: int) -> list[Any]:
    """One accumulator per `combine` for a whole batch, at its identity.

    Args:
        walk: the pass.
        batch: the batch size.

    Returns:
        For a sum, zeros of shape `(batch, num_units)`. For any other
        `combine`, its identity (`_Walk.identities`) repeated along a leading
        batch axis, leaf by leaf.
    """
    accs: list[Any] = []
    for combine, identity in zip(walk.combines, walk.identities(), strict=True):
        if combine is monoid.sum_:
            accs.append(jnp.zeros((batch, walk.num_units), jnp.float32))
        else:
            accs.append(
                jax.tree.map(
                    lambda leaf: jnp.broadcast_to(leaf, (batch, *leaf.shape)), identity
                )
            )
    return accs


def _scope_mask(
    spans: tuple[Span, ...] | None, num_units: int
) -> Bool[Array, " num_units"] | None:
    """The units of a unit scope as a mask, or None for every unit.

    Args:
        spans: the scope's runs of unit ids (`UnitScope.spans`).
        num_units: total unit count.

    Returns:
        A static boolean mask, True inside the runs; None when `spans` is None.
    """
    if spans is None:
        return None
    mask = np.zeros((num_units,), np.bool_)
    for start, stop in spans:
        mask[start:stop] = True
    return jnp.asarray(mask)


def _product_over(
    product: Callable[..., jax.Array],
    bucket: Columns,
    x: jax.Array,
    runs: tuple[Span, ...],
    *,
    rows: ConnField[Any],
    cols: ConnField[Any],
) -> jax.Array | None:
    """A bucket's sparse product over the runs of slots that send.

    The product is linear and gives no policy an index, so a run is handed to
    it as a smaller bucket: the slice of every column.

    Args:
        product: a `bucket_product`.
        bucket: the bucket's columns.
        x: `(num_units, batch)` input values.
        runs: the runs of slots (`bucket_spans`).
        rows: the accumulation target column.
        cols: the other endpoint's column.

    Returns:
        The `(num_units, batch)` product summed over the runs, or None for a
        bucket with no run, which then traces nothing.
    """
    total: jax.Array | None = None
    for span in runs:
        part = product(
            {name: cut(column, span) for name, column in bucket.items()},
            x,
            rows=rows,
            cols=cols,
        )
        total = part if total is None else total + part
    return total


def bucket_product(
    engine: str, num_units: int
) -> Callable[..., Float[Array, "num_units batch"]]:
    """The per-bucket sparse product `(bucket, x, rows, cols) -> (N, B)`.

    Args:
        engine: "csr" (cuSPARSE via a per-step CSR view), "triton" (the
            edge-once jax_triton kernel, NVIDIA GPUs), or "xla" (the same
            edge-once product in plain XLA, any backend).
        num_units: Total unit count.

    Returns:
        The product function.
    """

    def csr(
        bucket: Columns, x: jax.Array, *, rows: ConnField[Any], cols: ConnField[Any]
    ) -> jax.Array:
        full = bucket_csr(bucket, num_units, rows=rows, cols=cols) @ x
        product: jax.Array = full[:num_units]
        return product

    def edge_once(
        bucket: Columns, x: jax.Array, *, rows: ConnField[Any], cols: ConnField[Any]
    ) -> jax.Array:
        fn = triton_bucket_product if engine == "triton" else xla_bucket_product
        return fn(bucket, x, num_units, rows=rows, cols=cols)

    return csr if engine == "csr" else edge_once


@dataclasses.dataclass(frozen=True)
class _Walk:
    """A pass ready to run: an accumulation per send, an apply per unit policy.

    Attributes:
        combines: The `combine` of each accumulator.
        sends: For each connection policy: its accumulate function, the
            accumulator it is reduced into, and its spans per bucket (None for
            every slot).
        applies: For each unit policy: its apply function, the accumulator it
            reads, and a mask of its units (None for every unit).
        num_units: Total unit count.
        dense: For each block run as a tensor product that sends in the pass:
            the block, its place in `NetworkState.dense`, the unit field its
            product reads, and the accumulator it is added into. A block that
            is a max pooling is not a product (`_send_pool`).
        backward: Whether the pass goes backward: a dense block then reads at
            its destinations and sends to its sources.
    """

    combines: tuple[Any, ...]
    sends: tuple[tuple[Callable[..., Any], int, Any], ...]
    applies: tuple[tuple[Callable[..., Any], int, Any], ...]
    num_units: int
    dense: tuple[tuple[DenseBlock, int, UnitField[Any], int], ...] = ()
    backward: bool = False

    def identities(self) -> list[Any]:
        """One accumulator per `combine`, every unit at its identity."""
        return [identity_accumulator(c, self.num_units) for c in self.combines]

    def accumulate(
        self,
        units: Columns,
        bucket: Columns,
        index: int,
        accs: list[Any],
        g: Any,
        shared: Columns | None = None,
    ) -> list[Any]:
        """Reduce what one bucket sends into the accumulators.

        Args:
            units: the unit columns.
            bucket: the bucket's columns.
            index: the bucket.
            accs: the accumulators.
            g: the globals.
            shared: the store of shared weights, or None for a network with
                none.

        Returns:
            The accumulators with this bucket's connections folded in. Only
            the runs of the layers that send are read.
        """
        accs = list(accs)
        for accumulate, into, spans in self.sends:
            runs = bucket_spans(spans, index, bucket)
            if runs:
                accs[into] = accumulate(
                    units,
                    bucket,
                    accs[into],
                    g,
                    None if spans is None else runs,
                    shared,
                )
        return accs

    def send_dense(
        self, units: Columns, arrays: tuple[Columns, ...], level: int, accs: list[Any]
    ) -> list[Any]:
        """Add what every dense block whose sources are on a level sends.

        Going forward a block reads its field at its sources and adds the
        product at its destinations. Going backward it reads at its
        destinations and adds the transposed product at its sources. Either
        way it sends with the bucket of its sources' level.

        Args:
            units: the unit columns.
            arrays: the arrays of every dense block (`NetworkState.dense`).
            level: the level, which is the bucket being sent.
            accs: the accumulators.

        Returns:
            The accumulators with those blocks' products added. Unchanged, and
            nothing traced, for a level no dense block sends from.
        """
        accs = list(accs)
        for block, place, field, into in self.dense:
            if block.level != level:
                continue
            if block.pool is not None:
                accs[into] = self._send_pool(units, block, field, accs[into])
                continue
            w = arrays[place][WEIGHT.name]
            if self.backward:
                g = dense.read(units[field.name], block.dst, block.dst_shape)
                sent, end = dense.product_transpose(block, w, g), block.src
            else:
                column = units[field.name]
                x = dense.source_values(
                    block,
                    field,
                    column.dtype,
                    lambda c=column, b=block: dense.read(c, b.src, b.src_shape),
                )
                sent, end = dense.product(block, w, x), block.dst
            accs[into] = dense.add_into(accs[into], end, sent)
        return accs

    def _send_pool(
        self, units: Columns, block: DenseBlock, field: UnitField[Any], acc: Any
    ) -> Any:
        """Send what a block that is a max pooling sends in this pass.

        Going forward it reads its field at its sources and combines the
        maximum of each window into the accumulator with `max`: its
        destinations reduce with `max`, and a maximum is not added. Going
        backward it adds, at each source, the field at the destinations whose
        maximum that source holds (`dense.pool_transpose`), which is what
        `plastax.policies.MaxPoolBackward` sends on connection rows.

        Args:
            units: the unit columns.
            block: the block, whose `pool` is set.
            field: going forward, the field read at the sources; going
                backward, the field read at the destinations and sent back.
            acc: the accumulator the block sends into.

        Returns:
            The accumulator with what the block sends.
        """
        if not self.backward:
            x = dense.read(units[field.name], block.src, block.src_shape)
            return dense.max_into(acc, block.dst, dense.pool(block, x))
        held = units[ACTIVATION.name]
        x = dense.read(held, block.src, block.src_shape)
        y = dense.read(held, block.dst, block.dst_shape)
        g = dense.read(units[field.name], block.dst, block.dst_shape)
        return dense.add_into(acc, block.src, dense.pool_transpose(block, x, y, g))

    def apply(
        self, units: Columns, accs: list[Any], g: Any, finalize: jax.Array
    ) -> tuple[Columns, list[Any]]:
        """Write the units that are finalized, each by its own policy.

        Args:
            units: the unit columns.
            accs: the accumulators.
            g: the globals.
            finalize: the units to write now.

        Returns:
            The units, and the accumulators reset where a unit was written. A
            unit with no half in the pass is never written.
        """
        accs = list(accs)
        for apply, into, mask in self.applies:
            mine = finalize if mask is None else finalize & mask
            units, accs[into] = apply(units, accs[into], g, mine)
        return units, accs


def resets_written_accumulators() -> bool:
    """Whether a pass resets a unit's accumulator once the unit is written.

    The reset is never read: every pass here starts from fresh accumulators,
    finalizes each unit at most once (a level is visited once, and a pass with
    no levels finalizes once), and drops the accumulators when it ends. The
    only reader of a unit's accumulator is that unit's own apply, kept only
    where the unit is being finalized. So leaving it out changes no result,
    and `tests/interface/test_layer_phases.py` checks that on whole steps.

    Whether it is worth leaving out depends on what the step is compiled for.
    On the CPU the reset is one operation per level and pass, a tenth of a
    narrow network's step. On a GPU, XLA compiles the step into fewer kernels
    with it than without (`benchmarks/results/policy_count.md`).

    Returns:
        False when the step is compiled for the CPU, True otherwise.
    """
    return jax.default_backend() != "cpu"


def walk_of(pass_: Any, static: NetworkStatic, *, forward: bool) -> _Walk:
    """Build the accumulate and apply functions of a pass.

    Args:
        pass_: the pass (a `plastax.layers._scope.Pass`).
        static: static network configuration.
        forward: whether it is the forward pass; otherwise the backward.

    Returns:
        The pass, ready to run.
    """
    num_units = static.num_units
    build_accumulate = (
        build_forward_accumulate if forward else build_backward_accumulate
    )
    build_apply = build_forward_apply if forward else build_backward_apply
    # Not indices_are_sorted: buckets are laid out source-major (builder,
    # resort), so TO_ID is not sorted, backward's FROM_ID order is broken by
    # dead slots' null targets, and in-place prune and add would break any
    # order anyway; a violated hint is undefined in XLA.
    sends = tuple(
        (
            build_accumulate(
                send.policy,
                pass_.reducer(send.into),
                num_units=num_units,
                indices_are_sorted=False,
                shard_axis=shard_axis_of(static),
            ),
            send.into,
            send.spans,
        )
        for send in pass_.sends
    )
    reset = resets_written_accumulators()
    applies = tuple(
        (
            build_apply(scope.policy, num_units=num_units, reset=reset),
            into,
            _scope_mask(scope.spans, num_units),
        )
        for scope, into in pass_.units
    )
    blocks = tuple(
        (static.dense[send.block], send.block, send.field, send.into)
        for send in pass_.dense
    )
    return _Walk(
        tuple(pass_.combines), sends, applies, num_units, blocks, backward=not forward
    )


def _send_bucket(
    pass_: Any,
    walk: _Walk,
    product: Callable[..., jax.Array],
    reduce_shards: Callable[[jax.Array], jax.Array],
    state: NetworkState[Any],
    units_b: Columns,
    bucket: Columns,
    index: int,
    accs: list[Any],
    *,
    rows: ConnField[Any],
    cols: ConnField[Any],
) -> list[Any]:
    """Send one bucket for a whole batch, each connection policy in its own way.

    A policy of the product form is one sparse product over its runs of
    slots, added to the accumulator of the units it is sent to, which is a
    sum. Any other policy is evaluated per connection for each sample, as the
    pass does when it is run sample by sample, and reduced into its own
    accumulator by that accumulator's `combine`. So a pass may hold both: a
    max pooling on rows beside layers that are products.

    Args:
        pass_: the pass.
        walk: the same pass, ready to run.
        product: a `bucket_product`.
        reduce_shards: the reduction of a product over shards.
        state: the network's state, for the globals and the shared weights.
        units_b: the unit columns, with a leading batch axis.
        bucket: the bucket's columns.
        index: the bucket.
        accs: the accumulators, with a leading batch axis.
        rows: the column of the end that receives.
        cols: the column of the end that is read.

    Returns:
        The accumulators with what the bucket sends.
    """
    accs = list(accs)
    for send, (accumulate, into, spans) in zip(pass_.sends, walk.sends, strict=True):
        runs = bucket_spans(spans, index, bucket)
        if not runs:
            continue
        field = linear_input_field(send.policy, pass_.reducer(into))
        if field is not None:
            sent = _product_over(
                product, bucket, units_b[field.name].T, runs, rows=rows, cols=cols
            )
            if sent is not None:
                accs[into] = accs[into] + reduce_shards(sent.T)
            continue

        def one(
            units: Columns,
            acc: Any,
            accumulate: Callable[..., Any] = accumulate,
            given: Any = None if spans is None else runs,
        ) -> Any:
            return accumulate(
                units, bucket, acc, state.globals_, given, shared_store(state)
            )

        accs[into] = jax.vmap(one)(units_b, accs[into])
    return accs


def build_csr_forward[GS](
    net: type[Network[GS]], static: NetworkStatic, *, engine: str = "csr"
) -> Callable[[NetworkState[GS], Columns], Columns]:
    """Batched topological forward with each bucket as one sparse product.

    The level walk of the edge-list forward, but each bucket's accumulation
    is `CSR(bucket) @ X` with X the `(num_units, B)` linear-input column, and
    each level's `apply` is vmapped over the batch. With several connection
    policies, each is a product over its own runs of slots, into the
    accumulator of the units it is sent to. A connection policy that does not
    have the product form is evaluated per connection (`_send_bucket`).

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class; one connection policy of its forward
            pass has the product form (`has_product`).
        static: static network configuration.
        engine: the bucket product (see `bucket_product`).

    Returns:
        `(state, batched_units) -> batched_units` after the forward.
    """
    pass_ = phase_scopes(net, static).forward
    assert has_product(pass_)  # only built when a product is to be had
    walk = walk_of(pass_, static, forward=True)
    num_units = static.num_units
    not_input = ~unit_id_mask(static.input_ids, num_units)
    reduce_shards = shard_sum(static)
    product = bucket_product(engine, num_units)
    vapply = jax.vmap(walk.apply, in_axes=(0, 0, None, None))
    # A dense block is no bucket's: it sends beside the bucket of its level.
    vsend = jax.vmap(walk.send_dense, in_axes=(0, None, None, 0))

    def forward(state: NetworkState[GS], units_b: Columns) -> Columns:
        level = state.units[LEVEL.name]
        batch = next(iter(units_b.values())).shape[0]
        accs = _batched_identities(walk, batch)
        for level_idx, bucket in enumerate(state.conns):
            accs = _send_bucket(
                pass_,
                walk,
                product,
                reduce_shards,
                state,
                units_b,
                bucket,
                level_idx,
                accs,
                rows=TO_ID,
                cols=FROM_ID,
            )
            accs = vsend(units_b, state.dense, level_idx, accs)
            finalize = (level == level_idx + 1) & not_input
            units_b, accs = vapply(units_b, accs, state.globals_, finalize)
        return units_b

    return forward


def build_csr_backward[GS](
    net: type[Network[GS]], static: NetworkStatic, *, engine: str = "csr"
) -> Callable[[NetworkState[GS], Columns], Columns]:
    """Batched topological backward with each bucket as one sparse product.

    Mirrors `_build_backward_topological_phase` (reverse level walk, the top
    level primed from the identity), accumulating `CSR^T(bucket) @ G` with G
    the `(num_units, B)` linear-input column read at the destinations.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class; one connection policy of its backward
            pass has the product form (`has_product`).
        static: static network configuration.
        engine: the bucket product (see `bucket_product`).

    Returns:
        `(state, batched_units) -> batched_units` after the backward.
    """
    pass_ = phase_scopes(net, static).backward
    assert pass_ is not None and has_product(pass_)
    walk = walk_of(pass_, static, forward=False)
    num_units = static.num_units
    num_levels = len(static.level_capacities)
    not_input = ~unit_id_mask(static.input_ids, num_units)
    vapply = jax.vmap(walk.apply, in_axes=(0, 0, None, None))
    # A dense block is no bucket's: it sends beside the bucket of its level.
    vsend = jax.vmap(walk.send_dense, in_axes=(0, None, None, 0))
    reduce_shards = shard_sum(static)
    product = bucket_product(engine, num_units)

    def backward(state: NetworkState[GS], units_b: Columns) -> Columns:
        level = state.units[LEVEL.name]
        batch = next(iter(units_b.values())).shape[0]
        accs = _batched_identities(walk, batch)
        units_b, accs = vapply(
            units_b, accs, state.globals_, (level == num_levels) & not_input
        )
        for level_idx in range(num_levels - 1, 0, -1):
            bucket = state.conns[level_idx]
            accs = _send_bucket(
                pass_,
                walk,
                product,
                reduce_shards,
                state,
                units_b,
                bucket,
                level_idx,
                accs,
                rows=FROM_ID,
                cols=TO_ID,
            )
            accs = vsend(units_b, state.dense, level_idx, accs)
            finalize = (level == level_idx) & not_input
            units_b, accs = vapply(units_b, accs, state.globals_, finalize)
        return units_b

    return backward
