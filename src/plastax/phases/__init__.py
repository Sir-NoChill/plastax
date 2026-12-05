"""Phase builders: each builds a pure state->state function for one Do* phase.

Returns None when the trait slot is absent (trace-time elision). Phase
order: forward, loss, backward, update_unit, update_conn, prune_unit,
prune_conn, add_unit, add_conn, reset_global.

This module assembles the phases of a step and, for a batched step, picks
how its passes run: on connection rows and whole unit columns
(`plastax.phases._walk`), or for a network with no rows, on unit columns
held by their runs (`plastax.phases.dense._passes`). The phases themselves are in
the private modules beside it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
from jaxtyping import Array, Bool

from plastax.network import Network
from plastax.phases._add_conn import build_add_conn_phase
from plastax.phases._claim import FREE_BLOCK, TRITON_CLAIM_BLOCK, triton_claim_applies
from plastax.phases._phases import (
    build_add_unit_phase,
    build_backward_phase,
    build_forward_phase,
    build_loss_phase,
    build_prune_conn_phase,
    build_prune_unit_phase,
    build_reset_global_phase,
    build_update_conn_phase,
    build_update_unit_phase,
)
from plastax.phases._prune_fusion import (
    PruneFusionPlan,
    build_fused_forward_prune_phase,
    build_prune_merge_phase,
)
from plastax.phases._scopes import Phase, StepInputs, phase_scopes
from plastax.phases._update import build_batched_update_conn
from plastax.phases._walk import build_csr_backward, build_csr_forward, has_product
from plastax.phases.dense._passes import (
    build_dense_forward,
    build_dense_passes,
    build_update_dense_phase,
    runs_dense_backward,
    runs_dense_forward,
)
from plastax.phases.dense._structure import (
    build_grow_dense_phase,
    build_prune_dense_phase,
)
from plastax.state import Columns, NetworkState, NetworkStatic

__all__ = [
    "BatchedPhases",
    "Phase",
    "StepInputs",
    "build_batched_phases",
    "build_phases",
]


def build_phases[GS](
    net: type[Network[GS]],
    static: NetworkStatic,
    *,
    overflow_sink: list[Bool[Array, ""]] | None = None,
    prune_fusion: PruneFusionPlan | None = None,
    growth: str = "auto",
    remainder_sink: list[Any] | None = None,
) -> tuple[Phase[GS], ...]:
    """Assemble the phases present for this net; absent slots trace nothing.

    Topological forward walks buckets 1..L (Python loop, static slices);
    backward walks L..1; pipeline is the 1-bucket flat sweep. Phase order:
    forward, loss, backward, update_unit, update_conn, prune_unit, prune_conn,
    add_unit, the growth of each layer that has a rule, add_conn, reset_global.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class, supplying each phase's callbacks.
        static: static network configuration giving the arena shapes.
        overflow_sink: optional length-1 out-parameter that
            build_add_conn_phase overwrites with its computed overflow
            flag on every call.
        prune_fusion: a fused `plan_prune_fusion` plan to evaluate the prune
            predicate inside the forward sweep (the prune slot then only
            commits the tombstones), or None for the separate prune sweep.
        growth: the add_conn free-slot claim engine (see
            `build_add_conn_phase`).
        remainder_sink: optional length-1 out-parameter that
            build_add_conn_phase overwrites with the candidates its claim
            dropped (a `GrowthRemainder`).

    Returns:
        The tuple of phase functions to run in order, one per present
        trait slot.
    """
    fused = prune_fusion is not None and prune_fusion.fused
    num_buckets = len(static.level_capacities)
    dead_sink: list[Any] = [None] * num_buckets
    free_sink: list[Any] = [None] * num_buckets
    if fused:
        assert prune_fusion is not None
        # The fused kernel counts free slots in the blocks of the claim that
        # reads them: 256-slot blocks for the Triton claim, 1024 for XLA's.
        count_block = (
            TRITON_CLAIM_BLOCK
            if net.resolved().grow_conn is not None
            and triton_claim_applies(static, growth)
            else FREE_BLOCK
        )
        phases: list[Phase[GS]] = [
            build_fused_forward_prune_phase(
                net,
                static,
                prune_fusion,
                dead_sink=dead_sink,
                free_sink=free_sink,
                count_block=count_block,
            )
        ]
    else:
        phases = [build_forward_phase(net, static)]
    if net.loss is not None:
        phases.append(build_loss_phase(net, static))
    scopes = phase_scopes(net, static)
    if scopes.backward is not None:
        phases.append(build_backward_phase(net, static))
    if scopes.update_unit:
        phases.append(build_update_unit_phase(net, static))
    if scopes.update_conn:
        phases.append(build_update_conn_phase(net, static))
    if scopes.update_dense:
        phases.append(build_update_dense_phase(net, static))
    if scopes.prune_unit:
        phases.append(build_prune_unit_phase(net, static))
    if scopes.prune_conn:
        phases.append(
            build_prune_merge_phase(dead_sink)
            if fused
            else build_prune_conn_phase(net, static)
        )
    if scopes.prune_dense:
        phases.append(build_prune_dense_phase(net, static))
    if net.resolved().grow_unit is not None:
        phases.append(build_add_unit_phase(net, static))
    if scopes.grow_conn:
        # Imported here: plastax.layer_growth imports from this package.
        from plastax.layer_growth import build_layer_growth_phase

        phases.append(build_layer_growth_phase(net, static))
    if scopes.grow_dense:
        phases.append(build_grow_dense_phase(net, static))
    if net.resolved().grow_conn is not None:
        # build_add_conn_phase folds the interval into its own trigger gate.
        phases.append(
            build_add_conn_phase(
                net,
                static,
                overflow_sink=overflow_sink,
                free_sink=free_sink if fused else None,
                growth=growth,
                remainder_sink=remainder_sink,
            )
        )
    if net.reset_global is not None:
        phases.append(build_reset_global_phase(net))
    return tuple(phases)


@dataclasses.dataclass(frozen=True)
class BatchedPhases[GS]:
    """The phases of a batched step, split by how they see the batch.

    Attributes:
        forward: the per-sample forward phase (vmapped over the batch).
        loss: the per-sample loss phase, or None.
        backward: the per-sample backward phase, or None.
        update_unit: the per-sample unit update phase, or None. It runs on
            every sample's units after backward and before the connection
            update, as in the streaming step.
        csr_forward: the whole-batch CSR forward replacing `forward`, or None
            for the edge-list layout (see build_csr_forward).
        csr_backward: likewise for `backward`.
        update_conn: the batched connection update, or None when the net has
            no update_conn: `(state, batched_units) -> state`, reducing the
            per-sample contributions to one update per connection.
        structural: prune_unit, prune_conn, add_unit, add_conn, and
            reset_global: run once, on the unit state reduced by
            the network's `batch_reduction`.
        dense_passes: the forward pass, the loss and the backward pass of a
            network with no connection rows, in one, replacing all three
            (`build_dense_passes`). None for any other network.
    """

    forward: Phase[GS]
    loss: Phase[GS] | None
    backward: Phase[GS] | None
    update_unit: Phase[GS] | None
    csr_forward: Callable[[NetworkState[GS], Columns], Columns] | None
    csr_backward: Callable[[NetworkState[GS], Columns], Columns] | None
    update_conn: Callable[[NetworkState[GS], Columns], NetworkState[GS]] | None
    structural: tuple[Phase[GS], ...]
    dense_passes: (
        Callable[[NetworkState[GS], Columns, StepInputs], tuple[Columns, jax.Array]]
        | None
    ) = None


def build_batched_phases[GS](
    net: type[Network[GS]],
    static: NetworkStatic,
    *,
    overflow_sink: list[Bool[Array, ""]] | None = None,
    engine: str | None = None,
    growth: str = "auto",
    remainder_sink: list[Any] | None = None,
) -> BatchedPhases[GS]:
    """Assemble a batched step's phases (see `BatchedPhases`).

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class, supplying each phase's callbacks.
        static: static network configuration giving the arena shapes.
        overflow_sink: as for `build_phases`.
        engine: route each linear pass (see `linear_input_field`) through this
            bucket product (`bucket_product`), or None for the per-sample edge
            list; non-linear passes always keep the edge list.
        growth: as for `build_phases`.
        remainder_sink: as for `build_phases`.

    Returns:
        The per-sample, update, and structural phases.
    """
    forward = build_forward_phase(net, static)
    loss = build_loss_phase(net, static) if net.loss is not None else None
    scopes = phase_scopes(net, static)
    backward = (
        build_backward_phase(net, static) if scopes.backward is not None else None
    )
    update_unit = build_update_unit_phase(net, static) if scopes.update_unit else None
    csr_forward = (
        build_csr_forward(net, static, engine=engine)
        if engine is not None and has_product(scopes.forward)
        else None
    )
    csr_backward = (
        build_csr_backward(net, static, engine=engine)
        if engine is not None and has_product(scopes.backward)
        else None
    )
    dense_passes = None
    if runs_dense_forward(net, static):
        # No connection rows: the passes hold each unit column by its runs.
        if scopes.backward is None or runs_dense_backward(net, static):
            dense_passes = build_dense_passes(net, static)
        else:
            csr_forward = build_dense_forward(net, static)
    structural: list[Phase[GS]] = []
    if scopes.prune_unit:
        structural.append(build_prune_unit_phase(net, static))
    if scopes.prune_conn:
        structural.append(build_prune_conn_phase(net, static))
    if scopes.prune_dense:
        structural.append(build_prune_dense_phase(net, static))
    if net.resolved().grow_unit is not None:
        structural.append(build_add_unit_phase(net, static))
    if scopes.grow_conn:
        # Imported here: plastax.layer_growth imports from this package.
        from plastax.layer_growth import build_layer_growth_phase

        structural.append(build_layer_growth_phase(net, static))
    if scopes.grow_dense:
        structural.append(build_grow_dense_phase(net, static))
    if net.resolved().grow_conn is not None:
        structural.append(
            build_add_conn_phase(
                net,
                static,
                overflow_sink=overflow_sink,
                growth=growth,
                remainder_sink=remainder_sink,
            )
        )
    if net.reset_global is not None:
        structural.append(build_reset_global_phase(net))
    update = (
        build_batched_update_conn(net, static)
        if scopes.update_conn or scopes.update_dense
        else None
    )
    return BatchedPhases(
        forward,
        loss,
        backward,
        update_unit,
        csr_forward,
        csr_backward,
        update,
        tuple(structural),
        dense_passes,
    )
