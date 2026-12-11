"""What changes the structure of a dense block: its pruning and its growth.

A dense block has no connection rows to mark dead or to claim. One that may be
pruned or grown is masked (`plastax.state.DenseBlock.masked`): it holds which
of its weights are dead. Pruning sets entries of that mask and growth clears
them, and the two phases here do that.

Growth here is written apart from growth on connection rows
(`plastax.layer_growth`), which it does not change. A layer's rule is read the
same way by both, through the functions both call.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int32

from plastax import dense
from plastax._types import DEAD, UnitIdx
from plastax.layers._growth import default_selection, layer_candidates
from plastax.layers._scope import DenseGrow
from plastax.network import Network
from plastax.phases._candidates import clamp_proposals, dedupe_step, propose_rngs
from plastax.phases._scopes import Phase, StepInputs, phase_scopes
from plastax.phases._select import commit_values, select
from plastax.state import Columns, NetworkState, NetworkStatic, live_unit_mask
from plastax.views import LayerView, UnitView


def build_prune_dense_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    """Prune each dense block that has a pruning policy.

    The counterpart of `build_prune_conn_phase` for blocks with no rows: each
    block's predicate is evaluated for each of its weights and OR-ed into the
    block's own `dead` (`plastax.dense.prune`). It runs where that phase does,
    and in a batched step once, on the units reduced over the batch.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class.
        static: static network configuration, holding the blocks.

    Returns:
        The phase.
    """
    prunes = phase_scopes(net, static).prune_dense
    assert prunes  # only built when a dense block has a pruning

    def prune_dense_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        arrays = list(state.dense)
        for prune in prunes:
            arrays[prune.block] = dense.prune(
                static.dense[prune.block],
                prune.policy,
                arrays[prune.block],
                state.units,
                state.globals_,
            )
        return dataclasses.replace(state, dense=tuple(arrays)), jnp.float32(0.0)

    return prune_dense_phase


def _grow_dense[GS](
    scope: DenseGrow, static: NetworkStatic, state: NetworkState[GS], arrays: Columns
) -> tuple[Columns, Int32[Array, ""]]:
    """Grow one layer's connections back into the dead places of its block.

    The layer's `propose` is called `candidates` times with a view
    of the layer. A candidate is kept when both its ends are the layer's and
    are live units, and its place among the block's weights is dead: a pair
    has one place, so a pair that is connected cannot be grown again, whether
    or not the rule says `dedupe_live`. Two candidates for one pair are one
    place too, so the lower-scored is always dropped. The rest are selected as
    the rule says, and each has `init`'s values and the default of every other
    field written at its place. A block that started with some pairs left out
    (`DenseBlock.capacity`) grows no more than brings it back to the number it
    started with; the rest are dropped, as a full layer on rows drops them.

    Args:
        scope: The layer's rule, its block and its two ends.
        static: Static network configuration.
        state: The state, for the units, the globals and the step counter.
        arrays: The block's arrays.

    Returns:
        The block's arrays with the grown weights, and how many were grown.
    """
    # Imported here: plastax.layer_growth imports from plastax.phases.
    from plastax.layer_growth import member, proposer_key

    rule = scope.policy
    block = static.dense[scope.block]
    num_units = static.num_units
    u_view = UnitView(state.units)
    g = state.globals_
    key = jnp.uint32(proposer_key(scope.path))
    view = LayerView(
        scope.sources,
        scope.destinations,
        _stream=lambda j: propose_rngs(static.seed, state.step, key, j),
    )
    number = layer_candidates(rule)
    # The protocol types the network's `propose`; a layer's takes the view.
    propose: Callable[..., Any] = rule.propose

    def propose_one(j: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        src_, dst_, score_ = propose(u_view, view, j, g)
        return (
            jnp.asarray(src_, jnp.int32),
            jnp.asarray(dst_, jnp.int32),
            jnp.asarray(score_, jnp.float32),
        )

    src, dst, score, ok = clamp_proposals(
        *jax.vmap(propose_one)(jnp.arange(number, dtype=jnp.int32)), num_units
    )
    ok = ok & member(scope.sources, src) & member(scope.destinations, dst)
    ok = ok & (src != dst)
    live = live_unit_mask(state.units)
    if live is not None:
        ok = ok & live[src] & live[dst]
    place, joined = dense.place_of(block, src, dst)
    # Only a place that is dead can be grown.
    ok = ok & joined & arrays[DEAD.name].reshape(-1)[place]
    scores = jnp.where(ok, score, jnp.float32(-jnp.inf))
    # Always: two candidates for one pair are one place.
    scores = dedupe_step(scores, src, dst)

    selection = str(getattr(rule, "selection", default_selection(rule)))
    cap = getattr(rule, "max_new_per_step", None)
    # "top_k" takes its number from the cap, which such a rule must have.
    k = min(int(cap), number) if selection == "top_k" and cap is not None else number
    top = select(scores, src, dst, k, id_bound=num_units)
    top_src, top_dst = src[top], dst[top]
    growable = ok[top] & jnp.isfinite(scores[top])
    if selection == "threshold":
        threshold = jnp.asarray(rule.threshold(g), jnp.float32)
        growable = growable & (scores[top] >= threshold)
    if cap is not None:
        rank = jnp.cumsum(growable.astype(jnp.int32)) - 1
        growable = growable & (rank < jnp.int32(cap))
    if block.capacity is not None:
        # A block that started sparse holds no more than it started with: as
        # many are grown, in selection order, as it is short of that. What a
        # layer on rows does by having that many slots.
        room = jnp.int32(block.capacity) - jnp.sum(~arrays[DEAD.name], dtype=jnp.int32)
        rank = jnp.cumsum(growable.astype(jnp.int32)) - 1
        growable = growable & (rank < room)

    def init_one(s: jax.Array, d: jax.Array) -> dict[str, jax.Array]:
        return dict(rule.init(u_view, UnitIdx(s), UnitIdx(d), g).fields)

    values = commit_values(static, init_one, top_src, top_dst)
    return dense.grow(block, arrays, place[top], growable, values)


def build_grow_dense_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    """Grow connections inside each dense block whose layer has a growth rule.

    The counterpart of `plastax.layer_growth.build_layer_growth_phase` for
    blocks with no rows. It runs after pruning, so a weight pruned in a step
    may be grown back in that step. What it grows is counted in the state's
    `grown`, added to what the layers on rows grew in the step.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class.
        static: static network configuration, holding the blocks.

    Returns:
        The phase.
    """
    # Imported here: plastax.layer_growth imports from plastax.phases.
    from plastax.layer_growth import _fires

    every = phase_scopes(net, static)
    scopes = every.grow_dense
    assert scopes  # only built when a dense block has a growth rule
    # The growth of the layers on rows runs before this phase and writes the
    # step's count. With none, the count starts here.
    after_rows = bool(every.grow_conn)
    interval = int(net.config.structural_interval)

    def grow_dense_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        arrays = list(state.dense)
        total = state.grown if after_rows else jnp.int32(0)
        for scope in scopes:
            always = (
                getattr(scope.policy, "trigger", "every_step") == "every_step"
                and interval == 1
            )

            # Bound per iteration: the branch is traced inside this loop.
            def grow(
                held: Columns, scope: DenseGrow = scope
            ) -> tuple[Columns, Int32[Array, ""]]:
                return _grow_dense(scope, static, state, held)

            def skip(held: Columns) -> tuple[Columns, Int32[Array, ""]]:
                return held, jnp.int32(0)

            if always:
                arrays[scope.block], committed = grow(arrays[scope.block])
            else:
                arrays[scope.block], committed = jax.lax.cond(
                    _fires(scope.policy, interval, state),
                    grow,
                    skip,
                    arrays[scope.block],
                )
            total = total + committed
        new_state = dataclasses.replace(state, dense=tuple(arrays), grown=total)
        return new_state, jnp.float32(0.0)

    return grow_dense_phase
