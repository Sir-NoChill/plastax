"""Connection growth that belongs to one layer.

A layer given a growth rule (`grow=` with a `ProposeAddConnPolicy` whose
proposer is `"per_layer"`, or with a `ScoreAddConnPolicy`) grows connections
from its own sources to its own destinations, into the free slots of its own
run. A rule that proposes is asked for pairs; a rule that scores is given
every pair of the layer's two ends. Each such layer is one
scope (`plastax.layers._scope.GrowScope`); the phase built here runs them one
after another. Their runs are disjoint, so no layer sees another's growth.

A layer that shares weights grows weights instead: a weight with no live use is
brought back at every use of it, and its fields in the store start again.

Nothing a layer grows leaves its run, so the layout does not change, no level
changes and no resort is asked for. Candidates that do not fit in the run's
free slots are dropped; the state's `overflow` is not raised.
"""

from __future__ import annotations

import dataclasses
import zlib
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int32

from plastax._types import DEAD, WEIGHT_INDEX, ConnIdx, UnitIdx
from plastax.layers._growth import default_selection, proposes_weights
from plastax.layers._scope import GrowScope
from plastax.network import Network
from plastax.phases import Phase, StepInputs
from plastax.phases._candidates import (
    _clamp_proposals,
    _propose_rngs,
    dedupe_live,
    dedupe_step,
)
from plastax.phases._claim import GrowthClaim, xla_claim
from plastax.phases._scopes import phase_scopes
from plastax.phases._select import commit_values, select
from plastax.policies import ProposeAddConnPolicy
from plastax.state import (
    Columns,
    NetworkState,
    NetworkStatic,
    UnitRun,
    cut,
    live_unit_mask,
    put,
)
from plastax.views import ConnView, LayerView, UnitView


def proposer_key(path: tuple[str, ...]) -> int:
    """The word a layer's proposals are keyed by in the random stream.

    It depends on the layer's path alone, as the key a block's weights are
    drawn from does: two layers given one rule draw different pairs, and adding
    a layer leaves the draws of the others as they were.

    Args:
        path: The layer's path.

    Returns:
        A 32-bit word.
    """
    # crc32 and not `hash`, which differs from one process to the next.
    return zlib.crc32("/".join(path).encode())


def member(
    population: UnitRun | tuple[int, ...], units: Int32[Array, " n"]
) -> Bool[Array, " n"]:
    """Whether each unit is in a population.

    Args:
        population: A run of consecutive unit ids, or the ids in ascending order.
        units: Unit ids.

    Returns:
        For a run, two comparisons; for ids, a binary search in a constant.
    """
    if isinstance(population, UnitRun):
        size = 1
        for n in population.shape:
            size *= n
        return (units >= population.start) & (units < population.start + size)
    ids = jnp.asarray(population, jnp.int32)
    at = jnp.clip(jnp.searchsorted(ids, units), 0, ids.shape[0] - 1)
    return ids[at] == units


def _fires[GS](rule: Any, interval: int, state: NetworkState[GS]) -> Bool[Array, ""]:
    """Whether a rule's trigger fires on this step."""
    trigger = getattr(rule, "trigger", "every_step")
    fire = jnp.bool_(True)
    if interval > 1:
        fire = fire & ((state.step % jnp.int32(interval)) == jnp.int32(0))
    if trigger == "on_units_added":
        fire = fire & (state.units_added > jnp.int32(0))
    elif trigger == "when":
        fire = fire & jnp.asarray(rule.when(state.globals_), jnp.bool_)
    elif isinstance(trigger, tuple):  # ("every", n)
        fire = fire & ((state.step % jnp.int32(trigger[1])) == jnp.int32(0))
    return fire


def _grow_scope[GS](
    scope: GrowScope, static: NetworkStatic, state: NetworkState[GS], run: Columns
) -> tuple[Columns, Int32[Array, ""]]:
    """Grow one layer's connections into the free slots of its run.

    Args:
        scope: The layer's rule, run and two ends.
        static: Static network configuration.
        state: The state, for the units, the globals and the step counter.
        run: The connection columns of the layer's run of slots.

    Returns:
        The run's columns with the grown connections written, and how many
        were committed.
    """
    rule = scope.policy
    num_units = static.num_units
    u_view = UnitView(state.units)
    g = state.globals_
    view = LayerView(scope.sources, scope.destinations)
    if isinstance(rule, ProposeAddConnPolicy):
        number = int(rule.proposals_per_proposer)
        key = jnp.uint32(proposer_key(scope.path))
        # The protocol types the per-unit `propose`; a layer's takes the view.
        propose: Callable[..., Any] = rule.propose

        def propose_one(j: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            rng = _propose_rngs(static.seed, state.step, key, j)
            src_, dst_, score_ = propose(u_view, view, j, g, rng)
            return (
                jnp.asarray(src_, jnp.int32),
                jnp.asarray(dst_, jnp.int32),
                jnp.asarray(score_, jnp.float32),
            )

        src, dst, score, ok = _clamp_proposals(
            *jax.vmap(propose_one)(jnp.arange(number, dtype=jnp.int32)), num_units
        )
    else:
        # A rule that scores: every pair of the layer's two ends, the sources
        # in ascending order and, for each, the destinations in ascending
        # order. Built here, inside the traced phase, and never held by it.
        number = view.num_sources * view.num_destinations
        pair = jnp.arange(number, dtype=jnp.int32)
        src = jax.vmap(view.source)(pair // view.num_destinations)
        dst = jax.vmap(view.destination)(pair % view.num_destinations)

        def score_one(s: jax.Array, d: jax.Array) -> jax.Array:
            scored = rule.score(u_view, UnitIdx(s), UnitIdx(d), g)
            return jnp.asarray(scored, jnp.float32)

        score = jax.vmap(score_one)(src, dst)
        ok = jnp.ones((number,), jnp.bool_)
    # A layer connects its own sources to its own destinations. That takes
    # the place of the network rule's window by level.
    ok = ok & member(scope.sources, src) & member(scope.destinations, dst)
    ok = ok & (src != dst)
    live = live_unit_mask(state.units)
    if live is not None:
        ok = ok & live[src] & live[dst]
    if bool(getattr(rule, "dedupe_live", False)):
        # Against the layer's own connections: another layer may join the
        # same two units.
        ok = ok & dedupe_live(run, src, dst, num_units, None)
    scores = jnp.where(ok, score, jnp.float32(-jnp.inf))
    if bool(getattr(rule, "dedupe_step", False)):
        scores = dedupe_step(scores, src, dst)

    selection = str(getattr(rule, "selection", default_selection(rule)))
    cap = getattr(rule, "max_new_per_step", None)
    # "top_k" takes its number from the cap, which such a rule must have.
    k = min(int(cap), number) if selection == "top_k" and cap is not None else number
    top = select(scores, src, dst, k, id_bound=num_units)
    top_src, top_dst = src[top], dst[top]
    # -inf is a veto, not a low rank: without the test a run with more free
    # slots than finite candidates would be filled with vetoed ones.
    growable = ok[top] & jnp.isfinite(scores[top])
    if selection == "threshold":
        threshold = jnp.asarray(rule.threshold(g), jnp.float32)
        growable = growable & (scores[top] >= threshold)
    if cap is not None:
        rank = jnp.cumsum(growable.astype(jnp.int32)) - 1
        growable = growable & (rank < jnp.int32(cap))

    def init_one(s: jax.Array, d: jax.Array) -> dict[str, jax.Array]:
        return dict(rule.init(u_view, UnitIdx(s), UnitIdx(d), g).fields)

    claim = GrowthClaim(
        growable=growable,
        # Every pair a layer may grow goes to a deeper level (checked when the
        # network is built), so none breaks the order of the units.
        violating=jnp.zeros((k,), jnp.bool_),
        values=commit_values(static, init_one, top_src, top_dst),
    )
    grown_run, overflowed, _ = xla_claim(run, claim)
    # What did not fit is dropped: the rule says `on_overflow = "drop"`.
    committed = jnp.sum(growable & ~overflowed, dtype=jnp.int32)
    return grown_run, committed


def _grow_weights[GS](
    scope: GrowScope,
    static: NetworkStatic,
    state: NetworkState[GS],
    run: Columns,
    store: Columns,
) -> tuple[Columns, Columns, Int32[Array, ""]]:
    """Grow shared weights of one layer back, each at every use of it.

    A weight is free when none of its uses is live. The rule proposes weights
    of the layer; the best free ones are grown: every row of the layer's run
    that names one becomes live again, and the weight's fields in the store
    are written, `init`'s where it writes and the default everywhere else, so
    that an optimizer's moments start again.

    Args:
        scope: The layer's rule, run and weights.
        static: Static network configuration.
        state: The state, for the units, the globals and the step counter.
        run: The connection columns of the layer's run of slots.
        store: The store of shared weights.

    Returns:
        The run's columns and the store, with the grown weights written, and
        how many weights were grown.
    """
    rule = scope.policy
    assert scope.weights is not None  # a rule that proposes weights has them
    first, count = scope.weights
    number = int(rule.proposals_per_proposer)
    u_view = UnitView(state.units)
    g = state.globals_
    view = LayerView(scope.sources, scope.destinations, scope.weights)
    key = jnp.uint32(proposer_key(scope.path))
    propose: Callable[..., Any] = rule.propose

    def propose_one(j: jax.Array) -> tuple[jax.Array, jax.Array]:
        rng = _propose_rngs(static.seed, state.step, key, j)
        weight_, score_ = propose(u_view, view, j, g, rng)
        return jnp.asarray(weight_, jnp.int32), jnp.asarray(score_, jnp.float32)

    weight, score = jax.vmap(propose_one)(jnp.arange(number, dtype=jnp.int32))
    # Counted from the layer's first weight; one that is not the layer's is
    # vetoed, and read as the first so that every gather stays in bounds.
    local = weight - jnp.int32(first)
    ok = (local >= 0) & (local < count)
    local = jnp.where(ok, local, jnp.int32(0))

    # Which weight each row of the run names, live or not: a pruned use keeps
    # its row, since nothing claims a slot in a shared layer's run.
    named = run[WEIGHT_INDEX.name] - jnp.int32(first)
    mine = (named >= 0) & (named < count)
    segment = jnp.where(mine, named, jnp.int32(count))
    live_uses = jax.ops.segment_sum(
        (mine & ~run[DEAD.name]).astype(jnp.int32), segment, num_segments=count
    )
    ok = ok & (live_uses[local] == 0)  # only a free weight is grown
    scores = jnp.where(ok, score, jnp.float32(-jnp.inf))
    if bool(getattr(rule, "dedupe_step", True)):
        # The same weight proposed twice in a step is one weight to grow.
        scores = dedupe_step(scores, local, local)

    selection = str(getattr(rule, "selection", default_selection(rule)))
    cap = getattr(rule, "max_new_per_step", None)
    k = min(int(cap), number) if selection == "top_k" and cap is not None else number
    top = select(scores, local, local, k, id_bound=count)
    chosen = local[top]
    growable = ok[top] & jnp.isfinite(scores[top])
    if selection == "threshold":
        threshold = jnp.asarray(rule.threshold(g), jnp.float32)
        growable = growable & (scores[top] >= threshold)
    if cap is not None:
        rank = jnp.cumsum(growable.astype(jnp.int32)) - 1
        growable = growable & (rank < jnp.int32(cap))

    # `init` is asked at one row that names the weight; the view reads the
    # weight's fields through it.
    slots = jnp.arange(run[DEAD.name].shape[0], dtype=jnp.int32)
    a_use = jax.ops.segment_min(slots, segment, num_segments=count)
    c_view = ConnView(run, store)

    def init_one(cid: jax.Array) -> dict[str, jax.Array]:
        return dict(rule.init(c_view, ConnIdx(cid), g).fields)

    written = jax.vmap(init_one)(a_use[chosen])
    place = jnp.where(growable, chosen + jnp.int32(first), jnp.int32(static.num_shared))
    defaults = {spec.name: spec for spec in static.conn_fields}
    new_store = dict(store)
    for name, column in store.items():
        value = (
            written[name].astype(column.dtype)
            if name in written
            else jnp.full((k,), np.asarray(defaults[name].default), column.dtype)
        )
        new_store[name] = column.at[place].set(value, mode="drop")

    grown = (
        jnp.zeros((count,), jnp.bool_)
        .at[jnp.where(growable, chosen, jnp.int32(count))]
        .set(True, mode="drop")
    )
    revived = mine & grown.at[segment].get(mode="fill", fill_value=False)
    new_run: Columns = dict(run)
    new_run[DEAD.name] = run[DEAD.name] & ~revived
    return new_run, new_store, jnp.sum(growable, dtype=jnp.int32)


def build_layer_growth_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    """Build the phase that grows connections inside each layer that has a rule.

    For each growth scope in turn: the layer's `propose` is called
    `proposals_per_proposer` times with a view of the layer, or its `score` for
    every pair of the layer's sources and destinations; a candidate
    outside the layer's two ends, with an end that is not a live unit, or (with
    `dedupe_live`) equal to a connection the layer has is vetoed; the rest are
    ordered by score, and as many as the layer's run has free slots are
    written there, with `init`'s values and the default of every other field.
    The state's `grown` is what every layer committed in the step.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class.
        static: static network configuration, holding the layout.

    Returns:
        The phase. It must only be built for a network one of whose layers
        grows (`phase_scopes(net, static).grow_conn` is not empty).
    """
    scopes = phase_scopes(net, static).grow_conn
    interval = int(getattr(net, "structural_interval", 1))

    def layer_growth_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        conns = list(state.conns)
        store: Columns = dict(state.shared)
        total = jnp.int32(0)
        for scope in scopes:
            span = (scope.run.start, scope.run.stop)
            bucket = conns[scope.run.bucket]
            run = {name: cut(column, span) for name, column in bucket.items()}
            always = (
                getattr(scope.policy, "trigger", "every_step") == "every_step"
                and interval == 1
            )

            # Bound per iteration: each branch is traced inside this loop.
            def grow(
                held: tuple[Columns, Columns], scope: GrowScope = scope
            ) -> tuple[Columns, Columns, Int32[Array, ""]]:
                columns, weights = held
                if proposes_weights(scope.policy):
                    return _grow_weights(scope, static, state, columns, weights)
                grown, count = _grow_scope(scope, static, state, columns)
                return grown, weights, count

            def skip(
                held: tuple[Columns, Columns],
            ) -> tuple[Columns, Columns, Int32[Array, ""]]:
                return held[0], held[1], jnp.int32(0)

            if always:
                grown_run, store, committed = grow((run, store))
            else:
                grown_run, store, committed = jax.lax.cond(
                    _fires(scope.policy, interval, state), grow, skip, (run, store)
                )
            conns[scope.run.bucket] = {
                name: put(column, span, grown_run[name])
                for name, column in bucket.items()
            }
            total = total + committed
        new_state = dataclasses.replace(
            state, conns=tuple(conns), shared=store, grown=total
        )
        return new_state, jnp.float32(0.0)

    return layer_growth_phase
