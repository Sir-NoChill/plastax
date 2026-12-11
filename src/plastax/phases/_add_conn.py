"""The connection-growth phase and its retry."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from plastax import monoid
from plastax._types import (
    DEAD,
    LEVEL,
    Propagation,
    UnitIdx,
)
from plastax.network import Network
from plastax.policies import (
    ProposeAddConnPolicy,
    ScoreAddConnPolicy,
)
from plastax.state import (
    Columns,
    NetworkState,
    NetworkStatic,
    live_unit_mask,
)
from plastax.views import UnitView

if TYPE_CHECKING:
    pass
from plastax.phases._candidates import (
    apply_validity,
    candidates_grid,
    candidates_per_level,
    candidates_propose,
    candidates_propose_per_conn,
    candidates_propose_per_unit,
    candidates_shortlist,
    dedupe_live,
    dedupe_step,
    importance_scores,
)
from plastax.phases._claim import (
    TRITON_CLAIM_BLOCK,
    GrowthClaim,
    GrowthRemainder,
    count_live,
    free_block_length,
    pipeline_claim,
    raise_on_overflow,
    triton_claim,
    triton_claim_applies,
    xla_claim,
    xla_claim_buckets,
)
from plastax.phases._scopes import Phase, StepInputs, shard_axis_of
from plastax.phases._select import (
    commit_values,
    level_major,
    select,
    select_level_major,
    select_per_segment,
)


def build_add_conn_phase[GS](
    net: type[Network[GS]],
    static: NetworkStatic,
    *,
    overflow_sink: list[Bool[Array, ""]] | None = None,
    free_sink: list[Any] | None = None,
    growth: str = "auto",
    remainder_sink: list[Any] | None = None,
) -> Phase[GS]:
    """Select each source level's growth candidates and claim free slots.

    Candidates come from the rule. A `ProposeAddConnPolicy` emits
    `proposals_per_proposer` proposals per proposing site (`proposer`:
    "per_unit", the default, "per_connection" or "global"), each with its
    own keyed `Rng`. A `ScoreAddConnPolicy` scores the (src, dst) unit-id grid --
    the full num_units^2 grid, or, when the rule declares
    `candidates = "shortlist"` / `"shortlist_per_level"` (M =
    `shortlist_size`, with an `importance(u, i, g)` method), the M x M grid
    of that step's top-M most important units, globally or per source level
    (an O(num_units + M^2) shortlist replacing the O(num_units^2) sweep).
    Every candidate then passes the validity window (see `apply_validity`):
    `abs(level[dst] - level[src]) <= max_level_gap` (default 1), the rule's
    `direction`, and no self-loops unless `allow_self_loops`. In TOPOLOGICAL
    mode a bucket only sources candidates from units at its own level
    (matching NetworkBuilder.finalize's bucket-of-conn convention);
    PIPELINE's single bucket accepts a source at any level, since every live
    conn lives in one flat arena regardless of source level -- the window
    itself is still consulted in both modes, only the destination bucket
    differs.

    Nothing is deduplicated by default, for either rule kind: a candidate
    equal to a live edge grows a parallel edge. With `dedupe_live`,
    candidates already present as a live edge are vetoed (each candidate's
    pair id binary-searched against the sorted live pair ids -- no
    num_units**2 occupancy grid); with `dedupe_step`, equal candidates
    within the step keep only their first copy in the total order. Each
    source level then selects independently (`selection`: top_k of
    `max_new_per_level`, threshold or all) in the total candidate order
    `(-score, src, dst, candidate index)` -- in both propagation models, the
    PIPELINE bucket's winners grouped by source level -- unless the rule sets
    `level_cap_scope = "step"`, under which `max_new_per_level` caps the
    whole step's winners in the total order, whatever their source levels.
    The winners are listed levels ascending, the total order within a level,
    and `max_new_per_step` caps that list. When every bucket draws from one
    shared candidate list (everything but `"shortlist_per_level"`), the list
    is scored and sorted into that order once, and each bucket takes its own
    source level's members (`select_per_segment`). A candidate with a non-finite score
    is never committed -- the framework scores every invalid candidate
    -inf, and a growth policy returns -inf to veto one it must never grow
    (e.g. a non-deeper edge) -- so a bucket with more free slots than
    finite-scored candidates leaves the surplus empty rather than
    back-filling with vetoed edges. With a unit capacity
    (`Network.config.unit_capacity`), both endpoints must be live units: a slot
    holding none is never a candidate, a proposer, or shortlisted.

    The slot claim depends on the propagation model. TOPOLOGICAL claims in
    candidate order over each bucket's own `dead` mask: the rank-th growable
    candidate lands in the rank-th free slot, in slot order, and a level never
    uses another level's bucket. PIPELINE (`pipeline_claim`) gives each source
    level the dead slots its former connections left, then spills to the
    bucket's never-used tail (`NetworkState.tail_start`), levels ascending.
    For TOPOLOGICAL, `growth` picks the claim engine: "xla" (`xla_claim`, any
    backend and under Scheme-A sharding: per-block free counts, a search, and
    one scatter per column, dropping uncommitted candidates out of range);
    "triton" (`triton_claim`, one jax_triton kernel placing and writing every
    column of every bucket plus one clearing `DEAD`, on an NVIDIA GPU with the
    `triton` extra); or "auto", which takes "triton" where it is available
    and the step is unsharded. Both choose the same slots and raise the same
    flags; a "triton" request that cannot run (no NVIDIA GPU or jax_triton,
    Scheme-A sharding, more than `TRITON_CLAIM_MAX_FIELDS` connection
    columns, a bucket capacity not a multiple of 4) uses "xla".

    Overflow is a real (growable, top-k-selected) candidate left without a
    slot: its own bucket ran out of dead slots (TOPOLOGICAL), or its level's
    dead slots and the tail both ran out (PIPELINE). It is dropped and the
    flag is raised via `overflow_sink` rather than committed; the dropped
    candidates go to `remainder_sink`, for the Driver's growth-only retry
    (`build_growth_retry`). A committed candidate whose destination is not
    strictly deeper than its source (the window admits same-level and
    behind-src pairs) sets `needs_resort`, since it breaks the leveling
    invariant that every edge sources from a level strictly below its
    destination.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class, supplying the add_conn policy.
        static: static network configuration giving the arena shapes.
        overflow_sink: optional length-1 out-parameter overwritten with
            this call's computed overflow flag.
        free_sink: optional per-bucket `(free counts per block, block
            length)` left by a fused forward (`build_fused_forward_prune_phase`)
            for this step's dead masks: `triton_claim`'s `block_counts` when in
            its 256-slot blocks, and regrouped for the XLA claim in place of
            `count_free_blocks`.
        growth: The free-slot claim engine: "auto", "xla", or "triton".
        remainder_sink: optional length-1 out-parameter overwritten with
            this call's `GrowthRemainder`: the candidates it dropped, for
            `build_growth_retry` to claim after a regrow.

    Returns:
        The add_conn phase function.

    Raises:
        ValueError: If `growth` is not one of the engines.
    """
    ac = net.resolved().grow_conn
    assert ac is not None  # build_phases only calls this when set
    num_units = static.num_units
    num_buckets = len(static.level_capacities)
    max_level_gap = int(getattr(ac, "max_level_gap", 1))
    is_pipeline = net.config.propagation is Propagation.PIPELINE

    # Scheme-A sharding: the conn arena is split across `num_shards` devices on
    # its capacity axis, so the slot claim below runs over each shard's own
    # slice and coordinates growth across shards with collectives -- entirely
    # device-resident, no host round-trip. Both reduce to the single-device
    # identity (num_shards == 1, shard_axis is None) when unsharded.
    shard_axis = shard_axis_of(static)
    num_shards = static.sharding.num_shards if static.sharding is not None else 1

    # Optional candidate reduction: `candidates = "shortlist"` (M =
    # `shortlist_size`, with an `importance(u, i, g)` method) shortlists the M
    # most important units each step and draws candidates only from that M x M
    # grid, cutting the per-step cost from O(num_units^2) to
    # O(num_units + M^2).
    #
    # `candidates = "shortlist_per_level"` instead draws each bucket its own
    # M x M grid -- top-M sources at that bucket's source level x top-M
    # destinations inside its gap window -- so every transition of a layered
    # net is served. A global top-M can concentrate on one level and starve a
    # bucket, letting sparsity drift down; per-level is the fix. It is
    # levels-based, hence topological only.
    # Proposal growth (ProposeAddConnPolicy) replaces the grid as the candidate
    # source: each proposing site emits `proposals_per_proposer` (src, dst,
    # score) triples and everything downstream -- routing, window, selection,
    # slot claim, init -- is shared with the grid path.
    if growth not in ("auto", "xla", "triton"):
        raise ValueError(f"build_add_conn_phase: unknown growth engine {growth!r}")
    use_propose = isinstance(ac, ProposeAddConnPolicy)
    # Both strategies share the two opt-in dedupe stages (default False:
    # parallel edges and within-step repeats are allowed by design).
    ded_live = bool(getattr(ac, "dedupe_live", False))
    ded_step = bool(getattr(ac, "dedupe_step", False))
    selection = str(getattr(ac, "selection", "top_k"))
    max_new_per_level = getattr(ac, "max_new_per_level", None)
    max_new_per_step = getattr(ac, "max_new_per_step", None)
    # Under "step", max_new_per_level caps the whole step's winners in the
    # total order instead of each source level's; `all` has no cap to scope.
    step_scope = (
        str(getattr(ac, "level_cap_scope", "source_level")) == "step"
        and selection != "all"
    )
    threshold_fn = getattr(ac, "threshold", None)
    direction = str(getattr(ac, "direction", "any"))
    allow_self_loops = bool(getattr(ac, "allow_self_loops", False))
    trigger = getattr(ac, "trigger", "every_step")
    when_fn = getattr(ac, "when", None)
    on_overflow = str(getattr(ac, "on_overflow", "flag"))
    proposer = str(getattr(ac, "proposer", "per_unit")) if use_propose else ""
    # Read from the rule, which the network's checks have passed.
    num_proposals = (
        int(getattr(ac, "proposals_per_proposer", 0))
        if isinstance(ac, ProposeAddConnPolicy)
        else 0
    )
    total_conn_slots = sum(static.level_capacities)

    candidates_kind = (
        str(getattr(ac, "candidates", "exhaustive")) if not use_propose else ""
    )
    importance_fn = getattr(ac, "importance", None)
    shortlist_size = getattr(ac, "shortlist_size", None)
    use_shortlist = (
        not use_propose
        and candidates_kind in ("shortlist", "shortlist_per_level")
        and shortlist_size is not None
        and 0 < shortlist_size < num_units
    )
    use_per_level = use_shortlist and candidates_kind == "shortlist_per_level"
    if candidates_kind == "shortlist_per_level" and is_pipeline:
        raise ValueError(
            'candidates = "shortlist_per_level" is levels-based and so '
            "topological-only; PIPELINE networks use the global shortlist."
        )
    pool_side = (
        int(shortlist_size)
        if use_shortlist and shortlist_size is not None
        else num_units
    )
    # Static (Python-int) candidate-pool bound: selection requires
    # k <= pool size, and a small test network's pool can undercut a
    # generous max_new_per_level.
    if use_propose:
        pool = {
            "per_unit": num_units * num_proposals,
            "per_connection": total_conn_slots * num_proposals,
            "global": num_proposals,
        }[proposer]
    else:
        pool = pool_side * pool_side
    if selection == "all":
        k = pool
    else:
        assert max_new_per_level is not None  # _validate_growth_knobs
        k = max(0, min(int(max_new_per_level), pool))
    use_triton = k > 0 and triton_claim_applies(static, growth)

    # Every candidate grid is built inside the traced phase, never here: this
    # builder runs eagerly (outside jit), where a num_units^2 grid would be a
    # real allocation held by the phase closure -- even for a proposal or
    # shortlist policy that never reads it (4 * num_units^2 bytes per column,
    # terabytes at a million units). Traced, an unused grid is dead code.

    def add_conn_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], GrowthRemainder]:
        del inputs
        units = state.units
        g = state.globals_
        u_view = UnitView(units)
        unit_level = units[LEVEL.name]
        # Growth connects live units only: a slot holding none never ranks in
        # a shortlist, never proposes, and is never a candidate endpoint.
        live = live_unit_mask(units)

        def ranked_importance() -> jax.Array:
            assert importance_fn is not None  # only called when shortlisting
            imp = importance_scores(importance_fn, u_view, g, num_units)
            if live is None:
                return imp
            return jnp.where(live, imp, -jnp.inf)

        # Per-level shortlisting draws each bucket its own grid in the loop
        # below; every other mode reuses this one global grid. Its per-bucket
        # window (`apply_validity`) is also computed in the loop, cheap on the
        # shared grid. The global grid is built unconditionally so the loop's
        # two branches both bind flat_src/flat_dst; when per-level it is the
        # (small) top-M grid and goes unused, dead-code-eliminated -- never the
        # num_units^2 full grid.
        imp = ranked_importance() if use_per_level else None
        if isinstance(ac, ProposeAddConnPolicy):
            # The proposals are this step's global candidate list: computed
            # once, filtered per bucket in the loop. The flat layout is the
            # total order's candidate index (i*P+j / r*P+j / j), and every
            # site's rng is keyed by (seed, step, growth stream, site, j).
            if proposer == "per_unit":
                global_src, global_dst, p_score, in_range = candidates_propose_per_unit(
                    ac.propose,
                    u_view,
                    g,
                    num_proposals,
                    num_units,
                    seed=static.seed,
                    step=state.step,
                )
                if live is not None:
                    in_range = in_range & jnp.repeat(
                        live, num_proposals, total_repeat_length=in_range.shape[0]
                    )
            elif proposer == "per_connection":
                global_src, global_dst, p_score, in_range = candidates_propose_per_conn(
                    ac.propose,
                    u_view,
                    state.conns,
                    g,
                    num_proposals,
                    num_units,
                    seed=static.seed,
                    step=state.step,
                    shard_axis=shard_axis,
                    num_shards=num_shards,
                )
            else:
                global_src, global_dst, p_score, in_range = candidates_propose(
                    ac.propose,
                    u_view,
                    g,
                    num_proposals,
                    num_units,
                    seed=static.seed,
                    step=state.step,
                )
        elif use_shortlist:
            global_src, global_dst = candidates_shortlist(
                ranked_importance(), pool_side
            )
        else:
            global_src, global_dst = candidates_grid(num_units)

        def scored(s: jax.Array, d: jax.Array, ok: jax.Array) -> jax.Array:
            assert isinstance(ac, ScoreAddConnPolicy)  # the score path only
            raw = ac.score(u_view, UnitIdx(s), UnitIdx(d), g)
            return jnp.where(ok, raw.astype(jnp.float32), jnp.float32(-jnp.inf))

        def init_one(s: jax.Array, d: jax.Array) -> dict[str, jax.Array]:
            # ConnWrite is not pytree-registered (views.py); unwrap .fields
            # to a plain dict before vmap, matching _build_conn_update /
            # _apply_masked's UnitWrite handling in sweep.py.
            write = ac.init(u_view, UnitIdx(s), UnitIdx(d), g)
            return dict(write.fields)

        def bucket_valid(
            bucket_idx: int, flat_src: jax.Array, flat_dst: jax.Array
        ) -> jax.Array:
            valid = apply_validity(
                flat_src,
                flat_dst,
                unit_level,
                bucket_idx,
                max_level_gap,
                is_pipeline,
                direction,
                allow_self_loops,
            )
            if use_propose:
                valid = valid & in_range
            if live is not None:
                valid = valid & live[flat_src] & live[flat_dst]
            if ded_live:
                valid = valid & dedupe_live(
                    state.conns[bucket_idx], flat_src, flat_dst, num_units, shard_axis
                )
            return valid

        def scores_of(
            flat_src: jax.Array, flat_dst: jax.Array, valid: jax.Array
        ) -> jax.Array:
            if use_propose:
                flat_scores = jnp.where(valid, p_score, jnp.float32(-jnp.inf))
            else:
                flat_scores = jax.vmap(scored)(flat_src, flat_dst, valid)
            if ded_step:
                flat_scores = dedupe_step(flat_scores, flat_src, flat_dst)
            return flat_scores

        # Per bucket: its candidates (src, dst), their validity and scores,
        # its k winners' indices in the total order, and which winner slots
        # hold a candidate.
        selections: list[tuple[jax.Array, ...]] = []
        if use_per_level:
            assert imp is not None  # use_per_level implies importance is set
            grids = []
            for bucket_idx in range(num_buckets):
                flat_src, flat_dst = candidates_per_level(
                    imp, unit_level, bucket_idx, pool_side, max_level_gap, direction
                )
                valid = bucket_valid(bucket_idx, flat_src, flat_dst)
                grids.append(
                    (flat_src, flat_dst, valid, scores_of(flat_src, flat_dst, valid))
                )
            if step_scope:
                # One cap over every level's grid. Concatenated levels
                # ascending, the grids keep the candidate index order, so the
                # total order over them is the reference's.
                cat_src, cat_dst, cat_valid, cat_scores = (
                    jnp.concatenate(cols) for cols in zip(*grids, strict=True)
                )
                k_step = min(int(max_new_per_level or 0), int(cat_src.shape[0]))
                top_idx = select(
                    cat_scores, cat_src, cat_dst, k_step, id_bound=num_units
                )
                top_level = unit_level[cat_src[top_idx]]
                for bucket_idx in range(num_buckets):
                    selections.append(
                        (
                            cat_src,
                            cat_dst,
                            cat_valid,
                            cat_scores,
                            top_idx,
                            top_level == bucket_idx,
                        )
                    )
            else:
                for flat_src, flat_dst, valid, flat_scores in grids:
                    top_idx = select(
                        flat_scores, flat_src, flat_dst, k, id_bound=num_units
                    )
                    filled = jnp.ones((k,), jnp.bool_)
                    selections.append(
                        (flat_src, flat_dst, valid, flat_scores, top_idx, filled)
                    )
        else:
            # Every bucket draws from the one shared candidate list. A
            # topological bucket admits only candidates sourced at its own
            # level, so the buckets' valid sets partition the list by source
            # level (PIPELINE keeps a single bucket): each candidate can only
            # be valid for its source level's bucket, and every other bucket
            # scores it -inf. Validity therefore merges into one mask, and
            # scoring, the within-step dedupe (a pair's copies share a source,
            # so a bucket) and the total-order sort run once over the whole
            # list. Each bucket's winners are then its own members in that
            # order, which is what a sort of the list with every other level
            # vetoed puts ahead of its first -inf candidate.
            valid = bucket_valid(0, global_src, global_dst)
            for bucket_idx in range(1, num_buckets):
                valid = valid | bucket_valid(bucket_idx, global_src, global_dst)
            flat_scores = scores_of(global_src, global_dst, valid)
            src_level = unit_level[global_src].astype(jnp.int32)
            if is_pipeline:
                assert num_buckets == 1  # PIPELINE keeps one bucket
                # The single bucket's winners, level-major: the step cap
                # below and the claim consume them levels ascending.
                if step_scope:
                    top_idx, filled = select_per_segment(
                        flat_scores,
                        global_src,
                        global_dst,
                        jnp.zeros(global_src.shape, jnp.int32),
                        1,
                        k,
                        id_bound=num_units,
                    )[0]
                    top_idx, filled = level_major(top_idx, filled, src_level[top_idx])
                else:
                    # Levels are below num_units (cosmetic, but bounded).
                    top_idx, filled = select_level_major(
                        flat_scores,
                        global_src,
                        global_dst,
                        src_level,
                        k,
                        num_units,
                        id_bound=num_units,
                    )
                selections.append(
                    (global_src, global_dst, valid, flat_scores, top_idx, filled)
                )
            elif step_scope:
                # One cap over all levels: the step's first k in the total
                # order, each claimed by its own source level's bucket.
                top_idx, filled = select_per_segment(
                    flat_scores,
                    global_src,
                    global_dst,
                    jnp.zeros(global_src.shape, jnp.int32),
                    1,
                    k,
                    id_bound=num_units,
                )[0]
                top_level = src_level[top_idx]
                for bucket_idx in range(num_buckets):
                    selections.append(
                        (
                            global_src,
                            global_dst,
                            valid,
                            flat_scores,
                            top_idx,
                            filled & (top_level == bucket_idx),
                        )
                    )
            else:
                for top_idx, filled in select_per_segment(
                    flat_scores,
                    global_src,
                    global_dst,
                    src_level,
                    num_buckets,
                    k,
                    id_bound=num_units,
                ):
                    selections.append(
                        (global_src, global_dst, valid, flat_scores, top_idx, filled)
                    )

        claims: list[GrowthClaim] = []
        claim_levels: list[jax.Array] = []
        for flat_src, flat_dst, valid, flat_scores, top_idx, filled in selections:
            top_src = flat_src[top_idx]
            top_dst = flat_dst[top_idx]
            top_valid = valid[top_idx]
            # A candidate is growable only if its score is finite. `scored`
            # sends every framework-invalid candidate (out-of-window, wrong
            # source level, or a duplicate of a live edge) to -inf, and a growth
            # policy likewise returns -inf to *veto* a candidate it must never
            # grow (e.g. a non-deeper edge that would break leveling) rather
            # than merely rank it last. Gating commitment on finiteness makes
            # -inf a hard veto: without it, a bucket whose free slots outnumber
            # its finite-scored candidates would back-fill the surplus with
            # vetoed edges, since top_k still surfaces them and `has_room`
            # alone would admit them.
            top_growable = filled & top_valid & jnp.isfinite(flat_scores[top_idx])
            if selection == "threshold":
                assert threshold_fn is not None  # _validate_growth_knobs
                thresh = jnp.asarray(threshold_fn(g), jnp.float32)
                top_growable = top_growable & (flat_scores[top_idx] >= thresh)

            # A committed candidate whose destination is not strictly
            # deeper than its source breaks the leveling invariant, so it
            # marks the network as needing a topological resort.
            level_preserving = unit_level[top_dst] > unit_level[top_src]
            values = commit_values(static, init_one, top_src, top_dst)
            claims.append(
                GrowthClaim(
                    growable=top_growable,
                    violating=~level_preserving,
                    values=values,
                )
            )
            claim_levels.append(unit_level[top_src])

        # The per-step cap applies across levels, level-ascending and in
        # selection order within a level: a growable candidate whose global
        # growable rank reaches the cap is dropped (it does not overflow --
        # the cap, not capacity, excluded it).
        if max_new_per_step is not None:
            cap = jnp.int32(max_new_per_step)
            prior = jnp.int32(0)
            capped: list[GrowthClaim] = []
            for claim in claims:
                grow32 = claim.growable.astype(jnp.int32)
                rank = jnp.cumsum(grow32) - 1 + prior
                capped.append(
                    dataclasses.replace(claim, growable=claim.growable & (rank < cap))
                )
                prior = prior + grow32.sum()
            claims = capped

        # Claim free slots for every bucket's growable candidates, in
        # candidate order, and write them. The claim is a prefix in the
        # free-slot order: the i-th growable candidate takes the i-th free
        # slot, the rest overflow.
        new_conns: list[Columns]
        tail_start = state.tail_start
        # The pipeline and Triton claims count their growth as the change in
        # live connections (unused, and so never computed, by the XLA claim).
        live_before = count_live(state.conns)

        def live_growth(conns: list[Columns]) -> jax.Array:
            grown = count_live(tuple(conns)) - live_before
            if shard_axis is not None:
                # Each shard counts its own slice of the arena; the step's
                # total is their sum, replicated like every other scalar on
                # the state.
                grown = monoid.sum_.collective(grown, shard_axis)
            return grown

        if is_pipeline:
            # One bucket: each level's own dead slots, then the shared tail.
            new_bucket, overflowed_p, resort_p, tail_start = pipeline_claim(
                state.conns[0],
                claims[0],
                claim_levels[0],
                unit_level,
                state.tail_start,
                shard_axis=shard_axis,
                num_shards=num_shards,
            )
            new_conns = [new_bucket]
            overflow, reassigning = jnp.any(overflowed_p), jnp.any(resort_p)
            grown_count = live_growth(new_conns)
            dropped = overflowed_p[None]
        elif use_triton:
            # A fused prune sweep's counts, when it made them in this claim's
            # blocks (see build_phases); otherwise triton_claim counts.
            fused_counts = None
            if free_sink is not None and all(
                entry is not None
                and entry[1] == free_block_length(cap, TRITON_CLAIM_BLOCK)
                for entry, cap in zip(free_sink, static.level_capacities, strict=True)
            ):
                fused_counts = [entry[0] for entry in free_sink]
            new_conns, overflow, reassigning, dropped = triton_claim(
                list(state.conns), claims, block_counts=fused_counts
            )
            grown_count = live_growth(new_conns)
        else:
            if jax.default_backend() == "gpu":
                # A GPU runs the claim's many small kernels one after another,
                # so the buckets share them.
                new_conns, overflowed_x, resort_x = xla_claim_buckets(
                    state.conns,
                    claims,
                    shard_axis=shard_axis,
                    num_shards=num_shards,
                    free_counts=free_sink,
                )
            else:
                # XLA:CPU overlaps one bucket's claim with the other buckets'
                # selection (one sort per bucket for a per-level shortlist),
                # which a joint claim would have to wait for.
                per_bucket = [
                    xla_claim(
                        bucket_conns,
                        claim,
                        shard_axis=shard_axis,
                        num_shards=num_shards,
                        free_counts=None if free_sink is None else free_sink[b],
                    )
                    for b, (bucket_conns, claim) in enumerate(
                        zip(state.conns, claims, strict=True)
                    )
                ]
                new_conns = [out[0] for out in per_bucket]
                overflowed_x = jnp.stack([out[1] for out in per_bucket])
                resort_x = jnp.stack([out[2] for out in per_bucket])
            # One reduction for both flags over every bucket.
            either = jnp.any(jnp.stack([overflowed_x, resort_x]), axis=(1, 2))
            overflow, reassigning = either[0], either[1]
            # Each committed candidate turns one distinct free slot live, so
            # the committed count is the growth. It is replicated already: it
            # needs no second pass over the dead masks, nor a collective.
            committed = jnp.stack([claim.growable for claim in claims]) & ~overflowed_x
            grown_count = jnp.sum(committed, dtype=jnp.int32)
            dropped = overflowed_x
        if on_overflow == "error":
            # Raises inline when the phase runs eagerly; under jit the
            # callback raises on the host when the step is consumed
            # (best-effort asynchronous, like any runtime error in XLA).
            jax.debug.callback(raise_on_overflow, overflow)
        new_state = dataclasses.replace(
            state,
            conns=tuple(new_conns),
            needs_resort=state.needs_resort | reassigning,
            grown=grown_count.astype(jnp.int32),
            overflow=overflow,
            tail_start=tail_start,
        )
        remainder = GrowthRemainder(
            claims=tuple(
                dataclasses.replace(claim, growable=dropped[b])
                for b, claim in enumerate(claims)
            ),
            levels=tuple(lvl.astype(jnp.int32) for lvl in claim_levels),
        )
        return new_state, remainder

    def nothing_dropped() -> GrowthRemainder:
        # The remainder of a growth phase its trigger skipped: same shapes as
        # add_conn_phase's, nothing to claim.
        values = {
            spec.name: jnp.zeros((k,), spec.dtype)
            for spec in static.conn_fields
            if spec.name != DEAD.name
        }
        claim = GrowthClaim(
            growable=jnp.zeros((k,), jnp.bool_),
            violating=jnp.zeros((k,), jnp.bool_),
            values=values,
        )
        return GrowthRemainder(
            claims=(claim,) * num_buckets,
            levels=(jnp.zeros((k,), jnp.int32),) * num_buckets,
        )

    interval = int(net.config.structural_interval)
    gated: Callable[
        [NetworkState[GS], StepInputs], tuple[NetworkState[GS], GrowthRemainder]
    ]
    if trigger == "every_step" and interval == 1:
        gated = add_conn_phase
    else:

        def gated(
            state: NetworkState[GS], inputs: StepInputs
        ) -> tuple[NetworkState[GS], GrowthRemainder]:
            fire = jnp.bool_(True)
            if interval > 1:
                fire = fire & ((state.step % jnp.int32(interval)) == jnp.int32(0))
            if trigger == "on_units_added":
                fire = fire & (state.units_added > jnp.int32(0))
            elif trigger == "when":
                assert when_fn is not None  # _validate_growth_knobs
                fire = fire & jnp.asarray(when_fn(state.globals_), jnp.bool_)
            elif isinstance(trigger, tuple):  # ("every", n): step % n == 0
                fire = fire & ((state.step % jnp.int32(trigger[1])) == jnp.int32(0))

            def skip(
                st: NetworkState[GS], _: StepInputs
            ) -> tuple[NetworkState[GS], GrowthRemainder]:
                return (
                    dataclasses.replace(
                        st, grown=jnp.int32(0), overflow=jnp.bool_(False)
                    ),
                    nothing_dropped(),
                )

            out: tuple[NetworkState[GS], GrowthRemainder] = jax.lax.cond(
                fire, add_conn_phase, skip, state, inputs
            )
            return out

    # Named like the phase it wraps (add_conn_phase, or gated for a trigger).
    @functools.wraps(gated, assigned=("__name__", "__qualname__"))
    def sinked(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        # Written OUTSIDE any trigger/interval cond: a sink write inside a
        # traced branch would leak the branch-local tracer.
        new_state, remainder = gated(state, inputs)
        if overflow_sink is not None:
            overflow_sink[0] = new_state.overflow
        if remainder_sink is not None:
            remainder_sink[0] = remainder
        return new_state, jnp.float32(0.0)

    return sinked


def build_growth_retry[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Callable[
    [NetworkState[GS], GrowthRemainder], tuple[NetworkState[GS], GrowthRemainder]
]:
    """Claim an overflowing growth phase's dropped candidates, after a regrow.

    The second half of growth's overflow recovery: the step ran once, its
    growth phase dropped the candidates in `remainder` (`build_add_conn_phase`'s
    `remainder_sink`), and the `Driver` grew the full buckets. This claims those
    candidates, in the total order, into the state's free slots -- the same
    claim rule as the step (`xla_claim_buckets` per TOPOLOGICAL bucket,
    `pipeline_claim` for PIPELINE) with the values the step already computed.
    An overflowing level claimed every free slot it may use before dropping a
    candidate, and a regrow appends never-used slots at the end of a bucket,
    so its remainder lands in exactly the slots growth would have filled had
    the bucket been that large from the start. No other phase runs and the
    step counter is untouched.

    The returned state's `grown` adds the newly committed edges to the step's,
    its `overflow` is whether candidates are still left (the bucket must grow
    again), and `needs_resort` also counts the new edges.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: The network's trait class.
        static: The regrown static configuration.

    Returns:
        `(state, remainder) -> (state, still dropped)`.
    """
    shard_axis = shard_axis_of(static)
    num_shards = static.sharding.num_shards if static.sharding is not None else 1
    is_pipeline = net.config.propagation is Propagation.PIPELINE

    def retry(
        state: NetworkState[GS], remainder: GrowthRemainder
    ) -> tuple[NetworkState[GS], GrowthRemainder]:
        claims = remainder.claims
        tail_start = state.tail_start
        if is_pipeline:
            new_bucket, dropped_p, resort_p, tail_start = pipeline_claim(
                state.conns[0],
                claims[0],
                remainder.levels[0],
                state.units[LEVEL.name],
                state.tail_start,
                shard_axis=shard_axis,
                num_shards=num_shards,
            )
            new_conns, dropped, resort = [new_bucket], dropped_p[None], resort_p[None]
        else:
            new_conns, dropped, resort = xla_claim_buckets(
                state.conns, claims, shard_axis=shard_axis, num_shards=num_shards
            )
        committed = jnp.stack([claim.growable for claim in claims]) & ~dropped
        new_state = dataclasses.replace(
            state,
            conns=tuple(new_conns),
            needs_resort=state.needs_resort | jnp.any(resort),
            grown=state.grown + jnp.sum(committed, dtype=jnp.int32),
            overflow=jnp.any(dropped),
            tail_start=tail_start,
        )
        left = GrowthRemainder(
            claims=tuple(
                dataclasses.replace(claim, growable=dropped[b])
                for b, claim in enumerate(claims)
            ),
            levels=remainder.levels,
        )
        return new_state, left

    return retry
