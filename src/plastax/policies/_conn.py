"""Policies written for one connection."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple, Protocol, runtime_checkable

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int32

from plastax._types import (
    ConnIdx,
    UnitIdx,
)
from plastax.monoid import MonoidTree, sum_
from plastax.rng import Rng
from plastax.views import ConnView, ConnWrite, UnitView


@runtime_checkable
class ForwardConnPolicy[Acc, GS](Protocol):
    """The connection half of the forward pass: one value per connection.

    The values arriving at a unit are reduced by the `combine` of that unit's
    `ForwardUnitPolicy`, whose `apply` then writes the unit. `map` must return
    what that `combine` reduces.

    A policy may declare, structurally (read with getattr, not part of this
    Protocol), `linear_input`: a unit field F such that `map` is exactly
    `WEIGHT * u[F, src]`. Paired with a unit half whose `combine` is one of
    `plastax.monoid.LINEAR_SEMIRINGS`, the accumulation is a sparse matrix
    product and the engine may compute it as one, without calling `map`. The
    declaration is trusted, so it must be true.

    Type Args:
        Acc: the per-connection value, reduced by the unit half's `combine`.
        GS: the global state type threaded through the network.
    """

    def map(
        self,
        u: UnitView,
        dst: UnitIdx,
        src: UnitIdx,
        c: ConnView,
        cid: ConnIdx,
        g: GS,
    ) -> Acc:
        """Compute the accumulator contribution of one incoming connection.

        Args:
            u: the unit view.
            dst: index of the destination unit.
            src: index of the source unit.
            c: the connection view.
            cid: index of the connection.
            g: the global state.

        Returns:
            The per-connection accumulator contribution.
        """
        ...


@runtime_checkable
class BackwardConnPolicy[Acc, GS](Protocol):
    """The connection half of the backward pass: one value per connection.

    The values are reduced at the connection's SOURCE by the `combine` of that
    unit's `BackwardUnitPolicy`. `linear_input` may be declared as on
    `ForwardConnPolicy`, with `map` exactly `WEIGHT * u[F, dst]`.

    Type Args:
        Acc: the per-connection value, reduced by the unit half's `combine`.
        GS: the global state type threaded through the network.
    """

    def map(
        self,
        u: UnitView,
        src: UnitIdx,
        dst: UnitIdx,
        c: ConnView,
        cid: ConnIdx,
        g: GS,
    ) -> Acc:
        """Compute the accumulator contribution of one outgoing connection.

        The first unit-id argument is the ACCUMULATOR TARGET, as in
        `ForwardConnPolicy.map` -- but backward accumulates into the
        connection's SOURCE, so it is `src` here where forward has `dst`. The
        argument ORDER is the same in both directions (target first); only
        which endpoint that is differs. `dst` is the connection's destination,
        whose value the reverse level walk has already finalized, and is
        therefore the one a backward map reads.

        Args:
            u: the unit view.
            src: index of the source unit -- this pass's accumulator target.
            dst: index of the destination unit, already finalized.
            c: the connection view.
            cid: index of the connection.
            g: the global state.

        Returns:
            The per-connection accumulator contribution.
        """
        ...


@runtime_checkable
class UpdateConnPolicy[Total, GS](Protocol):
    """Connection update policy: a contribution per use, a combine, one step.

    A weight is updated in three parts. `contribution` is called for every live
    connection that uses the weight and returns what that use adds. `combine`
    reduces the contributions of one weight to a total. `step` is called once
    for the weight, with the total, and returns what it writes. A weight used
    by one connection is the case of one use: its total is its contribution.

    `combine` may be any monoid, or a tree of them matching what `contribution`
    returns; `sum_` is the default and is what a gradient rule wants.

    A policy may declare, structurally (read with getattr, not part of this
    Protocol), `product_of`: two unit fields `(at_dst, at_src)` such that
    `contribution` is exactly `u[at_dst, dst] * u[at_src, src]`, with `combine`
    left as `sum_`. The totals of a layer are then a tensor product, which a
    layer hinted `plastax.Format.DENSE` requires, and the engine computes them
    without calling `contribution`. The declaration is trusted, so it must be
    true.

    `step` reads no units. A weight shared by many connections has many
    destinations, so whatever a rule needs from a unit is returned by
    `contribution` and reaches `step` in the total, or is kept as a field of
    the connection.

    Under a batched step (`make_step(..., batch_size=B)`) the contributions are
    combined over a weight's uses within each sample, the totals are averaged
    over the batch, and `step` is called once: with `sum_`, one step on the
    gradient of the batch-mean loss.

    Type Args:
        Total: what `contribution` returns and `combine` reduces.
        GS: the global state type threaded through the network.

    Attributes:
        combine: how the contributions of one weight are reduced to its total.
    """

    combine: MonoidTree = sum_

    def contribution(
        self,
        u: UnitView,
        dst: UnitIdx,
        src: UnitIdx,
        c: ConnView,
        cid: ConnIdx,
        g: GS,
    ) -> Total:
        """Compute what one use of a weight contributes to its update.

        Args:
            u: the unit view.
            dst: index of the destination unit.
            src: index of the source unit.
            c: the connection view.
            cid: index of the connection.
            g: the global state.

        Returns:
            This use's contribution, with the structure `combine` reduces.
        """
        ...

    def step(self, c: ConnView, cid: ConnIdx, g: GS, total: Total) -> ConnWrite:
        """Update one weight from the combined total of its uses.

        Args:
            c: the connection view.
            cid: index of the connection. For a weight shared by several
                connections, its lowest-indexed live use.
            g: the global state.
            total: the weight's contributions, reduced by `combine`.

        Returns:
            The ConnWrite for this connection: the weight and any other field
            the update keeps.
        """
        ...


@runtime_checkable
class PruneConnPolicy[GS](Protocol):
    """Connection pruning policy: tombstone connections by predicate.

    **Per weight.** In a layer that shares weights, a policy with
    ``per = "weight"`` (read structurally; ``"use"`` when absent) removes a
    weight at every use of it at once, which is what pruning a kernel entry
    means. Its predicate is `predicate(self, c, cid, g)`: it is given no unit
    view, as `UpdateConnPolicy.step` is given none, and is asked once for each
    shared weight that has a live use, with the weight's lowest live use as
    `cid`. A weight it holds for loses every use. Without ``per = "weight"``
    the predicate is asked for each use and removes that use alone; the weight
    and its other uses stay. A policy with ``per = "weight"`` on a layer that
    does not share is refused when the network is built.

    Type Args:
        GS: the global state type threaded through the network.
    """

    def predicate(
        self, u: UnitView, c: ConnView, cid: ConnIdx, g: GS
    ) -> Bool[Array, ""]:
        """Decide whether to tombstone one connection.

        Args:
            u: the unit view.
            c: the connection view.
            cid: index of the connection.
            g: the global state.

        Returns:
            A scalar bool; True to tombstone the connection.
        """
        ...


def prunes_per_weight(policy: object) -> bool:
    """Whether a pruning policy removes a shared weight at all its uses.

    Args:
        policy: A `PruneConnPolicy`, or None.

    Returns:
        True when the policy declares ``per = "weight"``.
    """
    return getattr(policy, "per", "use") == "weight"


@runtime_checkable
class ScoreAddConnPolicy[GS](Protocol):
    """Connection growth policy: scored candidates through the shared pipeline.

    The rule scores candidate pairs; the framework selects and commits them
    through the deterministic growth pipeline (validity window, optional
    dedupe stages, the total candidate order, per-source-level selection, and
    the in-order slot claim). Candidate production is the rule's
    ``candidates`` attribute (read structurally):

    - ``"exhaustive"`` (default): every ordered unit pair.
    - ``"shortlist"``: the M x M grid over the step's top-M most important
      units (one global importance ranking), M = ``shortlist_size``; requires
      an ``importance(u, i, g) -> Float[Array, ""]`` method. Importance ties
      break by ascending unit id. O(num_units + M^2) instead of
      O(num_units^2).
    - ``"shortlist_per_level"``: each source level draws its own M x M grid --
      top-M sources at that level x top-M destinations inside that level's
      gap window, both by importance. Topological mode only.

    Selection is the rule's ``selection`` (read structurally):

    - ``"top_k"`` (default): each source level's first ``max_new_per_level``
      finite candidates in the total order.
    - ``"threshold"``: those with score >= ``threshold(g)`` (a method, read
      per step), at most ``max_new_per_level``.
    - ``"all"``: every finite candidate.

    ``level_cap_scope`` (read structurally) scopes ``max_new_per_level``:
    ``"source_level"`` (default) applies it to each source level in turn, in
    both propagation models; ``"step"`` applies it once to the whole step --
    the first ``max_new_per_level`` qualifying candidates of the total order,
    whatever their source levels. Either way the winners are listed levels
    ascending, the total order within a level, and each claims a slot for its
    own source level. ``max_new_per_step`` (int, default None) then caps that
    list, level-ascending. The validity window is the rule's
    ``max_level_gap`` (default 1), ``direction`` (``"any"`` default,
    ``"deeper"``, ``"same_or_deeper"``) and ``allow_self_loops`` (default
    False). A score of -inf (or NaN, or any non-finite) vetoes a candidate.

    **Duplicates.** Nothing is deduplicated by default: a candidate equal to
    a live edge grows a *parallel edge*, and two equal candidates in one step
    grow two edges. Set ``dedupe_live = True`` to veto candidates equal to a
    live edge (costs a sort of the live keys every growth step) and/or
    ``dedupe_step = True`` to keep only the first copy, in the total
    candidate order, of equal candidates within the step.

    ``trigger`` gates the phase: ``"every_step"`` (default), ``("every", n)``
    (fires when ``step % n == 0``), ``"on_units_added"`` (fires when this
    step added units), or ``"when"`` (fires when the rule's ``when(g)``
    returns True). ``on_overflow`` is ``"flag"`` (default: dropped commits
    raise the state's ``overflow`` flag) or ``"error"`` (additionally raise
    at runtime). For growth whose cost follows the churn rather than the
    arena, see `ProposeAddConnPolicy`.

    **On a layer.** Given to a layer as ``grow=``, the rule scores every pair
    of the layer's sources and destinations, the sources in ascending order
    and for each the destinations, and what it grows is stored in the layer's
    own free slots. ``candidates`` is ``"exhaustive"``: a shortlist is refused.
    ``selection`` is ``"top_k"`` by default and takes its number from
    ``max_new_per_step``; ``on_overflow`` is ``"drop"``. The attributes that
    place growth by level are refused, as for a `ProposeAddConnPolicy` on a
    layer. ``score`` is called once per growth step with the units as the
    step left them; in a batched step those are the units reduced over the
    batch, so a score that needs each sample's own values (the mean over the
    batch of a product of two unit fields) cannot be written yet.

    Type Args:
        GS: the global state type threaded through the network.
    """

    def score(self, u: UnitView, src: UnitIdx, dst: UnitIdx, g: GS) -> Float[Array, ""]:
        """Score a candidate connection for growth.

        Args:
            u: the unit view.
            src: index of the candidate source unit.
            dst: index of the candidate destination unit.
            g: the global state.

        Returns:
            The candidate score; -inf vetoes the candidate.
        """
        ...

    def init(self, u: UnitView, src: UnitIdx, dst: UnitIdx, g: GS) -> ConnWrite:
        """Initialize a new connection selected for growth.

        Args:
            u: the unit view.
            src: index of the source unit.
            dst: index of the destination unit.
            g: the global state.

        Returns:
            The ConnWrite for the new edge.
        """
        ...


class Proposal(NamedTuple):
    """One growth proposal: a directed candidate edge and its priority.

    Attributes:
        src: proposed source unit id (int32 scalar).
        dst: proposed destination unit id (int32 scalar).
        score: the candidate's priority; ``-inf`` vetoes it.
    """

    src: Int32[Array, ""]
    dst: Int32[Array, ""]
    score: Float[Array, ""]


# The namedtuple field descriptors carry "Alias for field number N" docstrings
# that autodoc would document on top of the Attributes entries above
# (duplicate object descriptions under sphinx -W). The Attributes section is
# the documentation of record; silence the aliases.
for _field in Proposal._fields:
    getattr(Proposal, _field).__doc__ = None


class WeightProposal(NamedTuple):
    """One proposal to grow a shared weight back, at every use of it.

    What a layer that shares weights proposes in place of a pair of units: a
    weight of the layer that has no live use. See `ProposeAddConnPolicy`, "On
    a layer that shares weights".

    Attributes:
        weight: the proposed weight, as `LayerView.weight` or
            `LayerView.random_weight` gave it (int32 scalar).
        score: the candidate's priority; ``-inf`` vetoes it.
    """

    weight: Int32[Array, ""]
    score: Float[Array, ""]


for _field in WeightProposal._fields:
    getattr(WeightProposal, _field).__doc__ = None


@runtime_checkable
class ProposeAddConnPolicy[GS](Protocol):
    """Connection growth policy: bounded growth from sampled proposals.

    The counterpart of `ScoreAddConnPolicy` whose cost follows the churn, not the
    arena, and the default growth for networks with unit addition: a
    per-unit proposer lets every live unit, one spawned this step included,
    propose its own edges, num_units x P candidates instead of a
    num_units^2 grid.
    Instead of scoring a candidate grid, the policy emits proposals through
    `propose`, called `proposals_per_proposer` times (index `j`) for each
    proposing site. Who proposes is the rule's `proposer` (read structurally,
    default ``"per_unit"``):

    - ``"per_unit"``: every unit proposes; `propose(u, i, j, g, rng)` with `i`
      the proposing unit. Candidate order index is ``i * P + j``.
    - ``"per_connection"``: every live connection proposes;
      `propose(u, c, cid, j, g, rng)` with `cid` the proposing connection's
      arena slot (under Scheme-A sharding, its slot within the shard's band
      of `c`). Candidate order index is ``r * P + j`` with ``r`` the
      connection's rank in ascending ``(src, dst, occurrence)`` order over the
      live connections (occurrence counts parallel edges in ascending slot
      order). Rank and occurrence are global across shards, so a sharded
      step proposes and commits exactly what a single-device step does. A
      unit with no live connections proposes nothing.
    - ``"global"``: one proposer; `propose(u, j, g, rng)`. Order index ``j``.

    A rule given to a layer as ``grow=`` names no proposer: see "On a layer"
    below.

    Each proposal site receives its own counter-based `Rng`
    (see `plastax.rng`), keyed by the network seed, the step counter, the
    growth stream, the proposer (unit id, connection key, or 0) and `j` --
    so proposal streams vary per step and replay exactly. A rule is free to
    ignore `rng` and derive proposals from state instead.

    Downstream, every proposal passes the shared pipeline: the level-gap
    window (the rule's own `max_level_gap`, read structurally, default 1:
    `abs(level[dst] - level[src]) <= max_level_gap`, no self-loops), the
    opt-in dedupe stages, and each source level's `max_new_per_level`-bounded
    selection in the deterministic total candidate order. A score of -inf
    vetoes a proposal, as do ids outside [0, num_units).

    **Duplicates.** By default nothing checks a proposal against the live
    edges or this step's other proposals: a proposal equal to a live pair
    grows a *parallel edge* (the network becomes a multigraph; parallel edges
    contribute independently, so a weighted-sum forward sees their weights
    add), and two equal proposals in one step grow two edges. A policy that
    must never grow a duplicate either proposes only absent pairs by
    construction (the fast route) or sets `dedupe_live = True` (veto
    proposals equal to a live edge; costs a sort of the live keys every
    growth step) and/or `dedupe_step = True` (keep only the first copy, in
    the total candidate order, of equal proposals within the step).

    **On a layer.** A rule given to a layer connects one of the layer's
    sources to one of its destinations, and what it grows is stored in the
    layer's own free slots. It names no ``proposer`` and no ``on_overflow``:
    the rule is the layer's, and what does not fit in the layer's free slots
    is discarded with no overflow flagged. Its `propose` is
    `propose(self, u, where, j, g)`, called ``candidates`` times a step (an
    int of at least 1), with `where` a `plastax.LayerView` of the layer's
    sources and destinations and `j` the candidate's number
    (`plastax.ProposalIdx`); `where.rng(j)` gives the candidate's random
    numbers. A candidate for each unit is written from `j`, as
    `where.destination(j // 4)`. It reads ``dedupe_live``, ``dedupe_step``,
    ``selection`` (default ``"all"``; ``"top_k"`` takes its number from
    ``max_new_per_step``), ``threshold``, ``max_new_per_step``, ``trigger``
    and ``when``. The attributes that place growth by level
    (``max_level_gap``, ``direction``, ``allow_self_loops``,
    ``max_new_per_level``, ``level_cap_scope``) are not read on a layer, and
    a rule that sets one is refused when the network is built. A proposal
    with an end outside the layer, or that is not a live unit, is vetoed, and
    `dedupe_live` looks at the layer's own connections. A layer that grows has
    its sources on one level, so nothing it grows asks for a resort.

    **On a layer that shares weights.** The unit of growth is the weight: a
    weight with no live use is free, and growing it makes every one of its
    uses live again. The rule says ``proposes = "weights"`` (``"pairs"`` when
    absent) and its `propose` returns a `WeightProposal` naming one of the
    layer's weights (`LayerView.weight`, `LayerView.random_weight`); a
    proposal for a weight that has a live use is vetoed. Its `init` is
    `init(self, c, cid, g)`, with no units, and writes fields of the weight;
    every other field of the weight, an optimizer's moments included, starts
    again at its default. The layer has the weights it started with, so
    nothing overflows; ``dedupe_live`` has no meaning and is refused. The
    layer's pruning, if it has one, is per weight too
    (`PruneConnPolicy`, ``per = "weight"``).

    Type Args:
        GS: the global state type threaded through the network.

    Selection, the validity window (``max_level_gap``, ``direction``,
    ``allow_self_loops``), ``max_new_per_level`` / ``level_cap_scope`` /
    ``max_new_per_step``,
    ``trigger`` and ``on_overflow`` are the same rule attributes
    `ScoreAddConnPolicy` documents; proposals feed the same pipeline.

    ``proposals_per_proposer`` is how many proposals each proposing site of
    the network's own rule emits per step, a static int >= 1 (required
    there). It is read from the rule and is not a member of this protocol: a
    layer's rule says ``candidates`` in its place.
    """

    def propose(
        self,
        u: UnitView,
        i: UnitIdx,
        j: Int32[Array, ""],
        g: GS,
        rng: Rng,
    ) -> Proposal:
        """Emit proposal `j` of proposing unit `i` (the per-unit shape).

        The ``"per_connection"`` and ``"global"`` proposers use the
        signatures documented on the class; the declared `proposer` selects
        which shape is validated and called.

        Args:
            u: the unit view.
            i: the proposing unit (per-unit proposer).
            j: the proposal index, in [0, proposals_per_proposer).
            g: the global state.
            rng: this site's draw stream.

        Returns:
            The proposed edge and its priority. -inf vetoes it; ids outside
            [0, num_units) are vetoed too.
        """
        ...

    def init(self, u: UnitView, src: UnitIdx, dst: UnitIdx, g: GS) -> ConnWrite:
        """Initialize a new connection selected for growth.

        Args:
            u: the unit view.
            src: index of the source unit.
            dst: index of the destination unit.
            g: the global state.

        Returns:
            The ConnWrite for the new edge.
        """
        ...


def predicate_add_conn[GS](
    should_add: Callable[[UnitView, UnitIdx, UnitIdx, GS], Bool[Array, ""]],
    init: Callable[[UnitView, UnitIdx, UnitIdx, GS], ConnWrite],
    **params: Any,
) -> ScoreAddConnPolicy[GS]:
    """Adapt a boolean predicate to a `ScoreAddConnPolicy`.

    The predicate becomes a score of 0.0 (grow) or -inf (veto), with
    ``selection = "all"`` and ``dedupe_step = True`` -- every distinct pair
    the predicate admits is committed once per step, capacity allowing, which
    is the natural reading of a boolean growth rule. Both defaults (and any
    other growth-rule knob) can be overridden through ``params``.

    Type Args:
        GS: the global state type threaded through the network.

    Args:
        should_add: the predicate over (u, src, dst, g).
        init: the new-edge initializer, as `ScoreAddConnPolicy.init`.
        **params: growth-rule attributes set on the adapted rule
            (e.g. ``max_level_gap=2``, ``dedupe_live=True``).

    Returns:
        A rule satisfying `ScoreAddConnPolicy`.
    """

    class _PredicateRule:
        selection = "all"
        dedupe_step = True

        def score(
            self, u: UnitView, src: UnitIdx, dst: UnitIdx, g: GS
        ) -> Float[Array, ""]:
            grow = should_add(u, src, dst, g)
            out: Float[Array, ""] = jnp.where(
                grow, jnp.float32(0.0), jnp.float32(-jnp.inf)
            )
            return out

        def init(self, u: UnitView, src: UnitIdx, dst: UnitIdx, g: GS) -> ConnWrite:
            return init(u, src, dst, g)

    for key, value in params.items():
        setattr(_PredicateRule, key, value)
    _PredicateRule.__name__ = "PredicateAddConn"
    return _PredicateRule()
