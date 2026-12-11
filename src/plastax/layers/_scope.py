"""Where each policy of a network applies: forward, backward, update and prune.

A network's policy is the default and a layer may have its own, or none. In one
phase every element then has one policy or none, and the phase is computed over
the elements that have it: runs of unit ids, and runs of slots in each bucket.
`scopes` works those runs out from the resolved table, the build record and the
layout.

A phase may have several policies, each on its own layers. In the forward and
backward passes the units that reduce in the same way share one accumulator,
and each connection policy is reduced into the accumulator of the units it is
sent to.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import jax
import numpy as np

from plastax._types import Format, Propagation
from plastax.layers._growth import ends, growing, population, store_spans
from plastax.layers._module import BuildError, _show
from plastax.layers._record import ConnBlock, Record
from plastax.layers._resolve import PolicyTable, _same, resolve
from plastax.state import NetworkStatic, Pooling, Run, Span, UnitRun

if TYPE_CHECKING:
    from plastax.network import Network

type ScopedPhase = Literal["forward", "backward", "update", "prune"]

type PassName = Literal["forward", "backward"]

# The phases a layer may differ from its network in, so far: all but growth.
SCOPED_PHASES: tuple[ScopedPhase, ...] = ("forward", "backward", "update", "prune")
# For each pass, the end of a connection that receives what it sends.
_RECEIVING_END: dict[PassName, Literal["dst", "src"]] = {
    "forward": "dst",
    "backward": "src",
}


@dataclass(frozen=True)
class UnitScope:
    """The one unit policy of a phase, and the units it applies to.

    Attributes:
        policy: The policy.
        spans: The unit ids it applies to, as runs `(start, stop)` in ascending
            order with adjacent runs joined, or None for every unit.
    """

    policy: Any
    spans: tuple[Span, ...] | None


@dataclass(frozen=True)
class ConnScope:
    """The one connection policy of a phase, and the connections it applies to.

    Attributes:
        policy: The policy.
        spans: For each bucket, the slots it applies to, as runs
            `(start, stop)` in ascending order with adjacent runs joined; a
            bucket it does not apply in has none. None for every slot of every
            bucket.
    """

    policy: Any
    spans: tuple[tuple[Span, ...], ...] | None


@dataclass(frozen=True)
class Send:
    """One connection policy's `map`, reduced into one accumulator of a pass.

    Attributes:
        policy: The connection half: a `ForwardConnPolicy` or a
            `BackwardConnPolicy`.
        into: Which accumulator of the pass it is reduced into, an index into
            `Pass.combines`.
        spans: For each bucket, the slots that send, as for `ConnScope`; None
            for every slot of every bucket.
    """

    policy: Any
    into: int
    spans: tuple[tuple[Span, ...], ...] | None


@dataclass(frozen=True)
class DenseSend:
    """One dense block's product, added into one accumulator of a pass.

    Attributes:
        block: The block, an index into `NetworkStatic.dense`.
        field: The unit field the product reads at the block's sources: the
            `linear_input` its connection policy declares. For a block that
            is a max pooling, in the backward pass: the field its
            `MaxPoolBackward` reads the gradient from, `grad`.
        into: Which accumulator of the pass it is added into, an index into
            `Pass.combines`.
    """

    block: int
    field: Any
    into: int


@dataclass(frozen=True)
class DenseUpdate:
    """One dense block's update.

    Attributes:
        block: The block, an index into `NetworkStatic.dense`.
        policy: Its `UpdateConnPolicy`, which declares `product_of`.
    """

    block: int
    policy: Any


@dataclass(frozen=True)
class DensePrune:
    """One dense block's pruning.

    Attributes:
        block: The block, an index into `NetworkStatic.dense`. It is masked
            (`DenseBlock.masked`).
        policy: Its `PruneConnPolicy`.
    """

    block: int
    policy: Any


@dataclass(frozen=True)
class DenseGrow:
    """One dense block's connection growth.

    Attributes:
        block: The block, an index into `NetworkStatic.dense`. It is masked
            (`DenseBlock.masked`).
        policy: The layer's growth rule.
        path: The layer's path, for the rule's random stream, as
            `GrowScope.path`.
        sources: The units a connection it grows may start from, as
            `GrowScope.sources`.
        destinations: The units one may end at.
    """

    block: int
    policy: Any
    path: tuple[str, ...]
    sources: UnitRun | tuple[int, ...]
    destinations: UnitRun | tuple[int, ...]


@dataclass(frozen=True)
class Pass:
    """The forward or the backward pass of a network, policy by policy.

    The unit policies of a pass are grouped by their `combine`. Each group has
    one accumulator. A connection policy's `map` is reduced into the
    accumulator of the units it is sent to, and each unit policy's `apply`
    reads its group's accumulator for its own units.

    Attributes:
        combines: The `combine` of each accumulator.
        sends: The connection policies, each with the accumulator it is reduced
            into and the runs of slots that send. A connection policy sent to
            units of two groups is listed once for each.
        units: Each unit policy with its units, and the accumulator it reads.
        dense: The blocks that are run as tensor products
            (`NetworkStatic.dense`) and send in this pass. Such a block has no
            slots, so it is in no run of `sends`.
    """

    combines: tuple[Any, ...]
    sends: tuple[Send, ...]
    units: tuple[tuple[UnitScope, int], ...]
    dense: tuple[DenseSend, ...] = ()

    @property
    def whole(self) -> bool:
        """Whether the pass is one policy of each kind over the whole network."""
        return (
            len(self.units) == 1
            and self.units[0][0].spans is None
            and len(self.sends) == 1
            and self.sends[0].spans is None
            and not self.dense
        )

    def reducer(self, into: int) -> Any:
        """A unit policy that reads one accumulator, for its `combine`.

        Args:
            into: The accumulator.

        Returns:
            The first unit policy of that group.
        """
        return next(scope.policy for scope, index in self.units if index == into)


@dataclass(frozen=True)
class GrowScope:
    """One layer's connection growth: the rule, where it stores, who it connects.

    Unlike an update or a pruning, a growth scope is one block and not one
    policy: two layers given the same rule are two proposers, each with its own
    units and its own slots.

    Attributes:
        policy: The layer's growth rule.
        path: The layer's path, for messages and for the rule's random stream.
        runs: The layer's runs of slots: one, but for a pool, which has one
            for each level of its sources that has slots. What the rule grows
            is stored in their free slots and nowhere else.
        sources: The units a connection it grows may start from: those of the
            handle the layer was called with.
        destinations: The units one may end at: those of the handle the layer
            returned.
        weights: For a layer that shares weights, the place of its first
            weight in the store of shared weights and how many it has. Its
            rule grows weights, at every use. None for a layer that shares
            none.
        by_level: Whether a candidate is tested against the levels of its two
            ends, which a pool's are under topological propagation: one that
            does not lead to a deeper unit is vetoed, and one that does is
            stored in the run on its source's level. For every other layer the
            build has checked that every pair leads deeper.
    """

    policy: Any
    path: tuple[str, ...]
    runs: tuple[Run, ...]
    sources: UnitRun | tuple[int, ...]
    destinations: UnitRun | tuple[int, ...]
    weights: tuple[int, int] | None = None
    by_level: bool = False


@dataclass(frozen=True)
class Scopes:
    """The scope of each policy of each phase a layer may differ in.

    A phase may have several policies, each on its own layers: one scope for
    each, over disjoint elements, and none (an empty tuple) for a phase no
    element has.

    Attributes:
        forward: The forward pass.
        backward: The backward pass, or None when no unit has a backward half.
        update_unit: The unit updates.
        update_conn: The connection updates.
        prune_unit: The unit prunings.
        prune_conn: The connection prunings.
        update_dense: The update of each block that is run as a tensor product
            (`NetworkStatic.dense`) and has one. Such a block has no slots, so
            it is in no run of `update_conn`.
        grow_conn: The connection growth of each layer that was given a rule of
            its own, in the order of the build record. Empty for a network no
            layer of which grows; the network's own rule is not a scope.
        prune_dense: The pruning of each block that is run as a tensor product
            and has one: its weights are masked (`DenseBlock.masked`). Such a
            block has no slots, so it is in no run of `prune_conn`.
        grow_dense: The growth of each block that is run as a tensor product
            and was given a rule: it grows by clearing its mask. Such a block
            has no run of slots, so it is not in `grow_conn`.
    """

    forward: Pass
    backward: Pass | None
    update_unit: tuple[UnitScope, ...]
    update_conn: tuple[ConnScope, ...]
    prune_unit: tuple[UnitScope, ...]
    prune_conn: tuple[ConnScope, ...]
    update_dense: tuple[DenseUpdate, ...] = ()
    grow_conn: tuple[GrowScope, ...] = ()
    prune_dense: tuple[DensePrune, ...] = ()
    grow_dense: tuple[DenseGrow, ...] = ()

    @property
    def whole(self) -> bool:
        """Whether every policy applies to the whole network."""
        several = (self.update_unit, self.update_conn, self.prune_unit, self.prune_conn)
        return (
            self.forward.whole
            and (self.backward is None or self.backward.whole)
            and all(len(scopes_) <= 1 for scopes_ in several)
            and all(scope.spans is None for scopes_ in several for scope in scopes_)
        )


def _distinct(cells: list[object]) -> list[object]:
    """The different policies among some cells, None left out."""
    found: list[object] = []
    for cell in cells:
        if cell is not None and not any(_same(cell, seen) for seen in found):
            found.append(cell)
    return found


def _joined(spans: list[Span]) -> tuple[Span, ...]:
    """Sort runs and join those that touch; empty runs are dropped."""
    out: list[Span] = []
    for start, stop in sorted(span for span in spans if span[1] > span[0]):
        if out and out[-1][1] == start:
            out[-1] = (out[-1][0], stop)
        else:
            out.append((start, stop))
    return tuple(out)


def _same_combine(a: object, b: object) -> bool:
    """Whether two `combine`s are one way of reducing.

    Args:
        a: A monoid, or a tuple or dict of monoids.
        b: Another.

    Returns:
        True when they are the same tree with the same monoid at every leaf.
    """
    leaves_a, tree_a = jax.tree_util.tree_flatten(a)
    leaves_b, tree_b = jax.tree_util.tree_flatten(b)
    # mypy does not know a PyTreeDef compares with ==; it does, by structure.
    same_tree = bool(tree_a == tree_b)  # type: ignore[operator]
    return same_tree and all(x is y for x, y in zip(leaves_a, leaves_b, strict=True))


def _groups(policies: list[object]) -> tuple[list[object], list[int]]:
    """Group unit policies by their `combine`.

    Args:
        policies: The distinct unit policies of a pass.

    Returns:
        The distinct `combine`s, and for each policy the index of its own.
    """
    combines: list[object] = []
    index: list[int] = []
    for policy in policies:
        combine = getattr(policy, "combine", None)
        for k, seen in enumerate(combines):
            if _same_combine(combine, seen):
                index.append(k)
                break
        else:
            index.append(len(combines))
            combines.append(combine)
    return combines, index


def _receiving_groups(
    table: PolicyTable, record: Record, name: PassName
) -> tuple[list[object], list[object], list[int], np.ndarray]:
    """For one pass: its unit policies, its accumulators, and each unit's group.

    Args:
        table: The resolved policies.
        record: The traced topology.
        name: The pass.

    Returns:
        The distinct unit policies, the distinct `combine`s, each policy's
        index into them, and for every unit of the record the index of the
        accumulator it reduces into, -1 for a unit with no half in the pass.
    """
    network = getattr(table.network_units, name)
    blocks = [getattr(block, name) for block in table.units]
    policies = _distinct([network, *blocks])
    combines, index = _groups(policies)

    def group(cell: object) -> int:
        if cell is None:
            return -1
        return index[next(k for k, p in enumerate(policies) if _same(cell, p))]

    # A unit in no block has the network's policy.
    of_unit = np.full(record.num_units, group(network), np.int32)
    for block, cell in zip(record.unit_blocks, blocks, strict=True):
        size = int(np.prod(block.shape, dtype=np.int64))
        of_unit[block.start : block.start + size] = group(cell)
    return policies, combines, index, of_unit


def _receiving(block: ConnBlock, end: str) -> np.ndarray:
    """The units at one end of a block that its connections may be sent to.

    Args:
        block: A block of connections.
        end: `"src"` or `"dst"`.

    Returns:
        The units at that end of its connections. For a layer that grows, the
        units of its handle: what it grows may reach any of them, and it may
        start with no connections.
    """
    of_handle = getattr(block, f"{end}_ids")
    if block.policies.grow is None or of_handle is None:
        return getattr(block, end)
    return np.asarray(of_handle).reshape(-1)


@dataclass(frozen=True)
class Mixed:
    """A block of connections sent to units that reduce in different ways.

    Attributes:
        path: The path of the layer that made the block.
        name: The pass.
        combines: The `combine`s of the units it is sent to.
    """

    path: tuple[str, ...]
    name: PassName
    combines: tuple[object, ...]


def mixed(table: PolicyTable, record: Record) -> list[Mixed]:
    """The blocks whose receiving units reduce in two or more different ways.

    Going forward a connection is reduced by its destination, and going
    backward by its source. A block all of whose receiving units share one
    `combine` is reduced into that accumulator. A block that reaches units of
    two is not run yet.

    Args:
        table: The resolved policies.
        record: The traced topology.

    Returns:
        One entry for each such block and pass, in the record's order.
    """
    found: list[Mixed] = []
    for name in ("forward", "backward"):
        _, combines, _, of_unit = _receiving_groups(table, record, name)
        end = _RECEIVING_END[name]
        for block, cells in zip(record.blocks, table.conns, strict=True):
            if getattr(cells, name) is None:
                continue
            reached = np.unique(of_unit[_receiving(block, end)])
            reached = reached[reached >= 0]
            if reached.size > 1:
                found.append(
                    Mixed(block.path, name, tuple(combines[int(k)] for k in reached))
                )
    return found


def scopes(net: type[Network[Any]], static: NetworkStatic) -> Scopes:
    """Work out where each policy of a network applies.

    A network with no layout (one built from edge arrays, or one that grows
    connections of its own) has no layers to differ: each of its policies
    applies everywhere. Otherwise the network's topology is traced again, which
    computes nothing, and each policy's runs are read from the layout.

    A unit that is in no block (an input unit, a free unit slot) has the
    network's policy. The spare slots of a bucket hold no connection and are in
    no scope that is narrower than the whole network.

    Going forward a connection sends a value to its destination, and going
    backward to its source. A block none of whose receiving units has a unit
    half in that pass is left out of the pass: what it sent would be reduced by
    nothing and read by nothing.

    Args:
        net: The network class.
        static: The static configuration the network was built into.

    Returns:
        The scope of each phase.

    Raises:
        BuildError: If a block of connections is sent to units that reduce in
            two different ways, if `static` was not built from this network's
            topology, or if a layer that grows connections does not have
            exactly one run of slots.
    """
    layout = static.layout
    if layout is None or net.topology is None:
        resolved = net.resolved()
        forward_conn, forward_unit = net.forward.halves()
        backward = net.backward
        backward_conn, backward_unit = (
            (None, None) if backward is None else backward.halves()
        )

        def whole_pass(conn: object, unit: object) -> Pass:
            return Pass(
                combines=(getattr(unit, "combine", None),),
                sends=(Send(conn, 0, None),),
                units=((UnitScope(unit, None), 0),),
            )

        def each[S: (UnitScope, ConnScope)](
            kind: type[S], policy: object
        ) -> tuple[S, ...]:
            return () if policy is None else (kind(policy, None),)

        return Scopes(
            forward=whole_pass(forward_conn, forward_unit),
            backward=(
                None if backward is None else whole_pass(backward_conn, backward_unit)
            ),
            update_unit=each(UnitScope, resolved.update_unit),
            update_conn=each(ConnScope, resolved.update_conn),
            prune_unit=each(UnitScope, resolved.prune_unit),
            prune_conn=each(ConnScope, resolved.prune_conn),
        )

    record = net._trace()
    table = resolve(net, record)
    if len(table.units) != len(layout.unit_runs) or len(table.conns) != len(
        layout.conn_runs
    ):
        raise BuildError(
            f"this static configuration was not built from the topology of "
            f"{net.__name__}: it has {len(layout.unit_runs)} blocks of units and "
            f"{len(layout.conn_runs)} of connections, and the topology has "
            f"{len(table.units)} and {len(table.conns)}"
        )

    # The unit ids of no block: the network's.
    in_blocks = _joined(list(layout.unit_runs))
    edges = [0, *(edge for span in in_blocks for edge in span), static.num_units]
    outside = [(edges[k], edges[k + 1]) for k in range(0, len(edges), 2)]
    num_buckets = len(static.level_capacities)

    is_dense = [block.hint.format is Format.DENSE for block in record.blocks]

    def unit_cells(phase: ScopedPhase) -> tuple[object, list[object]]:
        return (
            getattr(table.network_units, phase),
            [getattr(block, phase) for block in table.units],
        )

    def conn_cells(phase: ScopedPhase) -> tuple[object, list[object]]:
        return (
            getattr(table.network_conns, phase),
            [getattr(block, phase) for block in table.conns],
        )

    def units_of(policy: object, network: object, blocks: list[object]) -> UnitScope:
        """The units that have one policy: its layers', and the network's if it is."""
        spans = [
            run
            for run, mine in zip(layout.unit_runs, blocks, strict=True)
            if mine is not None and _same(mine, policy)
        ]
        if network is not None and _same(network, policy):
            spans += outside
        joined = _joined(spans)
        everything = joined == ((0, static.num_units),) or static.num_units == 0
        return UnitScope(policy, None if everything else joined)

    def runs_of(sends: list[bool]) -> tuple[tuple[Span, ...], ...]:
        """The runs of the blocks marked, joined, in each bucket."""
        per_bucket: list[list[Span]] = [[] for _ in range(num_buckets)]
        for runs, send in zip(layout.conn_runs, sends, strict=True):
            if send:
                for run in runs:
                    per_bucket[run.bucket].append((run.start, run.stop))
        return tuple(_joined(spans) for spans in per_bucket)

    def conns_of(policy: object, network: object, blocks: list[object]) -> ConnScope:
        """The connections that have one policy, as runs in each bucket."""
        mine = network is not None and _same(network, policy)
        sends = [block is not None and _same(block, policy) for block in blocks]
        if mine and all(sends):
            return ConnScope(policy, None)
        return ConnScope(policy, runs_of(sends))

    def _dense_field(policy: object, name: PassName, k: int) -> object:
        """The unit field a dense block's operation reads in a pass."""
        native = record.blocks[k].native
        if name == "backward" and native is not None and isinstance(native.op, Pooling):
            # A pooling sends back the gradient its backward policy reads.
            return getattr(policy, "grad", None)
        return getattr(policy, "linear_input", None)

    def pass_of(name: PassName) -> Pass | None:
        """One pass: its accumulators, what is sent into each, and who reads it."""
        network_unit, unit_blocks = unit_cells(name)
        policies, combines, index, of_unit = _receiving_groups(table, record, name)
        if not policies:
            return None
        reducers = tuple(
            (units_of(policy, network_unit, unit_blocks), into)
            for policy, into in zip(policies, index, strict=True)
        )
        network_conn, conn_blocks = conn_cells(name)
        end = _RECEIVING_END[name]
        # A block run as a tensor product has no slots, so marking it in the
        # runs below adds nothing; it sends through `Pass.dense` instead.
        dense: list[DenseSend] = []
        sends: list[Send] = []
        for policy in _distinct([network_conn, *conn_blocks]):
            mine = network_conn is not None and _same(network_conn, policy)
            # The accumulator each of this policy's blocks is reduced into: -1
            # for a block that is another policy's, or that reaches no unit
            # with a half in this pass.
            into_of: list[int] = []
            for block, cell in zip(record.blocks, conn_blocks, strict=True):
                if cell is None or not _same(cell, policy):
                    into_of.append(-1)
                    continue
                reached = np.unique(of_unit[_receiving(block, end)])
                reached = reached[reached >= 0]
                if reached.size > 1:
                    raise BuildError(
                        f"{_show(block.path)} is sent, in the {name} pass, to "
                        f"units that reduce in {reached.size} different ways; "
                        f"that is not run yet"
                    )
                into_of.append(int(reached[0]) if reached.size else -1)
            dense += [
                DenseSend(sum(is_dense[:k]), _dense_field(policy, name, k), into)
                for k, into in enumerate(into_of)
                if is_dense[k] and into >= 0
            ]
            for into in sorted({k for k in into_of if k >= 0}):
                marked = [k == into for k in into_of]
                everything = mine and all(marked)
                sends.append(
                    Send(policy, into, None if everything else runs_of(marked))
                )
        return Pass(tuple(combines), tuple(sends), reducers, tuple(dense))

    def each_unit(phase: ScopedPhase) -> tuple[UnitScope, ...]:
        network, blocks = unit_cells(phase)
        return tuple(
            units_of(policy, network, blocks)
            for policy in _distinct([network, *blocks])
        )

    def each_conn(phase: ScopedPhase) -> tuple[ConnScope, ...]:
        network, blocks = conn_cells(phase)
        return tuple(
            conns_of(policy, network, blocks)
            for policy in _distinct([network, *blocks])
        )

    topological = net.config.propagation is not Propagation.PIPELINE

    def growth() -> tuple[GrowScope, ...]:
        """The growth of each layer given a rule: its run and its two ends."""
        found: list[GrowScope] = []
        in_store = store_spans(record)
        for k, block in growing(record):
            if is_dense[k]:
                continue  # It has no slots: `grow_dense`.
            runs = layout.conn_runs[k]
            if len(runs) != 1 and not block.pool:
                raise BuildError(
                    f"{_show(block.path)} grows connections "
                    f"({type(block.policies.grow).__name__}) and has "
                    f"{len(runs)} runs of slots; a layer that grows has one"
                )
            src, dst = ends(block)
            found.append(
                GrowScope(
                    block.policies.grow,
                    block.path,
                    tuple(runs),
                    population(src),
                    population(dst),
                    in_store.get(k),
                    block.pool and topological,
                )
            )
        return tuple(found)

    forward = pass_of("forward")
    assert forward is not None  # a network has a forward unit half
    return Scopes(
        forward=forward,
        backward=pass_of("backward"),
        update_unit=each_unit("update"),
        update_conn=each_conn("update"),
        prune_unit=each_unit("prune"),
        prune_conn=each_conn("prune"),
        update_dense=tuple(
            DenseUpdate(sum(is_dense[:k]), cell)
            for k, cell in enumerate(conn_cells("update")[1])
            if is_dense[k] and cell is not None
        ),
        grow_conn=growth(),
        prune_dense=tuple(
            DensePrune(sum(is_dense[:k]), cell)
            for k, cell in enumerate(conn_cells("prune")[1])
            if is_dense[k] and cell is not None
        ),
        grow_dense=tuple(
            DenseGrow(
                sum(is_dense[:k]),
                block.policies.grow,
                block.path,
                population(ends(block)[0]),
                population(ends(block)[1]),
            )
            for k, block in growing(record)
            if is_dense[k]
        ),
    )
