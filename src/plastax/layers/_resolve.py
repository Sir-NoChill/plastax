"""Resolving the policies of a traced topology against its network.

A network's policies are the default. A layer may be given its own, phase by
phase, and a phase it does not name is the network's. The growth of connections
is the one exception: the network's rule creates connections that belong to no
layer, so a layer has growth only if it is given a rule itself. `resolve` works
that out for every block of a build record and gives the result as a table.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Literal

from plastax.layers._module import _show
from plastax.layers._policies import PHASES, ConnPolicies, UnitPolicies
from plastax.layers._record import Record
from plastax.policies import INHERIT

if TYPE_CHECKING:
    from plastax.network import Network


def _name(policy: object) -> str:
    """How a cell is printed: the policy's class, or `-` for none."""
    return "-" if policy is None else type(policy).__name__


def _same(a: object, b: object) -> bool:
    """Whether two cells hold the same policy."""
    return a is b or bool(a == b)


def _differs(kind: str, phase: str, mine: object, theirs: object) -> bool:
    """Whether a block's cell is an override.

    Args:
        kind: Whether the block is units or connections.
        phase: The phase of the cell.
        mine: The block's policy in that phase, or None.
        theirs: The network's policy in that phase, or None.

    Returns:
        Whether the block has a policy other than the network's or, for the
        growth of connections, which is not inherited, a rule at all.
    """
    if (kind, phase) == ("connections", "grow"):
        return mine is not None
    return not _same(mine, theirs)


@dataclass(frozen=True)
class Override:
    """One cell in which a block's policy is not the network's.

    In the growth of connections, where a layer does not inherit, it is a cell
    in which a layer has a rule of its own: the rule runs for the layer beside
    whatever the network's does, also when the two are the same rule.

    Attributes:
        path: The path of the layer that made the block.
        kind: Whether the block is units or connections.
        phase: The phase: `forward`, `backward`, `update`, `prune` or `grow`.
        policy: The block's policy in that phase, or None for none.
        network: The network's policy in that phase, or None for none.
    """

    path: tuple[str, ...]
    kind: Literal["units", "connections"]
    phase: str
    policy: object | None
    network: object | None


@dataclass(frozen=True)
class PolicyTable:
    """Every block's policy in every phase, with nothing left to inherit.

    A block of connections does not take the network's `grow`: the network's
    rule creates connections that belong to no layer, so a block's `grow` is the
    rule its layer was given, or None. The network's rule is in
    `network_conns.grow` only. Every other cell, the `grow` of a block of units
    included, is the layer's own where it was given one and the network's
    otherwise.

    Printed (`str(table)`), it is a Markdown table: the network's two rows, then
    one row for each block that differs from the network. In a block's row `.`
    is the network's policy and `-` is none. The `grow` of a block of
    connections is never `.`: it is the layer's own rule, or `-`.

    Attributes:
        network_units: The network's unit policies: a policy or None in each
            phase.
        network_conns: The network's connection policies, likewise.
        unit_paths: The path of each block of units, in the record's order.
        units: The policies of each block of units, in the same order.
        conn_paths: The path of each block of connections, in the record's
            order.
        conns: The policies of each block of connections, in the same order.
    """

    network_units: UnitPolicies
    network_conns: ConnPolicies
    unit_paths: tuple[tuple[str, ...], ...]
    units: tuple[UnitPolicies, ...]
    conn_paths: tuple[tuple[str, ...], ...]
    conns: tuple[ConnPolicies, ...]

    def overrides(self) -> list[Override]:
        """The cells in which a block differs from the network.

        In every phase but the growth of connections, that is a cell whose
        policy is not the network's, None where the network has one included.
        The growth of connections is not inherited, so there it is a cell in
        which the layer has a rule of its own. A layer with none is not an
        override, whatever the network's rule: it is not left out of the
        network's growth, which belongs to no layer.

        Returns:
            One entry per differing cell: the connection blocks in the record's
            order, then the unit blocks, each in the order of the phases.
        """
        found: list[Override] = []
        rows: tuple[tuple[Any, Any, Any, Literal["units", "connections"]], ...] = (
            (self.conn_paths, self.conns, self.network_conns, "connections"),
            (self.unit_paths, self.units, self.network_units, "units"),
        )
        for paths, blocks, network, kind in rows:
            for path, block in zip(paths, blocks, strict=True):
                for phase in PHASES:
                    mine, theirs = getattr(block, phase), getattr(network, phase)
                    if _differs(kind, phase, mine, theirs):
                        found.append(Override(path, kind, phase, mine, theirs))
        return found

    def __str__(self) -> str:
        """The table as Markdown."""
        header = ("layer", "elements", *PHASES)
        rows: list[tuple[str, ...]] = [
            (
                "(network)",
                "connections",
                *(_name(getattr(self.network_conns, phase)) for phase in PHASES),
            ),
            (
                "(network)",
                "units",
                *(_name(getattr(self.network_units, phase)) for phase in PHASES),
            ),
        ]
        blocks: tuple[tuple[Any, Any, Any, str], ...] = (
            (self.conn_paths, self.conns, self.network_conns, "connections"),
            (self.unit_paths, self.units, self.network_units, "units"),
        )
        for paths, policies, network, kind in blocks:
            for path, block in zip(paths, policies, strict=True):
                pairs = [
                    (phase, getattr(block, phase), getattr(network, phase))
                    for phase in PHASES
                ]
                if not any(_differs(kind, *pair) for pair in pairs):
                    continue
                # A block of connections never has the network's growth, so
                # that cell is its own rule or none, never `.`.
                cells = tuple(
                    _name(mine)
                    if (kind, phase) == ("connections", "grow")
                    or not _same(mine, theirs)
                    else "."
                    for phase, mine, theirs in pairs
                )
                rows.append((_show(path), kind, *cells))
        widths = [max(len(row[k]) for row in (header, *rows)) for k in range(7)]

        def line(row: tuple[str, ...]) -> str:
            cells = (c.ljust(w) for c, w in zip(row, widths, strict=True))
            return "| " + " | ".join(cells) + " |"

        rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
        return "\n".join([line(header), rule, *(line(row) for row in rows)])


def _fill[P: (UnitPolicies, ConnPolicies)](given: P, network: P) -> P:
    """Replace each `INHERIT` cell of a block with the network's.

    Args:
        given: The block's policies as its layer was given them.
        network: The network's policies for the same kind of element.

    Returns:
        The block's policies with a policy or None in every cell.
    """
    return type(given)(
        **{
            f.name: (
                getattr(network, f.name)
                if getattr(given, f.name) is INHERIT
                else getattr(given, f.name)
            )
            for f in fields(given)
        }
    )


def _fill_conns(given: ConnPolicies, network: ConnPolicies) -> ConnPolicies:
    """Resolve a block of connections: as `_fill`, but `grow` is not inherited.

    The network's growth rule creates connections that belong to no layer, so
    a layer that was given no rule has none.

    Args:
        given: The block's policies as its layer was given them.
        network: The network's connection policies.

    Returns:
        The block's policies with a policy or None in every cell; `grow` is the
        layer's own rule, or None.
    """
    if given.grow is INHERIT:
        given = replace(given, grow=None)
    return _fill(given, network)


def resolve(net: type[Network[Any]], record: Record) -> PolicyTable:
    """Work out the policy of every block of a record in every phase.

    A block's own policy applies where its layer gave one, or gave None; the
    network's applies where the layer gave nothing. The network's update is its
    optimizer's or its `update`'s, as the network resolves it; a layer's `update`
    replaces that for the layer's own elements.

    The growth of connections is not inherited. The network's rule creates
    connections that belong to no layer, so a block of connections has the rule
    its layer was given, or None: a layer given nothing and a layer given
    `grow=None` resolve the same. The network's rule is in the network's own
    row. The growth of units is inherited like any other phase.

    Args:
        net: The network class the record was traced for.
        record: The traced topology.

    Returns:
        The resolved table.
    """
    resolved = net.resolved()
    forward_conn, forward_unit = net.forward.halves()
    backward = net.backward
    backward_conn, backward_unit = (
        (None, None) if backward is None else backward.halves()
    )
    network_conns = ConnPolicies(
        forward=forward_conn,
        backward=backward_conn,
        update=resolved.update_conn,
        prune=resolved.prune_conn,
        grow=resolved.grow_conn,
    )
    network_units = UnitPolicies(
        forward=forward_unit,
        backward=backward_unit,
        update=resolved.update_unit,
        prune=resolved.prune_unit,
        grow=resolved.grow_unit,
    )
    return PolicyTable(
        network_units=network_units,
        network_conns=network_conns,
        unit_paths=tuple(block.path for block in record.unit_blocks),
        units=tuple(_fill(b.policies, network_units) for b in record.unit_blocks),
        conn_paths=tuple(block.path for block in record.blocks),
        conns=tuple(_fill_conns(b.policies, network_conns) for b in record.blocks),
    )
