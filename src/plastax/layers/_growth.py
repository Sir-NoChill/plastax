"""Connection growth that belongs to one layer: what a layer's rule may say.

A layer given `grow=` grows connections from its own sources to its own
destinations, into its own free slots. Its rule is a `ProposeAddConnPolicy`
that proposes for the layer, or a
`ScoreAddConnPolicy`, which scores every pair of the layer's two ends. The
attributes that place the network's growth by level have no meaning inside one
layer, and one that would not be read is refused here, by name, when the
network is built.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from plastax._types import Capacity, Format
from plastax.layers._module import BuildError, _show
from plastax.layers._record import ConnBlock, Record
from plastax.policies import INHERIT, ProposeAddConnPolicy, ScoreAddConnPolicy
from plastax.state import UnitRun
from plastax.views import LayerView

"""The proposer of a layer's rule: `propose(self, u, layer, j, g, rng)`."""

_WINDOW = ("max_level_gap", "direction", "allow_self_loops")
_PER_LEVEL = ("max_new_per_level", "level_cap_scope")
_SELECTIONS = ("top_k", "threshold", "all")
_SHORTLIST = ("shortlist_size", "importance")

_ADVICE = {
    "kind": (
        "A layer's growth rule is a ProposeAddConnPolicy (propose, init) or a "
        "ScoreAddConnPolicy (score, init), and not both."
    ),
    "proposer": (
        "A rule given to a layer is that layer's, so it names no proposer. "
        "Write `propose(self, u, where, j, g)`: `where` is a `px.LayerView` of "
        "the layer's sources and destinations, `j` is the candidate's number, "
        "and `where.rng(j)` gives its random numbers. A candidate for each "
        "unit is written from `j`, as `where.destination(j // 4)`. Remove "
        "`proposer`."
    ),
    "count": (
        "A layer's rule says how many candidates it proposes in a step as "
        "`candidates`, an int of at least 1. Remove `proposals_per_proposer`."
    ),
    "overflow": (
        "A layer has the slots it was given (`capacity=`): its growth fills "
        "the free ones and drops what does not fit, so there is nothing to "
        "say. Remove `on_overflow`."
    ),
    "window": (
        "A layer's rule connects one of the layer's sources to one of its "
        "destinations, and that takes the place of the window by level. Remove "
        "the attribute."
    ),
    "level": (
        "A layer's sources are on one level, so there is nothing to cap by "
        "level: `max_new_per_step` caps what the layer grows in a step. Remove "
        "the attribute."
    ),
    "value": "The value is not one the attribute takes.",
    "unit": (
        "In a layer that shares weights the unit of growth is the weight: a "
        "weight with no live use is grown back at every use. Set `proposes = "
        '"weights"` and return a `px.policies.WeightProposal` naming one of '
        "the layer's weights, as `layer.random_weight(rng)`. Growing one use "
        "of a weight, and a rule that scores weights, are not built."
    ),
    "pairs": (
        "This layer shares no weights, so there is no weight to grow: leave "
        "`proposes` out and propose a pair of units."
    ),
    "weights": (
        "A shared layer has the weights it started with and a row for every "
        "use of each: there is nothing a capacity or `dedupe_live` could "
        "mean. Remove it."
    ),
    "grid": (
        "A layer's scoring rule scores every pair of the layer's sources and "
        "destinations. A shortlist is for the network's own rule, which would "
        "otherwise score every pair of units. Remove the attribute."
    ),
}


@dataclass(frozen=True)
class _Problem:
    """One thing a layer's growth rule says that a layer cannot run.

    Attributes:
        path: The layer's path.
        policy: The rule's class name.
        what: What the rule says, as `on_overflow is 'flag'`.
        advice: The key of what to do about it, in `_ADVICE`.
    """

    path: tuple[str, ...]
    policy: str
    what: str
    advice: str


def proposes_weights(rule: object) -> bool:
    """Whether a growth rule proposes shared weights, and not pairs of units.

    Args:
        rule: A layer's growth rule.

    Returns:
        True when the rule declares `proposes = "weights"`.
    """
    return getattr(rule, "proposes", "pairs") == "weights"


def store_spans(record: Record) -> dict[int, tuple[int, int]]:
    """Where each sharing block's weights are in the store of shared weights.

    The store holds the weights of the blocks that share and are stored as
    rows, block after block in the order of the record.

    Args:
        record: The traced topology.

    Returns:
        For each such block, by its position among the record's blocks, the
        place of its first weight and how many weights it has.
    """
    spans: dict[int, tuple[int, int]] = {}
    start = 0
    for k, block in enumerate(record.blocks):
        if block.weight_shape is None or block.hint.format is Format.DENSE:
            continue
        size = int(np.prod(block.weight_shape, dtype=np.int64))
        spans[k] = (start, size)
        start += size
    return spans


def layer_view(block: ConnBlock, weights: tuple[int, int] | None = None) -> LayerView:
    """The population a layer's growth rule is shown: the two handles' units.

    Args:
        block: The layer's block of connections.
        weights: For a block that shares, where its weights are in the store
            (`store_spans`).

    Returns:
        A view of the units the layer was called with and the units it
        returned. A block not written by `CreateConnections` keeps no handles,
        and its view is of the units its connections join.
    """
    src, dst = ends(block)
    return LayerView(population(src), population(dst), weights)


def population(ids: np.ndarray) -> UnitRun | tuple[int, ...]:
    """One end of a layer: a run where its units are consecutive, or the ids.

    Args:
        ids: The unit ids of a handle, in any shape and order.

    Returns:
        The distinct ids as one run, or in ascending order.
    """
    flat = np.unique(ids).astype(np.int64)
    if flat.size and flat[-1] - flat[0] == flat.size - 1:
        return UnitRun(int(flat[0]), (int(flat.size),))
    return tuple(int(i) for i in flat)


def growing(record: Record) -> list[tuple[int, ConnBlock]]:
    """The blocks of a record that were given a growth rule of their own.

    Args:
        record: The traced topology.

    Returns:
        Each such block with its position among the record's blocks.
    """
    return [
        (k, block)
        for k, block in enumerate(record.blocks)
        if block.policies.grow is not INHERIT and block.policies.grow is not None
    ]


def ends(block: ConnBlock) -> tuple[np.ndarray, np.ndarray]:
    """The units a layer may connect: those of its two handles.

    Args:
        block: The layer's block of connections.

    Returns:
        The distinct source ids and the distinct destination ids. A block not
        written by `CreateConnections` keeps no handles, and has the units its
        connections join.
    """
    src = block.src if block.src_ids is None else block.src_ids
    dst = block.dst if block.dst_ids is None else block.dst_ids
    return np.unique(src), np.unique(dst)


def check_growing_levels(record: Record, levels: np.ndarray | None) -> None:
    """Refuse a growing layer whose connections could not stay in one run.

    A connection is stored by the level of its source, and a layer that grows
    has one run of slots. So its sources are on one level, and each of its
    destinations is deeper, which also means no connection it creates changes
    the order the units are computed in.

    Args:
        record: The traced topology.
        levels: The level of every unit, or None where there are no levels to
            keep (pipeline propagation).

    Raises:
        BuildError: If a layer given a growth rule has no connections and no
            number of slots (`capacity=`), has sources on several levels, or
            has a destination that is not deeper than its sources.
    """
    for _, block in growing(record):
        rule = type(block.policies.grow).__name__
        what = f"{_show(block.path)} grows connections ({rule})"
        src, dst = ends(block)
        slots = 0 if isinstance(block.capacity, Capacity) else block.capacity
        if block.src.size == 0 and not (slots and src.size and dst.size):
            raise BuildError(
                f"{what} and starts with none, so it has no slots to grow into. "
                f"Give the layer a number of slots (capacity=), or connections "
                f"to start from"
            )
        if levels is None:
            continue
        if block.pool:
            # A pool's sources may be on several levels: a candidate that does
            # not lead to a deeper unit is vetoed when it is proposed.
            if levels[src].min() >= levels[dst].max():
                raise BuildError(
                    f"{what}, and no source of it is computed before any of its "
                    f"destinations: its sources are on level "
                    f"{int(levels[src].min())} and deeper, and its destinations "
                    f"on level {int(levels[dst].max())} and shallower. A "
                    f"connection leads from a unit to one computed after it"
                )
            continue
        on = np.unique(levels[src])
        if on.size > 1:
            raise BuildError(
                f"{what}, and its sources are on {on.size} levels "
                f"({', '.join(str(int(level)) for level in on)}). A connection "
                f"it creates is stored by its source's level, and a layer that "
                f"grows has one run of slots. Give each level's sources a layer "
                f"of its own"
            )
        shallow = dst[levels[dst] <= on[0]]
        if shallow.size:
            unit = int(shallow[0])
            raise BuildError(
                f"{what}, and {shallow.size} of its destinations are not on a "
                f"deeper level than its sources: unit {unit} is on level "
                f"{int(levels[unit])} and the sources are on level {int(on[0])}. "
                f"A connection it creates there would change the order the "
                f"units are computed in. A unit no connection leads into is on "
                f"level 0: give those destinations connections from the layer's "
                f"sources to start from, or leave them out of the layer"
            )


def proposes_per_layer(rule: object) -> bool:
    """Whether a rule can be called as a layer's `propose`.

    Args:
        rule: What a layer was given as `grow=`.

    Returns:
        True for a rule that proposes and does not score, names no proposer,
        and whose `propose` takes the four arguments, or any number of them.
    """
    if not isinstance(rule, ProposeAddConnPolicy) or isinstance(
        rule, ScoreAddConnPolicy
    ):
        return False
    if hasattr(rule, "proposer"):
        return False
    return _positional(rule.propose) in (4, None)


def layer_candidates(rule: object) -> int:
    """How many candidates a layer's proposing rule proposes in a step.

    Args:
        rule: A layer's rule, as `check_layer_growth` has passed it.

    Returns:
        Its `candidates`.
    """
    number: object = getattr(rule, "candidates", None)
    assert isinstance(number, int)
    return number


def grows_per_layer(rule: object) -> bool:
    """Whether a rule is one a layer's growth is run with.

    Args:
        rule: What a layer was given as `grow=`.

    Returns:
        True for a rule that proposes for the layer (`proposes_per_layer`), and
        for a rule that scores and does not propose.
    """
    if proposes_per_layer(rule):
        return True
    return isinstance(rule, ScoreAddConnPolicy) and not isinstance(
        rule, ProposeAddConnPolicy
    )


def _count(value: object) -> bool:
    """Whether a value is an int of at least 1, and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _positional(method: Callable[..., object]) -> int | None:
    """How many positional arguments a bound method takes; None with `*args`."""
    parameters = inspect.signature(method).parameters.values()
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in parameters):
        return None
    kinds = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    return sum(1 for p in parameters if p.kind in kinds)


def _said_of_proposing(rule: ProposeAddConnPolicy[Any]) -> list[tuple[str, str]]:
    """What a layer's proposing rule says about who proposes and how often.

    Args:
        rule: The rule, a `ProposeAddConnPolicy`.

    Returns:
        Each problem as what the rule says and the key of the advice for it.
    """
    found: list[tuple[str, str]] = []
    if hasattr(rule, "proposer"):
        said: object = getattr(rule, "proposer", None)
        found.append((f"proposer is {said!r}", "proposer"))
    takes = _positional(rule.propose)
    if takes is not None and takes != 4:
        found.append((f"propose takes {takes} arguments after self", "proposer"))
    if hasattr(rule, "proposals_per_proposer"):
        found.append(("sets proposals_per_proposer", "count"))
    number: object = getattr(rule, "candidates", None)
    if not _count(number):
        found.append((f"candidates is {number!r}, not an int of at least 1", "count"))
    return found


def _said_of_scoring(rule: ScoreAddConnPolicy[Any]) -> list[tuple[str, str]]:
    """What a layer's scoring rule says about which pairs it scores.

    Args:
        rule: The rule, a `ScoreAddConnPolicy`.

    Returns:
        Each problem as what the rule says and the key of the advice for it.
    """
    found: list[tuple[str, str]] = []
    candidates = getattr(rule, "candidates", "exhaustive")
    if candidates != "exhaustive":
        found.append((f"candidates is {candidates!r}", "grid"))
    found += [(f"sets {name}", "grid") for name in _SHORTLIST if hasattr(rule, name)]
    return found


def default_selection(rule: object) -> str:
    """The `selection` of a layer's rule that names none.

    Args:
        rule: A layer's growth rule.

    Returns:
        `"all"` for a rule that proposes: every finite proposal, best first,
        into the free slots. `"top_k"` for a rule that scores, as on the
        network: of the whole grid, the best `max_new_per_step`.
    """
    return "all" if isinstance(rule, ProposeAddConnPolicy) else "top_k"


def _said_of_sharing(rule: object, block: ConnBlock) -> list[tuple[str, str]]:
    """What a rule says about weights that its layer cannot run.

    Args:
        rule: The layer's growth rule.
        block: The layer's block of connections.

    Returns:
        Each problem as what the rule says and the key of the advice for it.
    """
    proposes: object = getattr(rule, "proposes", "pairs")
    if proposes not in ("pairs", "weights"):
        return [(f'proposes is {proposes!r}, not "pairs" or "weights"', "value")]
    if block.weight_shape is None:
        return [('proposes is "weights"', "pairs")] if proposes == "weights" else []
    found: list[tuple[str, str]] = []
    if proposes != "weights" or not isinstance(rule, ProposeAddConnPolicy):
        what = "scores" if isinstance(rule, ScoreAddConnPolicy) else "proposes pairs"
        found.append((f"{what}, in a layer that shares weights", "unit"))
    if hasattr(rule, "dedupe_live"):
        found.append(("sets dedupe_live", "weights"))
    if not isinstance(block.capacity, Capacity):
        found.append((f"the layer has capacity={block.capacity}", "weights"))
    return found


def _said(rule: object, block: ConnBlock) -> list[tuple[str, str]]:
    """What one layer's growth rule says that a layer cannot run.

    Args:
        rule: The rule: a `ProposeAddConnPolicy` or a `ScoreAddConnPolicy`, and
            not both.
        block: The layer's block of connections.

    Returns:
        Each problem as what the rule says and the key of the advice for it.
    """
    found: list[tuple[str, str]] = _said_of_sharing(rule, block)
    if isinstance(rule, ProposeAddConnPolicy):
        found += _said_of_proposing(rule)
    elif isinstance(rule, ScoreAddConnPolicy):
        found += _said_of_scoring(rule)
    if hasattr(rule, "on_overflow"):
        overflow: object = getattr(rule, "on_overflow", None)
        found.append((f"on_overflow is {overflow!r}", "overflow"))
    found += [(f"sets {name}", "window") for name in _WINDOW if hasattr(rule, name)]
    found += [(f"sets {name}", "level") for name in _PER_LEVEL if hasattr(rule, name)]

    selection = getattr(rule, "selection", default_selection(rule))
    cap: object = getattr(rule, "max_new_per_step", None)
    if selection not in _SELECTIONS:
        found.append((f"selection is {selection!r}, not one of {_SELECTIONS}", "value"))
    if cap is not None and not _count(cap):
        found.append(
            (f"max_new_per_step is {cap!r}, not an int of at least 1 or None", "value")
        )
    if selection == "top_k" and cap is None:
        found.append(('selection is "top_k" with no max_new_per_step', "value"))
    if selection == "threshold" and not callable(getattr(rule, "threshold", None)):
        found.append(('selection is "threshold" with no threshold(g) method', "value"))
    trigger: object = getattr(rule, "trigger", "every_step")
    every = (
        isinstance(trigger, tuple)
        and len(trigger) == 2
        and trigger[0] == "every"
        and _count(trigger[1])
    )
    if not every and trigger not in ("every_step", "on_units_added", "when"):
        found.append(
            (
                f"trigger is {trigger!r}, not 'every_step', ('every', n), "
                f"'on_units_added' or 'when'",
                "value",
            )
        )
    if trigger == "when" and not callable(getattr(rule, "when", None)):
        found.append(("trigger is 'when' with no when(g) method", "value"))
    for flag in ("dedupe_live", "dedupe_step"):
        value = getattr(rule, flag, False)
        if not isinstance(value, bool):
            found.append((f"{flag} is {value!r}, not a bool", "value"))
    return found


def check_layer_growth(name: str, record: Record) -> None:
    """Refuse a layer's growth rule that says something a layer cannot run.

    Looks at the rule each layer was given as `grow=`, and not at the
    network's own.

    Args:
        name: The network's name, for the message.
        record: Its traced topology.

    Raises:
        BuildError: If a layer's rule is both kinds of rule or neither; if a
            proposing rule's proposer is not the layer; if a scoring rule asks
            for a shortlist; if the rule's `on_overflow` is not `"drop"`, or it
            sets an attribute that places growth by level; or if an attribute
            it does read has a value it cannot take.
    """
    problems: list[_Problem] = []
    for block in record.blocks:
        rule = block.policies.grow
        if rule is INHERIT or rule is None:
            continue
        proposes = isinstance(rule, ProposeAddConnPolicy)
        scores = isinstance(rule, ScoreAddConnPolicy)
        policy = type(rule).__name__
        if proposes == scores:
            what = "has both propose and score" if proposes else "is neither"
            problems.append(_Problem(block.path, policy, what, "kind"))
        else:
            problems += [
                _Problem(block.path, policy, what, advice)
                for what, advice in _said(rule, block)
            ]
    if not problems:
        return
    width = max(len(p.policy) for p in problems)
    lines: list[str] = []
    last: tuple[str, ...] | None = None
    for p in problems:
        if p.path != last:
            lines.append(f"  {_show(p.path)}  (connections)")
            last = p.path
        lines.append(f"      grow     {p.policy:<{width}}   {p.what}")
    advice = list(dict.fromkeys(_ADVICE[p.advice] for p in problems))
    raise BuildError(
        f"{name} has a growth rule on a layer that a layer cannot run.\n\n"
        + "\n".join(lines)
        + "\n\n"
        + "\n\n".join(advice)
    )
