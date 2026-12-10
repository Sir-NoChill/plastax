"""What is specific to dense blocks.

Their update, and the passes of a network with no connection rows on unit
columns held by their runs.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from plastax import dense
from plastax._types import (
    ACTIVATION,
    UnitField,
    UnitIdx,
)
from plastax.network import Network
from plastax.policies._loss import group_positions, whole_output_loss
from plastax.state import (
    Columns,
    DenseBlock,
    NetworkState,
    NetworkStatic,
    UnitRun,
)
from plastax.sweep import (
    identity_accumulator,
)
from plastax.views import OwnRowUnitView, UnitView

if TYPE_CHECKING:
    pass
from plastax.phases._scopes import Phase, StepInputs, phase_scopes


def _dense_total(
    static: NetworkStatic, update: Any, units: Columns, *, batched: bool
) -> tuple[DenseBlock, Any]:
    """The totals of one dense block's update, from the unit columns.

    Args:
        static: static network configuration, holding the block.
        update: the block and its policy (a `DenseUpdate`).
        units: the unit columns, each with a leading batch axis if `batched`.
        batched: whether the columns are a batch.

    Returns:
        The block, and for each of its weights the sum over its uses (and
        over the batch) of the product its policy declares.
    """
    block = static.dense[update.block]
    at_dst, at_src = update.policy.product_of

    def at(field: UnitField[Any], end: Any, shape: tuple[int, ...]) -> jax.Array:
        column = units[field.name]
        if batched:
            return jax.vmap(lambda one: dense.read(one, end, shape))(column)
        return dense.read(column, end, shape)

    g = at(at_dst, block.dst, block.dst_shape)
    x = dense.source_values(
        block,
        at_src,
        units[at_src.name].dtype,
        lambda: at(at_src, block.src, block.src_shape),
    )
    return block, dense.totals(block, g, x)


def _stepped_dense[GS](
    state: NetworkState[GS], update: Any, block: DenseBlock, total: Any
) -> NetworkState[GS]:
    arrays = list(state.dense)
    arrays[update.block] = dense.step(
        block, update.policy, arrays[update.block], state.globals_, total
    )
    return dataclasses.replace(state, dense=tuple(arrays))


def batched_update_dense_of[GS](
    static: NetworkStatic, update: Any
) -> Callable[[NetworkState[GS], Columns], NetworkState[GS]]:
    """One dense block's update from a batch of unit states.

    The totals are summed over each weight's uses and over the batch in one
    contraction, averaged, and `step` is called once for each weight: for a
    gradient rule, one step on the gradient of the batch-mean loss, as for a
    layer on rows.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        static: static network configuration, holding the block.
        update: the block and its policy (a `DenseUpdate`).

    Returns:
        `(state, batched_units) -> state` with that block's arrays updated.
    """

    def run(state: NetworkState[GS], units_b: Columns) -> NetworkState[GS]:
        batch = next(iter(units_b.values())).shape[0]
        block, summed = _dense_total(static, update, units_b, batched=True)
        return _stepped_dense(state, update, block, summed / jnp.float32(batch))

    return run


def build_update_dense_phase[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Phase[GS]:
    """Update every dense block that has an update: its totals, then one step each.

    A dense block's update declares `product_of`, so its totals are one tensor
    product of two unit fields, and `step` is mapped over the block's own
    arrays. It reads units and its own arrays only, so its place among the
    connection updates does not matter.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class.
        static: static network configuration, holding the blocks.

    Returns:
        The phase function.
    """
    updates = phase_scopes(net, static).update_dense
    assert updates  # build_phases only calls this when there is one

    def update_dense_phase(
        state: NetworkState[GS], inputs: StepInputs
    ) -> tuple[NetworkState[GS], Float[Array, ""]]:
        del inputs
        for update in updates:
            block, total = _dense_total(static, update, state.units, batched=False)
            state = _stepped_dense(state, update, block, total)
        return state, jnp.float32(0.0)

    return update_dense_phase


def _run_applies(
    pass_: Any, static: NetworkStatic
) -> dict[int, list[tuple[Any, int, int]]] | None:
    """Sort a pass's unit policies by the level and the run they write.

    Args:
        pass_: the pass.
        static: static network configuration, whose `unit_runs` is set.

    Returns:
        For each level, in the order of `pass_.units`: the policy, the
        accumulator it reads and the run it writes, for every run of that
        level that holds no input and is inside the policy's units. None when
        a policy's units cover part of a run: such a run is not written as one
        array.
    """
    runs = static.unit_runs
    assert runs is not None  # the callers checked
    inputs = set(static.input_ids)
    by_level: dict[int, list[tuple[Any, int, int]]] = {}
    for scope, into in pass_.units:
        for k, level in enumerate(runs.levels):
            start, stop = runs.bounds[k], runs.bounds[k + 1]
            if scope.spans is not None:
                inside = any(a <= start and stop <= b for a, b in scope.spans)
                if not inside and any(a < stop and start < b for a, b in scope.spans):
                    return None
                if not inside:
                    continue
            if start not in inputs:
                by_level.setdefault(level, []).append((scope.policy, into, k))
    return by_level


def runs_dense_forward(net: type[Network[Any]], static: NetworkStatic) -> bool:
    """Whether a network's forward pass can hold its unit columns by their runs.

    Args:
        net: the network's trait class.
        static: static network configuration.

    Returns:
        True when the network has runs of units (`NetworkStatic.unit_runs`: no
        block on connection rows, every end of a block one whole run) and
        every unit policy of its forward pass applies to whole runs.
    """
    if static.unit_runs is None:
        return False
    return _run_applies(phase_scopes(net, static).forward, static) is not None


class _Split(dict[str, Any]):
    """Unit columns held by their runs, each cut the first time it is asked for."""

    def __init__(self, units: Columns, runs: Any) -> None:
        super().__init__()
        self._units, self._runs = units, runs

    def __missing__(self, name: str) -> Any:
        self[name] = dense.split(self._units[name], self._runs)
        return self[name]


class _Joined(dict[str, Any]):
    """Unit columns whole, each put together the first time it is asked for."""

    def __init__(self, parts: _Split) -> None:
        super().__init__()
        self._parts = parts

    def __missing__(self, name: str) -> Any:
        self[name] = dense.join(self._parts[name])
        return self[name]


def _no_runs(net: type[Network[Any]], what: str) -> ValueError:
    return ValueError(
        f"{net.__name__} has no runs of units to hold its {what} by: it has a "
        f"layer on connection rows, a layer whose end is not one run of "
        f"consecutive units, or a unit policy over part of a run."
    )


def _dense_pass(
    pass_: Any, static: NetworkStatic, *, forward: bool
) -> Callable[[_Split, tuple[Columns, ...], Any], None] | None:
    """One pass of a network with no connection rows, on columns held by runs.

    Args:
        pass_: the pass.
        static: static network configuration, whose `unit_runs` is set.
        forward: whether it is the forward pass; otherwise the backward.

    Returns:
        `(parts, arrays, g) -> None`, which runs the pass for one sample and
        leaves what it wrote in `parts`: the level walk of `build_csr_forward`
        or `build_csr_backward`. None when a unit policy of the pass covers
        part of a run.
    """
    runs = static.unit_runs
    assert runs is not None  # the callers checked
    applies = _run_applies(pass_, static)
    if applies is None:
        return None
    blocks = tuple(
        (static.dense[send.block], send.block, send.field, send.into)
        for send in pass_.dense
    )
    combines = tuple(pass_.combines)
    sizes = [b - a for a, b in zip(runs.bounds[:-1], runs.bounds[1:], strict=True)]
    names = [spec.name for spec in static.unit_fields]
    num_levels = len(static.level_capacities)

    def apply_level(parts: _Split, accs: list[Any], level: int, g: Any) -> None:
        """Write the units of one level, run by run, each by its policy."""
        for policy, into, k in applies.get(level, ()):
            own = {name: parts[name][k] for name in names}
            whole = _Joined(parts)

            def per_unit(
                i: jax.Array,
                mine: Columns,
                acc_i: Any,
                policy: Any = policy,
                whole: _Joined = whole,
            ) -> dict[str, jax.Array]:
                idx = UnitIdx(i)
                view = OwnRowUnitView(whole, _index=idx, _row=mine)
                return dict(policy.apply(view, idx, g, acc_i).fields)

            ids = jnp.arange(runs.bounds[k], runs.bounds[k + 1])
            writes = jax.vmap(per_unit)(ids, own, accs[into][k])
            for name, written in writes.items():
                held = parts[name]
                parts[name] = (
                    *held[:k],
                    written.astype(held[k].dtype),
                    *held[k + 1 :],
                )

    def send(
        parts: _Split, arrays: tuple[Columns, ...], accs: list[Any], level: int
    ) -> None:
        """Add what every block whose sources are on a level sends."""
        for block, place, field, into in blocks:
            if block.level != level:
                continue
            src, dst = block.src, block.dst
            assert isinstance(src, UnitRun) and isinstance(dst, UnitRun)
            if forward:
                x = dense.source_values(
                    block,
                    field,
                    ACTIVATION.dtype,
                    lambda b=block, f=field, s=src: dense.read_part(
                        parts[f.name], runs, s, b.src_shape
                    ),
                )
                if block.pool is not None:
                    pooled = dense.pool(block, x)
                    accs[into] = dense.max_part(accs[into], runs, dst, pooled)
                else:
                    sent = dense.product(block, dense.weights(block, arrays[place]), x)
                    accs[into] = dense.add_part(accs[into], runs, dst, sent)
                continue
            got = dense.read_part(parts[field.name], runs, dst, block.dst_shape)
            if block.pool is not None:
                held = parts[ACTIVATION.name]
                x = dense.read_part(held, runs, src, block.src_shape)
                y = dense.read_part(held, runs, dst, block.dst_shape)
                sent = dense.pool_transpose(block, x, y, got)
            else:
                sent = dense.product_transpose(
                    block, dense.weights(block, arrays[place]), got
                )
            accs[into] = dense.add_part(accs[into], runs, src, sent)

    def run(parts: _Split, arrays: tuple[Columns, ...], g: Any) -> None:
        accs: list[Any] = [
            tuple(identity_accumulator(combine, size) for size in sizes)
            for combine in combines
        ]
        if forward:
            for level in range(num_levels):
                send(parts, arrays, accs, level)
                apply_level(parts, accs, level + 1, g)
            return
        # The deepest level has nothing sent back to it: it starts the pass.
        apply_level(parts, accs, num_levels, g)
        for level in range(num_levels - 1, 0, -1):
            send(parts, arrays, accs, level)
            apply_level(parts, accs, level, g)

    return run


def _joined_columns(units: Columns, parts: _Split) -> Columns:
    """The columns of a sample after its passes: a column none wrote, as it came."""
    return {
        name: dense.join(parts[name]) if name in parts else column
        for name, column in units.items()
    }


def build_dense_forward[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Callable[[NetworkState[GS], Columns], Columns]:
    """Batched forward of a network with no connection rows, run by run.

    The level walk of `build_csr_forward`, with each unit column held as one
    array for each run of units (`NetworkStatic.unit_runs`) in place of one
    array over every unit. A block reads its sources as a run's array and adds
    its product to its destinations' run of the accumulator. A unit policy is
    mapped over the units of each run it writes, on that run's accumulator.
    So nothing is written into a column of every unit and nothing is selected
    from one: the pass is the chain of products and applies a network written
    as a function is.

    The columns it returns are those of `build_csr_forward`
    (`tests/interface/test_dense_walk.py`). A unit policy is called as it is
    there: with the unit's id, and a view in which a read at that id is the
    unit's own value and any other read is of the whole column.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class.
        static: static network configuration, for which `runs_dense_forward`
            holds.

    Returns:
        `(state, batched_units) -> batched_units` after the forward.

    Raises:
        ValueError: `runs_dense_forward` does not hold for the network.
    """
    runs = static.unit_runs
    run = (
        None
        if runs is None
        else _dense_pass(phase_scopes(net, static).forward, static, forward=True)
    )
    if runs is None or run is None:
        raise _no_runs(net, "forward pass")

    def one(units: Columns, arrays: tuple[Columns, ...], g: Any) -> Columns:
        parts = _Split(units, runs)
        run(parts, arrays, g)
        return _joined_columns(units, parts)

    def forward(state: NetworkState[GS], units_b: Columns) -> Columns:
        return jax.vmap(one, in_axes=(0, None, None))(
            units_b, state.dense, state.globals_
        )

    return forward


def runs_dense_backward(net: type[Network[Any]], static: NetworkStatic) -> bool:
    """Whether a network's backward pass can hold its unit columns by their runs.

    Args:
        net: the network's trait class.
        static: static network configuration.

    Returns:
        As `runs_dense_forward`, for the backward pass. False for a network
        with no backward pass.
    """
    pass_ = phase_scopes(net, static).backward
    if static.unit_runs is None or pass_ is None:
        return False
    return _run_applies(pass_, static) is not None


def build_dense_backward[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Callable[[NetworkState[GS], Columns], Columns]:
    """Batched backward of a network with no connection rows, run by run.

    The level walk of `build_csr_backward` on columns held by their runs, as
    `build_dense_forward` is that of `build_csr_forward`: a block reads its
    field at its destinations' run and adds the transposed product to its
    sources' run of the accumulator.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class.
        static: static network configuration, for which `runs_dense_backward`
            holds.

    Returns:
        `(state, batched_units) -> batched_units` after the backward.

    Raises:
        ValueError: `runs_dense_backward` does not hold for the network.
    """
    runs = static.unit_runs
    pass_ = phase_scopes(net, static).backward
    run = (
        None
        if runs is None or pass_ is None
        else _dense_pass(pass_, static, forward=False)
    )
    if runs is None or run is None:
        raise _no_runs(net, "backward pass")

    def one(units: Columns, arrays: tuple[Columns, ...], g: Any) -> Columns:
        parts = _Split(units, runs)
        run(parts, arrays, g)
        return _joined_columns(units, parts)

    def backward(state: NetworkState[GS], units_b: Columns) -> Columns:
        return jax.vmap(one, in_axes=(0, None, None))(
            units_b, state.dense, state.globals_
        )

    return backward


def _dense_loss(
    net: type[Network[Any]], static: NetworkStatic
) -> Callable[[_Split, jax.Array, Any], jax.Array]:
    """The loss of a network with no connection rows, on columns held by runs.

    What `build_loss_phase` does on whole columns. When the outputs are one
    whole run, the policy's read of every output (`UnitView.gather` with the
    ids it was handed) is that run's array and its seed is written as that
    run's array of the seed column. Otherwise the columns it reads are put
    together and the seed column is written whole and cut again.

    Args:
        net: the network's trait class, which declares a loss.
        static: static network configuration, whose `unit_runs` is set.

    Returns:
        `(parts, targets, g) -> value` for one sample, leaving the seed in
        `parts`.
    """
    loss = net.loss
    runs = static.unit_runs
    assert loss is not None and runs is not None  # the caller checked
    ids = static.output_ids
    output_ids = jnp.asarray(ids, dtype=jnp.int32)
    seed_name = loss.seed_field.name
    # A loss with an axis is called once for each group of outputs along it. A
    # group's ids are not the ids of a whole run, so it reads the columns.
    calculate_loss = whole_output_loss(
        loss, group_positions(loss, len(ids), static.output_shape, net.__name__)
    )
    names = [spec.name for spec in static.unit_fields]
    spans = list(zip(runs.bounds[:-1], runs.bounds[1:], strict=True))
    consecutive = len(ids) > 0 and tuple(ids) == tuple(range(ids[0], ids[-1] + 1))
    place = (
        spans.index((ids[0], ids[-1] + 1))
        if consecutive and (ids[0], ids[-1] + 1) in spans
        else None
    )

    def calculate(parts: _Split, targets: jax.Array, g: Any) -> jax.Array:
        whole = _Joined(parts)
        if place is None:
            value, seed = calculate_loss(UnitView(whole), output_ids, targets, g)
            column = dense.set_at(whole[seed_name], ids, seed)
            parts[seed_name] = dense.split(column, runs)
            return value
        own = {name: parts[name][place] for name in names}
        view = OwnRowUnitView(whole, _index=output_ids, _row=own)
        value, seed = calculate_loss(view, output_ids, targets, g)
        held = parts[seed_name]
        parts[seed_name] = (
            *held[:place],
            jnp.asarray(seed).astype(held[place].dtype),
            *held[place + 1 :],
        )
        return value

    return calculate


def build_dense_passes[GS](
    net: type[Network[GS]], static: NetworkStatic
) -> Callable[[NetworkState[GS], Columns, StepInputs], tuple[Columns, jax.Array]]:
    """The forward pass, the loss and the backward pass of a batch, run by run.

    The three of them on columns held by their runs, one after the other, with
    the columns put together once at the end: what `build_dense_forward`, the
    loss phase and `build_dense_backward` give in turn, without a column of
    every unit between them. The loss is left out for a network with none, and
    the backward pass for a network with none.

    Type Args:
        GS: the user's global-state pytree, opaque to the framework.

    Args:
        net: the network's trait class.
        static: static network configuration, for which `runs_dense_forward`
            holds, and `runs_dense_backward` if the network has a backward
            pass.

    Returns:
        `(state, batched_units, inputs) -> (batched_units, losses)`: the unit
        columns after the passes, and each sample's loss (zeros for a network
        with no loss).

    Raises:
        ValueError: one of the two does not hold for the network.
    """
    runs = static.unit_runs
    scopes = phase_scopes(net, static)
    forward = (
        None if runs is None else _dense_pass(scopes.forward, static, forward=True)
    )
    if runs is None or forward is None:
        raise _no_runs(net, "forward pass")
    backward = None
    if scopes.backward is not None:
        backward = _dense_pass(scopes.backward, static, forward=False)
        if backward is None:
            raise _no_runs(net, "backward pass")
    loss = _dense_loss(net, static) if net.loss is not None else None

    def one(
        units: Columns, targets: jax.Array | None, arrays: tuple[Columns, ...], g: Any
    ) -> tuple[Columns, jax.Array]:
        parts = _Split(units, runs)
        forward(parts, arrays, g)
        value = jnp.float32(0.0)
        if loss is not None:
            # StepInputs.targets is None only when the network has no loss.
            assert targets is not None
            value = loss(parts, targets, g)
        if backward is not None:
            backward(parts, arrays, g)
        return _joined_columns(units, parts), value

    def passes(
        state: NetworkState[GS], units_b: Columns, inputs: StepInputs
    ) -> tuple[Columns, jax.Array]:
        if inputs.targets is None:
            return jax.vmap(lambda u: one(u, None, state.dense, state.globals_))(
                units_b
            )
        return jax.vmap(one, in_axes=(0, 0, None, None))(
            units_b, inputs.targets, state.dense, state.globals_
        )

    return passes
