"""The dense format: a block of connections run as one tensor product.

A `DenseBlock` (`plastax.state`) has no connection rows. Its weights are one
array, and what it sends is the product of that array with a unit field at its
sources, summed over the axes its destinations do not vary along. For a `Dense`
layer on one position that is `W @ x`.

Under construction: `plans/20261126T193513Z-dense-format.md` at the workspace
root. The backward product is its transpose in the sources' values, and an update's
totals are its transpose in the weights; both are taken from `product`.

One kind of block is not a product: a max pooling (`DenseBlock.pool`), computed by
`pool` going forward and `pool_transpose` going backward. It has no weights to
update, and what it sends forward is combined with `max` (`max_into`).
"""

from __future__ import annotations

import string
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from plastax._types import (
    ACTIVATION,
    DEAD,
    FROM_ID,
    TO_ID,
    WEIGHT,
    ConnIdx,
    UnitField,
)
from plastax.state import Columns, DenseBlock, UnitRun, UnitRuns
from plastax.views import OwnRowConnView, UnitView


def _varies(block: DenseBlock, shape: tuple[int, ...]) -> str:
    """The axes of a block that an operand of `shape` is longer than 1 along.

    Args:
        block: The block.
        shape: The operand's shape, which broadcasts to the block's.

    Returns:
        One letter for each such axis, in order.
    """
    letters = string.ascii_lowercase[: len(block.shape)]
    padded = (1,) * (len(block.shape) - len(shape)) + tuple(shape)
    return "".join(letter for letter, n in zip(letters, padded, strict=True) if n != 1)


def subscripts_of(block: DenseBlock) -> str:
    """Give the einsum of a block's forward product.

    Each operand is named by the axes it varies along. An axis the destinations
    do not vary along is summed. The result has the destinations' axes that an
    operand varies along; along any other the result is the same for every
    destination, and `product` broadcasts it.

    ```python
    # Dense, every connection its own weight, positions p:  'ac,abc->ab'
    # Dense, shared over positions:                          'ac,bc->ab'
    # Dense on one position:                                 'b,ab->a'    (W @ x)
    # a bias, one weight for each unit:                      ',ab->ab'
    # a bias shared over positions:                          ',b->b'
    ```

    Args:
        block: The block.

    Returns:
        The subscripts, for the sources' values and then the weights, each
        without its axes of length 1.
    """
    x = _varies(block, block.src_shape)
    w = _varies(block, block.weight_shape)
    out = _varies(block, block.dst_shape)
    kept = "".join(letter for letter in out if letter in x + w)
    return f"{x},{w}->{kept}"


_GRIDS = {1: "W", 2: "HW", 3: "DHW"}


def _convolve(block: DenseBlock, w: Array, x: Array) -> Array:
    """Compute a block that is a convolution, for one sample.

    Args:
        block: The block, whose `conv` is set.
        w: The kernel, `kernel + (channels, features)`.
        x: The input grid with its channels last.

    Returns:
        The output grid with its features last.
    """
    conv = block.conv
    assert conv is not None
    grid = _GRIDS[len(conv.stride)]
    out = jax.lax.conv_general_dilated(
        x[None],
        w,
        conv.stride,
        conv.padding,
        rhs_dilation=conv.dilation,
        dimension_numbers=(f"N{grid}C", f"{grid}IO", f"N{grid}C"),
    )
    return out[0]


def weights(block: DenseBlock, arrays: Columns) -> Array:
    """Give the weights a product of a block uses.

    A block that may be pruned (`DenseBlock.masked`) holds every weight it
    started with, and which of them are dead. A dead weight is read as 0, so
    its connection is left out of the forward product, of the backward product
    and, since both are linear in the weights, of nothing else. Its stored
    value is not changed.

    Args:
        block: The block.
        arrays: Its arrays (its entry in `NetworkState.dense`).

    Returns:
        The weights, in `block.weight_shape`, with 0 where a weight is dead.
        The stored array itself for a block that is not masked.
    """
    w = arrays[WEIGHT.name]
    if not block.masked:
        return w
    return jnp.where(arrays[DEAD.name], jnp.zeros((), w.dtype), w)


def product(block: DenseBlock, w: Array, x: Array) -> Array:
    """Compute what a block sends to each of its destinations.

    A block that is a convolution (`block.conv`) is computed by
    `jax.lax.conv_general_dilated`. The backward product and an update's
    totals are transposes of this function, so they are the convolution's
    two transposes with nothing more written.

    Args:
        block: The block.
        w: Its weights, in `block.weight_shape`.
        x: A value for each of its sources, in `block.src_shape`.

    Returns:
        For each destination, the sum over its connections of weight times
        source value, in `block.dst_shape`.
    """
    if block.conv is not None:
        return _convolve(block, w, x)
    spec = subscripts_of(block)
    kept = spec.split("->")[1]
    out = jnp.einsum(spec, jnp.squeeze(x), jnp.squeeze(w))
    # Back among the block's axes, with length 1 along those it lost.
    letters = string.ascii_lowercase[: len(block.shape)]
    among = tuple(
        n if letter in kept else 1
        for letter, n in zip(letters, block.shape, strict=True)
    )
    lead = len(block.shape) - len(block.dst_shape)
    return jnp.broadcast_to(out.reshape(among[lead:]), block.dst_shape)


def product_transpose(block: DenseBlock, w: Array, g: Array) -> Array:
    """Compute what a block sends back to each of its sources.

    The transpose of `product`, which is linear in the sources' values. It is
    taken from that function and the sources' shape alone
    (`jax.linear_transpose`), so a block with another forward product needs no
    second one written.

    Args:
        block: The block.
        w: Its weights, in `block.weight_shape`.
        g: A value for each of its destinations, in `block.dst_shape`.

    Returns:
        For each source, the sum over its connections of weight times
        destination value, in `block.src_shape`.
    """
    like = jax.ShapeDtypeStruct(block.src_shape, w.dtype)
    (back,) = jax.linear_transpose(lambda x: product(block, w, x), like)(g)
    return back


def pool(block: DenseBlock, x: Array) -> Array:
    """Compute a block that is a max pooling, for one sample.

    Not a product: the block's weights are not read, and what it sends is
    combined at its destinations with `max` (`max_into`), not added.

    Args:
        block: The block, whose `pool` is set.
        x: The input grid with its channels last, in `block.src_shape`.

    Returns:
        The output grid with the same channels, in `block.dst_shape`: for each
        position and channel the largest value under its window. A place of
        the padding holds nothing and never wins.
    """
    op = block.pool
    assert op is not None
    pooled: Array = jax.lax.reduce_window(
        x,
        -jnp.inf,
        jax.lax.max,
        (*op.window, 1),
        (*op.stride, 1),
        (*op.padding, (0, 0)),
    )
    return pooled


def _taps(block: DenseBlock, x: Array, fill: float) -> Array:
    """Read the value under every tap of every window of a pooling.

    Args:
        block: The block, whose `pool` is set.
        x: The input grid with its channels last.
        fill: What a tap in the padding reads.

    Returns:
        One output grid for each tap of the window, stacked along a new first
        axis in row-major order of the window: entry `t` holds, at each output
        position, the input under tap `t` of the window placed there. Linear
        in `x` when `fill` is 0.
    """
    op = block.pool
    assert op is not None
    out = block.dst_shape[:-1]
    padded = jnp.pad(x, (*op.padding, (0, 0)), constant_values=fill)
    found = []
    for tap in np.ndindex(*op.window):
        at = tuple(
            slice(first, first + (n - 1) * step + 1, step)
            for first, n, step in zip(tap, out, op.stride, strict=True)
        )
        found.append(padded[at])
    return jnp.stack(found)


def pool_transpose(block: DenseBlock, x: Array, y: Array, g: Array) -> Array:
    """Compute what a max pooling sends back to each of its sources.

    A source receives the value at a destination when it holds the
    destination's maximum, so sources that are tied each receive the whole of
    it. This is not the gradient of `pool`, which gives a tie to one source.
    It is what `plastax.policies.MaxPoolBackward` sends on connection rows,
    summed at each source over the windows that contain it.

    Args:
        block: The block, whose `pool` is set.
        x: What the sources held, in `block.src_shape`.
        y: What the destinations held, in `block.dst_shape`: `pool` of `x`.
        g: A value for each destination, in `block.dst_shape`.

    Returns:
        For each source, the sum over the windows it is in of the
        destination's value where the source equals the destination's
        maximum, in `block.src_shape`.
    """
    won = _taps(block, x, -jnp.inf) == y[None]
    sent = jnp.where(won, g[None], jnp.zeros_like(g)[None])
    # Each tap's value goes back to the source it was read from: the
    # transpose of the reading, which is linear with the padding read as 0.
    like = jax.ShapeDtypeStruct(block.src_shape, g.dtype)
    back: Array
    (back,) = jax.linear_transpose(lambda v: _taps(block, v, 0.0), like)(sent)
    return back


def ids_of(end: UnitRun | tuple[int, ...]) -> np.ndarray:
    """Give the unit ids of one end of a block, flat, in row-major order.

    Args:
        end: The end: a run, or ids.

    Returns:
        The ids as an `int32` array.
    """
    if isinstance(end, UnitRun):
        size = int(np.prod(end.shape, dtype=np.int64))
        return np.arange(end.start, end.start + size, dtype=np.int32)
    return np.asarray(end, dtype=np.int32)


def read(
    column: Array, end: UnitRun | tuple[int, ...], shape: tuple[int, ...]
) -> Array:
    """Read a unit field at one end of a block.

    Args:
        column: The field, one value for each unit.
        end: The end: a run, or ids.
        shape: The end's shape.

    Returns:
        The field's values at the end's units, in `shape`. A run is read as a
        slice, and ids with one gather.
    """
    if isinstance(end, UnitRun):
        size = int(np.prod(end.shape, dtype=np.int64))
        return column[end.start : end.start + size].reshape(shape)
    return column[jnp.asarray(ids_of(end))].reshape(shape)


def source_values(
    block: DenseBlock, field: UnitField[Any], dtype: Any, read: Callable[[], Array]
) -> Array:
    """Give the values of a field a block reads at its sources.

    Read from the columns (`read`), unless they are known at build. A bias's
    sources are its `one`, a constant unit that keeps its value
    (`DenseBlock.src_constant`): its activation is that value, and the column
    is not read. The block's product is then its weights times the value,
    which XLA folds when the value is 1: the weights are added as they are, as
    a function adds its bias, with no read and no multiplication.

    Args:
        block: The block.
        field: The field the block reads at its sources.
        dtype: The field's dtype.
        read: Reads the field at the sources from the columns.

    Returns:
        The values, in `block.src_shape` when known at build, and as `read`
        gives them otherwise (with any leading batch axis it has).
    """
    if block.src_constant is None or field.name != ACTIVATION.name:
        return read()
    return jnp.full(block.src_shape, block.src_constant, dtype)


type Parts = tuple[Array, ...]
"""A unit column as one array for each run of `UnitRuns`, in the order of the ids.

Each array has the run's units along its last axis, under whatever leading
axes the column has (a batch).
"""


def find_unit_runs(
    blocks: tuple[DenseBlock, ...],
    levels: np.ndarray,
    input_ids: tuple[int, ...],
) -> UnitRuns | None:
    """Find the runs of units of a network whose blocks are all dense.

    The units are cut wherever a block's end starts or stops, wherever the
    level changes, and wherever inputs meet other units.

    Args:
        blocks: Every block of the network (`NetworkStatic.dense`).
        levels: The level of every unit.
        input_ids: The network's input units.

    Returns:
        The runs, or None when some end of a block is not consecutive ids, or
        is cut by another block's end, by a change of level or by the inputs:
        such an end is not one array of a column held by its runs.
    """
    num_units = int(levels.shape[0])
    is_input = np.zeros((num_units,), np.bool_)
    is_input[np.asarray(input_ids, np.int64)] = True
    cuts = {0, num_units}
    changes = (levels[1:] != levels[:-1]) | (is_input[1:] != is_input[:-1])
    cuts.update(int(i) + 1 for i in np.flatnonzero(changes))
    ends: list[tuple[int, int]] = []
    for block in blocks:
        for end in (block.src, block.dst):
            if not isinstance(end, UnitRun):
                return None
            stop = end.start + int(np.prod(end.shape, dtype=np.int64))
            ends.append((end.start, stop))
            cuts.update((end.start, stop))
    bounds = tuple(sorted(cuts))
    whole = set(zip(bounds[:-1], bounds[1:], strict=True))
    if any(end not in whole for end in ends):
        return None
    return UnitRuns(bounds, tuple(int(levels[start]) for start in bounds[:-1]))


def split(column: Array, runs: UnitRuns) -> Parts:
    """Cut a unit column into its runs.

    Args:
        column: The column, with units along its last axis.
        runs: The runs.

    Returns:
        One array for each run: slices of the column.
    """
    return tuple(
        column[..., start:stop]
        for start, stop in zip(runs.bounds[:-1], runs.bounds[1:], strict=True)
    )


def join(parts: Parts) -> Array:
    """Put a column held by its runs back together.

    Args:
        parts: One array for each run.

    Returns:
        The column, with units along its last axis: one concatenation.
    """
    return jnp.concatenate(parts, axis=-1)


def read_part(
    parts: Parts, runs: UnitRuns, end: UnitRun, shape: tuple[int, ...]
) -> Array:
    """Read a unit field at one end of a block, from a column held by its runs.

    What `read` gives from the whole column, with no slice: the end is one
    run, so its values are that run's array.

    Args:
        parts: The field, one array for each run, with no leading axes.
        runs: The runs.
        end: The end, which is one whole run.
        shape: The end's shape.

    Returns:
        The field's values at the end's units, in `shape`.
    """
    return parts[runs.of(end)].reshape(shape)


def add_part(accs: Parts, runs: UnitRuns, end: UnitRun, values: Array) -> Parts:
    """Add a block's product into an accumulator held by its runs.

    What `add_into` gives on the whole accumulator, with no write into it:
    the destinations are one run, so the sum is that run's array plus the
    values, and every other run is passed on as it is.

    Args:
        accs: The accumulator, one array for each run, with no leading axes.
        runs: The runs.
        end: The destinations, which are one whole run.
        values: A value for each destination, in the end's shape.

    Returns:
        The accumulator with the values added.
    """
    k = runs.of(end)
    added = accs[k] + values.reshape(-1).astype(accs[k].dtype)
    return (*accs[:k], added, *accs[k + 1 :])


def max_part(accs: Parts, runs: UnitRuns, end: UnitRun, values: Array) -> Parts:
    """Combine a pooling's maxima into a `max` accumulator held by its runs.

    As `add_part`, with `max` in place of the addition: what `max_into` gives
    on the whole accumulator.

    Args:
        accs: The accumulator, one array for each run, with no leading axes.
        runs: The runs.
        end: The destinations, which are one whole run.
        values: A value for each destination, in the end's shape.

    Returns:
        The accumulator with the maxima combined.
    """
    k = runs.of(end)
    largest = jnp.maximum(accs[k], values.reshape(-1).astype(accs[k].dtype))
    return (*accs[:k], largest, *accs[k + 1 :])


def adds_runs_by_slice() -> bool:
    """Whether a product is added at a run of units by a slice write.

    For a run, the slice write and the scatter-add are the same operation (see
    `add_into`), so the choice changes no result, and
    `tests/interface/test_dense_format.py` checks that on whole steps.

    Which is faster depends on what the step is compiled for. On a GPU a
    scatter into the `(batch, num_units)` accumulator is the part of a dense
    step that grows with the batch and the depth, and the slice write removes
    it: 0.32 to 0.24 ms for a step of the MNIST network, 3.2 to 2.0 at a batch
    of 2048. On the CPU the slice write is a copy of the accumulator and was
    slower (plan `20261126T193513Z-dense-format.md`, workspace root).

    Returns:
        False when the step is compiled for the CPU, True otherwise.
    """
    return jax.default_backend() != "cpu"


def add_into(acc: Array, end: UnitRun | tuple[int, ...], values: Array) -> Array:
    """Add a block's product into an accumulator, at the block's destinations.

    For ids, one scatter-add of a value at each index. For a run it may be a
    slice write instead (`adds_runs_by_slice`: one index, with the whole run as
    its window), which is provably the same operation: a run is the
    units `start, start + 1, ...` in the order of `values`, so

    - value `k` is added at unit `start + k` either way, and
    - no unit is named twice, so each unit receives exactly one addition and
      there is no order of additions to differ in.

    Each element of the result is `acc[i] + values[i - start]` computed once,
    whichever form is traced. A run is a static fact (`UnitRun`), found when
    the network is built, and its units exist, so nothing is out of range.

    Args:
        acc: The accumulator, one value for each unit.
        end: The destinations: a run, or ids.
        values: A value for each destination, in the end's shape.

    Returns:
        The accumulator with the values added.
    """
    flat = values.reshape(-1).astype(acc.dtype)
    if isinstance(end, UnitRun) and adds_runs_by_slice():
        size = int(np.prod(end.shape, dtype=np.int64))
        return acc.at[end.start : end.start + size].add(flat)
    ids = ids_of(end)
    # Static, so checked on the host: a handle may name a unit twice.
    unique = isinstance(end, UnitRun) or np.unique(ids).size == ids.size
    return acc.at[jnp.asarray(ids)].add(flat, unique_indices=unique)


def set_at(column: Array, ids: tuple[int, ...], values: Array) -> Array:
    """Write a value at each of some units, along a column's last axis.

    When the ids are consecutive (`start, start + 1, ...`) and
    `adds_runs_by_slice` says so, the write is one slice write, and otherwise
    one scatter. The two are the same operation for the reasons `add_into`
    gives: value `k` lands at unit `ids[k]` either way, and no unit is named
    twice. On a GPU the scatter into a `(batch, num_units)` column is compiled
    as a broadcast, two transposes and a scatter, each a kernel of its own,
    where the slice write joins the kernel that reads it: placing the inputs
    of a dense MNIST network this way removes 5 to 7 of its step's 29 to 41
    kernels and 3 to 17% of its time (plan
    `20261202T200706Z-claims-worklist-checks-blockers.md`, workspace root).

    Args:
        column: The column, with units along its last axis and any leading
            axes (a batch).
        ids: The units, static.
        values: A value for each id, along the last axis, under the same
            leading axes.

    Returns:
        The column with the values written.
    """
    values = values.astype(column.dtype)
    run = len(ids) > 0 and tuple(ids) == tuple(range(ids[0], ids[0] + len(ids)))
    if run and adds_runs_by_slice():
        return column.at[..., ids[0] : ids[0] + len(ids)].set(values)
    return column.at[..., jnp.asarray(ids, dtype=jnp.int32)].set(values)


def max_into(acc: Array, end: UnitRun | tuple[int, ...], values: Array) -> Array:
    """Combine a pooling's maxima into a `max` accumulator, at its destinations.

    As `add_into`, with `max` in place of the addition: a slice write for a
    run where `adds_runs_by_slice` says so, and one scatter otherwise. The two
    are the same operation for the reasons given there. A unit named twice
    receives the larger of its values either way, since `max` has no order.

    Args:
        acc: The accumulator, one value for each unit.
        end: The destinations: a run, or ids.
        values: A value for each destination, in the end's shape.

    Returns:
        The accumulator, each destination holding the larger of what it held
        and its value.
    """
    flat = values.reshape(-1).astype(acc.dtype)
    if isinstance(end, UnitRun) and adds_runs_by_slice():
        size = int(np.prod(end.shape, dtype=np.int64))
        return acc.at[end.start : end.start + size].max(flat)
    ids = ids_of(end)
    unique = isinstance(end, UnitRun) or np.unique(ids).size == ids.size
    return acc.at[jnp.asarray(ids)].max(flat, unique_indices=unique)


def totals(block: DenseBlock, g: Array, x: Array) -> Array:
    """Sum, for each weight of a block, a product of two unit fields over its uses.

    What an update whose `contribution` is `u[at_dst, dst] * u[at_src, src]`
    totals with `sum_`. It is the transpose of `product` in the weights, which
    `product` is linear in for given source values (`jax.linear_transpose`).

    Given a leading batch axis on both operands, the total is also summed over
    the batch, as one contraction: a matrix for each sample is never formed.
    The sources may also be given without one, when they are the same for
    every sample (`source_values`, a bias): the total is then the product of
    the batch's sum at the destinations with them.

    Args:
        block: The block.
        g: The field at its destinations, in `block.dst_shape`, or with one
            leading batch axis.
        x: The field at its sources, in `block.src_shape`, or with the same
            leading batch axis as `g`.

    Returns:
        The totals, in `block.weight_shape`.
    """
    per_sample = x.ndim == len(block.src_shape) + 1

    def sent(w: Array) -> Array:
        if per_sample:
            return jax.vmap(lambda sample: product(block, w, sample))(x)
        # The same sources for every sample: one product, sent to each.
        return jnp.broadcast_to(product(block, w, x), g.shape)

    like = jax.ShapeDtypeStruct(block.weight_shape, g.dtype)
    (total,) = jax.linear_transpose(sent, like)(g)
    return total


def _end_index(block: DenseBlock, k: Array, shape: tuple[int, ...]) -> Array:
    """Give, for each weight, its place in one end of the block.

    A weight used by several connections (one that lacks an axis the end has,
    or is 1 along it) is placed at its first use: 0 along that axis.

    Args:
        block: The block.
        k: Places of weights, in row-major order of `block.weight_shape`.
        shape: The end's shape.

    Returns:
        The place of each weight's unit in the end, in row-major order.
    """
    rank = len(block.shape)
    of_weight = (1,) * (rank - len(block.weight_shape)) + block.weight_shape
    of_end = (1,) * (rank - len(shape)) + tuple(shape)
    along: list[Array] = []
    rest = k
    for n in reversed(of_weight):
        along.append(rest % n)
        rest = rest // n
    along.reverse()
    place = jnp.zeros_like(k)
    for index, n_weight, n_end in zip(along, of_weight, of_end, strict=True):
        place = place * n_end + (index if n_end != 1 and n_weight != 1 else 0)
    return place


def _kernel_ends(block: DenseBlock) -> tuple[np.ndarray, np.ndarray]:
    """Give the two ends of each kernel entry's first use, for a convolution.

    Args:
        block: The block, whose `conv` is set.

    Returns:
        For each entry of the kernel in row-major order, the source and the
        destination it joins at the first output position: the tap's place in
        the input, moved inside where the padding puts it outside, and the
        entry's feature.
    """
    conv = block.conv
    assert conv is not None
    *kernel, channels, features = block.weight_shape
    taps = np.indices((*kernel, channels, features)).reshape(len(kernel) + 2, -1)
    spatial = block.src_shape[:-1]
    at = [
        np.clip(tap * d - low, 0, n - 1)
        for tap, d, (low, _), n in zip(
            taps[: len(kernel)], conv.dilation, conv.padding, spatial, strict=True
        )
    ]
    src = np.ravel_multi_index((*at, taps[-2]), block.src_shape)
    first = (0,) * (len(block.dst_shape) - 1)
    dst = np.ravel_multi_index(
        (*(np.full_like(taps[-1], i) for i in first), taps[-1]), block.dst_shape
    )
    return ids_of(block.src)[src], ids_of(block.dst)[dst]


def _end_ids(
    block: DenseBlock, k: Array, end: UnitRun | tuple[int, ...], shape: tuple[int, ...]
) -> Array:
    place = _end_index(block, k, shape)
    if isinstance(end, UnitRun):
        return (end.start + place).astype(jnp.int32)
    return jnp.asarray(ids_of(end))[place]


def conn_columns(block: DenseBlock, arrays: Columns) -> Columns:
    """Read a dense block as connections: one row for each of its weights.

    The columns a `ConnView` is built over, so that a policy written for one
    connection reads a dense layer as it reads any other. Row `k` is the weight
    at place `k` of `block.weight_shape`. Its fields are the block's arrays,
    flattened. Its ends follow from its place and are worked out, not stored:
    integer arithmetic that costs nothing unless a policy reads them. For a
    weight used by several connections they are the ends of its first use.

    Args:
        block: The block.
        arrays: Its arrays (its entry in `NetworkState.dense`).

    Returns:
        The columns: every array of the block, `FROM_ID`, `TO_ID`, and `DEAD`:
        the block's own `dead` when it is masked, False throughout otherwise.
    """
    size = int(np.prod(block.weight_shape, dtype=np.int64))
    k = jnp.arange(size, dtype=jnp.int32)
    columns: Columns = {name: array.reshape(-1) for name, array in arrays.items()}
    if block.conv is not None:
        src, dst = _kernel_ends(block)
        columns[FROM_ID.name] = jnp.asarray(src, jnp.int32)
        columns[TO_ID.name] = jnp.asarray(dst, jnp.int32)
    else:
        columns[FROM_ID.name] = _end_ids(block, k, block.src, block.src_shape)
        columns[TO_ID.name] = _end_ids(block, k, block.dst, block.dst_shape)
    if DEAD.name not in arrays:
        columns[DEAD.name] = jnp.zeros((size,), jnp.bool_)
    return columns


def step(
    block: DenseBlock, policy: Any, arrays: Columns, g: Any, total: Any
) -> Columns:
    """Take one step of an update on every weight of a block.

    Args:
        block: The block.
        policy: Its `UpdateConnPolicy`; only `step` is called.
        arrays: The block's arrays.
        g: The globals.
        total: Each weight's total, in `block.weight_shape`.

    Returns:
        The block's arrays, with what `step` wrote. `step` reads the arrays as
        they were given: no weight sees another's write. In a masked block a
        dead weight keeps every value it had: `step` is evaluated for it, as
        the totals are, and what it wrote there is not kept.

    Each weight is handed its own values of the block's arrays
    (`OwnRowConnView`), so a policy that reads only its own weight's fields, as every
    optimizer does, is compiled as an elementwise map and its write is made in
    place. Without that the step copies every array it writes.
    """
    size = int(np.prod(block.weight_shape, dtype=np.int64))
    columns = conn_columns(block, arrays)
    stored = {name: columns[name] for name in arrays}

    def one(k: Array, own: Columns, of_weight: Any) -> dict[str, Array]:
        cid = ConnIdx(k)
        view = OwnRowConnView(columns, _index=cid, _row=own)
        return dict(policy.step(view, cid, g, of_weight).fields)

    flat = jax.tree.map(
        lambda leaf: leaf.reshape((size, *leaf.shape[len(block.weight_shape) :])), total
    )
    writes = jax.vmap(one)(jnp.arange(size, dtype=jnp.int32), stored, flat)
    stepped = dict(arrays)
    for name, written in writes.items():
        new = written.reshape(block.weight_shape).astype(arrays[name].dtype)
        if block.masked:
            new = jnp.where(arrays[DEAD.name], arrays[name], new)
        stepped[name] = new
    return stepped


def prune(
    block: DenseBlock, policy: Any, arrays: Columns, units: Columns, g: Any
) -> Columns:
    """Prune a masked block: mark dead every weight its policy's predicate holds for.

    The predicate is called once for each weight, with the block read as
    connections (`conn_columns`), as it is called for each row of a layer on
    connection rows. A weight that is dead already stays dead whatever the
    predicate says of it. Only `dead` is written: a pruned weight keeps its
    value and the values of its other fields.

    Args:
        block: The block, which is masked.
        policy: Its `PruneConnPolicy`.
        arrays: The block's arrays.
        units: The unit columns.
        g: The globals.

    Returns:
        The block's arrays, with the pruned weights dead.
    """
    size = int(np.prod(block.weight_shape, dtype=np.int64))
    columns = conn_columns(block, arrays)
    stored = {name: columns[name] for name in arrays}
    u_view = UnitView(units)

    def one(k: Array, own: Columns) -> Array:
        cid = ConnIdx(k)
        view = OwnRowConnView(columns, _index=cid, _row=own)
        return jnp.asarray(policy.predicate(u_view, view, cid, g), jnp.bool_)

    should_die = jax.vmap(one)(jnp.arange(size, dtype=jnp.int32), stored)
    pruned = dict(arrays)
    pruned[DEAD.name] = arrays[DEAD.name] | should_die.reshape(block.weight_shape)
    return pruned


def place_of(block: DenseBlock, src: Array, dst: Array) -> tuple[Array, Array]:
    """Find the weight of a block that joins a source to a destination.

    In a block in which every connection has its own weight, a pair of units
    has at most one connection, and so one place among the weights. It follows
    from where the two units are in the block's ends: along each axis of the
    block, the weight is where the end that varies along that axis is. Where
    both ends vary along an axis, the block joins only the pairs that are at
    the same place along it.

    The inverse of the ends `conn_columns` gives each weight.

    Args:
        block: The block. Every connection has its own weight
            (`weight_shape == shape`), and both ends are runs.
        src: Unit ids among the block's sources.
        dst: Unit ids among its destinations, one for each of `src`.

    Returns:
        For each pair, the place of its weight in row-major order of
        `block.weight_shape`, and whether the block joins that pair at all.
        The place of a pair it does not join, or of a unit outside the
        block's ends, means nothing.
    """
    assert isinstance(block.src, UnitRun) and isinstance(block.dst, UnitRun)
    rank = len(block.shape)

    def along(end: UnitRun, shape: tuple[int, ...], ids: Array) -> list[Array]:
        """A unit's index along each axis of the block; 0 where the end has 1."""
        padded = (1,) * (rank - len(shape)) + tuple(shape)
        size = int(np.prod(padded, dtype=np.int64))
        rest = jnp.clip(ids - end.start, 0, max(size - 1, 0))
        found: list[Array] = []
        for n in reversed(padded):
            found.append(rest % n)
            rest = rest // n
        return found[::-1]

    at_src = along(block.src, block.src_shape, src)
    at_dst = along(block.dst, block.dst_shape, dst)
    of_src = (1,) * (rank - len(block.src_shape)) + tuple(block.src_shape)
    of_dst = (1,) * (rank - len(block.dst_shape)) + tuple(block.dst_shape)
    place = jnp.zeros_like(src)
    joined = jnp.ones(src.shape, jnp.bool_)
    for n, n_src, n_dst, i_src, i_dst in zip(
        block.shape, of_src, of_dst, at_src, at_dst, strict=True
    ):
        if n_src != 1 and n_dst != 1:
            joined = joined & (i_src == i_dst)
        index = i_src if n_src != 1 else i_dst
        place = place * n + index
    return place.astype(jnp.int32), joined


def grow(
    block: DenseBlock,
    arrays: Columns,
    place: Array,
    growable: Array,
    values: Columns,
) -> tuple[Columns, Array]:
    """Grow weights of a masked block back: clear `dead` and write their values.

    Args:
        block: The block, which is masked.
        arrays: The block's arrays.
        place: The place of each candidate's weight (`place_of`).
        growable: Which candidates are grown. No two of them have the same
            place.
        values: For each array of the block but `dead`, the value each
            candidate's weight starts with: what the rule's `init` gives, or
            the field's default. Other names are not read.

    Returns:
        The block's arrays, and how many weights were grown. A candidate that
        is not growable is sent out of range and writes nothing: what its
        weight held is not touched.
    """
    size = int(np.prod(block.weight_shape, dtype=np.int64))
    at = jnp.where(growable, place, jnp.int32(size))
    grown: Columns = {}
    for name, array in arrays.items():
        flat = array.reshape(-1)
        if name == DEAD.name:
            flat = flat.at[at].set(False, mode="drop")
        else:
            flat = flat.at[at].set(values[name].astype(array.dtype), mode="drop")
        grown[name] = flat.reshape(block.weight_shape)
    return grown, jnp.sum(growable, dtype=jnp.int32)
