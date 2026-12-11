"""The build record: what tracing a topology writes down.

A record is plain numpy and Python. It says which units exist and which connections
run between them, and nothing about how they are stored. Materialization, a separate
step, turns a record into a state. A record stores the initializer of each block and
never calls it.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from plastax._types import Capacity, Hint
from plastax.init import Initializer
from plastax.layers._module import BuildError, Module, setup_tree
from plastax.layers._policies import ConnPolicies, UnitPolicies
from plastax.layers._units import ShapeError, Units
from plastax.policies import INHERIT, BackwardUnitPolicy, ForwardUnitPolicy
from plastax.state import Convolution, Pooling


def _no_ids() -> np.ndarray:
    return np.zeros(0, np.int32)


@dataclass(eq=False)
class UnitBlock:
    """The units one `CreateUnits` call wrote down: a run of consecutive ids.

    Attributes:
        path: The path of the layer that made the block.
        start: The id of the block's first unit. The block is the ids `start` to
            `start + prod(shape) - 1`.
        shape: The arrangement of the units in the handle the call returned.
        constant: The value the units always hold, or None for ordinary units.
        policies: The policies the layer was given for these units, as given: a
            phase the layer did not name is `INHERIT`. Resolving them against a
            network is `plastax.layers.resolve`.
    """

    path: tuple[str, ...]
    start: int
    shape: tuple[int, ...]
    constant: float | None = None
    policies: UnitPolicies = UnitPolicies()


@dataclass(eq=False)
class Native:
    """The tensor operation that computes a block, for when it is run as one.

    A block hinted `plastax.Format.DENSE` is the plain product of its handles
    and its weights unless it says otherwise here. A layer whose connections
    are a convolution or a max pooling says so, with the two grids the
    operation is between; the block's own handles are the windows, tap by tap.

    Attributes:
        op: The convolution's stride, padding and dilation, or the pooling's
            window, stride and padding.
        src: The unit ids of the input, in the shape `spatial + (channels,)`.
        dst: The unit ids of the output, in the shape `out + (features,)`; a
            pooling's features are its input's channels.
    """

    op: Convolution | Pooling
    src: np.ndarray
    dst: np.ndarray


@dataclass(eq=False)
class ConnBlock:
    """The connections one `CreateConnections` call wrote down.

    A block is identified by its path.

    Attributes:
        path: The path of the layer that made the block.
        src: The source unit of each connection, as `(E,)` record ids.
        dst: The destination unit of each connection, as `(E,)` record ids.
        shape: The shape the two handles of the call broadcast to. `src` and `dst`
            are in row-major order over it: connection `k` is at
            `np.unravel_index(k, shape)`, and `src.reshape(shape)` arranges the
            sources as the call saw them.
        init: How the block's weights get their first values (see `plastax.init`),
            or None for the default. Stored here and not called while tracing.
        policies: The policies the layer was given for these connections, as
            given: a phase the layer did not name is `INHERIT`.
        capacity: How many connection slots the layer asked for, as given: a
            number that is at least the block's size, or `Capacity.INITIAL` for
            exactly its size.
        weight_shape: None when every connection has its own weight. Otherwise
            the block shares weights, and this is the shape of its weights, which
            is what its initializer draws. It broadcasts to `shape`: connection
            `k` uses the weight at `np.unravel_index(k, shape)` with every axis
            that `weight_shape` lacks or has as 1 taken at 0. `weight_of` gives
            it. Nothing is stored per connection.
        hint: The hint the layer was given, as given; `Hint()` for none.
        src_ids: The source handle's unit ids, in the handle's own shape, before
            it was broadcast against the destination's. None for a block that
            was not written by `CreateConnections`.
        dst_ids: The same for the destination handle.
        place: None for a block that has every pair its handles broadcast to.
            Otherwise the call left some out (`where=`), and this is the place
            of each connection it did create in row-major order over `shape`,
            ascending: connection `k` is at `np.unravel_index(place[k], shape)`.
        native: None, or the tensor operation the block is when it is hinted
            `plastax.Format.DENSE` and is not the plain product of its handles.
        pool: Whether the block is a `plastax.layers.Pool`: it starts with no
            connections, `src_ids` and `dst_ids` are the units of all its
            source and destination handles, and its sources may be on several
            levels.
    """

    path: tuple[str, ...]
    src: np.ndarray
    dst: np.ndarray
    shape: tuple[int, ...]
    init: Initializer | None = None
    policies: ConnPolicies = ConnPolicies()
    capacity: int | Capacity = Capacity.INITIAL
    weight_shape: tuple[int, ...] | None = None
    hint: Hint = Hint()
    src_ids: np.ndarray | None = None
    dst_ids: np.ndarray | None = None
    place: np.ndarray | None = None
    native: Native | None = None
    pool: bool = False

    def weight_of(self, k: np.ndarray) -> np.ndarray:
        """Give the weight each of some of the block's connections uses.

        Args:
            k: Positions of connections in the block, in block order: integers
                from 0 to the block's size.

        Returns:
            The weight each uses, as an index into the block's weights flattened
            in row-major order, in the shape of `k`. For a block that shares
            nothing, `k` itself: every connection has its own weight.
        """
        if self.weight_shape is None:
            return np.asarray(k)
        # A connection's weight follows from its place in the whole broadcast.
        at = np.asarray(k) if self.place is None else self.place[np.asarray(k)]
        return weight_of(at, self.shape, self.weight_shape)

    @property
    def weight_index(self) -> np.ndarray | None:
        """The weight every connection of a sharing block uses, in block order.

        What `weight_of` gives for the whole block, as the `(E,)` `int32` array
        the engine keeps beside each connection: an index moves with its row,
        however the rows are ordered when the network is built. None for a block
        that shares nothing.
        """
        if self.weight_shape is None:
            return None
        return self.weight_of(np.arange(self.src.size)).astype(np.int32)


def weight_of(
    k: np.ndarray, shape: tuple[int, ...], weight_shape: tuple[int, ...]
) -> np.ndarray:
    """Give the shared weight a connection uses, from its place in its block.

    The weights broadcast to the block's shape as an array would: a connection at
    a place along an axis that `weight_shape` lacks, or has as 1, uses the weight
    at 0 along it. This is integer arithmetic on `k` with constants taken from the
    two shapes, so it is the same on a numpy or a JAX array of positions.

    ```python
    # A shared Dense on (3, 4) inputs with 2 features: block (3, 2, 4), weights (2, 4).
    weight_of(np.arange(24), (3, 2, 4), (2, 4))   # 0 1 ... 7, three times
    ```

    Args:
        k: Positions of connections in row-major order over `shape`.
        shape: The shape of the block.
        weight_shape: The shape of its weights, which broadcasts to `shape`.

    Returns:
        The index of each connection's weight into the weights flattened in
        row-major order, in the shape of `k`.
    """
    padded = (1,) * (len(shape) - len(weight_shape)) + tuple(weight_shape)
    index = np.zeros_like(k)
    place, stride = 1, 1
    # From the last axis to the first: the connection's place along each axis of
    # the block, and, along an axis the weights have, that place's share of the
    # index.
    for n, w in zip(reversed(shape), reversed(padded), strict=True):
        if w != 1:
            index = index + (k // place) % n * stride
            stride *= w
        place *= n
    return index


@dataclass(eq=False)
class Record:
    """What a traced topology consists of.

    Unit ids in a record count up from 0 in the order the units were created. They
    are the record's own names for units: materialization may renumber them.

    Attributes:
        num_units: How many units exist.
        inputs: For each input name, its unit ids in the input's shape.
        unit_blocks: The units layers created, one block per call, in the order
            written. Input units are not in a block.
        blocks: The connections, one block per layer call, in the order written.
        outputs: The unit ids of each handle the topology returned.
    """

    num_units: int = 0
    inputs: dict[str, np.ndarray] = field(default_factory=dict)
    unit_blocks: list[UnitBlock] = field(default_factory=list)
    blocks: list[ConnBlock] = field(default_factory=list)
    outputs: tuple[np.ndarray, ...] = ()
    _sealed: bool = field(default=False, repr=False)
    # The modules this trace set up, by `id`, with their paths; and those of them
    # that have been called. Both belong to the trace, not to the modules, so a
    # module can be traced again.
    _paths: dict[int, tuple[str, ...]] = field(default_factory=dict, repr=False)
    _called: set[int] = field(default_factory=set, repr=False)
    # The unit blocks an activation was applied to through a handle, by their first
    # unit, with the activation's name.
    _activated: dict[int, str] = field(default_factory=dict, repr=False)

    @property
    def constants(self) -> np.ndarray:
        """The ids of the units that always hold one value, as an int32 array."""
        runs = [
            np.arange(b.start, b.start + int(np.prod(b.shape, dtype=np.int64)))
            for b in self.unit_blocks
            if b.constant is not None
        ]
        return np.concatenate([_no_ids(), *runs]).astype(np.int32)

    def _check_open(self) -> None:
        """Refuse to change a record whose trace has finished.

        Raises:
            BuildError: If the trace that made this record has finished.
        """
        if self._sealed:
            raise BuildError(
                "this record is finished: a handle was used after the trace that "
                "made it returned"
            )

    def _claim(self, layer: Module) -> tuple[str, ...]:
        """Note that a layer is being called, and give its path in this trace.

        A layer calls this before it creates anything.

        Args:
            layer: The layer being called.

        Returns:
            The layer's path.

        Raises:
            BuildError: If the trace has finished, or the layer is not part of the
                topology being traced.
            NotImplementedError: If the layer was already called in this trace.
        """
        self._check_open()
        name = type(layer).__name__
        path = self._paths.get(id(layer))
        if path is None:
            raise BuildError(
                f"this {name} is not part of the topology being traced; a layer is "
                f"assigned to an attribute in `setup`"
            )
        if id(layer) in self._called:
            raise NotImplementedError(
                f"{name} at {'.'.join(path) or 'the root'} was called a second time; "
                f"calling a layer more than once is not supported yet"
            )
        self._called.add(id(layer))
        return path

    def _add_unit_block(
        self,
        path: tuple[str, ...],
        shape: tuple[int, ...],
        constant: float | None,
        policies: UnitPolicies,
    ) -> Units:
        """Create one block of units and write it down.

        Args:
            path: The path of the layer creating the units.
            shape: The shape of the new handle.
            constant: The value the units always hold, or None.
            policies: The policies the layer was given for the units.

        Returns:
            A handle to the new units.
        """
        start = self.num_units
        units = self._new_units(shape)
        self.unit_blocks.append(UnitBlock(path, start, units.shape, constant, policies))
        return units

    def _activate(
        self,
        units: Units,
        activation: str,
        forward: ForwardUnitPolicy[Any, Any],
        backward: BackwardUnitPolicy[Any, Any],
    ) -> None:
        """Give the blocks of units a handle names an activation's two unit halves.

        Every block is checked before any is changed.

        Args:
            units: The handle the activation was applied to.
            activation: The activation's name, for the messages.
            forward: The forward unit half.
            backward: The backward unit half.

        Raises:
            BuildError: If the trace has finished; if the handle names units no
                layer made, or part of a block; or if a block has a forward or
                backward unit policy from its layer, or an activation already.
        """
        self._check_open()
        ids = np.unique(units.ids)
        left = ids.size
        touched: list[UnitBlock] = []
        for block in self.unit_blocks:
            size = int(np.prod(block.shape, dtype=np.int64))
            named = int(
                np.count_nonzero((ids >= block.start) & (ids < block.start + size))
            )
            if named == 0:
                continue
            left -= named
            where = ".".join(block.path) or "the root"
            if named < size:
                raise BuildError(
                    f"the activation {activation} was applied to {named} of the "
                    f"{size} units of {where}. The units a layer makes have one "
                    f"unit policy, so an activation is applied to all of them; "
                    f"units that differ are made by a layer of their own"
                )
            if block.start in self._activated:
                raise BuildError(
                    f"the activation {activation} was applied to a handle, and "
                    f"the units of {where} already have the activation "
                    f"{self._activated[block.start]}. Units have one activation; "
                    f"apply the one that is meant"
                )
            for phase in ("forward", "backward"):
                given = getattr(block.policies, phase)
                if given is not INHERIT:
                    raise BuildError(
                        f"the activation {activation} was applied to a handle, and "
                        f"{where} was given a {phase} unit policy of its own "
                        f"({given!r}). Give the layer the policies that are meant, "
                        f"or leave its `{phase}` unit half to the network and "
                        f"apply the activation"
                    )
            touched.append(block)
        if left:
            raise BuildError(
                f"the activation {activation} was applied to {left} units that no "
                f"layer made, such as the network's inputs. An activation is "
                f"applied to the units a layer returns"
            )
        for block in touched:
            block.policies = replace(block.policies, forward=forward, backward=backward)
            self._activated[block.start] = activation

    def _add_block(self, block: ConnBlock) -> None:
        """Write down one block of connections.

        Args:
            block: The block.

        Raises:
            BuildError: If the trace that made this record has finished.
        """
        self._check_open()
        self.blocks.append(block)

    def _new_units(self, shape: tuple[int, ...]) -> Units:
        """Create units and return a handle to them, numbered in row-major order.

        Args:
            shape: The shape of the new handle.

        Returns:
            A handle to `prod(shape)` new units.

        Raises:
            BuildError: If the trace that made this record has finished.
            ShapeError: If an axis length is not a non-negative integer.
        """
        self._check_open()
        # The annotation is not enforced when a shape comes from user code, so the
        # check stays although mypy can prove it from the annotation.
        if not all(
            isinstance(n, int | np.integer) and n >= 0  # type: ignore[redundant-expr]
            for n in shape
        ):
            raise ShapeError(f"a shape is non-negative integers, got {shape!r}")
        count = int(np.prod(shape, dtype=np.int64))
        ids = np.arange(self.num_units, self.num_units + count, dtype=np.int32)
        self.num_units += count
        return Units(ids.reshape(shape), self)


def trace(module: Module, inputs: dict[str, tuple[int, ...]]) -> Record:
    """Run a topology over handles and write down the structure it describes.

    Sets up the module tree, creates the input units (one input after another, in
    the order of `inputs`), calls the module with one handle per input, and records
    what it returned. Nothing is computed and no weights are drawn, so tracing the
    same module twice gives the same record.

    Args:
        module: The topology.
        inputs: The shape of each input, by name. Each name is the name of one
            argument of the module's `__call__`.

    Returns:
        The finished record.

    Raises:
        BuildError: If the module has no `__call__`, if its arguments and `inputs`
            do not have the same names, if it returns anything other than handles
            of this trace, or if one of its modules is already being traced.
    """
    name = type(module).__name__
    tree = setup_tree(module)
    if not callable(module):
        raise BuildError(f"{name} defines no __call__")

    parameters = inspect.signature(module.__call__).parameters
    variadic = [p.name for p in parameters.values() if p.kind in _VARIADIC]
    if variadic:
        raise BuildError(
            f"{name}.__call__ must name each input; it takes *{variadic[0]}"
        )
    unfed = [p for p in parameters if p not in inputs]
    unread = [i for i in inputs if i not in parameters]
    if unfed or unread:
        problems = []
        if unfed:
            problems.append(f"arguments {unfed} have no input")
        if unread:
            problems.append(f"inputs {unread} have no argument")
        raise BuildError(f"{name}.__call__: " + " and ".join(problems))

    record = Record(_paths={id(m): path for m, path in tree})
    handles = {key: record._new_units(tuple(shape)) for key, shape in inputs.items()}
    record.inputs = {key: handle.ids for key, handle in handles.items()}

    # For the length of the trace every module in the tree knows the record, so
    # that a layer called with no handle (`CreateUnits(shape=...)`) can reach it.
    busy = [m for m, _ in tree if m._record is not None]
    if busy:
        raise BuildError(
            f"{type(busy[0]).__name__} is already being traced; a module can be "
            f"part of one trace at a time"
        )
    for m, _ in tree:
        m._record = record
    try:
        returned = module(*(handles[p] for p in parameters))
    finally:
        for m, _ in tree:
            m._record = None
    outputs = returned if isinstance(returned, tuple) else (returned,)
    ids: list[np.ndarray] = []
    for output in outputs:
        if not isinstance(output, Units):
            raise BuildError(
                f"{name}.__call__ must return a handle or a tuple of handles, "
                f"got {type(output).__name__}"
            )
        if output._record is not record:
            raise BuildError(f"{name}.__call__ returned a handle from another trace")
        ids.append(output.ids)
    record.outputs = tuple(ids)
    record._sealed = True
    return record


_VARIADIC = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
