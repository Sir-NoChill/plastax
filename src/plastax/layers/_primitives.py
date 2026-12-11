"""The two primitives a topology is written with: create units, create connections.

Each call creates a block: a run of consecutive units, or a run of connections. A
block is named by the path of the primitive that made it, and that is what
policies, capacities, hints and initializers attach to. Everything else in
`plastax.layers` can be written with these two.

A primitive creates one kind of element, so each of its five policy keywords
takes that kind's policy directly, not a pair.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from plastax._types import Capacity, Format, Hint
from plastax.init import Initializer
from plastax.layers._module import BuildError, Module, _show
from plastax.layers._policies import Given, conn_policies, unit_policies
from plastax.layers._record import ConnBlock, Native
from plastax.layers._units import ShapeError, Units
from plastax.policies import (
    INHERIT,
    AddUnitPolicy,
    BackwardConnPolicy,
    BackwardUnitPolicy,
    ForwardConnPolicy,
    ForwardUnitPolicy,
    ProposeAddConnPolicy,
    PruneConnPolicy,
    PruneUnitPolicy,
    ScoreAddConnPolicy,
    UpdateConnPolicy,
    UpdateUnitPolicy,
)


def check_capacity(layer: str, capacity: object) -> int | Capacity:
    """Check a `capacity=` keyword where it is written.

    Args:
        layer: The layer's class name, for the message.
        capacity: What the layer was given.

    Returns:
        The capacity: a number of connection slots, or a `plastax.Capacity`.

    Raises:
        BuildError: If it is neither a `plastax.Capacity` nor a non-negative
            integer.
    """
    if isinstance(capacity, Capacity):
        return capacity
    if isinstance(capacity, bool) or not isinstance(capacity, int | np.integer):
        raise BuildError(
            f"{layer}(capacity=...) takes a number of connection slots as an "
            f"integer, or px.Capacity.INITIAL for exactly as many as the layer "
            f"starts with; got {capacity!r}"
        )
    if capacity < 0:
        raise BuildError(
            f"{layer}(capacity=...) takes a number of connection slots, which "
            f"cannot be negative; got {int(capacity)}"
        )
    return int(capacity)


def check_hint(layer: str, hint: object) -> Hint:
    """Check a `hint=` keyword where it is written.

    Args:
        layer: The layer's class name, for the message.
        hint: What the layer was given.

    Returns:
        The hint; `plastax.Hint()` for a layer given none.

    Raises:
        BuildError: If it is neither None nor a `plastax.Hint` whose format is a
            `plastax.Format`.
    """
    if hint is None:
        return Hint()
    if not isinstance(hint, Hint):
        raise BuildError(
            f"{layer}(hint=...) takes a px.Hint, such as "
            f"px.Hint(format=px.Format.DENSE); got {hint!r}"
        )
    if not isinstance(hint.format, Format):
        raise BuildError(
            f"{layer}(hint=px.Hint(format=...)) takes a px.Format, such as "
            f"px.Format.DENSE; got {hint.format!r}"
        )
    return hint


class CreateUnits(Module):
    """Create a block of units. Creates no connections.

    Called with a handle, it creates as many units as the handle has, in the
    handle's shape; the handle is used for its shape and nothing is connected to
    it. Called with `shape=`, it creates a group that stands on its own. Exactly
    one of the two is given.

    ```python
    s = self.sums(a)               # as many units as `a`, in its shape
    one = self.one(shape=())       # a single unit
    ```

    Args:
        constant: A value the units always hold, or None for ordinary units. A bias
            reads a unit made with `constant=1.0`.
        forward: The policy that reduces what arrives at each unit and writes it
            (a `ForwardUnitPolicy`). Like each of the four below: None for no
            policy, and not given to take the network's.
        backward: The same for what is sent back to each unit (a
            `BackwardUnitPolicy`).
        update: The unit update (an `UpdateUnitPolicy`).
        prune: The unit pruning policy (a `PruneUnitPolicy`).
        grow: The unit addition policy (an `AddUnitPolicy`).

    Raises:
        TypeError: If `constant` is neither a number nor None, or a policy keyword
            is not a unit policy of its phase.
    """

    def __init__(
        self,
        *,
        constant: float | int | None = None,
        forward: Given[ForwardUnitPolicy[Any, Any]] = INHERIT,
        backward: Given[BackwardUnitPolicy[Any, Any]] = INHERIT,
        update: Given[UpdateUnitPolicy[Any]] = INHERIT,
        prune: Given[PruneUnitPolicy[Any]] = INHERIT,
        grow: Given[AddUnitPolicy[Any]] = INHERIT,
    ) -> None:
        if constant is not None and (
            isinstance(constant, bool)
            or not isinstance(constant, int | float | np.integer | np.floating)
        ):
            raise TypeError(
                f"a constant is a number or None, got {type(constant).__name__}"
            )
        self.constant = None if constant is None else float(constant)
        self.policies = unit_policies(
            type(self).__name__,
            forward=forward,
            backward=backward,
            update=update,
            prune=prune,
            grow=grow,
        )

    # `Module` declares `__call__` as an attribute so that each subclass may choose
    # its own arguments; ty reads a method with narrower arguments as an invalid
    # override of that attribute.
    def __call__(  # ty: ignore[incompatible-mutable-override]
        self, like: Units | None = None, *, shape: tuple[int, ...] | None = None
    ) -> Units:
        """Create the units.

        Args:
            like: A handle whose shape the new units take.
            shape: The shape of the new units, when no handle gives it.

        Returns:
            A handle to the new units.

        Raises:
            TypeError: If both or neither of `like` and `shape` are given, or
                `like` is not a handle.
            BuildError: If no trace is running that this layer is part of, or
                `like` comes from another trace.
        """
        if (like is None) == (shape is None):
            raise TypeError(
                "CreateUnits is called with a handle or with `shape=`, and not both"
            )
        if like is not None and not isinstance(like, Units):
            raise TypeError(
                f"CreateUnits is called with a handle, got {type(like).__name__}"
            )
        record = self._record
        if record is None:
            raise BuildError(
                "this CreateUnits is not part of a topology being traced: either no "
                "trace is running, or it was not assigned to an attribute in `setup`"
            )
        if like is not None and like._record is not record:
            raise BuildError("CreateUnits was given a handle from another trace")
        path = record._claim(self)
        new_shape = like.shape if like is not None else tuple(shape or ())
        return record._add_unit_block(path, new_shape, self.constant, self.policies)


class CreateConnections(Module):
    """Create a block of connections between units that exist. Creates no units.

    The two handles are broadcast against each other as arrays are, and each
    element of `src` is connected to the element of `dst` at the same place. The
    block is in row-major order over the broadcast shape. Arranging the handles is
    how the wiring is chosen:

    ```python
    self.skip(a, b)                                 # one to one, same shape
    self.full(a[None, :], b[:, None])               # every unit of a to every b
    self.weight(x[..., None, :], y[..., :, None])   # the same along the last axis
    self.bias(one, y)                               # one unit to every unit of y
    ```

    Several calls into the same units all feed those units, and two calls may
    connect the same pair of units, as two connections.

    Every connection has its own weight unless the call is given `weight_shape`.
    The weights are then an array of that shape, broadcast against the handles as
    a third operand: connections that differ only along an axis the weights lack,
    or have as 1, share a weight. There is still one connection for each use.

    ```python
    # One 2 x 4 weight array used at each of 3 positions: x is (3, 4), y is (3, 2).
    self.weight(x[..., None, :], y[..., :, None], weight_shape=(2, 4))
    # One weight for each position, used by all 8 of its connections.
    self.weight(x[..., None, :], y[..., :, None], weight_shape=(3, 1, 1))
    ```

    Args:
        init: How the block's weights get their first values: an initializer of
            `plastax.init`, or any function `(key, fans) -> weights`. None for the
            default.
        capacity: How many connection slots the block is given: a number, or
            `plastax.Capacity.INITIAL` (the default) for exactly as many as it
            has connections. A number above that leaves room for growth.
        hint: What is predicted to run the block best (a `plastax.Hint`), or
            None for the engine's choice.
        forward: The policy that maps each connection to a value for its
            destination (a `ForwardConnPolicy`). Like each of the four below: None
            for no policy, and not given to take the network's.
        backward: The same for its source (a `BackwardConnPolicy`).
        update: The connection update (an `UpdateConnPolicy`).
        prune: The connection pruning policy (a `PruneConnPolicy`).
        grow: The connection growth policy (a `ScoreAddConnPolicy` or a
            `ProposeAddConnPolicy`).

    Raises:
        TypeError: If a policy keyword is not a connection policy of its phase.
        BuildError: If `capacity` is neither a `plastax.Capacity` nor a
            non-negative integer, or `hint` is not a `plastax.Hint`.
    """

    def __init__(
        self,
        *,
        init: Initializer | None = None,
        capacity: int | Capacity = Capacity.INITIAL,
        hint: Hint | None = None,
        forward: Given[ForwardConnPolicy[Any, Any]] = INHERIT,
        backward: Given[BackwardConnPolicy[Any, Any]] = INHERIT,
        update: Given[UpdateConnPolicy[Any, Any]] = INHERIT,
        prune: Given[PruneConnPolicy[Any]] = INHERIT,
        grow: Given[ScoreAddConnPolicy[Any] | ProposeAddConnPolicy[Any]] = INHERIT,
    ) -> None:
        self.init = init
        self.capacity = check_capacity(type(self).__name__, capacity)
        self.hint = check_hint(type(self).__name__, hint)
        self.policies = conn_policies(
            type(self).__name__,
            forward=forward,
            backward=backward,
            update=update,
            prune=prune,
            grow=grow,
        )

    # See the note on `CreateUnits.__call__`.
    def __call__(  # ty: ignore[incompatible-mutable-override]
        self,
        src: Units,
        dst: Units,
        *,
        weight_shape: tuple[int, ...] | None = None,
        where: np.ndarray | None = None,
        native: Native | None = None,
    ) -> None:
        """Create the connections.

        Args:
            src: The source units.
            dst: The destination units.
            weight_shape: None for a weight of its own on every connection.
                Otherwise the shape of the block's shared weights, which is the
                shape the initializer draws. It broadcasts to the shape the
                handles broadcast to, and each of its axes is as long as that
                axis of the handles' shape, or 1 to share the weights along it.
            where: None to connect every pair the handles broadcast to.
                Otherwise an array of booleans that broadcasts to the handles'
                shape: a pair where it is False is not created. The weights
                still broadcast against the whole shape, so a connection uses
                the weight of its place whether or not its neighbours exist.
                This is how a window that reaches past the edge of its input
                is written.
            native: None, or the tensor operation these connections are, for a
                layer hinted `plastax.Format.DENSE` whose connections are not
                the plain product of its handles (`plastax.layers.Native`). It
                changes nothing about what is created; `Conv` and `MaxPool`
                give it.

        Raises:
            TypeError: If `src` or `dst` is not a handle.
            BuildError: If the two handles come from different traces, the call
                creates more connections than the layer's capacity,
                `weight_shape` is not a tuple of non-negative integers, `where`
                is not an array of booleans, `where` leaves a shared weight
                with no connection, or `where` is given to a layer hinted
                `plastax.Format.DENSE` that shares its weights.
            ShapeError: If the two handles do not broadcast against each other,
                or `weight_shape` or `where` does not broadcast to their shape.
            ValueError: If the same source and destination are paired twice.
        """
        for end in (src, dst):
            if not isinstance(end, Units):
                raise TypeError(
                    f"CreateConnections is called with two handles, "
                    f"got {type(end).__name__}"
                )
        record = src._record
        if dst._record is not record:
            raise BuildError("the two handles come from different traces")
        try:
            shape = np.broadcast_shapes(src.shape, dst.shape)
        except ValueError:
            raise ShapeError(
                f"handles of shapes {src.shape} and {dst.shape} do not broadcast "
                f"against each other"
            ) from None
        sources = np.broadcast_to(src.ids, shape).reshape(-1)
        destinations = np.broadcast_to(dst.ids, shape).reshape(-1)
        place: np.ndarray | None = None
        if where is not None:
            mask = np.asarray(where)
            if mask.dtype != np.bool_:
                raise BuildError(
                    f"`where` says which pairs are created, as an array of "
                    f"booleans; got an array of {mask.dtype}"
                )
            try:
                kept = np.broadcast_to(mask, shape).reshape(-1)
            except ValueError:
                raise ShapeError(
                    f"`where` of shape {mask.shape} does not broadcast to the "
                    f"handles' shape {shape}"
                ) from None
            if (
                self.hint.format is Format.DENSE
                and native is None
                and weight_shape is not None
            ):
                # A layer with a weight for every pair starts with the pairs
                # left out dead in its mask. A mask of shared weights leaves
                # out a weight, not one use of it.
                raise BuildError(
                    "a layer hinted px.Format.DENSE that shares its weights is "
                    "run as one tensor product over every pair of its handles, "
                    "so it cannot leave pairs out with `where`; leave the hint out"
                )
            place = np.flatnonzero(kept)
            sources, destinations = sources[place], destinations[place]

        pair = sources.astype(np.int64) * record.num_units + destinations
        _, first, count = np.unique(pair, return_index=True, return_counts=True)
        if (count > 1).any():
            k = int(first[count > 1].min())
            raise ValueError(
                f"unit {int(sources[k])} is connected to unit "
                f"{int(destinations[k])} more than once in one call"
            )

        path = record._claim(self)
        if not isinstance(self.capacity, Capacity) and self.capacity < sources.size:
            raise BuildError(
                f"{_show(path)} creates {sources.size} connections and was given "
                f"capacity={self.capacity}. A capacity is the number of slots the "
                f"layer has, so it is at least the number it starts with; "
                f"px.Capacity.INITIAL gives exactly that many"
            )
        record._add_block(
            ConnBlock(
                path,
                sources,
                destinations,
                shape,
                self.init,
                self.policies,
                self.capacity,
                _weight_shape(path, shape, weight_shape),
                self.hint,
                src.ids,
                dst.ids,
                place,
                native,
            )
        )
        block = record.blocks[-1]
        if block.weight_index is not None and block.weight_shape is not None:
            size = int(np.prod(block.weight_shape, dtype=np.int64))
            unused = np.setdiff1d(np.arange(size), block.weight_index)
            if unused.size:
                at = np.unravel_index(int(unused[0]), block.weight_shape)
                raise BuildError(
                    f"{_show(path)} shares weights of shape {block.weight_shape}, "
                    f"and `where` leaves {unused.size} of them with no connection "
                    f"(the first at {tuple(int(i) for i in at)}). Every weight a "
                    f"layer has is used at least once when it is built"
                )


class Pool(CreateConnections):
    """Connections grown between the units of any layers. Creates none itself.

    A pool starts empty and is filled by its growth rule, which may connect any
    of the pool's sources to any of its destinations, whatever layers made
    them:

    ```python
    self.cross = px.layers.Pool(capacity=4096, grow=Anywhere())
    ...
    self.cross(sources=[x, h1, h2], destinations=[h2, out])
    ```

    Under topological propagation a connection leads from a unit to one that is
    computed after it, so a candidate that does not is vetoed, as a score of
    minus infinity is. `LayerView.random_pair` draws only pairs the pool may
    hold. Under pipeline propagation any two units may be connected.

    The pool has `capacity` slots and never more: a candidate with no free slot
    is dropped. A connection is stored with those that leave units on its
    source's level, so the slots are divided between the levels of the pool's
    sources, in proportion to how many of its sources are on each, and a
    candidate is dropped when its own level's slots are full.

    Args:
        capacity: How many connection slots the pool has.
        grow: The rule that fills it (a `ProposeAddConnPolicy` or a
            `ScoreAddConnPolicy`).
        prune: The connection pruning policy (a `PruneConnPolicy`).
        init: Not used by a pool: a grown connection has the values its
            rule's `init` writes.
        forward: The policy that maps each connection to a value for its
            destination (a `ForwardConnPolicy`).
        backward: The same for its source (a `BackwardConnPolicy`).
        update: The connection update (an `UpdateConnPolicy`).

    Each policy may be left out to take the network's, but for `grow`.

    Raises:
        BuildError: If `capacity` is not a number of slots above 0, or `grow`
            is not given.
    """

    def __init__(
        self,
        *,
        capacity: int,
        grow: ScoreAddConnPolicy[Any] | ProposeAddConnPolicy[Any],
        prune: Given[PruneConnPolicy[Any]] = INHERIT,
        init: Initializer | None = None,
        forward: Given[ForwardConnPolicy[Any, Any]] = INHERIT,
        backward: Given[BackwardConnPolicy[Any, Any]] = INHERIT,
        update: Given[UpdateConnPolicy[Any, Any]] = INHERIT,
    ) -> None:
        if isinstance(capacity, Capacity) or capacity == 0:
            raise BuildError(
                f"Pool(capacity=...) is the number of slots the pool has, a "
                f"whole number above 0; got {capacity!r}. A pool starts with no "
                f"connections, so it has no size of its own"
            )
        if grow is None or grow is INHERIT:
            raise BuildError(
                "Pool(grow=...) is the rule that fills it, and a pool has no "
                "connections but those its rule grows; give it a growth policy"
            )
        super().__init__(
            init=init,
            capacity=capacity,
            forward=forward,
            backward=backward,
            update=update,
            prune=prune,
            grow=grow,
        )

    def __call__(  # ty: ignore[incompatible-method-override]
        self,
        sources: Units | Sequence[Units],
        destinations: Units | Sequence[Units],
    ) -> None:
        """Say which units the pool may connect.

        Args:
            sources: The units a connection may start from: a handle, or
                several.
            destinations: The units one may end at: a handle, or several.

        Raises:
            TypeError: If something given is not a handle.
            BuildError: If no source or no destination is given, or the
                handles come from different traces.
        """
        ends: list[np.ndarray] = []
        record = None
        for name, given in (("sources", sources), ("destinations", destinations)):
            handles = [given] if isinstance(given, Units) else list(given)
            for handle in handles:
                if not isinstance(handle, Units):
                    raise TypeError(
                        f"Pool is called with handles, or lists of handles, as "
                        f"its {name}; got {type(handle).__name__}"
                    )
                if record is not None and handle._record is not record:
                    raise BuildError("the handles come from different traces")
                record = handle._record
            ids = [np.asarray(handle.ids).reshape(-1) for handle in handles]
            ends.append(
                np.unique(np.concatenate(ids)) if ids else np.zeros(0, np.int32)
            )
        if record is None:
            raise BuildError("Pool was given no sources and no destinations")
        path = record._claim(self)
        for name, ids in zip(("sources", "destinations"), ends, strict=True):
            if ids.size == 0:
                raise BuildError(f"{_show(path)} was given no {name}")
        none = np.zeros(0, ends[0].dtype)
        record._add_block(
            ConnBlock(
                path,
                none,
                none,
                (0,),
                self.init,
                self.policies,
                self.capacity,
                None,
                self.hint,
                ends[0],
                ends[1],
                None,
                None,
                True,
            )
        )


def _weight_shape(
    path: tuple[str, ...],
    shape: tuple[int, ...],
    weight_shape: object,
) -> tuple[int, ...] | None:
    """Check the shape a call was given for its shared weights.

    Args:
        path: The layer's path, for a message.
        shape: The shape the call's handles broadcast to.
        weight_shape: What the call was given, or None.

    Returns:
        The shape as a tuple of ints, or None for a call that shares nothing.

    Raises:
        BuildError: If `weight_shape` is not a tuple of non-negative integers.
        ShapeError: If it does not broadcast to `shape`.
    """
    if weight_shape is None:
        return None
    where = _show(path)
    if not isinstance(weight_shape, tuple) or not all(
        isinstance(n, int | np.integer) and not isinstance(n, bool) and n >= 0
        for n in weight_shape
    ):
        raise BuildError(
            f"{where} was given weight_shape={weight_shape!r}. It is the shape of "
            f"the shared weights, a tuple of non-negative integers such as (2, 4); "
            f"the values of the weights come from `init`"
        )
    drawn = tuple(int(n) for n in weight_shape)
    try:
        fits = np.broadcast_shapes(drawn, shape) == shape
    except ValueError:
        fits = False
    if not fits:
        raise ShapeError(
            f"{where} connects handles that broadcast to {shape} and was given "
            f"weight_shape={drawn}, which does not broadcast to it. Each axis of "
            f"weight_shape, counted from the last, is as long as that axis of "
            f"{shape}, or 1 to share the weights along it; an axis left out at "
            f"the front is shared"
        )
    return drawn
