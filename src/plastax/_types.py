"""Core shared types.

Typing discipline for the package.

Plastax defines a network as a Struct of Arrays (SoA),
each array containing some metadata fields of either
the units (sometimes called neurons, depending on the
algorithm) or the connections between them. Some
metadata is implemented by default for all connections
and units, but the user can also specify arbitrary
metadata so long as it is of a known size at compile
time.

A metadata field is a `UnitField` or a `ConnField`,
generic over the numpy scalar type of its column, so a
view's read returns a correctly typed array and a field
of one kind cannot be read through a view of the other.

Indices are distinct NewTypes so they cannot be
interchanged; array shapes are expressed with jaxtyping
annotations.
"""

from __future__ import annotations

import dataclasses
import enum
from typing import Any, NewType, NoReturn, cast, overload

import numpy as np
from jaxtyping import Array, Bool, Int32

# All units are in unit space, all connections in connection space
UnitIdx = NewType("UnitIdx", Int32[Array, ""])
ConnIdx = NewType("ConnIdx", Int32[Array, ""])
Level = NewType("Level", int)  # for topological sort layer deps


class Propagation(enum.Enum):
    """Sweep scheduling mode."""

    TOPOLOGICAL = "topological"
    PIPELINE = "pipeline"


class Capacity(enum.Enum):
    """How many slots a block of connections is given, where a count is not.

    A block's capacity is a number of slots, or one of these.

    Attributes:
        INITIAL: Exactly as many slots as the block has connections when the
            network is built. A slot freed by pruning can be filled again; the
            block never holds more connections than it started with.
    """

    INITIAL = "initial"


class Format(enum.Enum):
    """How a block of connections is stored and run.

    Attributes:
        AUTO: The engine's choice. Today that is connection rows.
        COO: Connection rows in any order. Recorded; changes nothing yet.
        CSR: Connection rows sorted by destination. Recorded; changes nothing yet.
        DENSE: No connection rows: the weights are one array and the block is one
            tensor operation.
    """

    AUTO = "auto"
    COO = "coo"
    CSR = "csr"
    DENSE = "dense"


@dataclasses.dataclass(frozen=True)
class Hint:
    """What the user predicts will run a layer best, given to it as `hint=`.

    A hint the layer cannot honour is an error when the network is built, never
    a silent fall back.

    Attributes:
        format: How the layer's connections are stored and run.
    """

    format: Format = Format.AUTO


@dataclasses.dataclass(frozen=True)
class ShardSpec:
    """Scheme-A sharding config: connections split over a device-mesh axis.

    Units and globals are replicated on every device; the connection arenas
    are sharded on their capacity axis, and each phase's per-shard partial
    accumulators are combined with a monoid collective. Held as a static,
    hashable field on NetworkStatic so a sharding change forces a recompile.

    Attributes:
        axis_name: Name of the mesh axis the connections are sharded over.
        num_shards: Number of shards (devices) along that axis.
    """

    axis_name: str
    num_shards: int


type _Default = bool | int | float | complex | np.generic
"""What a field's default may be written as."""


def _refuse(message: str) -> NoReturn:
    """Raise a `BuildError` for a field written wrongly.

    The class is imported here because this module is the leaf of the package
    and `BuildError` lives in `plastax.layers` until the error taxonomy gives
    the errors a module of their own.

    Args:
        message: What cannot be done, and what to do.

    Raises:
        BuildError: always.
    """
    from plastax.layers._module import BuildError

    raise BuildError(message)


# The numpy kinds a column may hold: booleans, integers, floats and complex
# numbers. Each is one value of a size known when the network is built.
_FIXED_SIZE_KINDS = "biufc"
# How a default's kind may differ from its field's: an integer into a float or
# a complex field, a float into a complex field. Nothing else is converted.
_WIDENS_TO = {"i": "iufc", "u": "iufc", "f": "fc", "c": "c", "b": "b"}


def _is_scalar_type(item: object) -> bool:
    """Whether `item` is a concrete numpy scalar type, such as `np.float32`.

    The abstract ones (`np.generic`, `np.floating`) are not: they appear in
    annotations, where a subscript must stay an ordinary generic alias.

    Args:
        item: What a field class was subscripted with.

    Returns:
        True for a type a column can be allocated with.
    """
    return (
        isinstance(item, type)
        and issubclass(item, np.generic)
        and item in set(np.sctypeDict.values())
    )


@dataclasses.dataclass(frozen=True, init=False)
class _Field[DT: np.generic]:
    """One column of state: its name, its type and the value a new row holds.

    The base of `UnitField` and `ConnField`, which are what a user writes. Two
    fields are equal when their kind, name, type and default are equal.

    The type is given once, in the subscript or as the second argument:

        GRAD = px.UnitField[np.float32]("grad", default=0.0)
        GRAD = px.UnitField("grad", np.float32, default=0.0)

    It is a numpy scalar type of a size known when the network is built: a
    boolean, an integer, a float or a complex number. A list, a string or any
    other value that can change size is refused.

    Type Args:
        DT: the numpy scalar type of the column, which a view's read returns.

    Args:
        name: The column's name.
        dtype: The numpy scalar type, when it is not given in the subscript.
        default: The value of a new row; left out, the zero of the type.

    Attributes:
        name: The column's name.
        dtype: The numpy dtype of the column's values.
        default: The value of a row that is newly allocated or newly freed.
    """

    name: str
    dtype: np.dtype[DT]
    default: DT

    @overload
    def __init__(self, name: str, *, default: _Default | None = None) -> None: ...
    @overload
    def __init__(
        self,
        name: str,
        dtype: type[DT],
        *,
        default: _Default | None = None,
    ) -> None: ...
    def __init__(
        self,
        name: str,
        dtype: type[DT] | None = None,
        *,
        default: _Default | None = None,
    ) -> None:
        kind = type(self).__name__
        if dtype is None:
            _refuse(
                f"{kind}({name!r}) was given no type. Write "
                f"{kind}[np.float32]({name!r}) or {kind}({name!r}, np.float32)."
            )
        if not _is_scalar_type(dtype):
            _refuse(
                f"{kind}({name!r}) was given the type {_type_name(dtype)}. A field "
                f"holds one numpy scalar per element, such as np.float32, np.int32 "
                f"or np.bool_."
            )
        resolved: np.dtype[DT] = np.dtype(dtype)
        if resolved.kind not in _FIXED_SIZE_KINDS:
            _refuse(
                f"{kind}({name!r}) was given the type {_type_name(dtype)}, whose "
                f"values have no fixed size. A field holds a boolean, an integer, a "
                f"float or a complex number."
            )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "dtype", resolved)
        object.__setattr__(self, "default", _default_of(kind, name, resolved, default))

    def __class_getitem__(cls, item: object) -> Any:
        """Bind the field's type: `UnitField[np.float32]`.

        Args:
            item: A concrete numpy scalar type, or anything an annotation may
                hold (`Any`, `np.generic`, a type variable).

        Returns:
            For a concrete numpy scalar type, a callable taking `(name, *,
            default=None)` that builds the field. Otherwise the ordinary
            generic alias, so an annotation means what it always does.
        """
        if _is_scalar_type(item):
            kind: type[_Field[Any]] = getattr(cls, "_kind", cls)
            key = (kind, cast("type[np.generic]", item))
            if key not in _BOUND:
                _BOUND[key] = _Bound(
                    kind.__name__, (kind,), {"_kind": kind, "_dtype": item}
                )
            return _BOUND[key]
        if (
            isinstance(item, type)
            and item is not Any
            and not issubclass(item, np.generic)
        ):
            _refuse(
                f"{cls.__name__}[{_type_name(item)}] is not a field type. A field "
                f"holds one numpy scalar per element, such as np.float32, np.int32 "
                f"or np.bool_; a list or any other value that can change size is "
                f"not allowed."
            )
        # Generic's own subscript; mypy does not model it on a PEP 695 class.
        return super().__class_getitem__(item)  # type: ignore[misc]

    def __repr__(self) -> str:
        """Show the field as it is written."""
        return (
            f"{type(self).__name__}[{self.dtype.name}]"
            f"({self.name!r}, default={self.default!r})"
        )


def _type_name(item: object) -> str:
    """A type's name for a message, or the value's repr."""
    return getattr(item, "__name__", repr(item))


def _default_of[DT: np.generic](
    kind: str, name: str, dtype: np.dtype[DT], default: _Default | None
) -> DT:
    """A field's default as a value of its type.

    Args:
        kind: "UnitField" or "ConnField", for the message.
        name: The field's name, for the message.
        dtype: The field's dtype.
        default: What was given, or None for the type's zero.

    Returns:
        The default, converted where that keeps its kind.
    """
    if default is None:
        zero: DT = dtype.type(0)
        return zero
    given = np.asarray(default)
    if given.ndim != 0 or dtype.kind not in _WIDENS_TO.get(given.dtype.kind, ""):
        _refuse(
            f"{kind}({name!r}) has the type {dtype.name} and was given the default "
            f"{default!r}. A default is one value of the field's type; a number is "
            f"converted only where that keeps its kind (1 into a float field, not "
            f"0.5 into an integer field or True into a number)."
        )
    value: DT = dtype.type(default)
    return value


class _Bound(type):
    """A field class with its type filled in: what `UnitField[np.float32]` is.

    It is a class, so it is an annotation a run-time type checker can test: a
    field is an instance of it when it is of that kind and holds that type.
    Calling it builds a plain `UnitField` or `ConnField`, never an instance of
    the bound class itself.
    """

    _kind: type[_Field[Any]]
    _dtype: type[np.generic]

    def __call__(  # type: ignore[override]
        cls, name: str, *extra: object, default: _Default | None = None
    ) -> _Field[Any]:
        """Build the field.

        Args:
            name: The column's name.
            *extra: Nothing. A type given here as well is refused.
            default: The value of a new row, or None for the type's zero.

        Returns:
            The field, an instance of `UnitField` or `ConnField` itself.
        """
        if extra:
            _refuse(
                f"{cls!r}({name!r}, ...) was given the type twice: as "
                f"[{cls._dtype.__name__}] and as the argument "
                f"{_type_name(extra[0])}. Give it once."
            )
        return cls._kind(name, cls._dtype, default=default)

    def __instancecheck__(cls, instance: object) -> bool:
        """Whether `instance` is a field of this kind holding this type."""
        if not isinstance(instance, _Field) or not isinstance(instance, cls._kind):
            return False
        return bool(instance.dtype == np.dtype(cls._dtype))

    def __repr__(cls) -> str:
        """Show the bound class as it is written."""
        return f"{cls._kind.__name__}[{cls._dtype.__name__}]"


# One bound class for each kind and type, so `UnitField[np.float32]` is the same
# object wherever it is written.
_BOUND: dict[tuple[type[_Field[Any]], type[np.generic]], _Bound] = {}


class UnitField[DT: np.generic](_Field[DT]):
    """A column of unit state, read with `u[FIELD, i]`.

    See `_Field` for how one is written.

    Type Args:
        DT: the numpy scalar type of the column.
    """


class ConnField[DT: np.generic](_Field[DT]):
    """A column of connection state, read with `c[FIELD, cid]`.

    See `_Field` for how one is written.

    Type Args:
        DT: the numpy scalar type of the column.
    """


# The engine's own connection columns.
FROM_ID: ConnField[np.int32] = ConnField("from_id", np.int32)
TO_ID: ConnField[np.int32] = ConnField("to_id", np.int32)
DEAD: ConnField[np.bool_] = ConnField("dead", np.bool_, default=True)
WEIGHT: ConnField[np.float32] = ConnField("weight", np.float32)

# Which shared weight a connection uses: its place in the network's store of
# shared weights (`NetworkState.shared`). A connection with a weight of its own
# holds `NOT_SHARED`, which is past the end of any store, so a read through it
# finds nothing and takes the connection's own value. Never a negative number:
# a negative index counts from the end. The column exists only in a network
# that shares a weight, and is not exported: no policy names it.
NOT_SHARED = np.iinfo(np.int32).max
WEIGHT_INDEX: ConnField[np.int32] = ConnField(
    "weight_index", np.int32, default=NOT_SHARED
)

# The engine's own unit columns (accumulator columns are materialized per
# monoid leaf by the sweep builder, not declared here).
ACTIVATION: UnitField[np.float32] = UnitField("activation", np.float32)
LEVEL: UnitField[np.int32] = UnitField("level", np.int32)
# Unit-slot liveness: True for a slot that holds no live unit (never
# allocated, or pruned). Materialized only when the network declares a unit
# capacity; every apply and growth skip a slot it marks. Input and output
# units are never pruned, so the loss always sees live outputs.
PRUNED: UnitField[np.bool_] = UnitField("pruned", np.bool_, default=True)

DeadMask = Bool[Array, " capacity"]
