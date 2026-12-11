"""Typed read views and write records over the SOA arenas.

User policies interact with the underlying data via views, rather
than directly indexing a column in user code. Writes are returned
as the associated record so that policies remain functionally
pure and 'vmap'-able.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Int32, Shaped

from plastax._types import (
    WEIGHT_INDEX,
    ConnField,
    ConnIdx,
    UnitField,
    UnitIdx,
    _Field,
    _refuse,
)
from plastax.rng import Rng
from plastax.state import Columns, UnitRun

DT = TypeVar("DT", bound=np.generic)


def _require(kind: type[_Field[Any]], spec: object, where: str) -> None:
    """Refuse a field of the wrong kind where one of `kind` is read or written.

    Runs while a step is traced, so it costs nothing in the compiled step.

    Args:
        kind: `UnitField` or `ConnField`.
        spec: What was given.
        where: The read or the write, for the message, as "a unit view".
    """
    if not isinstance(spec, kind):
        _refuse(
            f"{where} was given {spec!r}, which is not a {kind.__name__}. Unit "
            f"fields are read and written through units, connection fields "
            f"through connections."
        )


type Written = Shaped[Array, ""] | bool | int | float
"""A value a policy writes to one field of one element.

A Python number takes the field's dtype, where it converts without changing kind;
`of` holds it as a weakly typed array.
"""


@dataclasses.dataclass(frozen=True)
class UnitView:
    """A typed read view over the unit SOA columns."""

    _cols: Columns

    def __getitem__(self, key: tuple[UnitField[DT], UnitIdx]) -> Shaped[Array, ""]:
        """Return the scalar value for a field at a unit index.

        Args:
            key: Unit field and unit index to look up.

        Returns:
            The scalar value at that field and index.
        """
        spec, idx = key
        _require(UnitField, spec, "A unit view")
        return self._cols[spec.name][idx]

    def gather(
        self, spec: UnitField[DT], ids: Int32[Array, " n"]
    ) -> Shaped[Array, " n"]:
        """Return a field's values at several units, in the order of `ids`.

        Whole-output rules (`LossPolicy.calculate_loss`) read every output at once
        through this.

        Args:
            spec: Unit field to read.
            ids: Unit indices to read, any order.

        Returns:
            The field's values at `ids`.
        """
        _require(UnitField, spec, "A unit view")
        return self._cols[spec.name][ids]


@dataclasses.dataclass(frozen=True, kw_only=True)
class OwnRowUnitView(UnitView):
    """A unit view also handed one unit's own row: what the dense passes give.

    The view holds the index a policy is called with and that unit's values of
    some fields. A read of one of those fields at that very index returns the
    value, and any other read goes to the columns, so the result is the same
    as `UnitView`'s. The index may be several units (the ids `gather` is called
    with), with a value for each. The index is matched by identity: any other
    index, one computed from it included, is read from the column.

    `_index` is the index the policy is called with, and `_row` the unit's own
    values by field name.
    """

    _index: Any
    _row: Columns

    def __getitem__(self, key: tuple[UnitField[DT], UnitIdx]) -> Shaped[Array, ""]:
        """Return the scalar value for a field at a unit index.

        Args:
            key: Unit field and unit index to look up.

        Returns:
            The unit's own value when the index is the view's and the field is
            in its row; otherwise the column's value at the index.
        """
        spec, idx = key
        _require(UnitField, spec, "A unit view")
        if idx is self._index and spec.name in self._row:
            return self._row[spec.name]
        return super().__getitem__(key)

    def gather(
        self, spec: UnitField[DT], ids: Int32[Array, " n"]
    ) -> Shaped[Array, " n"]:
        """Return a field's values at several units, in the order of `ids`.

        Args:
            spec: Unit field to read.
            ids: Unit indices to read, any order.

        Returns:
            The units' own values when `ids` is the view's index and the field
            is in its row; otherwise the column's values at `ids`.
        """
        _require(UnitField, spec, "A unit view")
        if ids is self._index and spec.name in self._row:
            return self._row[spec.name]
        return super().gather(spec, ids)


@dataclasses.dataclass(frozen=True)
class ConnView:
    """A typed read view over the connection SOA columns.

    Given the network's store of shared weights, a read of a field the store
    holds goes through the connection's `weight_index`: a connection that uses a
    shared weight reads the weight's value, the same through every use, and a
    connection with a weight of its own reads its own. The choice is made for
    each connection, so any connection of the bucket may be read.
    """

    _cols: Columns
    _shared: Columns | None = None

    def __getitem__(self, key: tuple[ConnField[DT], ConnIdx]) -> Shaped[Array, ""]:
        """Return the scalar value for a field at a connection index.

        Args:
            key: Connection field and connection index to look up.

        Returns:
            The scalar value at that field and index.
        """
        spec, idx = key
        _require(ConnField, spec, "A connection view")
        own = self._cols[spec.name][idx]
        if self._shared is None or spec.name not in self._shared:
            return own
        # A connection with a weight of its own holds an index past the end of
        # the store: the fill is read, and not used.
        held = self._shared[spec.name]
        index = self._cols[WEIGHT_INDEX.name][idx]
        through = held.at[index].get(mode="fill", fill_value=0)
        return jnp.where(index < held.shape[0], through, own)


@dataclasses.dataclass(frozen=True, kw_only=True)
class OwnRowConnView(ConnView):
    """A connection view also handed one connection's own row.

    What a dense block's update gives each weight's `step` (`dense.step`). A
    read of one of the row's fields at the view's own index returns the value
    with no indexing of the column, and any other read goes to the columns.
    The result is the same as `ConnView`'s, and what is compiled differs: a map
    over connections that hands each its own values reads the column
    elementwise, where `column[k]` under `jax.vmap` is a gather, and XLA does
    not write a donated column in place through a gather (it adds a copy of
    the column). The index is matched by identity, so any other index, one
    computed from it included, is read from the column.

    `_index` is the index the policy is called with, and `_row` the
    connection's own values by field name.
    """

    _index: ConnIdx
    _row: Columns

    def __getitem__(self, key: tuple[ConnField[DT], ConnIdx]) -> Shaped[Array, ""]:
        """Return the scalar value for a field at a connection index.

        Args:
            key: Connection field and connection index to look up.

        Returns:
            The connection's own value when the index is the view's and the
            field is in its row; otherwise what `ConnView` reads.
        """
        spec, idx = key
        _require(ConnField, spec, "A connection view")
        if idx is self._index and spec.name in self._row:
            return self._row[spec.name]
        return super().__getitem__(key)


type Population = UnitRun | tuple[int, ...]
"""The units at one end of a layer: a run of consecutive ids, or the ids."""


def _ids(population: Population) -> Int32[Array, " n"]:
    """The unit ids of a population, ascending."""
    if isinstance(population, UnitRun):
        size = int(np.prod(population.shape))
        return jnp.int32(population.start) + jnp.arange(size, dtype=jnp.int32)
    return jnp.asarray(sorted(population), jnp.int32)


def _draw_where(allowed: Bool[Array, " n"], rng: Rng) -> Int32[Array, ""]:
    """Draw the position of one true element, each equally likely.

    Args:
        allowed: Which positions may be drawn.
        rng: The draw stream; one draw is taken from it.

    Returns:
        The position. With none allowed it is position 0, which the caller's
        candidate is then vetoed for.
    """
    before = jnp.cumsum(allowed.astype(jnp.int32))
    count = before[-1]
    k = jnp.minimum((rng.uniform() * count).astype(jnp.int32), count - 1)
    return jnp.argmax(before > k).astype(jnp.int32)


def _count(population: Population) -> int:
    """How many units a population has."""
    if isinstance(population, UnitRun):
        return int(np.prod(population.shape))
    return len(population)


def _kth(population: Population, k: Int32[Array, ""]) -> UnitIdx:
    """The k-th unit of a population, by ascending id.

    Args:
        population: The units.
        k: The position, in [0, the population's size).

    Returns:
        The unit's id: an addition for a run, a gather from a constant for ids.
    """
    at = jnp.asarray(k, jnp.int32)
    if isinstance(population, UnitRun):
        return UnitIdx(jnp.int32(population.start) + at)
    return UnitIdx(jnp.asarray(sorted(population), jnp.int32)[at])


@dataclasses.dataclass(frozen=True)
class LayerView:
    """One layer's population, as the layer's growth rule sees it.

    A layer's population is the units it was called with (its sources) and the
    units it returned (its destinations). The view is static: it is made once,
    when the step is compiled, and holds no state. A unit that has been pruned
    is still in the population and may be returned; a proposal with such an end
    is vetoed.
    """

    _sources: Population
    _destinations: Population
    # For a layer that shares weights: the first of its weights in the store,
    # and how many it has.
    _weights: tuple[int, int] | None = None
    # For a pool under topological propagation: the level of every unit of the
    # network. A pair it may hold leads from a unit to a deeper one.
    _levels: Int32[Array, " units"] | None = None
    # The layer's draw stream for one candidate of this step.
    _stream: Callable[[Any], Rng] | None = None

    def rng(self, j: Any) -> Rng:
        """Give the layer's random numbers for one candidate in this step.

        The stream is drawn from the network's seed, the step, the layer and
        the candidate's number: another layer given the same rule, another
        candidate and another step each give other numbers, and the same four
        give the same numbers again. Each draw from the stream that is returned
        is a new number; calling `rng` again starts the stream again.

        Args:
            j: The candidate's number, as `propose` was handed it.

        Returns:
            The stream (`plastax.rng.Rng`): `uniform()`, `normal()`,
            `uniform_int(n)`, `bernoulli(p)`.
        """
        if self._stream is None:
            _refuse(
                "This view was made outside a step, so it has no seed and no "
                "step to draw from."
            )
        assert self._stream is not None
        return self._stream(j)

    @property
    def num_sources(self) -> int:
        """How many sources the layer has, a Python int."""
        return _count(self._sources)

    @property
    def num_destinations(self) -> int:
        """How many destinations the layer has, a Python int."""
        return _count(self._destinations)

    def source(self, k: Int32[Array, ""]) -> UnitIdx:
        """Return the k-th source of the layer, by ascending unit id.

        Args:
            k: The position, in [0, `num_sources`).

        Returns:
            The unit's index.
        """
        return _kth(self._sources, k)

    def destination(self, k: Int32[Array, ""]) -> UnitIdx:
        """Return the k-th destination of the layer, by ascending unit id.

        Args:
            k: The position, in [0, `num_destinations`).

        Returns:
            The unit's index.
        """
        return _kth(self._destinations, k)

    def random_source(self, rng: Rng) -> UnitIdx:
        """Draw one source of the layer, each equally likely.

        Args:
            rng: The proposal's draw stream; one draw is taken from it.

        Returns:
            `source(rng.uniform_int(num_sources))`.
        """
        return self.source(rng.uniform_int(self.num_sources).astype(jnp.int32))

    @property
    def num_weights(self) -> int:
        """How many shared weights the layer has; 0 for a layer that shares none."""
        return 0 if self._weights is None else self._weights[1]

    def weight(self, k: Int32[Array, ""]) -> Int32[Array, ""]:
        """Return the k-th shared weight of the layer, to propose it for growth.

        The weights are counted in row-major order over the layer's weight
        shape, as its kernel is laid out.

        Args:
            k: The position, in [0, `num_weights`).

        Returns:
            The weight, as a `WeightProposal` names it.
        """
        if self._weights is None:
            _refuse(
                "This layer shares no weights, so it has none to name: its "
                "growth rule proposes pairs of units."
            )
        assert self._weights is not None
        return jnp.int32(self._weights[0]) + jnp.asarray(k, jnp.int32)

    def random_weight(self, rng: Rng) -> Int32[Array, ""]:
        """Draw one shared weight of the layer, each equally likely.

        Args:
            rng: The proposal's draw stream; one draw is taken from it.

        Returns:
            `weight(rng.uniform_int(num_weights))`.
        """
        if self._weights is None:
            return self.weight(jnp.int32(0))
        return self.weight(rng.uniform_int(self.num_weights).astype(jnp.int32))

    def random_pair(self, rng: Rng) -> tuple[UnitIdx, UnitIdx]:
        """Draw a source and a destination that the layer may connect.

        For a layer, every one of its sources may be connected to every one of
        its destinations, and this is `random_source` and `random_destination`.
        A pool (`plastax.layers.Pool`) may only hold a connection that leads to
        a unit computed after its source, and two draws made apart would often
        give a pair that is vetoed. Here the source is drawn from those that
        have such a destination, each equally likely, and the destination from
        those computed after it, each equally likely. So a pair whose source
        has few destinations is drawn more often than one whose source has
        many.

        Args:
            rng: The proposal's draw stream; two draws are taken from it.

        Returns:
            The source and the destination.
        """
        if self._levels is None:
            return self.random_source(rng), self.random_destination(rng)
        sources = _ids(self._sources)
        destinations = _ids(self._destinations)
        deep = self._levels[destinations]
        shallow = self._levels[sources]
        src = sources[_draw_where(shallow < jnp.max(deep), rng)]
        dst = destinations[_draw_where(deep > self._levels[src], rng)]
        return UnitIdx(src), UnitIdx(dst)

    def random_destination(self, rng: Rng) -> UnitIdx:
        """Draw one destination of the layer, each equally likely.

        Args:
            rng: The proposal's draw stream; one draw is taken from it.

        Returns:
            `destination(rng.uniform_int(num_destinations))`.
        """
        return self.destination(
            rng.uniform_int(self.num_destinations).astype(jnp.int32)
        )


def _named[F: _Field[Any]](
    kind: str, field: type[F], pairs: tuple[tuple[F, Any], ...]
) -> tuple[dict[str, Any], dict[str, F]]:
    """Key the pairs of a write by field name, refusing a name given twice.

    Args:
        kind: "UnitWrite" or "ConnWrite", for the message.
        field: The kind of field the write holds.
        pairs: The field and value pairs.

    Returns:
        The values by field name, and the field each name came from.

    Raises:
        ValueError: If two pairs name the same field.
    """
    fields: dict[str, Any] = {}
    specs: dict[str, F] = {}
    for spec, value in pairs:
        _require(field, spec, f"{kind}.of")
        if spec.name in fields:
            raise ValueError(
                f"{kind}.of was given the field {spec.name!r} twice; a write "
                f"holds one value for each field"
            )
        # A Python number becomes a weakly typed array: it keeps saying "I take
        # the dtype of what I am written to", and every value is an array.
        number = isinstance(value, bool | int | float)
        fields[spec.name] = jnp.asarray(value) if number else value
        specs[spec.name] = spec
    return fields, specs


@dataclasses.dataclass(frozen=True)
class UnitWrite:
    """Per-unit field writes returned by apply/update policies.

    Attributes:
        fields: Mapping from field name to the scalar value to write.
        specs: The field each name came from, when the write was built with
            `of`. The engine does not read it; the checks that run when a
            network is built do.
    """

    fields: Mapping[str, Shaped[Array, ""]]
    specs: Mapping[str, UnitField[Any]] = dataclasses.field(default_factory=dict)

    @staticmethod
    def of(*pairs: tuple[UnitField[DT], Written]) -> UnitWrite:
        """Build a UnitWrite from field/value pairs.

        Args:
            *pairs: Unit field and value pairs to write.

        Returns:
            A UnitWrite mapping field names to values.
        """
        return UnitWrite(*_named("UnitWrite", UnitField, pairs))


@dataclasses.dataclass(frozen=True)
class ConnWrite:
    """Per-connection field writes returned by apply/update policies.

    Attributes:
        fields: Mapping from field name to the scalar value to write.
        specs: The field each name came from, when the write was built with
            `of`. The engine does not read it; the checks that run when a
            network is built do.
    """

    fields: Mapping[str, Shaped[Array, ""]]
    specs: Mapping[str, ConnField[Any]] = dataclasses.field(default_factory=dict)

    @staticmethod
    def of(*pairs: tuple[ConnField[DT], Written]) -> ConnWrite:
        """Build a ConnWrite from field/value pairs.

        Args:
            *pairs: Connection field and value pairs to write.

        Returns:
            A ConnWrite mapping field names to values.
        """
        return ConnWrite(*_named("ConnWrite", ConnField, pairs))
