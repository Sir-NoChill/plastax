"""The two kinds of field: `px.UnitField` and `px.ConnField`.

Design document section 3.4. A field is a column of unit state or of connection
state, and which of the two is part of what it is: it is written with its kind,
it is equal only to a field of its kind, and it is read and written only through
the views of its kind.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

import plastax as px
from plastax.layers import BuildError

f32 = np.float32

# What refuses a field of the wrong kind. A user gets a `BuildError`. Under this
# test suite the run-time type checker (`--jaxtyping-packages`) reads the same
# annotations and refuses first.
REFUSED = (BuildError, TypeCheckError)


# --------------------------------------------------------------------------- #
# Writing a field
# --------------------------------------------------------------------------- #
def test_the_type_is_given_in_the_subscript() -> None:
    grad = px.UnitField[np.float32]("grad", default=0.5)

    assert type(grad) is px.UnitField
    assert (grad.name, grad.dtype, grad.default) == ("grad", np.dtype(f32), f32(0.5))


def test_the_type_is_given_as_an_argument() -> None:
    age = px.ConnField("age", np.int32, default=3)

    assert type(age) is px.ConnField
    assert (age.name, age.dtype, age.default) == ("age", np.dtype(np.int32), 3)


def test_the_two_spellings_build_the_same_field() -> None:
    assert px.UnitField[np.float32]("grad") == px.UnitField("grad", np.float32)
    assert hash(px.UnitField[np.float32]("grad")) == hash(
        px.UnitField("grad", np.float32)
    )


def test_the_type_given_twice_is_refused() -> None:
    bound: Any = px.UnitField[np.float32]
    with pytest.raises(BuildError, match="twice"):
        bound("grad", np.float32)


def test_no_type_is_refused() -> None:
    field: Any = px.UnitField
    with pytest.raises(BuildError, match="no type"):
        field("grad")


@pytest.mark.parametrize(
    ("dtype", "zero"),
    [(np.float32, 0.0), (np.int32, 0), (np.bool_, False), (np.complex64, 0j)],
)
def test_the_default_left_out_is_the_zero_of_the_type(dtype: Any, zero: Any) -> None:
    field = px.ConnField("x", dtype)

    assert field.default == zero
    assert field.default.dtype == np.dtype(dtype)


def test_a_default_is_converted_where_that_keeps_its_kind() -> None:
    field = px.UnitField[np.float32]("x", default=1)

    assert field.default == f32(1.0)
    assert field.default.dtype == np.dtype(f32)


@pytest.mark.parametrize(
    ("dtype", "default"),
    [(np.int32, 0.5), (np.float32, True), (np.int32, True), (np.bool_, 1)],
)
def test_a_default_of_another_kind_is_refused(dtype: Any, default: Any) -> None:
    with pytest.raises(BuildError, match="default"):
        px.UnitField("x", dtype, default=default)


def test_a_default_is_one_value() -> None:
    default: Any = [0.0, 1.0]
    with pytest.raises(REFUSED):
        px.UnitField("x", np.float32, default=default)


# --------------------------------------------------------------------------- #
# A field's values have a size known when the network is built
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("item", [list, str, dict, float, int, object])
def test_a_type_that_is_not_a_numpy_scalar_is_refused_in_the_subscript(
    item: Any,
) -> None:
    field: Any = px.UnitField
    with pytest.raises(BuildError, match="not a field type"):
        field[item]


@pytest.mark.parametrize("dtype", [list, str, float, np.str_, np.bytes_, np.object_])
def test_a_type_with_no_fixed_size_is_refused_as_an_argument(dtype: Any) -> None:
    with pytest.raises(BuildError):
        px.UnitField("x", dtype)


def test_an_annotation_is_still_an_annotation() -> None:
    """Subscripted with something that is not a concrete type, nothing is built."""
    field: Any = px.UnitField
    for item in (Any, np.generic, np.floating):
        assert not isinstance(field[item], px.UnitField)
        assert field[item].__origin__ is px.UnitField


# --------------------------------------------------------------------------- #
# The kind is part of the field
# --------------------------------------------------------------------------- #
def test_fields_of_different_kinds_are_not_equal() -> None:
    assert px.UnitField[np.float32]("x") != px.ConnField[np.float32]("x")


def test_the_engines_columns_have_their_kinds() -> None:
    for field in (px.ACTIVATION, px.LEVEL, px.PRUNED):
        assert type(field) is px.UnitField
    for field in (px.WEIGHT, px.FROM_ID, px.TO_ID, px.DEAD):
        assert type(field) is px.ConnField


def test_repr_is_how_the_field_is_written() -> None:
    assert repr(px.UnitField[np.float32]("grad")) == (
        "UnitField[float32]('grad', default=np.float32(0.0))"
    )


# --------------------------------------------------------------------------- #
# Reading and writing through the views of the field's kind
# --------------------------------------------------------------------------- #
UNIT = px.UnitField[np.float32]("seen")
CONN = px.ConnField[np.float32]("mark")
COLUMNS = {"seen": jnp.zeros(3), "mark": jnp.zeros(3)}
ZERO: Any = jnp.int32(0)


def test_a_unit_view_reads_a_unit_field() -> None:
    assert px.UnitView(COLUMNS)[UNIT, ZERO] == 0.0
    assert px.ConnView(COLUMNS)[CONN, ZERO] == 0.0


def test_a_connection_field_read_through_a_unit_view_is_refused() -> None:
    wrong: Any = CONN
    with pytest.raises(REFUSED):
        px.UnitView(COLUMNS)[wrong, ZERO]
    with pytest.raises(REFUSED):
        px.UnitView(COLUMNS).gather(wrong, jnp.arange(2))


def test_a_unit_field_read_through_a_connection_view_is_refused() -> None:
    wrong: Any = UNIT
    with pytest.raises(REFUSED):
        px.ConnView(COLUMNS)[wrong, ZERO]


def test_a_write_takes_fields_of_its_kind_only() -> None:
    unit: Any = UNIT
    conn: Any = CONN

    assert set(px.UnitWrite.of((UNIT, 1.0)).fields) == {"seen"}
    assert set(px.ConnWrite.of((CONN, 1.0)).fields) == {"mark"}
    with pytest.raises(REFUSED):
        px.UnitWrite.of((conn, 1.0))
    with pytest.raises(REFUSED):
        px.ConnWrite.of((unit, 1.0))


# --------------------------------------------------------------------------- #
# A network's and an optimizer's field lists take fields of their kind
# --------------------------------------------------------------------------- #
class Identity(px.policies.ForwardConnPolicy, px.policies.ForwardUnitPolicy):
    """A forward pass that passes the summed input through."""

    combine = px.monoid.sum_

    def map(
        self,
        u: px.UnitView,
        dst: px.UnitIdx,
        src: px.UnitIdx,
        c: px.ConnView,
        cid: px.ConnIdx,
        g: Any,
    ) -> Any:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]

    def apply(self, u: px.UnitView, i: px.UnitIdx, acc: Any, g: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


GRAD = px.UnitField[np.float32]("grad")
AGE = px.ConnField[np.int32]("age")


class Keep(px.policies.UpdateUnitPolicy):
    """Leaves each unit as it is."""

    def update(self, u: px.UnitView, i: px.UnitIdx, g: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, u[px.ACTIVATION, i]))


class NoUpdate:
    """A hand-written optimizer whose update changes nothing."""

    def __init__(self, unit_fields: Any, conn_fields: Any) -> None:
        self.unit_fields = unit_fields
        self.conn_fields = conn_fields
        self.needs_step_counter = False

    def update(self) -> px.policies.Update[Any]:
        return px.policies.Update(unit=Keep())


def test_a_unit_field_in_extra_conn_fields_is_refused() -> None:
    wrong: Any = (GRAD,)
    with pytest.raises(BuildError, match=r"Net\.extra_conn_fields holds .*'grad'"):

        class Net(px.Network[None]):
            forward = Identity()
            extra_conn_fields = wrong


def test_a_connection_field_in_extra_unit_fields_is_refused() -> None:
    wrong: Any = (AGE,)
    with pytest.raises(BuildError, match="list it in extra_conn_fields"):

        class Net(px.Network[None]):
            forward = Identity()
            extra_unit_fields = wrong


def test_an_entry_that_is_not_a_field_is_refused() -> None:
    wrong: Any = ("grad",)
    with pytest.raises(BuildError, match="not a field"):

        class Net(px.Network[None]):
            forward = Identity()
            extra_unit_fields = wrong


def test_a_unit_field_in_an_optimizers_conn_fields_is_refused() -> None:
    message = r"optimizer \(NoUpdate\)\.conn_fields .*list it in unit_fields"
    with pytest.raises(BuildError, match=message):

        class Net(px.Network[None]):
            forward = Identity()
            optimizer = NoUpdate(unit_fields=(), conn_fields=(GRAD,))


def test_fields_of_the_right_kind_are_accepted() -> None:
    other = px.UnitField[np.float32]("opt/seen")

    class Net(px.Network[None]):
        forward = Identity()
        extra_unit_fields = (GRAD,)
        extra_conn_fields = (AGE,)
        optimizer = NoUpdate(unit_fields=(other,), conn_fields=())

    resolved = Net.resolved()
    assert resolved.unit_fields == (GRAD, other)
    assert resolved.conn_fields == (AGE,)
