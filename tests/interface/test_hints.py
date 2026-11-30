"""Hints: `px.Format`, `px.Hint`, and `hint=` on a layer.

Design document section 4; plan `plans/20261126T193513Z-dense-format.md` (workspace
root), stage 2. So far a hint is checked where it is written and carried in the build
record. The dense format is not built, so a layer hinted `DENSE` is refused when the
network is built.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, CreateConnections, CreateUnits, Dense
from plastax.layers._primitives import check_hint

DENSE = px.Hint(format=px.Format.DENSE)
KEY = jax.random.key(0)


class WeightedSum:
    """Units that sum their weighted inputs."""

    combine = px.monoid.sum_

    def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


def topology(fc: Dense) -> pxl.Module:
    class Topology(pxl.Module):
        def setup(self) -> None:
            self.fc = fc

        def __call__(self, x: pxl.Units) -> pxl.Units:
            return self.fc(x)

    return Topology()


def traced(fc: Dense) -> dict[str, pxl.ConnBlock]:
    record = pxl.trace(topology(fc), {"x": (4,)})
    return {block.path[-1]: block for block in record.blocks}


def network(fc: Dense) -> type[px.Network[None]]:
    attributes = {
        "topology": topology(fc),
        "input_shape": (4,),
        "forward": WeightedSum(),
    }
    return type("Net", (px.Network,), attributes)


# --------------------------------------------------------------------------- #
# The two classes
# --------------------------------------------------------------------------- #
def test_the_formats_are_auto_coo_csr_and_dense() -> None:
    assert [f.name for f in px.Format] == ["AUTO", "COO", "CSR", "DENSE"]


def test_a_hint_with_nothing_given_leaves_the_format_to_the_engine() -> None:
    assert px.Hint().format is px.Format.AUTO


def test_a_hint_is_a_value_and_cannot_be_changed() -> None:
    assert px.Hint(format=px.Format.DENSE) == DENSE
    assert hash(px.Hint(format=px.Format.DENSE)) == hash(DENSE)
    with pytest.raises(dataclasses.FrozenInstanceError):
        DENSE.format = px.Format.CSR  # type: ignore[misc]  # ty: ignore[invalid-assignment]


# --------------------------------------------------------------------------- #
# The record carries the hint
# --------------------------------------------------------------------------- #
def test_a_layer_given_no_hint_records_the_engines_choice() -> None:
    blocks = traced(Dense(3))

    assert all(block.hint == px.Hint() for block in blocks.values())


def test_a_dense_layers_hint_is_the_hint_of_its_weights_and_of_its_bias() -> None:
    blocks = traced(Dense(3, hint=DENSE))

    assert blocks["weight"].hint is DENSE
    assert blocks["bias_weight"].hint is DENSE


@pytest.mark.parametrize("fmt", list(px.Format))
def test_create_connections_records_the_hint_it_is_given(fmt: px.Format) -> None:
    class Topology(pxl.Module):
        def setup(self) -> None:
            self.units = CreateUnits()
            self.weight = CreateConnections(hint=px.Hint(format=fmt))

        def __call__(self, x: pxl.Units) -> pxl.Units:
            y = self.units(shape=(3,))
            self.weight(x[None, :], y[:, None])
            return y

    (block,) = pxl.trace(Topology(), {"x": (4,)}).blocks

    assert block.hint.format is fmt


# --------------------------------------------------------------------------- #
# A hint is checked where it is written
# --------------------------------------------------------------------------- #
# The tests run under a run-time type checker, which stops a wrongly typed keyword
# before the layer sees it. The layer's own check is for a user who runs without
# one, so it is called directly, as `check_capacity` is.
def test_no_hint_is_the_engines_choice() -> None:
    assert check_hint("Dense", None) == px.Hint()
    assert check_hint("Dense", DENSE) is DENSE


@pytest.mark.parametrize("layer", ["Dense", "CreateConnections"])
@pytest.mark.parametrize("given", [px.Format.DENSE, "dense", {"format": "dense"}])
def test_a_hint_that_is_not_a_hint_is_refused_naming_the_layer(
    layer: str, given: Any
) -> None:
    with pytest.raises(BuildError, match=rf"{layer}\(hint=\.\.\.\) takes a px\.Hint"):
        check_hint(layer, given)


def test_a_hint_whose_format_is_not_a_format_is_refused() -> None:
    hint = object.__new__(px.Hint)  # past the type checker, as an unchecked user is
    object.__setattr__(hint, "format", "dense")

    with pytest.raises(BuildError, match=r"takes a px\.Format.*got 'dense'"):
        check_hint("Dense", hint)


# --------------------------------------------------------------------------- #
# What is honoured today
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fmt", [px.Format.AUTO, px.Format.COO, px.Format.CSR])
def test_a_row_format_on_a_layer_builds_as_the_layer_without_it(
    fmt: px.Format,
) -> None:
    plain_static, _ = network(Dense(3)).build(KEY)
    static, _ = network(Dense(3, hint=px.Hint(format=fmt))).build(KEY)

    assert static == plain_static


def test_a_dense_hint_is_refused_at_build_naming_the_layer() -> None:
    with pytest.raises(BuildError, match=r"fc\.weight is hinted px\.Format\.DENSE"):
        network(Dense(3, hint=DENSE)).build(KEY)
