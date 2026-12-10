"""Domain: a network's configuration, `px.Config`.

A network's policies say what it computes; its `config` holds the plain values that
are not policies: how its units are ordered, its seed, its capacities. The rule of
every test here: a value is given in one place, `config = px.Config(...)` on the
network, it is checked where it is written, and a network that gives none has the
defaults.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any

import numpy as np
import pytest
from jaxtyping import TypeCheckError

import plastax as px
import plastax.layers as pxl

from . import nets
from .nets import W23, W34, X4

PIPELINE = px.Propagation.PIPELINE


# --------------------------------------------------------------------------- #
# What a configuration is
# --------------------------------------------------------------------------- #
def test_a_configuration_given_nothing_has_the_defaults() -> None:
    assert dataclasses.asdict(px.Config()) == {
        "format": px.Format.AUTO,
        "propagation": px.Propagation.TOPOLOGICAL,
        "representation_optimization": False,
        "unit_capacity": None,
        "seed": 0,
        "capacity_headroom": 0.0,
        "capacity_align": 1024,
        "max_levels": 1024,
        "kahn_max_depth": None,
        "structural_interval": 1,
        "sharding": None,
    }


def test_a_network_that_gives_no_configuration_has_the_defaults() -> None:
    net = nets.network(nets.chain(nets.dense(W34)), (4,))

    assert net.config == px.Config()


def test_a_configuration_is_a_value_given_by_keyword() -> None:
    config = px.Config(seed=3)

    assert config == px.Config(seed=3)
    assert hash(config) == hash(px.Config(seed=3))
    assert config != px.Config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.seed = 4  # type: ignore[misc]
    with pytest.raises(TypeError):
        px.Config(px.Format.AUTO)  # type: ignore[misc]


def test_a_variant_of_a_network_changes_what_differs_in_its_configuration() -> None:
    base = nets.network(
        nets.chain(nets.dense(W34)), (4,), config=px.Config(seed=3, max_levels=8)
    )

    class Variant(base):  # type: ignore[valid-type, misc]
        config = dataclasses.replace(base.config, seed=4)

    class Same(base):  # type: ignore[valid-type, misc]
        pass

    assert Variant.config == px.Config(seed=4, max_levels=8)
    assert Same.config is base.config


# --------------------------------------------------------------------------- #
# What a network does with it
# --------------------------------------------------------------------------- #
def test_the_propagation_of_a_network_is_its_configurations() -> None:
    def two_layers(**attributes: Any) -> type[px.Network[Any]]:
        return nets.network(
            nets.chain(nets.dense(W34), nets.dense(W23)), (4,), **attributes
        )

    sorted_ = nets.Run(two_layers()).step(X4)
    piped = nets.Run(two_layers(config=px.Config(propagation=PIPELINE))).step(X4)

    # Sorted, a signal crosses both layers in a step. In a pipeline every unit reads
    # the step before, so the outputs of the first step are those of silent units.
    np.testing.assert_allclose(sorted_.outputs, W23 @ (W34 @ X4), rtol=1e-5)
    np.testing.assert_allclose(piped.outputs, 0.0)
    np.testing.assert_allclose(piped.step(X4).outputs, W23 @ (W34 @ X4), rtol=1e-5)


def test_the_unit_capacity_of_a_network_is_its_configurations() -> None:
    def one_layer(**attributes: Any) -> type[px.Network[Any]]:
        return nets.network(nets.chain(nets.dense(W34)), (4,), **attributes)

    as_made = nets.Run(one_layer())
    with_room = nets.Run(one_layer(config=px.Config(unit_capacity=32)))

    assert as_made.static.num_units == 4 + 3
    assert with_room.static.num_units == 32


# --------------------------------------------------------------------------- #
# What is refused
# --------------------------------------------------------------------------- #
# (the keyword, a value it cannot have, what the message says)
BAD_VALUES: dict[str, tuple[str, Any, str]] = {
    "a_format_that_is_a_string": ("format", "dense", "px.Format"),
    "a_propagation_that_is_a_string": ("propagation", "pipeline", "px.Propagation"),
    "a_representation_optimization_that_is_a_number": (
        "representation_optimization",
        1,
        "True or False",
    ),
    "no_units": ("unit_capacity", 0, "at least 1"),
    "a_fractional_unit_capacity": ("unit_capacity", 2.5, "at least 1"),
    "a_seed_that_is_not_an_integer": ("seed", 0.5, "an integer"),
    "a_seed_that_is_a_flag": ("seed", True, "an integer"),
    "negative_headroom": ("capacity_headroom", -0.1, "at least 0"),
    "an_alignment_that_is_not_a_power_of_two": ("capacity_align", 1000, "power of two"),
    "one_level": ("max_levels", 1, "at least 2"),
    "no_depth": ("kahn_max_depth", 0, "at least 1"),
    "an_interval_of_no_steps": ("structural_interval", 0, "at least 1"),
    "a_sharding_that_is_a_number": ("sharding", 4, "px.ShardSpec"),
}


# A value of the wrong kind is refused by the configuration with a `BuildError`. Under
# the test suite's runtime type checking the annotation refuses it first.
WRONG_KIND = {"format", "propagation", "representation_optimization", "sharding"}


@pytest.mark.parametrize(
    ("keyword", "value", "message"), BAD_VALUES.values(), ids=BAD_VALUES.keys()
)
def test_a_value_a_configuration_cannot_have_is_refused_where_it_is_written(
    keyword: str, value: Any, message: str
) -> None:
    by_annotation = keyword in WRONG_KIND or isinstance(value, float)
    with pytest.raises((pxl.BuildError, TypeCheckError)) as refused:
        px.Config(**{keyword: value})

    if not (by_annotation and refused.type is TypeCheckError):
        assert refused.type is pxl.BuildError
        assert re.search(rf"px\.Config\({keyword}=.*{message}", str(refused.value))


MOVED = (
    "propagation",
    "seed",
    "unit_capacity",
    "capacity_headroom",
    "capacity_align",
    "max_levels",
    "kahn_max_depth",
    "structural_interval",
    "sharding",
)


@pytest.mark.parametrize("name", MOVED)
def test_a_value_written_on_the_network_itself_is_refused_naming_the_configuration(
    name: str,
) -> None:
    value = getattr(px.Config(), name)

    with pytest.raises(pxl.BuildError, match=rf"config = px\.Config\({name}="):
        nets.network(nets.chain(nets.dense(W34)), (4,), **{name: value})


def test_a_network_is_given_a_configuration_and_nothing_else_as_its_config() -> None:
    with pytest.raises(pxl.BuildError, match="a px.Config"):
        nets.network(nets.chain(nets.dense(W34)), (4,), config={"seed": 0})


# What a configuration may say that no network can be built with yet.
NOT_BUILT_YET = {
    "representation_optimization": px.Config(representation_optimization=True),
    "a_dense_default_format": px.Config(format=px.Format.DENSE),
}


@pytest.mark.parametrize("config", NOT_BUILT_YET.values(), ids=NOT_BUILT_YET.keys())
def test_what_no_network_can_do_yet_is_refused_when_the_network_is_built(
    config: px.Config,
) -> None:
    net = nets.network(nets.chain(nets.dense(W34)), (4,), config=config)

    with pytest.raises(pxl.BuildError, match="not built yet"):
        net.build(nets.KEY)


@pytest.mark.parametrize("format", [px.Format.AUTO, px.Format.COO, px.Format.CSR])
def test_a_default_format_of_rows_is_recorded_and_changes_nothing(
    format: px.Format,
) -> None:
    net = nets.network(
        nets.chain(nets.dense(W34)), (4,), config=px.Config(format=format)
    )

    np.testing.assert_allclose(nets.Run(net).step(X4).outputs, W34 @ X4, rtol=1e-5)
