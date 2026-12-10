"""Domain: units removed while a network runs.

A unit is removed by the `unit` half of `prune`. The rule every test here comes back
to is that a unit and its connections go together: a removed unit takes its
connections with it.

Removing the units of a layer is built, and is read on three `Dense` layers. Creating
units, and imprinting as the use of both, is not built: its specification is in
`tests/audit/not_built/test_units.py`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import plastax as px
from plastax.layers import BuildError

from . import nets, toy
from .policies import Every, Never


# --------------------------------------------------------------------------- #
# Removing the units of a layer (built)
# --------------------------------------------------------------------------- #
def three_layers(of_the_network: Any = None, **network: Any) -> type[px.Network[Any]]:
    """5 inputs -> first (4) -> middle (3) -> head (2), every layer with a bias.

    The middle layer's units are pruned by `Every`. `of_the_network` is the unit
    pruning the network declares for the layers that say nothing, or None.
    """
    topology = toy.three_layers(
        middle={"prune": px.policies.Prune(unit=Every())}, bias=True, drawn=True
    )
    if of_the_network is not None:
        network["prune"] = px.policies.Prune(unit=of_the_network)
    return nets.network(topology, (toy.N_IN,), **network)


@pytest.mark.parametrize(
    "of_the_network",
    [None, Never()],
    ids=["alone", "beside_a_rule_of_the_networks"],
)
def test_unit_pruning_given_to_one_layer_removes_that_layers_units_alone(
    of_the_network: Any,
) -> None:
    net = three_layers(of_the_network, config=px.Config(unit_capacity=32))
    static, state = net.build(nets.KEY)

    state = px.make_step(net, static)(
        state, px.StepInputs(inputs=toy.X, targets=None)
    ).state

    def pruned(layer: Any) -> np.ndarray:
        return px.inspect.unit_field(net, (static, state), px.PRUNED, layer)

    def weights(layer: Any) -> int:
        return px.inspect.connections(net, (static, state), layer.weight).src.size

    # `Every` selects whatever it is asked about, and only the middle's units went.
    top = net.topology
    assert pruned(top.middle).all()
    assert not pruned(top.first).any()
    assert not pruned(top.head).any()
    # The connections at a removed unit go with it, in the layers before and after.
    assert weights(top.middle) == 0
    assert weights(top.head) == 0
    assert weights(top.first) == 4 * toy.N_IN


# --------------------------------------------------------------------------- #
# What is refused, and what the user is told
# --------------------------------------------------------------------------- #
REFUSED: list[tuple[str, Callable[[], Any], type[Exception], str]] = [
    (
        "unit_pruning_on_a_layer_with_no_unit_capacity",
        lambda: three_layers().build(nets.KEY),
        BuildError,
        r"(?s)middle\.units.*unit_capacity",
    ),
]


@pytest.mark.parametrize(
    ("declare", "error", "message"),
    [pytest.param(*row[1:], id=row[0]) for row in REFUSED],
)
def test_a_declaration_that_cannot_be_built_is_refused_with_its_reason(
    declare: Callable[[], Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        declare()
