"""Where a layer's growth stores and who it connects, read when a step is compiled.

Plan `plans/20261126T202354Z-layer-growth.md` (workspace root), L5, L8 and stage 2. A
layer given a growth rule has one run of slots and two populations, the units of its
two handles. A layer whose connections could not stay in one run is refused when the
network is materialized. These tests materialize the record themselves, so that a
layer `Network.build` would refuse for another reason can still be read.
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import pytest

import plastax as px
import plastax.layers as pxl
from plastax.layers import BuildError, CreateConnections, CreateUnits, Dense, Units
from plastax.layers._growth import check_growing_levels
from plastax.layers._scope import scopes
from plastax.state import Run, UnitRun

KEY = jax.random.key(0)


class WeightedSum:
    combine = px.monoid.sum_

    def map(self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any) -> Any:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]

    def apply(self, u: Any, i: Any, g: Any, acc: Any) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


class Regrow:
    proposer = "per_layer"
    proposals_per_proposer = 4
    on_overflow = "drop"

    def propose(self, u: Any, layer: Any, j: Any, g: Any, rng: Any) -> Any:
        return px.policies.Proposal(
            layer.random_source(rng), layer.random_destination(rng), rng.uniform()
        )

    def init(self, u: Any, src: Any, dst: Any, g: Any) -> px.ConnWrite:
        return px.ConnWrite.of((px.WEIGHT, 0.0))


def grow(rule: Any = None) -> px.policies.Grow[Any]:
    return px.policies.Grow(conn=Regrow() if rule is None else rule)


def network(topology: pxl.Module, **attributes: Any) -> type[px.Network[None]]:
    fields = {
        "topology": topology,
        "input_shape": (5,),
        "forward": WeightedSum(),
        "config": px.Config(capacity_align=64),
        **attributes,
    }
    return type("Net", (px.Network,), fields)


def materialized(net: type[px.Network[None]]) -> px.NetworkStatic:
    """The static configuration, from the record and not from `Network.build`."""
    record = pxl.trace(net.topology, {"x": net.input_shape})
    static, _ = pxl.materialize(record, net, KEY, globals_=None, capacity_align=64)
    return static


def chain(**layers: Dense) -> pxl.Module:
    class Chain(pxl.Module):
        def setup(self) -> None:
            for name, layer in layers.items():
                setattr(self, name, layer)

        def __call__(self, x: Units) -> Units:
            for name in layers:
                x = getattr(self, name)(x)
            return x

    return Chain()


def test_a_network_no_layer_of_which_grows_has_no_growth_scope() -> None:
    net = network(chain(first=Dense(4), head=Dense(2)))

    assert scopes(net, materialized(net)).grow_conn == ()


def test_each_growing_layer_has_its_run_and_its_two_ends() -> None:
    first, second = Regrow(), Regrow()
    net = network(
        chain(
            first=Dense(4, bias=False),
            middle=Dense(3, bias=False, grow=grow(first), capacity=20),
            head=Dense(2, bias=False, grow=grow(second)),
        )
    )
    static = materialized(net)
    assert static.layout is not None

    middle, head = scopes(net, static).grow_conn

    assert (middle.policy, head.policy) == (first, second)
    assert (middle.path, head.path) == (("middle", "weight"), ("head", "weight"))
    # Inputs are units 0 to 4, `first` makes 5 to 8, `middle` 9 to 11, `head` 12, 13.
    assert (middle.sources, middle.destinations) == (UnitRun(5, (4,)), UnitRun(9, (3,)))
    assert (head.sources, head.destinations) == (UnitRun(9, (3,)), UnitRun(12, (2,)))
    # Each layer's sources are on one level, so each has one run, in that bucket.
    assert static.layout.conn_runs[1] == (middle.runs[0],)
    assert static.layout.conn_runs[2] == (head.runs[0],)
    assert (middle.runs[0].bucket, head.runs[0].bucket) == (1, 2)
    assert middle.runs[0].stop - middle.runs[0].start == 20
    assert head.runs[0].stop - head.runs[0].start == 6


def test_one_rule_on_two_layers_is_two_scopes() -> None:
    rule = Regrow()
    net = network(
        chain(
            first=Dense(4, bias=False, grow=grow(rule)),
            head=Dense(2, bias=False, grow=grow(rule)),
        )
    )

    one, two = scopes(net, materialized(net)).grow_conn

    assert one.policy is two.policy
    assert one.runs[0] != two.runs[0] and one.sources != two.sources


def test_a_layer_with_growth_keeps_the_layout_and_the_other_scopes() -> None:
    plain = network(chain(first=Dense(4), head=Dense(2)))
    grown = network(chain(first=Dense(4), head=Dense(2, grow=grow())))

    with_growth = scopes(grown, materialized(grown))
    without = scopes(plain, materialized(plain))

    assert materialized(grown).layout == materialized(plain).layout
    assert with_growth.update_conn == without.update_conn
    assert with_growth.prune_conn == without.prune_conn
    # The bias of a `Dense` is never regrown, so the layer has one scope.
    assert [scope.path for scope in with_growth.grow_conn] == [("head", "weight")]


def test_ends_that_are_not_consecutive_are_kept_as_ids() -> None:
    class Topology(pxl.Module):
        def setup(self) -> None:
            self.hidden = CreateUnits()
            self.feed = CreateConnections()
            self.out = CreateUnits()
            self.join = CreateConnections(grow=Regrow())

        def __call__(self, x: Units) -> Units:
            hidden = self.hidden(shape=(5,))
            self.feed(x[:, None], hidden[None, :])
            out = self.out(shape=(2,))
            # Every other hidden unit: ids 5, 7 and 9.
            self.join(hidden[::2][:, None], out[None, :])
            return out

    net = network(Topology())

    (scope,) = scopes(net, materialized(net)).grow_conn

    assert scope.sources == (5, 7, 9)
    assert scope.destinations == UnitRun(10, (2,))
    assert scope.runs[0] == Run(1, scope.runs[0].start, scope.runs[0].start + 6)


# --------------------------------------------------------------------------- #
# Levels: sources on one level, every destination deeper
# --------------------------------------------------------------------------- #


def split(grows: Any, propagation: px.Propagation | None = None) -> Any:
    """`head` reads four hidden units, two fed by the input and two by nothing."""

    class Topology(pxl.Module):
        def setup(self) -> None:
            self.hidden = CreateUnits()
            self.feed = CreateConnections()
            self.out = CreateUnits()
            self.head = CreateConnections(grow=grows)

        def __call__(self, x: Units) -> Units:
            hidden = self.hidden(shape=(4,))
            self.feed(x[:, None], hidden[None, :2])
            out = self.out(shape=(2,))
            self.head(hidden[:, None], out[None, :])
            return out

    extra = (
        {}
        if propagation is None
        else {"config": px.Config(capacity_align=64, propagation=propagation)}
    )
    return network(Topology(), **extra)


def test_a_growing_layer_with_sources_on_two_levels_is_refused() -> None:
    with pytest.raises(BuildError) as refused:
        materialized(split(Regrow()))
    message = str(refused.value)

    assert "head grows connections (Regrow)" in message
    assert "its sources are on 2 levels (0, 1)" in message
    assert "Give each level's sources a layer of its own" in message


def test_the_same_layer_without_growth_is_built() -> None:
    assert materialized(split(px.policies.INHERIT)).layout is not None


def test_levels_are_not_asked_of_a_pipeline_network() -> None:
    net = split(Regrow(), px.Propagation.PIPELINE)

    (scope,) = scopes(net, materialized(net)).grow_conn

    assert scope.runs[0].bucket == 0 and scope.sources == UnitRun(5, (4,))


def test_a_destination_that_is_not_deeper_is_refused() -> None:
    # Every layer that can be written connects each of its destinations, which puts
    # them all deeper than its sources. A layer that starts sparse will not, so the
    # check is given the levels such a layer would have: one destination on level 0.
    net = network(chain(first=Dense(4, bias=False), head=Dense(2, grow=grow())))
    record = pxl.trace(net.topology, {"x": net.input_shape})
    levels = np.array([0] * 5 + [1] * 4 + [2, 0])

    with pytest.raises(BuildError) as refused:
        check_growing_levels(record, levels)
    message = str(refused.value)

    assert "head.weight grows connections (Regrow)" in message
    assert "1 of its destinations are not on a deeper level than its sources" in message
    assert "unit 10 is on level 0 and the sources are on level 1" in message
    check_growing_levels(record, np.array([0] * 5 + [1] * 4 + [2, 2]))
