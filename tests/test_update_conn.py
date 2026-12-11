"""The UpdateConn phase alone: what each weight is written, and at which slots.

One contribution per live connection, bound `(dst, src)` as the forward pass
binds them, combined per weight and written by one `step`. Dead slots are never
written; every bucket is updated, whatever its level; the phase is wired into
`make_step`. Pruning alongside the update is covered in test_update_prune.py.
(Before the update-trait split, the phase was two passes, `incoming` then
`outgoing`, and this file tested their order; that order is gone with
`outgoing`.)
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np

import plastax as px
from plastax.phases._phases import build_update_conn_phase

_MARK = -123.5


class _TrivialForward(px.policies.ForwardConnPolicy, px.policies.ForwardUnitPolicy):
    """Required trait slot (Network.forward_pass is mandatory), not
    exercised by these tests, which only assert on WEIGHT."""

    combine = px.monoid.sum_

    def map(
        self,
        u: px.UnitView,
        dst: px.UnitIdx,
        src: px.UnitIdx,
        c: px.ConnView,
        cid: px.ConnIdx,
        g: None,
    ) -> jnp.ndarray:
        return c[px.WEIGHT, cid] * u[px.ACTIVATION, src]

    def apply(
        self, u: px.UnitView, i: px.UnitIdx, g: None, acc: jnp.ndarray
    ) -> px.UnitWrite:
        return px.UnitWrite.of((px.ACTIVATION, acc))


class _MarkUpdateConn(px.policies.UpdateConnPolicy):
    """Writes a fixed marker to every weight, whatever its value was."""

    def contribution(
        self,
        u: px.UnitView,
        dst: px.UnitIdx,
        src: px.UnitIdx,
        c: px.ConnView,
        cid: px.ConnIdx,
        g: None,
    ) -> jax.Array:
        del u, dst, src, c, cid, g
        return jnp.float32(_MARK)

    def step(
        self, c: px.ConnView, cid: px.ConnIdx, g: None, total: jax.Array
    ) -> px.ConnWrite:
        del c, cid, g
        return px.ConnWrite.of((px.WEIGHT, total))


class _MarkNet(px.Network[None]):
    forward = _TrivialForward()
    update = px.policies.Update(conn=_MarkUpdateConn())
    config = px.Config(propagation=px.Propagation.PIPELINE)


_DUMMY_INPUTS = px.StepInputs(inputs=jnp.zeros((0,), dtype=jnp.float32), targets=None)


def test_dead_conns_are_never_updated() -> None:
    """Dead slots (headroom beyond the 1 live edge, capacity_policy's
    min_bucket=64 default) keep the field default weight (0.0): a dead
    row's computed write is discarded, not merged."""
    builder = px.NetworkBuilder(_MarkNet, None)
    builder.add_unit()
    builder.add_unit()
    builder.add_unit()
    builder.add_conn(0, 2, weight=1.0)
    static, state = builder.finalize()
    assert static.level_capacities[0] > 1  # real headroom beyond the 1 live edge

    phase = build_update_conn_phase(_MarkNet, static)
    new_state, _ = phase(state, _DUMMY_INPUTS)

    dead = np.asarray(new_state.conns[0][px.DEAD.name])
    weights = np.asarray(new_state.conns[0][px.WEIGHT.name])
    assert bool(dead[1:].all())  # exactly 1 conn was added; it sorts to slot 0
    np.testing.assert_allclose(weights[0], _MARK)
    np.testing.assert_array_equal(weights[1:], np.zeros_like(weights[1:]))


def test_every_bucket_is_updated_in_topological_mode() -> None:
    """The update has no level structure of its own, unlike the forward and
    backward level walks, so every bucket is updated, not just bucket 0.
    3-level net: 0,1 (L0) -> 2 (L1) -> 3 (L2) -> 4 (L3); the marker lands in
    every one of the 3 buckets."""

    class _TopoMarkNet(px.Network[None]):
        forward = _TrivialForward()
        update = px.policies.Update(conn=_MarkUpdateConn())
        config = px.Config(propagation=px.Propagation.TOPOLOGICAL)

    builder = px.NetworkBuilder(_TopoMarkNet, None)
    for _ in range(5):
        builder.add_unit()
    builder.mark_input(0)
    builder.mark_input(1)
    builder.mark_output(4)
    builder.add_conn(0, 2, weight=1.0)
    builder.add_conn(1, 2, weight=2.0)
    builder.add_conn(2, 3, weight=3.0)
    builder.add_conn(3, 4, weight=4.0)
    static, state = builder.finalize()
    assert len(static.level_capacities) == 3

    phase = build_update_conn_phase(_TopoMarkNet, static)
    new_state, _ = phase(state, _DUMMY_INPUTS)

    for bucket in new_state.conns:
        dead = np.asarray(bucket[px.DEAD.name])
        live_weights = np.asarray(bucket[px.WEIGHT.name])[~dead]
        assert live_weights.size > 0
        np.testing.assert_allclose(live_weights, _MARK, rtol=1e-6, atol=1e-6)


def test_update_conn_is_wired_into_build_phases_via_make_step() -> None:
    """End to end through make_step, not a phase function called alone: the
    update is in the compiled step, and every donated buffer is used."""
    builder = px.NetworkBuilder(_MarkNet, None)
    builder.add_unit()
    builder.add_unit()
    builder.add_unit()
    builder.add_conn(0, 2, weight=1.0)
    builder.add_conn(1, 2, weight=-5.0)
    static, state = builder.finalize()

    step = px.make_step(_MarkNet, static)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message=".*Some donated buffers were not usable.*"
        )
        result = step(state, _DUMMY_INPUTS)

    weights = np.asarray(result.state.conns[0][px.WEIGHT.name])
    dead = np.asarray(result.state.conns[0][px.DEAD.name])
    np.testing.assert_allclose(weights[~dead], _MARK, rtol=1e-6, atol=1e-6)


# --- the (dst, src) endpoint binding


class _EndpointProbe(px.policies.UpdateConnPolicy):
    """weight <- activation[dst] - activation[src]; asymmetric, so a dst/src
    argument swap changes both the sign and magnitude, catching a wrong
    wire-up."""

    def contribution(
        self,
        u: px.UnitView,
        dst: px.UnitIdx,
        src: px.UnitIdx,
        c: px.ConnView,
        cid: px.ConnIdx,
        g: None,
    ) -> jax.Array:
        del c, cid, g
        return u[px.ACTIVATION, dst] - u[px.ACTIVATION, src]

    def step(
        self, c: px.ConnView, cid: px.ConnIdx, g: None, total: jax.Array
    ) -> px.ConnWrite:
        del c, cid, g
        return px.ConnWrite.of((px.WEIGHT, total))


class _EndpointNet(px.Network[None]):
    forward = _TrivialForward()
    update = px.policies.Update(conn=_EndpointProbe())
    config = px.Config(propagation=px.Propagation.PIPELINE)


def test_contribution_binds_dst_then_src() -> None:
    """contribution(u, dst, src, ...), the order of the forward pass's map."""
    builder = px.NetworkBuilder(_EndpointNet, None)
    builder.add_unit(activation=10.0)  # 0: src
    builder.add_unit(activation=20.0)  # 1: src
    builder.add_unit(activation=100.0)  # 2: dst
    builder.add_conn(0, 2, weight=0.0)
    builder.add_conn(1, 2, weight=0.0)
    static, state = builder.finalize()
    phase = build_update_conn_phase(_EndpointNet, static)
    new_state, _ = phase(state, _DUMMY_INPUTS)

    weights = np.asarray(new_state.conns[0][px.WEIGHT.name])
    dead = np.asarray(new_state.conns[0][px.DEAD.name])
    live = np.sort(weights[~dead])
    # edge 0->2: dst(100) - src(10) = 90; edge 1->2: dst(100) - src(20) = 80.
    np.testing.assert_allclose(live, np.sort([90.0, 80.0]), rtol=1e-6, atol=1e-6)
