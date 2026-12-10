"""Domain: whole networks, as a user would write them. What is not built.

The DeepR rule on a small MLP, as the sketch writes it
(`docs/design/sketches/deepr_multimnist.py`). These tests are the specification:
they wait for `px.Config`, `px.activations`, `px.Proposer`, `px.Overflow`,
`px.ProposalIdx`, `px.policies.GRAD`, `px.policies.SumThenActivate`, policy fields
and `self.rng`. Nothing they need is named outside a function, so this file always
imports. The networks that are built are in `tests/audit/test_networks.py`.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plastax as px

from .. import support
from ..nets import T2, W23, W34, X4
from ..test_networks import f32

# --------------------------------------------------------------------------- #
# DeepR on an MLP (not built)
#
# Every weight takes a gradient step, an L1 pull toward zero and a little noise:
#
#     w <- w - lr * (dL/dw + l1 * sign(w)) + sqrt(2 * lr * T) * noise
#
# In the rewired layer a connection whose weight changes sign is removed and the
# layer is refilled at random with connections that start at zero. The other layer
# takes the same update and keeps its structure.
# --------------------------------------------------------------------------- #
DEEPR = pytest.mark.not_built(
    "px.Config, px.activations, px.Proposer, px.Overflow, px.ProposalIdx, "
    "px.policies.GRAD, px.policies.SumThenActivate, policy fields, self.rng"
)


@dataclasses.dataclass(frozen=True)
class Params:
    lr: float = 1e-3
    l1: float = 1e-2
    temperature: float = 0.0


def deepr(*, regrow: bool) -> SimpleNamespace:
    """The sketch's rule: `network` attributes, the `rewired` layer's keywords, and
    `globals_of(hp)`.

    Every connection takes the network's DeepR update. The rewired layer adds
    pruning on a sign change and, with `regrow`, growth; a layer given nothing has
    neither.
    """
    p = px.policies

    @px.globals
    class Globals:
        hp: Params

    @px.policy
    class DeepRUpdate(p.UpdateConnPolicy[Any, Globals]):
        combine = px.monoid.sum_
        crossed: px.ConnField[np.bool_] = False

        def contribution(
            self, u: Any, dst: Any, src: Any, c: Any, cid: Any, g: Any
        ) -> Any:
            return u[p.GRAD, dst] * u[px.ACTIVATION, src]

        def step(self, c: Any, cid: Any, g: Any, total: Any) -> Any:
            hp = g.hp
            w = c[px.WEIGHT, cid]
            noise = jnp.sqrt(2.0 * hp.lr * hp.temperature) * self.rng(g, cid).normal()
            w_new = w - hp.lr * (total + hp.l1 * jnp.sign(w)) + noise
            return px.ConnWrite.of((px.WEIGHT, w_new), (self.crossed, w * w_new < 0.0))

    @px.policy
    class SignCrossPrune(p.PruneConnPolicy[Globals]):
        crossed: px.ConnField[np.bool_]

        def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
            return c[self.crossed, cid]

    @px.policy
    class RandomRegrow(p.ProposeAddConnPolicy[Globals]):
        proposer = px.Proposer.PER_LAYER
        proposals_per_proposer = 256
        dedupe_live = True
        dedupe_step = True
        on_overflow = px.Overflow.DROP

        def propose(self, u: Any, layer: Any, j: Any, g: Any) -> Any:
            rng = self.rng(g, j)
            return px.Proposal(
                src=layer.random_source(rng),
                dst=layer.random_destination(rng),
                score=rng.uniform(),
            )

        def init(self, u: Any, src: Any, dst: Any, g: Any) -> Any:
            return px.ConnWrite.of((px.WEIGHT, 0.0))

    update = DeepRUpdate()
    rewired: dict[str, Any] = {
        "prune": p.Prune(conn=SignCrossPrune(crossed=update.crossed))
    }
    if regrow:
        rewired["grow"] = p.Grow(conn=RandomRegrow())
    return SimpleNamespace(
        network={"optimizer": None, "update": p.Update(conn=update)},
        rewired=rewired,
        globals_of=lambda hp: Globals(hp=hp),
    )


def two_layers(
    hp: Params, w1: np.ndarray = W34, seed: int = 0
) -> tuple[support.Runner, dict[str, Any]]:
    """x -> hidden (tanh, rewired without regrowth) -> out (fixed structure)."""
    tanh = px.activations.tanh
    rule = deepr(regrow=False)
    hidden = px.layers.Dense(3, bias=False, init=px.init.array(w1), **rule.rewired)
    out = px.layers.Dense(2, bias=False, init=px.init.array(W23))
    model = support.topology(
        lambda m, x: m.out(tanh(m.hidden(x))), hidden=hidden, out=out
    )
    net = support.network(
        model,
        input_shape=(4,),
        config=px.Config(propagation=px.Propagation.TOPOLOGICAL, seed=seed),
        **rule.network,
    )
    runner = support.Runner(net, globals=rule.globals_of(hp))
    return runner, {"hidden": hidden, "out": out}


def one_noiseless_step(hp: Params, w1: np.ndarray = W34) -> dict[str, np.ndarray]:
    """Both layers after one noiseless step, before any pruning."""

    def loss(params: tuple[jax.Array, jax.Array]) -> jax.Array:
        a, b = params
        return 0.5 * jnp.sum((b @ jnp.tanh(a @ X4) - T2) ** 2)

    g1, g2 = jax.grad(loss)((jnp.asarray(w1), jnp.asarray(W23)))
    return {
        "hidden": w1 - hp.lr * (np.asarray(g1) + hp.l1 * np.sign(w1)),
        "out": W23 - hp.lr * (np.asarray(g2) + hp.l1 * np.sign(W23)),
    }


@DEEPR
def test_the_noiseless_update_is_a_gradient_step_with_an_l1_pull() -> None:
    hp = Params(lr=1e-3, l1=1e-2, temperature=0.0)
    r, layers = two_layers(hp)

    r.step(X4, T2)

    new = one_noiseless_step(hp)
    assert not (new["hidden"] * W34 < 0).any()  # nothing crosses zero at this step size
    support.close(r.weights(layers["hidden"]), new["hidden"])
    support.close(r.weights(layers["out"]), new["out"])


@DEEPR
def test_the_noise_has_the_scale_the_temperature_sets() -> None:
    # With zero input the gradient is zero, so a weight moves by the noise alone.
    hp = Params(lr=0.5, l1=0.0, temperature=1e-4)
    fan_in, units = 32, 64
    rule = deepr(regrow=False)
    fc = px.layers.Dense(units, bias=False, init=px.init.constant(1.0), **rule.rewired)
    model = support.topology(lambda m, x: m.fc(x), fc=fc)
    net = support.network(model, input_shape=(fan_in,), **rule.network)
    r = support.Runner(net, globals=rule.globals_of(hp))

    r.step(np.zeros(fan_in, f32), np.zeros(units, f32))

    moved = r.conn_field(fc, px.WEIGHT) - 1.0
    scale = np.sqrt(2.0 * hp.lr * hp.temperature)  # 0.01
    assert len(moved) == units * fan_in  # nothing came near zero
    assert abs(moved.mean()) < 0.1 * scale
    support.close(moved.std(), scale, rtol=0.1)


@DEEPR
def test_the_noise_replays_for_the_same_seed() -> None:
    hp = Params(lr=0.5, l1=0.0, temperature=1e-4)

    def weights(seed: int) -> np.ndarray:
        r, layers = two_layers(hp, w1=np.abs(W34) + 1.0, seed=seed)
        r.step(X4, T2)
        return r.weights(layers["hidden"])

    np.testing.assert_array_equal(weights(1), weights(1))
    assert not np.array_equal(weights(1), weights(2))


@DEEPR
@pytest.mark.parametrize(
    ("lr", "layer", "rewired"),
    [
        pytest.param(1.0, "hidden", True, id="the_rewired_layer_removes_it"),
        pytest.param(3.0, "out", False, id="a_layer_with_no_prune_policy_keeps_it"),
    ],
)
def test_a_connection_whose_weight_changes_sign_is_removed_where_the_layer_prunes(
    lr: float, layer: str, rewired: bool
) -> None:
    hp = Params(lr=lr, l1=0.0, temperature=0.0)
    r, layers = two_layers(hp)

    r.step(X4, T2)

    new = one_noiseless_step(hp)[layer]
    crossed = {"hidden": W34, "out": W23}[layer] * new < 0
    assert crossed.any()  # the case is not vacuous
    removed = crossed if rewired else np.zeros_like(crossed)
    assert len(r.pairs(layers[layer])) == int((~removed).sum())
    support.close(r.weights(layers[layer]), np.where(removed, 0.0, new), rtol=1e-4)


@DEEPR
def test_a_weight_starting_at_zero_may_take_either_sign() -> None:
    # A regrown connection starts at exactly zero; its first move is not a crossing.
    hp = Params(lr=0.05, l1=0.0, temperature=0.0)
    zeros = np.zeros_like(W34)
    r, layers = two_layers(hp, w1=zeros)

    r.step(X4, T2)

    new = one_noiseless_step(hp, zeros)["hidden"]
    assert (new > 0).any() and (new < 0).any()
    assert len(r.pairs(layers["hidden"])) == zeros.size
    support.close(r.weights(layers["hidden"]), new, rtol=1e-4)


@DEEPR
def test_the_rewired_layer_keeps_its_connection_count_while_it_rewires() -> None:
    n_in, n_hidden, fan_in = 16, 8, 4
    hp = Params(lr=0.05, l1=0.01, temperature=1e-4)
    rule = deepr(regrow=True)
    hidden = px.layers.Dense(
        n_hidden,
        where=px.layers.sparse(fan_in=fan_in),
        capacity=px.Capacity.INITIAL,
        bias=False,
        init=px.init.lecun_uniform(),
        hint=px.Hint(format=px.Format.COO),
        **rule.rewired,
    )
    out = px.layers.Dense(2, bias=False)
    model = support.topology(
        lambda m, x: m.out(px.activations.tanh(m.hidden(x))), hidden=hidden, out=out
    )
    net = support.network(model, input_shape=(n_in,), **rule.network)
    r = support.Runner(net, globals=rule.globals_of(hp))
    initial = set(r.pairs(hidden))
    assert len(initial) == n_hidden * fan_in

    rng = np.random.default_rng(0)
    for _ in range(50):
        r.step(rng.normal(size=n_in).astype(f32), rng.normal(size=2).astype(f32))
        pairs = r.pairs(hidden)
        assert len(pairs) == n_hidden * fan_in
        assert len(set(pairs)) == len(pairs)  # no pair is connected twice

    assert set(r.pairs(hidden)) != initial  # it did rewire
    assert len(r.pairs(out)) == n_hidden * 2
