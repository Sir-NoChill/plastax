"""Domain: formats and hints. What is not built.

The specification of the network's default format and of reading a layer's format
back: a network given `config=px.Config(format=...)` stores its layers in that
format unless a layer's hint names another, and `px.inspect.format` reads the
format a layer is stored in. Every test here waits for `px.Config` and
`px.policies.SumThenActivate`, and those that read a format back for
`px.inspect.format` too.

What is built of formats and hints is in `tests/audit/test_formats.py`. Matrices
are destinations by sources.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import plastax as px

from .. import nets, support
from ..nets import T2, W23, W34, X4


# --------------------------------------------------------------------------- #
# The network's default format, and reading a layer's format back
# --------------------------------------------------------------------------- #
def two_layers(fmt: str) -> tuple[support.Runner, Any, Any]:
    """x -> fc1 -> fc2, both hinted `fmt`, trained by SGD at 0.1: runner, fc1, fc2."""
    hint = px.Hint(format=getattr(px.Format, fmt))
    fc1, fc2 = nets.dense(W34, hint=hint), nets.dense(W23, hint=hint)
    net = support.network(
        support.topology(lambda m, x: m.fc2(m.fc1(x)), fc1=fc1, fc2=fc2),
        input_shape=(4,),
        config=px.Config(
            propagation=px.Propagation.TOPOLOGICAL,
            representation_optimization=False,
            seed=0,
        ),
    )
    return support.Runner(net), fc1, fc2


@pytest.mark.not_built("px.Config, px.policies.SumThenActivate")
@pytest.mark.parametrize("fmt", ["AUTO", "COO", "CSR", "DENSE"])
def test_every_format_gives_the_same_forward_pass_and_training_step(fmt: str) -> None:
    r, fc1, fc2 = two_layers(fmt)
    result = r.step(X4, T2)

    seed = W23 @ W34 @ X4 - T2
    support.close(result.outputs, W23 @ W34 @ X4)
    support.close(r.weights(fc2), W23 - 0.1 * np.outer(seed, W34 @ X4))
    support.close(r.weights(fc1), W34 - 0.1 * np.outer(W23.T @ seed, X4))


@pytest.mark.not_built("px.Config, px.policies.SumThenActivate, px.inspect.format")
@pytest.mark.parametrize("fmt", ["COO", "CSR", "DENSE"])
def test_a_layer_is_stored_in_the_format_its_hint_names(fmt: str) -> None:
    # With representation optimization off, the framework does not change a format.
    r, fc1, _ = two_layers(fmt)
    r.step(X4, T2)

    assert px.inspect.format(r.net, r.state, fc1) is getattr(px.Format, fmt)


@pytest.mark.not_built("px.Config, px.policies.SumThenActivate, px.inspect.format")
def test_a_layers_hint_overrides_the_networks_format() -> None:
    fc = nets.dense(W34, hint=px.Hint(format=px.Format.CSR))
    net = support.network(
        support.topology(lambda m, x: m.fc(x), fc=fc),
        input_shape=(4,),
        config=px.Config(
            format=px.Format.COO, propagation=px.Propagation.TOPOLOGICAL, seed=0
        ),
    )
    r = support.Runner(net)

    assert px.inspect.format(r.net, r.state, fc) is px.Format.CSR
