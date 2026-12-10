"""Domain: a weight used by several connections. What is not built.

The specification of the part of this domain that is not built yet: untying, by which
one use of a shared weight becomes a private weight with the value it had, and stays
one. It waits for `px.policies.UntieConnPolicy` and for a place to declare it, written
here as a network attribute, `untie`.

The layer under test is the `fc` of `tests/audit/test_shared_weights.py`:
`Dense(D_OUT, shared=True)` on a (POSITIONS, D_IN) input, read as (positions, features,
sources), through its connections.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import plastax as px

from .. import nets, policies
from ..nets import KEY
from ..test_shared_weights import LOUD, X, updated, uses


# --------------------------------------------------------------------------- #
# Untying
# --------------------------------------------------------------------------- #
@pytest.mark.open_question(
    "The untie trait is not designed: its name, its place in the step and its place in "
    "the phases are guesses (it was a keyword of a connection set; with the sets "
    "removed it is written here as a network attribute, `untie`). Untying is one-way."
)
@pytest.mark.not_built("px.policies.UntieConnPolicy")
def test_an_untied_use_becomes_a_private_weight_and_stays_one() -> None:
    class UntieFromLoudSource(px.policies.UntieConnPolicy):
        def predicate(self, u: Any, c: Any, cid: Any, g: Any) -> Any:
            return u[px.ACTIVATION, c[px.FROM_ID, cid]] > 100.0

    net = updated(policies.Accumulate(), untie=UntieFromLoudSource())
    static, state = net.build(KEY)
    step = px.make_step(net, static)
    # After the first step nothing is loud any more: nothing further is untied.
    for x in (LOUD, X, X):
        state = step(state, nets.inputs(x)).state

    live, weight = uses(net, (static, state))
    # Untying copied the value, so no connection was lost.
    assert live.all()
    # Positions 1 and 2 still share every weight.
    np.testing.assert_allclose(weight[1], weight[2], rtol=1e-5)
    # Position 0's uses of input 0 are private now: they only see their own source, so
    # they have moved apart from the shared weight and stay apart.
    assert not np.allclose(weight[0][:, 0], weight[1][:, 0])
    # Its other uses are still shared.
    np.testing.assert_allclose(weight[0][:, 1:], weight[1][:, 1:], rtol=1e-5)
