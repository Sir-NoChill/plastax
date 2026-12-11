"""plastax: declarative plastic-network traits for JAX."""

from plastax import (
    activations,
    init,
    inspect,
    layers,
    monoid,
    optim,
    policies,
    rng,
    topology,
)
from plastax._globals import Globals, PerformanceWarning, globals  # noqa: A004 - the name users write
from plastax._types import (
    ACTIVATION,
    DEAD,
    FROM_ID,
    LEVEL,
    PRUNED,
    TO_ID,
    WEIGHT,
    Capacity,
    Config,
    ConnField,
    ConnIdx,
    Format,
    Hint,
    Phases,
    Propagation,
    ProposalIdx,
    ShardSpec,
    UnitField,
    UnitIdx,
)
from plastax.builder import NetworkBuilder
from plastax.distributed import distribute_state, scheme_a_mesh
from plastax.driver import Driver, RunResult
from plastax.network import Network
from plastax.phases import StepInputs
from plastax.phases._candidates import (
    ShortlistCoverage,
    recommended_shortlist,
    shortlist_coverage,
)
from plastax.policies import policy
from plastax.state import NetworkState, NetworkStatic, make_empty_state
from plastax.step import StepResult, make_step
from plastax.views import ConnView, ConnWrite, LayerView, UnitView, UnitWrite

__all__ = [
    "ACTIVATION",
    "Capacity",
    "ConnField",
    "Globals",
    "ConnIdx",
    "ConnView",
    "ConnWrite",
    "DEAD",
    "Driver",
    "FROM_ID",
    "Format",
    "Config",
    "Hint",
    "LEVEL",
    "LayerView",
    "Network",
    "NetworkBuilder",
    "NetworkState",
    "PerformanceWarning",
    "NetworkStatic",
    "Phases",
    "Propagation",
    "PRUNED",
    "ShardSpec",
    "ShortlistCoverage",
    "RunResult",
    "StepInputs",
    "StepResult",
    "TO_ID",
    "UnitField",
    "ProposalIdx",
    "UnitIdx",
    "UnitView",
    "UnitWrite",
    "WEIGHT",
    "distribute_state",
    "globals",
    "activations",
    "init",
    "inspect",
    "layers",
    "make_empty_state",
    "make_step",
    "monoid",
    "optim",
    "policies",
    "policy",
    "rng",
    "recommended_shortlist",
    "scheme_a_mesh",
    "shortlist_coverage",
    "topology",
]
