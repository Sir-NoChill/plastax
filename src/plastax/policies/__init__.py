"""The policy traits, the shipped policies, and the policy sets.

A policy is written for one element: `_conn` holds those written for a
connection, `_unit` those written for a unit. A network declares a phase as a
pair of the two (`_pairs`). `_pool` holds the two that max pooling ships. The
rest are network-wide: the loss, the globals, and the reduction of a batched
step.
"""

from __future__ import annotations

from plastax.policies._batch import (
    BatchReductionPolicy,
    FieldReductions,
    MeanFloatFirstRest,
    Reduction,
    batch_written_reduction,
)
from plastax.policies._conn import (
    BackwardConnPolicy,
    ForwardConnPolicy,
    Proposal,
    ProposeAddConnPolicy,
    PruneConnPolicy,
    ScoreAddConnPolicy,
    UpdateConnPolicy,
    WeightProposal,
    predicate_add_conn,
)
from plastax.policies._globals import ResetGlobalPolicy
from plastax.policies._loss import LossPolicy, SoftmaxCrossEntropyLossPolicy
from plastax.policies._pairs import (
    INHERIT,
    Backward,
    Forward,
    Grow,
    Inherit,
    Prune,
    Update,
)
from plastax.policies._policy import policy
from plastax.policies._pool import MaxPoolBackward, MaxReduce
from plastax.policies._shipped import (
    GRAD,
    SEED,
    ActivationBackward,
    PassThroughBackward,
    SquaredErrorLossPolicy,
    SumThenActivate,
    WeightedSum,
    WeightedSumBackward,
)
from plastax.policies._unit import (
    AddUnitPolicy,
    BackwardUnitPolicy,
    ForwardUnitPolicy,
    PruneUnitPolicy,
    UpdateUnitPolicy,
)

__all__ = [
    "Backward",
    "Forward",
    "Grow",
    "GRAD",
    "INHERIT",
    "SEED",
    "Inherit",
    "Prune",
    "Update",
    "ActivationBackward",
    "AddUnitPolicy",
    "BackwardConnPolicy",
    "BackwardUnitPolicy",
    "BatchReductionPolicy",
    "FieldReductions",
    "ForwardConnPolicy",
    "ForwardUnitPolicy",
    "LossPolicy",
    "MaxPoolBackward",
    "MaxReduce",
    "MeanFloatFirstRest",
    "PassThroughBackward",
    "Proposal",
    "ProposeAddConnPolicy",
    "PruneConnPolicy",
    "PruneUnitPolicy",
    "Reduction",
    "ResetGlobalPolicy",
    "ScoreAddConnPolicy",
    "SoftmaxCrossEntropyLossPolicy",
    "SquaredErrorLossPolicy",
    "SumThenActivate",
    "UpdateConnPolicy",
    "UpdateUnitPolicy",
    "WeightedSum",
    "WeightedSumBackward",
    "batch_written_reduction",
    "policy",
    "WeightProposal",
    "predicate_add_conn",
]
