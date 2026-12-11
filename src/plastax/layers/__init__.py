"""Declaring a network's initial structure: modules, layers and handles.

Under construction: see `plans/20261116T132654Z-layers-module.md` at the workspace
root. So far: handles, modules, tracing a module to a record, the two primitives
`CreateUnits` and `CreateConnections`, `Dense`, a helper written with them, and
`materialize`, which turns a record into a state that today's engine can step.
Weights are drawn by the initializers of `plastax.init`. A layer may be given
policies of its own; `resolve` works out each block's against the network's.
"""

from plastax.layers._add import Add, Skip
from plastax.layers._check import Fault, check
from plastax.layers._conv import Conv
from plastax.layers._dense import Dense
from plastax.layers._draw import draw
from plastax.layers._materialize import materialize
from plastax.layers._module import BuildError, Module
from plastax.layers._policies import ConnPolicies, UnitPolicies
from plastax.layers._pool import MaxPool
from plastax.layers._primitives import CreateConnections, CreateUnits, Pool
from plastax.layers._record import ConnBlock, Native, Record, UnitBlock, trace
from plastax.layers._resolve import Override, PolicyTable, resolve
from plastax.layers._units import ShapeError, Units
from plastax.layers._wiring import pairs, sparse

__all__ = [
    "Add",
    "BuildError",
    "ConnBlock",
    "ConnPolicies",
    "CreateConnections",
    "Pool",
    "CreateUnits",
    "Conv",
    "Dense",
    "Fault",
    "MaxPool",
    "Module",
    "Native",
    "Override",
    "PolicyTable",
    "Record",
    "ShapeError",
    "Skip",
    "UnitBlock",
    "UnitPolicies",
    "Units",
    "check",
    "draw",
    "materialize",
    "pairs",
    "resolve",
    "sparse",
    "trace",
]
