"""What is specific to dense blocks, among the phases.

`_passes` holds their update and the passes of a network with no connection
rows, on unit columns held by their runs. `_structure` holds what changes a
block's structure: its pruning, by a mask of its weights. Nothing is exported
from here: the modules are private, as those beside this package are.
"""
