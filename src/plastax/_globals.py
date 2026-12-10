"""`@px.globals` and `px.Globals`: a network's global state.

Global state is what every policy is handed as `g`. A class made with
`@px.globals` holds the user's values, such as hyperparameters, and two values
the framework keeps: `g.step`, the number of steps completed, and `g.seed`, the
network's seed.

    @dataclasses.dataclass(frozen=True)
    class Params:
        lr: float = 0.1

    @px.globals
    class Globals:
        hp: Params

    state = Net.build(key, globals=Globals(hp=Params(lr=0.01)))

The user's values are arrays in the compiled step, so changing one does not
compile the step again. `seed` is a Python int and is fixed.
"""

from __future__ import annotations

import dataclasses
import inspect
import sys
from typing import Any

import jax
import jax.numpy as jnp

_MARK = "__plastax_globals__"
_KEPT = ("step", "seed")


class PerformanceWarning(UserWarning):
    """A network is declared in a way that runs, and runs slowly.

    The category of the warnings plastax gives for such a declaration, so that
    they can be filtered apart from others. Nothing raises it yet: the first
    is to be a network with a `reset_global`, whose global state is written
    every step.
    """


def _register(kind: type) -> None:
    """Make a dataclass a pytree of its fields, unless it is one already."""
    try:
        jax.tree_util.register_dataclass(kind)
    except ValueError:
        pass  # Registered before, by the user or by an earlier class.


def is_framework_globals(g: object) -> bool:
    """Whether a value was made by a class of `@px.globals`.

    Args:
        g: A network's global state, or anything else.

    Returns:
        True when it has the `step` and `seed` the framework keeps.
    """
    return bool(getattr(type(g), _MARK, False))


def stepped(g: Any, step: Any) -> Any:
    """Global state with the framework's step counter set.

    Args:
        g: The global state.
        step: The number of steps completed.

    Returns:
        `g` with its `step` replaced, when it was made by a class of
        `@px.globals`; otherwise `g` as it is.
    """
    if not is_framework_globals(g):
        return g
    return dataclasses.replace(g, step=step)


def globals[T](cls: type[T]) -> type[T]:  # noqa: A001 - the name users write
    """Make a class of annotated attributes into a network's global state.

    Each annotated attribute is a value every policy can read as `g.<name>`: a
    number, an array, or a dataclass of them (a dataclass named in an
    annotation is made a pytree of its fields here, if it is not one). They are
    arrays in the compiled step: run-time values, which may differ from one run
    to the next without the step being compiled again.

    The framework adds two attributes, which a user does not give:

    - `step`: how many steps the network has completed, an int32. A policy
      called during a step reads the number completed before it.
    - `seed`: the network's seed, `Network.config.seed`, a Python int.

    The class is frozen. Global state is read-only to every policy but a
    `ResetGlobalPolicy`, which returns a new one (`dataclasses.replace`).

    Args:
        cls: The class. It must not define `__init__`, or attributes named
            `step` or `seed`.

    Returns:
        The class, as a frozen dataclass that JAX reads as a pytree.

    Raises:
        TypeError: If the class defines `__init__`, or an attribute named
            `step` or `seed`.
    """
    name = cls.__qualname__
    if "__init__" in vars(cls):
        raise TypeError(
            f"@px.globals writes the constructor of {name} from its annotated "
            f"attributes, and {name} defines `__init__`"
        )
    own = dict(vars(cls).get("__annotations__", {}))
    taken = [attr for attr in _KEPT if attr in own or attr in vars(cls)]
    if taken:
        raise TypeError(
            f"{name} declares {' and '.join(taken)}, which the framework keeps in "
            f"every global state: `g.step` is the number of steps completed and "
            f"`g.seed` the network's seed. Give the attribute another name"
        )
    # A dataclass named in an annotation holds values too: its fields are read
    # as `g.hp.lr`, and are arrays in the compiled step.
    module = sys.modules.get(cls.__module__)
    known = {} if module is None else dict(vars(module))
    local = dict(sys._getframe(1).f_locals)
    try:
        resolved = inspect.get_annotations(
            cls, eval_str=True, globals=known, locals={**local, **vars(cls)}
        )
    except NameError:
        resolved = {}
    for annotation in resolved.values():
        if isinstance(annotation, type) and dataclasses.is_dataclass(annotation):
            _register(annotation)

    cls.__annotations__ = {**own, "step": "Any", "seed": "int"}
    setattr(  # noqa: B010 - a name, set on any class
        cls, "step", dataclasses.field(default_factory=lambda: jnp.int32(0))
    )
    setattr(cls, "seed", dataclasses.field(default=0, metadata={"static": True}))  # noqa: B010
    setattr(cls, _MARK, True)
    made: type[T] = dataclasses.dataclass(frozen=True)(cls)
    jax.tree_util.register_dataclass(made)
    return made


@globals
class Globals:
    """Global state with nothing of the user's: only `step` and `seed`.

    What a network that needs no hyperparameters gives as its globals, so that
    its policies can read `g.step` and draw random numbers.

    Its two attributes are the framework's: `step`, how many steps the network
    has completed, and `seed`, the network's seed.
    """
