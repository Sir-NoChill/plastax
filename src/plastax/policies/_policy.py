"""`@px.policy`: a policy written as a class of typed attributes.

A policy has two kinds of attribute beside its methods. A static attribute is a
plain Python value, given when the policy is made and fixed from then on. A
field is a column of unit or connection state. The decorator reads the class's
annotations and gives the class a constructor for both:

    @px.policy
    class Keeps(px.policies.ForwardUnitPolicy):
        combine = px.monoid.sum_                 # not annotated: left as it is
        sign: float = 1.0                        # static
        pre: px.UnitField[np.float32] = 0.0      # a field of its own, default 0.0
        seen: px.UnitField[np.float32]           # a field handed to it

A policy made this way is a value: two made from the same class with the same
arguments are equal, hash alike, and name the same fields.
"""

from __future__ import annotations

import dataclasses
import inspect
import sys
import zlib
from typing import Any

import jax.numpy as jnp

from plastax._globals import is_framework_globals
from plastax._types import ConnField, UnitField, _Bound, _Field
from plastax.rng import Rng

_KEY = "_policy_key"
_POLICY_STREAM = 2
"""The stream of a policy's own draws; a growth rule's proposals are stream 1."""

_ATTRS = "__policy_attributes__"
"""On a decorated class: for each annotated attribute, its field type or None."""


def _refused(message: str) -> Exception:
    """A `BuildError` with a message."""
    # Imported here: plastax.layers imports this package.
    from plastax.layers._module import BuildError

    return BuildError(message)


def _show(value: object) -> str:
    """A static attribute's value as it is written in a field's name."""
    if isinstance(value, _Field):
        return value.name
    shown = repr(value)
    if " at 0x" in shown:
        # An object with no repr of its own: its name, which does not change
        # from one process to the next as its address does.
        return str(getattr(value, "__qualname__", type(value).__qualname__))
    return shown


def _annotations(cls: type, local: dict[str, Any]) -> dict[str, Any]:
    """The class's own annotations, as objects.

    Args:
        cls: The class being decorated.
        local: The local names where the class was written, for a class
            written inside a function.

    Returns:
        Each annotated name with what its annotation evaluates to.

    Raises:
        BuildError: If an annotation names something that cannot be found.
    """
    module = sys.modules.get(cls.__module__)
    known = {} if module is None else dict(vars(module))
    try:
        return inspect.get_annotations(
            cls, eval_str=True, globals=known, locals={**local, **vars(cls)}
        )
    except NameError as error:
        raise _refused(
            f"@px.policy cannot read the annotations of {cls.__qualname__}: "
            f"{error}. An attribute's type is written with names the module "
            f"defines"
        ) from error


def policy[T](cls: type[T]) -> type[T]:
    """Make a class of typed attributes into a policy that is a value.

    Each annotated attribute of the class becomes an argument of its
    constructor, in the order written, by position or by name:

    - An attribute annotated `px.UnitField[T]` or `px.ConnField[T]` is a field.
      Written with a number, `pre: px.UnitField[np.float32] = 0.0`, the policy
      has a field of its own with that default: a column named by the policy
      and the attribute, so two policies may each have a `pre`. Written with
      no value, or with a field as its value, it is a field handed to the
      policy: `Reads(source=other.pre)`. Either kind may be given a field when
      the policy is made.
    - Any other annotated attribute is static: a Python value fixed when the
      policy is made. It has to be hashable.

    An attribute with no annotation (`combine = px.monoid.sum_`) and the
    class's methods are left as they are.

    The policy is frozen. Two policies of one class made with equal arguments
    are equal and hash alike, and a field of their own is the same field in
    both, so they are one policy to the engine and share their columns. Its
    `unit_fields` and `conn_fields` are the fields it holds, of its own and
    handed to it; a network adds them to its columns.

    Args:
        cls: The class. It may subclass a policy made the same way, and then
            has that policy's attributes before its own. It must not define
            `__init__`.

    Returns:
        The class, with its constructor, equality and the two field lists.

    Raises:
        BuildError: If the class defines `__init__`, an annotation cannot be
            read, or a required attribute follows one with a default. When a
            policy is made: if a field attribute is given something that is
            not a field of its kind and type, or a static attribute is given
            a value that cannot be hashed.
    """
    name = cls.__qualname__
    if "__init__" in vars(cls):
        raise _refused(
            f"@px.policy writes the constructor of {name} from its annotated "
            f"attributes, and {name} defines `__init__`. Declare what the "
            f"constructor takes as attributes, such as `rate: float = 0.1`"
        )
    caller = sys._getframe(1)
    own = _annotations(cls, dict(caller.f_locals))
    kinds: dict[str, _Bound | None] = {}
    for base in reversed(cls.__mro__[1:]):
        kinds.update(vars(base).get(_ATTRS, {}))
    for attr, annotation in own.items():
        kinds[attr] = annotation if isinstance(annotation, _Bound) else None
    written = vars(cls).get("__post_init__")

    def __post_init__(self: Any) -> None:
        given = {attr: getattr(self, attr) for attr in kinds}
        fixed: list[str] = []
        for attr, bound in kinds.items():
            value = given[attr]
            if bound is None:
                try:
                    hash(value)
                except TypeError:
                    raise _refused(
                        f"{name}.{attr} was given {value!r}, which cannot be "
                        f"hashed. A static attribute of a policy is part of "
                        f"what the policy is, and two policies are compared by "
                        f"theirs: give it a number, a string, a tuple, or an "
                        f"object compared by identity. A value that changes "
                        f"while the network runs belongs in the globals"
                    ) from None
                fixed.append(f"{attr}={_show(value)}")
            elif isinstance(value, _Field):
                if not isinstance(value, bound):
                    raise _refused(
                        f"{name}.{attr} is declared as {bound!r} and was given "
                        f"{value!r}"
                    )
                fixed.append(f"{attr}={_show(value)}")
        # A field of the policy's own is named by what the policy is: its
        # class, and the attributes it was made with.
        prefix = f"{cls.__module__}.{name}({', '.join(fixed)})"
        for attr, bound in kinds.items():
            value = given[attr]
            if bound is None or isinstance(value, _Field):
                continue
            try:
                field = bound(f"{prefix}.{attr}", default=value)
            except Exception as error:
                raise _refused(
                    f"{name}.{attr} is declared as {bound!r} and was given "
                    f"{value!r}, which is neither a field nor a default for "
                    f"one: {error}"
                ) from error
            object.__setattr__(self, attr, field)
        # The word this policy's random numbers are keyed by: what it is, so
        # that it is the same in every process.
        object.__setattr__(self, _KEY, zlib.crc32(prefix.encode()))
        if written is not None:
            written(self)

    def rng(self: Any, g: Any, element: Any) -> Rng:
        """Give this policy's random numbers for one element in this step.

        The stream is the policy's own: it is drawn from the network's seed,
        the step, what the policy is and the element, so another policy, another
        element and another step each give other numbers, and the same four
        give the same numbers again. Each draw from the stream that is returned
        is a new number; calling `rng` again starts the stream again, so two
        methods of the policy called for one element in one step see the same
        numbers.

        Args:
            self: The policy.
            g: The global state the method was handed, made by a class of
                `@px.globals`: it holds the seed and the step.
            element: The index the method was called for: a unit, a
                connection, or a proposal's number.

        Returns:
            The stream (`plastax.rng.Rng`): `uniform()`, `normal()`,
            `uniform_int(n)`, `bernoulli(p)`.

        Raises:
            BuildError: If `g` is not a global state the framework keeps a
                seed and a step in.
        """
        if not is_framework_globals(g):
            raise _refused(
                f"{name}.rng(g, element) draws from the network's seed and its "
                f"step, which the framework keeps in the global state, and this "
                f"network's globals are {type(g).__name__}. Give the network "
                f"`globals = px.Globals()`, or a class made with `@px.globals`"
            )
        return Rng.for_site(
            g.seed,
            g.step,
            _POLICY_STREAM,
            jnp.uint32(getattr(self, _KEY)),
            jnp.asarray(element).astype(jnp.uint32),
        )

    def unit_fields(self: Any) -> tuple[UnitField[Any], ...]:
        """The unit fields the policy holds, of its own and handed to it."""
        held = (getattr(self, attr) for attr, bound in kinds.items() if bound)
        return tuple(field for field in held if isinstance(field, UnitField))

    def conn_fields(self: Any) -> tuple[ConnField[Any], ...]:
        """The connection fields the policy holds, of its own and handed to it."""
        held = (getattr(self, attr) for attr, bound in kinds.items() if bound)
        return tuple(field for field in held if isinstance(field, ConnField))

    setattr(cls, "__post_init__", __post_init__)  # noqa: B010 - a name, set on any class
    setattr(cls, "unit_fields", property(unit_fields))  # noqa: B010
    setattr(cls, "rng", rng)  # noqa: B010
    setattr(cls, "conn_fields", property(conn_fields))  # noqa: B010
    setattr(cls, _ATTRS, dict(kinds))
    try:
        made: type[T] = dataclasses.dataclass(frozen=True, eq=True)(cls)
    except TypeError as error:
        raise _refused(
            f"@px.policy cannot write the constructor of {name}: {error}. An "
            f"attribute with no value is required and comes before those that "
            f"have one"
        ) from error
    return made
