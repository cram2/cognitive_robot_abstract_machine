"""
The parameters a factory takes by name, described by the dataclass field each sets or by
the factory's own annotation of it.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
from inspect import isclass
from types import NoneType

from typing_extensions import Any, Callable, get_args

from krrood.class_diagrams.utils import get_type_hints_of_object

# %% parameters of a factory


class FactoryParameter(ABC):
    """
    A parameter that a factory takes by name, which a caller may leave out.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        The name the factory takes the parameter by.
        """

    @property
    @abstractmethod
    def owner_type(self) -> type | None:
        """
        The class the factory builds; ``None`` if it is not known.
        """

    @property
    @abstractmethod
    def is_required(self) -> bool:
        """
        Whether the factory has no default for the parameter.
        """

    @property
    @abstractmethod
    def unset_value(self) -> Any:
        """
        The value the parameter takes when it is left out: its default, or ``None``
        without one.
        """

    @property
    @abstractmethod
    def resolved_type(self) -> Any:
        """
        The parameter's type hint; ``None`` if the factory gives none.
        """

    @property
    @abstractmethod
    def type_endpoint(self) -> type | None:
        """
        The type of the parameter's value, of its elements for a collection; ``None`` if
        it is not known.
        """

    @property
    @abstractmethod
    def holds_collection(self) -> bool:
        """
        Whether the parameter holds a collection of values.
        """

    @property
    @abstractmethod
    def dataclass_type(self) -> type | None:
        """
        The dataclass whose instance the parameter holds; ``None`` if it holds no
        instance of a dataclass.
        """

    @property
    def admits_none(self) -> bool:
        """
        Whether the parameter's type hint admits ``None``.
        """
        return NoneType in get_args(self.resolved_type)

    @property
    def is_public(self) -> bool:
        """
        Whether the parameter's name marks it as public, not beginning with ``_``.
        """
        return not self.name.startswith("_")

    @property
    def can_be_omitted(self) -> bool:
        """
        Whether the factory can be called with the parameter left out or ``None``.
        """
        return not self.is_required or self.admits_none


@dataclass(kw_only=True, frozen=True)
class AnnotatedParameter(FactoryParameter):
    """
    A parameter that sets no field of a dataclass, described by the factory's own
    annotation of it, which never declares a collection or a dataclass.
    """

    factory: Callable
    """
    The factory that takes the parameter.
    """

    factory_type: type | None
    """
    The class the factory builds; ``None`` if it is not known.
    """

    parameter: inspect.Parameter
    """
    The parameter of the factory's signature.
    """

    @cached_property
    def annotation(self) -> Any:
        """
        The factory's annotation of the parameter; ``None`` if it gives none.
        """
        return get_type_hints_of_object(
            self.factory.__init__ if isclass(self.factory) else self.factory
        ).get(self.name)

    @property
    def name(self) -> str:
        return self.parameter.name

    @property
    def owner_type(self) -> type | None:
        return self.factory_type

    @property
    def is_required(self) -> bool:
        return self.parameter.default is inspect.Parameter.empty

    @property
    def unset_value(self) -> Any:
        return None if self.is_required else self.parameter.default

    @property
    def resolved_type(self) -> Any:
        return self.annotation

    @property
    def type_endpoint(self) -> type | None:
        return self.annotation

    @property
    def holds_collection(self) -> bool:
        return False

    @property
    def dataclass_type(self) -> type | None:
        return None
