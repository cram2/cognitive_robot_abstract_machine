"""
The parameters the factory of a pattern takes, and the treatments of those a pattern
does not state when instances of the pattern are generated.
"""

from __future__ import annotations

import enum
import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import NoneType

from typing_extensions import TYPE_CHECKING, Any, get_args

if TYPE_CHECKING:
    from krrood.class_diagrams.wrapped_field import WrappedField

# %% parameters of a pattern's factory


@dataclass(kw_only=True, frozen=True)
class FactoryParameter(ABC):
    """
    A parameter that the factory of a pattern takes by name, which the pattern may state
    as a keyword argument.
    """

    owner_type: type
    """
    The class the pattern builds.
    """

    parameter: inspect.Parameter
    """
    The parameter of the factory's signature.
    """

    @property
    def name(self) -> str:
        """
        The name of the parameter.
        """
        return self.parameter.name

    @property
    def has_default(self) -> bool:
        """
        Whether the factory has a default for the parameter.
        """
        return self.parameter.default is not inspect.Parameter.empty

    @property
    def unset_value(self) -> Any:
        """
        The value the parameter takes when the pattern leaves it unset: its default, or
        ``None`` without one.
        """
        return self.parameter.default if self.has_default else None

    @property
    @abstractmethod
    def type_hint(self) -> Any:
        """
        The parameter's type hint; ``None`` if the factory gives none.
        """

    @property
    def admits_none(self) -> bool:
        """
        Whether the parameter's type hint admits ``None``.
        """
        return NoneType in get_args(self.type_hint)

    @property
    def is_optional(self) -> bool:
        """
        Whether the factory can be called with the parameter left out or ``None``.
        """
        return self.has_default or self.admits_none

    @property
    @abstractmethod
    def value_type(self) -> type | None:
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
        The dataclass whose instance the parameter holds, which is generated as a nested
        pattern of it; ``None`` if it holds no instance of a dataclass.
        """


@dataclass(kw_only=True, frozen=True)
class DataclassFieldParameter(FactoryParameter):
    """
    A parameter that sets a field of the dataclass the pattern builds, described by the
    field's declaration.
    """

    wrapped_field: WrappedField
    """
    The field the parameter sets.
    """

    @property
    def type_hint(self) -> Any:
        return self.wrapped_field.resolved_type

    @property
    def value_type(self) -> type | None:
        return self.wrapped_field.type_endpoint

    @property
    def holds_collection(self) -> bool:
        return self.wrapped_field.holds_collection

    @property
    def dataclass_type(self) -> type | None:
        return self.wrapped_field.dataclass_type


@dataclass(kw_only=True, frozen=True)
class AnnotatedParameter(FactoryParameter):
    """
    A parameter that sets no field of a dataclass, described by the factory's own
    annotation of it, which never declares a collection or a nested pattern.
    """

    annotation: Any
    """
    The factory's annotation of the parameter; ``None`` if it gives none.
    """

    @property
    def type_hint(self) -> Any:
        return self.annotation

    @property
    def value_type(self) -> type | None:
        return self.annotation

    @property
    def holds_collection(self) -> bool:
        return False

    @property
    def dataclass_type(self) -> type | None:
        return None


# %% treatments of unstated parameters


class UnstatedFieldTreatment(enum.Enum):
    """
    Which of the fields a pattern does not state generating its instances fills, and
    which it leaves at their default, or ``None`` without one.
    """

    KEEP_DEFAULTS = enum.auto()
    """
    Only fields without a default are filled; an optional field holding a dataclass is
    left unset.
    """

    OVERWRITE_DEFAULTS = enum.auto()
    """
    Fields with a default are filled too, overwriting the default; an optional field
    holding a dataclass is left unset.
    """

    FILL_EVERY_FIELD_AND_PART = enum.auto()
    """
    Every field is filled, an optional field holding a dataclass as a nested pattern of
    it, unless a pattern enclosing it builds that dataclass.
    """

    def leaves_unset(self, *, unstated_field: FactoryParameter) -> bool:
        """
        :param unstated_field: A field a pattern does not state.
        :return: Whether this treatment leaves the field at its default, or ``None``
            without one, whatever can fill it.
        """
        holds_optional_part = (
            unstated_field.dataclass_type is not None and unstated_field.is_optional
        )
        if self is UnstatedFieldTreatment.KEEP_DEFAULTS:
            return unstated_field.has_default or holds_optional_part
        if self is UnstatedFieldTreatment.OVERWRITE_DEFAULTS:
            return holds_optional_part
        return False
