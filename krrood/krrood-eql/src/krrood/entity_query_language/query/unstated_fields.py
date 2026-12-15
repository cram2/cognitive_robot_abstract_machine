"""
The fields a pattern does not state, and the treatments of them when instances of the
pattern are generated.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

# %% unstated fields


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

    FILL_EVERY_VALUE = enum.auto()
    """
    Fields with a default are filled too; an optional field holding a dataclass is left
    unset.
    """

    FILL_EVERY_FIELD_AND_PART = enum.auto()
    """
    Every field is filled, an optional field holding a dataclass as a nested pattern of
    it, unless a pattern enclosing it builds that dataclass.
    """

    def leaves_unset(self, *, unstated_field: UnstatedField) -> bool:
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
        if self is UnstatedFieldTreatment.FILL_EVERY_VALUE:
            return holds_optional_part
        return False


@dataclass(kw_only=True, frozen=True)
class UnstatedField:
    """
    A field that the factory of a pattern takes and the pattern does not state.
    """

    owner_type: type
    """
    The class the pattern builds.
    """

    name: str
    """
    The name of the field.
    """

    value_type: type | None
    """
    The type of the field's value, of its elements for a collection; ``None`` if it is
    not known.
    """

    holds_collection: bool
    """
    Whether the field holds a collection of values.
    """

    has_default: bool
    """
    Whether the factory has a default for the field.
    """

    dataclass_type: type | None
    """
    The dataclass whose instance the field holds, which is generated as a nested pattern of
    it; ``None`` if the field holds no instance of a dataclass.
    """

    admits_none: bool
    """
    Whether the field's type hint admits ``None``.
    """

    @property
    def is_optional(self) -> bool:
        """
        Whether the factory can be called with the field left out or ``None``.
        """
        return self.has_default or self.admits_none
