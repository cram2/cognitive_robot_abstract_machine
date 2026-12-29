"""
The treatments of the fields a pattern does not state when instances of the pattern are
generated.
"""

from __future__ import annotations

import enum

from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from krrood.class_diagrams.factory_parameter import FactoryParameter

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
            unstated_field.dataclass_type is not None and unstated_field.can_be_omitted
        )
        if self is UnstatedFieldTreatment.KEEP_DEFAULTS:
            return not unstated_field.is_required or holds_optional_part
        if self is UnstatedFieldTreatment.OVERWRITE_DEFAULTS:
            return holds_optional_part
        return False
