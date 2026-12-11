"""
The exceptions raised by the part-whole relationship of semantic annotations.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from semantic_digital_twin.exceptions import UsageError

if TYPE_CHECKING:
    from semantic_digital_twin.world_description.world_entity import (
        SemanticAnnotation,
    )


# %% Removing parts


@dataclass(kw_only=True)
class PartNotInWhole(UsageError):
    """
    Raised when
    :meth:`~semantic_digital_twin.semantic_annotations.part_whole.relationship.HasParts.remove`
    is called with an annotation that no part-whole relationship field of the whole
    holds.
    """

    whole: SemanticAnnotation
    """
    The whole the part was being removed from.
    """

    part: SemanticAnnotation
    """
    The annotation that is not a part of the whole.
    """

    def error_message(self) -> str:
        return (
            f"{self.part.name} cannot be removed from {self.whole.name}: "
            f"it is not one of its parts."
        )

    def suggest_correction(self) -> str:
        return f"remove one of the annotations listed by the 'parts' property of {self.whole.name}."
