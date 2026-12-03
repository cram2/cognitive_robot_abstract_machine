"""
Mixins for the packaging of packaged food, such as the carton milk comes in.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from krrood.patterns.mixin import Mixin
from semantic_digital_twin.semantic_annotations.part_whole.relationship_marker import (
    IsPartWholeRelationship,
)
from semantic_digital_twin.semantic_annotations.part_whole.relationship import (
    HasParts,
)

if TYPE_CHECKING:
    from semantic_digital_twin.semantic_annotations.semantic_annotations import (
        MilkCarton,
    )

# %% Parts of packaged food


@dataclass(eq=False, kw_only=True)
class HasCarton(HasParts, Mixin):
    """
    A mixin class for semantic annotations that come in a carton.
    """

    carton: MilkCarton | None = field(
        default=None,
        hash=False,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """
    The carton the semantic annotation comes in.
    """
