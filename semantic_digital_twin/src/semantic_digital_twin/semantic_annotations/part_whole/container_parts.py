"""
Mixins for each kind of structural part of a container, such as the cap of a bottle.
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
        BottleCap,
    )

# %% Parts of containers


@dataclass(eq=False, kw_only=True)
class HasBottleCap(HasParts, Mixin):
    """
    A mixin class for semantic annotations that a bottle cap closes.
    """

    bottle_cap: BottleCap | None = field(
        default=None,
        hash=False,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """
    The cap closing the semantic annotation, or ``None`` while it has no cap.
    """
