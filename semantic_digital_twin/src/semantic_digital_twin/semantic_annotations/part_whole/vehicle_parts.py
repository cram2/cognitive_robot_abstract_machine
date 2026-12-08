"""
Mixins for the parts of vehicles that other things may have too, such as wheels,
propellers and windows.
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
        Propeller,
        Wheel,
        Window,
    )

# %% Parts of vehicles


@dataclass(eq=False, kw_only=True)
class HasWheels(HasParts, Mixin):
    """
    A mixin class for semantic annotations that roll on wheels.
    """

    wheels: list[Wheel] = field(
        default_factory=list,
        hash=False,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """
    The wheels attached to the semantic annotation, wherever each of them sits.
    """


@dataclass(eq=False, kw_only=True)
class HasPropellers(HasParts, Mixin):
    """
    A mixin class for semantic annotations that are driven by propellers.
    """

    propellers: list[Propeller] = field(
        default_factory=list,
        hash=False,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """
    The propellers attached to the semantic annotation.
    """


@dataclass(eq=False, kw_only=True)
class HasWindows(HasParts, Mixin):
    """
    A mixin class for semantic annotations that have windows set into their outer wall.
    """

    windows: list[Window] = field(
        default_factory=list,
        hash=False,
        metadata=IsPartWholeRelationship().as_dict(),
    )
    """
    The window panes attached to the semantic annotation.
    """
