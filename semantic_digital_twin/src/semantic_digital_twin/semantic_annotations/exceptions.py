"""
Exceptions raised when a semantic annotation is built in a way that contradicts what it
claims about the world.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from semantic_digital_twin.exceptions import UsageError

if TYPE_CHECKING:
    from semantic_digital_twin.semantic_annotations.mixins import HasRootBody

# %% root body


@dataclass(kw_only=True)
class RootBodyWithoutCollisionError(UsageError):
    """
    Raised when an annotation with a root body is built on a body without collision
    geometry, so nothing physical is there to carry the annotation's meaning.
    """

    semantic_annotation: HasRootBody
    """
    The annotation whose root body has no collision geometry.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.semantic_annotation).__name__} {self.semantic_annotation.name} "
            f"has the root body {self.semantic_annotation.root.name}, which has no "
            f"collision geometry."
        )

    def suggest_correction(self) -> str:
        return (
            "give the root body its collision geometry before annotating it, or "
            "annotate the body that has it."
        )
