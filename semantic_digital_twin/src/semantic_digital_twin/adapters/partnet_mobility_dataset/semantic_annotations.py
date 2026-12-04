"""
The base of the semantic annotations for the part labels of the PartNet-Mobility
dataset.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import ClassVar

from semantic_digital_twin.semantic_annotations.mixins import HasRootBody


@dataclass(eq=False, kw_only=True)
class PartNetLabel(HasRootBody):
    """
    Represents a label in the Partnet Mobility dataset semantic annotation hierarchy.
    """

    labels: ClassVar[set[str]] = set()
    """
    The actual names that represent this in the PartNet Mobility dataset semantics.txt
    files.
    """
