"""
Commit a perception pipeline's object hypotheses to the semantic digital twin.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.world_updating import PerceptionWorldUpdater
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% World updating annotator


@dataclass(eq=False, repr=False, kw_only=True)
class WorldUpdatingAnnotator(AnnotatorNode):
    """
    Update the world on the tick thread once the active run has found objects.
    """

    minimum_class_confidence: float = PerceptionWorldUpdater.minimum_class_confidence
    """
    Confidence required to assign a hypothesis to its classified object type.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        PerceptionWorldUpdater(
            minimum_class_confidence=self.minimum_class_confidence
        ).commit(cas=cas, world=self.context.world)
        return True
