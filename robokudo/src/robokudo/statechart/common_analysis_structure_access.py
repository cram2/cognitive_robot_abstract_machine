"""
The context extension that holds the common analysis structure the nodes of a RoboKudo
statechart work on.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from cramph.context import ContextExtension
from typing_extensions import TYPE_CHECKING

from robokudo.common_analysis_structure import CommonAnalysisStructure
from robokudo.statechart.exceptions import SecondPipelineError

if TYPE_CHECKING:
    from robokudo.statechart.nodes import PipelineNode

# %% common analysis structure access


@dataclass(kw_only=True)
class CommonAnalysisStructureAccess(ContextExtension):
    """
    Holds the current common analysis structure of a statechart, which its one pipeline
    replaces with a fresh one whenever it starts or resets.

    .. note:: The common analysis structure lives in the process that ticks the
        statechart and is never serialized with it.
    """

    common_analysis_structure: CommonAnalysisStructure = field(
        default_factory=CommonAnalysisStructure
    )
    """
    The common analysis structure the nodes of the statechart work on now.
    """

    started_common_analysis_structure_count: int = field(default=0, init=False)
    """
    How many fresh common analysis structures
    :meth:`start_new_common_analysis_structure` put in; the latest one has this as its
    id.
    """

    pipeline: PipelineNode | None = field(default=None, init=False)
    """
    The pipeline that fills :attr:`common_analysis_structure`, once it was set up.
    """

    def start_new_common_analysis_structure(self) -> None:
        """
        Replace :attr:`common_analysis_structure` with a fresh one, whose id is the next
        count.
        """
        self.started_common_analysis_structure_count += 1
        self.common_analysis_structure = CommonAnalysisStructure()
        self.common_analysis_structure.common_analysis_structure_id = (
            self.started_common_analysis_structure_count
        )

    def register_pipeline(self, *, pipeline: PipelineNode) -> None:
        """
        :param pipeline: The pipeline that fills :attr:`common_analysis_structure` from now on.
        :raises SecondPipelineError: If another pipeline already fills it.
        """
        if self.pipeline is not None and self.pipeline is not pipeline:
            raise SecondPipelineError(
                registered_pipeline=self.pipeline, second_pipeline=pipeline
            )
        self.pipeline = pipeline
