"""
The RoboKudo :class:`Pipeline`, a py_trees sequence of annotators that owns a common
analysis structure for each iteration and the world its annotators perceive into,
visualizes the outputs of its annotators and can be nested.
"""

from __future__ import annotations

# %% Imports

import logging
import timeit

from py_trees.behaviour import Behaviour
from py_trees.blackboard import Blackboard
from py_trees.common import Status
from py_trees.composites import Sequence
from semantic_digital_twin.world import World
from typing_extensions import Any

import robokudo.annotators.core
import robokudo.annotators.outputs
import robokudo.common_analysis_structure as common_analysis_structure
import robokudo.utils.tree
from krrood.patterns.called_positionally import called_positionally

logger = logging.getLogger(__name__)


# %% Pipeline lifecycle


class Pipeline(Sequence):
    """
    A RoboKudo pipeline composed of annotators with its own common analysis structure.

    A Pipeline is a specialized sequence behavior that manages a common analysis
    structure for its annotators. It provides visualization capabilities and helper
    methods for accessing annotators and common analysis structure data.
    """

    def __init__(
        self,
        name: str = "Sequence",
        children: list[Behaviour] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the pipeline.

        :param name: Name of the pipeline, defaults to "Sequence"
        :param children: List of child behaviors, defaults to None
        """
        super().__init__(name, memory=True, children=children)
        self._world: World = World()
        """
        The world of this pipeline, used unless it is nested in another pipeline; an
        empty world of its own until another is set through :attr:`world`.
        """
        self.common_analysis_structure: (
            common_analysis_structure.CommonAnalysisStructure | None
        ) = None
        """
        The Common Analysis Structure for this pipeline.
        """
        self._common_analysis_structure_counter: int = 0
        """
        Monotonic common analysis structure counter that is local to this pipeline
        instance.
        """
        self.processing_start_time: float = timeit.default_timer()
        """
        Reading of :func:`timeit.default_timer`, in seconds, when processing of the
        current common analysis structure started; the processing duration that is
        logged is measured from it.
        """
        self.create_new_common_analysis_structure()

    def create_new_common_analysis_structure(
        self,
        *,
        acquired_common_analysis_structure: common_analysis_structure.CommonAnalysisStructure
        | None = None,
    ) -> None:
        """
        Begin a processing cycle with a fresh or successfully acquired common analysis
        structure.

        Also restarts the measurement of the processing duration.
        """
        self._common_analysis_structure_counter += 1
        self.common_analysis_structure = (
            acquired_common_analysis_structure
            if acquired_common_analysis_structure is not None
            else common_analysis_structure.CommonAnalysisStructure()
        )
        self.common_analysis_structure.common_analysis_structure_id = (
            self._common_analysis_structure_counter
        )
        self.processing_start_time = timeit.default_timer()

    def setup(self, **kwargs: Any) -> bool:
        """
        Set up the pipeline and its annotator outputs.

        Creates output structures for all annotators in the pipeline and marks them for
        initial rendering.
        """
        blackboard = Blackboard()
        annotator_output_pipeline_map_buffer = blackboard.get(
            "annotator_output_pipeline_map_buffer"
        )
        if self.name not in annotator_output_pipeline_map_buffer.map:
            annotator_output_pipeline_map_buffer.map[self.name] = (
                robokudo.annotators.outputs.AnnotatorOutputs()
            )

        annotators = self.get_annotators()
        for a in annotators:
            a.add_self_to_annotator_output_struct()
        annotator_output_pipeline_map_buffer.map[self.name].redraw = True
        return True

    @property
    def world(self) -> World:
        """
        The world the annotators of this pipeline perceive into.

        A pipeline nested in another one perceives into the world of the outer pipeline.
        """
        outer_pipeline = robokudo.utils.tree.find_parent_of_type(self, Pipeline)
        if outer_pipeline is not None:
            return outer_pipeline.world
        return self._world

    @world.setter
    def world(self, world: World) -> None:
        self._world = world

    def get_common_analysis_structure(
        self,
    ) -> common_analysis_structure.CommonAnalysisStructure:
        """
        Get the pipeline's Common Analysis Structure.

        :return: The pipeline's common analysis structure
        """
        return self.common_analysis_structure

    def get_annotators(self) -> list[robokudo.annotators.core.BaseAnnotator]:
        """
        Get all annotators in this pipeline.

        Returns a list of all annotators in this pipeline, including those nested in
        other behaviors (except other pipelines).

        :return: List of annotators
        """
        return [
            child
            for child in self.pipeline_children()
            if isinstance(child, robokudo.annotators.core.BaseAnnotator)
        ]

    def pipeline_children(self) -> list[Behaviour]:
        """
        Get all children of this pipeline.

        Returns a list of all children in this pipeline, stopping at nested Pipeline
        objects. The order is given by utils.tree.behavior_iterate_except_type.

        :return: List of child behaviors
        """
        return [
            child
            for child in robokudo.utils.tree.behavior_iterate_except_type(
                self, Pipeline
            )
        ]

    def update(self) -> None:
        """
        Update the pipeline's state.

        Handles pipeline execution status and triggers GUI updates on failure.
        """
        super().update()
        logger.debug("%s.update()" % self.__class__.__name__)
        if self.status == Status.FAILURE:
            logger.debug(
                "%s: Previous execution was a failure. Update GUI." % self.status
            )
            blackboard = Blackboard()
            annotator_output_pipeline_map_buffer = blackboard.get(
                "annotator_output_pipeline_map_buffer"
            )
            annotator_output_pipeline_map_buffer.map[self.name].redraw = True

    @called_positionally
    def terminate(self, new_status: Status) -> None:
        """
        Handle pipeline termination.

        Called when the pipeline switches to a non-RUNNING state. Updates GUI on success
        and logs execution time statistics.

        :param new_status: New execution status
        """
        logger.debug(
            "%s.terminate()[%s->%s]"
            % (self.__class__.__name__, self.status, new_status)
        )

        if new_status == Status.SUCCESS:
            blackboard = Blackboard()
            annotator_output_pipeline_map_buffer = blackboard.get(
                "annotator_output_pipeline_map_buffer"
            )
            annotator_output_pipeline_map_buffer.map[self.name].redraw = True

        if new_status == Status.SUCCESS or new_status == Status.FAILURE:
            self.feedback_message = f"Processing took {(timeit.default_timer() - self.processing_start_time):.4f}s"
            logger.debug(
                f"Pipeline Processing took in total {(timeit.default_timer() - self.processing_start_time):.4f}s"
            )
            self.processing_start_time = timeit.default_timer()
