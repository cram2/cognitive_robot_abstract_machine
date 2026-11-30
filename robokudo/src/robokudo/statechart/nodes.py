"""
The nodes of a RoboKudo statechart: a pipeline that puts in a fresh common analysis
structure whenever it starts, and annotators that work on that common analysis structure
on the tick thread or in a thread of their own.
"""

from __future__ import annotations

# %% Imports

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from cramph.composites import Sequence
from cramph.context import ContextExtension
from cramph.data_types import ObservationStateValue
from cramph.node import FailsOnObservingFalse, StatechartNode, SucceedsOnObservingTrue
from cramph.threaded_nodes import ThreadedNode
from krrood.patterns.classproperty import classproperty

from robokudo.common_analysis_structure import CommonAnalysisStructure
from robokudo.statechart.common_analysis_structure_access import (
    CommonAnalysisStructureAccess,
)

# %% nodes working on the common analysis structure


@dataclass(eq=False, repr=False, kw_only=True)
class CommonAnalysisStructureNode(StatechartNode):
    """
    A node that works on the current common analysis structure of its statechart.

    A node moving data into or out of it, such as a camera reader or a world writer, is
    one of these rather than an :class:`AnnotatorNode`, ticked on the tick thread,
    because the world is not thread-safe.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        """
        Differs from :meth:`~cramph.node.StatechartNode.required_context_extensions` in
        also requiring :class:`.CommonAnalysisStructureAccess`.
        """
        return super().required_context_extensions + (CommonAnalysisStructureAccess,)

    @property
    def common_analysis_structure_access(self) -> CommonAnalysisStructureAccess:
        """
        :return: The extension of this node's context that holds the common analysis
            structure.
        """
        return self.context.require_extension(
            extension_type=CommonAnalysisStructureAccess
        )

    @property
    def common_analysis_structure(self) -> CommonAnalysisStructure:
        """
        :return: The common analysis structure this node's statechart works on now.
        """
        return self.common_analysis_structure_access.common_analysis_structure


# %% annotators


@dataclass(eq=False, repr=False, kw_only=True)
class AnnotatorNode(
    SucceedsOnObservingTrue, FailsOnObservingFalse, CommonAnalysisStructureNode, ABC
):
    """
    Annotates the common analysis structure once when it is ticked, on the tick thread.

    It succeeds if it could annotate the common analysis structure and fails if it could
    not; an error it raises is raised out of the tick.
    """

    @abstractmethod
    def annotate(self, *, common_analysis_structure: CommonAnalysisStructure) -> bool:
        """
        Reads from `common_analysis_structure` and adds what this annotator finds to it,
        without touching the world.

        :param common_analysis_structure: The common analysis structure to annotate.
        :return: Whether this annotator could annotate `common_analysis_structure`.
        """

    @staticmethod
    def outcome_observation(*, could_annotate: bool) -> ObservationStateValue:
        """
        :param could_annotate: What :meth:`annotate` returned.
        :return: What an annotator observes once :meth:`annotate` returned that.
        """
        if could_annotate:
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE

    def on_tick(self) -> ObservationStateValue:
        """
        Annotate the current common analysis structure and observe whether that
        succeeded.
        """
        return self.outcome_observation(
            could_annotate=self.annotate(
                common_analysis_structure=self.common_analysis_structure
            )
        )


@dataclass(eq=False, repr=False, kw_only=True)
class ThreadedAnnotatorNode(AnnotatorNode, ThreadedNode, ABC):
    """
    Annotates the common analysis structure of its start in its own thread, observing
    unknown until that returned, so a slow annotator does not hold up the ticks.

    A restart supersedes a running annotation: it finishes on the common analysis
    structure of its own start, which the pipeline replaced, and its outcome is dropped.
    """

    _started_common_analysis_structure: CommonAnalysisStructure | None = field(
        default=None, init=False, repr=False
    )
    """
    The common analysis structure that was current when this node last started.
    """

    def on_start(self) -> None:
        """
        Take the current common analysis structure, then start :meth:`run`, see
        :meth:`~cramph.threaded_nodes.ThreadedNode.on_start`.
        """
        self._started_common_analysis_structure = self.common_analysis_structure
        super().on_start()

    def run(self) -> bool:
        return self.annotate(
            common_analysis_structure=self._started_common_analysis_structure
        )

    def on_tick(self) -> ObservationStateValue:
        """
        Observe whether the annotation succeeded, once it returned or raised.

        :raises BaseException: What :meth:`annotate` raised.
        """
        if not self.has_finished:
            return ObservationStateValue.UNKNOWN
        if self._error is not None:
            raise self._error
        return self.outcome_observation(could_annotate=self._result)


# %% pipelines


@dataclass(repr=False, eq=False, kw_only=True)
class PipelineNode(Sequence, CommonAnalysisStructureNode):
    """
    Runs annotators one after another on a fresh common analysis structure, which it
    puts in whenever it starts or resets.

    A statechart holds at most one pipeline, because every node of it works on the same
    common analysis structure.
    """

    def set_up(self) -> None:
        """
        Register this pipeline as the one that fills the common analysis structure of
        its context.

        :raises ~robokudo.statechart.exceptions.SecondPipelineError: If another pipeline
            already fills it.
        """
        super().set_up()
        self.common_analysis_structure_access.register_pipeline(pipeline=self)

    def on_start(self) -> None:
        """
        Put in a fresh common analysis structure before the first annotator starts on
        it.
        """
        super().on_start()
        self.common_analysis_structure_access.start_new_common_analysis_structure()

    def on_reset(self) -> None:
        """
        Put in a fresh common analysis structure, so nothing reads what the run before
        left.
        """
        super().on_reset()
        self.common_analysis_structure_access.start_new_common_analysis_structure()
