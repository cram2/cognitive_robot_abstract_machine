"""
The nodes of a RoboKudo statechart: the base class of every perception node, and
annotators that work on the CAS of the current perception frame on the tick thread or in
a thread of their own.
"""

from __future__ import annotations

# %% Imports

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from cramph.context import ContextExtension
from cramph.data_types import ObservationStateValue
from cramph.node import FailsOnObservingFalse, StatechartNode, SucceedsOnObservingTrue
from cramph.threaded_nodes import ThreadedNode
from krrood.patterns.classproperty import classproperty

from robokudo.cas import CAS
from robokudo.statechart.perception_frame_context import PerceptionFrameContext

# %% perception nodes


@dataclass(eq=False, repr=False, kw_only=True)
class PerceptionStatechartNode(StatechartNode):
    """
    A node of a RoboKudo statechart, which works on the current perception frame.

    A node moving data into the CAS or out of it, such as a camera reader or a world
    writer, is one of these rather than an :class:`AnnotatorNode`, ticked on the tick
    thread, because the world is not thread-safe.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        """
        Differs from :meth:`~cramph.node.StatechartNode.required_context_extensions` in
        also requiring :class:`.PerceptionFrameContext`.
        """
        return super().required_context_extensions + (PerceptionFrameContext,)

    @property
    def perception_frame_context(self) -> PerceptionFrameContext:
        """
        :return: The extension of this node's context that holds the current perception
            frame.
        """
        return self.context.require_extension(extension_type=PerceptionFrameContext)

    @property
    def cas(self) -> CAS:
        """
        :return: The CAS of the perception frame this node's statechart works on now.
        """
        return self.perception_frame_context.cas


# %% annotators


@dataclass(eq=False, repr=False, kw_only=True)
class AnnotatorNode(
    SucceedsOnObservingTrue, FailsOnObservingFalse, PerceptionStatechartNode, ABC
):
    """
    Annotates the CAS of the current perception frame once when it is ticked, on the
    tick thread.

    It succeeds if it could annotate the CAS and fails if it could not; an error it
    raises is raised out of the tick.
    """

    @abstractmethod
    def annotate(self, *, cas: CAS) -> bool:
        """
        Reads from `cas` and adds what this annotator finds to it, without touching the
        world.

        :param cas: The CAS to annotate.
        :return: Whether this annotator could annotate `cas`.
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
        Annotate the CAS of the current perception frame and observe whether that
        succeeded.
        """
        return self.outcome_observation(could_annotate=self.annotate(cas=self.cas))


@dataclass(eq=False, repr=False, kw_only=True)
class ThreadedAnnotatorNode(AnnotatorNode, ThreadedNode, ABC):
    """
    Annotates the CAS of its start in a thread of its own, observing unknown until that
    returned, so a slow annotator does not hold up the ticks.

    A restart supersedes a running annotation: it finishes on the CAS of its own start,
    which a later perception frame replaced, and its outcome is discarded.
    """

    _started_cas: CAS | None = field(default=None, init=False, repr=False)
    """
    The CAS that was current when this node last started.
    """

    def on_start(self) -> None:
        """
        Take the CAS of the current perception frame, then start :meth:`run`, see
        :meth:`~cramph.threaded_nodes.ThreadedNode.on_start`.
        """
        self._started_cas = self.cas
        super().on_start()

    def run(self) -> bool:
        return self.annotate(cas=self._started_cas)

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
