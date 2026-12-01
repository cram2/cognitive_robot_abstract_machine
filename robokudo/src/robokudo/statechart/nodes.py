"""
The nodes of a RoboKudo statechart: the base class of every perception node, a camera
reader that makes a new perception frame current, and annotators that work on the CAS of
the current perception frame on the tick thread or in a thread of their own.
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
from robokudo.io.camera_frame_reader import CameraFrameReader
from robokudo.statechart.camera_context import CameraContext
from robokudo.statechart.perception_frame_context import PerceptionFrameContext

# %% perception nodes


@dataclass(eq=False, repr=False, kw_only=True)
class PerceptionStatechartNode(StatechartNode):
    """
    The base class of every node of a RoboKudo statechart, giving it the CAS of the
    current perception frame.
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


# %% reading cameras


@dataclass(eq=False, repr=False, kw_only=True)
class CameraReaderNode(SucceedsOnObservingTrue, PerceptionStatechartNode):
    """
    Reads a frame from the camera it names into a fresh CAS and makes that the current
    perception frame, on the tick thread, since reading places the camera in the world.

    It observes unknown until its camera delivered a frame no reader has read yet.
    """

    camera_name: str
    """
    The name of the camera to read, as :class:`.CameraContext` holds it.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        """
        Differs from
        :meth:`PerceptionStatechartNode.required_context_extensions` in also
        requiring :class:`.CameraContext`.
        """
        return super().required_context_extensions + (CameraContext,)

    def on_tick(self) -> ObservationStateValue:
        """
        Read a new frame from the camera and make it the current perception frame once
        there is one.

        :raises UnknownCamera: If the camera context holds no camera named
            :attr:`camera_name`.
        """
        camera_interface = self.context.require_extension(
            extension_type=CameraContext
        ).find_camera_interface(camera_name=self.camera_name)
        cas = CameraFrameReader(camera_interface=camera_interface).read_new_frame(
            world=self.context.world
        )
        if cas is None:
            return ObservationStateValue.UNKNOWN
        self.perception_frame_context.replace_perception_frame(cas=cas)
        return ObservationStateValue.TRUE


# %% annotators


@dataclass(eq=False, repr=False, kw_only=True)
class AnnotatorNode(
    SucceedsOnObservingTrue, FailsOnObservingFalse, PerceptionStatechartNode, ABC
):
    """
    Annotates the CAS of the current perception frame once when it is ticked, on the
    tick thread, reading and writing nothing but that CAS.

    It succeeds or fails as :meth:`annotate` says; an error it raises is raised out of
    the tick.
    """

    @abstractmethod
    def annotate(self, *, cas: CAS) -> bool:
        """
        Reads from `cas` and adds what this annotator finds to it.

        :param cas: The CAS to annotate.
        :return: Whether the annotation succeeded, which this node observes. Finding
            nothing to annotate, such as no matching object hypotheses, is a success;
            :obj:`False` makes this node fail.
        """

    @staticmethod
    def outcome_observation(*, succeeded: bool) -> ObservationStateValue:
        """
        :param succeeded: What :meth:`annotate` returned.
        :return: What an annotator observes once :meth:`annotate` returned that.
        """
        if succeeded:
            return ObservationStateValue.TRUE
        return ObservationStateValue.FALSE

    def on_tick(self) -> ObservationStateValue:
        """
        Annotate the CAS of the current perception frame and observe whether that
        succeeded.
        """
        return self.outcome_observation(succeeded=self.annotate(cas=self.cas))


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
        return self.outcome_observation(succeeded=self._result)
