"""
The nodes of a RoboKudo statechart: the perception pipeline that reads one camera and
holds the perception frame of the nodes in it, the base class of those nodes, a camera
reader that captures a frame for its pipeline, and annotators that work on the CAS of
their pipeline's frame on the tick thread or in a thread of their own.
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
from typing_extensions import TYPE_CHECKING

from robokudo.cas import CAS
from robokudo.io.camera_frame_reader import CameraFrameReader, FrameNotRead
from robokudo.statechart.exceptions import NotInPerceptionPipeline
from robokudo.statechart.perception_frame_context import PerceptionFrameContext

if TYPE_CHECKING:
    from robokudo.io.camera_interface import CameraInterface

# %% perception pipelines


@dataclass(eq=False, repr=False, kw_only=True)
class PerceptionPipeline(Sequence):
    """
    Runs its nodes one after another on the frames of the one camera it names: every run
    starts without a perception frame, and the nodes in it work on the frame its camera
    reader captured last.

    A pipeline nested in it has a frame of its own.
    """

    camera_name: str
    """
    The name of the camera this pipeline reads, as :class:`.PerceptionFrameContext`
    holds it.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        """
        Differs from :meth:`~cramph.node.StatechartNode.required_context_extensions` in
        also requiring :class:`.PerceptionFrameContext`.
        """
        return super().required_context_extensions + (PerceptionFrameContext,)

    def set_up(self) -> None:
        """
        Differs from :meth:`~cramph.node.StatechartNode.set_up` in checking that the
        perception frame context holds the camera this pipeline names.

        :raises UnknownCamera: If it holds no camera named :attr:`camera_name`.
        """
        super().set_up()
        self.find_camera_interface()

    @property
    def perception_frame_context(self) -> PerceptionFrameContext:
        """
        :return: The extension of this pipeline's context that holds the cameras and
            the perception frame of every pipeline.
        """
        return self.context.require_extension(extension_type=PerceptionFrameContext)

    def find_camera_interface(self) -> CameraInterface:
        """
        :return: The interface of the camera this pipeline reads.
        :raises UnknownCamera: If the perception frame context holds no camera named
            :attr:`camera_name`.
        """
        return self.perception_frame_context.find_camera_interface(
            camera_name=self.camera_name
        )

    @property
    def cas(self) -> CAS:
        """
        :return: The CAS of this pipeline's perception frame.
        :raises NoPerceptionFrameCaptured: If this pipeline captured no frame yet in its
            current run.
        """
        return self.perception_frame_context.find_cas(pipeline=self)

    def replace_perception_frame(self, *, cas: CAS) -> None:
        """
        Make `cas` this pipeline's perception frame, see
        :meth:`.PerceptionFrameContext.replace_perception_frame`.

        :param cas: The CAS of the new perception frame, filled by its capture.
        """
        self.perception_frame_context.replace_perception_frame(pipeline=self, cas=cas)

    def on_start(self) -> None:
        """
        Drop the perception frame of the previous run, see
        :meth:`~cramph.node.StatechartNode.on_start`.
        """
        super().on_start()
        self.perception_frame_context.drop_perception_frame(pipeline=self)


# %% perception nodes


@dataclass(eq=False, repr=False, kw_only=True)
class PerceptionStatechartNode(StatechartNode):
    """
    The base class of every node of a RoboKudo statechart that works on a perception
    frame: the frame of the closest perception pipeline it belongs to.

    A statechart compiles such a node only inside a perception pipeline.
    """

    def set_up(self) -> None:
        """
        Differs from :meth:`~cramph.node.StatechartNode.set_up` in checking that this
        node belongs to a perception pipeline.

        :raises NotInPerceptionPipeline: If it belongs to none.
        """
        super().set_up()
        self.find_perception_pipeline()

    def find_perception_pipeline(self) -> PerceptionPipeline:
        """
        :return: The closest perception pipeline above this node.
        :raises NotInPerceptionPipeline: If this node belongs to no perception pipeline.
        """
        pipeline = self.find_upwards(
            predicate=lambda node: isinstance(node, PerceptionPipeline)
        )
        if pipeline is None:
            raise NotInPerceptionPipeline(node_name=self.name)
        return pipeline

    @property
    def cas(self) -> CAS:
        """
        :return: The CAS of the perception frame of this node's pipeline.
        :raises NoPerceptionFrameCaptured: If the pipeline captured no frame yet in its
            current run.
        """
        return self.find_perception_pipeline().cas


# %% reading cameras


@dataclass(eq=False, repr=False, kw_only=True)
class CameraReaderNode(SucceedsOnObservingTrue, PerceptionStatechartNode):
    """
    Reads a frame from the camera of its pipeline into a fresh CAS on the tick thread
    and makes that the perception frame of its pipeline.

    It observes unknown until it read a frame, and succeeds once it made that frame
    current.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        Read a new frame from the camera of this node's pipeline and make it the
        pipeline's perception frame once there is one.
        """
        pipeline = self.find_perception_pipeline()
        read = CameraFrameReader(
            camera_interface=pipeline.find_camera_interface()
        ).read_new_frame(world=self.context.world)
        if isinstance(read, FrameNotRead):
            return ObservationStateValue.UNKNOWN
        pipeline.replace_perception_frame(cas=read)
        return ObservationStateValue.TRUE


# %% annotators


@dataclass(eq=False, repr=False, kw_only=True)
class AnnotatorNode(
    SucceedsOnObservingTrue, FailsOnObservingFalse, PerceptionStatechartNode, ABC
):
    """
    Annotates the CAS of its pipeline's perception frame once when it is ticked, on the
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
        Annotate the CAS of this node's pipeline and observe whether that succeeded.
        """
        return self.outcome_observation(succeeded=self.annotate(cas=self.cas))


@dataclass(eq=False, repr=False, kw_only=True)
class ThreadedAnnotatorNode(AnnotatorNode, ThreadedNode, ABC):
    """
    Annotates the CAS of its start in a thread of its own, observing unknown until that
    returned, so a slow annotator does not hold up the ticks.

    A restart supersedes a running annotation: it finishes on the CAS of its own start,
    which a later frame of its pipeline replaced, and its outcome is discarded.
    """

    _started_cas: CAS | None = field(default=None, init=False, repr=False)
    """
    The CAS of this node's pipeline when this node last started.
    """

    def on_start(self) -> None:
        """
        Take the CAS of this node's pipeline, then start :meth:`run`, see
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
