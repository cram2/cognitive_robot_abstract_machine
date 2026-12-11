"""
The nodes of a RoboKudo statechart: the perception pipeline that reads one camera and
holds the CAS of the nodes in it, the base class of those nodes, a camera reader that
fills a new CAS from a camera frame for its pipeline, and annotators that work on their
pipeline's CAS on the tick thread or in a thread of their own.
"""

from __future__ import annotations

# %% Imports
from abc import ABC, abstractmethod
from contextlib import ExitStack
from contextvars import Context, ContextVar
from dataclasses import dataclass, field
from threading import Thread

from cramph.composites import ControlStructureNodeRunningItsChildrenInTurn, Sequence
from cramph.context import ContextExtension
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.node import FailsOnObservingFalse, StatechartNode, SucceedsOnObservingTrue
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.classproperty import classproperty
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.outputs import AnnotatorOutputStruct
from robokudo.cas import CAS
from robokudo.io.frame_not_read import FrameNotRead
from robokudo.statechart.exceptions import (
    CameraReadAtTheSameTime,
    NotInPerceptionPipeline,
)
from robokudo.statechart.perception_context import PerceptionContext
from robokudo.statechart.visualization import PerceptionVisualizationContext

if TYPE_CHECKING:
    from types import TracebackType

    from robokudo.statechart.visualization import MouseInput
    from robokudo.io.camera_interface import CameraInterface

# %% perception pipelines


@dataclass(eq=False, repr=False, kw_only=True)
class PerceptionPipeline(Sequence):
    """
    Runs its nodes one after another on the frames of the one camera it names: every run
    starts without a CAS, and the nodes in it work on the CAS its camera reader filled
    last.

    A pipeline nested in it holds a CAS of its own.
    """

    camera_name: str
    """
    The name of the camera this pipeline reads, as :class:`.PerceptionContext` holds it.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        """
        Differs from :meth:`~cramph.node.StatechartNode.required_context_extensions` in
        also requiring :class:`.PerceptionContext`.
        """
        return super().required_context_extensions + (PerceptionContext,)

    def set_up(self) -> None:
        """
        Differs from :meth:`~cramph.node.StatechartNode.set_up` in checking that the
        perception context holds the camera this pipeline names.

        :raises UnknownCamera: If it holds no camera named :attr:`camera_name`.
        """
        super().set_up()
        self.find_camera_interface()

    @property
    def perception_context(self) -> PerceptionContext:
        """
        :return: The extension of this pipeline's context that holds the cameras and
            the CAS of every pipeline.
        """
        return self.context.require_extension(extension_type=PerceptionContext)

    def find_camera_interface(self) -> CameraInterface:
        """
        :return: The interface of the camera this pipeline reads.
        :raises UnknownCamera: If the perception context holds no camera named
            :attr:`camera_name`.
        """
        return self.perception_context.find_camera_interface(
            camera_name=self.camera_name
        )

    @property
    def cas(self) -> CAS:
        """
        :return: The CAS this pipeline holds.
        :raises NoCasInPipeline: If this pipeline read no camera frame yet in its
            current run.
        """
        return self.perception_context.find_cas(pipeline=self)

    def replace_cas(self, *, cas: CAS) -> None:
        """
        Replace the CAS of this pipeline with `cas`, see
        :meth:`.PerceptionContext.replace_cas`.

        :param cas: The new CAS, filled from a new camera frame.
        """
        self.perception_context.replace_cas(pipeline=self, cas=cas)

    def on_start(self) -> None:
        """
        Start with fresh CAS and visualization buffers, see
        :meth:`~cramph.node.StatechartNode.on_start`.
        """
        super().on_start()
        self.perception_context.drop_cas(pipeline=self)
        visualization = self.context.get_extension(
            extension_type=PerceptionVisualizationContext
        )
        if visualization is not None:
            visualization.pipelines[self].start_run()

    def on_end(self) -> None:
        """
        Request a final redraw on success or failure, see
        :meth:`~cramph.node.StatechartNode.on_end`.
        """
        super().on_end()
        visualization = self.context.get_extension(
            extension_type=PerceptionVisualizationContext
        )
        if visualization is None:
            return
        output = visualization.pipelines[self]
        if self.life_cycle_state == LifeCycleValue.SUCCEEDED:
            output.redraw_requested = True
            return
        output.accepts_input = False
        if self.life_cycle_state == LifeCycleValue.FAILED:
            output.redraw_requested = True

    def on_reset(self) -> None:
        """
        Invalidate displayed input for the prior run, see
        :meth:`~cramph.node.StatechartNode.on_reset`.
        """
        super().on_reset()
        visualization = self.context.get_extension(
            extension_type=PerceptionVisualizationContext
        )
        if visualization is not None:
            visualization.pipelines[self].accepts_input = False


# %% perception nodes


@dataclass(eq=False, repr=False, kw_only=True)
class PerceptionStatechartNode(StatechartNode):
    """
    The base class of every node of a RoboKudo statechart that works on a CAS: the CAS
    of the closest perception pipeline it belongs to.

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
        :return: The CAS of this node's pipeline.
        :raises NoCasInPipeline: If the pipeline read no camera frame yet in its current
            run.
        """
        return self.find_perception_pipeline().cas


# %% reading cameras


@dataclass(eq=False, repr=False, kw_only=True)
class CameraReaderNode(SucceedsOnObservingTrue, PerceptionStatechartNode):
    """
    Reads a frame from the camera of its pipeline into a new CAS on the tick thread and
    replaces the CAS of its pipeline with it, observing unknown until it read a frame.

    No other camera reader may be able to read its camera at the same time.
    """

    def set_up(self) -> None:
        """
        Differs from :meth:`PerceptionStatechartNode.set_up` in checking that no other
        camera reader of the statechart can read this node's camera at the same time.

        :raises CameraReadAtTheSameTime: If one can.
        """
        super().set_up()
        camera_name = self.find_perception_pipeline().camera_name
        for other in self.statechart.get_nodes_by_type(node_type=CameraReaderNode):
            if other is not self and other.can_read_at_the_same_time_as(reader=self):
                raise CameraReadAtTheSameTime(
                    camera_name=camera_name, reader_names=(self.name, other.name)
                )

    def can_read_at_the_same_time_as(self, *, reader: CameraReaderNode) -> bool:
        """
        :param reader: Another camera reader of this node's statechart.
        :return: Whether `reader` reads the camera of this node and can run while this
            node does, which only their closest common node running its children in
            turn rules out.
        """
        if (
            reader.find_perception_pipeline().camera_name
            != self.find_perception_pipeline().camera_name
        ):
            return False
        closest_common_node = next(
            (node for node in self.path if node in reader.path), None
        )
        return not isinstance(
            closest_common_node, ControlStructureNodeRunningItsChildrenInTurn
        )

    def on_tick(self) -> ObservationStateValue:
        """
        Read a new frame from the camera of this node's pipeline into a new CAS and
        replace the pipeline's CAS with it once there is one.
        """
        pipeline = self.find_perception_pipeline()
        read = pipeline.find_camera_interface().read_new_frame(world=self.context.world)
        if isinstance(read, FrameNotRead):
            return ObservationStateValue.UNKNOWN
        pipeline.replace_cas(cas=read)
        return ObservationStateValue.TRUE


# %% annotators


@dataclass(kw_only=True)
class AnnotatorVisualizationBuffer:
    """
    Holds the viewer data for a single annotator invocation, if requested.
    """

    output: AnnotatorOutputStruct | None = None
    """
    Image and geometry allocated the first time the invocation needs them.
    """

    def get_or_create_output(self) -> AnnotatorOutputStruct:
        """
        Allocate viewer data only when the annotator asks for it.
        """
        if self.output is None:
            self.output = AnnotatorOutputStruct()
        return self.output


@dataclass(eq=False, repr=False, kw_only=True)
class AnnotatorNode(
    SucceedsOnObservingTrue, FailsOnObservingFalse, PerceptionStatechartNode, ABC
):
    """
    Annotates one CAS on the tick thread and reports success or failure.

    An annotator can also prepare an image or geometry for viewers without changing what
    it records in the CAS.
    """

    _visualization_buffer: AnnotatorVisualizationBuffer = field(
        default_factory=AnnotatorVisualizationBuffer, init=False, repr=False
    )
    """
    Writable viewer data owned by the tick thread.
    """

    def get_annotator_output_struct(self) -> AnnotatorOutputStruct:
        """
        Get the writable image and geometry for the current annotation.
        """
        return self._visualization_buffer.get_or_create_output()

    def key_callback(self, *, key: int) -> None:
        """
        Handle a key addressed to this annotator before the next tick.
        """

    def mouse_callback(self, *, event: MouseInput) -> None:
        """
        Handle a mouse event addressed to this annotator before the next tick.
        """

    def _store_visualization(self) -> None:
        """
        Give the current pipeline run its finished viewer output.

        Its viewers receive a snapshot at the next redraw boundary.
        """
        output = self._visualization_buffer.output
        if output is None:
            return
        visualization = self.context.get_extension(
            extension_type=PerceptionVisualizationContext
        )
        if visualization is not None:
            visualization.store_annotator_visualization(
                pipeline=self.find_perception_pipeline(), annotator=self, buffer=output
            )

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
        Annotate the CAS and make successful viewer output available for redraw.
        """
        self._visualization_buffer = AnnotatorVisualizationBuffer()
        succeeded = self.annotate(cas=self.cas)
        if succeeded:
            self._store_visualization()
        return self.outcome_observation(succeeded=succeeded)


# %% Worker invocations


@dataclass(kw_only=True)
class ThreadedAnnotatorInvocation:
    """
    Holds the CAS, viewer buffer, and outcome of one threaded annotation.

    The worker keeps this record if the pipeline starts another run before it finishes.
    """

    cas: CAS
    """
    The pipeline's CAS at the moment the annotator started.
    """

    visualization_buffer: AnnotatorVisualizationBuffer = field(
        default_factory=AnnotatorVisualizationBuffer
    )
    """
    Writable viewer data owned by this invocation.
    """

    thread: Thread | None = field(default=None, init=False, repr=False)
    """
    Daemon thread launched for these captured inputs.
    """

    succeeded: bool = field(default=False, init=False)
    """
    Whether the worker succeeded, once its thread has finished.
    """

    error: BaseException | None = field(default=None, init=False)
    """
    The worker's exception, if it raised before returning.
    """

    @called_positionally
    def record_error(
        self,
        exception_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        """
        Retain a worker exception for the tick thread that observes this invocation.
        """
        self.error = error
        return error is not None


@dataclass(eq=False, repr=False, kw_only=True)
class ThreadedAnnotatorNode(AnnotatorNode, ABC):
    """
    Annotates the CAS captured at start in a daemon thread.

    The tick thread adopts viewer output only from the current invocation. A superseded
    worker can finish on its original CAS and private buffer.
    """

    _annotator_invocation: ThreadedAnnotatorInvocation | None = field(
        default=None, init=False, repr=False
    )
    """
    The captured inputs and viewer buffer of the current start.
    """

    _worker_invocation: ContextVar[ThreadedAnnotatorInvocation | None] = field(
        default_factory=lambda: ContextVar("worker_invocation", default=None),
        init=False,
        repr=False,
    )
    """
    The invocation bound to the calling worker, even after a restart.
    """

    @property
    def has_finished(self) -> bool:
        """
        Whether the current worker has returned or raised.
        """
        invocation = self._annotator_invocation
        if invocation is None or invocation.thread is None:
            return False
        return not invocation.thread.is_alive()

    def get_annotator_output_struct(self) -> AnnotatorOutputStruct:
        """
        Extend :meth:`AnnotatorNode.get_annotator_output_struct` so calls within the
        daemon thread use that worker's private buffer.
        """
        invocation = self._worker_invocation.get()
        if invocation is None:
            return super().get_annotator_output_struct()
        return invocation.visualization_buffer.get_or_create_output()

    def on_start(self) -> None:
        """
        Capture the CAS and private viewer buffer before launching the work for
        :meth:`~cramph.node.StatechartNode.on_start`.
        """
        super().on_start()
        self._visualization_buffer = AnnotatorVisualizationBuffer()
        invocation = ThreadedAnnotatorInvocation(cas=self.cas)
        self._annotator_invocation = invocation
        invocation.thread = Thread(
            target=self._execute_invocation,
            kwargs={"invocation": invocation},
            name=self.unique_name,
            daemon=True,
        )
        invocation.thread.start()

    def _execute_invocation(self, *, invocation: ThreadedAnnotatorInvocation) -> None:
        """
        Bind the captured CAS and buffer on the worker and record its outcome.
        """
        worker_context = Context()
        worker_context.run(self._worker_invocation.set, invocation)
        with ExitStack() as completion:
            completion.push(invocation.record_error)
            invocation.succeeded = worker_context.run(self.run)

    def run(self) -> bool:
        """
        Annotate the CAS bound to the invoking worker.
        """
        invocation = self._worker_invocation.get()
        return self.annotate(cas=self.cas if invocation is None else invocation.cas)

    def on_tick(self) -> ObservationStateValue:
        """
        At :meth:`AnnotatorNode.on_tick`, poll the current invocation and adopt its
        visualization when it succeeds.
        """
        invocation = self._annotator_invocation
        if invocation is None or not self.has_finished:
            return ObservationStateValue.UNKNOWN
        if invocation.error is not None:
            raise invocation.error
        if invocation.succeeded:
            self._visualization_buffer = invocation.visualization_buffer
            self._store_visualization()
        return self.outcome_observation(succeeded=invocation.succeeded)

    def on_reset(self) -> None:
        """
        Stop tracking the superseded worker at
        :meth:`~cramph.node.StatechartNode.on_reset`.
        """
        super().on_reset()
        self._annotator_invocation = None
