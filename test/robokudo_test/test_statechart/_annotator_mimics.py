"""
Annotator nodes with fixed, simple behaviour, a node replacing its pipeline's CAS, a
pipeline on the camera of the test, a switch the test sets, and compiling and ticking
statecharts and perception executors, for the tests of RoboKudo's statechart nodes.
"""

from __future__ import annotations

# %% Imports
import threading
import time
from dataclasses import dataclass, field
from datetime import timedelta

from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.executor import (
    ExecutorExtension,
    NoPacing,
    RealTimePacer,
    StatechartExecutor,
)
from cramph.node import EndedByOwner, StatechartNode, SucceedsOnObservingTrue
from cramph.statechart import Statechart
from robokudo.cas import CAS
from robokudo.statechart.executor import PerceptionExecutor
from robokudo.statechart.executor_extensions import (
    ManualRestartExtension,
    VisualizationExecutorExtension,
)
from robokudo.statechart.nodes import (
    AnnotatorNode,
    PerceptionPipeline,
    PerceptionStatechartNode,
    ThreadedAnnotatorNode,
)
from robokudo.statechart.perception_context import (
    PerceptionContext,
    PerceptionVisualizationContext,
)
from robokudo.types.core import Query
from semantic_digital_twin.world import World
from typing_extensions import TYPE_CHECKING, Callable

from ..dataset.camera_mimics import CameraName

if TYPE_CHECKING:
    from robokudo.io.camera_interface import CameraInterface
    from robokudo.annotators.outputs import AnnotatorOutputStruct

# %% errors the annotators raise


class AnnotationError(Exception):
    """
    An error an annotator raises while it annotates.
    """


# %% annotating on the tick thread


@dataclass(eq=False, repr=False, kw_only=True)
class AnnotatorRecordingItsCAS(AnnotatorNode):
    """
    Records every CAS it annotates and the thread it annotates in, and reports a fixed
    outcome.
    """

    annotation_succeeds: bool = True
    """
    What :meth:`annotate` returns.
    """

    annotated_cas_instances: list[CAS] = field(default_factory=list)
    """
    The CAS of every call of :meth:`annotate`, in order.
    """

    annotating_threads: list[threading.Thread] = field(default_factory=list)
    """
    The thread of every call of :meth:`annotate`, in order.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        self.annotated_cas_instances.append(cas)
        self.annotating_threads.append(threading.current_thread())
        return self.annotation_succeeds


@dataclass(eq=False, repr=False, kw_only=True)
class AnnotatorAddingAQuery(AnnotatorNode):
    """
    Gives the CAS it annotates a query, as the query annotator does.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        cas.query = Query()
        return True


@dataclass(eq=False, repr=False, kw_only=True)
class AnnotatorRaising(AnnotatorNode):
    """
    Raises :class:`AnnotationError` whenever it annotates.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        raise AnnotationError()


# %% annotating in a thread


@dataclass(kw_only=True)
class AnnotationReleasedByTheTest:
    """
    One call of :meth:`ThreadedAnnotatorReleasedByTheTest.annotate`, held until the test
    releases it.
    """

    release: threading.Event = field(default_factory=threading.Event)
    """
    Set by the test to let the call end.
    """

    annotation_succeeds: bool = True
    """
    What the call returns once released, unless it raises :attr:`error`.
    """

    error: BaseException | None = None
    """
    What the call raises once released; None if it returns.
    """

    cas: CAS | None = None
    """
    The CAS the call annotates, once it started.
    """

    thread: threading.Thread | None = None
    """
    The thread the call runs in, once it started.
    """

    def wait_until_ended(self) -> None:
        """
        Block until the call's thread ended, its outcome kept or discarded.
        """
        self.thread.join(timeout=10)


@dataclass(eq=False, repr=False, kw_only=True)
class ThreadedAnnotatorReleasedByTheTest(ThreadedAnnotatorNode):
    """
    A threaded annotator whose n-th call of :meth:`annotate` waits until the test
    releases :attr:`annotations` [n].
    """

    annotations: list[AnnotationReleasedByTheTest]
    """
    The calls this annotator goes through, in the order they start.
    """

    started_annotations: int = field(default=0, init=False)
    """
    How many calls have started.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        annotation = self.annotations[self.started_annotations]
        self.started_annotations += 1
        annotation.cas = cas
        annotation.thread = threading.current_thread()
        annotation.release.wait(timeout=10)
        if annotation.error is not None:
            raise annotation.error
        return annotation.annotation_succeeds


# %% replacing the CAS of the pipeline


@dataclass(eq=False, repr=False, kw_only=True)
class NodeReplacingItsPipelinesCas(SucceedsOnObservingTrue, PerceptionStatechartNode):
    """
    Replaces the CAS of its pipeline with a new one whenever it is ticked, as a camera
    reader does once it read a frame.
    """

    replacement_cas_instances: list[CAS] = field(default_factory=list)
    """
    Every CAS this node gave its pipeline, in order.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        Replace the CAS of this node's pipeline with a new one and observe that it was
        replaced.
        """
        cas = CAS()
        self.replacement_cas_instances.append(cas)
        self.find_perception_pipeline().replace_cas(cas=cas)
        return ObservationStateValue.TRUE


# %% a pipeline on the camera of the test


def pipeline_reading_the_camera_of_the_test(
    *, nodes: list[StatechartNode]
) -> PerceptionPipeline:
    """
    :param nodes: The nodes the pipeline runs, in order.
    :return: A pipeline on :attr:`.CameraName.CAMERA_OF_THE_TEST` running `nodes`.
    """
    return PerceptionPipeline(camera_name=CameraName.CAMERA_OF_THE_TEST, nodes=nodes)


# %% a switch the test sets


@dataclass(eq=False, repr=False, kw_only=True)
class SwitchSetByTheTest(EndedByOwner, StatechartNode):
    """
    A node observing what the test last set, so other nodes' transitions can follow it.
    """

    observation: ObservationStateValue = ObservationStateValue.FALSE
    """
    What this node observes on its next tick.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        Observe what the test last set in :attr:`observation`.
        """
        return self.observation


# %% ticking


def tick_until(
    *,
    statechart_executor: StatechartExecutor,
    condition: Callable[[], bool],
    timeout: timedelta = timedelta(seconds=10),
) -> None:
    """
    Tick until `condition` holds, giving annotator threads time to run.

    :raises TimeoutError: If it does not hold within `timeout`.
    """
    deadline = time.monotonic() + timeout.total_seconds()
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError()
        statechart_executor.tick()


def compile_statechart_holding(
    *, statechart_executor: StatechartExecutor, node: StatechartNode
) -> None:
    """
    Compile a statechart holding only `node` in the context of `statechart_executor`.
    """
    statechart = Statechart(context=statechart_executor.context)
    statechart.add_node(node=node)
    statechart_executor.compile(statechart=statechart)


def run_until_ended(
    *, statechart_executor: StatechartExecutor, node: StatechartNode
) -> None:
    """
    Tick a statechart holding only `node` until `node` ended.
    """
    compile_statechart_holding(statechart_executor=statechart_executor, node=node)
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: node.life_cycle_state.is_terminal,
    )


def camera_context(*, camera: CameraInterface) -> StatechartContext:
    """
    Provide an unpaced chart context with one borrowed test camera.
    """
    context = StatechartContext(world=World())
    context.add_extension(
        extension=PerceptionContext(
            camera_interfaces={CameraName.CAMERA_OF_THE_TEST: camera}
        )
    )
    return context


def compile_perception_executor(
    *,
    context: StatechartContext,
    pipeline: PerceptionPipeline,
    visualization: PerceptionVisualizationContext,
    once: bool = False,
    continuous: bool = True,
    stop_requested: Callable[[], bool] = lambda: False,
) -> PerceptionExecutor:
    """
    Compile the test pipeline with the requested visualization and restart policy.

    :param context: Chart context with the test cameras and world.
    :param pipeline: Entry pipeline under test.
    :param visualization: Destination for published viewer snapshots.
    :param once: Whether to end after the first pass.
    :param continuous: Whether to restart automatically.
    :param stop_requested: Whether the host has asked to end the chart.
    """
    context.add_extension(extension=visualization)
    extensions: list[ExecutorExtension] = [
        VisualizationExecutorExtension(visualization=visualization)
    ]
    if not once and not continuous:
        extensions.append(
            ManualRestartExtension(
                pipeline=pipeline,
                visualization=visualization,
                stop_requested=stop_requested,
            )
        )
    executor = PerceptionExecutor(
        context=context,
        extensions=extensions,
        pacer=NoPacing() if context.tick_duration is None else RealTimePacer(),
    )
    executor.compile_pipeline(
        pipeline=pipeline,
        once=once,
        continuous=continuous,
        stop_requested=stop_requested,
    )
    return executor
