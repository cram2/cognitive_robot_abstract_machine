"""
Exercise the statechart process through its public lifecycle.
"""

from __future__ import annotations

# %% Imports

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from signal import Signals
from threading import Event
from unittest.mock import Mock

import pytest
from cramph.data_types import LifeCycleValue
from krrood.patterns.called_positionally import called_positionally
from semantic_digital_twin.adapters.ros.exceptions import WorldFetchCancelled
from semantic_digital_twin.adapters.ros.node_registry import ROSNodeRegistry
from std_msgs.msg import String
from std_srvs.srv import Trigger
from typing_extensions import TYPE_CHECKING

from robokudo.descriptors.analysis_engines import statechart_rgbd_demo
from robokudo.descriptors.analysis_engines.statechart_rgbd_demo import AnalysisEngine
from robokudo.io import camera_interface
from robokudo.scripts.statechart_main import ShutdownSignalHandler
from robokudo.statechart.analysis_engine import (
    StatechartAnalysisEngine,
)
from robokudo.statechart.executor import PerceptionExecutor
from robokudo.statechart.perception_context import PerceptionContext
from robokudo.statechart.process import StatechartRoboKudo

from ..dataset.camera_mimics import CameraDeliveringFramesOfTheTest, CameraName
from ._annotator_mimics import (
    AnnotationError,
    AnnotatorRecordingItsCAS,
    NodeReplacingItsPipelinesCas,
    pipeline_reading_the_camera_of_the_test,
)

if TYPE_CHECKING:
    from rclpy.node import Node
    from types import ModuleType
    from cramph.context import StatechartContext
    from robokudo.statechart.nodes import PerceptionPipeline

    from .._perception_world import SharedWorld

# %% Test engine


@dataclass(kw_only=True)
class EngineReportingAnOutcome(StatechartAnalysisEngine):
    """
    Provide one CAS and report a configurable outcome.
    """

    succeeds: bool
    """
    Whether the annotator can finish the pass.
    """

    def build(self, *, context: StatechartContext) -> PerceptionPipeline:
        context.require_extension(extension_type=PerceptionContext).register_camera(
            camera_name=CameraName.CAMERA_OF_THE_TEST,
            camera=CameraDeliveringFramesOfTheTest(),
        )
        return pipeline_reading_the_camera_of_the_test(
            nodes=[
                NodeReplacingItsPipelinesCas(),
                AnnotatorRecordingItsCAS(annotation_succeeds=self.succeeds),
            ]
        )


# %% CLI signal handling


@pytest.mark.parametrize("signal_number", [Signals.SIGINT, Signals.SIGTERM])
@pytest.mark.parametrize("before_binding", [True, False], ids=["early", "bound"])
def test_shutdown_signal_reaches_the_process(
    *, signal_number: Signals, before_binding: bool
) -> None:
    """
    A shutdown signal reaches the process even if ROS setup is still in progress.
    """
    handler = ShutdownSignalHandler()
    process = Mock(spec=StatechartRoboKudo)
    if before_binding:
        handler(signal_number, None)
    handler.bind_process(process=process)
    if not before_binding:
        process.request_stop.assert_not_called()
        handler(signal_number, None)

    process.request_stop.assert_called_once_with()


# %% Public process lifecycle


@pytest.mark.parametrize(
    ("module", "constructor"),
    [
        (camera_interface, "ApproximateTimeSynchronizer"),
        (statechart_rgbd_demo, "PerceptionPipeline"),
    ],
)
def test_rgbd_startup_releases_subscriptions_during_construction(
    *, node: Node, monkeypatch: pytest.MonkeyPatch, module: ModuleType, constructor: str
) -> None:
    """
    A failure while building either the camera or the pipeline releases its
    subscriptions.
    """
    original_subscriptions = tuple(node.subscriptions)
    process = StatechartRoboKudo(
        node=node,
        analysis_engine=AnalysisEngine(),
        include_gui=False,
        world_discovery_timeout=0,
    )
    monkeypatch.setattr(module, constructor, Mock(side_effect=AnnotationError()))
    with pytest.raises(AnnotationError):
        process.start()
    assert tuple(node.subscriptions) == original_subscriptions


def test_rgbd_process_releases_camera_subscriptions_after_each_close(
    *, node: Node
) -> None:
    """
    Reusing the borrowed node keeps the caller's subscriptions across demo runs.
    """
    node.create_subscription(String, "~/caller", Mock(), 1)
    original_subscriptions = tuple(node.subscriptions)
    process = StatechartRoboKudo(
        node=node,
        analysis_engine=AnalysisEngine(),
        include_gui=False,
        world_discovery_timeout=0,
    )
    subscriptions_after_close = []
    for _ in range(2):
        try:
            process.start()
        finally:
            process.close()
        subscriptions_after_close.append(tuple(node.subscriptions))

    assert subscriptions_after_close == [original_subscriptions, original_subscriptions]


def test_rgbd_process_releases_camera_subscriptions_when_compilation_fails(
    *, node: Node, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Startup rollback releases the camera even when the chart never starts.
    """
    original_subscriptions = tuple(node.subscriptions)
    process = StatechartRoboKudo(
        node=node,
        analysis_engine=AnalysisEngine(),
        include_gui=False,
        world_discovery_timeout=0,
    )
    monkeypatch.setattr(
        PerceptionExecutor, "compile", Mock(side_effect=AnnotationError())
    )

    with pytest.raises(AnnotationError):
        process.start()

    assert tuple(node.subscriptions) == original_subscriptions


@pytest.mark.parametrize(
    ("succeeds", "expected_outcome"),
    [(True, LifeCycleValue.SUCCEEDED), (False, LifeCycleValue.FAILED)],
)
def test_process_runs_a_pass_and_releases_the_borrowed_ros_node(
    *, node: Node, succeeds: bool, expected_outcome: LifeCycleValue
) -> None:
    """
    A Python caller can run an engine and recover its still-live ROS node.
    """
    process = StatechartRoboKudo(
        node=node,
        analysis_engine=EngineReportingAnOutcome(succeeds=succeeds),
        include_gui=False,
        once=True,
        tick_rate=30,
        world_discovery_timeout=0,
    )
    try:
        statechart = process.start()
        assert statechart.context.world is process.world
        assert process.run() == expected_outcome
    finally:
        process.close()

    assert node.executor is None
    assert node.context.ok()
    assert not ROSNodeRegistry().has_node()


def test_process_releases_ros_resources_when_engine_build_fails(
    *, node: Node, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A failing engine build rolls back the process before the caller can run it.
    """
    engine = EngineReportingAnOutcome(succeeds=True)
    monkeypatch.setattr(engine, "build", Mock(side_effect=AnnotationError()))
    process = StatechartRoboKudo(
        node=node, analysis_engine=engine, include_gui=False, world_discovery_timeout=0
    )
    try:
        with pytest.raises(AnnotationError):
            process.start()

        assert node.executor is None
        assert not ROSNodeRegistry().has_node()
    finally:
        process.close()


def test_process_passes_the_shared_world_to_its_statechart(
    *, node: Node, shared_world: SharedWorld
) -> None:
    """
    The chart sees the world fetched from the ROS process that serves it.
    """
    process = StatechartRoboKudo(
        node=node,
        analysis_engine=EngineReportingAnOutcome(succeeds=True),
        include_gui=False,
        once=True,
        tick_rate=30,
    )
    try:
        statechart = process.start()
        assert [body.id for body in statechart.context.world.bodies] == [
            body.id for body in shared_world.world.bodies
        ]
    finally:
        process.close()


def test_process_stops_while_waiting_for_a_shared_world_response(
    *, node: Node, other_process_node: Node
) -> None:
    """
    A stop request releases startup and the borrowed node before the server replies.
    """
    request_received = Event()
    release_response = Event()
    fetch_timeout = 10

    @called_positionally
    def hold_response(
        request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        """
        Hold the reply until the test has checked that startup stopped.
        """
        request_received.set()
        release_response.wait(timeout=fetch_timeout)
        return response

    other_process_node.create_service(Trigger, "~/fetch_world", hold_response)
    process = StatechartRoboKudo(
        node=node,
        analysis_engine=EngineReportingAnOutcome(succeeds=True),
        include_gui=False,
        world_fetch_timeout=fetch_timeout,
    )
    original_subscriptions = tuple(node.subscriptions)
    original_clients = tuple(node.clients)
    with ThreadPoolExecutor(max_workers=1) as startup:
        pending_start = startup.submit(process.start)
        try:
            assert request_received.wait(timeout=5)
            process.request_stop()
            with pytest.raises(WorldFetchCancelled):
                pending_start.result(timeout=2)
            assert node.executor is None
            assert tuple(node.subscriptions) == original_subscriptions
            assert tuple(node.clients) == original_clients
        finally:
            release_response.set()
    process.close()
