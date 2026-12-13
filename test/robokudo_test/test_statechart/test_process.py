"""
Exercise the statechart process through its public lifecycle.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass
from unittest.mock import Mock

import pytest
from cramph.data_types import LifeCycleValue
from semantic_digital_twin.adapters.ros.node_registry import ROSNodeRegistry
from typing_extensions import TYPE_CHECKING

from robokudo.statechart.process import StatechartRoboKudo
from robokudo.statechart.runner import StatechartAnalysisEngine, StatechartEngine

from ..dataset.camera_mimics import CameraDeliveringFramesOfTheTest, CameraName
from ._annotator_mimics import (
    AnnotationError,
    AnnotatorRecordingItsCAS,
    NodeReplacingItsPipelinesCas,
    pipeline_reading_the_camera_of_the_test,
)

if TYPE_CHECKING:
    from rclpy.node import Node
    from semantic_digital_twin.world import World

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

    def build(self, *, world: World) -> StatechartEngine:
        return StatechartEngine(
            pipeline=pipeline_reading_the_camera_of_the_test(
                nodes=[
                    NodeReplacingItsPipelinesCas(),
                    AnnotatorRecordingItsCAS(annotation_succeeds=self.succeeds),
                ]
            ),
            cameras={CameraName.CAMERA_OF_THE_TEST: CameraDeliveringFramesOfTheTest()},
        )


# %% Public process lifecycle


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
