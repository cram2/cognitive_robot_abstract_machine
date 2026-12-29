"""
Tests that Giskard's setup does only what its options ask for.
"""

from __future__ import annotations

from typing_extensions import Any

from semantic_digital_twin.adapters.ros.tf_publisher import TFPublisher
from semantic_digital_twin.adapters.ros.visualization.collision_viz_marker import (
    CollisionVisualizationMarkerPublisher,
)
from semantic_digital_twin.adapters.ros.visualization.viz_marker import (
    VizMarkerPublisher,
)
from semantic_digital_twin.world import World

from giskardpy.middleware.ros2.giskard import Giskard
from giskardpy.middleware.ros2.robot_interface_config import (
    StandAloneRobotInterfaceConfig,
)
from giskardpy.middleware.ros2.server_config import GiskardServerConfig
from giskardpy.qp.qp_controller_config import QPControllerConfig

from .test_giskard_shutdown import WorldWithMinimalRobot

# %% setting up Giskard


def set_up_giskard(
    *,
    world: World,
    publishes_visualization_markers: bool = False,
    existing_tf_waiting_time: int = 0,
) -> Giskard:
    """
    :return: A Giskard simulating the robot of `world`, ready for goals.
    """
    giskard = Giskard(
        world_source=WorldWithMinimalRobot(world=world),
        robot_interface_config=StandAloneRobotInterfaceConfig(),
        server_config=GiskardServerConfig(),
        qp_controller_config=QPControllerConfig(target_frequency=50),
        publishes_visualization_markers=publishes_visualization_markers,
        existing_tf_waiting_time=existing_tf_waiting_time,
    )
    giskard.setup()
    return giskard


# %% publishing visualization markers


def marker_publishers_of_world(world: World) -> list[type]:
    """
    :return: The type of every publisher that turns `world` or its collision checks into
        visualization markers.
    """
    return [
        type(publisher)
        for publisher in [
            *VizMarkerPublisher.all_callbacks_of_this_type_from_world(world=world),
            *world.collision_manager.collision_consumers,
        ]
        if isinstance(
            publisher, (VizMarkerPublisher, CollisionVisualizationMarkerPublisher)
        )
    ]


def test_giskard_publishes_its_world_and_collisions_as_markers(
    init_background_node, mini_world: World
) -> None:
    giskard = set_up_giskard(world=mini_world, publishes_visualization_markers=True)

    assert marker_publishers_of_world(giskard.world) == [
        VizMarkerPublisher,
        CollisionVisualizationMarkerPublisher,
    ]


def test_giskard_told_not_to_visualize_publishes_no_markers(
    init_background_node, mini_world: World
) -> None:
    giskard = set_up_giskard(world=mini_world, publishes_visualization_markers=False)

    assert marker_publishers_of_world(giskard.world) == []


# %% waiting for frames already on tf


def test_giskard_waits_for_frames_already_on_tf_as_long_as_told(
    init_background_node, mini_world: World, monkeypatch
) -> None:
    waiting_times = []
    create_tf_publisher = TFPublisher.create_with_ignore_existing_tf

    def record_waiting_time(**kwargs: Any) -> TFPublisher:
        waiting_times.append(kwargs["wait_for_existing_tf"])
        return create_tf_publisher(**kwargs)

    monkeypatch.setattr(
        TFPublisher, "create_with_ignore_existing_tf", record_waiting_time
    )

    set_up_giskard(world=mini_world, existing_tf_waiting_time=1)

    assert waiting_times == [1]
