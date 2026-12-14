"""
Standard manipulation consumes Simox candidates without custom motion actions.
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np
import pytest

from coraplex.demonstrations import RobotDemonstrationRosSession
from coraplex.external_interfaces.exceptions import NoSimoxCandidates
from coraplex.plans.context_extensions import RobotAccess
from coraplex.external_interfaces.simox_grasp_planner import (
    SimoxConfiguration,
    SimoxGraspPlanner,
    SimoxResponse,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Cereal
from krrood_spatial_math.spatial_types import Pose3Dimensional

from .test_simox_candidates import RecordedGrasps

# %% demo loading


@pytest.fixture
def simox_demo_module() -> ModuleType:
    """
    Load the standalone demo without starting ROS.
    """
    path = Path(__file__).parents[2] / "coraplex/demos/pr2_simox_demo/demo.py"
    specification = importlib.util.spec_from_file_location("simox_demo", path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


# %% full simulated manipulation


def test_simox_candidates_execute_pick_and_place(simox_demo_module: ModuleType) -> None:
    module = simox_demo_module
    configuration = SimoxConfiguration.from_pr2_model(robot_model_path=Path("pr2.xml"))
    service = RecordedGrasps(
        response=SimoxResponse(grasp_poses=[], qualities=[], are_force_closure=[])
    )
    demonstration = module.SimoxDemonstration(
        planner=SimoxGraspPlanner(configuration=configuration, service=service)
    )
    world = demonstration.build_simulated_world()
    executor = demonstration.create_executor(world=world)
    context = executor.context
    cereal = world.get_semantic_annotations_by_type(semantic_annotation_type=Cereal)[0]
    robot = context.require_extension(extension_type=RobotAccess).robot
    arm = robot.get_right_arm_if_specified()
    grasp = cereal.grasp_candidates()[0]
    base_T_tool = world.transform(
        spatial_object=arm.end_effector.tool_frame_goal_for_grasp(
            grasp_pose=grasp.grasp_pose
        ),
        target_frame=robot.root,
    )
    base_T_simox = (
        base_T_tool.to_coordinate_change() @ configuration.simox_T_tool.inverse()
    )
    service.response = SimoxResponse(
        grasp_poses=[
            Pose3Dimensional.from_xyz_rpy(x=100, y=100, z=100),
            base_T_simox.pose,
        ],
        qualities=[0.9, 0.7],
        are_force_closure=[False, True],
    )
    expected = cereal.root.global_pose.to_np().copy()
    expected[1, 3] += demonstration.placement_offset
    executor.compile(statechart=demonstration.build_statechart(context=context))
    executor.execute()
    executor.close()
    np.testing.assert_allclose(cereal.root.global_pose.to_np(), expected, atol=0.01)
    assert cereal.root.parent_connection.parent is world.root


def test_recorded_grasps_complete_placement(simox_demo_module: ModuleType) -> None:
    """
    A grasp must allow both pickup and placement before it is selected.
    """
    module = simox_demo_module
    configuration = SimoxConfiguration.from_pr2_model(robot_model_path=Path("pr2.xml"))
    service = RecordedGrasps(
        response=SimoxResponse(grasp_poses=[], qualities=[], are_force_closure=[])
    )
    demonstration = module.SimoxDemonstration(
        planner=SimoxGraspPlanner(configuration=configuration, service=service)
    )
    world = demonstration.build_simulated_world()
    executor = demonstration.create_executor(world=world)
    cereal = world.get_semantic_annotations_by_type(semantic_annotation_type=Cereal)[0]
    with Path(__file__).with_name("simox_recorded_grasps.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    service.response = SimoxResponse(
        grasp_poses=[
            Pose3Dimensional.from_xyz_quaternion(
                pos_x=float(row["PositionX"]),
                pos_y=float(row["PositionY"]),
                pos_z=float(row["PositionZ"]),
                quat_x=float(row["OrientationX"]),
                quat_y=float(row["OrientationY"]),
                quat_z=float(row["OrientationZ"]),
                quat_w=float(row["OrientationW"]),
            )
            for row in rows
        ],
        qualities=[float(row["Quality"]) for row in rows],
        are_force_closure=[False] * len(rows),
    )
    expected = cereal.root.global_pose.to_np().copy()
    expected[1, 3] += demonstration.placement_offset
    executor.compile(
        statechart=demonstration.build_statechart(context=executor.context)
    )
    executor.execute()
    executor.close()
    np.testing.assert_allclose(cereal.root.global_pose.to_np(), expected, atol=0.01)
    assert cereal.root.parent_connection.parent is world.root


def test_default_cereal_profile_completes_placement_with_surface_grasp(
    simox_demo_module: ModuleType,
) -> None:
    """
    A Simox response with only an unreachable pose can still finish the default demo.
    """
    module = simox_demo_module
    configuration = SimoxConfiguration.from_pr2_model(robot_model_path=Path("pr2.xml"))
    service = RecordedGrasps(
        response=SimoxResponse(
            grasp_poses=[Pose3Dimensional.from_xyz_rpy(x=100)],
            qualities=[0.9],
            are_force_closure=[True],
        )
    )
    demonstration = module.profile_demo(
        robot=module.DemoRobot.PR2,
        carton=module.Carton.CEREAL,
        configuration=configuration,
    )
    demonstration.planner = SimoxGraspPlanner(
        configuration=configuration, service=service
    )
    world = demonstration.build_simulated_world()
    executor = demonstration.create_executor(world=world)
    executor.compile(
        statechart=demonstration.build_statechart(context=executor.context)
    )
    executor.execute()
    executor.close()
    result = module.PlacementResult.measure(
        goal=demonstration.placement_goal,
        carton=demonstration.target_carton(world=world),
        world=world,
    )
    assert result.meets_goal()


# %% ROS lifecycle


def test_scene_is_published_before_simox_request(simox_demo_module: ModuleType) -> None:
    """
    Show the scene in RViz while Simox searches for grasps.
    """
    visualization = Mock()
    planner = Mock()
    planner.plan_grasps_for_body.return_value = []
    demonstration = simox_demo_module.SimoxDemonstration(
        planner=planner, visualization=visualization
    )
    world = demonstration.build_simulated_world()
    executor = demonstration.create_executor(world=world)
    events = Mock()
    events.attach_mock(visualization.start, "show_scene")
    events.attach_mock(planner.plan_grasps_for_body, "request_grasps")

    with pytest.raises(NoSimoxCandidates):
        demonstration.build_statechart(context=executor.context)
    executor.close()

    assert [event[0] for event in events.mock_calls] == ["show_scene", "request_grasps"]
    visualization.start.assert_called_once_with(world=world)


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("owns_context", [False, True])
def test_demo_stops_executor_before_context_shutdown(
    simox_demo_module: ModuleType, fails: bool, owns_context: bool
) -> None:
    """
    The demonstration stops publishing before releasing its ROS session.
    """
    module = simox_demo_module
    visualization = Mock()
    demonstration = module.SimoxDemonstration(
        configuration=SimoxConfiguration.from_pr2_model(
            robot_model_path=Path("robot.xml")
        ),
        visualization=visualization,
        event_segmentation=False,
    )
    session = Mock(spec=RobotDemonstrationRosSession)
    session.owns_context = owns_context
    executor = Mock()
    events = Mock()
    events.attach_mock(visualization.stop, "stop_visualization")
    events.attach_mock(session.stop, "stop_session")
    with (
        patch.object(RobotDemonstrationRosSession, "start", return_value=session),
        patch.object(demonstration, "build_simulated_world", return_value=Mock()),
        patch.object(demonstration, "create_executor", return_value=executor),
        patch.object(demonstration, "build_statechart", return_value=Mock()),
    ):
        if fails:
            executor.execute.side_effect = RuntimeError("execution failed")
            with pytest.raises(RuntimeError):
                demonstration.run()
        else:
            demonstration.run()
        assert [call[0] for call in events.mock_calls] == [
            "stop_visualization",
            "stop_session",
        ]
