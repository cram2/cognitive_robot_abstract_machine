"""
The Simox RViz overlay follows the scene and shows the grasp that placed the carton.
"""

from __future__ import annotations

from types import ModuleType
from unittest.mock import Mock

import pytest
from visualization_msgs.msg import Marker, MarkerArray

from coraplex.demonstrations import RobotDemonstrationRosSession
from coraplex.external_interfaces.simox_grasp_planner import RankedGrasp
from coraplex.plans.failures import EmptyUnderspecified
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate

from .test_simox_demo import simox_demo_module

# %% Optional publishing and completed placement


def test_grasp_visualization_is_opt_in(simox_demo_module: ModuleType) -> None:
    """
    Leave the standard demonstration's marker topics alone by default.
    """
    demo = simox_demo_module.SimoxDemonstration()
    session = Mock(spec=RobotDemonstrationRosSession, node=Mock(), owns_context=False)
    demo.ros_session = session
    executor = demo.create_executor(world=demo.build_simulated_world())
    executor.close()
    session.node.create_publisher.assert_not_called()


@pytest.mark.parametrize("reachable", [True, False])
def test_grasp_markers_follow_carton_and_only_highlight_success(
    simox_demo_module: ModuleType, reachable: bool
) -> None:
    """
    Publish the ranked poses in the carton frame and highlight only a completed grasp.
    """
    planner = Mock()
    demo = simox_demo_module.SimoxDemonstration(planner=planner, show_grasps=True)
    session = Mock(spec=RobotDemonstrationRosSession, node=Mock(), owns_context=False)
    demo.ros_session = session
    world = demo.build_simulated_world()
    carton = demo.target_carton(world=world)
    unreachable = GraspCandidate(
        graspable=carton,
        grasp_pose=Pose3Dimensional.from_xyz_rpy(
            x=100, y=100, z=100, reference_frame=carton.root
        ),
    )
    valid = carton.grasp_candidates()[0]
    ranked = [RankedGrasp(candidate=unreachable, quality=0.9, is_force_closure=False)]
    if reachable:
        ranked.append(RankedGrasp(candidate=valid, quality=0.7, is_force_closure=True))
    planner.plan_grasps_for_body.return_value = ranked
    executor = demo.create_executor(world=world)
    executor.compile(statechart=demo.build_statechart(context=executor.context))
    if reachable:
        executor.execute()
        assert carton.root.parent_connection.parent is world.root
        assert float(carton.root.global_pose.position.y) == pytest.approx(
            float(demo.placement_goal.position.y), abs=0.01
        )
    else:
        with pytest.raises(EmptyUnderspecified):
            executor.execute()
    executor.close()
    demo.tear_down()

    create_args = session.node.create_publisher.call_args.args
    assert create_args[:2] == (MarkerArray, "/coraplex/grasp_markers")
    publisher = session.node.create_publisher.return_value
    initial, *updates, cleanup = [
        call.args[0].markers for call in publisher.publish.call_args_list
    ]
    labels = [
        marker.text for marker in initial if marker.type == Marker.TEXT_VIEW_FACING
    ]
    assert labels == [
        f"Simox #{rank} (q={candidate.quality:.3f})"
        for rank, candidate in enumerate(ranked, start=1)
    ]
    assert {marker.header.frame_id for marker in initial} == {str(carton.root.name)}
    assert all(marker.frame_locked for marker in initial)
    selected = [
        marker
        for batch in updates
        for marker in batch
        if marker.action == Marker.ADD and marker.type == Marker.TEXT_VIEW_FACING
    ]
    if reachable:
        assert [marker.text for marker in selected] == ["Selected Simox #2 (q=0.700)"]
        assert selected[0].header.frame_id == str(carton.root.name)
        assert selected[0].pose.position.x == pytest.approx(
            float(valid.grasp_pose.position.x)
        )
    else:
        assert selected == []
    assert {marker.action for marker in cleanup} == {Marker.DELETE}
    session.node.destroy_publisher.assert_called_once_with(publisher)
