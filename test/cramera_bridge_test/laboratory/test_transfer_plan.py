"""
Build the current CRAM transfer without executing robot motion.
"""

import pytest
import numpy as np

from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.base import Action
from cramera_bridge.laboratory.grasping import (
    PadContactClosing,
    VesselGraspingAction,
    VesselReachAction,
)
from cramera_bridge.laboratory.transfer import VesselTransferDemo
from cramera_bridge.exceptions import TaskFailed
from cramph.composites import Parallel
from cramph.data_types import LifeCycleValue
from cramph.world_modification_nodes import MoveBranch
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPose,
    CartesianPosition,
    HoldPose,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional

from .expanded_plans import expanded_plan, set_life_cycle


@pytest.fixture(scope="module")
def transfer_plan(laboratory_bundle):
    """
    :return: The transfer and its expanded native plan at the authored start state.
    """
    demo = VesselTransferDemo.at_the_bench(laboratory_bundle)
    _, plan = expanded_plan(demo)
    return demo, plan


def test_the_transfer_picks_and_places_the_same_vessel(transfer_plan):
    demo, plan = transfer_plan
    pickup, placing = plan.nodes
    assert isinstance(pickup, PickUpAction) and isinstance(placing, PlaceAction)
    assert pickup.grasp_candidate.graspable.root is demo.observation.body
    assert placing.graspable.root is demo.observation.body
    assert pickup.arm is demo.observation.context.robot.left_arm
    assert placing.arm is pickup.arm


def test_the_fingers_close_to_the_glass_after_the_approach_then_take_the_vessel(
    transfer_plan,
):
    demo, plan = transfer_plan
    pickup, _ = plan.nodes
    grasping, attaching, _ = pickup.children
    assert isinstance(grasping, VesselGraspingAction)
    reach, closing = grasping.children
    assert isinstance(reach, VesselReachAction)
    assert isinstance(closing, Parallel)
    contact, tool = closing.children
    assert isinstance(contact, PadContactClosing)
    assert contact.contact.body is demo.observation.body
    assert isinstance(tool, CartesianPose)
    assert isinstance(attaching, Parallel)
    attach, base_hold = attaching.children
    assert isinstance(attach, MoveBranch)
    assert attach.branch_root is demo.observation.body
    assert (
        attach.new_parent
        is demo.observation.context.robot.left_arm.end_effector.tool_frame
    )
    assert isinstance(base_hold, HoldPose)
    assert base_hold.kinematic_chain.tip is demo.observation.context.robot.root


def test_the_tool_goals_at_the_vessel_are_bound_in_the_world_not_the_base(
    transfer_plan,
):
    demo, plan = transfer_plan
    world = demo.observation.context.world
    pickup, placing = plan.nodes
    reach = pickup.children[0].children[0]
    goals = [node for node in reach.children if isinstance(node, CartesianPose)]
    goals += [node for node in placing.children if isinstance(node, CartesianPose)]
    assert len(goals) >= 3
    assert all(goal.kinematic_chain.root is world.root for goal in goals)


def test_the_grasp_candidate_preserves_the_calibrated_tool_pose(transfer_plan):
    demo, plan = transfer_plan
    pickup, _ = plan.nodes
    reach = pickup.children[0].children[0]
    approach = reach.children[0].goal_pose
    grasp = reach.children[-1].goal_pose
    orientation = demo.tool_orientation.to_np()
    expected = Pose3Dimensional.from_xyz_quaternion(
        pos_z=demo.laboratory.vessels.grasp_height,
        quat_x=orientation[0],
        quat_y=orientation[1],
        quat_z=orientation[2],
        quat_w=orientation[3],
        reference_frame=demo.observation.body,
    )
    np.testing.assert_allclose(grasp.to_np(), expected.to_np(), atol=1e-12)
    expected_approach = expected.to_np().copy()
    expected_approach[:3, 3] -= (
        demo.laboratory.vessels.outer_radius + demo.approach_margin
    ) * expected_approach[:3, 0]
    np.testing.assert_allclose(approach.to_np(), expected_approach, atol=1e-12)
    poses = pickup.grasp_pose_sequence(
        reference_T_grasp=pickup.grasp_candidate.grasp_pose,
        end_effector=pickup.arm.end_effector,
        grasp_candidate=pickup.grasp_candidate,
    )
    np.testing.assert_allclose(
        poses.retreat.to_np()[:3, 3] - poses.grasp.to_np()[:3, 3],
        [0, 0, demo.lift],
        atol=1e-12,
    )


def test_a_vessel_taken_from_the_rack_is_moved_by_the_tools_position_only(
    transfer_plan,
):
    _, plan = transfer_plan
    pickup, placing = plan.nodes
    lift = pickup.children[-1]
    carry, *_, retract = placing.children
    for step in (lift, carry, retract):
        assert isinstance(step, Parallel)
        assert isinstance(step.children[0], CartesianPosition)


def test_an_unexecuted_plan_is_not_accepted(laboratory_bundle):
    demo = VesselTransferDemo.at_the_bench(laboratory_bundle)
    context = demo.build_context(demo.build_world())
    demo.build_plan(context)
    with pytest.raises(TaskFailed):
        demo.require_success(context)


@pytest.mark.parametrize("status", [LifeCycleValue.NOT_STARTED, LifeCycleValue.FAILED])
def test_one_unfinished_action_refuses_success(transfer_plan, status):
    demo, plan = transfer_plan
    actions = [node for node in plan.descendants if isinstance(node, Action)]
    assert actions
    for action in actions:
        set_life_cycle(action, LifeCycleValue.SUCCEEDED)
    try:
        demo.require_success(demo.observation.context)
        set_life_cycle(actions[-1], status)
        with pytest.raises(TaskFailed):
            demo.require_success(demo.observation.context)
    finally:
        for action in actions:
            set_life_cycle(action, LifeCycleValue.NOT_STARTED)
