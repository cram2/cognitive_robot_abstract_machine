"""
Build the PR2 laboratory workflow's plan without executing robot motion.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from cramera_bridge.exceptions import TaskFailed
from cramera_bridge.laboratory.grasping import PadContactClosing, VesselReachAction
from cramera_bridge.laboratory.mobility import DriveAction, MechanismAction
from cramera_bridge.laboratory.workflow import LaboratoryWorkflowDemo, Station
from cramph.composites import Parallel
from giskardpy.motion_statechart.graph_node import Task
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPose,
    CartesianPosition,
    HoldPose,
)
from giskardpy.motion_statechart.tasks.gripper import MoveFingers

from .expanded_plans import expanded_plan


@pytest.fixture(scope="module")
def workflow_plan(laboratory_bundle):
    """
    :return: The workflow, its context and its expanded native plan at the authored
        start state.
    """
    demo = LaboratoryWorkflowDemo.at_the_bench(laboratory_bundle)
    context, plan = expanded_plan(demo)
    return demo, context, plan


def of_type(node, node_type):
    """
    :param node: A plan node.
    :param node_type: A node class.
    :return: The nodes of that class below the node, in execution order.
    """
    return [each for each in node.descendants if isinstance(each, node_type)]


def holds_base(node, base):
    """
    :param node: A plan node.
    :param base: The robot's base.
    :return: Whether the node holds the base where it stands.
    """
    return isinstance(node, HoldPose) and node.kinematic_chain.tip is base


def holds_base_throughout(node, base):
    """
    :param node: A plan node.
    :param base: The robot's base.
    :return: Whether the node holds the base for as long as it runs: it holds the base
        itself, or it runs its nodes at once and one of them holds the base throughout.
    """
    return holds_base(node, base) or (
        isinstance(node, Parallel)
        and any(holds_base_throughout(child, base) for child in node.children)
    )


def tool_goals(node):
    """
    :param node: A plan node.
    :return: The tool goals below the node keeping the tool's orientation, in
        execution order.
    """
    return of_type(node, CartesianPose)


def expected_placements(demo, context):
    """
    :return: The vessel each placing of the workflow sets down, where its bottom ends
        and the station it ends at, from the bench's starting slots and the workflow's
        moves.
    """
    world = context.world
    occupied = {
        placement.slot: placement.key for placement in demo.laboratory.bench.tubes
    }
    placements = []
    for move in demo.moves:
        key = occupied.pop(move.source)
        if move.target.station is Station.RACK:
            occupied[move.target.identifier] = key
        placements.append(
            (key, move.target.pose(demo.laboratory, world), move.target.station)
        )
    return placements


def test_every_vessel_is_set_down_where_the_workflow_takes_it(workflow_plan):
    demo, context, plan = workflow_plan
    world = context.world
    placings = of_type(plan, PlaceAction)
    expected = expected_placements(demo, context)
    assert [placing.graspable.root.name.name for placing in placings] == [
        key for key, _, _ in expected
    ]
    for placing, (_, target, _) in zip(placings, expected):
        np.testing.assert_allclose(
            world.transform(
                spatial_object=placing.goal_pose, target_frame=world.root
            ).to_np(),
            world.transform(spatial_object=target, target_frame=world.root).to_np(),
            atol=1e-12,
        )


def test_the_workflow_fills_the_refrigerator_and_the_centrifuge(workflow_plan):
    demo, _, _ = workflow_plan
    assert {move.target.station for move in demo.moves} == set(Station)


def test_the_centrifuge_is_loaded_with_opposite_pairs(workflow_plan):
    demo, _, _ = workflow_plan
    opposite = {
        slot.identifier: slot.opposite
        for slot in demo.laboratory.bench.centrifuge.slots
    }
    loaded = {
        move.target.identifier
        for move in demo.moves
        if move.target.station is Station.CENTRIFUGE
    }
    assert loaded
    assert {opposite[holder] for holder in loaded} == loaded


def test_every_vessel_set_down_was_picked_up_by_the_pickup_before(workflow_plan):
    _, _, plan = workflow_plan
    picked = [
        pickup.grasp_candidate.graspable.root for pickup in of_type(plan, PickUpAction)
    ]
    placed = [placing.graspable.root for placing in of_type(plan, PlaceAction)]
    assert picked == placed


def test_each_grasp_approaches_the_way_its_target_opens(workflow_plan):
    demo, context, plan = workflow_plan
    world = context.world
    tilt = {
        Station.RACK: 0.0,
        Station.CENTRIFUGE: demo.loading_tilt,
        Station.REFRIGERATOR: math.pi / 2,
    }
    pickups = of_type(plan, PickUpAction)
    for pickup, (_, _, station) in zip(
        pickups, expected_placements(demo, context), strict=True
    ):
        approach = tool_goals(pickup)[0].goal_pose
        rotation = world.transform(
            spatial_object=approach, target_frame=world.root
        ).to_np()
        axis = rotation[:3, 0]
        assert np.arccos(np.clip(-axis[2], -1.0, 1.0)) == pytest.approx(
            tilt[station], abs=1e-6
        )
        assert axis[1] >= -1e-9


def test_a_vessel_going_into_an_instrument_is_lifted_upright(workflow_plan):
    demo, context, plan = workflow_plan
    pickups = of_type(plan, PickUpAction)
    for pickup, (_, _, station) in zip(
        pickups, expected_placements(demo, context), strict=True
    ):
        lift = pickup.children[-1]
        if station is Station.RACK:
            assert isinstance(lift.children[0], CartesianPosition)
        else:
            assert isinstance(lift, CartesianPose)


def test_a_vessel_going_into_an_instrument_is_taken_with_both_pads_clear(
    workflow_plan,
):
    demo, context, plan = workflow_plan
    pickups = of_type(plan, PickUpAction)
    for pickup, (_, _, station) in zip(
        pickups, expected_placements(demo, context), strict=True
    ):
        if station is Station.RACK:
            continue
        [reach] = of_type(pickup, VesselReachAction)
        pre_approach, approach = tool_goals(reach)
        assert approach.position_threshold < demo.pad_clearance
        assert pre_approach.position_threshold >= demo.position_tolerance


def test_the_fingers_close_on_a_vessel_with_the_tool_held(workflow_plan):
    _, context, plan = workflow_plan
    tool = context.robot.left_arm.end_effector.tool_frame
    closings = of_type(plan, PadContactClosing)
    assert closings
    for closing in closings:
        assert isinstance(closing.parent_node, Parallel)
        assert any(
            isinstance(node, CartesianPose) and node.kinematic_chain.tip is tool
            for node in closing.parent_node.children
        )


def test_the_fingers_let_go_of_a_vessel_with_the_tool_held(workflow_plan):
    _, context, plan = workflow_plan
    tool = context.robot.left_arm.end_effector.tool_frame
    for placing in of_type(plan, PlaceAction):
        openings = of_type(placing, MoveFingers)
        assert openings
        for opening in openings:
            assert any(
                isinstance(node, CartesianPose) and node.kinematic_chain.tip is tool
                for node in opening.parent_node.children
            )


def test_every_drive_ends_at_a_stand_and_every_other_motion_holds_the_base(
    workflow_plan,
):
    demo, context, plan = workflow_plan
    stands = {
        stand.pose(context.world).to_np().tobytes() for stand in demo.stands(context)
    }
    drives = of_type(plan, DriveAction)
    assert drives
    for drive in drives:
        assert drive.target.to_np().tobytes() in stands
    base = context.robot.root
    motions = [
        motion
        for motion in of_type(plan, Task)
        if not holds_base(motion, base)
        and not any(isinstance(ancestor, DriveAction) for ancestor in motion.path)
    ]
    assert motions
    unheld = [
        (type(Action.enclosing_action_of(node=motion)).__name__, type(motion).__name__)
        for motion in motions
        if not any(holds_base_throughout(ancestor, base) for ancestor in motion.path)
    ]
    assert unheld == []


def test_the_door_and_the_lid_are_opened_and_closed_again(workflow_plan):
    demo, context, plan = workflow_plan
    bench = demo.laboratory.bench
    door = context.world.get_connection_by_name(name=bench.refrigerator.door_joint)
    lid = context.world.get_connection_by_name(name=bench.centrifuge.lid_joint)
    positions = {door: [], lid: []}
    for mechanism in of_type(plan, MechanismAction):
        positions[mechanism.joint].append(mechanism.position)
    assert positions[door] == [demo.door_open, 0.0]
    assert positions[lid] == [demo.lid_pulled, demo.lid_pushed, demo.lid_pulled, 0.0]


def test_an_unexecuted_plan_is_not_accepted(laboratory_bundle):
    demo = LaboratoryWorkflowDemo.at_the_bench(laboratory_bundle)
    context = demo.build_context(demo.build_world())
    demo.build_plan(context)
    with pytest.raises(TaskFailed):
        demo.require_success(context)


def test_every_action_of_the_plan_is_checked(workflow_plan):
    demo, _, plan = workflow_plan
    assert len(demo.action_statuses()) == len(of_type(plan, Action))
