"""
Tests of watching a two-finger gripper keep an object between its fingertips.
"""

from __future__ import annotations

import pytest

from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.exceptions import ObjectDroppedError
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.monitors.grasp_monitors import StillGrasping
from giskardpy.motion_statechart.tasks.gripper import (
    MoveFingers,
    MoveFingersToJointState,
    MoveGripper,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.robot_part_mixins import HasTwoFingers
from semantic_digital_twin.world import World

# %% helpers


def _left_gripper(world: World) -> HasTwoFingers:
    """
    :return: The end effector of the left arm of the robot in ``world``.
    """
    return world.get_semantic_annotations_by_type(PR2)[0].left_arm.end_effector


def _executor(world: World) -> StatechartExecutor:
    """
    :return: An executor driving the robot in ``world`` kinematically.
    """
    return StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )


def _stand_fingertips_apart(gripper: HasTwoFingers, width: float) -> None:
    """
    Close the fingertips of ``gripper`` onto an object ``width`` wide.
    """
    executor = _executor(gripper._world)
    goal = MoveGripper(two_finger_gripper=gripper, width=width)
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=goal)
    statechart.add_node(node=EndMotion.when_true(node=goal))
    executor.compile(statechart=statechart)
    executor.tick_until_end(timeout=500)


def _into_state(
    gripper: HasTwoFingers, state_type: GripperState
) -> MoveFingersToJointState:
    """
    :return: A goal moving the fingers of ``gripper`` into the state of ``state_type``.
    """
    return MoveFingersToJointState(
        goal_state=gripper.get_joint_state_by_type(state_type)
    )


def _watch_while_moving_the_fingers(
    gripper: HasTwoFingers, object_width: float, fingers: MoveFingers
) -> StillGrasping:
    """
    Run ``fingers`` while a monitor watches ``gripper`` grasp an object ``object_width``
    wide.

    :return: The monitor, once the fingers reached their goal.
    """
    executor = _executor(gripper._world)
    still_grasping = StillGrasping(
        two_finger_gripper=gripper, object_width=object_width
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=still_grasping)
    statechart.add_node(node=still_grasping.cancel_motion())
    statechart.add_node(node=fingers)
    statechart.add_node(node=EndMotion.when_true(node=fingers))
    executor.compile(statechart=statechart)
    executor.tick_until_end(timeout=500)
    return still_grasping


# %% losing and releasing the object


def test_fingers_closing_past_the_object_cancel_the_motion_as_dropped(
    pr2_world_state_reset,
) -> None:
    """
    The fingers close on an object, then close fully, which they could not with the
    object between them: it has left the gripper.
    """
    gripper = _left_gripper(pr2_world_state_reset)
    object_width = gripper.separation_when_open / 2
    _stand_fingertips_apart(gripper, object_width)

    with pytest.raises(ObjectDroppedError):
        _watch_while_moving_the_fingers(
            gripper, object_width, _into_state(gripper, GripperState.CLOSE)
        )


def test_fingers_opening_wider_than_the_object_end_the_watch_as_released(
    pr2_world_state_reset,
) -> None:
    """
    The fingers close on an object, then open fully, which lets it go.
    """
    gripper = _left_gripper(pr2_world_state_reset)
    object_width = gripper.separation_when_open / 2
    _stand_fingertips_apart(gripper, object_width)

    still_grasping = _watch_while_moving_the_fingers(
        gripper, object_width, _into_state(gripper, GripperState.OPEN)
    )

    assert still_grasping.life_cycle_state == LifeCycleValue.SUCCEEDED


def test_fingers_keeping_the_objects_width_raise_no_alarm(
    pr2_world_state_reset,
) -> None:
    """
    The fingers stay closed on the object, neither past it nor opened.
    """
    gripper = _left_gripper(pr2_world_state_reset)
    object_width = gripper.separation_when_open / 2
    _stand_fingertips_apart(gripper, object_width)

    still_grasping = _watch_while_moving_the_fingers(
        gripper,
        object_width,
        MoveGripper(two_finger_gripper=gripper, width=object_width),
    )

    assert still_grasping.life_cycle_state == LifeCycleValue.RUNNING
