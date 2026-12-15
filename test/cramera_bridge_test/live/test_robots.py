"""
Robots of the live world: listing, selecting and moving their hands.
"""

from __future__ import annotations

import threading
import time

import numpy
import pytest

from cramera_bridge.exceptions import (
    TeleoperationUnavailable,
    UnknownArm,
    UnknownRobot,
)
from cramera_bridge.live.publisher import LivePublisher
from cramera_bridge.live.teleoperation import (
    MAXIMUM_STEP_METRES,
    SOLVED_TOLERANCE,
    TICKS_PER_SECOND,
    ArmChain,
    ServoedArm,
)
from cramera_bridge.robots import RobotRoster
from cramera_protocol.geometry import Vector3
from cramera_protocol.live import Capability
from cramera_protocol.live_messages import RobotSelection, TeleoperationRequest
from semantic_digital_twin.datastructures.definitions import GripperState

from ..dataset.worlds import RobotWorld

# %% fixtures


@pytest.fixture
def fresh_robot() -> RobotWorld:
    """
    :return: A PR2 world the test may move.
    """
    return RobotWorld.build()


@pytest.fixture
def robot_publisher(fresh_robot, locations) -> LivePublisher:
    """
    :return: A publisher attached to the PR2 world.
    """
    publisher = LivePublisher(locations=locations)
    publisher.attach(fresh_robot.world)
    return publisher


# %% robots


def test_the_robot_is_listed_and_selected(robot_publisher, fresh_robot):
    roster = robot_publisher.robots()
    identifier = RobotRoster.identifier(fresh_robot.robot)
    assert [robot.identifier for robot in roster.robots] == [identifier]
    assert roster.active_identifier == identifier
    assert robot_publisher.current_state().base is not None
    assert Capability.TELEOPERATION in robot_publisher.info().capabilities
    assert Capability.ROBOT_SELECTION not in robot_publisher.info().capabilities


def test_selecting_the_selected_robot_changes_nothing(robot_publisher, fresh_robot):
    identifier = RobotRoster.identifier(fresh_robot.robot)
    roster = robot_publisher.select_robot(RobotSelection(identifier=identifier))
    assert roster.active_identifier == identifier


def test_an_unknown_robot_cannot_be_selected(robot_publisher):
    with pytest.raises(UnknownRobot):
        robot_publisher.select_robot(RobotSelection(identifier="nobody"))


# %% hands


def left_arm_name(fresh_robot: RobotWorld) -> str:
    """
    :return: The name of the PR2's left arm annotation.
    """
    return str(fresh_robot.robot.get_left_arm_if_specified().name)


def test_a_hand_moves_one_bounded_step_towards_its_target(fresh_robot):
    arm = ServoedArm(fresh_robot.world, fresh_robot.robot.get_left_arm_if_specified())
    start = numpy.asarray(arm.tool_pose().position)
    request = TeleoperationRequest(
        arm=left_arm_name(fresh_robot), position=Vector3(-1.0, 0.0, 0.0)
    )
    assert arm.step_towards(request) is True
    fresh_robot.world.notify_state_change()
    moved = numpy.linalg.norm(numpy.asarray(arm.tool_pose().position) - start)
    assert 0 < moved <= MAXIMUM_STEP_METRES + 1e-3


def test_an_unreachable_step_leaves_the_arm(fresh_robot):
    arm = ServoedArm(fresh_robot.world, fresh_robot.robot.get_left_arm_if_specified())
    start = arm.tool_pose()
    request = TeleoperationRequest(
        arm=left_arm_name(fresh_robot), position=Vector3(1.0, 0.0, 0.0)
    )
    assert arm.step_towards(request) is False
    assert arm.tool_pose() == start


# %% joint limits

ELBOW = "l_elbow_flex_joint"
"""
The PR2's left elbow, which starts stretched out to its limit.
"""

SIDEWAYS_STEP = (0.0, MAXIMUM_STEP_METRES, 0.0)
"""
A step of the left hand to the left, which the stretched-out arm takes by bending its
elbow past that limit when nothing holds it.
"""

DOWNWARD_STEP = (0.0, 0.0, -MAXIMUM_STEP_METRES)
"""
A step of the left hand down, which the arm takes by bending its elbow further.
"""

BEYOND_LIMIT = 0.1
"""
How far the elbow is set beyond its limit, in radians.
"""


def left_arm_chain(fresh_robot: RobotWorld) -> ArmChain:
    """
    :return: The joints of the PR2's left arm.
    """
    return ArmChain(fresh_robot.world, fresh_robot.robot.get_left_arm_if_specified())


def elbow_of(chain: ArmChain) -> int:
    """
    :return: Where the elbow is among the chain's degrees of freedom.
    """
    return next(
        index
        for index, degree_of_freedom in enumerate(chain.degrees_of_freedom)
        if degree_of_freedom.name.name == ELBOW
    )


def stepped(chain: ArmChain, step) -> numpy.ndarray:
    """
    :return: The tool frame's pose in the arm's root frame, moved by a step.
    """
    target = chain.pose(chain.positions())
    target[:3, 3] += step
    return target


def solved(chain: ArmChain, target: numpy.ndarray) -> numpy.ndarray:
    """
    :return: The chain's positions reaching the target, which the solve must reach.
    """
    solution = chain.solve(target)
    assert solution is not None
    positions = numpy.array(list(solution.values()))
    reached = chain.pose(positions)[:3, 3]
    assert numpy.linalg.norm(reached - target[:3, 3]) < SOLVED_TOLERANCE
    return positions


def test_a_step_pushing_a_joint_past_its_limit_stops_it_at_the_limit(
    fresh_robot, monkeypatch
):
    chain = left_arm_chain(fresh_robot)
    elbow = elbow_of(chain)
    lower, upper = chain.limits()
    assert chain.positions()[elbow] == upper[elbow]
    target = stepped(chain, SIDEWAYS_STEP)
    unlimited = left_arm_chain(fresh_robot)
    unbounded = numpy.full(len(lower), numpy.inf)
    monkeypatch.setattr(unlimited, "limits", lambda: (-unbounded, unbounded))
    assert solved(unlimited, target)[elbow] > upper[elbow]
    positions = solved(chain, target)
    assert numpy.all(lower <= positions) and numpy.all(positions <= upper)
    assert positions[elbow] == pytest.approx(upper[elbow])


def test_a_joint_beyond_its_limit_only_moves_back(fresh_robot):
    chain = left_arm_chain(fresh_robot)
    elbow = elbow_of(chain)
    lower, upper = chain.limits()
    beyond = upper[elbow] + BEYOND_LIMIT
    fresh_robot.world.state[chain.degrees_of_freedom[elbow].id].position = beyond
    fresh_robot.world.notify_state_change()
    pushed = solved(chain, stepped(chain, SIDEWAYS_STEP))
    moved_back = solved(chain, stepped(chain, DOWNWARD_STEP))
    for positions in (pushed, moved_back):
        others = numpy.arange(len(positions)) != elbow
        assert numpy.all(lower[others] <= positions[others])
        assert numpy.all(positions[others] <= upper[others])
    assert pushed[elbow] == pytest.approx(beyond)
    assert lower[elbow] <= moved_back[elbow] < beyond - SOLVED_TOLERANCE


def test_the_gripper_opens_between_its_joint_states(fresh_robot):
    arm = ServoedArm(fresh_robot.world, fresh_robot.robot.get_left_arm_if_specified())
    end_effector = arm.arm.end_effector
    opened = end_effector.get_joint_state_by_type(state_type=GripperState.OPEN)
    assert arm.open_gripper(1.0) is True
    assert [connection.position for connection in opened.connections] == pytest.approx(
        opened.target_values
    )


def test_the_driver_thread_is_owned_and_joined(fresh_robot, robot_publisher):
    request = TeleoperationRequest(
        arm=left_arm_name(fresh_robot), position=Vector3(0.0, 0.0, 0.5), gripper=0.5
    )
    robot_publisher.teleoperate(request)
    driver = robot_publisher.teleoperation
    thread = driver.thread
    assert driver.servo() is True
    robot_publisher.stop_teleoperation()
    assert not thread.is_alive()
    assert driver.thread is None


def test_hand_control_needs_a_known_arm_and_an_idle_world(fresh_robot, robot_publisher):
    with pytest.raises(UnknownArm):
        robot_publisher.teleoperate(
            TeleoperationRequest(arm="tail", position=Vector3(0, 0, 0))
        )
    robot_publisher.activity.tick()
    with pytest.raises(TeleoperationUnavailable):
        robot_publisher.teleoperate(
            TeleoperationRequest(
                arm=left_arm_name(fresh_robot), position=Vector3(0, 0, 0)
            )
        )


def test_hand_control_needs_a_robot(publisher):
    with pytest.raises(TeleoperationUnavailable):
        publisher.teleoperate(
            TeleoperationRequest(arm="any", position=Vector3(0, 0, 0))
        )


# %% hand control alongside other threads

WAITED_TICKS = 5
"""
How many driver periods a test waits for the driver to act.
"""


def left_arm_positions(fresh_robot: RobotWorld) -> list:
    """
    :return: The joint values of the PR2's left arm.
    """
    arm = fresh_robot.robot.get_left_arm_if_specified()
    return [
        connection.position
        for connection in fresh_robot.world.connections
        if connection.child in arm.bodies and connection.dofs
    ]


def wait_ticks(count: int = WAITED_TICKS) -> None:
    """
    Let the driver thread run for a number of its periods.
    """
    time.sleep(count / TICKS_PER_SECOND)


def test_a_hand_at_its_target_writes_nothing(fresh_robot):
    arm = ServoedArm(fresh_robot.world, fresh_robot.robot.get_left_arm_if_specified())
    request = TeleoperationRequest(
        arm=left_arm_name(fresh_robot), position=Vector3(0.0, 0.0, 0.0)
    )
    assert arm.step_towards(request) is False


def test_an_open_gripper_is_not_written_again(fresh_robot):
    arm = ServoedArm(fresh_robot.world, fresh_robot.robot.get_left_arm_if_specified())
    arm.open_gripper(1.0)
    assert arm.open_gripper(1.0) is False


def test_the_driver_waits_while_another_thread_holds_the_world(
    fresh_robot, robot_publisher
):
    robot_publisher.teleoperate(
        TeleoperationRequest(
            arm=left_arm_name(fresh_robot), position=Vector3(-1.0, 0.0, 0.0)
        )
    )
    held: list = []

    def hold_world() -> None:
        # the publisher's lock holds the world's own, so only this thread reads it
        with robot_publisher.world_lock:
            held.append(left_arm_positions(fresh_robot))
            wait_ticks()
            held.append(left_arm_positions(fresh_robot))

    holder = threading.Thread(target=hold_world)
    holder.start()
    holder.join()
    held_before, held_after = held
    wait_ticks()
    released_after = left_arm_positions(fresh_robot)
    robot_publisher.stop_teleoperation()
    assert held_after == held_before
    assert released_after != held_before


def test_stopping_while_holding_the_world_does_not_wait_for_the_driver(
    fresh_robot, robot_publisher
):
    robot_publisher.teleoperate(
        TeleoperationRequest(
            arm=left_arm_name(fresh_robot), position=Vector3(-1.0, 0.0, 0.0)
        )
    )
    thread = robot_publisher.teleoperation.thread
    with robot_publisher.world_lock:
        robot_publisher.stop_teleoperation()
    assert not thread.is_alive()
