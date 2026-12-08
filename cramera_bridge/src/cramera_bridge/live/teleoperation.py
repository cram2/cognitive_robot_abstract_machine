"""
Moving a robot's hand from the viewer while no plan moves the robot.

A driver thread servos each commanded arm's tool frame towards its target: every tick it
moves the target a bounded step from where the tool is, solves the inverse kinematics of
that near pose and writes the joint values. A target the arm cannot reach leaves the arm
where it is for that tick.

The inverse kinematics is solved here, by damped least squares within the joints'
limits, as CRAM offers no solver of its own.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation
from typing_extensions import TYPE_CHECKING, Dict, List, Optional, Tuple

from cramera_bridge.exceptions import (
    TeleoperationStillRunning,
    TeleoperationUnavailable,
)
from cramera_bridge.geometry import NumericPose
from cramera_bridge.live.activity import SimulationActivity
from cramera_bridge.live.world_lock import WorldFirstLock
from cramera_bridge.robots import RobotParts
from cramera_protocol.live_messages import TeleoperationRequest
from krrood.symbolic_math.symbolic_math import CompiledFunction, VariableParameters
from semantic_digital_twin.datastructures.definitions import GripperState

if TYPE_CHECKING:
    from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.degree_of_freedom import (
        DegreeOfFreedom,
    )

TICKS_PER_SECOND = 30.0
"""
How often the driver servos the arms.
"""

MAXIMUM_STEP_METRES = 0.03
"""
How far a tool frame moves per tick: near enough for each solve to converge, about one
metre per second at :data:`TICKS_PER_SECOND`.
"""

WORKSPACE_HALF_EXTENT_METRES = 0.2
"""
How far a target may lie from where the tool frame stood when hand control started,
along each axis of the arm's root frame; the request's coordinates from -1 to 1 span
this box.
"""

INVERSE_KINEMATICS_ITERATIONS = 60
"""
The iterations one solve may take; a near step converges in far fewer.
"""

SOLVED_TOLERANCE = 1e-3
"""
How near the tool frame must come to a stepped target for the solve to count, in metres
and in radians.
"""

DAMPING = 1e-3
"""
How strongly a solve's iteration keeps the joints where they are, which keeps it stable
where the arm is stretched out.
"""

LARGEST_JOINT_STEP = 0.1
"""
How far one iteration may move a joint, in radians or metres.
"""

SMALLEST_JOINT_STEP = 1e-9
"""
An iteration moving the joints less than this, in radians or metres, ends the solve, as
the arm has come as near as it can.
"""

STOP_TIMEOUT_SECONDS = 2.0
"""
How long stopping waits for the driver thread.
"""

REACHED_TOLERANCE_METRES = 1e-4
"""
How near the tool frame must be to its target to count as there, so a hand at rest
writes nothing.
"""

GRIPPER_TOLERANCE = 1e-6
"""
How near a gripper joint must be to its commanded value to count as there.
"""

DRIVER_THREAD_NAME = "cramera-teleoperation"
"""
The name of the driver thread.
"""

# %% inverse kinematics


@dataclass
class ArmChain:
    """
    The joints between an arm's root and its tool frame, which a near tool pose is
    solved for.
    """

    world: World
    """
    The world.
    """

    arm: Arm
    """
    The arm's annotation.
    """

    degrees_of_freedom: List[DegreeOfFreedom] = field(init=False)
    """
    The degrees of freedom moving the tool frame relative to the arm's root.
    """

    forward_kinematics: CompiledFunction = field(init=False)
    """
    The tool frame's pose in the arm's root frame, of the positions of
    :attr:`degrees_of_freedom`.
    """

    pose_derivatives: CompiledFunction = field(init=False)
    """
    How each entry of :attr:`forward_kinematics` follows each of
    :attr:`degrees_of_freedom`, of their positions: a row per entry of the pose, its
    columns one after another, and a column per degree of freedom.
    """

    def __post_init__(self) -> None:
        tip = self.arm.end_effector.tool_frame
        self.degrees_of_freedom = [
            degree_of_freedom
            for connection in self.world.compute_chain_of_connections(
                root=self.arm.root, tip=tip
            )
            for degree_of_freedom in connection.active_dofs
        ]
        pose = self.world.compose_forward_kinematics_expression(
            root=self.arm.root, tip=tip
        )
        positions = [
            degree_of_freedom.variables.position
            for degree_of_freedom in self.degrees_of_freedom
        ]
        parameters = VariableParameters.from_lists(positions)
        self.forward_kinematics = pose.compile(parameters=parameters)
        self.pose_derivatives = pose.jacobian(variables=positions).compile(
            parameters=parameters
        )

    def positions(self) -> numpy.ndarray:
        """
        :return: The positions of :attr:`degrees_of_freedom` in the world.
        """
        return numpy.array(
            [
                self.world.state[degree_of_freedom.id].position
                for degree_of_freedom in self.degrees_of_freedom
            ]
        )

    def limits(self) -> Tuple[numpy.ndarray, numpy.ndarray]:
        """
        :return: The lower and upper position limits of :attr:`degrees_of_freedom`,
            infinite where a joint has none.
        """
        lower = [
            degree_of_freedom.limits.lower.position
            for degree_of_freedom in self.degrees_of_freedom
        ]
        upper = [
            degree_of_freedom.limits.upper.position
            for degree_of_freedom in self.degrees_of_freedom
        ]
        return (
            numpy.array([-numpy.inf if value is None else value for value in lower]),
            numpy.array([numpy.inf if value is None else value for value in upper]),
        )

    def pose(self, positions: numpy.ndarray) -> numpy.ndarray:
        """
        :param positions: Positions of :attr:`degrees_of_freedom`.
        :return: The tool frame's pose in the arm's root frame there.
        """
        return numpy.array(self.forward_kinematics(positions.astype(float)), copy=True)

    @staticmethod
    def error(target: numpy.ndarray, pose: numpy.ndarray) -> numpy.ndarray:
        """
        :param target: The pose to reach.
        :param pose: The pose reached.
        :return: The translation and the rotation vector from the reached pose to the
            target, in the arm's root frame.
        """
        rotation = Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T)
        return numpy.concatenate([target[:3, 3] - pose[:3, 3], rotation.as_rotvec()])

    def jacobian(self, positions: numpy.ndarray, pose: numpy.ndarray) -> numpy.ndarray:
        """
        :param positions: Positions of :attr:`degrees_of_freedom`.
        :param pose: The tool frame's pose there.
        :return: How the tool frame's translation and rotation follow each degree of
            freedom there, a column each: the derivative of its position, then that of
            its rotation times the rotation's transpose, a skew-symmetric matrix read as
            the vector it turns about.
        """
        derivatives = numpy.asarray(
            self.pose_derivatives(positions.astype(float))
        ).reshape(4, 4, len(positions), order="F")
        turning = numpy.einsum("ikj,lk->ilj", derivatives[:3, :3], pose[:3, :3])
        return numpy.vstack(
            [derivatives[:3, 3], turning[2, 1], turning[0, 2], turning[1, 0]]
        )

    def solve(self, target: numpy.ndarray) -> Optional[Dict[DegreeOfFreedom, float]]:
        """
        Iterate damped least squares steps from the world's positions, each within the
        joints' limits; a joint the world holds beyond a limit may only move back.

        :param target: The tool frame's pose to reach, in the arm's root frame.
        :return: The positions reaching it, or None when the arm cannot come within
            :data:`SOLVED_TOLERANCE` of it.
        """
        positions = self.positions()
        lower, upper = self.limits()
        lower, upper = numpy.minimum(lower, positions), numpy.maximum(upper, positions)
        count = len(positions)
        for _ in range(INVERSE_KINEMATICS_ITERATIONS):
            pose = self.pose(positions)
            error = self.error(target, pose)
            if (
                numpy.linalg.norm(error[:3]) < SOLVED_TOLERANCE
                and numpy.linalg.norm(error[3:]) < SOLVED_TOLERANCE
            ):
                return dict(zip(self.degrees_of_freedom, positions))
            step = lsq_linear(
                numpy.vstack(
                    [self.jacobian(positions, pose), DAMPING * numpy.eye(count)]
                ),
                numpy.concatenate([error, numpy.zeros(count)]),
                bounds=(
                    numpy.maximum(lower - positions, -LARGEST_JOINT_STEP),
                    numpy.minimum(upper - positions, LARGEST_JOINT_STEP),
                ),
                # exact for an arm's few joints, and several times faster than the
                # default method, which a solve that starts where the arm is stretched
                # out, as the PR2's arms are, runs dozens of times
                method="bvls",
            ).x
            if numpy.linalg.norm(step) < SMALLEST_JOINT_STEP:
                return None
            positions = numpy.clip(positions + step, lower, upper)
        return None


# %% one arm


@dataclass
class ServoedArm:
    """
    One arm under hand control: its chain, the box its targets span and its gripper.
    """

    world: World
    """
    The world.
    """

    arm: Arm
    """
    The arm's annotation.
    """

    centre: numpy.ndarray = field(init=False)
    """
    Where the tool frame stood in the arm's root frame when hand control started.
    """

    orientation: Tuple[float, float, float, float] = field(init=False)
    """
    The tool frame's orientation then, held while the hand moves.
    """

    chain: ArmChain = field(init=False)
    """
    The joints the hand moves.
    """

    def __post_init__(self) -> None:
        pose = self.tool_pose()
        self.centre = numpy.asarray(pose.position)
        self.orientation = pose.quaternion
        self.chain = ArmChain(self.world, self.arm)

    def tool_pose(self) -> NumericPose:
        """
        :return: The tool frame's pose in the arm's root frame.
        """
        return NumericPose.of_matrix(
            self.world.compute_forward_kinematics_np(
                root=self.arm.root, tip=self.arm.end_effector.tool_frame
            )
        )

    def step_towards(self, request: TeleoperationRequest) -> bool:
        """
        Move the tool frame one bounded step towards the request's target.

        :param request: The newest target of the arm.
        :return: Whether joint values were written; a tool frame at its target is left
            alone.
        """
        goal = self.centre + numpy.asarray(request.position.to_json()) * (
            WORKSPACE_HALF_EXTENT_METRES
        )
        current = numpy.asarray(self.tool_pose().position)
        step = goal - current
        distance = float(numpy.linalg.norm(step))
        if distance <= REACHED_TOLERANCE_METRES:
            return False
        if distance > MAXIMUM_STEP_METRES:
            step = step / distance * MAXIMUM_STEP_METRES
        target = numpy.eye(4)
        target[:3, :3] = Rotation.from_quat(self.orientation).as_matrix()
        target[:3, 3] = current + step
        # an unreachable step is an expected outcome of hand control; the arm then keeps
        # its pose for this tick
        solution = self.chain.solve(target)
        if solution is None:
            return False
        for degree_of_freedom, value in solution.items():
            self.world.state[degree_of_freedom.id].position = value
        return True

    def open_gripper(self, opening: float) -> bool:
        """
        :param opening: How far the gripper opens, from 0 closed to 1 open.
        :return: Whether joint values were written: the end effector must define open
            and closed joint states, and a gripper already at the opening is left
            alone.
        """
        end_effector = self.arm.end_effector
        if not (
            end_effector.has_joint_state_of_type(state_type=GripperState.OPEN)
            and end_effector.has_joint_state_of_type(state_type=GripperState.CLOSE)
        ):
            return False
        opened = end_effector.get_joint_state_by_type(state_type=GripperState.OPEN)
        closed = end_effector.get_joint_state_by_type(state_type=GripperState.CLOSE)
        closed_values = {
            connection: value
            for connection, value in zip(closed.connections, closed.target_values)
        }
        commanded = [
            (
                connection,
                closed_values.get(connection, open_value)
                + opening * (open_value - closed_values.get(connection, open_value)),
            )
            for connection, open_value in zip(opened.connections, opened.target_values)
        ]
        if all(
            abs(connection.position - value) <= GRIPPER_TOLERANCE
            for connection, value in commanded
        ):
            return False
        for connection, value in commanded:
            connection.position = value
        return True


# %% driver


@dataclass
class TeleoperationDriver:
    """
    Servos the arms of one robot towards the newest targets on a thread it owns.

    The driver writes the world only while it holds the publisher's world lock, so a
    request answered under that lock sees the world unchanged.
    """

    world: World
    """
    The world.
    """

    robot: AbstractRobot
    """
    The robot whose arms are moved.
    """

    activity: SimulationActivity
    """
    Tells whether a plan moves the robot, in which case the driver stands aside.
    """

    world_lock: WorldFirstLock
    """
    The publisher's lock every reader and writer of the world holds, which takes the
    world's own lock first.
    """

    targets: Dict[str, TeleoperationRequest] = field(default_factory=dict, init=False)
    """
    The newest target per arm name.
    """

    arms: Dict[str, ServoedArm] = field(default_factory=dict, init=False)
    """
    The arms under hand control by name.
    """

    thread: Optional[threading.Thread] = field(default=None, init=False)
    """
    The driver thread while it runs.
    """

    stopping: threading.Event = field(default_factory=threading.Event, init=False)
    """
    Set when the current driver thread is to end; each thread gets its own, so a thread
    stopped while it was busy never runs on beside its successor.
    """

    lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    """
    Guards :attr:`targets`, :attr:`arms`, :attr:`thread` and :attr:`stopping`.
    """

    def submit(self, request: TeleoperationRequest) -> None:
        """
        Take the newest target of an arm and run the driver.

        :param request: The target.
        :raises UnknownArm: When the robot has no arm of the request's name.
        :raises TeleoperationUnavailable: While a plan moves the robot.
        """
        if self.activity.is_busy():
            raise TeleoperationUnavailable("a plan is moving the robot")
        with self.world_lock:
            arm = RobotParts(self.world, self.robot).arm_named(request.arm)
            with self.lock:
                if request.arm not in self.arms:
                    self.arms[request.arm] = ServoedArm(self.world, arm)
                self.targets[request.arm] = request
                if self.thread is None:
                    self.stopping = threading.Event()
                    self.thread = threading.Thread(
                        target=self.run,
                        args=(self.stopping,),
                        name=DRIVER_THREAD_NAME,
                        daemon=True,
                    )
                    self.thread.start()

    def run(self, stopping: threading.Event) -> None:
        """
        Servo the arms until the driver stops; a tick waiting longer than one period for
        the world is skipped, so stopping never waits on a thread that holds it.

        :param stopping: Set when this thread is to end.
        """
        period = 1.0 / TICKS_PER_SECOND
        while not stopping.wait(period):
            if self.activity.is_busy() or not self.world_lock.acquire(timeout=period):
                continue
            try:
                if not stopping.is_set():
                    self.servo()
            finally:
                self.world_lock.release()

    def servo(self) -> bool:
        """
        Step every commanded arm towards its target and announce the new state once; the
        caller holds the world lock.

        :return: Whether joint values were written.
        """
        with self.lock:
            commanded = [
                (self.arms[name], request) for name, request in self.targets.items()
            ]
        written = False
        for arm, request in commanded:
            if request.gripper is not None:
                written = arm.open_gripper(request.gripper) or written
            written = arm.step_towards(request) or written
        if written:
            self.world.notify_state_change()
        return written

    def stop(self) -> None:
        """
        Stop the driver; the arms keep their poses.

        :raises TeleoperationStillRunning: When the thread does not end in time.
        """
        with self.lock:
            self.stopping.set()
            thread, self.thread = self.thread, None
            self.targets.clear()
            self.arms.clear()
        if thread is None or thread is threading.current_thread():
            return
        thread.join(timeout=STOP_TIMEOUT_SECONDS)
        if thread.is_alive():
            raise TeleoperationStillRunning()
