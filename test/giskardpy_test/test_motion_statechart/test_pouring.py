"""
Tests of the tasks that pour from a held container or fill one container from another.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import pytest
from cramph.composites import Parallel
from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.executor import Executor, StatechartExecutor
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.graph_node import EndMotion, Task
from giskardpy.motion_statechart.tasks.align_planes import AlignPlanes
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPose,
)
from giskardpy.motion_statechart.tasks.pouring import (
    FillByTransferTask,
    KeepProjectileInReceiver,
    KeepSourceRimAboveReceiverRim,
    PouringTask,
)
from giskardpy.motion_statechart.weights import DefaultWeights
from giskardpy.qp.qp_controller_config import QPControllerConfig
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.mixins import HasFillLevel
from semantic_digital_twin.specifications.connections import (
    ScrewAxisConnectionSpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.derivatives import DerivativeMap
from semantic_digital_twin.world_description.geometry import Mesh, Scale
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from ...statechart_json_round_trip import StatechartSentThroughJSON
from ..motion_control_context import (
    add_to_statechart_with_motion_control,
    create_context_with_motion_control,
)

# %% shared scene and controller settings


@dataclass(eq=False, kw_only=True)
class PourableContainer(HasFillLevel):
    """
    A container that can be poured from and into.
    """


def record_each_tick(*, task: Task, read: Callable[[], float]) -> list[float]:
    """
    :param task: The task on whose ticks to record.
    :param read: Reads the value to record.
    :return: The list a value is appended to before each tick of `task`.
    """
    history: list[float] = []
    tick = task.on_tick

    def recording_on_tick() -> ObservationStateValue | None:
        """
        Record the value, then tick the task.
        """
        history.append(read())
        return tick()

    task.on_tick = recording_on_tick
    return history


@dataclass(kw_only=True)
class PouringSetup:
    """
    The scene and controller settings the pouring tests share.
    """

    cup_mesh_path: str = "package://iai_objects/objects/jeroen_cup.stl"
    """
    The mesh of the Jeroen cup the robot pours with.
    """

    table_surface_height: float = 0.9
    """
    Height of the table surface in the world, in metres.
    """

    target_frequency: int = 80
    """
    Control frequency the QP runs at, in Hz.
    """

    timeout: int = 4000
    """
    Most control cycles a pour may take in simulation.
    """

    carry_height: float = 0.3
    """
    Height of the left tool above the table when a pour starts, in metres.
    """

    carry_side: float = 0.2
    """
    Sideways position of the left tool in the world when a pour starts, in metres.
    """

    pre_tilt: float = 0.1
    """
    Tilt the held cup starts a pour at, in radians.
    """

    def controller_config(self) -> QPControllerConfig:
        """
        :return: A controller configuration running the QP at
            :attr:`target_frequency`, its horizon derived from the braking time.
        """
        return QPControllerConfig(target_frequency=self.target_frequency)

    def executor(self, *, world: World) -> StatechartExecutor:
        """
        :param world: The world the motion runs in.
        :return: An executor ticking a motion statechart with
            :meth:`controller_config`.
        """
        return StatechartExecutor(
            context=StatechartContext(world=world),
            extensions=[MotionControl(qp_controller_config=self.controller_config())],
        )

    def cup_body(self, *, name: str) -> Body:
        """
        :param name: The name of the body.
        :return: A body with the Jeroen cup mesh as geometry.
        """
        mesh = Mesh(
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(),
            filename=self.cup_mesh_path,
        )
        return Body.from_shape_collection(
            shape_collection=ShapeCollection(shapes=[mesh]),
            name=PrefixedName(name=name),
        )

    def move_left_tool_upright(self, *, world: World, left_tool_frame: Body) -> None:
        """
        Move Tracy's left tool to the upright carry pose above the table.

        :param world: The world holding Tracy.
        :param left_tool_frame: Tracy's left tool frame.
        """
        upright_pose = Pose3Dimensional.from_xyz_quaternion(
            pos_x=1,
            pos_y=self.carry_side,
            pos_z=self.table_surface_height + self.carry_height,
            quat_z=0.5,
            quat_x=0.5,
            quat_y=0.5,
            quat_w=0.5,
            reference_frame=world.root,
        )
        executor = StatechartExecutor(
            context=StatechartContext(world=world), extensions=[MotionControl()]
        )
        statechart = Statechart(context=executor.context)
        cartesian_task = CartesianPose(
            kinematic_chain=KinematicChain(root=world.root, tip=left_tool_frame),
            goal_pose=upright_pose,
        )
        statechart.add_node(node=cartesian_task)
        statechart.add_node(node=EndMotion.when_true(node=cartesian_task))
        executor.compile(statechart=statechart)
        executor.tick_until_end(timeout=self.timeout)

    def annotate_cup(
        self, *, world: World, body: Body, initial_fill: float
    ) -> PourableContainer:
        """
        :param world: The world holding `body`.
        :param body: The cup's body.
        :param initial_fill: The cup's normalized fill level.
        :return: A container annotation on `body` with a fill level.
        """
        cup = PourableContainer(name=body.name, root=body)
        with world.modify_world():
            world.add_semantic_annotation(semantic_annotation=cup)
        cup.initialize_fill_level(initial_fill=initial_fill, outflow_rate_constant=1.0)
        return cup

    def grasp_cup(
        self, *, world: World, left_tool_frame: Body, name: str
    ) -> PourableContainer:
        """
        :param world: The world holding Tracy.
        :param left_tool_frame: Tracy's left tool frame, which holds the cup.
        :param name: The name of the cup.
        :return: A full Jeroen cup fixed to the left tool, held at its bottom.
        """
        cup_body = self.cup_body(name=name)
        with world.modify_world():
            world.add_body(body=cup_body)
            world.add_connection(
                connection=FixedConnection.create_with_dofs(
                    world=world,
                    parent=left_tool_frame,
                    child=cup_body,
                    name=PrefixedName(name=f"l_gripper_T_{name}"),
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        roll=-math.pi / 2.0
                    ),
                )
            )
        return self.annotate_cup(world=world, body=cup_body, initial_fill=1.0)

    def place_receiving_cup(self, *, world: World) -> PourableContainer:
        """
        :param world: The world holding the table.
        :return: An empty Jeroen cup on the table in front of Tracy.
        """
        cup_body = self.cup_body(name="receiving_cup")
        with world.modify_world():
            world.add_body(body=cup_body)
            world.add_connection(
                connection=Connection6DoF.create_with_dofs(
                    world=world,
                    parent=world.root,
                    child=cup_body,
                    name=PrefixedName(name="table_T_receiving_cup"),
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=1.0, y=0.1, z=self.table_surface_height
                    ),
                )
            )
        return self.annotate_cup(world=world, body=cup_body, initial_fill=0.0)

    def pre_tilt_left_wrist(self, *, world: World) -> None:
        """
        Turn Tracy's left wrist by :attr:`pre_tilt`.

        :param world: The world holding Tracy.
        """
        left_wrist_joint = world.get_connection_by_name(name="left_wrist_3_joint")
        JointState.from_mapping(
            mapping={left_wrist_joint: left_wrist_joint.position + self.pre_tilt}
        ).apply_to(world=world)


@pytest.fixture
def pouring_setup() -> PouringSetup:
    """
    The scene and controller settings the pouring tests share.
    """
    return PouringSetup()


@pytest.fixture
def world_with_cup() -> tuple[World, PourableContainer]:
    """
    A full container tilting about the y axis of an otherwise empty world, slightly
    tilted, with no receiver.
    """
    world = World()
    with world.modify_world():
        world.add_body(body=Body(name=PrefixedName(name="map")))
    with world.modify_world():
        cup = PourableContainer.create_with_new_body_in_world(
            name="cup",
            world=world,
            parent_connection_specification=ScrewAxisConnectionSpecification(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Y()
                ),
                dof_limits=DegreeOfFreedomLimits(
                    lower=DerivativeMap(position=0.0, velocity=-2.0),
                    upper=DerivativeMap(position=math.pi / 2, velocity=2.0),
                ),
            ),
            scale=Scale(x=0.4, y=0.4, z=1.0),
        )
    cup.initialize_fill_level(initial_fill=1.0, outflow_rate_constant=1.0)
    JointState.from_mapping(mapping={cup.root.parent_connection: 0.1}).apply_to(
        world=world
    )
    return world, cup


@pytest.fixture
def tracy_transfer_world(
    tracy_world_copy: World, pouring_setup: PouringSetup
) -> tuple[World, PourableContainer, PourableContainer, Body]:
    """
    Tracy with both arms parked, then a full source cup held upright in its left
    gripper, pre-tilted, and an empty receiving cup on the table coupled to it.

    :return:``(world, source_cup, receiving_cup, left_tool_frame)``
    """
    world = tracy_world_copy
    [tracy] = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)
    for arm in (tracy.left_arm, tracy.right_arm):
        arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
            world=world
        )
    left_tool_frame = world.get_body_by_name(name="l_gripper_tool_frame")
    pouring_setup.move_left_tool_upright(world=world, left_tool_frame=left_tool_frame)
    source_cup = pouring_setup.grasp_cup(
        world=world, left_tool_frame=left_tool_frame, name="source_cup"
    )
    receiving_cup = pouring_setup.place_receiving_cup(world=world)
    receiving_cup.receive_outflow_from(source=source_cup)
    pouring_setup.pre_tilt_left_wrist(world=world)
    return world, source_cup, receiving_cup, left_tool_frame


# %% the cup-to-cup transfer motion


@dataclass(kw_only=True)
class TransferMotion:
    """
    A built cup-to-cup transfer motion together with the entities its tasks act on, so
    the transfer tests share one construction path.
    """

    world: World
    """
    The world the motion is built against.
    """

    source_cup: PourableContainer
    """
    The cup being poured from.
    """

    receiving_cup: PourableContainer
    """
    The cup being poured into.
    """

    transfer_task: FillByTransferTask
    """
    The fill-driving task.
    """

    executor: Executor
    """
    The executor the motion is built for, a local simulation unless the motion is sent
    elsewhere.
    """

    statechart: Statechart
    """
    The statechart executing the transfer.
    """

    setup: PouringSetup
    """
    The settings the motion was built with.
    """

    @classmethod
    def build(
        cls,
        *,
        transfer_world: tuple[World, PourableContainer, PourableContainer, Body],
        setup: PouringSetup,
        aiming_weight: float = DefaultWeights.WEIGHT_ABOVE_COLLISION_AVOIDANCE,
        aiming_cruise_velocity: float = 0.2,
        executor: Executor | None = None,
    ) -> TransferMotion:
        """
        :param transfer_world: The transfer world fixture value.
        :param setup: The settings to build the motion with.
        :param aiming_weight: Weight of the pour-aiming task.
        :param aiming_cruise_velocity: Cruise velocity of the pour-aiming task.
        :param executor: The executor to build the motion for; one simulating
            :attr:`PouringSetup.controller_config` locally if not given.
        :return: The transfer motion, whose fill task starts once the pour is aimed.
        """
        world, source_cup, receiving_cup, left_tool_frame = transfer_world
        transfer_task = FillByTransferTask(
            receiver=receiving_cup,
            goal_value=0.7,
            fill_level_tolerance=0.05,
            cruise_velocity=0.03,
        )
        aiming_task = KeepProjectileInReceiver(
            receiver=receiving_cup,
            weight=aiming_weight,
            cruise_velocity=aiming_cruise_velocity,
        )
        clearance_task = KeepSourceRimAboveReceiverRim(receiver=receiving_cup)
        keep_plane = AlignPlanes(
            kinematic_chain=KinematicChain(root=world.root, tip=left_tool_frame),
            reference_normal=Vector3Dimensional.X(reference_frame=world.root),
            tip_normal=Vector3Dimensional.Z(reference_frame=left_tool_frame),
        )
        motion = Parallel(
            nodes=[transfer_task, aiming_task, clearance_task, keep_plane]
        )
        if executor is None:
            executor = setup.executor(world=world)
        statechart = Statechart(context=executor.context)
        statechart.add_node(node=motion)
        statechart.add_node(node=EndMotion.when_true(node=motion))
        transfer_task.start_condition = aiming_task.observes_true
        return cls(
            world=world,
            source_cup=source_cup,
            receiving_cup=receiving_cup,
            transfer_task=transfer_task,
            executor=executor,
            statechart=statechart,
            setup=setup,
        )

    def record_rim_clearance(self) -> list[float]:
        """
        :return: The list the height of the source's lip above the receiver's rim is
            appended to on every transfer tick.
        """
        clearance = (
            self.source_cup.substance_exit_point() - self.receiving_cup.opening_point()
        ).z
        return record_each_tick(
            task=self.transfer_task, read=lambda: float(clearance.evaluate()[0])
        )

    def execute(self) -> None:
        """
        Run the transfer to completion in the local simulation :attr:`executor` is.
        """
        self.executor.compile(statechart=self.statechart)
        self.executor.tick_until_end(timeout=self.setup.timeout)


# %% pouring from a held cup


class TestPouringTask:
    """
    Pouring from a held container that pours into no receiver, down to a fill-level
    goal.
    """

    def test_the_cup_tilts_back_before_it_reaches_the_goal(
        self, *, world_with_cup, pouring_setup: PouringSetup
    ) -> None:
        """
        The cup drains to the goal, and starts tilting back while its fill level is
        still above ``goal_value + 2 * fill_level_tolerance``.
        """
        world, cup = world_with_cup
        executor = pouring_setup.executor(world=world)
        motion_statechart = Statechart(context=executor.context)
        pouring_task = PouringTask(
            container=cup, goal_value=0.6, fill_level_tolerance=0.05
        )
        motion_statechart.add_node(node=pouring_task)
        motion_statechart.add_node(node=EndMotion.when_true(node=pouring_task))
        tilt_history = record_each_tick(
            task=pouring_task, read=lambda: float(cup.root.parent_connection.position)
        )
        fill_history = record_each_tick(
            task=pouring_task, read=lambda: float(cup.fill_level)
        )

        executor.compile(statechart=motion_statechart)
        executor.tick_until_end(timeout=pouring_setup.timeout)

        assert pouring_task.observation_state == ObservationStateValue.TRUE
        assert cup.fill_level == pytest.approx(
            pouring_task.goal_value, abs=pouring_task.fill_level_tolerance
        )
        threshold = pouring_task.goal_value + 2 * pouring_task.fill_level_tolerance
        first_near_goal = next(
            index for index, fill in enumerate(fill_history) if fill <= threshold
        )
        assert tilt_history[first_near_goal] < max(tilt_history[:first_near_goal])


# %% filling one cup from another


class TestCupToCupTransfer:
    """
    A fill-level goal on a receiving cup on the table makes the optimizer tilt the
    source cup in Tracy's gripper, the only one it controls, until the receiver reaches
    the goal.
    """

    def test_the_receiver_is_filled_to_the_goal(
        self, *, tracy_transfer_world, pouring_setup: PouringSetup
    ) -> None:
        """
        The receiver reaches the goal, the source loses what the receiver gains, and
        once aimed the stream stays in the receiver.
        """
        transfer = TransferMotion.build(
            transfer_world=tracy_transfer_world, setup=pouring_setup
        )
        source_cup, receiving_cup = transfer.source_cup, transfer.receiving_cup
        gate = receiving_cup.incoming_stream().gate()
        gate_history = record_each_tick(
            task=transfer.transfer_task, read=lambda: float(gate.evaluate()[0])
        )

        transfer.execute()

        transfer_task = transfer.transfer_task
        tolerance = transfer_task.fill_level_tolerance
        assert transfer_task.observation_state == ObservationStateValue.TRUE
        assert receiving_cup.fill_level == pytest.approx(
            transfer_task.goal_value, abs=tolerance
        )
        assert 1.0 - source_cup.fill_level == pytest.approx(
            receiving_cup.fill_level, abs=tolerance
        )
        assert min(gate_history) > 0.5, "the stream left the receiver once aimed"


class TestTransferMotionSerialization:
    """
    The transfer motion can be sent to a Giskard server.
    """

    def test_transfer_motion_is_json_serializable(
        self, *, tracy_transfer_world, pouring_setup: PouringSetup
    ) -> None:
        """
        The transfer motion statechart survives a JSON round trip, as it must to be sent
        to a Giskard server.
        """
        transfer = TransferMotion.build(
            transfer_world=tracy_transfer_world, setup=pouring_setup
        )

        round_trip = StatechartSentThroughJSON.received_in(
            sent=transfer.statechart,
            context=create_context_with_motion_control(
                transfer.world, pouring_setup.controller_config()
            ),
        )

        assert [node.name for node in round_trip.received.nodes] == [
            node.name for node in transfer.statechart.nodes
        ]


class TestClearanceBandStaysAboveTheRim:
    """
    :class:`~giskardpy.motion_statechart.tasks.pouring.KeepSourceRimAboveReceiverRim`
    keeps the pouring cup's lip above the receiving cup's rim throughout the transfer.
    """

    def test_rims_do_not_cross_when_aiming_outweighs_the_clearance(
        self, *, tracy_transfer_world, pouring_setup: PouringSetup
    ) -> None:
        """
        With the pour-aiming task at maximum weight the pouring lip still never reaches
        the receiver rim.
        """
        transfer = TransferMotion.build(
            transfer_world=tracy_transfer_world,
            setup=pouring_setup,
            aiming_weight=DefaultWeights.WEIGHT_MAXIMUM,
            aiming_cruise_velocity=0.1,
        )
        clearance_history = transfer.record_rim_clearance()

        transfer.execute()

        assert clearance_history, "transfer never ticked"
        assert min(clearance_history) > 0.0, (
            "the pouring lip reached the receiver rim: minimum clearance was "
            f"{min(clearance_history):.4f} m"
        )


class TestFillRowLeavesPlacementToTheOtherTasks:
    """:class:`~giskardpy.motion_statechart.tasks.pouring.FillByTransferTask`
    predicts the fill through the transfer gate but does not steer by it:
    placing the source over the receiver is left to the aim and the
    clearance."""

    def test_the_fill_row_does_not_move_the_source_towards_the_receiver(
        self, *, tracy_transfer_world
    ) -> None:
        """
        The fill velocity has no gradient along the receiver's own degrees of freedom,
        while the tilt still drives it.
        """
        world, _source_cup, receiving_cup, _left_tool_frame = tracy_transfer_world
        transfer_task = FillByTransferTask(
            receiver=receiving_cup, goal_value=0.7, fill_level_tolerance=0.05
        )
        receiver_height = receiving_cup.root.parent_connection.z.variables.position
        receiver_offset = receiving_cup.root.parent_connection.x.variables.position
        tilt_joint = world.get_connection_by_name(
            name="left_wrist_3_joint"
        ).dof.variables.position
        add_to_statechart_with_motion_control(transfer_task, world)

        transfer_task.build()

        velocity = transfer_task.fill_velocity_expression
        assert velocity.jacobian(variables=[receiver_height])[0, 0].evaluate()[0] == 0.0
        assert velocity.jacobian(variables=[receiver_offset])[0, 0].evaluate()[0] == 0.0
        assert velocity.jacobian(variables=[tilt_joint])[0, 0].evaluate()[0] != 0.0
