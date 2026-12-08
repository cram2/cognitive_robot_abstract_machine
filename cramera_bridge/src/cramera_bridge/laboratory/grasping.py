"""
Grasping laboratory glass with a parallel gripper: the fingers close only until both
pads reach the glass's collision surface, found on a copy of the world at the reached
grasp pose, so the gripper never squeezes the glass in the planning world.

This is geometry and a stop position; it models no grip force, friction, compliance or
breaking glass.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property
from enum import StrEnum

import numpy as np
import trimesh
from typing_extensions import List, Optional

from coraplex.robot_plans.actions.core.pick_up import GraspingAction, PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from cramph.composites import Parallel
from cramph.node import StatechartNode
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPosition
from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList
from krrood.symbolic_math.symbolic_math import FloatVariable
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import EndEffector
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)

from cramera.exceptions import ViewerError
from cramera_bridge.laboratory.mobility import HeldBaseReachAction

ACTION_FIELD_TYPES = (Optional,)
"""
The types CRAM's actions annotate their fields with; CRAM resolves an action's
annotations in the module of its class, so the subclasses here need them in scope.
"""

TOOL_LATERAL_AXIS = 1
"""
The tool frame's axis the fingers close along.
"""

# %% errors


class GraspProblem(StrEnum):
    """
    Why a glass cannot be held between the fingers.
    """

    TOLERANCES = "The contact search's tolerances are invalid."
    """
    A clearance, distance or tolerance is negative or not finite.
    """

    NO_INTERVAL = "The gripper's open and closed states define no closing interval."
    """
    The closed state is not below the open state.
    """

    NO_CONTACT = (
        "The glass has no safe contact between the closed and the open gripper."
    )
    """
    The glass is not between the pads.
    """

    OFF_CENTRE = "The glass is not centred between both pads."
    """
    One pad touches long before the other.
    """

    INTERSECTS = "The glass intersects the gripper outside its pads."
    """
    Another part of the gripper cuts into the glass.
    """

    UNCOMMANDED = "The gripper state does not command the fingers."
    """
    The open or closed state names no finger joint.
    """


@dataclass
class GraspGeometryError(ViewerError):
    """
    A glass the gripper cannot hold between its pads.
    """

    problem: GraspProblem
    """
    What is wrong.
    """

    def message(self) -> str:
        return self.problem.value


# %% pad contact


@dataclass(frozen=True)
class PadClearances:
    """
    The signed clearances between the glass and each finger pad.
    """

    first: float
    """
    The first pad's clearance, in metres.
    """

    second: float
    """
    The second pad's clearance, in metres.
    """

    @property
    def smallest(self) -> float:
        """
        The closer pad's clearance.
        """
        return min(self.first, self.second)

    @property
    def largest(self) -> float:
        """
        The farther pad's clearance.
        """
        return max(self.first, self.second)


@dataclass(frozen=True)
class GlassExtent:
    """
    Where a vessel's glass lies around its axis, in the vessel's frame.
    """

    radius: float
    """
    The glass's outer radius, in metres.
    """

    bottom: float
    """
    The height of the glass's lowest point, in metres.
    """

    top: float
    """
    The height of the glass's highest point, in metres.
    """


@dataclass
class PadContact:
    """
    Finds where a parallel gripper's fingers stop at a glass, from the gripper's own
    finger annotations.
    """

    world: World
    """
    The world holding the robot and the glass.
    """

    end_effector: EndEffector
    """
    The gripper; its fingers' tips are the pads.
    """

    body: Body
    """
    The glass.
    """

    clearance: float = 0.00025
    """
    The clearance each pad keeps from the glass, in metres.
    """

    largest_difference: float = 0.001
    """
    How much farther one pad may stop than the other, in metres.
    """

    query_distance: float = 0.2
    """
    How far the collision detector looks, in metres.
    """

    joint_tolerance: float = 1e-9
    """
    How narrow the searched finger interval becomes, in radians.
    """

    axis_step: float = 0.0005
    """
    How finely the glass's axis is sampled when the pads are measured against it, in
    metres.
    """

    def __post_init__(self) -> None:
        values = (
            self.clearance,
            self.largest_difference,
            self.query_distance,
            self.joint_tolerance,
        )
        if (
            not all(math.isfinite(value) for value in values)
            or self.clearance < 0
            or self.largest_difference < 0
            or self.query_distance <= self.clearance
            or self.joint_tolerance <= 0
        ):
            raise GraspGeometryError(GraspProblem.TOLERANCES)

    @property
    def connection(self) -> ActiveConnection1DOF:
        """
        The joint the fingers share.
        """
        finger = self.end_effector.fingers[0].root.parent_connection
        return self.world.get_connection_by_name(name=finger.raw_dof.name)

    @property
    def pads(self) -> List[Body]:
        """
        The fingertips the gripper's annotation names.
        """
        return [finger.tip for finger in self.end_effector.fingers]

    def clearances(self) -> PadClearances:
        """
        :return: Both pads' clearances from the glass, measured by the collision
            detector, collision margins included.
        """
        detector = self.world.collision_manager.collision_detector
        values = []
        for pad in self.pads:
            contact = detector.check_collision_between_bodies(
                body_a=pad, body_b=self.body, distance=self.query_distance
            )
            values.append(math.inf if contact is None else contact.distance)
        return PadClearances(*values)

    @cached_property
    def glass(self) -> GlassExtent:
        """
        Where the glass lies around its axis, from its collision shapes.
        """
        points = np.concatenate(
            [
                shape.mesh_in_frame(target_frame=self.body).vertices
                for shape in self.body.collision
            ]
        )
        return GlassExtent(
            radius=float(np.max(np.hypot(points[:, 0], points[:, 1]))),
            bottom=float(points[:, 2].min()),
            top=float(points[:, 2].max()),
        )

    def glass_clearances(self) -> PadClearances:
        """
        :return: Both pads' clearances from the glass's outer surface, measured against
            the glass's axis: the same wherever the gripper and the glass stand
            together, which the collision detector's distances between the flat pads
            and the glass's thin wall are not.
        """
        return PadClearances(
            *(self.axis_distance(pad) - self.glass.radius for pad in self.pads)
        )

    def axis_distance(self, pad: Body) -> float:
        """
        :param pad: One of the pads.
        :return: How close the pad comes to the glass's axis beside the glass, in
            metres; infinite when the pad is above or below the glass.
        """
        mesh = trimesh.util.concatenate(
            [shape.mesh_in_frame(target_frame=self.body) for shape in pad.collision]
        )
        low = max(self.glass.bottom, float(mesh.vertices[:, 2].min()))
        high = min(self.glass.top, float(mesh.vertices[:, 2].max()))
        if low > high:
            return math.inf
        heights = np.append(np.arange(low, high, self.axis_step), high)
        axis = np.column_stack(
            [np.zeros_like(heights), np.zeros_like(heights), heights]
        )
        _, distances, _ = trimesh.proximity.closest_point(mesh, axis)
        return float(distances.min())

    def aperture(self) -> float:
        """
        :return: The gap between the pads' meshes across the tool, in metres.
        """
        intervals = []
        for pad in self.pads:
            points = np.concatenate(
                [
                    shape.mesh_in_frame(
                        target_frame=self.end_effector.tool_frame
                    ).vertices
                    for shape in pad.collision
                ]
            )
            lateral = points[:, TOOL_LATERAL_AXIS]
            intervals.append((float(lateral.min()), float(lateral.max())))
        intervals.sort()
        return intervals[1][0] - intervals[0][1]

    def goal_state(self) -> JointState:
        """
        :return: The finger position where both pads reach the glass, searched on a copy
            of the world.
        """
        copied = deepcopy(self.world)
        search = PadContact(
            world=copied,
            end_effector=copied.get_semantic_annotation_by_id(
                entity_id=self.end_effector.id
            ),
            body=copied.get_kinematic_structure_entity_by_id(entity_id=self.body.id),
            clearance=self.clearance,
            largest_difference=self.largest_difference,
            query_distance=self.query_distance,
            joint_tolerance=self.joint_tolerance,
        )
        return JointState.from_mapping(
            mapping={self.connection: search.stop_position()}
        )

    def state_position(self, state: GripperState) -> float:
        """
        :param state: Open or closed.
        :return: The shared finger joint's position in that state.
        :raises GraspGeometryError: When the state commands no finger.
        """
        for connection, value in self.end_effector.get_joint_state_by_type(
            state_type=state
        ).items():
            if connection.raw_dof is self.connection.raw_dof:
                raw = (value - connection.offset) / connection.multiplier
                return raw * self.connection.multiplier + self.connection.offset
        raise GraspGeometryError(GraspProblem.UNCOMMANDED)

    def stop_position(self) -> float:
        """
        Search, on this world, the most closed finger position that keeps both pads
        clear of the glass.

        :return: The position.
        :raises GraspGeometryError: When the glass cannot be held between the pads.
        """
        closed = self.state_position(GripperState.CLOSE)
        opened = self.state_position(GripperState.OPEN)
        if closed >= opened:
            raise GraspGeometryError(GraspProblem.NO_INTERVAL)
        self.connection.position = closed
        closed_clearance = self.clearances().smallest
        self.connection.position = opened
        if (
            closed_clearance >= self.clearance
            or self.clearances().smallest < self.clearance
        ):
            raise GraspGeometryError(GraspProblem.NO_CONTACT)
        while opened - closed > self.joint_tolerance:
            middle = (closed + opened) / 2
            self.connection.position = middle
            if self.clearances().smallest >= self.clearance:
                opened = middle
            else:
                closed = middle
        self.connection.position = opened
        clearances = self.clearances()
        if clearances.largest - clearances.smallest > self.largest_difference:
            raise GraspGeometryError(GraspProblem.OFF_CENTRE)
        detector = self.world.collision_manager.collision_detector
        for body in self.end_effector.bodies_with_collision:
            if body in self.pads:
                continue
            contact = detector.check_collision_between_bodies(
                body_a=body, body_b=self.body
            )
            if contact is not None and contact.distance < 0:
                raise GraspGeometryError(GraspProblem.INTERSECTS)
        return opened


# %% contact motion and actions


class CalibratedVesselApproach:
    """
    Preserves the laboratory's approach and lift distances at the tool frame: the
    approach starts :attr:`approach_clearance` from the grasp, whatever the vessel's
    bounding box, and the lift raises the tool frame itself.
    """

    @property
    def controlled_root(self) -> KinematicStructureEntity:
        """
        :return: The world's root, which the tool goals at a vessel are expressed in.

        CRAM expresses the goals of a robot whose base it holds relative to the robot's
        root and binds them when they start. The held base still gives by up to a
        millimetre while the arm reaches, which carries such a goal away from the glass
        by more than the pads' clearance allows. Relative to the world the goal stays at
        the glass, and the arm makes up for what the base gives.
        """
        return self.world.root

    def reattach(
        self,
        *,
        branch_root: KinematicStructureEntity,
        new_parent: KinematicStructureEntity,
    ) -> List[StatechartNode]:
        """
        :param branch_root: The root of the branch to move.
        :param new_parent: The entity the branch is moved under.
        :return: CRAM's reattaching, the base held meanwhile.

        No tool goal runs in the tick the vessel changes its parent, so nothing else
        holds the base then, and collision avoidance pushes it a centimetre away each
        time a vessel is taken or let go.
        """
        return [
            Parallel(nodes=[step, *self.keep_base_still()])
            for step in super().reattach(branch_root=branch_root, new_parent=new_parent)
        ]

    def position_goal(
        self,
        *,
        name: str,
        target: Pose3Dimensional,
        threshold: float,
        cruise_velocity: Optional[float],
    ) -> Parallel:
        """
        :param name: Names the goal.
        :param target: Where the tool frame goes; its orientation is left free.
        :param threshold: How near the tool frame must come, in metres.
        :param cruise_velocity: How fast the tool frame moves, in metres per second, or
            None for the default.
        :return: Moving the tool frame there by its position only, the base held.
        """
        position = CartesianPosition(
            name=name,
            kinematic_chain=KinematicChain(
                root=self.controlled_root, tip=self.arm.end_effector.tool_frame
            ),
            goal_point=target.position,
            threshold=threshold,
            **({} if cruise_velocity is None else {"cruise_velocity": cruise_velocity}),
        )
        return Parallel(nodes=[position, *self.keep_base_still()])

    def _approach_distance(self, *, grasp_candidate: Optional[GraspCandidate]) -> float:
        return self.approach_clearance

    def _retreat_pose(
        self, *, reference_T_grasp: Pose3Dimensional, tool_goal: Pose3Dimensional
    ) -> Pose3Dimensional:
        target = tool_goal.reference_frame
        world = target._world
        world_T_tool = world.transform(
            spatial_object=tool_goal, target_frame=world.root
        )
        world_T_lift = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=self.retreat_distance, reference_frame=world.root
        )
        return world.transform(
            spatial_object=world_T_lift @ world_T_tool, target_frame=target
        )


@dataclass(eq=False, repr=False, kw_only=True)
class VesselReachAction(CalibratedVesselApproach, HeldBaseReachAction):
    """
    Reaches the vessel using the calibrated tool-frame distances, the base held while
    the gripper opens at the pre-pose as well.
    """

    grasp_position_threshold: Optional[float] = None
    """
    The tool's position tolerance at the grasp itself, in metres; the reach's
    :attr:`position_threshold` when None.
    """

    def create_steps(self) -> List[StatechartNode]:
        steps = super().create_steps()
        if self.grasp_position_threshold is not None:
            steps[-1].position_threshold = self.grasp_position_threshold
        return steps


@dataclass(eq=False, repr=False, kw_only=True)
class PadContactClosing(JointPositionList):
    """
    Closes the fingers until both pads reach the glass.

    Where they stop is measured when the closing starts, after the approach ended, on a
    copy of the world at the reached grasp, and handed to the goal through a float
    variable of the statechart.
    """

    end_effector: EndEffector
    """
    The gripper whose fingers close.
    """

    body: Body
    """
    The glass.
    """

    clearance: float = 0.00025
    """
    The clearance each pad keeps from the glass, in metres.
    """

    goal_state: JointState = field(init=False)
    """
    The shared finger joint at :attr:`stop`.
    """

    stop: FloatVariable = field(init=False)
    """
    Where the shared finger joint stops, set when the closing starts.
    """

    @property
    def contact(self) -> PadContact:
        """
        Finds where the fingers stop at the glass, in the world the glass is in.

        The node holds the gripper and the glass and not the search itself, which holds
        their world: CRAM stores a plan's nodes with their fields, the entities of the
        world by their id, and a world is not stored as a field.
        """
        return PadContact(
            world=self.body._world,
            end_effector=self.end_effector,
            body=self.body,
            clearance=self.clearance,
        )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.stop = FloatVariable(name=f"{self.name}/{self._node_id}/finger_stop")
        self.goal_state = JointState(
            connections=[self.contact.connection], target_values=[self.stop]
        )

    def set_up(self) -> None:
        super().set_up()
        self.context.float_variable_data.register_expression(expression=self.stop)

    def on_start(self) -> None:
        super().on_start()
        stop = self.contact.goal_state().target_values[0]
        self.context.float_variable_data.set_value(expression=self.stop, value=stop)


@dataclass(eq=False, repr=False, kw_only=True)
class VesselGraspingAction(CalibratedVesselApproach, GraspingAction):
    """
    CRAM's grasp, reaching the vessel at the calibrated distances and closing the
    fingers only until both pads reach the glass, the tool held at the grasp.
    """

    finger_position_threshold: float = 0.0001
    """
    How close the fingers must come to their stop, in radians.
    """

    contact_clearance: float = 0.00025
    """
    The clearance each pad keeps from the glass, in metres.
    """

    grasp_position_threshold: Optional[float] = None
    """
    The tool's position tolerance at the grasp itself, before the fingers close, in
    metres; :attr:`position_threshold` when None.
    """

    def create_steps(self) -> List[StatechartNode]:
        gripper = self.arm.end_effector
        return [
            VesselReachAction(
                grasp_candidate=self.grasp_candidate,
                arm=self.arm,
                approach_clearance=self.approach_clearance,
                retreat_distance=self.retreat_distance,
                pre_approach_cruise_linear_velocity=self.pre_approach_cruise_linear_velocity,
                final_approach_cruise_linear_velocity=self.final_approach_cruise_linear_velocity,
                open_gripper_at_pre_pose=True,
                position_threshold=self.position_threshold,
                orientation_threshold=self.orientation_threshold,
                grasp_detection_threshold=self.grasp_detection_threshold,
                grasp_position_threshold=self.grasp_position_threshold,
            ),
            self.closing_step(
                closing_goal=PadContactClosing(
                    end_effector=gripper,
                    body=self.grasp_candidate.graspable.root,
                    clearance=self.contact_clearance,
                    threshold=self.finger_position_threshold,
                    **(
                        {}
                        if self.max_grasp_closing_velocity is None
                        else {"cruise_velocity": self.max_grasp_closing_velocity}
                    ),
                )
            ),
        ]


@dataclass(eq=False, repr=False, kw_only=True)
class VesselPickUpAction(CalibratedVesselApproach, PickUpAction):
    """
    CRAM's pickup, closing the fingers only until both pads reach the glass.
    """

    finger_position_threshold: float = 0.0001
    """
    How close the fingers must come to their stop, in radians.
    """

    contact_clearance: float = 0.00025
    """
    The clearance each pad keeps from the glass, in metres.
    """

    grasp_position_threshold: Optional[float] = None
    """
    The tool's position tolerance at the grasp itself, before the fingers close, in
    metres; :attr:`position_threshold` when None.
    """

    upright: bool = False
    """
    Whether the lift keeps the tool's orientation, and with it the vessel upright, as
    CRAM's pickup does; otherwise the lift moves the tool's position only and lets the
    vessel tilt, which is how the arm lifts a vessel straight out of the rack.
    """

    def create_steps(self) -> List[StatechartNode]:
        steps = super().create_steps()
        if self.upright:
            return steps
        lift = self.grasp_pose_sequence(
            reference_T_grasp=self.grasp_candidate.grasp_pose,
            end_effector=self.arm.end_effector,
            grasp_candidate=self.grasp_candidate,
        ).retreat
        return [
            *steps[:-1],
            self.position_goal(
                name="lift",
                target=lift,
                threshold=self.position_threshold,
                cruise_velocity=self.lift_cruise_linear_velocity,
            ),
        ]

    def _grasp_steps(self) -> List[StatechartNode]:
        """
        :return: Reach the grasp, close to contact, then attach the carried vessel.
        """
        return [
            VesselGraspingAction(
                grasp_candidate=self.grasp_candidate,
                arm=self.arm,
                approach_clearance=self.approach_clearance,
                retreat_distance=self.retreat_distance,
                pre_approach_cruise_linear_velocity=self.pre_approach_cruise_linear_velocity,
                final_approach_cruise_linear_velocity=self.final_approach_cruise_linear_velocity,
                max_grasp_closing_velocity=self.max_grasp_closing_velocity,
                grasp_detection_threshold=self.grasp_detection_threshold,
                position_threshold=self.position_threshold,
                orientation_threshold=self.orientation_threshold,
                finger_position_threshold=self.finger_position_threshold,
                contact_clearance=self.contact_clearance,
                grasp_position_threshold=self.grasp_position_threshold,
            ),
            *self.reattach(
                branch_root=self.grasp_candidate.graspable.root,
                new_parent=self.arm.end_effector.tool_frame,
            ),
        ]


@dataclass(eq=False, repr=False, kw_only=True)
class RackPlaceAction(CalibratedVesselApproach, PlaceAction):
    """
    CRAM's placing, with looser tolerance above the rack and tight insertion tolerance;
    CRAM holds the tool where it set the vessel down while the fingers let go.
    """

    approach_position_threshold: float = 0.003
    """
    The tool's position tolerance above the rack, in metres.
    """

    upright: bool = False
    """
    Whether the tool keeps its orientation on the way above the target and back out of
    it, as CRAM's placing does; otherwise it moves there by its position only, as it
    lifted the vessel, and sets the vessel upright only as it lowers it.
    """

    def create_steps(self) -> List[StatechartNode]:
        steps = super().create_steps()
        steps[0].position_threshold = self.approach_position_threshold
        if self.upright:
            return steps
        return [
            self.position_goal(
                name="carry",
                target=self._tool_goals.retreat,
                threshold=self.approach_position_threshold,
                cruise_velocity=self.transport_cruise_linear_velocity,
            ),
            *steps[1:-1],
            self.position_goal(
                name="retract",
                target=self._tool_goals.pre_grasp,
                threshold=self.position_threshold,
                cruise_velocity=self.retract_cruise_linear_velocity,
            ),
        ]
