"""
The transformations that insert steps into a plan or change how its actions are carried
out, such as opening a drawer before picking up what it holds.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import trimesh.intersections
from typing_extensions import TYPE_CHECKING, Generic

from coraplex.datastructures.enums import (
    DetectionTechnique,
    InsertionPosition,
    PerceptionSource,
)
from coraplex.exceptions import (
    GraspHasNoClosingGoal,
    GraspTooShallow,
    ReachHasNoFinalApproach,
)
from coraplex.locations.locations import ReachabilityLocation
from coraplex.querying.grasp_closeness import GraspsByCloseness
from coraplex.plans.plan_transformation import (
    ConfigurationTransformation,
    SequentialInsertion,
    MatchedType,
    PlanTransformation,
)
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.composite.transporting import (
    MoveAndOpenAction,
    MoveAndPickUpAction,
    PickAndPlaceAction,
)
from coraplex.robot_plans.actions.core.misc import DetectAction
from coraplex.robot_plans.actions.core.navigation import (
    DrivesBase,
    LookAtAction,
    NavigateAction,
)
from coraplex.robot_plans.actions.core.pick_up import (
    GraspingAction,
    PickUpAction,
    ReachAction,
)
from coraplex.robot_plans.actions.core.robot_body import (
    MoveFingersToWidthAction,
    ParkArmsAction,
)
from coraplex.robot_plans.mixins import (
    ReattachesBranches,
    TouchesTheSupportOfItsGrasp,
)
from cramph.composites import Sequence, StatementNode
from cramph.node import StatechartNode
from giskardpy.motion_statechart.tasks.drive_tasks import HolonomicBaseGoal
from giskardpy.motion_statechart.monitors.grasp_monitors import StillGrasping
from giskardpy.motion_statechart.monitors.overwrite_state_monitors import SetOdometry
from giskardpy.motion_statechart.tasks.gripper import (
    MoveFingers,
    MovesGripperToConfiguration,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianTask
from krrood.entity_query_language.core.variable import (
    ExpressionDomain,
    InstantiatedVariable,
    Variable,
)
from krrood.entity_query_language.factories import a, variable
from krrood.entity_query_language.query.match import Match
from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.symbolic_math.symbolic_math import SymbolicMathType
from semantic_digital_twin.reasoning.predicates import InsideOf, SupportedBy
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.robots.robot_part_mixins import HasFingers, HasTwoFingers
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import Drawer
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from coraplex.plans.context_extensions import RobotAccess
from cramph.context import StatechartContext

if TYPE_CHECKING:
    from semantic_digital_twin.world import World


# %% perceiving before a grasp


@dataclass(kw_only=True)
class DetectBeforeGrasp(SequentialInsertion[ReachAction]):
    """
    Looks at the object and detects it before a reach makes its final approach, so that
    the approach acts on a freshly perceived pose instead of the one the world holds.
    """

    @property
    def position(self) -> InsertionPosition:
        return InsertionPosition.BEFORE

    def is_applicable(self, *, plan_node: ReachAction) -> bool:
        return True

    def final_approach(self, *, plan_node: ReachAction) -> StatechartNode:
        """
        :param plan_node: The reach
        :raises ReachHasNoFinalApproach: If no step of the reach moves its tool center
            point, which it has none of before it is expanded.
        :return: The last step of a sequence below the reach moving the tool center
            point of its arm, which brings the gripper onto the object, whatever a
            transformation put after it or around the sequence.
        """
        steps = [
            node
            for node in plan_node.descendants
            if isinstance(node.parent_node, Sequence)
        ]
        for step in reversed(steps):
            if self._moves_the_tool_center_point(step=step, arm=plan_node.arm):
                return step
        raise ReachHasNoFinalApproach(plan_node=plan_node)

    @staticmethod
    def _moves_the_tool_center_point(*, step: StatechartNode, arm: Arm) -> bool:
        """
        :return: Whether a Cartesian task in `step` moves the tool center point of
            `arm`.
        """
        return any(
            isinstance(node, CartesianTask)
            and node.kinematic_chain.tip is arm.end_effector.tool_frame
            for node in [step, *step.descendants]
        )

    def anchor(self, *, plan_node: ReachAction) -> StatechartNode:
        return self.final_approach(plan_node=plan_node)

    def nodes_to_insert(self, *, plan_node: ReachAction) -> list[StatechartNode]:
        approached_pose = plan_node.grasp_pose_sequence(
            reference_T_grasp=plan_node.grasp_candidate.grasp_pose,
            end_effector=plan_node.arm.end_effector,
            grasp_candidate=plan_node.grasp_candidate,
        ).grasp
        return [
            LookAtAction(look_target=approached_pose),
            DetectAction(
                technique=DetectionTechnique.TYPES,
                object_sem_annotation=type(plan_node.grasp_candidate.graspable),
                accept_first_if_multiple=True,
            ),
        ]


# %% opening what the object lies in


@dataclass(kw_only=True)
class DrawerOpening(
    SequentialInsertion[MatchedType],
    Generic[MatchedType],
    SubClassSafeGeneric,
    ABC,
):
    """
    The shared part of the rewrites that open the drawers an object lies in.
    """

    minimum_containment_ratio: float = 0.9
    """
    How much of the object has to lie within a drawer for it to count as being in it.
    """

    minimum_opening_ratio: float = 0.9
    """
    How far along its travel a drawer has to stand pulled out to count as open already.
    """

    @property
    def position(self) -> InsertionPosition:
        return InsertionPosition.BEFORE

    def _closed_drawers_containing(
        self, *, annotation: HasRootBody, world: World
    ) -> list[Drawer]:
        """
        :param annotation: The object to locate
        :param world: The world the object and the drawers belong to
        :return: The drawers the object lies in that do not already stand open.
        """
        object_body = annotation.root
        return [
            drawer
            for drawer in world.get_semantic_annotations_by_type(
                semantic_annotation_type=Drawer
            )
            if InsideOf(body=object_body, other=drawer.root).compute_containment_ratio()
            > self.minimum_containment_ratio
            and drawer.opening_ratio < self.minimum_opening_ratio
        ]

    def opening_nodes(
        self, *, drawer: Drawer, arm: Arm, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param drawer: The drawer to open
        :param arm: The arm that opens it
        :param context: The context of the statechart the opening is inserted in,
            holding the robot that opens the drawer
        :return: The opening, from a standing pose tried together with it.
        """
        open_the_drawer = MoveAndOpenAction.from_handle_by_closest_grasps(
            handle=drawer.handle, arm=arm, context=context
        )
        return [StatementNode(statement=open_the_drawer)]

    def anchor(self, *, plan_node: StatechartNode) -> StatechartNode:
        return plan_node


@dataclass(kw_only=True)
class OpenDrawerBeforePickUp(DrawerOpening[PickUpAction]):
    """
    Opens the drawers an object lies in before the robot picks it up, so that it reaches
    into an open drawer instead of a closed one.

    Nothing else positions the robot for a pick-up of its own, and opening a drawer
    leaves the robot standing at its handle, so the rewrite ends by parking and driving
    to a pose the object itself can be reached from.
    """

    def is_applicable(self, *, plan_node: PickUpAction) -> bool:
        return bool(
            self._closed_drawers_containing(
                annotation=plan_node.grasp_candidate.graspable, world=plan_node.world
            )
        )

    def nodes_to_insert(self, *, plan_node: PickUpAction) -> list[StatechartNode]:
        graspable = plan_node.grasp_candidate.graspable
        nodes = []
        for drawer in self._closed_drawers_containing(
            annotation=graspable, world=plan_node.world
        ):
            nodes.extend(
                self.opening_nodes(
                    drawer=drawer, arm=plan_node.arm, context=plan_node.context
                )
            )
        drive_to_the_object = a(NavigateAction)(
            planar_goal_pose=variable(
                Pose2Dimensional,
                # A location samples its poses only once the drive is grounded, by
                # which time the drawers this rewrite opens stand open.
                domain=ReachabilityLocation(
                    target_pose=Pose3Dimensional(reference_frame=graspable.root),
                    arm=plan_node.arm,
                    context=plan_node.context,
                ),
            ),
        )
        nodes.extend(
            [
                ParkArmsAction(arms=plan_node.robot.all_arms),
                StatementNode(statement=drive_to_the_object),
            ]
        )
        return nodes


@dataclass(kw_only=True)
class PickUpTarget:
    """
    The object a pick-up takes hold of, and the arm it takes hold with.
    """

    graspable: IsGraspable
    """
    The object that is picked up.
    """

    arm: Arm
    """
    The arm that picks it up.
    """


@dataclass(kw_only=True)
class OpenDrawerBeforeMoveAndPickUp(DrawerOpening[MoveAndPickUpAction]):
    """
    Opens the drawers an object lies in before the robot moves to it and picks it up.

    The opening precedes the whole move-and-pick-up, whose own drive then positions the
    robot at the object. When every candidate of a move-and-pick-up still to be grounded
    picks up the same object with the same arm, the drawer is opened once in front of
    it, so every candidate is grounded and tried with the drawer standing open.
    Otherwise each candidate gets its own opening, inside the sequence it is tried in.
    """

    def matches_node(self, *, plan_node: StatechartNode) -> bool:
        """
        Extends :meth:`~coraplex.plans.plan_transformation.PlanTransformation.matches_node`
        to a statement that is still to be grounded into a
        :class:`MoveAndPickUpAction`.
        """
        if isinstance(plan_node, StatementNode):
            return issubclass(plan_node.statement._type_, MoveAndPickUpAction)
        return super().matches_node(plan_node=plan_node)

    def is_applicable(self, *, plan_node: MoveAndPickUpAction | StatementNode) -> bool:
        target = self._pick_up_target(plan_node=plan_node)
        return target is not None and bool(
            self._closed_drawers_containing(
                annotation=target.graspable, world=plan_node.context.world
            )
        )

    def nodes_to_insert(
        self, *, plan_node: MoveAndPickUpAction | StatementNode
    ) -> list[StatechartNode]:
        target = self._pick_up_target(plan_node=plan_node)
        nodes = []
        for drawer in self._closed_drawers_containing(
            annotation=target.graspable, world=plan_node.context.world
        ):
            nodes.extend(
                self.opening_nodes(
                    drawer=drawer, arm=target.arm, context=plan_node.context
                )
            )
        if isinstance(plan_node, StatementNode):
            # The candidates are grounded after the opening, which leaves the arms at
            # the handle, where they would stand in collision at every standing pose.
            robot = plan_node.context.require_extension(
                extension_type=RobotAccess
            ).robot
            nodes.append(ParkArmsAction(arms=robot.all_arms))
        return nodes

    def _pick_up_target(
        self, *, plan_node: MoveAndPickUpAction | StatementNode
    ) -> PickUpTarget | None:
        """
        :param plan_node: A node this matches.
        :return: What the move-and-pick-up picks up and with which arm, or ``None`` if
            it is still to be grounded and its candidates differ in either.
        """
        if isinstance(plan_node, StatementNode):
            return self._pick_up_target_shared_by_candidates_of(
                move_and_pick_up=plan_node.statement
            )
        pick_up = plan_node.pick_up
        return PickUpTarget(
            graspable=pick_up.grasp_candidate.graspable, arm=pick_up.arm
        )

    @staticmethod
    def _pick_up_target_shared_by_candidates_of(
        *,
        move_and_pick_up: Match[MoveAndPickUpAction],
    ) -> PickUpTarget | None:
        """
        :param move_and_pick_up: A move-and-pick-up still to be grounded.
        :return: The object and arm every one of its candidates picks up with, or
            ``None`` if they are not the same for all of them, or not known before
            grounding.
        """
        grasp = move_and_pick_up.pick_up.grasp_candidate.apply_mapping_on_external_root(
            instance=move_and_pick_up
        )
        arm = move_and_pick_up.pick_up.arm.apply_mapping_on_external_root(
            instance=move_and_pick_up
        )
        if not isinstance(arm, Arm):
            return None
        if (
            isinstance(grasp, Variable)
            and isinstance(grasp._values_domain_, ExpressionDomain)
            and isinstance(grasp._values_domain_.expression, InstantiatedVariable)
            and grasp._values_domain_.expression._factory_ is GraspsByCloseness
        ):
            ranked_grasps = grasp._values_domain_.expression
            return PickUpTarget(graspable=ranked_grasps._kwargs_["graspable"], arm=arm)
        grasps = grasp._domain_ if isinstance(grasp, Variable) else [grasp]
        if not all(isinstance(candidate, GraspCandidate) for candidate in grasps):
            return None
        graspables = {candidate.graspable for candidate in grasps}
        if len(graspables) != 1:
            return None
        [graspable] = graspables
        return PickUpTarget(graspable=graspable, arm=arm)


# %% parking around a pick-and-place


@dataclass(kw_only=True)
class ParkArmsAroundPickAndPlaceSteps(PlanTransformation[PickAndPlaceAction]):
    """
    Parks the robot's arms before the pick-up of a pick-and-place, between it and the
    place, and after the place, so that neither step starts with the arms wherever the
    one before it left them.
    """

    def is_applicable(self, *, plan_node: PickAndPlaceAction) -> bool:
        return True

    def apply(self, *, plan_node: PickAndPlaceAction) -> None:
        for step in list(plan_node.nodes):
            plan_node.insert_before(
                reference=step, node=ParkArmsAction(arms=plan_node.robot.all_arms)
            )
        plan_node.insert_after(
            reference=plan_node.nodes[-1],
            node=ParkArmsAction(arms=plan_node.robot.all_arms),
        )


# %% parking before anything else


@dataclass(kw_only=True)
class ParkArmsBeforeFirstAction(SequentialInsertion[Action]):
    """
    Parks the robot's arms in front of the first action of a plan.

    An action that is grounded against the world, such as a drive to a pose the object
    can be reached from, judges the robot in the configuration it is in. Arms left
    wherever an earlier plan dropped them stand in collision at every candidate pose,
    which rules out the whole location before it is ever checked for reachability.
    """

    @property
    def position(self) -> InsertionPosition:
        return InsertionPosition.BEFORE

    def is_applicable(self, *, plan_node: Action) -> bool:
        return self._first_action_of_the_plan_of(node=plan_node) is plan_node and (
            not isinstance(plan_node, ParkArmsAction)
        )

    def anchor(self, *, plan_node: Action) -> StatechartNode:
        """
        :return: The node that holds `plan_node` as a step of the nearest
            :class:`~cramph.composites.Sequence` above it, or the plan itself when no
            sequence runs `plan_node`, so the parking ends before anything running
            alongside `plan_node` starts.
        """
        step = plan_node.find_upwards(
            predicate=lambda holder: isinstance(holder.parent_node, Sequence)
        )
        if step is not None:
            return step
        return plan_node.path[-1] if plan_node.path else plan_node

    def nodes_to_insert(self, *, plan_node: Action) -> list[StatechartNode]:
        return [ParkArmsAction(arms=plan_node.robot.all_arms)]

    @staticmethod
    def _first_action_of_the_plan_of(*, node: StatechartNode) -> Action | None:
        """
        :param node: A node of a plan.
        :return: The action of that plan that runs first.
        """
        root = node.path[-1] if node.path else node
        return next(
            (
                candidate
                for candidate in [root, *root.descendants]
                if isinstance(candidate, Action)
            ),
            None,
        )


# %% holding an object at its own width


@dataclass(kw_only=True)
class CloseFingersToObjectWidth(PlanTransformation[GraspingAction]):
    """
    Closes a grasp onto the width of the object it takes hold of, instead of shutting
    the gripper onto it, where the object pushes back.

    Shutting the gripper all the way onto an object that is not centred between the
    fingers wedges it sideways instead of holding it, so a robot whose grasp holds by
    contact alone meets the object at its own width, measured on the object. A gripper
    whose fingers are not modelled like the real ones keeps shutting, since a width
    reached on its model need not hold on the real gripper, and so does a gripper the
    grasp does not move by goals for its fingers.
    """

    squeeze: float = 0.0
    """
    How far past the object's width each finger is sent, in metres, so the fingers press
    into it rather than merely touching it.
    """

    def is_applicable(self, *, plan_node: GraspingAction) -> bool:
        gripper = plan_node.arm.end_effector
        return (
            isinstance(gripper, HasTwoFingers)
            and gripper.fingers_are_modelled_like_the_real_ones
            and issubclass(plan_node.gripper_goal_type, MoveFingers)
            and plan_node.grasp_candidate.graspable.root.has_collision()
        )

    def apply(self, *, plan_node: GraspingAction) -> None:
        closing_step = self.closing_step(plan_node=plan_node)
        plan_node.statechart.replace(
            node=closing_step,
            replacement=plan_node.closing_step(
                closing_goal=MoveFingersToWidthAction(
                    two_finger_gripper=plan_node.arm.end_effector,
                    width=plan_node.grasp_candidate.width_along_closing_axis,
                    squeeze=self.squeeze,
                )
            ),
        )

    @staticmethod
    def closing_step(*, plan_node: GraspingAction) -> StatechartNode:
        """
        :param plan_node: The grasp.
        :raises GraspHasNoClosingGoal: If no goal bringing the gripper into a
            configuration lies below the grasp, which it has none of before it is
            expanded.
        :return: The last step of the grasp that brings its gripper into a
            configuration, which shuts it.
        """
        for step in reversed(plan_node.nodes):
            if any(
                isinstance(node, MovesGripperToConfiguration)
                for node in [step, *step.descendants]
            ):
                return step
        raise GraspHasNoClosingGoal(plan_node=plan_node)


# %% watching that a grasp holds its object


@dataclass(kw_only=True)
class WatchThatTheGraspHoldsItsObject(PlanTransformation[GraspingAction]):
    """
    Cancels the plan once a grasp of a two-finger gripper does not hold its object,
    watched by :meth:`StillGrasping.from_closing_step` and its
    :meth:`~StillGrasping.holding` monitor.

    The monitors run at the top level of the statechart, next to the plan rather than
    inside the grasp, so they keep watching after the grasp ended, while the object is
    lifted and carried, until the gripper opens.

    It belongs only where a grasped object stops the fingers, so that fingers closing
    past it mean they do not hold it, and not where the fingers follow their commands
    through objects, as in a kinematic simulation.

    .. note::
        Only a grasp of an object with a width to measure is watched, and only where
        its fingers close past it with nothing between them.
    """

    def is_applicable(self, *, plan_node: GraspingAction) -> bool:
        return (
            isinstance(plan_node.arm.end_effector, HasTwoFingers)
            and plan_node.grasp_candidate.graspable.root.has_collision()
        )

    def apply(self, *, plan_node: GraspingAction) -> None:
        still_grasping = StillGrasping.from_closing_step(
            two_finger_gripper=plan_node.arm.end_effector,
            object_width=plan_node.grasp_candidate.width_along_closing_axis,
            closing_step=CloseFingersToObjectWidth.closing_step(plan_node=plan_node),
        )
        if not still_grasping.tells_holding_from_missing:
            return
        plan_node.statechart.add_nodes(
            nodes=[
                still_grasping,
                still_grasping.holding(),
                still_grasping.cancel_motion(),
            ]
        )


# %% stopping a grasp at the surface its object rests on


@dataclass(kw_only=True)
class GraspGeometry:
    """
    Where the fingers of a gripper and the object of a grasp stand once the gripper has
    reached the grasp, in the world frame.

    The fingers are read while they stand open and while they stand closed on the
    object, whatever state they are in now, because the fingers of many grippers reach
    further out the further they close.
    """

    grasp_candidate: GraspCandidate
    """
    The grasp the gripper reaches.
    """

    gripper: HasFingers
    """
    The gripper reaching it.
    """

    @cached_property
    def world_T_grasp(self) -> np.ndarray:
        """
        The grasp frame, in the world frame.
        """
        world = self.grasp_candidate.graspable._world
        return world.transform(
            spatial_object=self.grasp_candidate.grasp_pose, target_frame=world.root
        ).to_np()

    @cached_property
    def approach(self) -> np.ndarray:
        """
        The unit vector the gripper travels along onto the grasp, in the world frame.
        """
        approach = self.world_T_grasp[:3, 0]
        return approach / np.linalg.norm(approach)

    @property
    def approach_angle(self) -> float:
        """
        The angle between :attr:`approach` and straight down, in radians.
        """
        return float(np.arccos(np.clip(-self.approach[2], -1.0, 1.0)))

    @cached_property
    def world_T_tool(self) -> np.ndarray:
        """
        The tool frame once the gripper has reached the grasp, in the world frame.
        """
        world = self.grasp_candidate.graspable._world
        tool_goal = self.gripper.tool_frame_goal_for_grasp(
            grasp_pose=self.grasp_candidate.grasp_pose
        )
        return world.transform(
            spatial_object=tool_goal, target_frame=world.root
        ).to_np()

    @cached_property
    def open_finger_points(self) -> np.ndarray:
        """
        The vertices of the fingers' collision with the gripper open, one row each.
        """
        return self._finger_points_at(closing=0.0)

    @cached_property
    def closed_finger_points(self) -> np.ndarray:
        """
        The vertices of the fingers' collision with the gripper closed on the object,
        one row each.
        """
        return self._finger_points_at(closing=self.closing_on_object)

    @property
    def lowest_finger_height(self) -> float:
        """
        The height of the lowest point the fingers reach at the grasp, open or closed on
        the object.
        """
        return float(
            min(
                self.open_finger_points[:, 2].min(),
                self.closed_finger_points[:, 2].min(),
            )
        )

    @cached_property
    def closing_on_object(self) -> float:
        """
        How far the gripper is closed once its fingers meet the object, from 0 for open
        to 1 for closed. Closed for an object of unknown width, and for a gripper whose
        opening is not measured between two fingers.
        """
        if (
            not isinstance(self.gripper, HasTwoFingers)
            or not self.grasp_candidate.graspable.root.has_collision()
        ):
            return 1.0
        width = self.grasp_candidate.width_along_closing_axis
        separation = self.gripper.fingertips.separation_expression
        open_enough, too_closed = 0.0, 1.0
        while too_closed - open_enough > self.closing_tolerance:
            middle = (open_enough + too_closed) / 2
            if self._at_closing(expression=separation, closing=middle).item() > width:
                open_enough = middle
            else:
                too_closed = middle
        return too_closed

    @classproperty
    def closing_tolerance(cls) -> float:
        """
        How exactly :attr:`closing_on_object` is determined.
        """
        return 1e-4

    def _finger_points_at(self, *, closing: float) -> np.ndarray:
        """
        :param closing: How far the gripper is closed, from 0 for open to 1 for closed.
        :return: The vertices of the fingers' collision with the tool frame at the grasp
            and the gripper closed that far, one row each, in the world frame.
        """
        world = self.grasp_candidate.graspable._world
        vertices = []
        for finger in self.gripper.fingers:
            for body in finger.bodies_with_collision:
                tool_T_body = self._at_closing(
                    expression=world.compose_forward_kinematics_expression(
                        root=self.gripper.tool_frame, tip=body
                    ),
                    closing=closing,
                )
                mesh = body.collision.combined_mesh.copy()
                mesh.apply_transform(self.world_T_tool @ tool_T_body)
                vertices.append(mesh.vertices)
        return np.concatenate(vertices)

    def _at_closing(
        self, *, expression: SymbolicMathType, closing: float
    ) -> np.ndarray:
        """
        Evaluates without moving the gripper in the world, which would tell everyone
        listening to the world of a state the gripper is not in.

        :param expression: An expression over the state of the world.
        :param closing: How far the gripper is closed, from 0 for open to 1 for closed.
        :return: The value of `expression` with the gripper closed that far and
            everything else as it stands now.
        """
        open_state, closed_state = (
            self.gripper.get_joint_state_by_type(state_type=state_type)
            for state_type in (GripperState.OPEN, GripperState.CLOSE)
        )
        position_by_variable = {}
        for connection, open_position in open_state.items():
            closed_position = closed_state.target_value(connection=connection)
            position = open_position + closing * (closed_position - open_position)
            position_by_variable[connection.raw_dof.variables.position] = (
                position - connection.offset
            ) / connection.multiplier
        return expression.substitute(
            old_variables=list(position_by_variable.keys()),
            new_variables=list(position_by_variable.values()),
        ).evaluate()

    @cached_property
    def object_points(self) -> np.ndarray:
        """
        The vertices of the object's collision, one row each, where the object stands.
        """
        world = self.grasp_candidate.graspable._world
        return self.collision_vertices(
            bodies=self.grasp_candidate.graspable.bodies_with_collision,
            reference_frame=world.root,
            world_T_reference=np.eye(4),
        )

    @staticmethod
    def collision_vertices(
        *, bodies: list[Body], reference_frame: Body, world_T_reference: np.ndarray
    ) -> np.ndarray:
        """
        :param bodies: Bodies whose collision is taken where they stand relative to
            `reference_frame`.
        :param world_T_reference: Where `reference_frame` is taken to stand.
        :return: The vertices of the bodies' collision, in the world frame.
        """
        vertices = []
        for body in bodies:
            mesh = body.collision.combined_mesh.copy()
            mesh.apply_transform(
                world_T_reference
                @ body._world.compute_forward_kinematics_np(
                    root=reference_frame, tip=body
                )
            )
            vertices.append(mesh.vertices)
        return np.concatenate(vertices)

    def overreach(self, *, lowest_allowed_height: float) -> float:
        """
        :param lowest_allowed_height: The height the fingers have to stay above.
        :return: How far the lowest finger point ends below that, in metres; negative
            where it ends above.
        """
        return lowest_allowed_height - self.lowest_finger_height

    @property
    def grip_depth(self) -> float:
        """
        How deep the object reaches between the fingers closed on it along
        :attr:`approach`, in metres.
        """
        return float(
            (self.closed_finger_points @ self.approach).max()
            - (self.object_points @ self.approach).min()
        )

    def raised_grasp(self, *, height: float) -> GraspCandidate:
        """
        :param height: How far to raise the fingers, in metres.
        :return: A new grasp moved back along :attr:`approach` until the fingers stand
            `height` higher.
        """
        distance = height / np.cos(self.approach_angle)
        grasp_T_raised = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=-distance
        )
        return GraspCandidate(
            graspable=self.grasp_candidate.graspable,
            grasp_pose=(
                self.grasp_candidate.grasp_pose.to_coordinate_change() @ grasp_T_raised
            ).pose,
        )


@dataclass(kw_only=True)
class SupportingSurface:
    """
    The surface an object rests on.

    Its height is read off the body it belongs to rather than off the object, whose
    perceived pose may leave it hovering above the surface or sunk into it.
    """

    body: Body
    """
    The body the surface belongs to.
    """

    height: float
    """
    How high the surface lies where the object rests on it, in the world frame, in
    metres.
    """

    @classmethod
    def highest_below(
        cls, *, graspable: IsGraspable, gripper: HasFingers
    ) -> SupportingSurface | None:
        """
        :param graspable: The object that may rest on something.
        :param gripper: The gripper grasping it, which holds nothing up.
        :return: The highest surface outside `graspable` and `gripper` that a body of
            `graspable` rests on, ``None`` if it rests on none. A robot's own body
            counts, such as the table a stationary robot's arms are bolted onto.
        """
        world = graspable._world
        excluded = {*graspable.bodies, *gripper.bodies}
        surfaces = [
            cls.between(supported=supported, supporting=body)
            for body in world.bodies_with_collision
            if body not in excluded
            for supported in graspable.bodies_with_collision
            if SupportedBy(supported=supported, supporting=body)()
        ]
        return max(surfaces, key=lambda surface: surface.height, default=None)

    @classmethod
    def between(cls, *, supported: Body, supporting: Body) -> SupportingSurface:
        """
        :param supported: A body that rests on `supporting`.
        :param supporting: The body it rests on.
        :return: The surface of `supporting` where the two meet.
        """
        touch = supported._world.collision_manager.collision_detector.check_collision_between_bodies(
            body_a=supported,
            body_b=supporting,
            distance=SupportedBy.contact_tolerance,
        )
        if touch.body_a is not supported:
            touch = touch.reverse()
        return cls(body=supporting, height=float(touch.root_P_point_on_body_b[2]))


@dataclass(kw_only=True)
class GraspAtTheSupport(ConfigurationTransformation[TouchesTheSupportOfItsGrasp]):
    """
    Stops a grasp from above whose fingers would reach into the body its object rests on
    at that body's surface.

    Only the fingers may touch that body, unless it encloses the object like a drawer,
    whose walls the whole gripper may touch to reach in.
    """

    fingertip_clearance: float = 0.0005
    """
    How far above the support's surface the lowest finger point ends, in metres, so the
    fingers close without dragging along the support.
    """

    max_approach_angle: float = np.pi / 6
    """
    The largest angle between the approach and straight down this applies at, in
    radians.
    """

    minimum_grip_depth: float | None = None
    """
    How deep the object has to reach between the fingers of a stopped grasp, in metres;
    ``None`` tries the grasp however little of the object it holds.
    """

    @classproperty
    def depth_tolerance(cls) -> float:
        """
        How far, in metres, the fingers may end above :attr:`fingertip_clearance` and
        still count as standing on the support, so a grasp already stopped there is
        kept.
        """
        return 1e-4

    @classproperty
    def enclosure_tolerance(cls) -> float:
        """
        How far, in metres, a support may rise above the surface the object rests on
        and still count as open, like a table, rather than enclosing it, like a drawer.
        """
        return 0.005

    def is_applicable(self, *, plan_node: TouchesTheSupportOfItsGrasp) -> bool:
        gripper = plan_node.arm.end_effector
        graspable = plan_node.grasp_candidate.graspable
        if not isinstance(gripper, HasFingers) or not graspable.bodies_with_collision:
            return False
        geometry = GraspGeometry(
            grasp_candidate=plan_node.grasp_candidate, gripper=gripper
        )
        if geometry.approach_angle > self.max_approach_angle:
            return False
        surface = SupportingSurface.highest_below(graspable=graspable, gripper=gripper)
        if surface is None:
            return False
        overreach = geometry.overreach(
            lowest_allowed_height=surface.height + self.fingertip_clearance
        )
        return overreach >= -self.depth_tolerance

    def apply(self, *, plan_node: TouchesTheSupportOfItsGrasp) -> None:
        gripper = plan_node.arm.end_effector
        graspable = plan_node.grasp_candidate.graspable
        surface = SupportingSurface.highest_below(graspable=graspable, gripper=gripper)
        geometry = GraspGeometry(
            grasp_candidate=plan_node.grasp_candidate, gripper=gripper
        )
        overreach = geometry.overreach(
            lowest_allowed_height=surface.height + self.fingertip_clearance
        )
        if overreach > 0:
            raised = GraspGeometry(
                grasp_candidate=geometry.raised_grasp(height=overreach),
                gripper=gripper,
            )
            self.check_grip_depth(plan_node=plan_node, geometry=raised)
            plan_node.grasp_candidate = raised.grasp_candidate
        if not self.encloses(surface=surface, graspable=graspable, gripper=gripper):
            plan_node.support_the_fingers_touch = surface.body

    def check_grip_depth(
        self, *, plan_node: TouchesTheSupportOfItsGrasp, geometry: GraspGeometry
    ) -> None:
        """
        :param plan_node: The grasp being stopped.
        :param geometry: Where the stopped grasp puts the fingers.
        :raises GraspTooShallow: If the stopped grasp holds less of its object than
            :attr:`minimum_grip_depth`.
        """
        if self.minimum_grip_depth is None:
            return
        if geometry.grip_depth < self.minimum_grip_depth:
            raise GraspTooShallow(
                plan_node=plan_node,
                grip_depth=geometry.grip_depth,
                minimum_grip_depth=self.minimum_grip_depth,
            )

    @staticmethod
    def encloses(
        *, surface: SupportingSurface, graspable: IsGraspable, gripper: HasFingers
    ) -> bool:
        """
        :return: Whether the body of `surface` rises above it within the reach of
            `gripper` around `graspable`, like a drawer or a box around what lies in it,
            whose walls the gripper may have to touch to reach in. A table does not, nor
            does a part of the support out of the gripper's reach.
        """
        support = surface.body
        world = support._world
        object_points = GraspGeometry.collision_vertices(
            bodies=graspable.bodies_with_collision,
            reference_frame=world.root,
            world_T_reference=np.eye(4),
        )
        reach = np.linalg.norm(
            GraspGeometry.collision_vertices(
                bodies=gripper.bodies_with_collision,
                reference_frame=gripper.tool_frame,
                world_T_reference=np.eye(4),
            ),
            axis=1,
        ).max()
        lowest = object_points.min(axis=0)
        highest = object_points.max(axis=0)
        support_mesh = support.collision.combined_mesh.copy()
        support_mesh.apply_transform(
            world.compute_forward_kinematics_np(root=world.root, tip=support)
        )
        bounding_planes = [
            (np.array([lowest[0] - reach, 0, 0]), np.array([1.0, 0, 0])),
            (np.array([highest[0] + reach, 0, 0]), np.array([-1.0, 0, 0])),
            (np.array([0, lowest[1] - reach, 0]), np.array([0, 1.0, 0])),
            (np.array([0, highest[1] + reach, 0]), np.array([0, -1.0, 0])),
            (
                np.array(
                    [0, 0, surface.height + GraspAtTheSupport.enclosure_tolerance]
                ),
                np.array([0, 0, 1.0]),
            ),
        ]
        vertices, faces = support_mesh.vertices, support_mesh.faces
        for origin, normal in bounding_planes:
            vertices, faces = trimesh.intersections.slice_faces_plane(
                vertices=vertices,
                faces=faces,
                plane_normal=normal,
                plane_origin=origin,
            )[:2]
            if len(faces) == 0:
                return False
        return True


# %% putting the base at a pose where nothing has to drive it there


@dataclass(kw_only=True)
class WriteTheOdometryInsteadOfDriving(ConfigurationTransformation[DrivesBase]):
    """
    Puts the base at the poses it drives to by writing the odometry, however it would be
    driven there.
    """

    def is_applicable(self, *, plan_node: DrivesBase) -> bool:
        return True

    def apply(self, *, plan_node: DrivesBase) -> None:
        plan_node.base_goal_type = SetOdometry


@dataclass(kw_only=True)
class WriteTheOdometryInsteadOfCommandingAPose(WriteTheOdometryInsteadOfDriving):
    """
    Puts the base at the poses it drives to by writing the odometry where the controller
    would drive it there in any direction, which a world moved kinematically has no
    drive to follow.
    """

    def is_applicable(self, *, plan_node: DrivesBase) -> bool:
        """
        Unlike :meth:`WriteTheOdometryInsteadOfDriving.is_applicable`, applies only
        where the base would be sent to its pose by a :class:`HolonomicBaseGoal`.
        """
        return issubclass(plan_node.base_goal_type, HolonomicBaseGoal)


# %% detecting with the real robot's perception


@dataclass(kw_only=True)
class DetectWithRoboKudo(ConfigurationTransformation[DetectAction]):
    """
    Answers a detection with RoboKudo instead of the world model, where the world model
    does not know what is in front of the robot.
    """

    def is_applicable(self, *, plan_node: DetectAction) -> bool:
        return True

    def apply(self, *, plan_node: DetectAction) -> None:
        plan_node.perception_source = PerceptionSource.ROBOKUDO


# %% letting contact carry a body


@dataclass(kw_only=True)
class LetContactCarryTheBodies(ConfigurationTransformation[ReattachesBranches]):
    """
    Leaves the world model alone where an action would move a body under a new parent,
    where a running physics moves the world: contact carries the body there, and putting
    a picked object under the gripper would hold it whether or not the grasp did.
    """

    def is_applicable(self, *, plan_node: ReattachesBranches) -> bool:
        return True

    def apply(self, *, plan_node: ReattachesBranches) -> None:
        plan_node.reattaches_in_world_model = False
