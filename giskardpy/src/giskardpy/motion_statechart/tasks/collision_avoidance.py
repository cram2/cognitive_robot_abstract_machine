"""
Motion statechart tasks that keep a robot clear of collisions with itself and its
environment, and the nodes that update the collision rules they follow.
"""

from __future__ import annotations

from dataclasses import field, dataclass

from abc import ABC, abstractmethod

from itertools import combinations

import krrood.symbolic_math.symbolic_math as sm
from giskardpy.motion_statechart.context import MotionControlContext
from krrood.patterns.classproperty import classproperty
from giskardpy.ticked_node import GiskardTickedNode, GiskardTickedCancel
from cramph.node import EndedByOwner, SucceedsOnObservingTrue
from cramph.context import ContextExtension
from cramph.data_types import ObservationStateValue
from giskardpy.motion_statechart.weights import DefaultWeights, VelocityScale
from giskardpy.motion_statechart.exceptions import (
    UnexpectedWorldEntityCountError,
    CollisionViolatedError,
)
from giskardpy.motion_statechart.graph_node import (
    MotionStatechartNode,
    MotionNodeArtifacts,
)
from cramph.node import CompositeNode, NodeArtifacts
from giskardpy.motion_statechart.graph_node import Task
from giskardpy.motion_statechart.mixins import (
    HasCruiseVelocityParameter,
    HasGoalPointParameter,
)
from cramph.plotters.plot_specs import NodePlotSpec, plot_specification_field
from krrood.symbolic_math.symbolic_math import Scalar
from semantic_digital_twin.collision_checking.collision_groups import (
    CollisionGroup,
    CollisionGroupCombination,
)
from semantic_digital_twin.collision_checking.collision_matrix import (
    CollisionRule,
    CollisionMatrix,
)
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionForEndEffector,
    AvoidSelfCollisions,
)
from semantic_digital_twin.collision_checking.collision_variable_managers import (
    AvoidedContact,
    AvoidedExternalContact,
    AvoidedSelfContact,
    BaseCollisionVariableManager,
    SelfCollisionVariableManager,
    ExternalCollisionVariableManager,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot, EndEffector
from semantic_digital_twin.world import World
from krrood_spatial_math.spatial_types import Point3Dimensional, Vector3Dimensional
from semantic_digital_twin.world_description.world_entity import Body

# %% shared by self and external collision avoidance


@dataclass(eq=False, repr=False, kw_only=True)
class _CollisionAvoidanceTask(Task, HasCruiseVelocityParameter, ABC):
    """
    Avoids collisions of :attr:`robot` with one inequality constraint per collision it
    avoids.

    A constraint only weighs anything while collision data was computed for its
    collision, so the controller leaves out every collision that is not close.
    """

    robot: AbstractRobot
    """
    The robot whose collisions are avoided.
    """

    collision_variable_manager: BaseCollisionVariableManager | None = field(
        default=None, init=False, repr=False
    )
    """
    The collision variable manager of the context this node is built in, which holds the
    data of :attr:`avoided_contacts`.
    """

    avoided_contacts: list[AvoidedContact] = field(
        default_factory=list, init=False, repr=False
    )
    """
    One avoided contact per constraint, in order.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        return super().required_context_extensions + (MotionControlContext,)

    @staticmethod
    def _weight_while_close(*, contact_normal: Vector3Dimensional) -> Scalar:
        """
        :param contact_normal: The contact normal of one avoided collision, zero while no
            collision data was computed for it.
        :return: The collision avoidance weight while there is collision data, zero
            otherwise.
        """
        return sm.if_eq_zero(
            contact_normal.norm(),
            if_result=0,
            else_result=DefaultWeights.WEIGHT_COLLISION_AVOIDANCE,
        )

    def _none_violated(self) -> Scalar:
        """
        :return: An expression that is True while the distance of no avoided contact is
            below its violated distance.
        """
        if not self.avoided_contacts:
            return Scalar.const_true()
        manager = self.collision_variable_manager
        return sm.logic_all(
            [
                manager.get_contact_distance_symbol(contact=contact)
                >= manager.get_violated_distance_symbol(contact=contact)
                for contact in self.avoided_contacts
            ]
        )


@dataclass(eq=False, repr=False, kw_only=True)
class _CancelBecauseCollisionViolated(GiskardTickedCancel):
    """
    Cancels the motion when one of the collision avoidance tasks it watches is violated,
    raising an exception detailing the violated collisions.
    """

    tasks: list[_CollisionAvoidanceTask]
    """
    The list of collision avoidance tasks to check for collisions.
    """

    exception: Exception = field(init=False, default=Exception)
    """
    Set to init=False, because this class creates its own exception.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        return super().required_context_extensions + (MotionControlContext,)

    def build(self) -> NodeArtifacts:
        self.start_condition = self.create_violation_condition()
        return NodeArtifacts()

    def create_violation_condition(self) -> Scalar:
        """
        :return: An expression that is True as soon as one of :attr:`tasks` observes a
            violated collision. Without tasks there is nothing to violate, so it stays False.
        """
        if len(self.tasks) == 0:
            return Scalar.const_false()
        return sm.logic_or(*[node.observes_false for node in self.tasks])

    def create_exception(self) -> CollisionViolatedError:
        """
        :return: The error listing the violated collisions of every task whose observation is
            false.
        """
        return CollisionViolatedError(
            violated_collisions=[
                violation
                for task in self.tasks
                if task.observation_state == ObservationStateValue.FALSE
                for violation in task.collision_variable_manager.violated_collisions(
                    contacts=task.avoided_contacts
                )
            ]
        )


def _single_robot_of_world(node: CompositeNode) -> AbstractRobot:
    """
    :param node: The collision avoidance goal that was given no robot.
    :return: The only robot in the world of `node`.
    :raises UnexpectedWorldEntityCountError: If that world holds no robot or several.
    """
    robots = node.world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )
    if len(robots) != 1:
        raise UnexpectedWorldEntityCountError(
            node=node,
            expected_count=1,
            actual_count=len(robots),
            entity_type=AbstractRobot,
        )
    return robots[0]


@dataclass(eq=False, repr=False, kw_only=True)
class CollisionAvoidance(
    GiskardTickedNode, EndedByOwner, CompositeNode, HasCruiseVelocityParameter, ABC
):
    """
    Avoids collisions of the robot with one task, and cancels the motion once one of
    them is violated.

    .. note:: Its children are left out of drawings. Set
        :attr:`~cramph.plotters.plot_specs.NodePlotSpec.collapse_children` of
        :attr:`plot_specifications` to False to draw them.
    """

    plot_specifications: NodePlotSpec = plot_specification_field(
        NodePlotSpec.create_collapsed_composite_node_style
    )
    """
    How this node is drawn: collapsed, so its children are left out.
    """

    robot: AbstractRobot | None = None
    """
    The robot for which the collision avoidance goal is defined; ``None`` for the only
    robot of the world it runs in.
    """

    cancel_if_collision_violated: bool = True
    """
    If True, the motion will be canceled if a collision is violated.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        """
        :return: The extensions of the base, and the motion control context the avoidance
            constraints are built in.
        """
        return super().required_context_extensions + (MotionControlContext,)

    @abstractmethod
    def _create_task(self) -> _CollisionAvoidanceTask:
        """
        :return: A new task avoiding the collisions of :attr:`robot`.
        """

    @abstractmethod
    def _create_cancel_node(
        self, *, task: _CollisionAvoidanceTask
    ) -> _CancelBecauseCollisionViolated:
        """
        :param task: The task whose violated collisions cancel the motion.
        :return: A new node cancelling the motion once `task` is violated.
        """

    def expand(self) -> None:
        """
        Add the task avoiding the collisions of :attr:`robot`, and the node cancelling
        the motion once one is violated.

        The task decides which collisions it avoids when it is built, in the context
        that runs it.
        """
        if self.robot is None:
            self.robot = _single_robot_of_world(self)
        task = self._create_task()
        self._add_child_to_statechart(node=task)
        if self.cancel_if_collision_violated:
            self._add_child_to_statechart(node=self._create_cancel_node(task=task))


# %% buffer zones scaled by the distance to a goal


@dataclass(eq=False, repr=False, kw_only=True)
class BufferZoneScaling(HasGoalPointParameter, ABC):
    """
    Scales the configured buffer zone distance of each external contact by a factor that
    depends on the translational distance between the contact's closest point on the
    robot and :attr:`goal_point`, bounded by :attr:`minimum_scale_factor` and
    :attr:`maximum_scale_factor`.
    """

    minimum_scale_factor: float = 0.01
    """
    The smallest factor the configured buffer zone distance is scaled by.
    """

    maximum_scale_factor: float = 1.0
    """
    The largest factor the configured buffer zone distance is scaled by.
    """

    @abstractmethod
    def unbounded_scale_factor(self, *, goal_distance: Scalar) -> Scalar:
        """
        :param goal_distance: The translational distance between a contact point and
            :attr:`goal_point`, in meters.
        :return: The scale factor before it is bounded.
        """

    def scale_factor(
        self, *, world: World, root_P_contact_point: Point3Dimensional
    ) -> Scalar:
        """
        :param world: The world :attr:`goal_point` is in.
        :param root_P_contact_point: The closest point of one contact on the robot,
            relative to the root of `world`.
        :return: The factor the configured buffer zone distance of that contact is
            scaled by.
        """
        root_P_goal = (
            world.compose_forward_kinematics_expression(
                root=world.root, tip=self.goal_point.reference_frame
            )
            @ self.goal_point
        )
        goal_distance = root_P_goal.euclidean_distance(other=root_P_contact_point)
        return sm.limit(
            self.unbounded_scale_factor(goal_distance=goal_distance),
            self.minimum_scale_factor,
            self.maximum_scale_factor,
        )


@dataclass(eq=False, repr=False, kw_only=True)
class LinearBufferZoneScaling(BufferZoneScaling):
    """
    Scales the buffer zones in proportion to the goal distance, reaching
    :attr:`maximum_scale_factor` at :attr:`full_scale_goal_distance`.
    """

    full_scale_goal_distance: float
    """
    The goal distance in meters from which on the buffer zones are scaled by
    :attr:`maximum_scale_factor`.
    """

    def unbounded_scale_factor(self, *, goal_distance: Scalar) -> Scalar:
        return goal_distance / self.full_scale_goal_distance * self.maximum_scale_factor


# %% external collision avoidance


@dataclass(eq=False, repr=False, kw_only=True)
class _ExternalCollisionAvoidanceTask(_CollisionAvoidanceTask):
    """
    Avoids external collisions between every collision group of
    :attr:`robot` and the objects in the environment closest to it.

    For every avoided contact, moves `root_T_group @ group_P_contact` in
    the direction of its contact normal until the distance is larger
    than its buffer zone. Its observation turns false once a distance
    drops below its violated distance.
    """

    collision_variable_manager: ExternalCollisionVariableManager | None = field(
        default=None, init=False, repr=False
    )

    avoided_contacts: list[AvoidedExternalContact] = field(
        default_factory=list, init=False, repr=False
    )

    buffer_zone_scaling: BufferZoneScaling | None = None
    """
    How the buffer zone distance of each external contact is scaled by the distance of
    its closest point on the robot to a goal, never below its violated distance;
    ``None`` keeps the configured buffer zone distances.
    """

    def build(self) -> NodeArtifacts:
        """
        Registers every collision group of :attr:`robot` that avoids
        external collisions with the external collision variable manager of
        :attr:`context`, which this node reads from then on."""
        self.collision_variable_manager = self.context.require_extension(
            extension_type=MotionControlContext
        ).get_or_create_external_collision_manager(context=self.context)
        self.avoided_contacts = []
        for group in self._groups_avoiding_external_collisions():
            self.collision_variable_manager.register_group_of_body(body=group.root)
            self.avoided_contacts.extend(
                self.collision_variable_manager.avoided_contacts_of(group=group)
            )
        return super().build()

    def _groups_avoiding_external_collisions(self) -> list[CollisionGroup]:
        """
        :return: The collision groups rooted in :attr:`robot` that hold a body avoiding
            at least one external collision, each once.
        """
        robot_bodies = self.robot.bodies
        groups = []
        for body in self.robot.bodies_with_collision:
            if not self.context.world.collision_manager.get_max_avoided_bodies(
                body=body
            ):
                continue
            group = self.collision_variable_manager.get_collision_group(body=body)
            if group not in groups and group.root in robot_bodies:
                groups.append(group)
        return groups

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        :return: One inequality constraint per avoided contact that keeps its distance
            above its buffer zone distance, scaled by :attr:`buffer_zone_scaling`, and
            an observation that is True while no contact is violated.
        """
        artifacts = MotionNodeArtifacts()
        manager = self.collision_variable_manager
        for contact in self.avoided_contacts:
            root_T_group = self.context.world.compose_forward_kinematics_expression(
                root=self.context.world.root, tip=contact.group.root
            )
            root_P_point_on_group = (
                root_T_group @ manager.get_group_a_P_point_on_a_symbol(contact=contact)
            )
            root_V_contact_normal = manager.get_root_V_contact_normal_symbol(
                contact=contact
            )
            artifacts.constraints.add_inequality_constraint(
                name=f"{contact.group.root.name}/{contact.rank}",
                cruise_velocity=self.cruise_velocity,
                velocity_scale=VelocityScale.TRANSLATION,
                lower_error=self._buffer_distance(
                    contact=contact, root_P_point_on_group=root_P_point_on_group
                )
                - manager.get_contact_distance_symbol(contact=contact),
                upper_error=float("inf"),
                quadratic_weight=self._weight_while_close(
                    contact_normal=root_V_contact_normal
                ),
                # the position distance is not accurate, but the derivative is still correct
                task_expression=root_V_contact_normal @ root_P_point_on_group.vector3,
            )
        artifacts.observation = self._none_violated()
        return artifacts

    def _buffer_distance(
        self,
        *,
        contact: AvoidedExternalContact,
        root_P_point_on_group: Point3Dimensional,
    ) -> Scalar:
        """
        :param contact: One avoided contact of this task.
        :param root_P_point_on_group: The closest point of `contact` on the robot,
            relative to the root of the world.
        :return: The buffer zone distance `contact` is kept outside of, scaled by
            :attr:`buffer_zone_scaling`.
        """
        manager = self.collision_variable_manager
        buffer_distance = manager.get_buffer_distance_symbol(contact=contact)
        if self.buffer_zone_scaling is None:
            return buffer_distance
        return sm.max(
            buffer_distance
            * self.buffer_zone_scaling.scale_factor(
                world=self.context.world, root_P_contact_point=root_P_point_on_group
            ),
            manager.get_violated_distance_symbol(contact=contact),
        )


@dataclass(eq=False, repr=False, kw_only=True)
class _CancelBecauseExternalCollisionViolated(_CancelBecauseCollisionViolated):
    """
    Cancels the motion when an external collision is violated.
    """

    tasks: list[_ExternalCollisionAvoidanceTask]
    """
    The external collision avoidance tasks to check for collisions.
    """


@dataclass(eq=False, repr=False, kw_only=True)
class ExternalCollisionAvoidance(CollisionAvoidance):
    """
    Avoids external collisions of every collision group of the robot.
    """

    buffer_zone_scaling: BufferZoneScaling | None = None
    """
    How the buffer zone distance of each external contact is scaled by the distance of
    its closest point on the robot to a goal, never below its violated distance;
    ``None`` keeps the configured buffer zone distances.
    """

    def _create_task(self) -> _ExternalCollisionAvoidanceTask:
        return _ExternalCollisionAvoidanceTask(
            name=f"{self.name}/task",
            robot=self.robot,
            cruise_velocity=self.cruise_velocity,
            buffer_zone_scaling=self.buffer_zone_scaling,
        )

    def _create_cancel_node(
        self, *, task: _ExternalCollisionAvoidanceTask
    ) -> _CancelBecauseExternalCollisionViolated:
        return _CancelBecauseExternalCollisionViolated(
            tasks=[task], name="External Collision Violated"
        )


# %% temporary collision rules


@dataclass(eq=False, repr=False, kw_only=True)
class UpdateTemporaryCollisionRules(MotionStatechartNode, EndedByOwner):
    """
    Keeps temporary collision rules in force while it runs, next to the temporary rules
    of every other node running at the same time.
    """

    temporary_rules: list[CollisionRule]
    """
    The rules in force while this node runs.
    """

    @classmethod
    def for_end_effector(
        cls, *, end_effector: EndEffector
    ) -> UpdateTemporaryCollisionRules:
        """
        :param end_effector: The end effector that may touch its surroundings.
        :return: A node that lets this end effector, together with whatever it holds,
            collide with the environment.
        """
        return cls(
            temporary_rules=[AllowCollisionForEndEffector(end_effector=end_effector)]
        )

    def build_artifacts(self) -> MotionNodeArtifacts:
        artifacts = MotionNodeArtifacts()
        artifacts.observation = sm.Scalar.const_true()
        return artifacts

    def on_start(self) -> None:
        """
        :raises TemporaryCollisionRulesDependOnOrder: If it would matter whether
            :attr:`temporary_rules` or the temporary rules already in force are applied
            first.
        """
        self.context.world.collision_manager.put_temporary_rules_in_force(
            rules=self.temporary_rules
        )

    def on_end(self) -> None:
        """
        Takes :attr:`temporary_rules` out of force.
        """
        self.context.world.collision_manager.take_temporary_rules_out_of_force(
            rules=self.temporary_rules
        )


@dataclass(eq=False, repr=False, kw_only=True)
class SetInitialTemporaryCollisionRules(MotionStatechartNode, SucceedsOnObservingTrue):
    """
    Updates the temporary collision rules for the robot.
    """

    temporary_rules: list[CollisionRule]
    collision_matrix: CollisionMatrix = field(init=False)
    set_on_build: bool = True
    """
    Whether to set the collision matrix on build.
    """

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        Computes :attr:`collision_matrix` under :attr:`temporary_rules` alone, leaving
        the world's temporary rules as they were.
        """
        artifacts = MotionNodeArtifacts()
        # safe old rules
        old_temporary_rules = list(self.context.world.collision_manager.temporary_rules)

        # compute collision matrix with new rules
        self.context.world.collision_manager.clear_temporary_rules()
        self.context.world.collision_manager.extend_temporary_rule(
            rules=self.temporary_rules
        )
        self.context.world.collision_manager.update_collision_matrix()
        self.collision_matrix = self.context.world.collision_manager.collision_matrix

        # restore old rules
        if not self.set_on_build:
            self.context.world.collision_manager.clear_temporary_rules()
            self.context.world.collision_manager.extend_temporary_rule(
                rules=old_temporary_rules
            )
            self.context.world.collision_manager.update_collision_matrix()

        artifacts.observation = sm.Scalar.const_true()
        return artifacts

    def on_start(self) -> None:
        """
        Sets the world's collision matrix to the one :meth:`build_artifacts` computed.
        """
        self.context.world.collision_manager.set_collision_matrix(
            collision_matrix=self.collision_matrix
        )


# %% self collision avoidance


@dataclass(eq=False, repr=False, kw_only=True)
class _SelfCollisionAvoidanceTask(_CollisionAvoidanceTask):
    """
    Avoids self collisions between every checked combination of two collision groups of
    :attr:`robot`.

    For every combination, moves `group_a_P_point_on_a @ group_b_P_point_on_b` of each
    of its closest contacts in the direction of the contact's normal until the distance
    is larger than its buffer zone, see
    :meth:`~semantic_digital_twin.collision_checking.collision_variable_managers.SelfCollisionVariableManager.avoided_contacts_of`.
    Its observation turns false once a distance drops below its violated distance.
    """

    collision_variable_manager: SelfCollisionVariableManager | None = field(
        default=None, init=False, repr=False
    )

    avoided_contacts: list[AvoidedSelfContact] = field(
        default_factory=list, init=False, repr=False
    )

    checked_combinations: list[CollisionGroupCombination] = field(
        default_factory=list, init=False, repr=False
    )
    """
    Every combination of collision groups this task avoids contacts of, in order.
    """

    def create_self_collision_matrix(self) -> CollisionMatrix:
        """
        Creates a collision matrix that contains all body combinations except those that
        are always filtered.

        We need this because we don't know how the collision matrix might change during
        the motion
        """
        collision_matrix = CollisionMatrix()
        avoid_self_collisions = AvoidSelfCollisions(robot=self.robot)
        avoid_self_collisions.update(world=self.context.world)
        avoid_self_collisions.apply_to_collision_matrix(
            collision_matrix=collision_matrix
        )
        for (
            ignore_collision_rule
        ) in self.context.world.collision_manager.ignore_collision_rules:
            ignore_collision_rule.apply_to_collision_matrix(
                collision_matrix=collision_matrix
            )
        return collision_matrix

    def build(self) -> NodeArtifacts:
        """
        Registers every combination of collision groups of :attr:`robot` that the self
        collision matrix checks with the self collision variable manager of
        :attr:`context`, which this node reads from then on.
        """
        self.collision_variable_manager = self.context.require_extension(
            extension_type=MotionControlContext
        ).get_or_create_self_collision_manager(context=self.context)
        collision_matrix = self.create_self_collision_matrix()
        kinematic_structure_entities = self.robot.kinematic_structure_entities
        self.checked_combinations = []
        for group_a, group_b in combinations(
            self.collision_variable_manager.collision_groups, 2
        ):
            if (
                group_a.root not in kinematic_structure_entities
                or group_b.root not in kinematic_structure_entities
            ):
                # this is no self collision
                continue
            if not collision_matrix.is_collision_groups_combination_checked(
                group_a=group_a, group_b=group_b
            ):
                # skip because this self collision is never checked
                continue
            self.collision_variable_manager.register_groups_of_body_combination(
                body_a=group_a.root, body_b=group_b.root
            )
            self.checked_combinations.append(
                self.collision_variable_manager.body_pair_to_group_pair(
                    body_a=group_a.root, body_b=group_b.root
                )
            )
        self.avoided_contacts = [
            contact
            for combination in self.checked_combinations
            for contact in self.collision_variable_manager.avoided_contacts_of(
                combination=combination
            )
        ]
        return super().build()

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        Builds one inequality constraint per avoided self-contact, keeping the distance
        between its two bodies above the contact's buffer distance.
        """
        artifacts = MotionNodeArtifacts()
        manager = self.collision_variable_manager
        for contact in self.avoided_contacts:
            group_a = contact.combination.group_a
            group_b = contact.combination.group_b
            group_b_T_group_a = (
                self.context.world.compose_forward_kinematics_expression(
                    root=group_b.root, tip=group_a.root
                )
            )
            group_b_P_point_on_a = (
                group_b_T_group_a
                @ manager.get_group_a_P_point_on_a_symbol(contact=contact)
            )
            group_b_V_point_on_b_to_point_on_a = (
                group_b_P_point_on_a
                - manager.get_group_b_P_point_on_b_symbol(contact=contact)
            )
            group_b_V_contact_normal = manager.get_group_b_V_contact_normal_symbol(
                contact=contact
            )
            artifacts.constraints.add_inequality_constraint(
                name=f"{group_a.root.name}/{group_b.root.name}/{contact.rank}",
                cruise_velocity=self.cruise_velocity,
                velocity_scale=VelocityScale.TRANSLATION,
                lower_error=manager.get_buffer_distance_symbol(contact=contact)
                - manager.get_contact_distance_symbol(contact=contact),
                upper_error=float("inf"),
                quadratic_weight=self._weight_while_close(
                    contact_normal=group_b_V_contact_normal
                ),
                task_expression=group_b_V_contact_normal
                @ group_b_V_point_on_b_to_point_on_a,
            )
        artifacts.observation = self._none_violated()
        return artifacts


@dataclass(eq=False, repr=False, kw_only=True)
class _CancelBecauseSelfCollisionViolated(_CancelBecauseCollisionViolated):
    """
    Cancels the motion when a self collision is violated.
    """

    tasks: list[_SelfCollisionAvoidanceTask]
    """
    The self collision avoidance tasks to check for collisions.
    """


@dataclass(eq=False, repr=False, kw_only=True)
class SelfCollisionAvoidance(CollisionAvoidance):
    """
    Avoids self collisions between every checked combination of collision groups of the
    robot.
    """

    def _create_task(self) -> _SelfCollisionAvoidanceTask:
        return _SelfCollisionAvoidanceTask(
            name=f"{self.name}/task",
            robot=self.robot,
            cruise_velocity=self.cruise_velocity,
        )

    def _create_cancel_node(
        self, *, task: _SelfCollisionAvoidanceTask
    ) -> _CancelBecauseSelfCollisionViolated:
        return _CancelBecauseSelfCollisionViolated(
            name="self collision violated", tasks=[task]
        )
