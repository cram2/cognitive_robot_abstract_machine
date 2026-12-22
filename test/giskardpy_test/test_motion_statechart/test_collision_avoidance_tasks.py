"""
Collision avoidance keeps bodies apart, and reports the contacts it could not keep
apart.
"""

import time
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from cramph.composites import Sequence, Parallel
from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.exceptions import TickLimitReachedError
from cramph.executor import SimulationPacer
from cramph.executor import StatechartExecutor
from cramph.monitors import CountTicks
from cramph.node import CancelStatechart, StatechartNode
from cramph.nodes_for_testing import ConstFalseNode
from cramph.statechart import (
    Statechart,
)
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.context import MotionControlContext
from giskardpy.motion_statechart.exceptions import CollisionViolatedError
from giskardpy.motion_statechart.graph_node import EndMotion, Task
from giskardpy.motion_statechart.monitors.collision_monitors import (
    ExternalCollisionDistanceMonitor,
    SelfCollisionDistanceMonitor,
)
from giskardpy.motion_statechart.monitors.monitors import LocalMinimumReached
from giskardpy.motion_statechart.monitors.overwrite_state_monitors import (
    SetSeedConfiguration,
    SetOdometry,
)
from giskardpy.motion_statechart.tasks.align_planes import AlignPlanes
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPose,
    CartesianPosition,
)
from giskardpy.motion_statechart.tasks.collision_avoidance import (
    _CancelBecauseExternalCollisionViolated,
    _CancelBecauseSelfCollisionViolated,
    _ExternalCollisionAvoidanceTask,
    _SelfCollisionAvoidanceTask,
    ExternalCollisionAvoidance,
    LinearBufferZoneScaling,
    SelfCollisionAvoidance,
    UpdateTemporaryCollisionRules,
)
from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList, JointState
from giskardpy.motion_statechart.weights import (
    DefaultWeights,
)
from giskardpy.qp.qp_controller_config import QPControllerConfig
from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood.ormatic.utils import create_engine
from krrood.patterns.called_positionally import called_positionally
from krrood_image.color import Color
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
    Point3Dimensional,
    RotationMatrix,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.collision_checking.collision_detector import (
    CollisionCheckingResult,
)
from semantic_digital_twin.collision_checking.collision_manager import CollisionConsumer
from semantic_digital_twin.collision_checking.collision_matrix import (
    CollisionRule,
    MaxAvoidedCollisionsOverride,
)
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidCollisionBetweenGroups,
    AvoidExternalCollisions,
    AvoidAllCollisions,
    AllowAllCollisions,
    AllowCollisionForEndEffector,
)
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import TemporaryCollisionRulesDependOnOrder
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.robots.hsrb import HSRB, HSRBJoint
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.robots.pr2 import PR2, PR2Joint
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    OmniDrive,
    Connection6DoF,
)
from semantic_digital_twin.world_description.geometry import (
    Cylinder,
    Box,
    Scale,
    Sphere,
)
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)
from ..motion_control_context import (
    BuiltForTheExecutor,
    SentThroughJSON,
    StatechartOrigin,
)


@pytest.fixture(
    params=[BuiltForTheExecutor(), SentThroughJSON()],
    ids=lambda origin: type(origin).__name__,
)
def statechart_origin(request: pytest.FixtureRequest) -> StatechartOrigin:
    """
    :return: One of the ways a statechart reaches the executor running it.
    """
    return request.param


def test_external_collision_avoidance(
    cylinder_bot_world: World, statechart_origin: StatechartOrigin
) -> None:
    """
    A goal behind an obstacle leaves the cylinder bot outside the buffer zone of the one
    contact, and the motion leaves no collision consumer behind.
    """
    robot = cylinder_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    tip = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="bot")
    env1 = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="environment")
    env2 = cylinder_bot_world.get_kinematic_structure_entity_by_name(
        name="environment2"
    )

    executor = StatechartExecutor(
        context=StatechartContext(world=cylinder_bot_world),
        pacer=SimulationPacer(real_time_factor=2),
        extensions=[MotionControl()],
    )
    statechart = Statechart(
        context=statechart_origin.create_building_context(executor=executor)
    )
    statechart.add_nodes(
        nodes=[
            UpdateTemporaryCollisionRules(
                temporary_rules=[
                    AvoidCollisionBetweenGroups(
                        buffer_zone_distance=0.05,
                        violated_distance=0.0,
                        body_group_a=[tip],
                        body_group_b=[env1],
                    )
                ]
            ),
            distance_violated := ExternalCollisionDistanceMonitor(
                body=robot.root, distance_threshold=0.049
            ),
            CartesianPose(
                kinematic_chain=KinematicChain(root=cylinder_bot_world.root, tip=tip),
                goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1, reference_frame=cylinder_bot_world.root
                ),
            ),
            ExternalCollisionAvoidance(robot=robot),
            local_min := LocalMinimumReached(),
        ]
    )
    statechart.add_node(node=EndMotion.when_true(node=local_min))
    statechart.add_node(node=CancelStatechart.when_true(node=distance_violated))

    executor.compile(
        statechart=statechart_origin.hand_over(statechart=statechart, executor=executor)
    )

    executor.tick_until_end(timeout=500)
    collisions = executor.context.world.collision_manager.compute_collisions()
    assert len(collisions.contacts) == 1
    assert collisions.contacts[0].distance > 0.049
    assert len(cylinder_bot_world.collision_manager.collision_consumers) == 0


# %% spheres in place of exact shapes


@pytest.fixture()
def wide_sphere(cylinder_bot_world: World) -> Sphere:
    """
    :return: The collision sphere the bot is given, which reaches further out than its
        exact shape.
    """
    bot = cylinder_bot_world.get_body_by_name(name="bot")
    with cylinder_bot_world.modify_world():
        bot.update_collision_spheres(
            collision_spheres=ShapeCollection(
                shapes=[Sphere(radius=2 * bot.collision.shapes[0].radius)]
            )
        )
    return bot.collision_spheres[0]


def drive_bot_at_environment(
    world: World, *, start_x: float, rules: list[CollisionRule]
) -> None:
    """
    Drive the bot from a position on the x-axis at the first obstacle while avoiding it,
    until it gets no closer.
    """
    bot = world.get_body_by_name(name="bot")
    bot.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=start_x, reference_frame=world.root
        )
    )
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )
    statechart = Statechart(context=executor.context)
    statechart.add_nodes(
        nodes=[
            UpdateTemporaryCollisionRules(temporary_rules=rules),
            CartesianPose(
                kinematic_chain=KinematicChain(root=world.root, tip=bot),
                goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1, reference_frame=world.root
                ),
            ),
            ExternalCollisionAvoidance(),
            local_minimum := LocalMinimumReached(),
        ]
    )
    statechart.add_node(node=EndMotion.when_true(node=local_minimum))
    executor.compile(statechart=statechart)
    executor.tick_until_end(timeout=500)


def gap_between_exact_shape_and_environment(world: World) -> float:
    """
    :return: How far the exact shape of the bot is from the first obstacle, whose
        surface faces it at x = 0.75.
    """
    surface_of_environment = 0.75
    bot = world.get_body_by_name(name="bot")
    return (
        surface_of_environment
        - bot.global_pose.to_np()[0, 3]
        - bot.collision.shapes[0].radius
    )


def environment_rule(world: World) -> AvoidCollisionBetweenGroups:
    """
    :return: A rule avoiding only collisions of the bot with the first obstacle.
    """
    return AvoidCollisionBetweenGroups(
        buffer_zone_distance=0.05,
        violated_distance=0.0,
        body_group_a=[world.get_body_by_name(name="bot")],
        body_group_b=[world.get_body_by_name(name="environment")],
    )


def test_external_collision_avoidance_keeps_spheres_out_of_the_buffer_zone(
    cylinder_bot_world: World, wide_sphere: Sphere
) -> None:
    """
    The sphere standing in for the bot stays outside the buffer zone, so its exact shape
    stays further away by as much as the sphere reaches out.
    """
    bot = cylinder_bot_world.get_body_by_name(name="bot")
    avoidance_rule = environment_rule(cylinder_bot_world)
    reach = wide_sphere.radius - bot.collision.shapes[0].radius

    drive_bot_at_environment(cylinder_bot_world, start_x=0.0, rules=[avoidance_rule])

    assert np.isclose(
        gap_between_exact_shape_and_environment(cylinder_bot_world),
        avoidance_rule.buffer_zone_distance + reach,
        atol=5e-3,
    )


def test_a_sphere_in_collision_cancels_the_motion(
    cylinder_bot_world: World, wide_sphere: Sphere
) -> None:
    """
    The motion is cancelled because the sphere standing in for the bot is in collision,
    although the exact shape of the bot is not.
    """
    surface_of_environment = 0.75
    bot = cylinder_bot_world.get_body_by_name(name="bot")
    between_sphere_and_exact_shape = (
        wide_sphere.radius + bot.collision.shapes[0].radius
    ) / 2

    with pytest.raises(CollisionViolatedError):
        drive_bot_at_environment(
            cylinder_bot_world,
            start_x=surface_of_environment - between_sphere_and_exact_shape,
            rules=[environment_rule(cylinder_bot_world)],
        )

    assert gap_between_exact_shape_and_environment(cylinder_bot_world) > 0


# %% avoidance weights


def test_external_collision_avoidance_battle():
    """
    Two bots driven at a wall with avoidance weights of different strength: the strong
    one ends within the buffer zone without passing through the wall, the weak one stays
    outside the buffer zone.
    """
    strong_robot_world = World()
    with strong_robot_world.modify_world():
        strong = Body(
            name=PrefixedName(name="strong"),
            collision=ShapeCollection(
                shapes=[
                    Cylinder(
                        width=0.1,
                        height=0.1,
                        color=Color.from_red_green_blue(
                            red=1, green=0, blue=0, opacity=1
                        ),
                    )
                ]
            ),
        )
        strong_robot_world.add_body(body=strong)
        strong_robot_sa = MinimalRobot.from_world(world=strong_robot_world)

    weak_robot_world = World()
    with weak_robot_world.modify_world():
        weak = Body(
            name=PrefixedName(name="weak"),
            collision=ShapeCollection(
                shapes=[
                    Cylinder(
                        width=0.1,
                        height=0.1,
                        color=Color.from_red_green_blue(
                            red=0, green=0, blue=1, opacity=1
                        ),
                    )
                ]
            ),
        )
        weak_robot_world.add_body(body=weak)
        weak_robot_sa = MinimalRobot.from_world(world=weak_robot_world)

    world = World()

    with world.modify_world():
        wall = Body(
            name=PrefixedName(name="wall"),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=0.1, y=10, z=0.1))]),
        )
        map = Body(name=PrefixedName(name="map"))
        world.add_connection(
            connection=FixedConnection(
                parent=map,
                child=wall,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.5
                ),
            )
        )
        strong_odom = Body(name=PrefixedName(name="strong_odom"))
        world.add_connection(
            connection=FixedConnection(
                parent=map,
                child=strong_odom,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=0.5
                ),
            )
        )
        weak_odom = Body(name=PrefixedName(name="weak_odom"))
        world.add_connection(
            connection=FixedConnection(
                parent=map,
                child=weak_odom,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=-0.5
                ),
            )
        )

        # %% attach robots
        world.merge_world(
            other=strong_robot_world,
            root_connection=(
                omni1 := OmniDrive.create_with_dofs(
                    world=world,
                    parent=strong_odom,
                    child=strong_robot_world.root,
                )
            ),
        )
        strong = world.get_kinematic_structure_entity_by_id(entity_id=strong.id)
        strong_robot_sa = world.get_semantic_annotation_by_id(
            entity_id=strong_robot_sa.id
        )
        world.merge_world(
            other=weak_robot_world,
            root_connection=(
                omni2 := OmniDrive.create_with_dofs(
                    world=world,
                    parent=weak_odom,
                    child=weak_robot_world.root,
                )
            ),
        )
        weak = world.get_kinematic_structure_entity_by_id(entity_id=weak.id)
        weak_robot_sa = world.get_semantic_annotation_by_id(entity_id=weak_robot_sa.id)

        world.set_dofs_has_hardware_interface(
            dofs=omni1.active_dofs + omni2.active_dofs, value=True
        )

    executor = StatechartExecutor(
        context=StatechartContext(world=world),
        pacer=SimulationPacer(real_time_factor=1),
        extensions=[MotionControl()],
    )
    statechart = Statechart(context=executor.context)
    statechart.add_nodes(
        nodes=[
            UpdateTemporaryCollisionRules(
                temporary_rules=[
                    AvoidCollisionBetweenGroups(
                        buffer_zone_distance=0.05,
                        violated_distance=0.0,
                        body_group_a=[weak],
                        body_group_b=[wall],
                    ),
                    AvoidCollisionBetweenGroups(
                        buffer_zone_distance=0.05,
                        violated_distance=0.0,
                        body_group_a=[strong],
                        body_group_b=[wall],
                    ),
                ]
            ),
            CartesianPose(
                kinematic_chain=KinematicChain(root=map, tip=strong),
                goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1, reference_frame=strong
                ),
                weight=DefaultWeights.WEIGHT_COLLISION_AVOIDANCE,
            ),
            CartesianPose(
                kinematic_chain=KinematicChain(root=map, tip=weak),
                goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1, reference_frame=weak
                ),
                weight=DefaultWeights.WEIGHT_BELOW_COLLISION_AVOIDANCE,
            ),
            ExternalCollisionAvoidance(robot=weak_robot_sa),
            ExternalCollisionAvoidance(robot=strong_robot_sa),
            local_min := LocalMinimumReached(),
        ]
    )
    statechart.add_node(node=EndMotion.when_true(node=local_min))
    # statechart.add_node(CancelStatechart.when_true(distance_violated))

    executor.compile(statechart=statechart)

    executor.tick_until_end(timeout=500)

    assert (
        0.05
        > world.collision_manager.collision_detector.check_collision_between_bodies(
            body_a=strong, body_b=wall, distance=1
        ).distance
        > -0.01
    )

    assert (
        world.collision_manager.collision_detector.check_collision_between_bodies(
            body_a=weak, body_b=wall, distance=1
        ).distance
        > 0.049
    )


def test_external_collision_avoidance_with_weight_above_ca(
    cylinder_bot_world: World, statechart_origin: StatechartOrigin
) -> None:
    """
    A goal weighted above collision avoidance pushes the bot into the buffer zone of the
    obstacle, but not into it.
    """
    robot = cylinder_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    tip = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="bot")
    env1 = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="environment")
    env2 = cylinder_bot_world.get_kinematic_structure_entity_by_name(
        name="environment2"
    )

    executor = StatechartExecutor(
        context=StatechartContext(world=cylinder_bot_world),
        pacer=SimulationPacer(real_time_factor=1),
        extensions=[MotionControl()],
    )
    statechart = Statechart(
        context=statechart_origin.create_building_context(executor=executor)
    )
    statechart.add_nodes(
        nodes=[
            UpdateTemporaryCollisionRules(
                temporary_rules=[
                    AvoidCollisionBetweenGroups(
                        buffer_zone_distance=0.05,
                        violated_distance=0.0,
                        body_group_a=[tip],
                        body_group_b=[env1],
                    )
                ]
            ),
            distance_violated := ExternalCollisionDistanceMonitor(
                body=robot.root, distance_threshold=0.0
            ),
            CartesianPose(
                kinematic_chain=KinematicChain(root=cylinder_bot_world.root, tip=tip),
                goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1, reference_frame=cylinder_bot_world.root
                ),
                weight=DefaultWeights.WEIGHT_COLLISION_AVOIDANCE,
            ),
            ExternalCollisionAvoidance(robot=robot),
            local_min := LocalMinimumReached(),
        ]
    )
    statechart.add_node(node=EndMotion.when_true(node=local_min))
    statechart.add_node(node=CancelStatechart.when_true(node=distance_violated))

    executor.compile(
        statechart=statechart_origin.hand_over(statechart=statechart, executor=executor)
    )

    executor.tick_until_end(timeout=500)
    collisions = executor.context.world.collision_manager.compute_collisions()
    assert len(collisions.contacts) == 1
    assert collisions.contacts[0].distance < 0.049
    assert collisions.contacts[0].distance > 0.0
    assert len(cylinder_bot_world.collision_manager.collision_consumers) == 0


def test_update_collision_matrix_later(cylinder_bot_world: World):
    """
    Once a statechart that changed the temporary collision rules has ended, the
    collision matrix is rebuilt from new rules, and none of its collision consumers stay
    registered.
    """
    robot = cylinder_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    tip = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="bot")
    env1 = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="environment")
    env2 = cylinder_bot_world.get_kinematic_structure_entity_by_name(
        name="environment2"
    )

    executor = StatechartExecutor(
        context=StatechartContext(world=cylinder_bot_world),
        extensions=[MotionControl()],
    )
    statechart = Statechart(context=executor.context)
    statechart.add_nodes(
        nodes=[
            ExternalCollisionAvoidance(robot=robot),
            cart_goal_reached := CartesianPose(
                kinematic_chain=KinematicChain(root=cylinder_bot_world.root, tip=tip),
                goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1, reference_frame=cylinder_bot_world.root
                ),
            ),
            # The avoidance rules are in force until the robot is stuck in front of the
            # obstacle; only then do the rules allowing every collision start.
            Sequence(
                nodes=[
                    Parallel(
                        nodes=[
                            LocalMinimumReached(),
                            UpdateTemporaryCollisionRules(
                                temporary_rules=[
                                    AvoidCollisionBetweenGroups(
                                        buffer_zone_distance=0.05,
                                        violated_distance=0.0,
                                        body_group_a=[tip],
                                        body_group_b=[env1],
                                    )
                                ]
                            ),
                        ]
                    ),
                    Parallel(
                        nodes=[
                            ConstFalseNode(),
                            UpdateTemporaryCollisionRules(
                                temporary_rules=[AllowAllCollisions()]
                            ),
                        ]
                    ),
                ]
            ),
        ]
    )
    statechart.add_node(node=EndMotion.when_true(node=cart_goal_reached))

    executor.compile(statechart=statechart)

    executor.tick_until_end(timeout=500)
    statechart.draw(file_name=Path("muh.pdf"))
    cylinder_bot_world.collision_manager.clear_temporary_rules()
    cylinder_bot_world.collision_manager.add_temporary_rule(rule=AvoidAllCollisions())
    cylinder_bot_world.collision_manager.update_collision_matrix()
    collisions = executor.context.world.collision_manager.compute_collisions()
    assert len(collisions.contacts) == 1
    assert collisions.contacts[0].distance < 0.049
    assert len(cylinder_bot_world.collision_manager.collision_consumers) == 0


def test_consumer_cleanup_after_cancel(cylinder_bot_world: World):
    """
    A motion cancelled at its local minimum still leaves no collision consumer behind.
    """
    robot = cylinder_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    tip = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="bot")
    env1 = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="environment")
    env2 = cylinder_bot_world.get_kinematic_structure_entity_by_name(
        name="environment2"
    )

    executor = StatechartExecutor(
        context=StatechartContext(world=cylinder_bot_world),
        extensions=[MotionControl()],
    )
    statechart = Statechart(context=executor.context)
    statechart.add_nodes(
        nodes=[
            UpdateTemporaryCollisionRules(
                temporary_rules=[
                    AvoidCollisionBetweenGroups(
                        buffer_zone_distance=0.05,
                        violated_distance=0.0,
                        body_group_a=[tip],
                        body_group_b=[env1],
                    ),
                ]
            ),
            CartesianPose(
                kinematic_chain=KinematicChain(root=cylinder_bot_world.root, tip=tip),
                goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1, reference_frame=cylinder_bot_world.root
                ),
            ),
            ExternalCollisionAvoidance(robot=robot),
            local_min := LocalMinimumReached(),
        ]
    )
    statechart.add_node(
        node=Sequence(
            nodes=[
                CountTicks(ticks=5),
                CancelStatechart(exception=Exception("muh")),
            ]
        )
    )
    statechart.add_node(node=EndMotion.when_true(node=local_min))

    executor.compile(statechart=statechart)

    with pytest.raises(Exception, match="muh"):
        executor.tick_until_end(timeout=500)
    assert len(cylinder_bot_world.collision_manager.collision_consumers) == 0


def test_multiple_external_collision_avoidance_motions(cylinder_bot_world: World):
    """
    Two motions run one after another each leave no collision consumer behind.
    """
    robot = cylinder_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    tip = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="bot")
    env1 = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="environment")

    def run_motion(goal_x):
        """
        Drive the bot to ``goal_x`` while avoiding external collisions, until it reaches
        a local minimum.

        :param goal_x: Where along x the bot is sent.
        :return: The executor the motion ran in.
        """
        executor = StatechartExecutor(
            context=StatechartContext(world=cylinder_bot_world),
            extensions=[MotionControl()],
        )
        statechart = Statechart(context=executor.context)
        statechart.add_nodes(
            nodes=[
                UpdateTemporaryCollisionRules(
                    temporary_rules=[
                        AvoidCollisionBetweenGroups(
                            buffer_zone_distance=0.05,
                            violated_distance=0.0,
                            body_group_a=[tip],
                            body_group_b=[env1],
                        ),
                    ]
                ),
                CartesianPose(
                    kinematic_chain=KinematicChain(
                        root=cylinder_bot_world.root, tip=tip
                    ),
                    goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=goal_x, reference_frame=cylinder_bot_world.root
                    ),
                ),
                ExternalCollisionAvoidance(robot=robot),
                local_min := LocalMinimumReached(),
            ]
        )
        statechart.add_node(node=EndMotion.when_true(node=local_min))

        executor.compile(statechart=statechart)
        executor.tick_until_end(timeout=500)
        return executor

    # First motion
    run_motion(1.0)
    assert len(cylinder_bot_world.collision_manager.collision_consumers) == 0

    # Second motion
    run_motion(0.5)
    assert len(cylinder_bot_world.collision_manager.collision_consumers) == 0


def test_cancel_node_without_tasks_never_starts():
    statechart = Statechart(context=StatechartContext(world=World()))
    statechart.add_node(
        node=(cancel := _CancelBecauseSelfCollisionViolated(name="cancel", tasks=[]))
    )

    cancel.build()

    assert cancel.start_condition.is_constant_false()


def test_self_collision_avoidance_without_checked_body_combinations(
    cylinder_bot_world: World,
):
    robot = cylinder_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]

    executor = StatechartExecutor(
        context=StatechartContext(world=cylinder_bot_world),
        extensions=[MotionControl()],
    )
    statechart = Statechart(context=executor.context)
    statechart.add_nodes(
        nodes=[
            goal := SelfCollisionAvoidance(robot=robot),
            local_min := LocalMinimumReached(),
        ]
    )
    statechart.add_node(node=EndMotion.when_true(node=local_min))

    executor.compile(statechart=statechart)

    task, cancel = goal.nodes
    assert task.checked_combinations == []
    assert task.constraint_collection.inequality_constraints == []
    assert [cancel] == statechart.get_nodes_by_type(node_type=CancelStatechart)


def test_self_collision_avoidance(
    self_collision_bot_world: World, statechart_origin: StatechartOrigin
) -> None:

    robot = self_collision_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    l_tip = self_collision_bot_world.get_kinematic_structure_entity_by_name(
        name="l_tip"
    )
    r_tip = self_collision_bot_world.get_kinematic_structure_entity_by_name(
        name="r_tip"
    )
    l_thumb = self_collision_bot_world.get_kinematic_structure_entity_by_name(
        name="l_thumb"
    )
    r_thumb = self_collision_bot_world.get_kinematic_structure_entity_by_name(
        name="r_thumb"
    )

    executor = StatechartExecutor(
        context=StatechartContext(world=self_collision_bot_world),
        extensions=[MotionControl()],
    )
    statechart = Statechart(
        context=statechart_origin.create_building_context(executor=executor)
    )
    statechart.add_nodes(
        nodes=[
            UpdateTemporaryCollisionRules(
                temporary_rules=[
                    AvoidCollisionBetweenGroups(
                        buffer_zone_distance=0.25,
                        violated_distance=0.0,
                        body_group_a={l_thumb},
                        body_group_b={r_thumb},
                    ),
                ]
            ),
            SelfCollisionAvoidance(robot=robot),
            local_min := LocalMinimumReached(),
        ]
    )
    statechart.add_node(node=EndMotion.when_true(node=local_min))

    executed_statechart = statechart_origin.hand_over(
        statechart=statechart, executor=executor
    )
    executor.compile(statechart=executed_statechart)

    # 4 because of the base nodes + 1 task avoiding every self collision + 1 for CancelStatechart
    assert len(executed_statechart.nodes) == 4 + 1 + 1

    executor.tick_until_end(timeout=500)
    collisions = executor.context.world.collision_manager.compute_collisions()
    assert len(collisions.contacts) == 1
    for contact in collisions.contacts:
        assert contact.distance > 0.249
    assert len(self_collision_bot_world.collision_manager.collision_consumers) == 0


def test_avoid_collision_go_around_corner(pr2_with_box):
    """
    The PR2's right gripper reaches around the corner of a box without coming closer to
    it than the violated distance, which would cancel the motion.
    """
    r_tip = pr2_with_box.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    robot = pr2_with_box.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]

    executor = StatechartExecutor(
        context=StatechartContext(world=pr2_with_box), extensions=[MotionControl()]
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(
        node=UpdateTemporaryCollisionRules(
            temporary_rules=[
                AvoidExternalCollisions(
                    buffer_zone_distance=0.1, violated_distance=0.0, robot=robot
                )
            ]
        )
    )
    statechart.add_node(
        node=Sequence(
            nodes=[
                SetSeedConfiguration(
                    seed_configuration=JointState.from_str_dict(
                        mapping={
                            PR2Joint.RIGHT_ELBOW_FLEX: -1.29610152504,
                            PR2Joint.RIGHT_FOREARM_ROLL: -0.0301682323805,
                            PR2Joint.RIGHT_SHOULDER_LIFT: 1.20324921318,
                            PR2Joint.RIGHT_SHOULDER_PAN: -0.73456435706,
                            PR2Joint.RIGHT_UPPER_ARM_ROLL: -0.70790051778,
                            PR2Joint.RIGHT_WRIST_FLEX: -0.10001,
                            PR2Joint.RIGHT_WRIST_ROLL: 0.258268529825,
                            PR2Joint.LEFT_ELBOW_FLEX: -1.29610152504,
                            PR2Joint.LEFT_FOREARM_ROLL: 0.0301682323805,
                            PR2Joint.LEFT_SHOULDER_LIFT: 1.20324921318,
                            PR2Joint.LEFT_SHOULDER_PAN: 0.73456435706,
                            PR2Joint.LEFT_UPPER_ARM_ROLL: 0.70790051778,
                            PR2Joint.LEFT_WRIST_FLEX: -0.1001,
                            PR2Joint.LEFT_WRIST_ROLL: -0.258268529825,
                            PR2Joint.TORSO_LIFT: 0.2,
                            PR2Joint.HEAD_PAN: 0,
                            PR2Joint.HEAD_TILT: 0,
                            PR2Joint.LEFT_GRIPPER_LEFT_FINGER: 0.55,
                            PR2Joint.RIGHT_GRIPPER_LEFT_FINGER: 0.55,
                        },
                        world=pr2_with_box,
                    )
                ),
                Parallel(
                    nodes=[
                        CartesianPose(
                            kinematic_chain=KinematicChain(
                                root=pr2_with_box.root, tip=r_tip
                            ),
                            goal_pose=Pose3Dimensional.from_xyz_axis_angle(
                                x=0.8,
                                y=-0.38,
                                z=0.84,
                                axis=Vector3Dimensional.Y(),
                                angle=np.pi / 2.0,
                                reference_frame=pr2_with_box.root,
                            ),
                            weight=DefaultWeights.WEIGHT_BELOW_COLLISION_AVOIDANCE,
                        ),
                        ExternalCollisionAvoidance(robot=robot),
                    ]
                ),
            ]
        )
    )
    statechart.add_node(
        node=(
            distance_violated := ExternalCollisionDistanceMonitor(
                body=pr2_with_box.get_kinematic_structure_entity_by_name(
                    name="r_gripper_palm_link"
                ),
                distance_threshold=0.0,
            )
        ),
    )
    statechart.add_node(node=(local_min := LocalMinimumReached()))
    statechart.add_node(node=EndMotion.when_true(node=local_min))
    statechart.add_node(node=CancelStatechart.when_true(node=distance_violated))

    executor.compile(statechart=statechart)

    executor.tick_until_end(timeout=500)


def test_avoid_self_collision_with_l_arm(pr2_with_box):
    """
    The PR2's right arm moves past its left arm without the two touching, which would
    cancel the motion.
    """
    r_tip = pr2_with_box.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    l_forearm_link = pr2_with_box.get_kinematic_structure_entity_by_name(
        name="l_forearm_link"
    )
    r_palm_link = pr2_with_box.get_kinematic_structure_entity_by_name(
        name="r_gripper_palm_link"
    )
    base_footprint = pr2_with_box.get_kinematic_structure_entity_by_name(
        name="base_footprint"
    )
    robot = pr2_with_box.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]

    executor = StatechartExecutor(
        context=StatechartContext(world=pr2_with_box),
        extensions=[
            MotionControl(
                qp_controller_config=QPControllerConfig(
                    target_frequency=100,
                    braking_time=timedelta(seconds=0.289),
                )
            )
        ],
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(
        node=Sequence(
            nodes=[
                SetSeedConfiguration(
                    seed_configuration=JointState.from_str_dict(
                        mapping={
                            PR2Joint.RIGHT_ELBOW_FLEX: -1.43286344265,
                            PR2Joint.RIGHT_FOREARM_ROLL: -1.26465060073,
                            PR2Joint.RIGHT_SHOULDER_LIFT: 0.47990329056,
                            PR2Joint.RIGHT_SHOULDER_PAN: -0.281272240139,
                            PR2Joint.RIGHT_UPPER_ARM_ROLL: -0.528415402668,
                            PR2Joint.RIGHT_WRIST_FLEX: -1.18811419869,
                            PR2Joint.RIGHT_WRIST_ROLL: 2.26884630124,
                            PR2Joint.LEFT_ELBOW_FLEX: 0.0,
                            PR2Joint.LEFT_FOREARM_ROLL: 0.0,
                            PR2Joint.LEFT_SHOULDER_LIFT: 0.0,
                            PR2Joint.LEFT_SHOULDER_PAN: 0.0,
                            PR2Joint.LEFT_UPPER_ARM_ROLL: 0.0,
                            PR2Joint.LEFT_WRIST_FLEX: 0.0,
                            PR2Joint.LEFT_WRIST_ROLL: 0.0,
                        },
                        world=pr2_with_box,
                    )
                ),
                Parallel(
                    nodes=[
                        CartesianPose(
                            kinematic_chain=KinematicChain(
                                root=base_footprint, tip=r_tip
                            ),
                            goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                                x=0.2, reference_frame=r_tip
                            ),
                            weight=DefaultWeights.WEIGHT_ABOVE_COLLISION_AVOIDANCE,
                        ),
                        SelfCollisionAvoidance(robot=robot),
                    ],
                ),
            ],
        ),
    )
    statechart.add_node(
        node=(
            contact := SelfCollisionDistanceMonitor(
                body_a=r_palm_link, body_b=l_forearm_link, distance_threshold=0.01
            )
        )
    )
    statechart.add_node(node=(local_min := LocalMinimumReached()))
    statechart.add_node(node=EndMotion.when_true(node=local_min))
    statechart.add_node(node=CancelStatechart.when_true(node=contact))

    executor.compile(statechart=statechart)

    assert len(statechart.nodes) == 13

    executor.tick_until_end(timeout=500)


# %% one task avoiding every collision


def _compile_collision_avoidance(
    world: World, goal: StatechartNode, *nodes: StatechartNode
) -> StatechartExecutor:
    """
    :param world: The world the robot of `goal` stands in.
    :param goal: The collision avoidance goal to compile.
    :param nodes: Further nodes running next to it.
    :return: An executor that compiled `goal` and `nodes` into one statechart.
    """
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )
    statechart = Statechart(context=executor.context)
    statechart.add_nodes(nodes=[goal, *nodes, local_min := LocalMinimumReached()])
    statechart.add_node(node=EndMotion.when_true(node=local_min))
    executor.compile(statechart=statechart)
    return executor


def _weights(task: Task) -> list[float]:
    """
    :param task: A built task.
    :return: The current weight of every inequality constraint of `task`, in order.
    """
    return [
        float(constraint.quadratic_weight.evaluate()[0])
        for constraint in task.constraint_collection.inequality_constraints
    ]


def test_self_collision_avoidance_avoids_every_checked_combination_in_one_task(
    self_collision_bot_world: World,
) -> None:
    robot = self_collision_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    goal = SelfCollisionAvoidance(robot=robot)

    executor = _compile_collision_avoidance(self_collision_bot_world, goal)

    task, cancel = goal.nodes
    assert isinstance(task, _SelfCollisionAvoidanceTask)
    assert isinstance(cancel, _CancelBecauseSelfCollisionViolated)
    manager = executor.context.require_extension(
        extension_type=MotionControlContext
    ).self_collision_manager
    assert task.checked_combinations == list(manager.registered_group_combinations)
    assert task.avoided_contacts == [
        contact
        for combination in manager.registered_group_combinations
        for contact in manager.avoided_contacts_of(combination=combination)
    ]
    assert len(task.constraint_collection.inequality_constraints) == len(
        task.avoided_contacts
    )


def test_self_collision_avoidance_avoids_the_closest_contacts_of_a_combination(
    self_collision_bot_world: World,
) -> None:
    """
    Each hand holds a tip and a thumb, so the two hands touch in several places at once.

    Avoiding only the closest of them leaves the next closest free to close the gap
    within one control cycle.
    """
    world = self_collision_bot_world
    robot = world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    left_hand = {
        world.get_kinematic_structure_entity_by_name(name="l_tip"),
        world.get_kinematic_structure_entity_by_name(name="l_thumb"),
    }
    right_hand = {
        world.get_kinematic_structure_entity_by_name(name="r_tip"),
        world.get_kinematic_structure_entity_by_name(name="r_thumb"),
    }
    world.collision_manager.max_avoided_bodies_rules.append(
        MaxAvoidedCollisionsOverride(value=2, bodies=left_hand | right_hand)
    )
    goal = SelfCollisionAvoidance(robot=robot)
    executor = _compile_collision_avoidance(
        world,
        goal,
        UpdateTemporaryCollisionRules(
            temporary_rules=[
                AvoidCollisionBetweenGroups(
                    buffer_zone_distance=1.0,
                    violated_distance=0.0,
                    body_group_a=left_hand,
                    body_group_b=right_hand,
                ),
            ]
        ),
    )

    executor.tick()

    task = goal.nodes[0]
    manager = executor.context.require_extension(
        extension_type=MotionControlContext
    ).self_collision_manager
    (hands,) = [
        combination
        for combination in task.checked_combinations
        if combination.group_a.root in left_hand | right_hand
        and combination.group_b.root in left_hand | right_hand
    ]
    contacts = manager.last_closest_contacts[hands]
    assert len(contacts) == 4
    avoided_distances = [
        manager.get_contact_distance_symbol(contact=contact).evaluate()[0]
        for contact in manager.avoided_contacts_of(combination=hands)
    ]
    assert avoided_distances == pytest.approx(
        sorted(contact.distance for contact in contacts)[:2]
    )


def test_external_collision_avoidance_avoids_every_closest_object_in_one_task(
    cylinder_bot_world: World,
) -> None:
    robot = cylinder_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    goal = ExternalCollisionAvoidance(robot=robot)

    executor = _compile_collision_avoidance(cylinder_bot_world, goal)

    task, cancel = goal.nodes
    assert isinstance(task, _ExternalCollisionAvoidanceTask)
    assert isinstance(cancel, _CancelBecauseExternalCollisionViolated)
    manager = executor.context.require_extension(
        extension_type=MotionControlContext
    ).external_collision_manager
    assert task.avoided_contacts == [
        contact
        for group in manager.registered_groups
        for contact in manager.avoided_contacts_of(group=group)
    ]
    assert len(task.constraint_collection.inequality_constraints) == len(
        task.avoided_contacts
    )


def test_only_self_collision_combinations_with_collision_data_weigh_anything(
    self_collision_bot_world: World,
) -> None:
    robot = self_collision_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    l_thumb = self_collision_bot_world.get_kinematic_structure_entity_by_name(
        name="l_thumb"
    )
    r_thumb = self_collision_bot_world.get_kinematic_structure_entity_by_name(
        name="r_thumb"
    )
    goal = SelfCollisionAvoidance(robot=robot)
    executor = _compile_collision_avoidance(
        self_collision_bot_world,
        goal,
        UpdateTemporaryCollisionRules(
            temporary_rules=[
                AvoidCollisionBetweenGroups(
                    buffer_zone_distance=0.25,
                    violated_distance=0.0,
                    body_group_a={l_thumb},
                    body_group_b={r_thumb},
                ),
            ]
        ),
    )

    executor.tick()

    task = goal.nodes[0]
    manager = executor.context.require_extension(
        extension_type=MotionControlContext
    ).self_collision_manager
    with_data = [
        combination in manager.last_closest_contacts
        for combination in task.checked_combinations
    ]
    assert any(with_data) and not all(with_data)
    assert _weights(task) == [
        DefaultWeights.WEIGHT_COLLISION_AVOIDANCE if has_data else 0.0
        for has_data in with_data
    ]


def test_only_closest_objects_with_collision_data_weigh_anything(
    cylinder_bot_world: World,
) -> None:
    robot = cylinder_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    tip = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="bot")
    environment = cylinder_bot_world.get_kinematic_structure_entity_by_name(
        name="environment"
    )
    goal = ExternalCollisionAvoidance(robot=robot)
    executor = _compile_collision_avoidance(
        cylinder_bot_world,
        goal,
        UpdateTemporaryCollisionRules(
            temporary_rules=[
                AvoidCollisionBetweenGroups(
                    buffer_zone_distance=10.0,
                    violated_distance=0.0,
                    body_group_a=[tip],
                    body_group_b=[environment],
                )
            ]
        ),
    )

    executor.tick()

    task = goal.nodes[0]
    manager = executor.context.require_extension(
        extension_type=MotionControlContext
    ).external_collision_manager
    with_data = [
        contact.rank < len(manager.last_closest_contacts[contact.group])
        for contact in task.avoided_contacts
    ]
    assert any(with_data) and not all(with_data)
    assert _weights(task) == [
        DefaultWeights.WEIGHT_COLLISION_AVOIDANCE if has_data else 0.0
        for has_data in with_data
    ]


# %% buffer zones scaled by the distance to a goal


def _linear_scaling_at_goal(
    world: World, *, x: float = 0.0, y: float = 0.0, full_scale_goal_distance: float
) -> LinearBufferZoneScaling:
    """
    :param world: The world the goal point is in.
    :param x: The x coordinate of the goal point, relative to the root of `world`.
    :param y: The y coordinate of the goal point, relative to the root of `world`.
    :param full_scale_goal_distance: The goal distance from which on the factor is
        maximal.
    :return: A linear scaling towards that goal point.
    """
    return LinearBufferZoneScaling(
        goal_point=Point3Dimensional(x=x, y=y, reference_frame=world.root),
        full_scale_goal_distance=full_scale_goal_distance,
    )


def _scale_factor_at_root(scaling: LinearBufferZoneScaling, world: World) -> float:
    """
    :param scaling: The scaling to evaluate.
    :param world: The world its goal point is in.
    :return: The factor of a contact point at the root of `world`.
    """
    return scaling.scale_factor(
        world=world, root_P_contact_point=Point3Dimensional(reference_frame=world.root)
    ).evaluate()[0]


def test_linear_buffer_zone_scaling_is_proportional_to_the_goal_distance(
    cylinder_bot_world: World,
) -> None:
    """
    A contact point a quarter of the full scale goal distance away from the goal gets a
    factor of a quarter.
    """
    scaling = _linear_scaling_at_goal(
        cylinder_bot_world, x=0.25, full_scale_goal_distance=1.0
    )

    assert _scale_factor_at_root(scaling, cylinder_bot_world) == pytest.approx(0.25)


def test_linear_buffer_zone_scaling_stops_at_its_minimum_close_to_the_goal(
    cylinder_bot_world: World,
) -> None:
    """
    A contact point at the goal gets the minimum factor, not zero.
    """
    scaling = _linear_scaling_at_goal(cylinder_bot_world, full_scale_goal_distance=1.0)

    assert _scale_factor_at_root(scaling, cylinder_bot_world) == pytest.approx(
        scaling.minimum_scale_factor
    )


def test_linear_buffer_zone_scaling_stops_at_its_maximum_far_from_the_goal(
    cylinder_bot_world: World,
) -> None:
    """
    A contact point beyond the full scale goal distance gets the maximum factor.
    """
    scaling = _linear_scaling_at_goal(
        cylinder_bot_world, x=2.0, full_scale_goal_distance=1.0
    )

    assert _scale_factor_at_root(scaling, cylinder_bot_world) == pytest.approx(
        scaling.maximum_scale_factor
    )


@dataclass(kw_only=True)
class ContactWithData:
    """
    The collision data one constraint of an external collision avoidance task read.
    """

    lower_error: float
    """
    The lower error of the constraint.
    """

    distance: float
    """
    The distance of the contact.
    """

    root_P_point_on_robot: Point3Dimensional
    """
    The closest point of the contact on the robot, relative to the root of the world.
    """


def _contacts_with_data(
    *, executor: StatechartExecutor, task: _ExternalCollisionAvoidanceTask
) -> list[ContactWithData]:
    """
    :param executor: The executor that ticked `task`.
    :param task: A built external collision avoidance task.
    :return: The collision data of every constraint whose contact has any.
    """
    manager = executor.context.require_extension(
        extension_type=MotionControlContext
    ).external_collision_manager
    return [
        ContactWithData(
            lower_error=float(constraint.lower_bound.evaluate()[0]),
            distance=float(
                manager.get_contact_distance_symbol(contact=contact).evaluate()[0]
            ),
            root_P_point_on_robot=Point3Dimensional.from_iterable(
                data=manager.closest_points_of(contact=contact).root_P_point_on_body_a[
                    :3
                ],
                reference_frame=executor.context.world.root,
            ),
        )
        for contact, constraint in zip(
            task.avoided_contacts, task.constraint_collection.inequality_constraints
        )
        if contact.rank < len(manager.last_closest_contacts[contact.group])
    ]


def _avoid_bot_and_environments(
    world: World,
    *,
    buffer_zone_distance: float,
    violated_distance: float,
    environment_names: tuple[str, ...] = ("environment",),
) -> UpdateTemporaryCollisionRules:
    """
    :param world: The cylinder bot world.
    :param buffer_zone_distance: The configured buffer zone between bot and environment.
    :param violated_distance: The configured violated distance between them.
    :param environment_names: The names of the environment bodies the bot avoids.
    :return: A node avoiding collisions between the bot and those environment bodies.
    """
    return UpdateTemporaryCollisionRules(
        temporary_rules=[
            AvoidCollisionBetweenGroups(
                buffer_zone_distance=buffer_zone_distance,
                violated_distance=violated_distance,
                body_group_a=[world.get_kinematic_structure_entity_by_name(name="bot")],
                body_group_b=[
                    world.get_kinematic_structure_entity_by_name(name=name)
                    for name in environment_names
                ],
            )
        ]
    )


def test_each_external_contact_is_scaled_by_its_own_distance_to_the_goal(
    cylinder_bot_world: World,
) -> None:
    """
    The goal lies between the bot and the second environment body, so the contacts with
    both bodies get different factors.

    Every scaled buffer zone stays below the gap of its contact, so the bot stands still
    and the collision data stays where the constraints read it.
    """
    robot = cylinder_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    scaling = _linear_scaling_at_goal(
        cylinder_bot_world, y=0.3, full_scale_goal_distance=2.0
    )
    goal = ExternalCollisionAvoidance(robot=robot, buffer_zone_scaling=scaling)
    buffer_zone_distance = 1.0
    executor = _compile_collision_avoidance(
        cylinder_bot_world,
        goal,
        _avoid_bot_and_environments(
            cylinder_bot_world,
            buffer_zone_distance=buffer_zone_distance,
            violated_distance=0.0,
            environment_names=("environment", "environment2"),
        ),
    )

    executor.tick()

    contacts = _contacts_with_data(executor=executor, task=goal.nodes[0])
    factors = [
        scaling.scale_factor(
            world=cylinder_bot_world,
            root_P_contact_point=contact.root_P_point_on_robot,
        ).evaluate()[0]
        for contact in contacts
    ]
    assert len(contacts) == 2
    assert factors[0] != pytest.approx(factors[1])
    assert [contact.lower_error for contact in contacts] == pytest.approx(
        [
            factor * buffer_zone_distance - contact.distance
            for factor, contact in zip(factors, contacts)
        ],
        abs=1e-5,
    )


def test_scaled_buffer_zone_never_drops_below_the_violated_distance(
    cylinder_bot_world: World,
) -> None:
    """
    A contact whose scaled buffer zone would be smaller than its violated distance is
    kept outside its violated distance instead.
    """
    robot = cylinder_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    scaling = _linear_scaling_at_goal(
        cylinder_bot_world, full_scale_goal_distance=100.0
    )
    goal = ExternalCollisionAvoidance(robot=robot, buffer_zone_scaling=scaling)
    violated_distance = 0.2
    executor = _compile_collision_avoidance(
        cylinder_bot_world,
        goal,
        _avoid_bot_and_environments(
            cylinder_bot_world,
            buffer_zone_distance=1.0,
            violated_distance=violated_distance,
        ),
    )

    executor.tick()

    contacts = _contacts_with_data(executor=executor, task=goal.nodes[0])
    assert len(contacts) == 1
    assert contacts[0].lower_error == pytest.approx(
        violated_distance - contacts[0].distance
    )


def test_scaled_buffer_zone_lets_the_bot_come_closer_to_an_obstacle_at_its_goal(
    cylinder_bot_world: World, statechart_origin: StatechartOrigin
) -> None:
    """
    The goal is the center of the obstacle, so the bot stops where its gap to the
    obstacle equals the buffer zone scaled at its contact point, well inside the
    configured buffer zone.
    """
    robot = cylinder_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    tip = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="bot")
    scaling = _linear_scaling_at_goal(
        cylinder_bot_world, x=1.0, full_scale_goal_distance=1.0
    )
    buffer_zone_distance = 0.05
    executor = StatechartExecutor(
        context=StatechartContext(world=cylinder_bot_world),
        pacer=SimulationPacer(real_time_factor=2),
        extensions=[MotionControl()],
    )
    statechart = Statechart(
        context=statechart_origin.create_building_context(executor=executor)
    )
    statechart.add_nodes(
        nodes=[
            _avoid_bot_and_environments(
                cylinder_bot_world,
                buffer_zone_distance=buffer_zone_distance,
                violated_distance=0.0,
            ),
            CartesianPosition(
                kinematic_chain=KinematicChain(root=cylinder_bot_world.root, tip=tip),
                goal_point=scaling.goal_point,
            ),
            ExternalCollisionAvoidance(robot=robot, buffer_zone_scaling=scaling),
            local_min := LocalMinimumReached(),
        ]
    )
    statechart.add_node(node=EndMotion.when_true(node=local_min))
    executor.compile(
        statechart=statechart_origin.hand_over(statechart=statechart, executor=executor)
    )

    executor.tick_until_end(timeout=500)

    world = executor.context.world
    collisions = world.collision_manager.compute_collisions()
    assert len(collisions.contacts) == 1
    (contact,) = collisions.contacts
    factor = scaling.scale_factor(
        world=world,
        root_P_contact_point=Point3Dimensional.from_iterable(
            data=contact.root_P_point_on_body_a[:3], reference_frame=world.root
        ),
    ).evaluate()[0]
    assert factor < 0.5
    assert contact.distance == pytest.approx(factor * buffer_zone_distance, abs=2e-3)


# %% collision check counting


@dataclass(kw_only=True)
class CollisionCheckCountingObserver(CollisionConsumer):
    """
    Passive collision consumer that records how often collisions were computed.

    Being passive, it never causes collision checking itself, so its count reflects only
    the checks that other consumers required.
    """

    collision_check_count: int = field(init=False, default=0)
    """
    Number of collision computations observed while registered.
    """

    @called_positionally
    def on_compute_collisions(self, collision_results: CollisionCheckingResult):
        self.collision_check_count += 1

    @called_positionally
    def on_world_model_update(self, *, world: World):
        pass

    def on_collision_matrix_update(self):
        pass


def _create_counting_executor(world: World) -> StatechartExecutor:
    """
    :return: An executor with motion control acting in `world`, for counting collision
        checks.
    """
    return StatechartExecutor(
        context=StatechartContext(world=world),
        extensions=[
            MotionControl(
                qp_controller_config=QPControllerConfig(
                    target_frequency=100,
                    braking_time=timedelta(seconds=0.289),
                )
            )
        ],
    )


def _build_arms_crossing_statechart(
    executor: StatechartExecutor, collision_avoidance: bool
) -> Statechart:
    """
    Builds a statechart that drives the right gripper into the left arm.

    :param executor: The executor whose world the goal refers to.
    :param collision_avoidance: Whether a self collision avoidance node is part of the
        goal.
    """
    world = executor.context.world
    r_tip = world.get_kinematic_structure_entity_by_name(name="r_gripper_tool_frame")
    base_footprint = world.get_kinematic_structure_entity_by_name(name="base_footprint")

    statechart = Statechart(context=executor.context)
    statechart.add_node(
        node=(
            goal := Sequence(
                nodes=[
                    SetSeedConfiguration(
                        seed_configuration=JointState.from_str_dict(
                            mapping={
                                PR2Joint.RIGHT_ELBOW_FLEX: -1.43286344265,
                                PR2Joint.RIGHT_FOREARM_ROLL: -1.26465060073,
                                PR2Joint.RIGHT_SHOULDER_LIFT: 0.47990329056,
                                PR2Joint.RIGHT_SHOULDER_PAN: -0.281272240139,
                                PR2Joint.RIGHT_UPPER_ARM_ROLL: -0.528415402668,
                                PR2Joint.RIGHT_WRIST_FLEX: -1.18811419869,
                                PR2Joint.RIGHT_WRIST_ROLL: 2.26884630124,
                                PR2Joint.LEFT_ELBOW_FLEX: 0.0,
                                PR2Joint.LEFT_FOREARM_ROLL: 0.0,
                                PR2Joint.LEFT_SHOULDER_LIFT: 0.0,
                                PR2Joint.LEFT_SHOULDER_PAN: 0.0,
                                PR2Joint.LEFT_UPPER_ARM_ROLL: 0.0,
                                PR2Joint.LEFT_WRIST_FLEX: 0.0,
                                PR2Joint.LEFT_WRIST_ROLL: 0.0,
                            },
                            world=world,
                        )
                    ),
                    CartesianPose(
                        kinematic_chain=KinematicChain(root=base_footprint, tip=r_tip),
                        goal_pose=Pose3Dimensional.from_xyz_rpy(
                            x=0.2, reference_frame=r_tip
                        ),
                        weight=DefaultWeights.WEIGHT_ABOVE_COLLISION_AVOIDANCE,
                    ),
                ],
            )
        ),
    )
    statechart.add_node(node=EndMotion.when_true(node=goal))
    if collision_avoidance:
        robot = world.get_semantic_annotations_by_type(
            semantic_annotation_type=AbstractRobot
        )[0]
        statechart.add_node(node=SelfCollisionAvoidance(robot=robot))
    return statechart


def _run_and_count_collision_checks(
    executor: StatechartExecutor, statechart: Statechart
) -> CollisionCheckCountingObserver:
    """
    Executes the statechart and returns the observer that counted the collision checks.
    """
    world = executor.context.world
    observer = CollisionCheckCountingObserver()
    world.collision_manager.add_collision_consumer(consumer=observer)
    executor.compile(statechart=statechart)
    executor.tick_until_end(timeout=500)
    world.collision_manager.remove_collision_consumer(consumer=observer)
    return observer


def test_collisions_are_not_computed_without_collision_nodes(pr2_with_box):
    executor = _create_counting_executor(pr2_with_box)
    statechart = _build_arms_crossing_statechart(executor, collision_avoidance=False)

    for node in statechart.nodes:
        assert not isinstance(node, SelfCollisionAvoidance)
        assert not isinstance(node, ExternalCollisionAvoidance)

    observer = _run_and_count_collision_checks(executor, statechart)
    assert observer.collision_check_count == 0


def test_collisions_are_computed_with_collision_avoidance_node(pr2_with_box):
    executor = _create_counting_executor(pr2_with_box)
    statechart = _build_arms_crossing_statechart(executor, collision_avoidance=True)

    observer = _run_and_count_collision_checks(executor, statechart)
    assert observer.collision_check_count > 0


def test_collisions_are_computed_for_a_distance_monitor_alone(pr2_with_box):
    """
    A distance monitor without collision avoidance still has collisions computed for it.
    """
    executor = _create_counting_executor(pr2_with_box)
    statechart = _build_arms_crossing_statechart(executor, collision_avoidance=False)
    statechart.add_node(
        node=ExternalCollisionDistanceMonitor(
            body=pr2_with_box.get_kinematic_structure_entity_by_name(
                name="r_gripper_palm_link"
            ),
            distance_threshold=0.0,
        )
    )

    observer = _run_and_count_collision_checks(executor, statechart)
    assert observer.collision_check_count > 0


@pytest.fixture
def executor_driving_into_obstacles(
    cylinder_bot_world: World, statechart_origin: StatechartOrigin
) -> StatechartExecutor:
    """
    :return: An executor compiled with a motion that drives the bot between obstacles
        closer than collision avoidance allows.
    """
    root = cylinder_bot_world.root
    with cylinder_bot_world.modify_world():
        env2 = Body(
            name=PrefixedName(name="environment2"),
            collision=ShapeCollection(shapes=[Cylinder(width=0.5, height=0.1)]),
        )
        env_connection = FixedConnection(
            parent=root,
            child=env2,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0.75
            ),
        )
        cylinder_bot_world.add_connection(connection=env_connection)

        env3 = Body(
            name=PrefixedName(name="environment3"),
            collision=ShapeCollection(shapes=[Cylinder(width=0.5, height=0.1)]),
        )
        env_connection = FixedConnection(
            parent=root,
            child=env3,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1.25
            ),
        )
        cylinder_bot_world.add_connection(connection=env_connection)
        env4 = Body(
            name=PrefixedName(name="environment4"),
            collision=ShapeCollection(shapes=[Cylinder(width=0.5, height=0.1)]),
        )
        env_connection = FixedConnection(
            parent=root,
            child=env4,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, y=-0.25
            ),
        )
        cylinder_bot_world.add_connection(connection=env_connection)
        env5 = Body(
            name=PrefixedName(name="environment5"),
            collision=ShapeCollection(shapes=[Cylinder(width=0.5, height=0.1)]),
        )
        env_connection = FixedConnection(
            parent=root,
            child=env5,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, y=0.25
            ),
        )
        cylinder_bot_world.add_connection(connection=env_connection)

    tip = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="bot")

    executor = StatechartExecutor(
        context=StatechartContext(world=cylinder_bot_world),
        extensions=[MotionControl()],
    )
    statechart = Statechart(
        context=statechart_origin.create_building_context(executor=executor)
    )
    # In force for the whole motion, next to the steps below.
    statechart.add_node(
        node=UpdateTemporaryCollisionRules(
            temporary_rules=[
                AvoidAllCollisions(
                    buffer_zone_distance=0.05,
                    violated_distance=0.0,
                )
            ]
        )
    )
    statechart.add_node(
        node=Sequence(
            nodes=[
                SetOdometry(
                    base_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=1, reference_frame=cylinder_bot_world.root
                    )
                ),
                Parallel(
                    nodes=[
                        CartesianPose(
                            kinematic_chain=KinematicChain(
                                root=cylinder_bot_world.root, tip=tip
                            ),
                            goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                                x=1, reference_frame=cylinder_bot_world.root
                            ),
                        ),
                        ExternalCollisionAvoidance(),
                    ]
                ),
            ]
        )
    )
    statechart.add_node(node=(local_min := LocalMinimumReached()))
    statechart.add_node(node=EndMotion.when_true(node=local_min))

    executor.compile(
        statechart=statechart_origin.hand_over(statechart=statechart, executor=executor)
    )
    return executor


def test_hard_constraints_violated(
    executor_driving_into_obstacles: StatechartExecutor,
) -> None:
    """
    A motion that brings bodies closer than allowed is cancelled, naming each of them.
    """
    with pytest.raises(CollisionViolatedError) as exc_info:
        executor_driving_into_obstacles.tick_until_end()
    assert len(exc_info.value.violated_collisions) == 2


def test_violated_body_pairs_survive_storing_the_history(
    executor_driving_into_obstacles: StatechartExecutor,
) -> None:
    """
    The body pairs that came too close are still known once the state history is stored
    and read back.
    """
    from cramph.orm.ormatic_interface import StatechartMappingDAO
    from giskardpy.orm.ormatic_interface import Base

    with pytest.raises(CollisionViolatedError) as exc_info:
        executor_driving_into_obstacles.tick_until_end()
    statechart = executor_driving_into_obstacles.statechart

    session = Session(create_engine("sqlite:///:memory:"))
    Base.metadata.create_all(bind=session.bind)
    session.add(to_data_access_object(source_object=statechart))
    session.commit()
    session.expunge_all()
    statechart_read_back = (
        session.scalars(select(StatechartMappingDAO)).one().from_data_access_object()
    )
    read_back = statechart_read_back.state_history.latest_item.cancellation_error

    assert [
        (violation.closest_points.body_a, violation.closest_points.body_b)
        for violation in read_back.violated_collisions
    ] == [
        (violation.closest_points.body_a, violation.closest_points.body_b)
        for violation in exc_info.value.violated_collisions
    ]


@pytest.mark.parametrize(
    "fix_name, tool_frame_id, robot_type",
    [
        ("tracy_world", "r_gripper_tool_frame", Tracy),
        ("daisy_world", "right_gripper_tool_frame", DAiSy),
    ],
)
def test_collision_for_robot_with_static_base(
    fix_name, tool_frame_id, robot_type, request, rclpy_node
):
    """
    A robot with a fixed base reaches towards an obstacle without its gripper
    penetrating it.
    """
    world = request.getfixturevalue(fix_name)
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=robot_type)[
        0
    ]

    tool_frame = world.get_body_by_name(name=tool_frame_id)
    with world.modify_world():
        obstacle = Body(
            name=PrefixedName(name="obstacle"),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=0.4, y=0.4, z=0.4))]),
        )
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                world=world,
                parent=world.root,
                child=obstacle,
                name=PrefixedName(name="obstacle_conn"),
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.5, y=0.5, z=1, reference_frame=world.root
                ),
            )
        )

    executor = StatechartExecutor(
        context=StatechartContext(world=world),
        pacer=SimulationPacer(real_time_factor=2),
        extensions=[MotionControl()],
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(
        node=(
            goal := Parallel(
                nodes=[
                    CartesianPosition(
                        kinematic_chain=KinematicChain(root=world.root, tip=tool_frame),
                        goal_point=Point3Dimensional(
                            0.5, 0.5, 1, reference_frame=world.root
                        ),
                    ),
                    ExternalCollisionAvoidance(robot=robot),
                    SelfCollisionAvoidance(robot=robot),
                ],
                minimum_success=1,
            )
        )
    )
    statechart.add_node(node=(local_min := LocalMinimumReached()))
    statechart.add_node(node=CancelStatechart.when_true(node=local_min))
    statechart.add_node(node=EndMotion.when_true(node=goal))

    executor.compile(statechart=statechart)
    with pytest.raises(Exception):
        # Either Timeout or CancelStatechart Execption
        executor.tick_until_end(timeout=500)

    # Verify no contact between the gripper and the obstacle
    collisions = executor.context.world.collision_manager.compute_collisions()
    for contact in collisions.contacts:
        if obstacle in (contact.body_a, contact.body_b):
            assert contact.distance >= 0, (
                f"Gripper penetrated the obstacle (distance={contact.distance:.4f}m)."
                "ExternalCollisionAvoidance is not avoiding the obstacle."
            )


@pytest.mark.flaky(reruns=3)
def test_repeated_collision_pr2_apartment_does_not_increase_execution_time(
    pr2_apartment_world,
):
    """
    Moving the PR2 into collision in the apartment again and again does not make the
    later motions slower than the first.
    """
    world = deepcopy(pr2_apartment_world)

    tool_frame = world.get_body_by_name(name="r_gripper_tool_frame")
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=PR2)[0]

    left_arm_park = robot.left_arm.get_joint_state_by_type(
        state_type=StaticJointState.PARK
    )
    right_arm_park = robot.right_arm.get_joint_state_by_type(
        state_type=StaticJointState.PARK
    )
    left_arm_park.apply_to(world=world)
    right_arm_park.apply_to(world=world)

    body = world.get_body_by_name(name="handle_cab11_t")

    execution_times = []
    for i in range(10):
        executor = StatechartExecutor(
            context=StatechartContext(world=world), extensions=[MotionControl()]
        )
        statechart = Statechart(context=executor.context)
        statechart.add_nodes(
            nodes=[
                UpdateTemporaryCollisionRules(
                    temporary_rules=[
                        AvoidExternalCollisions(robot=robot),
                        AllowCollisionBetweenGroups(
                            body_group_a=[
                                b
                                for b in robot.right_arm.end_effector.bodies
                                if b.has_collision()
                            ],
                            body_group_b=[
                                b
                                for b in world.bodies
                                if "apartment" in str(b.name) and b.has_collision()
                            ],
                        ),
                    ]
                ),
                CartesianPose(
                    kinematic_chain=KinematicChain(root=world.root, tip=tool_frame),
                    goal_pose=body.global_pose,
                ),
                ExternalCollisionAvoidance(robot=robot),
                SelfCollisionAvoidance(robot=robot),
            ]
        )
        statechart.add_node(node=EndMotion.when_true(node=statechart.nodes[1]))

        executor.compile(statechart=statechart)
        with world.reset_state_context():
            start_time = time.time()
            executor.tick_until_end(timeout=500)
            end_time = time.time()
            execution_times.append(end_time - start_time)

    # Split execution times into two halves
    half = len(execution_times) // 2
    first_half_median = np.median(execution_times[:half])
    second_half_median = np.median(execution_times[half:])

    # Assert that the second half is not significantly slower than the first half.
    # We allow a small margin (e.g., 20%) for natural noise.
    assert second_half_median <= first_half_median * 1.2, (
        f"Execution time is increasing: first half median {first_half_median:.4f}s, "
        f"second half median {second_half_median:.4f}s"
    )


# %% rules for a single end effector


def test_end_effector_rules_free_only_that_end_effector(pr2_world_copy) -> None:
    """
    The rules built for an end effector allow collisions for that end effector and
    nothing else.
    """
    robot = pr2_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=PR2
    )[0]
    end_effector = robot.left_arm.end_effector

    node = UpdateTemporaryCollisionRules.for_end_effector(end_effector=end_effector)

    assert [type(rule) for rule in node.temporary_rules] == [
        AllowCollisionForEndEffector
    ]
    assert node.temporary_rules[0].end_effector is end_effector


# %% rules in force while a rules node is built


def test_building_a_rules_node_keeps_the_temporary_rules_in_force(
    cylinder_bot_world: World,
) -> None:
    collision_manager = cylinder_bot_world.collision_manager
    rule_in_force = AllowAllCollisions()
    collision_manager.add_temporary_rule(rule=rule_in_force)
    executor = StatechartExecutor(
        context=StatechartContext(world=cylinder_bot_world),
        extensions=[MotionControl()],
    )
    statechart = Statechart(context=executor.context)
    rules_node = UpdateTemporaryCollisionRules(temporary_rules=[AvoidAllCollisions()])
    statechart.add_node(node=Sequence(nodes=[ConstFalseNode(), rules_node]))

    executor.compile(statechart=statechart)

    assert rules_node.life_cycle_state == LifeCycleValue.NOT_STARTED
    assert collision_manager.temporary_rules == [rule_in_force]


# %% how long the rules of a rules node are in force


def _executor_of(world: World) -> StatechartExecutor:
    """
    :return: An executor running motion statecharts in `world`.
    """
    return StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )


def test_rules_nodes_running_at_once_keep_the_rules_of_each_other_in_force(
    pr2_world_copy: World,
) -> None:
    robot = pr2_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=PR2
    )[0]
    left = UpdateTemporaryCollisionRules(
        temporary_rules=[
            AllowCollisionForEndEffector(end_effector=robot.left_arm.end_effector)
        ]
    )
    right = UpdateTemporaryCollisionRules(
        temporary_rules=[
            AllowCollisionForEndEffector(end_effector=robot.right_arm.end_effector)
        ]
    )
    executor = _executor_of(pr2_world_copy)
    statechart = Statechart(context=executor.context)
    statechart.add_nodes(nodes=[left, right])

    executor.compile(statechart=statechart)
    executor.tick()

    assert pr2_world_copy.collision_manager.temporary_rules == [
        *left.temporary_rules,
        *right.temporary_rules,
    ]


def test_the_rules_of_a_rules_node_are_out_of_force_once_it_ended(
    cylinder_bot_world: World,
) -> None:
    collision_manager = cylinder_bot_world.collision_manager
    rule_in_force = AllowAllCollisions()
    collision_manager.add_temporary_rule(rule=rule_in_force)
    executor = _executor_of(cylinder_bot_world)
    statechart = Statechart(context=executor.context)
    rules_node = UpdateTemporaryCollisionRules(temporary_rules=[AllowAllCollisions()])
    statechart.add_node(node=Sequence(nodes=[rules_node, ConstFalseNode()]))

    executor.compile(statechart=statechart)
    executor.tick()
    executor.tick()

    assert rules_node.life_cycle_state.is_terminal
    assert collision_manager.temporary_rules == [rule_in_force]


def test_rules_nodes_whose_order_changes_what_is_checked_do_not_run_at_once(
    cylinder_bot_world: World,
) -> None:
    executor = _executor_of(cylinder_bot_world)
    statechart = Statechart(context=executor.context)
    statechart.add_nodes(
        nodes=[
            UpdateTemporaryCollisionRules(temporary_rules=[AvoidAllCollisions()]),
            UpdateTemporaryCollisionRules(temporary_rules=[AllowAllCollisions()]),
        ]
    )

    with pytest.raises(TemporaryCollisionRulesDependOnOrder):
        executor.compile(statechart=statechart)
        executor.tick()


# %% PR2 self collision with attached objects


def attach_box(
    world: World,
    name: str,
    size: tuple[float, float, float],
    parent: KinematicStructureEntity,
    pose: HomogeneousTransformationMatrix3Dimensional,
) -> Body:
    """
    Adds a box rigidly attached to ``parent`` at ``pose``.

    :return: The added box.
    """
    parent_T_box = world.transform(spatial_object=pose, target_frame=parent)
    x, y, z = size
    with world.modify_world():
        box = Body(
            name=PrefixedName(name=name),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=x, y=y, z=z))]),
        )
        world.add_connection(
            connection=FixedConnection(
                parent=parent, child=box, parent_T_connection_expression=parent_T_box
            )
        )
    return box


def assert_bodies_keep_distance(
    world: World, bodies: Iterable[Body], minimum_distance: float
) -> None:
    """
    Asserts that the collision matrix checks ``bodies`` and that every contact of one of
    them is at least ``minimum_distance`` away.

    A checked pair without a contact is farther apart than its checking range.
    """
    bodies = set(bodies)
    assert any(
        check.body_a in bodies or check.body_b in bodies
        for check in world.collision_manager.collision_matrix.collision_checks
    )
    contacts = world.collision_manager.compute_collisions().contacts
    for contact in contacts:
        if contact.body_a in bodies or contact.body_b in bodies:
            assert contact.distance >= minimum_distance, (
                f"{contact.distance} < {minimum_distance} "
                f"({contact.body_a.name} with {contact.body_b.name})"
            )


def run_to_end(
    world: World, nodes: list[StatechartNode], end_when: StatechartNode
) -> None:
    """
    Runs ``nodes`` in ``world`` until ``end_when`` observes true.
    """
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )
    statechart = Statechart(context=executor.context)
    statechart.add_nodes(nodes=nodes)
    statechart.add_node(node=EndMotion.when_true(node=end_when))
    executor.compile(statechart=statechart)
    executor.tick_until_end()


def test_cable_guide_collision(
    pr2_world_copy: World, default_pr2_pose: dict[str, float]
) -> None:
    """
    Turning the head into the cable guide is stopped by self collision avoidance.
    """
    JointState.from_str_dict(mapping=default_pr2_pose, world=pr2_world_copy).apply_to(
        world=pr2_world_copy
    )
    robot = pr2_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=PR2
    )[0]
    joint_goal = JointPositionList(
        goal_state=JointState.from_str_dict(
            mapping={PR2Joint.HEAD_PAN: 2.84, PR2Joint.HEAD_TILT: 1.0},
            world=pr2_world_copy,
        )
    )
    local_min = LocalMinimumReached()

    run_to_end(
        pr2_world_copy,
        [joint_goal, SelfCollisionAvoidance(robot=robot), local_min],
        end_when=local_min,
    )

    assert joint_goal.observation_state == ObservationStateValue.FALSE


def test_attached_self_collision_avoid_stick(
    pr2_world_copy: World, default_pr2_pose: dict[str, float]
) -> None:
    """
    A stick held in the left gripper keeps its distance to the robot, too.
    """
    JointState.from_str_dict(mapping=default_pr2_pose, world=pr2_world_copy).apply_to(
        world=pr2_world_copy
    )
    JointState.from_str_dict(
        mapping={
            PR2Joint.LEFT_ELBOW_FLEX: -1.1343683863086362,
            PR2Joint.LEFT_FOREARM_ROLL: 7.517553513504836,
            PR2Joint.LEFT_SHOULDER_LIFT: 0.5726770101613905,
            PR2Joint.LEFT_SHOULDER_PAN: 0.1592669164939349,
            PR2Joint.LEFT_UPPER_ARM_ROLL: 0.5532568387077381,
            PR2Joint.LEFT_WRIST_FLEX: -1.215660155912625,
            PR2Joint.LEFT_WRIST_ROLL: 4.249300323527076,
        },
        world=pr2_world_copy,
    ).apply_to(world=pr2_world_copy)
    robot = pr2_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=PR2
    )[0]
    left_tip = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="l_gripper_tool_frame"
    )
    stick = attach_box(
        pr2_world_copy,
        name="stick",
        size=(0.16, 0.04, 0.04),
        parent=left_tip,
        pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.04, reference_frame=left_tip
        ),
    )
    cart_goal = CartesianPose(
        kinematic_chain=KinematicChain(root=pr2_world_copy.root, tip=left_tip),
        goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=0.2, reference_frame=left_tip
        ),
    )

    run_to_end(
        pr2_world_copy,
        [cart_goal, SelfCollisionAvoidance(robot=robot)],
        end_when=cart_goal,
    )

    assert_bodies_keep_distance(
        pr2_world_copy,
        robot.left_arm.end_effector.bodies_with_collision + [stick],
        0.048,
    )


def test_box_overlapping_with_gripper(
    pr2_world_copy: World, better_pr2_pose: dict[str, float]
) -> None:
    """
    A held box that overlaps the gripper holding it does not keep the gripper from
    moving.
    """
    JointState.from_str_dict(mapping=better_pr2_pose, world=pr2_world_copy).apply_to(
        world=pr2_world_copy
    )
    robot = pr2_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=PR2
    )[0]
    right_tip = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    box = attach_box(
        pr2_world_copy,
        name="box",
        size=(0.2, 0.1, 0.1),
        parent=right_tip,
        pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.05, reference_frame=right_tip
        ),
    )
    cart_goal = CartesianPose(
        kinematic_chain=KinematicChain(root=pr2_world_copy.root, tip=box),
        goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=-0.5, reference_frame=box
        ),
    )

    run_to_end(
        pr2_world_copy,
        [cart_goal, SelfCollisionAvoidance(robot=robot)],
        end_when=cart_goal,
    )

    assert cart_goal.observation_state == ObservationStateValue.TRUE


def test_avoid_self_collision_specific_link(
    pr2_world_copy: World, default_pr2_pose: dict[str, float]
) -> None:
    """
    A temporary rule makes the right gripper keep its distance to the left forearm.
    """
    JointState.from_str_dict(mapping=default_pr2_pose, world=pr2_world_copy).apply_to(
        world=pr2_world_copy
    )
    # The right gripper starts 2 cm from the collision spheres of the left forearm,
    # inside the buffer zone of the rule.
    JointState.from_str_dict(
        mapping={
            PR2Joint.RIGHT_SHOULDER_PAN: -0.0972581793019,
            PR2Joint.RIGHT_SHOULDER_LIFT: 0.429650469244,
            PR2Joint.RIGHT_UPPER_ARM_ROLL: -0.580889703636,
            PR2Joint.RIGHT_FOREARM_ROLL: -101.948215412,
            PR2Joint.RIGHT_ELBOW_FLEX: -1.35221928696,
            PR2Joint.RIGHT_WRIST_FLEX: -0.986144640142,
            PR2Joint.RIGHT_WRIST_ROLL: 0.7397216172451033,
        },
        world=pr2_world_copy,
    ).apply_to(world=pr2_world_copy)
    robot = pr2_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=PR2
    )[0]
    right_tip = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    right_gripper = robot.right_arm.end_effector.bodies_with_collision
    cart_goal = CartesianPose(
        kinematic_chain=KinematicChain(
            root=pr2_world_copy.get_kinematic_structure_entity_by_name(
                name="base_footprint"
            ),
            tip=right_tip,
        ),
        goal_pose=Pose3Dimensional.from_xyz_rpy(x=0.2, reference_frame=right_tip),
    )

    run_to_end(
        pr2_world_copy,
        [
            cart_goal,
            UpdateTemporaryCollisionRules(
                temporary_rules=[
                    AvoidCollisionBetweenGroups(
                        buffer_zone_distance=0.05,
                        body_group_a=right_gripper,
                        body_group_b=[
                            pr2_world_copy.get_kinematic_structure_entity_by_name(
                                name="l_forearm_link"
                            )
                        ],
                    )
                ]
            ),
            SelfCollisionAvoidance(robot=robot),
        ],
        end_when=cart_goal,
    )

    assert_bodies_keep_distance(pr2_world_copy, right_gripper, 0.048)


def test_get_out_of_self_collision(
    pr2_world_copy: World, default_pr2_pose: dict[str, float]
) -> None:
    """
    Self collision avoidance gives up on a robot that already is in self collision.
    """
    JointState.from_str_dict(mapping=default_pr2_pose, world=pr2_world_copy).apply_to(
        world=pr2_world_copy
    )
    JointState.from_str_dict(
        mapping={
            PR2Joint.LEFT_ELBOW_FLEX: -1.43286344265,
            PR2Joint.LEFT_FOREARM_ROLL: 1.26465060073,
            PR2Joint.LEFT_SHOULDER_LIFT: 0.47990329056,
            PR2Joint.LEFT_SHOULDER_PAN: 0.281272240139,
            PR2Joint.LEFT_UPPER_ARM_ROLL: 0.528415402668,
            PR2Joint.LEFT_WRIST_FLEX: -1.18811419869,
            PR2Joint.LEFT_WRIST_ROLL: 2.26884630124,
        },
        world=pr2_world_copy,
    ).apply_to(world=pr2_world_copy)
    robot = pr2_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=PR2
    )[0]
    left_tip = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="l_gripper_tool_frame"
    )
    into_collision = CartesianPose(
        kinematic_chain=KinematicChain(
            root=pr2_world_copy.get_kinematic_structure_entity_by_name(
                name="base_footprint"
            ),
            tip=left_tip,
        ),
        goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.15, reference_frame=left_tip
        ),
    )
    run_to_end(pr2_world_copy, [into_collision], end_when=into_collision)
    local_min = LocalMinimumReached()

    with pytest.raises(CollisionViolatedError):
        run_to_end(
            pr2_world_copy,
            [SelfCollisionAvoidance(robot=robot), local_min],
            end_when=local_min,
        )


def test_attached_two_items(
    pr2_world_copy: World, default_pr2_pose: dict[str, float]
) -> None:
    """
    Boxes held in both grippers keep their distance to each other.
    """
    JointState.from_str_dict(mapping=default_pr2_pose, world=pr2_world_copy).apply_to(
        world=pr2_world_copy
    )
    JointState.from_str_dict(
        mapping={
            PR2Joint.RIGHT_ELBOW_FLEX: -1.58118094489,
            PR2Joint.RIGHT_FOREARM_ROLL: -0.904933033043,
            PR2Joint.RIGHT_SHOULDER_LIFT: 0.822412440711,
            PR2Joint.RIGHT_SHOULDER_PAN: -1.07866800992,
            PR2Joint.RIGHT_UPPER_ARM_ROLL: -1.34905471854,
            PR2Joint.RIGHT_WRIST_FLEX: -1.20182042644,
            PR2Joint.RIGHT_WRIST_ROLL: 0.190433188769,
        },
        world=pr2_world_copy,
    ).apply_to(world=pr2_world_copy)
    robot = pr2_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=PR2
    )[0]
    right_tip = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    left_tip = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="l_gripper_tool_frame"
    )
    grippers_facing = CartesianPose(
        kinematic_chain=KinematicChain(
            root=pr2_world_copy.get_kinematic_structure_entity_by_name(
                name="torso_lift_link"
            ),
            tip=left_tip,
        ),
        # The boxes reach 0.2 m out of each gripper, so grippers 0.4 m apart would leave
        # them touching, which violates the collision before avoidance can act.
        goal_pose=HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
            point=Point3Dimensional(x=0.42),
            rotation_matrix=RotationMatrix(
                [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1.0]]
            ),
            reference_frame=right_tip,
        ),
    )
    run_to_end(pr2_world_copy, [grippers_facing], end_when=grippers_facing)
    boxes = [
        attach_box(
            pr2_world_copy,
            name=name,
            size=(0.2, 0.04, 0.04),
            parent=tip,
            pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0.1, reference_frame=tip
            ),
        )
        for name, tip in [("box1", right_tip), ("box2", left_tip)]
    ]
    local_min = LocalMinimumReached()

    run_to_end(
        pr2_world_copy,
        [SelfCollisionAvoidance(robot=robot), local_min],
        end_when=local_min,
    )

    assert_bodies_keep_distance(pr2_world_copy, boxes, 0.049)


# %% PR2 external collision avoidance


def test_avoid_collision_box_between_3_boxes(
    pr2_world_copy: World, pocky_pr2_pose: dict[str, float]
) -> None:
    """
    Aligning a held box with the world moves it between three boxes without touching
    them.
    """
    JointState.from_str_dict(mapping=pocky_pr2_pose, world=pr2_world_copy).apply_to(
        world=pr2_world_copy
    )
    robot = pr2_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=PR2
    )[0]
    right_tip = pr2_world_copy.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    box = attach_box(
        pr2_world_copy,
        name="box",
        size=(0.2, 0.05, 0.05),
        parent=right_tip,
        pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.08, reference_frame=right_tip
        ),
    )
    for name, size, x, y in [
        ("b1", (0.01, 0.2, 0.2), 0.2, 0.0),
        ("bl", (0.1, 0.01, 0.2), 0.15, 0.04),
        ("br", (0.1, 0.01, 0.2), 0.15, -0.04),
    ]:
        attach_box(
            pr2_world_copy,
            name,
            size,
            parent=pr2_world_copy.root,
            pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x, y=y, reference_frame=right_tip
            ),
        )
    local_min = LocalMinimumReached()

    run_to_end(
        pr2_world_copy,
        [
            AlignPlanes(
                kinematic_chain=KinematicChain(root=pr2_world_copy.root, tip=box),
                tip_normal=Vector3Dimensional.X(reference_frame=box),
                reference_normal=Vector3Dimensional.X(
                    reference_frame=pr2_world_copy.root
                ),
            ),
            AlignPlanes(
                kinematic_chain=KinematicChain(root=pr2_world_copy.root, tip=box),
                tip_normal=Vector3Dimensional.Y(reference_frame=box),
                reference_normal=Vector3Dimensional.Y(
                    reference_frame=pr2_world_copy.root
                ),
            ),
            ExternalCollisionAvoidance(robot=robot),
            local_min,
        ],
        end_when=local_min,
    )

    assert_bodies_keep_distance(
        pr2_world_copy, robot.right_arm.end_effector.bodies_with_collision, 0.04
    )


# %% spheres compared with exact shapes on the PR2


def check_the_pr2_by_its_exact_shapes(world: World) -> None:
    """
    Check the PR2 of `world` as before it had collision spheres: remove them, and the
    rule that lets its links with spheres avoid several collisions at once.
    """
    collision_manager = world.collision_manager
    links_with_spheres = {
        body for body in world.bodies_with_collision if body.collision_spheres
    }
    (links_rule,) = [
        rule
        for rule in collision_manager.max_avoided_bodies_rules
        if isinstance(rule, MaxAvoidedCollisionsOverride)
        and rule.bodies == links_with_spheres
    ]
    collision_manager.max_avoided_bodies_rules.remove(links_rule)
    with world.modify_world():
        for body in links_with_spheres:
            body.update_collision_spheres(collision_spheres=ShapeCollection())


@pytest.fixture()
def pr2_in_front_of_a_low_wall(pr2_world_copy: World) -> World:
    """
    :return: A PR2 world with a wall, lower than the PR2's base, between the base and a
        goal one and a half metres ahead of it.
    """
    wall_height = 0.45
    attach_box(
        pr2_world_copy,
        name="wall",
        size=(0.1, 6.0, wall_height),
        parent=pr2_world_copy.root,
        pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1.0, z=wall_height / 2, reference_frame=pr2_world_copy.root
        ),
    )
    return pr2_world_copy


def drive_the_pr2_base_into_the_wall(world: World) -> None:
    """
    Drives the PR2's base towards a goal behind the wall of
    :func:`pr2_in_front_of_a_low_wall` until it reaches a local minimum.

    :raises TickLimitReachedError: If the base never comes to rest.
    """
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=PR2)[0]
    local_minimum = LocalMinimumReached()
    run_to_end(
        world,
        [
            CartesianPose(
                kinematic_chain=KinematicChain(
                    root=world.root, tip=world.get_body_by_name(name="base_link")
                ),
                goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1.5, reference_frame=world.root
                ),
            ),
            ExternalCollisionAvoidance(robot=robot),
            local_minimum,
        ],
        end_when=local_minimum,
    )


def test_the_pr2_base_comes_to_rest_in_front_of_a_wall(
    pr2_in_front_of_a_low_wall: World,
) -> None:
    """
    Driving the PR2 with collision spheres at a low wall that stands between it and its
    goal ends in a local minimum, instead of the base rocking from side to side.
    """
    drive_the_pr2_base_into_the_wall(pr2_in_front_of_a_low_wall)


def test_the_pr2_base_comes_to_rest_in_front_of_a_wall_on_a_floor(
    pr2_in_front_of_a_low_wall: World,
) -> None:
    """
    A floor close below the PR2's base does not keep it from avoiding the wall.
    """
    world = pr2_in_front_of_a_low_wall
    thickness = 0.1
    floor_body = attach_box(
        world,
        name="floor",
        size=(10.0, 10.0, thickness),
        parent=world.root,
        pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=-0.01 - thickness / 2, reference_frame=world.root
        ),
    )
    with world.modify_world():
        world.add_semantic_annotation(semantic_annotation=Floor(root=floor_body))

    drive_the_pr2_base_into_the_wall(world)


def test_the_pr2_base_keeps_rocking_in_front_of_a_wall_without_spheres(
    pr2_in_front_of_a_low_wall: World,
) -> None:
    """
    Without collision spheres, the PR2's base driven at a low wall rocks from side to
    side and never comes to rest.
    """
    check_the_pr2_by_its_exact_shapes(pr2_in_front_of_a_low_wall)

    with pytest.raises(TickLimitReachedError):
        drive_the_pr2_base_into_the_wall(pr2_in_front_of_a_low_wall)


@pytest.fixture()
def pr2_reaching_through_a_window(pr2_world_copy: World) -> World:
    """
    :return: A PR2 world with the base fixed sideways to a wall, and the right arm in
        the wall's window, pressed against its frame on the way to a goal behind it.
    """
    window_x = 1.0283
    wall_thickness = 0.04
    wall_half_width = 1.7
    wall_height = 1.9
    window_bottom, window_top = 0.7545, 1.1601
    window_right, window_left = -0.229, 0.2916
    for name, size, y, z in [
        (
            "below_the_window",
            (wall_thickness, 2 * wall_half_width, window_bottom),
            0.0,
            window_bottom / 2,
        ),
        (
            "above_the_window",
            (wall_thickness, 2 * wall_half_width, wall_height - window_top),
            0.0,
            (window_top + wall_height) / 2,
        ),
        (
            "left_of_the_window",
            (wall_thickness, wall_half_width - window_left, window_top - window_bottom),
            (window_left + wall_half_width) / 2,
            (window_bottom + window_top) / 2,
        ),
        (
            "right_of_the_window",
            (
                wall_thickness,
                wall_half_width + window_right,
                window_top - window_bottom,
            ),
            (window_right - wall_half_width) / 2,
            (window_bottom + window_top) / 2,
        ),
    ]:
        attach_box(
            pr2_world_copy,
            name=name,
            size=size,
            parent=pr2_world_copy.root,
            pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=window_x, y=y, z=z, reference_frame=pr2_world_copy.root
            ),
        )
    base_footprint = pr2_world_copy.get_body_by_name(name="base_footprint")
    base_footprint.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.3968, y=-0.1964, yaw=np.pi / 2, reference_frame=pr2_world_copy.root
        )
    )
    with pr2_world_copy.modify_world():
        pr2_world_copy.move_branch_with_fixed_connection(
            branch_root=base_footprint, new_parent=pr2_world_copy.root
        )
    assert isinstance(base_footprint.parent_connection, FixedConnection)
    JointState.from_str_dict(
        mapping={
            PR2Joint.TORSO_LIFT: 0.2786,
            PR2Joint.RIGHT_SHOULDER_PAN: -0.8756,
            PR2Joint.RIGHT_SHOULDER_LIFT: 1.0233,
            PR2Joint.RIGHT_UPPER_ARM_ROLL: 0.6463,
            PR2Joint.RIGHT_ELBOW_FLEX: -1.9621,
            PR2Joint.RIGHT_FOREARM_ROLL: -2.6925,
            PR2Joint.RIGHT_WRIST_FLEX: -0.3201,
            PR2Joint.RIGHT_WRIST_ROLL: 2.0373,
            PR2Joint.LEFT_SHOULDER_PAN: 0.7346,
            PR2Joint.LEFT_SHOULDER_LIFT: 1.2032,
            PR2Joint.LEFT_UPPER_ARM_ROLL: 0.7079,
            PR2Joint.LEFT_ELBOW_FLEX: -1.2961,
            PR2Joint.LEFT_FOREARM_ROLL: 0.0302,
            PR2Joint.LEFT_WRIST_FLEX: -0.1008,
            PR2Joint.LEFT_WRIST_ROLL: -0.2583,
        },
        world=pr2_world_copy,
    ).apply_to(world=pr2_world_copy)
    return pr2_world_copy


def reach_through_the_window(world: World) -> None:
    """
    Moves the PR2's right gripper towards a goal behind the window of
    :func:`pr2_reaching_through_a_window` until it reaches a local minimum.

    :raises TickLimitReachedError: If the arm never comes to rest.
    """
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=PR2)[0]
    local_minimum = LocalMinimumReached()
    run_to_end(
        world,
        [
            CartesianPosition(
                kinematic_chain=KinematicChain(
                    root=world.root,
                    tip=world.get_kinematic_structure_entity_by_name(
                        name="r_gripper_tool_frame"
                    ),
                ),
                goal_point=Point3Dimensional(
                    x=1.4364, y=-0.2424, z=1.132, reference_frame=world.root
                ),
            ),
            ExternalCollisionAvoidance(robot=robot),
            SelfCollisionAvoidance(robot=robot),
            local_minimum,
        ],
        end_when=local_minimum,
    )


def test_the_pr2_arm_pressed_against_a_window_frame_comes_to_rest(
    pr2_reaching_through_a_window: World,
) -> None:
    """
    With collision spheres, the PR2's arm pressed against a window frame on the way to a
    goal it cannot reach comes to rest in a local minimum.
    """
    reach_through_the_window(pr2_reaching_through_a_window)


def test_the_pr2_arm_pressed_against_a_window_frame_keeps_swinging_without_spheres(
    pr2_reaching_through_a_window: World,
) -> None:
    """
    Without collision spheres, the PR2's arm pressed against a window frame swings back
    and forth and never comes to rest.
    """
    check_the_pr2_by_its_exact_shapes(pr2_reaching_through_a_window)

    with pytest.raises(TickLimitReachedError):
        reach_through_the_window(pr2_reaching_through_a_window)


# %% HSR self collision


def test_hsr_self_collision_avoidance(
    hsr_world_copy: World, default_hsr_pose: dict[str, float]
) -> None:
    """
    The HSR reaches a goal for its gripper from a configuration close to self collision.
    """
    JointState.from_str_dict(mapping=default_hsr_pose, world=hsr_world_copy).apply_to(
        world=hsr_world_copy
    )
    JointState.from_str_dict(
        mapping={
            HSRBJoint.ARM_FLEX: 0.0,
            HSRBJoint.ARM_LIFT: 0.0,
            HSRBJoint.ARM_ROLL: -1.52,
            HSRBJoint.HEAD_PAN: -0.09,
            HSRBJoint.HEAD_TILT: -0.62,
            HSRBJoint.WRIST_FLEX: -1.55,
            HSRBJoint.WRIST_ROLL: 0.11,
        },
        world=hsr_world_copy,
    ).apply_to(world=hsr_world_copy)
    robot = hsr_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRB
    )[0]
    cart_goal = CartesianPose(
        kinematic_chain=KinematicChain(
            root=hsr_world_copy.root,
            tip=hsr_world_copy.get_kinematic_structure_entity_by_name(
                name="hand_gripper_tool_frame"
            ),
        ),
        goal_pose=Pose3Dimensional.from_xyz_axis_angle(
            x=0.5,
            reference_frame=hsr_world_copy.get_kinematic_structure_entity_by_name(
                name="hand_palm_link"
            ),
        ),
    )

    run_to_end(
        hsr_world_copy,
        [cart_goal, SelfCollisionAvoidance(robot=robot)],
        end_when=cart_goal,
    )

    assert cart_goal.observation_state == ObservationStateValue.TRUE
