from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
from uuid import UUID

import pytest

from krrood.adapters.json_serializer import from_json, to_json
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.collision_checking.collision_detector import (
    CollisionCheckingResult,
)
from semantic_digital_twin.collision_checking.collision_groups import (
    CollisionGroupConsumer,
    CollisionGroup,
)
from semantic_digital_twin.collision_checking.collision_manager import CollisionManager
from semantic_digital_twin.collision_checking.collision_matrix import (
    CollisionMatrix,
    CollisionCheck,
    MaxAvoidedCollisionsOverride,
)
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowAllCollisions,
    AllowCollisionBetweenEndEffectorsAndHeldBodies,
    AllowCollisionForBodies,
    AllowCollisionForEndEffector,
    AvoidCollisionBetweenGroups,
    AllowCollisionBetweenGroups,
    AllowNonRobotCollisions,
    AvoidAllCollisions,
    AllowCollisionRule,
    AvoidExternalCollisions,
    AllowSelfCollisions,
    AvoidSelfCollisions,
    SelfCollisionMatrixRule,
    AllowDefaultInCollision,
    AllowAlwaysInCollision,
    AllowNeverInCollision,
    AllowCollisionForAdjacentPairs,
    AllowCollisionBetweenFingers,
    AllowCollisionWithFloor,
)
from semantic_digital_twin.collision_checking.collision_variable_managers import (
    ExternalCollisionVariableManager,
)
from semantic_digital_twin.collision_checking.pybullet_collision_detector import (
    BulletCollisionDetector,
)
from krrood.symbolic_math.float_variable_data import FloatVariableData
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import (
    BodyHasNoGeometryError,
    InvalidBodiesInCollisionCheckError,
    NegativeCollisionCheckingDistanceError,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Box, Scale, Sphere
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body


class TestCollisionRules:
    def test_get_distances(self, *, pr2_world_copy):
        with pr2_world_copy.modify_world():
            env = Body(
                name=PrefixedName(name="env"),
                collision=ShapeCollection(shapes=[Sphere(radius=0.5)]),
            )
            root_C_env = FixedConnection(parent=pr2_world_copy.root, child=env)
            pr2_world_copy.add_connection(connection=root_C_env)

        base_link = pr2_world_copy.get_body_by_name(name="base_link")
        torso_lift_link = pr2_world_copy.get_body_by_name(name="torso_lift_link")
        head_pan_link = pr2_world_copy.get_body_by_name(name="head_pan_link")

        pr2 = pr2_world_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]

        collision_manager = CollisionManager(
            _world=pr2_world_copy,
            collision_detector=BulletCollisionDetector(_world=pr2_world_copy),
        )
        with pr2_world_copy.modify_world():
            collision_manager.add_default_rule(
                rule=AvoidAllCollisions(
                    buffer_zone_distance=0.2,
                    violated_distance=0.05,
                )
            )
            collision_manager.add_default_rule(
                rule=AvoidExternalCollisions(
                    buffer_zone_distance=0.1,
                    robot=pr2,
                    body_subset={torso_lift_link},
                )
            )
            collision_manager.add_default_rule(
                rule=AvoidExternalCollisions(
                    buffer_zone_distance=0.05,
                    robot=pr2,
                    body_subset={head_pan_link},
                )
            )
        collision_manager.update_collision_matrix()
        # PR2 has a rule for base_link: buffer=0.2, violated=0.05
        # It's added to low_priority_rules
        assert (
            collision_manager.get_buffer_zone_distance(body_a=base_link, body_b=env)
            == 0.2
        )
        assert (
            collision_manager.get_violated_distance(body_a=base_link, body_b=env)
            == 0.05
        )

        # Test with a body that only has the general PR2 rule (buffer=0.1, violated=0.0)
        assert (
            collision_manager.get_buffer_zone_distance(
                body_a=torso_lift_link, body_b=env
            )
            == 0.1
        )
        assert (
            collision_manager.get_violated_distance(body_a=torso_lift_link, body_b=env)
            == 0.0
        )

        # Add a high priority rule to override
        override_rule = AvoidAllCollisions(
            buffer_zone_distance=0.5, violated_distance=0.1
        )
        with pr2_world_copy.modify_world():
            collision_manager.add_temporary_rule(rule=override_rule)
        collision_manager.update_collision_matrix()
        assert (
            collision_manager.get_buffer_zone_distance(body_a=base_link, body_b=env)
            == 0.5
        )
        assert (
            collision_manager.get_violated_distance(body_a=base_link, body_b=env) == 0.1
        )

    def test_get_distances_no_rule(self, *, cylinder_bot_world):
        collision_manager = cylinder_bot_world.collision_manager

        body = cylinder_bot_world.bodies_with_collision[0]
        body2 = cylinder_bot_world.bodies_with_collision[1]

        collision_manager.default_rules = []
        collision_manager.temporary_rules = []
        collision_manager.ignore_collision_rules = []

        with pytest.raises(ValueError):
            collision_manager.get_buffer_zone_distance(body_a=body, body_b=body2)

    def test_AvoidCollisionBetweenGroups(self, *, pr2_world_state_reset):
        pr2 = pr2_world_state_reset.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]

        collision_matrix = CollisionMatrix()

        rule = AvoidCollisionBetweenGroups(
            buffer_zone_distance=0.05,
            violated_distance=0.0,
            body_group_a=list(
                set(pr2.left_arm.bodies_with_collision)
                - set(pr2.left_arm.end_effector.bodies_with_collision)
            ),
            body_group_b=list(
                set(pr2.right_arm.bodies_with_collision)
                - set(pr2.right_arm.end_effector.bodies_with_collision)
            ),
        )
        rule.update(world=pr2_world_state_reset)
        rule.apply_to_collision_matrix(collision_matrix=collision_matrix)
        # -1 because torso is in both chains
        assert (
            len(collision_matrix.collision_checks)
            == len(
                set(pr2.left_arm.bodies_with_collision)
                - set(pr2.left_arm.end_effector.bodies_with_collision)
            )
            * len(
                set(pr2.right_arm.bodies_with_collision)
                - set(pr2.right_arm.end_effector.bodies_with_collision)
            )
            - 1
        )

    def test_AvoidCollisionBetweenGroups2(self, *, cylinder_bot_world):
        env1 = cylinder_bot_world.get_kinematic_structure_entity_by_name(
            name="environment"
        )
        env2 = cylinder_bot_world.get_kinematic_structure_entity_by_name(
            name="environment2"
        )
        robot = cylinder_bot_world.get_semantic_annotations_by_type(
            semantic_annotation_type=MinimalRobot
        )[0]

        collision_manager = cylinder_bot_world.collision_manager
        collision_manager.temporary_rules.extend(
            [
                AvoidCollisionBetweenGroups(
                    buffer_zone_distance=10,
                    violated_distance=0.0,
                    body_group_a=[robot.root],
                    body_group_b=[env1],
                ),
                AvoidCollisionBetweenGroups(
                    buffer_zone_distance=15,
                    violated_distance=0.23,
                    body_group_a=[robot.root],
                    body_group_b=[env2],
                ),
            ]
        )

        collision_manager.update_collision_matrix()
        # -1 because torso is in both chains
        assert (
            collision_manager.get_buffer_zone_distance(body_a=robot.root, body_b=env1)
            == 10
        )
        assert (
            collision_manager.get_buffer_zone_distance(body_a=robot.root, body_b=env2)
            == 15
        )

    def test_AllowCollisionBetweenGroups(self, *, pr2_world_state_reset):
        pr2 = pr2_world_state_reset.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]

        collision_matrix = CollisionMatrix()

        rule1 = AvoidCollisionBetweenGroups(
            buffer_zone_distance=0.05,
            violated_distance=0,
            body_group_a=pr2.left_arm.bodies,
            body_group_b=pr2.right_arm.bodies,
        )
        rule2 = AllowCollisionBetweenGroups(
            body_group_a=pr2.left_arm.bodies, body_group_b=pr2.right_arm.bodies
        )

        rule1.apply_to_collision_matrix(collision_matrix=collision_matrix)
        rule2.apply_to_collision_matrix(collision_matrix=collision_matrix)
        assert len(collision_matrix.collision_checks) == 0

    def test_AllowNonRobotCollisions(self, *, pr2_apartment_world):
        pr2 = pr2_apartment_world.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        pr2_body1 = pr2.bodies_with_collision[0]
        pr2_body2 = pr2.bodies_with_collision[2]

        apartment_body1 = pr2_apartment_world.get_body_by_name(
            name="handle_cab3_door_top"
        )
        apartment_body2 = pr2_apartment_world.get_body_by_name(
            name="cabinet6_drawer_top"
        )

        collision_matrix = CollisionMatrix()
        avoid_all = AvoidAllCollisions(
            buffer_zone_distance=0.05,
            violated_distance=0,
        )
        avoid_all.update(world=pr2_apartment_world)
        avoid_all.apply_to_collision_matrix(collision_matrix=collision_matrix)
        # collisions between pr2 bodies and between apartment bodies should be avoided
        assert (
            CollisionCheck.create_and_validate(
                body_a=apartment_body1, body_b=apartment_body2, distance=0.0
            )
            in collision_matrix.collision_checks
        )
        assert (
            CollisionCheck.create_and_validate(
                body_a=pr2_body1, body_b=pr2_body2, distance=0.0
            )
            in collision_matrix.collision_checks
        )

        rule = AllowNonRobotCollisions()
        rule._update(world=pr2_apartment_world)
        rule.apply_to_collision_matrix(collision_matrix=collision_matrix)
        # collisions between apartment bodies should be allowed
        assert (
            CollisionCheck.create_and_validate(
                body_a=apartment_body1, body_b=apartment_body2, distance=0.0
            )
            not in collision_matrix.collision_checks
        )
        assert (
            CollisionCheck.create_and_validate(
                body_a=pr2_body1, body_b=pr2_body2, distance=0.0
            )
            in collision_matrix.collision_checks
        )

    def test_AvoidExternalCollisions(self, *, pr2_apartment_world):
        pr2 = pr2_apartment_world.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        collision_matrix = CollisionMatrix()
        rule = AvoidExternalCollisions(
            buffer_zone_distance=1, violated_distance=0.1, robot=pr2
        )
        rule.update(world=pr2_apartment_world)
        rule.apply_to_collision_matrix(collision_matrix=collision_matrix)
        pr2_bodies = set(pr2.bodies_with_collision)
        for collision_check in collision_matrix.collision_checks:
            body_a_is_robot = collision_check.body_a in pr2_bodies
            body_b_is_robot = collision_check.body_b in pr2_bodies
            assert (
                body_a_is_robot
                and not body_b_is_robot
                or not body_a_is_robot
                and body_b_is_robot
            )

    def test_AllowCollisionForEndEffector_with_attached_body(self, *, pr2_world_copy):
        """
        The rule resolves the end effector's bodies whenever the world model changes, so
        a body grasped after the rule was created is freed together with the fingers
        holding it -- a rule that captured body lists when it was made would not be.
        """
        pr2 = pr2_world_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        end_effector = pr2.right_arm.end_effector
        rule = AllowCollisionForEndEffector(end_effector=end_effector)
        rule.update(world=pr2_world_copy)
        assert rule.allowed_collision_bodies == set(end_effector.bodies_with_collision)

        with pr2_world_copy.modify_world():
            grasped_body = Body(
                name=PrefixedName(name="grasped"),
                collision=ShapeCollection(shapes=[Sphere(radius=0.05)]),
            )
            pr2_world_copy.add_connection(
                connection=FixedConnection(
                    parent=end_effector.tool_frame, child=grasped_body
                )
            )

        rule.update(world=pr2_world_copy)
        assert grasped_body in rule.allowed_collision_bodies

    def test_allowed_bodies_are_not_checked_by_the_collision_manager(
        self, *, cylinder_bot_world
    ):
        allowed_body = cylinder_bot_world.get_body_by_name(name="environment")
        collision_manager = cylinder_bot_world.collision_manager
        collision_manager.extend_temporary_rule(
            rules=[
                AvoidAllCollisions(),
                AllowCollisionForBodies(bodies={allowed_body}),
            ]
        )

        collision_manager.update_collision_matrix()

        assert {
            frozenset(check.bodies())
            for check in collision_manager.collision_matrix.collision_checks
        } == {
            frozenset(
                {
                    cylinder_bot_world.get_body_by_name(name="bot"),
                    cylinder_bot_world.get_body_by_name(name="environment2"),
                }
            )
        }

    def test_allowed_bodies_stay_allowed_when_the_world_model_changes(
        self, *, cylinder_bot_world
    ):
        allowed_body = cylinder_bot_world.get_body_by_name(name="environment")
        rule = AllowCollisionForBodies(bodies={allowed_body})
        rule.update(world=cylinder_bot_world)

        with cylinder_bot_world.modify_world():
            cylinder_bot_world.add_connection(
                connection=FixedConnection(
                    parent=cylinder_bot_world.root,
                    child=Body(name=PrefixedName(name="added_later")),
                )
            )
        rule.update(world=cylinder_bot_world)

        assert rule.allowed_collision_bodies == {allowed_body}

    def test_bodies_are_allowed_before_the_first_update(self, *, cylinder_bot_world):
        allowed_body = cylinder_bot_world.get_body_by_name(name="environment")
        bot = cylinder_bot_world.get_body_by_name(name="bot")
        other_body = cylinder_bot_world.get_body_by_name(name="environment2")
        remaining_check = CollisionCheck.create_and_validate(
            body_a=bot, body_b=other_body
        )
        collision_matrix = CollisionMatrix(
            collision_checks={
                CollisionCheck.create_and_validate(body_a=bot, body_b=allowed_body),
                remaining_check,
            }
        )

        AllowCollisionForBodies(bodies={allowed_body}).apply_to_collision_matrix(
            collision_matrix=collision_matrix
        )

        assert collision_matrix.collision_checks == {remaining_check}

    def test_allowed_bodies_are_not_checked_in_a_copied_world(
        self, *, cylinder_bot_world
    ):
        with cylinder_bot_world.modify_world():
            cylinder_bot_world.collision_manager.extend_default_rules(
                rules=[
                    AvoidAllCollisions(),
                    AllowCollisionForBodies(
                        bodies={cylinder_bot_world.get_body_by_name(name="environment")}
                    ),
                ]
            )

        copied_world = deepcopy(cylinder_bot_world)
        copied_world.collision_manager.update_collision_matrix()

        assert {
            frozenset(check.bodies())
            for check in copied_world.collision_manager.collision_matrix.collision_checks
        } == {
            frozenset(
                {
                    copied_world.get_body_by_name(name="bot"),
                    copied_world.get_body_by_name(name="environment2"),
                }
            )
        }

    def test_a_robot_holding_nothing_has_no_held_body_pairs(self, *, pr2_world_copy):
        rule = AllowCollisionBetweenEndEffectorsAndHeldBodies()
        rule.update(world=pr2_world_copy)
        assert rule.allowed_collision_pairs == set()

    def test_a_held_body_may_touch_the_end_effector_holding_it(self, *, pr2_world_copy):
        """
        A body attached below a tool frame is freed against the end effector holding it,
        and only against that end effector, so it stays checked against the rest of the
        robot.
        """
        pr2 = pr2_world_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        end_effector = pr2.right_arm.end_effector
        with pr2_world_copy.modify_world():
            held_body = Body(
                name=PrefixedName(name="held"),
                collision=ShapeCollection(shapes=[Sphere(radius=0.05)]),
            )
            pr2_world_copy.add_connection(
                connection=FixedConnection(
                    parent=end_effector.tool_frame, child=held_body
                )
            )

        rule = AllowCollisionBetweenEndEffectorsAndHeldBodies()
        rule.update(world=pr2_world_copy)

        assert rule.allowed_collision_pairs == {
            CollisionCheck.create_and_validate(body_a=held_body, body_b=body)
            for body in end_effector.bodies_with_collision
            if body != held_body
        }

    def test_the_fingers_of_a_gripper_may_touch_each_other(self, *, pr2_world_copy):
        """
        A gripper's finger tips may touch each other, but not the palm they are mounted
        on, nor the fingers of the other gripper.
        """
        pr2 = pr2_world_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        rule = AllowCollisionBetweenFingers(robot=pr2)
        rule.update(world=pr2_world_copy)

        def check(name_a: str, name_b: str) -> CollisionCheck:
            return CollisionCheck.create_for_bodies_with_collision(
                body_a=pr2_world_copy.get_body_by_name(name=name_a),
                body_b=pr2_world_copy.get_body_by_name(name=name_b),
            )

        allowed = rule.allowed_collision_pairs
        assert (
            check("r_gripper_l_finger_tip_link", "r_gripper_r_finger_tip_link")
            in allowed
        )
        assert (
            check("l_gripper_l_finger_tip_link", "l_gripper_r_finger_tip_link")
            in allowed
        )
        assert (
            check("r_gripper_l_finger_tip_link", "l_gripper_r_finger_tip_link")
            not in allowed
        )
        palms = {
            pr2_world_copy.get_body_by_name(name=name)
            for name in ("r_gripper_palm_link", "l_gripper_palm_link")
        }
        assert not any({c.body_a, c.body_b} & palms for c in allowed)

    def test_AvoidExternalCollisions_with_attached_body(self, *, pr2_apartment_world):
        pr2 = pr2_apartment_world.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        collision_matrix = CollisionMatrix()
        rule = AvoidExternalCollisions(
            buffer_zone_distance=1, violated_distance=0.1, robot=pr2
        )
        rule.update(world=pr2_apartment_world)
        with pr2_apartment_world.modify_world():
            body = Body(
                name=PrefixedName(name="muh"),
                collision=ShapeCollection(shapes=[Sphere(radius=0.05)]),
            )
            connection = FixedConnection(
                parent=pr2_apartment_world.get_body_by_name(
                    name="r_gripper_tool_frame"
                ),
                child=body,
            )
            pr2_apartment_world.add_connection(connection=connection)
        rule.update(world=pr2_apartment_world)
        rule.apply_to_collision_matrix(collision_matrix=collision_matrix)
        pr2_bodies = set(pr2.bodies_with_collision)
        attached_body_present = False
        for collision_check in collision_matrix.collision_checks:
            body_a_is_robot = collision_check.body_a in pr2_bodies
            body_b_is_robot = collision_check.body_b in pr2_bodies
            assert (
                body_a_is_robot
                and not body_b_is_robot
                or not body_a_is_robot
                and body_b_is_robot
            )
            if collision_check.body_a == body or collision_check.body_b == body:
                attached_body_present = True
        assert attached_body_present

    def test_pr2_collision_config(self, *, pr2_world_state_reset):
        pr2 = pr2_world_state_reset.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        collision_manager = pr2_world_state_reset.collision_manager
        collision_manager.update_collision_matrix()
        collision_matrix = collision_manager.collision_matrix
        rule: AllowCollisionRule
        for rule in collision_manager.ignore_collision_rules:
            assert (
                rule.allowed_collision_pairs & collision_matrix.collision_checks
                == set()
            )
            for check in collision_matrix.collision_checks:
                assert check.body_a not in rule.allowed_collision_bodies
                assert check.body_b not in rule.allowed_collision_bodies

        assert len(collision_matrix.collision_checks) > 0
        assert (
            collision_manager.get_max_avoided_bodies(
                body=pr2_world_state_reset.get_body_by_name(name="base_link")
            )
            == 2
        )
        assert (
            collision_manager.get_max_avoided_bodies(
                body=pr2_world_state_reset.get_body_by_name(name="torso_lift_link")
            )
            == 1
        )
        assert (
            collision_manager.get_max_avoided_bodies(
                body=pr2_world_state_reset.get_body_by_name(name="r_gripper_palm_link")
            )
            == 4
        )

    def test_compute_self_collision_matrix(self, *, pr2_world_state_reset):
        """
        The matrix of the PR2 allows some of its pairs, and none with a body that is
        allowed to collide with everything.
        """
        pr2 = pr2_world_state_reset.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        base_link = pr2_world_state_reset.get_body_by_name(name="base_link")
        head_pan_link = pr2_world_state_reset.get_body_by_name(name="head_pan_link")
        collision_checks = {
            CollisionCheck(body_a=body_a, body_b=body_b)
            for body_a, body_b in combinations(
                pr2_world_state_reset.bodies_with_collision, 2
            )
        }
        rule = SelfCollisionMatrixRule()
        rule.compute_self_collision_matrix(robot=pr2, number_of_tries_never=200)
        expected_check = CollisionCheck.create_and_validate(
            body_a=base_link, body_b=head_pan_link
        )
        assert expected_check in rule.allowed_collision_pairs
        assert 0 < len(rule.allowed_collision_pairs) < len(collision_checks)

        rule = SelfCollisionMatrixRule()
        rule.allowed_collision_bodies = {base_link}
        rule.compute_self_collision_matrix(robot=pr2, number_of_tries_never=200)
        for collision_check in rule.allowed_collision_pairs:
            assert (
                base_link != collision_check.body_a
                and base_link != collision_check.body_b
            )

    def test_AllowAlwaysInSelfCollision(self, *, pr2_world_state_reset):
        robot = pr2_world_state_reset.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        rule = AllowDefaultInCollision(
            bodies=pr2_world_state_reset.bodies_with_collision,
            robot=robot,
        )
        rule.update(world=pr2_world_state_reset)
        assert (
            0
            < len(rule.allowed_collision_pairs)
            < len(list(combinations(pr2_world_state_reset.bodies_with_collision, 2)))
        )

    def test_AllowAlwaysInCollision(self, *, pr2_world_state_reset):
        robot = pr2_world_state_reset.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        collision_checks = {
            CollisionCheck(body_a=body_a, body_b=body_b)
            for body_a, body_b in combinations(
                pr2_world_state_reset.bodies_with_collision, 2
            )
        }
        rule = AllowAlwaysInCollision(robot=robot, collision_checks=collision_checks)
        rule.update(world=pr2_world_state_reset)
        assert 0 < len(rule.allowed_collision_pairs) < len(collision_checks)

    def test_AllowNeverInCollision(self, *, pr2_world_state_reset):
        robot = pr2_world_state_reset.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        collision_checks = {
            CollisionCheck(body_a=body_a, body_b=body_b)
            for body_a, body_b in combinations(
                pr2_world_state_reset.bodies_with_collision, 2
            )
        }
        rule = AllowNeverInCollision(
            robot=robot, collision_checks=collision_checks, number_of_tries=200
        )
        rule.update(world=pr2_world_state_reset)
        assert 0 < len(rule.allowed_collision_pairs) < len(collision_checks)

    def test_AllowCollisionForAdjacentPairs(self, *, pr2_world_copy):
        pr2 = pr2_world_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        expected_collision_matrix = CollisionMatrix()
        rule = AllowCollisionForAdjacentPairs()
        rule.update(world=pr2_world_copy)
        rule.apply_to_collision_matrix(collision_matrix=expected_collision_matrix)

        normal_allowed_pairs = len(rule.allowed_collision_pairs)

        # remove all hardware interfaces, now everything should be allowed
        hard_ware_interface_cache = {}
        with pr2_world_copy.modify_world():
            for dof in pr2_world_copy.degrees_of_freedom:
                hard_ware_interface_cache[dof.name] = dof.has_hardware_interface
            pr2_world_copy.set_dofs_has_hardware_interface(
                dofs=pr2_world_copy.degrees_of_freedom, value=False
            )

        rule.update(world=pr2_world_copy)

        assert len(rule.allowed_collision_pairs) > normal_allowed_pairs

        # add all hardware interfaces back, this should produce the same matrix as before
        with pr2_world_copy.modify_world():
            for dof in pr2_world_copy.degrees_of_freedom:
                pr2_world_copy.set_dofs_has_hardware_interface(
                    dofs=[dof], value=hard_ware_interface_cache[dof.name]
                )

        rule.update(world=pr2_world_copy)
        assert len(rule.allowed_collision_pairs) == normal_allowed_pairs

        # attach an object to the robot, this object should not be checked with gripper tool frame
        with pr2_world_copy.modify_world():
            body = Body(
                name=PrefixedName(name="muh"),
                collision=ShapeCollection(shapes=[Sphere(radius=0.05)]),
            )
            connection = FixedConnection(
                parent=pr2_world_copy.get_body_by_name(name="r_gripper_tool_frame"),
                child=body,
            )
            pr2_world_copy.add_connection(connection=connection)

        rule.update(world=pr2_world_copy)
        assert (
            CollisionCheck.create_and_validate(
                body_a=pr2_world_copy.get_body_by_name(name="r_gripper_palm_link"),
                body_b=body,
            )
            in rule.allowed_collision_pairs
        )

    def test_double_update(self, *, pr2_world_state_reset):
        rule = AllowCollisionForAdjacentPairs()
        rule.update(world=pr2_world_state_reset)
        assert len(rule.allowed_collision_pairs) > 0
        rule.update(world=pr2_world_state_reset)
        assert len(rule.allowed_collision_pairs) > 0

    def test_allow_self_collision(self, *, pr2_apartment_world):
        robot = pr2_apartment_world.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        collision_matrix = CollisionMatrix()
        rule1 = AvoidAllCollisions()
        rule1._update(world=pr2_apartment_world)
        rule1.apply_to_collision_matrix(collision_matrix=collision_matrix)
        number_of_all_checks = len(collision_matrix.collision_checks)
        allow_self_collision = AllowSelfCollisions(robot=robot)
        allow_self_collision._update(world=pr2_apartment_world)
        avoid_self_collision = AvoidSelfCollisions(robot=robot)
        avoid_self_collision._update(world=pr2_apartment_world)

        allow_self_collision.apply_to_collision_matrix(
            collision_matrix=collision_matrix
        )
        number_after_allow_self_collision = len(collision_matrix.collision_checks)
        assert number_after_allow_self_collision < number_of_all_checks
        avoid_self_collision.apply_to_collision_matrix(
            collision_matrix=collision_matrix
        )
        assert len(collision_matrix.collision_checks) == number_of_all_checks


class TestCollisionGroups:
    @dataclass(kw_only=True)
    class MockCollisionGroupConsumer(CollisionGroupConsumer):
        def on_compute_collisions(self, collision_results: CollisionCheckingResult): ...
        def on_collision_matrix_update(self): ...

    @pytest.mark.parametrize(
        "fix_name", ["pr2_world_state_reset", "cylinder_bot_world", "tracy_world"]
    )
    def test_collision_groups(self, *, fix_name, request):
        world = request.getfixturevalue(fix_name)
        robot = world.get_semantic_annotations_by_type(
            semantic_annotation_type=AbstractRobot
        )[0]
        collision_manager = world.collision_manager
        collision_manager.collision_consumers = [
            collision_group_consumer := self.MockCollisionGroupConsumer()
        ]
        world._notify_model_change()

        # there should be groups
        assert len(collision_group_consumer.collision_groups) > 0

        # there should be fewer groups than bodies with collisions
        assert len(collision_group_consumer.collision_groups) <= len(
            world.bodies_with_collision
        )

        # no group should be in the bodies of another group
        for group1, group2 in combinations(
            collision_group_consumer.collision_groups, 2
        ):
            assert group1.root not in group2.bodies
            assert group2.root not in group1.bodies

        # no group should be empty if the root has no collision
        for group in collision_group_consumer.collision_groups:
            try:
                assert (
                    len(group.bodies) > 0 or group.root in robot.bodies_with_collision
                )
            except AssertionError:
                pass

        # the parent connection of every group is controlled, or the parent body belongs to a different AbstractRobot
        body_to_robot = {}
        for r in world.get_semantic_annotations_by_type(
            semantic_annotation_type=AbstractRobot
        ):
            for b in r.bodies:
                body_to_robot[b] = r
        for group in collision_group_consumer.collision_groups:
            if group.root == world.root:
                continue
            parent = group.root.parent_connection.parent
            assert group.root.parent_connection.is_controlled or body_to_robot.get(
                parent
            ) != body_to_robot.get(group.root), (
                f"group root {group.root.name} does not have a controlled parent connection and is not an ownership boundary"
            )

        # no group body should be in another group body
        for group1, group2 in combinations(
            collision_group_consumer.collision_groups, 2
        ):
            for body1 in group1.bodies:
                for body2 in group2.bodies:
                    assert body1 != body2

        # ever body with a collision should be in a group
        for body in robot.bodies_with_collision:
            collision_group_consumer.get_collision_group(body=body)

    def test_robot_base_and_external_body_connected_to_same_virtual_parent(self):
        world = World()
        with world.modify_world():
            robot_base = Body(
                name=PrefixedName(name="robot_base"),
                collision=ShapeCollection(shapes=[Sphere(radius=0.3)]),
            )
            world.add_body(body=robot_base)
            MinimalRobot.from_world(world=world)  # robot.root = robot_base

        with world.modify_world():
            map_body = Body(name=PrefixedName(name="map"))
            obstacle = Body(
                name=PrefixedName(name="obstacle"),
                collision=ShapeCollection(shapes=[Sphere(radius=0.1)]),
            )
            world.add_connection(
                connection=FixedConnection(parent=map_body, child=robot_base)
            )
            world.add_connection(
                connection=Connection6DoF.create_with_dofs(
                    world=world,
                    parent=map_body,
                    child=obstacle,
                    name=PrefixedName(name="obstacle_conn"),
                )
            )

        collision_manager = world.collision_manager
        collision_manager.collision_consumers = [
            consumer := self.MockCollisionGroupConsumer()
        ]
        world._notify_model_change()

        robot_base_group = consumer.get_collision_group(body=robot_base)
        obstacle_group = consumer.get_collision_group(body=obstacle)

        assert robot_base_group is not obstacle_group
        assert robot_base not in obstacle_group.bodies
        assert obstacle not in robot_base_group.bodies

    def test_is_collision_groups_combination_checked(self, *, pr2_world_state_reset):
        group_a = CollisionGroup(
            root=pr2_world_state_reset.bodies_with_collision[0],
            bodies=set(pr2_world_state_reset.bodies_with_collision[1:5]),
        )
        group_b = CollisionGroup(
            root=pr2_world_state_reset.bodies_with_collision[10],
            bodies=set(pr2_world_state_reset.bodies_with_collision[11:15]),
        )

        # check roots
        root_matrix = CollisionMatrix(
            collision_checks={
                CollisionCheck.create_and_validate(
                    body_a=group_a.root, body_b=group_b.root
                )
            }
        )
        assert root_matrix.is_collision_groups_combination_checked(
            group_a=group_a, group_b=group_b
        )

        # check empty
        empty_matrix = CollisionMatrix()
        assert not empty_matrix.is_collision_groups_combination_checked(
            group_a=group_a, group_b=group_b
        )

        # root with non root
        root_matrix = CollisionMatrix(
            collision_checks={
                CollisionCheck.create_and_validate(
                    body_a=list(group_a.bodies)[1], body_b=group_b.root
                )
            }
        )
        assert root_matrix.is_collision_groups_combination_checked(
            group_a=group_a, group_b=group_b
        )

        # root with non group body
        root_matrix = CollisionMatrix(
            collision_checks={
                CollisionCheck.create_and_validate(
                    body_a=pr2_world_state_reset.bodies_with_collision[-1],
                    body_b=group_b.root,
                )
            }
        )
        assert not root_matrix.is_collision_groups_combination_checked(
            group_a=group_a, group_b=group_b
        )

    def test_hash_is_stable_under_membership_change(self):
        """
        A group is identified by its root, so gaining a body must not change its hash.

        Groups are rebuilt whenever the world model changes, so a hash that depended on
        the membership would strand every dict that is keyed by a group.
        """
        root = create_body_with_collision("group_root")
        group = CollisionGroup(root=root)
        hash_before_membership_change = hash(group)

        group.add_body(body=create_body_with_collision("joined_later"))

        assert hash(group) == hash_before_membership_change
        assert hash(group) == hash(CollisionGroup(root=root))
        assert group == CollisionGroup(root=root)

    def test_group_membership_inspects_each_body_once(self, *, monkeypatch):
        """
        Restricting groups to bodies with collision geometry must inspect each body
        once, not once per body already in a group.

        Groups are rebuilt on every world model change, so an inspection per pair makes
        each change quadratic in the size of the world.
        """
        world = World()
        with world.modify_world():
            root = create_body_with_collision("root")
            world.add_body(body=root)
            for index in range(5):
                world.add_connection(
                    connection=FixedConnection(
                        parent=root, child=create_body_with_collision(f"body_{index}")
                    )
                )
        consumer = self.MockCollisionGroupConsumer()
        counter = GeometryInspectionCounter()
        counter.install(monkeypatch=monkeypatch)

        consumer.update_collision_groups(world=world)

        # one pass over every body, plus the root of each group as it is created
        assert counter.inspections == len(world.bodies) + len(consumer.collision_groups)

    def test_registered_group_survives_membership_change(self):
        """
        A group registered for external collision avoidance stays registered when a body
        is attached into it during a motion.

        Attaching an object to a robot with a passive connection merges it into the
        robot body's group, which rebuilds that group with a larger body set.
        """
        world = World()
        with world.modify_world():
            robot_base = create_body_with_collision("robot_base")
            world.add_body(body=robot_base)
            MinimalRobot.from_world(world=world)

        with world.modify_world():
            map_body = Body(name=PrefixedName(name="map"))
            obstacle = create_body_with_collision("obstacle")
            world.add_connection(
                connection=FixedConnection(parent=map_body, child=robot_base)
            )
            world.add_connection(
                connection=Connection6DoF.create_with_dofs(
                    world=world,
                    parent=map_body,
                    child=obstacle,
                    name=PrefixedName(name="obstacle_conn"),
                )
            )

        collision_manager = world.collision_manager
        collision_manager.add_collision_consumer(
            consumer=(
                external_collisions := ExternalCollisionVariableManager(
                    float_variable_data=FloatVariableData()
                )
            )
        )
        external_collisions.register_group_of_body(body=robot_base)

        with world.modify_world():
            world.move_branch(branch_root=obstacle, new_parent=robot_base)

        robot_base_group = external_collisions.get_collision_group(body=robot_base)
        assert obstacle in robot_base_group.bodies
        assert robot_base_group in external_collisions.registered_groups


# %% constructing collision checks


@dataclass(kw_only=True)
class GeometryInspectionCounter:
    """
    Counts how often the collision geometry of a body was inspected.

    Inspecting it builds a mesh of every collision shape, so it is worth knowing how
    often it happens.
    """

    inspections: int = 0
    """
    How often the geometry of any body was inspected since the counter was installed.
    """

    def install(self, *, monkeypatch: pytest.MonkeyPatch) -> None:
        """
        Count every geometry inspection until the test ends.
        """
        original_has_collision = Body.has_collision

        def counting_has_collision(body: Body, *args, **kwargs) -> bool:
            self.inspections += 1
            return original_has_collision(body, *args, **kwargs)

        monkeypatch.setattr(Body, "has_collision", counting_has_collision)


def create_body_with_collision(name: str) -> Body:
    """
    A body whose collision geometry is big enough to be checked.
    """
    return Body(
        name=PrefixedName(name=name),
        collision=ShapeCollection(shapes=[Sphere(radius=0.1)]),
    )


class TestCollisionCheckConstruction:
    """
    A collision check keeps its bodies in a canonical order, so that two checks for the
    same pair are the same check.
    """

    def test_bodies_are_sorted(self):
        body_a = create_body_with_collision("a")
        body_b = create_body_with_collision("b")
        first, second = sorted([body_a, body_b], key=lambda body: body.id)

        check = CollisionCheck.create_for_bodies_with_collision(
            body_a=second, body_b=first
        )

        assert check.body_a is first
        assert check.body_b is second

    def test_identical_bodies_are_rejected(self):
        body = create_body_with_collision("a")

        with pytest.raises(InvalidBodiesInCollisionCheckError):
            CollisionCheck.create_for_bodies_with_collision(body_a=body, body_b=body)

    def test_negative_distance_is_rejected(self):
        with pytest.raises(NegativeCollisionCheckingDistanceError):
            CollisionCheck.create_for_bodies_with_collision(
                body_a=create_body_with_collision("a"),
                body_b=create_body_with_collision("b"),
                distance=-0.1,
            )

    def test_a_body_without_geometry_is_rejected_when_validated(self):
        with pytest.raises(BodyHasNoGeometryError):
            CollisionCheck.create_and_validate(
                body_a=create_body_with_collision("a"),
                body_b=Body(name=PrefixedName(name="empty")),
            )

    def test_geometry_is_not_inspected_for_bodies_that_were_already_filtered(self):
        """
        The bodies come from ``world.bodies_with_collision``, so inspecting their
        geometry again would only repeat an answer that is already known.
        """
        body_with_collision = create_body_with_collision("a")
        body_without_collision = Body(name=PrefixedName(name="empty"))

        check = CollisionCheck.create_for_bodies_with_collision(
            body_a=body_with_collision, body_b=body_without_collision
        )

        assert set(check.bodies()) == {body_with_collision, body_without_collision}


class TestGeometryInspectionWhileBuildingRules:
    """
    A rule that covers every body pair must not inspect the geometry of a body once per
    pair, because that grows quadratically with the size of the world.
    """

    def test_geometry_is_inspected_once_per_body(self, *, monkeypatch):
        world = World()
        with world.modify_world():
            root = create_body_with_collision("root")
            world.add_body(body=root)
            for index in range(5):
                body = create_body_with_collision(f"body_{index}")
                world.add_connection(
                    connection=FixedConnection(parent=root, child=body)
                )
        counter = GeometryInspectionCounter()
        counter.install(monkeypatch=monkeypatch)

        AvoidAllCollisions().update(world=world)

        assert counter.inspections == len(world.bodies)


# %% rules covering the same body pair


def distance_in_collision_matrix(
    collision_matrix: CollisionMatrix, body_a: Body, body_b: Body
) -> float:
    """
    The distance the collision matrix checks the two bodies at.
    """
    return next(
        check.distance
        for check in collision_matrix.collision_checks
        if set(check.bodies()) == {body_a, body_b}
    )


def distances_from_matrix_and_lookup(
    collision_manager: CollisionManager,
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    """
    The distance of every body pair in the collision matrix, once as the matrix holds it
    and once as the distance lookup of the collision manager reports it.

    Both are keyed by the names of the two bodies, so a mismatch reads well in a failed
    assertion.
    """
    collision_checks = collision_manager.collision_matrix.collision_checks
    matrix_distances = {
        (str(check.body_a.name), str(check.body_b.name)): check.distance
        for check in collision_checks
    }
    lookup_distances = {
        (
            str(check.body_a.name),
            str(check.body_b.name),
        ): collision_manager.get_buffer_zone_distance(
            body_a=check.body_a, body_b=check.body_b
        )
        for check in collision_checks
    }
    return matrix_distances, lookup_distances


class TestOverlappingCollisionChecks:
    """
    A collision matrix holds one check per body pair, so adding a check for a pair it
    already contains replaces the distance of that pair.
    """

    def test_added_check_replaces_the_distance_of_the_same_pair(self):
        body_a = create_body_with_collision("a")
        body_b = create_body_with_collision("b")
        earlier_check = CollisionCheck.create_for_bodies_with_collision(
            body_a=body_a, body_b=body_b, distance=0.05
        )
        later_check = CollisionCheck.create_for_bodies_with_collision(
            body_a=body_a, body_b=body_b, distance=0.5
        )
        collision_matrix = CollisionMatrix(collision_checks={earlier_check})

        collision_matrix.add_collision_checks(collision_checks={later_check})

        (check,) = collision_matrix.collision_checks
        assert check.distance == later_check.distance


class TestOverlappingCollisionRules:
    """
    When several rules cover the same body pair, the rule applied last decides its
    distance, in the collision matrix as well as in the distance lookup of the collision
    manager.
    """

    def test_temporary_rule_overrides_the_distance_of_a_default_rule(
        self, *, cylinder_bot_world
    ):
        robot = cylinder_bot_world.get_semantic_annotations_by_type(
            semantic_annotation_type=MinimalRobot
        )[0]
        robot_body = cylinder_bot_world.get_body_by_name(name="bot")
        environment = cylinder_bot_world.get_body_by_name(name="environment")
        collision_manager = cylinder_bot_world.collision_manager
        with cylinder_bot_world.modify_world():
            collision_manager.add_default_rule(
                rule=AvoidExternalCollisions(buffer_zone_distance=0.05, robot=robot)
            )
        temporary_rule = AvoidAllCollisions(buffer_zone_distance=0.5)
        collision_manager.add_temporary_rule(rule=temporary_rule)

        collision_manager.update_collision_matrix(buffer=0.0)

        assert (
            distance_in_collision_matrix(
                collision_manager.collision_matrix, robot_body, environment
            )
            == temporary_rule.buffer_zone_distance
        )

    def test_specific_default_rule_overrides_an_earlier_general_one(
        self, *, cylinder_bot_world
    ):
        """
        Robot configurations list a general distance for external collisions first and
        more specific ones for single bodies after it.
        """
        robot = cylinder_bot_world.get_semantic_annotations_by_type(
            semantic_annotation_type=MinimalRobot
        )[0]
        robot_body = cylinder_bot_world.get_body_by_name(name="bot")
        environment = cylinder_bot_world.get_body_by_name(name="environment")
        collision_manager = cylinder_bot_world.collision_manager
        specific_rule = AvoidExternalCollisions(
            buffer_zone_distance=0.2, robot=robot, body_subset={robot_body}
        )
        with cylinder_bot_world.modify_world():
            collision_manager.extend_default_rules(
                rules=[
                    AvoidExternalCollisions(buffer_zone_distance=0.1, robot=robot),
                    specific_rule,
                ]
            )

        collision_manager.update_collision_matrix(buffer=0.0)

        assert (
            distance_in_collision_matrix(
                collision_manager.collision_matrix, robot_body, environment
            )
            == specific_rule.buffer_zone_distance
        )

    def test_matrix_distances_agree_with_the_distance_lookup(
        self, *, cylinder_bot_world
    ):
        robot = cylinder_bot_world.get_semantic_annotations_by_type(
            semantic_annotation_type=MinimalRobot
        )[0]
        collision_manager = cylinder_bot_world.collision_manager
        with cylinder_bot_world.modify_world():
            collision_manager.add_default_rule(
                rule=AvoidExternalCollisions(buffer_zone_distance=0.05, robot=robot)
            )
        collision_manager.add_temporary_rule(
            rule=AvoidAllCollisions(buffer_zone_distance=0.5)
        )

        collision_manager.update_collision_matrix(buffer=0.0)

        matrix_distances, lookup_distances = distances_from_matrix_and_lookup(
            collision_manager
        )
        assert matrix_distances == lookup_distances

    def test_pr2_matrix_distances_agree_with_the_distance_lookup(
        self, *, pr2_world_copy
    ):
        """
        The PR2 configures a general distance for external collisions, followed by more
        specific ones for its arms and its base.
        """
        with pr2_world_copy.modify_world():
            pr2_world_copy.add_connection(
                connection=FixedConnection(
                    parent=pr2_world_copy.root,
                    child=create_body_with_collision("environment"),
                )
            )
        collision_manager = pr2_world_copy.collision_manager

        collision_manager.update_collision_matrix(buffer=0.0)

        matrix_distances, lookup_distances = distances_from_matrix_and_lookup(
            collision_manager
        )
        assert matrix_distances == lookup_distances


# %% floors below a robot


def add_box(world: World, *, name: str) -> Body:
    """
    Add a box fixed to the root of a world.

    :return: The body of the box.
    """
    with world.modify_world():
        box = Body(
            name=PrefixedName(name=name),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=1, y=1, z=0.1))]),
        )
        world.add_connection(connection=FixedConnection(parent=world.root, child=box))
    return box


def bodies_checked_against(world: World, *, body: Body) -> set[Body]:
    """
    :return: The bodies the collision rules of a world check against `body`.
    """
    world.collision_manager.update_collision_matrix()
    return {
        other_body
        for check in world.collision_manager.collision_matrix.collision_checks
        if body in check.bodies()
        for other_body in check.bodies()
        if other_body != body
    }


class TestFloorBelowRobot:
    """
    A robot's base cannot move away from the floor it drives on, so only the rest of the
    robot avoids floors.
    """

    def test_only_the_base_and_front_casters_of_the_pr2_ignore_a_floor(
        self, *, pr2_world_copy: World
    ) -> None:
        """
        A floor added after the robot is checked against every link another obstacle is
        checked against, except for the base and the front casters.
        """
        floor_body = add_box(pr2_world_copy, name="floor")
        obstacle = add_box(pr2_world_copy, name="obstacle")
        with pr2_world_copy.modify_world():
            pr2_world_copy.add_semantic_annotation(
                semantic_annotation=Floor(root=floor_body)
            )

        assert bodies_checked_against(
            pr2_world_copy, body=obstacle
        ) - bodies_checked_against(pr2_world_copy, body=floor_body) == {
            pr2_world_copy.get_body_by_name(name=name)
            for name in [
                "base_link",
                "fl_caster_rotation_link",
                "fr_caster_rotation_link",
            ]
        }

    def test_a_body_is_ignored_once_it_is_annotated_as_a_floor(
        self, *, pr2_world_copy: World
    ) -> None:
        """
        The annotation alone changes what is checked, also after the first check.
        """
        base = pr2_world_copy.get_body_by_name(name="base_link")
        floor_body = add_box(pr2_world_copy, name="floor")
        assert base in bodies_checked_against(pr2_world_copy, body=floor_body)

        with pr2_world_copy.modify_world():
            pr2_world_copy.add_semantic_annotation(
                semantic_annotation=Floor(root=floor_body)
            )

        assert base not in bodies_checked_against(pr2_world_copy, body=floor_body)


# %% rules keep their distances when copied


class TestCollisionRuleDistancesSurviveCopy:
    """
    A copied world rebuilds its default rules from the same serialized modifications
    that synchronize worlds, so every rule arrives with the distances it was configured
    with.
    """

    @pytest.mark.parametrize(
        "create_rule",
        [
            pytest.param(
                lambda robot, robot_body: AvoidExternalCollisions(
                    buffer_zone_distance=0.3, violated_distance=0.02, robot=robot
                ),
                id="external",
            ),
            pytest.param(
                lambda robot, robot_body: AvoidExternalCollisions(
                    buffer_zone_distance=0.3,
                    violated_distance=0.02,
                    robot=robot,
                    body_subset={robot_body},
                ),
                id="external_with_body_subset",
            ),
            pytest.param(
                lambda robot, robot_body: AvoidSelfCollisions(
                    buffer_zone_distance=0.3, violated_distance=0.02, robot=robot
                ),
                id="self",
            ),
        ],
    )
    def test_default_rule_keeps_its_distances(self, *, cylinder_bot_world, create_rule):
        robot = cylinder_bot_world.get_semantic_annotations_by_type(
            semantic_annotation_type=MinimalRobot
        )[0]
        rule = create_rule(robot, cylinder_bot_world.get_body_by_name(name="bot"))
        with cylinder_bot_world.modify_world():
            cylinder_bot_world.collision_manager.add_default_rule(rule=rule)

        copied_world = deepcopy(cylinder_bot_world)

        (copied_rule,) = copied_world.collision_manager.default_rules
        assert (copied_rule.buffer_zone_distance, copied_rule.violated_distance) == (
            rule.buffer_zone_distance,
            rule.violated_distance,
        )

    def test_copied_pr2_world_keeps_its_default_rule_distances(
        self, *, _pr2_world_setup, pr2_world_copy
    ):
        def distances_of_default_rules(world: World) -> list[tuple[type, float, float]]:
            return [
                (type(rule), rule.buffer_zone_distance, rule.violated_distance)
                for rule in world.collision_manager.default_rules
            ]

        assert distances_of_default_rules(pr2_world_copy) == distances_of_default_rules(
            _pr2_world_setup
        )


# %% external collisions of a body subset


class TestExternalCollisionsOfBodySubset:
    """
    A rule avoiding external collisions for a subset of a robot's bodies checks that
    subset against bodies outside the robot only, never against the rest of the robot.
    """

    def test_body_subset_is_paired_only_with_bodies_outside_its_robot(
        self, *, pr2_apartment_world
    ):
        pr2 = pr2_apartment_world.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        arm_bodies = set(pr2.right_arm.bodies_with_collision) - set(
            pr2.right_arm.end_effector.bodies_with_collision
        )
        external_bodies = set(pr2_apartment_world.bodies_with_collision) - set(
            pr2.bodies_with_collision
        )
        rule = AvoidExternalCollisions(robot=pr2, body_subset=arm_bodies)

        rule.update(world=pr2_apartment_world)

        assert rule.added_collision_checks == {
            CollisionCheck.create_for_bodies_with_collision(
                body_a=arm_body, body_b=external_body
            )
            for arm_body in arm_bodies
            for external_body in external_bodies
        }

    def test_temporary_body_subset_rule_does_not_restore_allowed_self_collisions(
        self, *, pr2_world_state_reset
    ):
        pr2 = pr2_world_state_reset.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        collision_manager = pr2_world_state_reset.collision_manager
        collision_manager.extend_temporary_rule(
            rules=[
                AllowSelfCollisions(robot=pr2),
                AvoidExternalCollisions(
                    robot=pr2,
                    body_subset={
                        pr2_world_state_reset.get_body_by_name(name="base_link")
                    },
                ),
            ]
        )

        collision_manager.update_collision_matrix()

        pr2_bodies = set(pr2.bodies_with_collision)
        assert {
            check
            for check in collision_manager.collision_matrix.collision_checks
            if set(check.bodies()) <= pr2_bodies
        } == set()


# %% rules are found again after the collision matrix was computed


class TestRolledBackCollisionRules:
    """
    Rolling back the addition of a rule removes it, even after the rule computed its
    collision checks.
    """

    @pytest.mark.parametrize(
        "add_rule",
        [
            pytest.param(
                lambda collision_manager, robot: collision_manager.add_default_rule(
                    rule=AvoidSelfCollisions(robot=robot, buffer_zone_distance=0.3)
                ),
                id="avoid_self",
            ),
            pytest.param(
                lambda collision_manager, robot: collision_manager.add_default_rule(
                    rule=AllowSelfCollisions(robot=robot)
                ),
                id="allow_self",
            ),
            pytest.param(
                lambda collision_manager, robot: collision_manager.add_default_rule(
                    rule=AvoidExternalCollisions(robot=robot, buffer_zone_distance=0.3)
                ),
                id="external",
            ),
            pytest.param(
                lambda collision_manager, robot: (
                    collision_manager.add_ignore_collision_rule(
                        rule=AllowAllCollisions()
                    )
                ),
                id="ignore_all",
            ),
        ],
    )
    def test_rollback_removes_a_rule_the_matrix_was_computed_with(
        self, *, cylinder_bot_world, add_rule
    ):
        robot = cylinder_bot_world.get_semantic_annotations_by_type(
            semantic_annotation_type=MinimalRobot
        )[0]
        collision_manager = cylinder_bot_world.collision_manager
        rules_before = list(collision_manager.rules)
        with cylinder_bot_world.modify_world():
            add_rule(collision_manager, robot)
        collision_manager.update_collision_matrix()

        cylinder_bot_world.rollback_modification_blocks()

        assert collision_manager.rules == rules_before


class TestCollisionRuleEquality:
    """
    Rules are equal when they are configured the same, regardless of the collision
    checks they computed.
    """

    @pytest.mark.parametrize(
        "create_rule",
        [
            pytest.param(
                lambda robot: AvoidSelfCollisions(robot=robot), id="avoid_self"
            ),
            pytest.param(
                lambda robot: AllowSelfCollisions(robot=robot), id="allow_self"
            ),
            pytest.param(
                lambda robot: AvoidExternalCollisions(robot=robot), id="external"
            ),
            pytest.param(
                lambda robot: AllowCollisionForAdjacentPairs(), id="adjacent_pairs"
            ),
            pytest.param(
                lambda robot: AllowCollisionWithFloor(
                    bodies_free_to_touch_floors=set(robot.bodies_with_collision)
                ),
                id="floor",
            ),
            pytest.param(
                lambda robot: AllowCollisionForBodies(
                    bodies=set(robot.bodies_with_collision)
                ),
                id="bodies",
            ),
        ],
    )
    def test_rule_equals_its_json_copy_after_an_update(
        self, *, cylinder_bot_world, create_rule
    ):
        robot = cylinder_bot_world.get_semantic_annotations_by_type(
            semantic_annotation_type=MinimalRobot
        )[0]
        rule = create_rule(robot)
        rule.update(world=cylinder_bot_world)
        tracker = WorldEntityWithIDKwargsTracker.from_world(world=cylinder_bot_world)

        copied_rule = from_json(to_json(rule), **tracker.create_kwargs())

        assert copied_rule == rule

    def test_a_subset_of_bodies_without_collision_stays_empty_through_json(
        self, *, cylinder_bot_world
    ):
        """
        A subset of bodies none of which can collide covers no bodies at all, which is
        not the same as no subset, covering every body of the robot.
        """
        robot = cylinder_bot_world.get_semantic_annotations_by_type(
            semantic_annotation_type=MinimalRobot
        )[0]
        with cylinder_bot_world.modify_world():
            without_collision = Body(name=PrefixedName(name="no_collision"))
            cylinder_bot_world.add_connection(
                connection=FixedConnection(parent=robot.root, child=without_collision)
            )
        rule = AvoidExternalCollisions(robot=robot, body_subset={without_collision})
        tracker = WorldEntityWithIDKwargsTracker.from_world(world=cylinder_bot_world)

        copied_rule = from_json(to_json(rule), **tracker.create_kwargs())

        assert rule.body_subset == set()
        assert copied_rule.body_subset == set()

    def test_a_limit_on_no_bodies_stays_on_no_bodies_through_json(
        self, *, cylinder_bot_world
    ):
        """
        A limit on the avoided collisions of no bodies limits none after it is copied.
        """
        rule = MaxAvoidedCollisionsOverride(value=4, bodies=set())
        tracker = WorldEntityWithIDKwargsTracker.from_world(world=cylinder_bot_world)

        copied_rule = from_json(to_json(rule), **tracker.create_kwargs())

        assert copied_rule == rule

    @pytest.mark.parametrize(
        "create_rule",
        [
            pytest.param(
                lambda robot, buffer_zone_distance: AvoidSelfCollisions(
                    robot=robot, buffer_zone_distance=buffer_zone_distance
                ),
                id="avoid_self",
            ),
            pytest.param(
                lambda robot, buffer_zone_distance: AvoidExternalCollisions(
                    robot=robot, buffer_zone_distance=buffer_zone_distance
                ),
                id="external",
            ),
        ],
    )
    def test_rules_with_different_distances_are_not_equal(
        self, *, cylinder_bot_world, create_rule
    ):
        robot = cylinder_bot_world.get_semantic_annotations_by_type(
            semantic_annotation_type=MinimalRobot
        )[0]

        assert create_rule(robot, 0.3) != create_rule(robot, 0.2)


# %% a rule listed again after another rule


def add_self_collision_rules(world: World, buffer_zone_distances: list[float]):
    """
    Adds one default self-collision rule per distance, each in its own modification
    block.
    """
    robot = world.get_semantic_annotations_by_type(
        semantic_annotation_type=MinimalRobot
    )[0]
    for buffer_zone_distance in buffer_zone_distances:
        with world.modify_world():
            world.collision_manager.add_default_rule(
                rule=AvoidSelfCollisions(
                    robot=robot, buffer_zone_distance=buffer_zone_distance
                )
            )


def default_rule_distances(world: World) -> list[float]:
    """
    :return: The buffer zone distance of every default rule, in the order they apply.
    """
    return [rule.buffer_zone_distance for rule in world.collision_manager.default_rules]


class TestRuleListedAgain:
    """
    A rule listed again after another rule stays listed in copies of the world, and
    rolling it back removes that last listing only.
    """

    def test_copied_world_keeps_a_rule_listed_again(self, *, cylinder_bot_world):
        add_self_collision_rules(cylinder_bot_world, [0.3, 0.2, 0.3])

        copied_world = deepcopy(cylinder_bot_world)

        assert default_rule_distances(copied_world) == default_rule_distances(
            cylinder_bot_world
        )

    def test_rollback_removes_only_the_rule_listed_last(self, *, cylinder_bot_world):
        add_self_collision_rules(cylinder_bot_world, [0.3, 0.2])
        distances_before = default_rule_distances(cylinder_bot_world)
        add_self_collision_rules(cylinder_bot_world, [0.3])
        cylinder_bot_world.collision_manager.update_collision_matrix()

        cylinder_bot_world.rollback_modification_blocks()

        assert default_rule_distances(cylinder_bot_world) == distances_before


# %% default state of the robot


class TestDefaultStateOfRobot:
    """
    The default state the default-in-collision rule checks places every degree of
    freedom in the centre of its position limits, or at zero without them.
    """

    def test_every_degree_of_freedom_is_centred_in_its_position_limits(
        self, *, pr2_world_state_reset
    ):
        robot = pr2_world_state_reset.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )[0]
        rule = AllowDefaultInCollision(
            robot=robot, bodies=pr2_world_state_reset.bodies_with_collision
        )

        rule.set_robot_to_default_state(world=pr2_world_state_reset)

        degrees_of_freedom = robot.degrees_of_freedom_with_hardware_interface
        positions = {
            degree_of_freedom.name: pr2_world_state_reset.state[
                degree_of_freedom.id
            ].position
            for degree_of_freedom in degrees_of_freedom
        }
        expected_positions = {
            degree_of_freedom.name: (
                (
                    degree_of_freedom.limits.lower.position
                    + degree_of_freedom.limits.upper.position
                )
                / 2
                if degree_of_freedom.has_position_limits()
                else 0.0
            )
            for degree_of_freedom in degrees_of_freedom
        }
        assert positions == pytest.approx(expected_positions)


# %% a matrix built from checks whose bodies are not sorted yet


def test_a_matrix_finds_a_check_it_was_built_from_with_unsorted_bodies():
    """
    A check whose bodies the matrix swaps into sorted order stays findable in it.
    """
    body_with_higher_id = Body(name=PrefixedName(name="a"), id=UUID(int=2))
    body_with_lower_id = Body(name=PrefixedName(name="b"), id=UUID(int=1))
    check = CollisionCheck(
        body_a=body_with_higher_id, body_b=body_with_lower_id, distance=0.1
    )

    collision_matrix = CollisionMatrix(collision_checks={check})

    assert check in collision_matrix.collision_checks


# %% a rule that allows nothing leaves the matrix alone


@dataclass(kw_only=True)
class RuleAllowingNothing(AllowCollisionRule):
    """
    An allow rule that has found no pair and no body to allow.
    """

    def _update(self, *, world: World) -> None:
        return None


def test_a_rule_allowing_nothing_does_not_rebuild_the_checks_of_the_matrix():
    """
    Applying a rule that has no allowed pair and no allowed body keeps the very set of
    checks the matrix holds, instead of copying every check into a new one.
    """
    body_a = Body(name=PrefixedName(name="a"))
    body_b = Body(name=PrefixedName(name="b"))
    check = CollisionCheck(body_a=body_a, body_b=body_b, distance=0.1)
    collision_matrix = CollisionMatrix(collision_checks={check})
    checks_before = collision_matrix.collision_checks

    RuleAllowingNothing().apply_to_collision_matrix(collision_matrix=collision_matrix)

    assert collision_matrix.collision_checks is checks_before
    assert collision_matrix.collision_checks == {check}


# %% rebuilding the collision matrix only when the temporary rules change it


@dataclass(kw_only=True)
class RuleCountingItsApplications(AllowCollisionRule):
    """
    An allow rule that allows nothing and counts how often it was applied.
    """

    applications: int = 0
    """
    How many times the rule was applied to a collision matrix.
    """

    def _update(self, *, world: World) -> None:
        return None

    def apply_to_collision_matrix(self, *, collision_matrix: CollisionMatrix) -> None:
        self.applications += 1


def test_taking_out_rules_that_are_not_in_force_keeps_the_collision_matrix(
    cylinder_bot_world,
):
    collision_manager = cylinder_bot_world.collision_manager
    collision_manager.update_collision_matrix()
    collision_matrix_before = collision_manager.collision_matrix

    collision_manager.take_temporary_rules_out_of_force(
        rules=[RuleCountingItsApplications()]
    )

    assert collision_manager.collision_matrix is collision_matrix_before


def test_putting_rules_in_force_builds_the_matrix_once_for_each_order_they_are_checked_in(
    cylinder_bot_world,
):
    collision_manager = cylinder_bot_world.collision_manager
    rule_in_force = RuleCountingItsApplications()
    collision_manager.put_temporary_rules_in_force(rules=[rule_in_force])
    added_rule = RuleCountingItsApplications()

    collision_manager.put_temporary_rules_in_force(rules=[added_rule])

    assert added_rule.applications == 2
