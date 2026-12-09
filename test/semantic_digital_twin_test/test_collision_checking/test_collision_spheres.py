"""
Collision spheres of bodies, and the rule that checks a robot by them when its bodies
are checked against bodies outside of it.
"""

from __future__ import annotations

import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from krrood.adapters.json_serializer import from_json, to_json
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.collision_checking.collision_detector import ClosestPoints
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidExternalCollisions,
    AvoidSelfCollisions,
    SelfCollisionMatrixRule,
    SubstituteSpheresInExternalChecks,
)
from semantic_digital_twin.collision_checking.collision_spheres import (
    CollisionSphere,
    RobotCollisionSpheres,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.exceptions import MissingCollisionSpheresError
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Box, Mesh, Scale, Shape
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% a robot of one body, approximated by two spheres


@pytest.fixture()
def upper_sphere() -> CollisionSphere:
    """
    :return: The sphere standing in for the upper half of the robot.
    """
    return CollisionSphere(x=0.0, y=0.0, z=0.15, radius=0.1)


@pytest.fixture()
def lower_sphere() -> CollisionSphere:
    """
    :return: The sphere standing in for the lower half of the robot, smaller than
        :func:`upper_sphere`.
    """
    return CollisionSphere(x=0.0, y=0.0, z=-0.15, radius=0.05)


@pytest.fixture()
def sphere_rule(cylinder_bot_world: World) -> SubstituteSpheresInExternalChecks:
    """
    :return: The rule checking the robot of `cylinder_bot_world` by its collision
        spheres, which is not in force yet.
    """
    robot = cylinder_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=MinimalRobot
    )[0]
    return SubstituteSpheresInExternalChecks(robot=robot)


def update_collision_spheres(world: World, *, spheres: list[CollisionSphere]) -> None:
    """
    Give the robot body of `world` these collision spheres.
    """
    world.get_body_by_name(name="bot").update_collision_spheres(
        collision_spheres=ShapeCollection(
            shapes=[sphere.to_sphere() for sphere in spheres]
        )
    )


@pytest.fixture()
def sphere_world(
    cylinder_bot_world: World,
    sphere_rule: SubstituteSpheresInExternalChecks,
    upper_sphere: CollisionSphere,
    lower_sphere: CollisionSphere,
) -> World:
    """
    :return: `cylinder_bot_world` with both spheres on the robot body, everything within
        10 m of the robot checked, and `sphere_rule` in force.
    """
    with cylinder_bot_world.modify_world():
        update_collision_spheres(
            cylinder_bot_world, spheres=[upper_sphere, lower_sphere]
        )
        cylinder_bot_world.collision_manager.extend_default_rules(
            rules=[
                AvoidExternalCollisions(
                    robot=sphere_rule.robot, buffer_zone_distance=10
                ),
                sphere_rule,
            ]
        )
    cylinder_bot_world.collision_manager.update_collision_matrix()
    return cylinder_bot_world


def contacts_with(world: World, other_body_name: str) -> list[ClosestPoints]:
    """
    :return: The contacts of the robot with a body outside of it, closest first and with
        the robot as their first body.
    """
    robot_body = world.get_body_by_name(name="bot")
    other_body = world.get_body_by_name(name=other_body_name)
    contacts = [
        contact if contact.body_a == robot_body else contact.reverse()
        for contact in world.collision_manager.compute_collisions().contacts
        if {contact.body_a, contact.body_b} == {robot_body, other_body}
    ]
    return sorted(contacts, key=lambda contact: contact.distance)


def add_obstacle(world: World, *, shape: Shape, x: float) -> Connection6DoF:
    """
    Add a freely movable body of one shape to a world.

    :param x: Where the body is placed along the x-axis.
    :return: The connection that moves the body.
    """
    with world.modify_world():
        connection = Connection6DoF.create_with_dofs(
            world=world,
            parent=world.root,
            child=Body(
                name=PrefixedName(name="obstacle"),
                collision=ShapeCollection(shapes=[shape]),
            ),
        )
        world.add_connection(connection=connection)
    connection.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=x, reference_frame=world.root
    )
    return connection


def place_robot(world: World, *, x: float) -> None:
    """
    Drive the robot to a position along the x-axis.
    """
    connection = world.get_body_by_name(name="bot").parent_connection
    connection.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=x, reference_frame=connection.parent
    )


# %% contacts of spheres


def test_every_sphere_has_a_contact_of_its_own(
    sphere_world: World, upper_sphere: CollisionSphere, lower_sphere: CollisionSphere
):
    """
    The robot has one contact per sphere with a body outside of it, each as far away as
    the surface of that sphere.
    """
    surface_of_environment = 0.75

    distances = [c.distance for c in contacts_with(sphere_world, "environment")]

    assert np.allclose(
        distances,
        [
            surface_of_environment - upper_sphere.radius,
            surface_of_environment - lower_sphere.radius,
        ],
        atol=2e-3,
    )


def test_contacts_of_spheres_lie_on_the_spheres(
    sphere_world: World, upper_sphere: CollisionSphere, lower_sphere: CollisionSphere
):
    """
    The point of a contact on the robot lies on the surface of the sphere it belongs to.
    """
    points = [
        contact.root_P_point_on_body_a[:3]
        for contact in contacts_with(sphere_world, "environment")
    ]

    assert np.allclose(
        points,
        [
            [sphere.x + sphere.radius, sphere.y, sphere.z]
            for sphere in (upper_sphere, lower_sphere)
        ],
        atol=2e-3,
    )


def test_spheres_follow_the_robot(sphere_world: World):
    """
    Driving towards a body outside of the robot shortens the distance of every sphere to
    it by the distance driven.
    """
    driven_distance = 0.2
    before = [c.distance for c in contacts_with(sphere_world, "environment")]

    place_robot(sphere_world, x=driven_distance)

    after = [c.distance for c in contacts_with(sphere_world, "environment")]
    assert np.allclose(np.array(before) - after, driven_distance, atol=2e-3)


# %% obstacles


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(Box(scale=Scale(x=0.2, y=0.2, z=1.0)), id="box"),
        pytest.param(Mesh.box(extents=(0.2, 0.2, 1.0)), id="mesh"),
    ],
)
def test_spheres_are_checked_against_a_moving_obstacle(
    sphere_world: World,
    upper_sphere: CollisionSphere,
    lower_sphere: CollisionSphere,
    shape: Shape,
):
    """
    The distances of the spheres to an obstacle of any shape are those to where it
    currently is.
    """
    half_width = 0.1
    connection = add_obstacle(sphere_world, shape=shape, x=-2)
    sphere_world.collision_manager.update_collision_matrix()

    for obstacle_x in (-2.0, -1.0):
        connection.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=obstacle_x, reference_frame=sphere_world.root
        )

        assert np.allclose(
            [c.distance for c in contacts_with(sphere_world, "obstacle")],
            [
                -obstacle_x - half_width - sphere.radius
                for sphere in (upper_sphere, lower_sphere)
            ],
            atol=3e-3,
        )


# %% changes of the world model


@pytest.mark.parametrize("update_collision_matrix", [True, False])
def test_spheres_are_checked_after_the_world_model_changed(
    sphere_world: World, update_collision_matrix: bool
):
    """
    The contacts of the spheres stay the same when a body is added to the world, whether
    or not the collision matrix is updated for it.
    """
    place_robot(sphere_world, x=0.1)
    before = [c.distance for c in contacts_with(sphere_world, "environment")]

    add_obstacle(sphere_world, shape=Box(scale=Scale(x=0.1, y=0.1, z=0.1)), x=-2)
    if update_collision_matrix:
        sphere_world.collision_manager.update_collision_matrix()

    after = [c.distance for c in contacts_with(sphere_world, "environment")]
    assert len(after) == len(before)
    assert np.allclose(after, before)


def test_rolling_back_the_rule_restores_the_exact_shapes(sphere_world: World):
    """
    Once the rule is rolled back, no sphere stands in for the robot anymore.
    """
    sphere_world.rollback_modification_blocks()
    collision_manager = sphere_world.collision_manager
    collision_manager.update_collision_matrix()

    assert collision_manager.collision_matrix.sphere_substitutions == []


def test_rolling_back_collision_spheres_removes_them(cylinder_bot_world: World):
    """
    Collision spheres given to a body are part of the world's modification history.
    """
    with cylinder_bot_world.modify_world():
        update_collision_spheres(
            cylinder_bot_world, spheres=[CollisionSphere(x=0, y=0, z=0, radius=0.1)]
        )

    cylinder_bot_world.rollback_modification_blocks()

    assert len(cylinder_bot_world.get_body_by_name(name="bot").collision_spheres) == 0


def test_changed_collision_spheres_are_checked(
    sphere_world: World, upper_sphere: CollisionSphere
):
    """
    Replacing the collision spheres of a body changes the contacts to those of the new
    spheres.
    """
    surface_of_environment = 0.75
    wider_sphere = CollisionSphere(
        x=upper_sphere.x,
        y=upper_sphere.y,
        z=upper_sphere.z,
        radius=2 * upper_sphere.radius,
    )

    with sphere_world.modify_world():
        update_collision_spheres(sphere_world, spheres=[wider_sphere])

    assert np.allclose(
        [c.distance for c in contacts_with(sphere_world, "environment")],
        [surface_of_environment - wider_sphere.radius],
        atol=2e-3,
    )


def test_updating_the_collision_matrix_adds_no_bullet_objects(sphere_world: World):
    """
    The Bullet objects of the spheres are used again when the collision matrix is
    updated and the world model stays the same.
    """
    collision_manager = sphere_world.collision_manager
    bullet_world = collision_manager.collision_detector.kineverse_world
    collision_manager.compute_collisions()
    object_count = len(bullet_world.collision_objects)

    collision_manager.update_collision_matrix()
    collision_manager.compute_collisions()

    assert len(bullet_world.collision_objects) == object_count


# %% checks that keep the exact shapes


def test_a_single_pair_of_bodies_is_checked_exactly(sphere_world: World):
    """
    Checking one pair of bodies on its own uses the shapes of both, as the rules of the
    collision manager do not apply to it.
    """
    robot_body = sphere_world.get_body_by_name(name="bot")
    environment = sphere_world.get_body_by_name(name="environment")
    radius_of_robot = robot_body.collision.shapes[0].radius

    contact = sphere_world.collision_manager.collision_detector.check_collision_between_bodies(
        body_a=robot_body, body_b=environment, distance=10
    )

    assert np.isclose(contact.distance, 0.75 - radius_of_robot, atol=2e-3)


def test_the_rule_changes_no_pair_and_no_distance(
    cylinder_bot_world: World, sphere_rule: SubstituteSpheresInExternalChecks
):
    """
    The rule leaves open which pairs of bodies are checked and up to which distance.
    """
    collision_manager = cylinder_bot_world.collision_manager
    collision_manager.add_temporary_rule(
        rule=AvoidExternalCollisions(robot=sphere_rule.robot, buffer_zone_distance=10)
    )
    collision_manager.update_collision_matrix()
    distances_before = {
        check.bodies(): check.distance
        for check in collision_manager.collision_matrix.collision_checks
    }

    collision_manager.add_temporary_rule(rule=sphere_rule)
    collision_manager.update_collision_matrix()

    assert {
        check.bodies(): check.distance
        for check in collision_manager.collision_matrix.collision_checks
    } == distances_before


def test_a_held_body_is_checked_exactly_against_the_robot(pr2_world_copy: World):
    """
    No sphere stands in for a body the PR2 holds, nor for its links when they are
    checked against that body.
    """
    pr2 = pr2_world_copy.get_semantic_annotations_by_type(semantic_annotation_type=PR2)[
        0
    ]
    with pr2_world_copy.modify_world():
        held_body = Body(
            name=PrefixedName(name="held"),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=0.1, y=0.1, z=0.1))]),
        )
        pr2_world_copy.add_connection(
            connection=FixedConnection(
                parent=pr2.right_arm.end_effector.tool_frame, child=held_body
            )
        )
        pr2.substitute_spheres_in_external_checks()
    collision_manager = pr2_world_copy.collision_manager
    collision_manager.update_collision_matrix()
    collision_matrix = collision_manager.collision_matrix
    checks_of_held_body = [
        check
        for check in collision_matrix.collision_checks
        if held_body in check.bodies()
    ]

    assert checks_of_held_body
    assert not any(
        collision_matrix.is_checked_by_spheres(body=body, collision_check=check)
        for check in checks_of_held_body
        for body in check.bodies()
    )


def test_self_collisions_are_checked_exactly(pr2_world_copy: World):
    """
    The contacts of the PR2 with itself are the same with and without its spheres.
    """

    def self_contact_distances() -> dict[frozenset[Body], float]:
        """
        :return: The distance of every contact of the PR2 with itself, by its bodies.
        """
        collision_manager.update_collision_matrix()
        contacts = collision_manager.compute_collisions().contacts
        distances = {
            frozenset({contact.body_a, contact.body_b}): contact.distance
            for contact in contacts
        }
        assert len(distances) == len(contacts)
        return distances

    pr2 = pr2_world_copy.get_semantic_annotations_by_type(semantic_annotation_type=PR2)[
        0
    ]
    collision_manager = pr2_world_copy.collision_manager
    collision_manager.add_temporary_rule(
        rule=AvoidSelfCollisions(robot=pr2, buffer_zone_distance=0.2)
    )
    exact_distances = self_contact_distances()
    with pr2_world_copy.modify_world():
        pr2.substitute_spheres_in_external_checks()

    assert exact_distances
    assert self_contact_distances() == pytest.approx(exact_distances)


# %% copies of the rule


def test_the_rule_equals_its_json_copy(
    cylinder_bot_world: World, sphere_rule: SubstituteSpheresInExternalChecks
):
    sphere_rule.update(world=cylinder_bot_world)
    tracker = WorldEntityWithIDKwargsTracker.from_world(world=cylinder_bot_world)

    copied_rule = from_json(to_json(sphere_rule), **tracker.create_kwargs())

    assert copied_rule == sphere_rule


def test_a_copied_world_checks_the_same_spheres(sphere_world: World):
    """
    A copied world has the same contacts between spheres and other bodies.
    """
    copied_world = deepcopy(sphere_world)
    copied_world.collision_manager.update_collision_matrix()

    assert np.allclose(
        [c.distance for c in contacts_with(copied_world, "environment")],
        [c.distance for c in contacts_with(sphere_world, "environment")],
    )


# %% spheres saved with a robot


@pytest.fixture()
def pr2_srdf_copy(tmp_path: Path) -> Path:
    """
    :return: A copy of the SRDF file of the PR2.
    """
    return Path(shutil.copy(PR2.srdf_file, tmp_path))


def test_saving_spheres_replaces_those_of_the_srdf_file(
    pr2_srdf_copy: Path, upper_sphere: CollisionSphere, lower_sphere: CollisionSphere
):
    spheres = RobotCollisionSpheres(
        spheres_of_links={"bot": [upper_sphere, lower_sphere]}
    )
    assert RobotCollisionSpheres.from_srdf(path=pr2_srdf_copy) != spheres

    spheres.save_to_srdf(path=pr2_srdf_copy)

    assert RobotCollisionSpheres.from_srdf(path=pr2_srdf_copy) == spheres


def test_saving_spheres_keeps_the_self_collision_matrix(
    pr2_world_copy: World, pr2_srdf_copy: Path, upper_sphere: CollisionSphere
):
    matrix = SelfCollisionMatrixRule.from_collision_srdf(
        file_path=str(pr2_srdf_copy), world=pr2_world_copy
    )

    RobotCollisionSpheres(spheres_of_links={"bot": [upper_sphere]}).save_to_srdf(
        path=pr2_srdf_copy
    )

    saved_matrix = SelfCollisionMatrixRule.from_collision_srdf(
        file_path=str(pr2_srdf_copy), world=pr2_world_copy
    )
    assert (
        saved_matrix.allowed_collision_pairs,
        saved_matrix.allowed_collision_bodies,
    ) == (matrix.allowed_collision_pairs, matrix.allowed_collision_bodies)


def test_a_robot_without_saved_spheres_cannot_substitute_them(
    cylinder_bot_world: World,
):
    robot = cylinder_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=MinimalRobot
    )[0]

    with (
        pytest.raises(MissingCollisionSpheresError),
        cylinder_bot_world.modify_world(),
    ):
        robot.substitute_spheres_in_external_checks()


def test_the_pr2_links_have_the_spheres_of_its_srdf_file(pr2_world_copy: World):
    """
    Every link of the PR2 has the centers and radii of the spheres its SRDF file saves
    for it.
    """
    pr2 = pr2_world_copy.get_semantic_annotations_by_type(semantic_annotation_type=PR2)[
        0
    ]
    saved_spheres = RobotCollisionSpheres.from_srdf(path=pr2.srdf_file)

    for link_name, spheres in saved_spheres.spheres_of_links.items():
        collision_spheres = pr2_world_copy.get_body_by_name(
            name=link_name
        ).collision_spheres
        assert np.allclose(
            [
                [*sphere.origin.to_np()[:3, 3], sphere.radius]
                for sphere in collision_spheres
            ],
            [[sphere.x, sphere.y, sphere.z, sphere.radius] for sphere in spheres],
        )


def test_every_link_with_saved_spheres_is_checked_against_obstacles(
    pr2_world_copy: World,
):
    """
    The spheres of the PR2 only stand in for links its collision rules check, so none of
    them is saved in vain.
    """
    pr2 = pr2_world_copy.get_semantic_annotations_by_type(semantic_annotation_type=PR2)[
        0
    ]
    add_obstacle(pr2_world_copy, shape=Box(scale=Scale(x=0.1, y=0.1, z=0.1)), x=2)
    obstacle = pr2_world_copy.get_body_by_name(name="obstacle")
    collision_manager = pr2_world_copy.collision_manager
    collision_manager.update_collision_matrix()
    bodies_checked_against_obstacle = {
        body
        for check in collision_manager.collision_matrix.collision_checks
        if obstacle in check.bodies()
        for body in check.bodies()
    }
    saved_spheres = RobotCollisionSpheres.from_srdf(path=pr2.srdf_file)

    assert {
        pr2_world_copy.get_body_by_name(name=link_name)
        for link_name in saved_spheres.spheres_of_links
    } <= bodies_checked_against_obstacle


def test_the_front_casters_keep_obstacles_as_far_away_as_the_base(
    pr2_world_copy: World,
):
    """
    The front casters reach as far forward as the base, so they keep obstacles out of
    the same buffer zone, but stop the motion only on contact: on a solid floor they are
    closer to it than the base's stop distance.
    """
    add_obstacle(pr2_world_copy, shape=Box(scale=Scale(x=0.1, y=0.1, z=0.1)), x=2)
    obstacle = pr2_world_copy.get_body_by_name(name="obstacle")
    base = pr2_world_copy.get_body_by_name(name="base_link")
    collision_manager = pr2_world_copy.collision_manager
    collision_manager.update_collision_matrix()

    for caster_name in ["fl_caster_rotation_link", "fr_caster_rotation_link"]:
        caster = pr2_world_copy.get_body_by_name(name=caster_name)
        assert collision_manager.get_buffer_zone_distance(
            body_a=caster, body_b=obstacle
        ) == collision_manager.get_buffer_zone_distance(body_a=base, body_b=obstacle)
        assert (
            collision_manager.get_violated_distance(body_a=caster, body_b=obstacle)
            == 0.0
        )


def test_substituting_spheres_raises_the_number_of_avoided_collisions(
    pr2_world_copy: World,
):
    """
    Every link with spheres avoids as many collisions as it was told to.
    """
    max_avoided_collisions = 6
    pr2 = pr2_world_copy.get_semantic_annotations_by_type(semantic_annotation_type=PR2)[
        0
    ]
    with pr2_world_copy.modify_world():
        pr2.substitute_spheres_in_external_checks(
            max_avoided_collisions=max_avoided_collisions
        )
    saved_spheres = RobotCollisionSpheres.from_srdf(path=pr2.srdf_file)

    assert {
        pr2_world_copy.collision_manager.get_max_avoided_bodies(
            body=pr2_world_copy.get_body_by_name(name=link_name)
        )
        for link_name in saved_spheres.spheres_of_links
    } == {max_avoided_collisions}
