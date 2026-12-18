"""
Collision spheres of bodies, which collision checking uses in place of their exact
shapes.
"""

from __future__ import annotations

import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from lxml import etree
from typing_extensions import Iterable

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.collision_checking.collision_detector import ClosestPoints
from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowNeverInCollision,
    AvoidExternalCollisions,
    SelfCollisionMatrixRule,
)
from semantic_digital_twin.adapters.srdf import (
    CollisionSRDF,
    SRDFAttribute,
    SRDFElement,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import WorldEntityNotFoundError
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.exceptions import (
    CollisionShapeIsNotASphereError,
)
from semantic_digital_twin.world_description.geometry import (
    Box,
    Mesh,
    Scale,
    Shape,
    Sphere,
)
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% a robot of one body, approximated by two spheres


def sphere_at(*, z: float, radius: float) -> Sphere:
    """
    :return: A sphere centered on the z-axis of the frame of its body.
    """
    return Sphere(
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=z),
        radius=radius,
    )


@pytest.fixture()
def upper_sphere() -> Sphere:
    """
    :return: The sphere standing in for the upper half of the robot.
    """
    return sphere_at(z=0.15, radius=0.1)


@pytest.fixture()
def lower_sphere() -> Sphere:
    """
    :return: The sphere standing in for the lower half of the robot, smaller than
        :func:`upper_sphere`.
    """
    return sphere_at(z=-0.15, radius=0.05)


def center_and_radius(spheres: Iterable[Sphere]) -> list[list[float]]:
    """
    :return: The x, y and z-coordinate of the center and the radius of each sphere, in
        the frame of its body.
    """
    return [[*sphere.origin.to_np()[:3, 3], sphere.radius] for sphere in spheres]


def update_collision_spheres(world: World, *, spheres: list[Sphere]) -> None:
    """
    Give the robot body of `world` these collision spheres.
    """
    world.get_body_by_name(name="bot").update_collision_spheres(
        collision_spheres=ShapeCollection(shapes=spheres)
    )


def check_everything_within_ten_meters(world: World) -> None:
    """
    Check every body within 10 m of the robot of `world`.
    """
    robot = world.get_semantic_annotations_by_type(
        semantic_annotation_type=MinimalRobot
    )[0]
    with world.modify_world():
        world.collision_manager.add_default_rule(
            rule=AvoidExternalCollisions(robot=robot, buffer_zone_distance=10)
        )
    world.collision_manager.update_collision_matrix()


@pytest.fixture()
def sphere_world(
    cylinder_bot_world: World,
    upper_sphere: Sphere,
    lower_sphere: Sphere,
) -> World:
    """
    :return: `cylinder_bot_world` with everything within 10 m of the robot checked, and
        then both spheres given to the robot body.
    """
    check_everything_within_ten_meters(cylinder_bot_world)
    with cylinder_bot_world.modify_world():
        update_collision_spheres(
            cylinder_bot_world, spheres=[upper_sphere, lower_sphere]
        )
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
    sphere_world: World, upper_sphere: Sphere, lower_sphere: Sphere
):
    """
    The robot has one contact per sphere with a body outside of it, each as far away as
    the surface of that sphere.
    """
    surface_of_environment = 0.75

    distances = [
        contact.distance for contact in contacts_with(sphere_world, "environment")
    ]

    assert np.allclose(
        distances,
        [
            surface_of_environment - upper_sphere.radius,
            surface_of_environment - lower_sphere.radius,
        ],
        atol=2e-3,
    )


def test_contacts_of_spheres_lie_on_the_spheres(
    sphere_world: World, upper_sphere: Sphere, lower_sphere: Sphere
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
            [x + radius, y, z]
            for x, y, z, radius in center_and_radius([upper_sphere, lower_sphere])
        ],
        atol=2e-3,
    )


def test_spheres_follow_the_robot(sphere_world: World):
    """
    Driving towards a body outside of the robot shortens the distance of every sphere to
    it by the distance driven.
    """
    driven_distance = 0.2
    before = [
        contact.distance for contact in contacts_with(sphere_world, "environment")
    ]

    place_robot(sphere_world, x=driven_distance)

    after = [contact.distance for contact in contacts_with(sphere_world, "environment")]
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
    upper_sphere: Sphere,
    lower_sphere: Sphere,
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
            [contact.distance for contact in contacts_with(sphere_world, "obstacle")],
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
    before = [
        contact.distance for contact in contacts_with(sphere_world, "environment")
    ]

    add_obstacle(sphere_world, shape=Box(scale=Scale(x=0.1, y=0.1, z=0.1)), x=-2)
    if update_collision_matrix:
        sphere_world.collision_manager.update_collision_matrix()

    after = [contact.distance for contact in contacts_with(sphere_world, "environment")]
    assert len(after) == len(before)
    assert np.allclose(after, before)


def test_a_collision_sphere_that_is_not_a_sphere_is_refused(sphere_world: World):
    """
    A body cannot be given a box as a collision sphere.
    """
    with pytest.raises(CollisionShapeIsNotASphereError):
        with sphere_world.modify_world():
            sphere_world.get_body_by_name(name="bot").update_collision_spheres(
                collision_spheres=ShapeCollection(
                    shapes=[Box(scale=Scale(x=0.1, y=0.1, z=0.1))]
                )
            )


def test_rolling_back_the_spheres_restores_the_exact_shape(sphere_world: World):
    """
    Once the spheres are rolled back, the robot has one contact again, that of its exact
    shape.
    """
    radius_of_robot = sphere_world.get_body_by_name(name="bot").collision[0].radius

    sphere_world.rollback_modification_blocks()

    assert np.allclose(
        [contact.distance for contact in contacts_with(sphere_world, "environment")],
        [0.75 - radius_of_robot],
        atol=2e-3,
    )


def test_rolling_back_collision_spheres_removes_them(cylinder_bot_world: World):
    """
    Collision spheres given to a body are part of the world's modification history.
    """
    with cylinder_bot_world.modify_world():
        update_collision_spheres(
            cylinder_bot_world, spheres=[sphere_at(z=0.0, radius=0.1)]
        )

    cylinder_bot_world.rollback_modification_blocks()

    assert len(cylinder_bot_world.get_body_by_name(name="bot").collision_spheres) == 0


def test_changed_collision_spheres_are_checked(
    sphere_world: World, upper_sphere: Sphere
):
    """
    Replacing the collision spheres of a body changes the contacts to those of the new
    spheres.
    """
    surface_of_environment = 0.75
    [[x, y, z, radius]] = center_and_radius([upper_sphere])
    wider_sphere = Sphere(
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=x, y=y, z=z),
        radius=2 * radius,
    )

    with sphere_world.modify_world():
        update_collision_spheres(sphere_world, spheres=[wider_sphere])

    assert np.allclose(
        [contact.distance for contact in contacts_with(sphere_world, "environment")],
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


# %% every check of a body with spheres


@pytest.mark.parametrize("closest_first", [True, False])
def test_a_single_pair_of_bodies_is_checked_by_spheres(
    cylinder_bot_world: World,
    upper_sphere: Sphere,
    lower_sphere: Sphere,
    closest_first: bool,
):
    """
    Checking one pair of bodies on its own also uses the spheres, giving the closest of
    their contacts wherever it is among the spheres.
    """
    spheres = [upper_sphere, lower_sphere]
    with cylinder_bot_world.modify_world():
        update_collision_spheres(
            cylinder_bot_world, spheres=spheres if closest_first else spheres[::-1]
        )

    contact = cylinder_bot_world.collision_manager.collision_detector.check_collision_between_bodies(
        body_a=cylinder_bot_world.get_body_by_name(name="bot"),
        body_b=cylinder_bot_world.get_body_by_name(name="environment"),
        distance=10,
    )

    assert np.isclose(contact.distance, 0.75 - upper_sphere.radius, atol=2e-3)


def test_spheres_change_no_pair_and_no_distance(
    cylinder_bot_world: World, upper_sphere: Sphere
):
    """
    Giving a body spheres leaves open which pairs of bodies are checked and up to which
    distance.
    """
    collision_manager = cylinder_bot_world.collision_manager
    check_everything_within_ten_meters(cylinder_bot_world)
    distances_before = {
        check.bodies(): check.distance
        for check in collision_manager.collision_matrix.collision_checks
    }

    with cylinder_bot_world.modify_world():
        update_collision_spheres(cylinder_bot_world, spheres=[upper_sphere])
    collision_manager.update_collision_matrix()

    assert {
        check.bodies(): check.distance
        for check in collision_manager.collision_matrix.collision_checks
    } == distances_before


def test_the_pr2_starts_outside_its_self_collision_buffer_zones(
    pr2_world_copy: World,
):
    """
    In its default pose, no two links of the PR2 are closer to each other than its rules
    allow, although its links are checked against each other by their spheres.
    """
    collision_manager = pr2_world_copy.collision_manager
    collision_manager.update_collision_matrix()
    pr2_bodies = set(
        pr2_world_copy.get_semantic_annotations_by_type(semantic_annotation_type=PR2)[
            0
        ].bodies_with_collision
    )

    assert [
        (contact.body_a.name.name, contact.body_b.name.name)
        for contact in collision_manager.compute_collisions().contacts
        if {contact.body_a, contact.body_b} <= pr2_bodies
        and contact.distance
        < collision_manager.get_buffer_zone_distance(
            body_a=contact.body_a, body_b=contact.body_b
        )
    ] == []


# %% copies of the world


def test_a_copied_world_checks_the_same_spheres(sphere_world: World):
    """
    A copied world has the same contacts between spheres and other bodies.
    """
    copied_world = deepcopy(sphere_world)
    copied_world.collision_manager.update_collision_matrix()

    assert np.allclose(
        [contact.distance for contact in contacts_with(copied_world, "environment")],
        [contact.distance for contact in contacts_with(sphere_world, "environment")],
    )


# %% rules that sample contacts


@pytest.mark.parametrize("obstacle_z", [0.025, -0.025])
def test_a_pair_is_not_allowed_if_only_one_of_its_spheres_collides(
    sphere_world: World, obstacle_z: float
):
    """
    The obstacle between the two spheres is deep inside one of them and just outside the
    other, so the pair collides, whichever of its two contacts comes first.
    """
    with sphere_world.modify_world():
        update_collision_spheres(
            sphere_world,
            spheres=[sphere_at(z=0.15, radius=0.1), sphere_at(z=-0.15, radius=0.1)],
        )
    obstacle = Box(
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=obstacle_z),
        scale=Scale(x=0.1, y=0.1, z=0.13),
    )
    add_obstacle(sphere_world, shape=obstacle, x=0)
    robot = sphere_world.get_semantic_annotations_by_type(
        semantic_annotation_type=MinimalRobot
    )[0]
    check = CollisionCheck.create_and_validate(
        body_a=sphere_world.get_body_by_name(name="bot"),
        body_b=sphere_world.get_body_by_name(name="obstacle"),
    )
    rule = AllowNeverInCollision(
        robot=robot, collision_checks={check}, number_of_tries=100
    )
    sphere_world.collision_manager.update_collision_matrix()
    deepest, shallowest = contacts_with(sphere_world, "obstacle")
    assert deepest.distance < rule.distance_threshold_min < 0 < shallowest.distance
    # without it, the rule does not move the robot away from the obstacle
    with sphere_world.modify_world():
        sphere_world.set_dofs_has_hardware_interface(
            dofs=sphere_world.degrees_of_freedom, value=False
        )

    rule.update(world=sphere_world)

    assert rule.allowed_collision_pairs == set()


# %% spheres saved with a robot


@pytest.fixture()
def pr2_srdf_copy(tmp_path: Path) -> Path:
    """
    :return: A copy of the SRDF file of the PR2.
    """
    return Path(shutil.copy(PR2.collision_srdf_file, tmp_path))


def spheres_in_srdf_file(path: Path) -> dict[str, list[list[float]]]:
    """
    :return: The center and the radius of each sphere an SRDF file saves, as
        :func:`center_and_radius` gives them, by the name of its link.
    """
    return {
        link.attrib[SRDFAttribute.LINK]: [
            [
                *map(float, sphere.attrib[SRDFAttribute.CENTER].split()),
                float(sphere.attrib[SRDFAttribute.RADIUS]),
            ]
            for sphere in link.iterfind(SRDFElement.SPHERE)
        ]
        for link in etree.parse(path)
        .getroot()
        .iterfind(SRDFElement.LINK_SPHERE_APPROXIMATION)
    }


def test_saving_spheres_replaces_those_of_the_srdf_file(
    sphere_world: World,
    pr2_srdf_copy: Path,
    upper_sphere: Sphere,
    lower_sphere: Sphere,
):
    """
    The file holds the spheres of the bodies saved, and no others.
    """
    CollisionSRDF(srdf_file=pr2_srdf_copy).save_collision_spheres(
        bodies=sphere_world.bodies
    )

    assert spheres_in_srdf_file(pr2_srdf_copy) == {
        "bot": center_and_radius([upper_sphere, lower_sphere])
    }


def test_saved_spheres_are_loaded_again(
    sphere_world: World,
    pr2_srdf_copy: Path,
    upper_sphere: Sphere,
    lower_sphere: Sphere,
):
    """
    A body given the spheres saved from it gets their centers and radii back.
    """
    bot = sphere_world.get_body_by_name(name="bot")
    collision_srdf = CollisionSRDF(srdf_file=pr2_srdf_copy)
    collision_srdf.save_collision_spheres(bodies=[bot])
    with sphere_world.modify_world():
        bot.update_collision_spheres(collision_spheres=ShapeCollection())

    with sphere_world.modify_world():
        collision_srdf.load_collision_spheres(bodies=[bot])

    assert center_and_radius(bot.collision_spheres) == center_and_radius(
        [upper_sphere, lower_sphere]
    )


def test_loading_removes_spheres_the_file_does_not_save(
    sphere_world: World, pr2_srdf_copy: Path
):
    """
    A body has no spheres left from before once a file without any for it is loaded.
    """
    bot = sphere_world.get_body_by_name(name="bot")
    collision_srdf = CollisionSRDF(srdf_file=pr2_srdf_copy)
    collision_srdf.save_collision_spheres(bodies=[])

    with sphere_world.modify_world():
        collision_srdf.load_collision_spheres(bodies=[bot])

    assert center_and_radius(bot.collision_spheres) == []


def test_loading_spheres_of_a_link_without_a_body_fails(sphere_world: World):
    """
    Spheres saved for a link that none of the bodies is named after are not dropped.
    """
    with pytest.raises(WorldEntityNotFoundError):
        with sphere_world.modify_world():
            CollisionSRDF(srdf_file=PR2.collision_srdf_file).load_collision_spheres(
                bodies=sphere_world.bodies
            )


def test_saving_spheres_keeps_the_self_collision_matrix(
    sphere_world: World, pr2_world_copy: World, pr2_srdf_copy: Path
):
    """
    Replacing the spheres in the file leaves the matrix it holds as it was.
    """
    collision_srdf = CollisionSRDF(srdf_file=pr2_srdf_copy)
    matrix = collision_srdf.load_self_collision_matrix(world=pr2_world_copy)

    collision_srdf.save_collision_spheres(bodies=sphere_world.bodies)

    assert collision_srdf.load_self_collision_matrix(world=pr2_world_copy) == matrix


def test_saving_the_self_collision_matrix_keeps_the_spheres(pr2_srdf_copy: Path):
    """
    Replacing the matrix in the file leaves the spheres it holds as they were.
    """
    CollisionSRDF(srdf_file=pr2_srdf_copy).save_self_collision_matrix(
        rule=SelfCollisionMatrixRule(), reasons={}, robot_name="pr2"
    )

    assert spheres_in_srdf_file(pr2_srdf_copy) == spheres_in_srdf_file(
        PR2.collision_srdf_file
    )


def test_saving_the_self_collision_matrix_replaces_that_of_the_srdf_file(
    pr2_world_copy: World, pr2_srdf_copy: Path
):
    """
    The file holds the matrix saved last, and nothing of the one before.
    """
    collision_srdf = CollisionSRDF(srdf_file=pr2_srdf_copy)
    matrix = SelfCollisionMatrixRule(
        allowed_collision_bodies={pr2_world_copy.get_body_by_name(name="base_link")}
    )

    collision_srdf.save_self_collision_matrix(
        rule=matrix, reasons={}, robot_name="pr2"
    )

    assert collision_srdf.load_self_collision_matrix(world=pr2_world_copy) == matrix


def test_a_self_collision_matrix_saved_to_a_new_file_is_loaded_again(
    pr2_world_copy: World, tmp_path: Path
):
    """
    Saving creates the file, which then holds the whole matrix.
    """
    pr2_srdf = CollisionSRDF(srdf_file=PR2.collision_srdf_file)
    matrix = pr2_srdf.load_self_collision_matrix(world=pr2_world_copy)
    collision_srdf = CollisionSRDF(srdf_file=tmp_path / "new.srdf")

    collision_srdf.save_self_collision_matrix(
        rule=matrix,
        reasons=pr2_srdf.load_disabled_pair_reasons(world=pr2_world_copy),
        robot_name="pr2",
    )

    assert collision_srdf.load_self_collision_matrix(world=pr2_world_copy) == matrix


def test_a_self_collision_matrix_is_saved_to_an_empty_file(
    pr2_world_copy: World, tmp_path: Path
) -> None:
    """
    A file without any content is filled like one that does not exist yet.
    """
    matrix = SelfCollisionMatrixRule(
        allowed_collision_bodies={pr2_world_copy.get_body_by_name(name="base_link")}
    )
    empty_file = tmp_path / "empty.srdf"
    empty_file.touch()
    collision_srdf = CollisionSRDF(srdf_file=empty_file)

    collision_srdf.save_self_collision_matrix(
        rule=matrix, reasons={}, robot_name="pr2"
    )

    assert collision_srdf.load_self_collision_matrix(world=pr2_world_copy) == matrix


def test_the_pr2_links_have_the_spheres_of_its_srdf_file(pr2_world_copy: World):
    """
    Exactly the links of the PR2 its SRDF file saves spheres for have spheres, with the
    centers and radii saved for them.
    """
    assert {
        body.name.name: center_and_radius(body.collision_spheres)
        for body in pr2_world_copy.bodies
        if body.collision_spheres
    } == spheres_in_srdf_file(PR2.collision_srdf_file)


def test_every_link_with_spheres_is_checked_against_obstacles(
    pr2_world_copy: World,
):
    """
    The spheres of the PR2 only stand in for links its collision rules check, so none of
    them is saved in vain.
    """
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

    assert {
        body for body in pr2_world_copy.bodies if body.collision_spheres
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


def test_every_pr2_link_with_spheres_avoids_several_collisions(pr2_world_copy: World):
    """
    The last of the PR2's rules on how many collisions a link avoids covers exactly its
    links with spheres, so each of them avoids more than one collision at once.
    """
    collision_manager = pr2_world_copy.collision_manager
    links_rule = collision_manager.max_avoided_bodies_rules[-1]
    links_with_spheres = {
        body for body in pr2_world_copy.bodies_with_collision if body.collision_spheres
    }

    assert links_rule.bodies == links_with_spheres
    assert {
        collision_manager.get_max_avoided_bodies(body=body)
        for body in links_with_spheres
    } == {links_rule.value}
    assert links_rule.value > 1
