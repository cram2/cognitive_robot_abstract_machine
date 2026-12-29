"""
Tests of spawning bodies, regions and connections into a world from their
specifications.
"""

import copy
from dataclasses import dataclass
import inspect
import os
from uuid import uuid4
from pathlib import Path

import numpy as np
import pytest
from typing_extensions import Self

from krrood.patterns.classproperty import classproperty
from krrood.utils import recursive_subclasses
from semantic_digital_twin.specifications.base import SpawnSpecification
from semantic_digital_twin.specifications.connections import (
    ActiveConnection1DOFSpecification,
    ConnectionSpecification,
    FixedConnectionSpecification,
    Connection6DoFSpecification,
    ScrewAxisConnectionSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
    RegionSpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.exceptions import (
    VisualCollisionBackupDisabledError,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.predefined_maps.apartment_environment import (
    ApartmentEnvironment,
)
from semantic_digital_twin.predefined_maps.kitchen_environment import (
    KitchenEnvironment,
)
from semantic_digital_twin.world_source import WorldSource
from krrood.ormatic.data_access_objects.helper import to_data_access_object

from .test_adapters.test_mjcf import VISUAL_ONLY_GEOM_SCENE
from .test_adapters.test_urdf import VISUAL_ONLY_LINK_URDF

from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import (
    HandleWiderThanLong,
    InvalidPlaneDimensions,
    MergedRobotAnnotationNotFound,
    ParsingError,
    PartWholeCardinalityError,
    PartWholeFieldInAnnotationKwargs,
    UnknownSemanticRelationshipField,
    UselessConceptError,
)
from semantic_digital_twin.robots.exceptions import (
    RobotDescriptionMissingError,
    StartPoseWithoutMobileBaseError,
)
from semantic_digital_twin.robots.pr2 import PR2, PR2MobileBase
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobotPart,
    MobileBase,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cabinet,
    Milk,
    Handle,
    Door,
    Floor,
    Wall,
    Aperture,
    Drawer,
    Table,
    DoorWithType,
    Elevator,
    EntryWay,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Vector3Dimensional,
    ScrewAxis,
)
from semantic_digital_twin.semantic_annotations.mixins import (
    HasRootBody,
    HasRootRegion,
)
from semantic_digital_twin.semantic_annotations.part_whole.furniture_parts import (
    HasApertures,
)
from semantic_digital_twin.semantic_annotations.part_whole.relationship_marker import (
    IsPartWholeRelationship,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    ScrewAxisConnection,
    Connection6DoF,
    OmniDrive,
)
from semantic_digital_twin.world_description.connection_properties import JointDynamics
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import (
    Scale,
    Box,
)
from krrood_image.color import Color
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    Body,
    Connection,
    Region,
)

RESOURCES = Path(__file__).resolve().parents[2] / "semantic_digital_twin" / "resources"


# %% spawning entities, connections and annotations


def _fresh_world() -> World:
    """
    A world holding nothing but its root body.
    """
    return World.create_with_root_body(root_body_name="root")


@pytest.fixture
def empty_world() -> World:
    return _fresh_world()


def test_body_specification_spawns_fixed(empty_world):
    body = BodySpecification.box(name="box", scale=Scale(x=1, y=1, z=1)).spawn(
        world=empty_world
    )
    assert isinstance(body, Body)
    assert body in empty_world.bodies
    assert isinstance(body.parent_connection, FixedConnection)
    assert body.parent_connection.parent is empty_world.root


def test_region_specification_spawns(empty_world):
    region = RegionSpecification.box(name="region", scale=Scale(x=1, y=1, z=1)).spawn(
        world=empty_world
    )
    assert isinstance(region, Region)
    assert isinstance(region.parent_connection, FixedConnection)


def test_connection_specification_defaults_to_none():
    spec = BodySpecification.box(name="box", scale=Scale(x=1, y=1, z=1))
    assert spec.connection_specification is None


def test_region_specification_uses_connection_specification(empty_world):
    # The connection now lives on the entity spec, so regions get non-fixed connections too.
    spec = RegionSpecification.box(
        name="sliding_region",
        scale=Scale(x=1, y=1, z=1),
        connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
        ),
    )
    region = spec.spawn(world=empty_world)
    assert region.parent_connection.behaves_like_a_prismatic_connection


def test_body_and_connection_pose_and_name_override(empty_world):
    spec = BodySpecification.box(name="box", scale=Scale(x=1, y=1, z=1))
    spec.parent_T_self = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1, y=2, z=3
    )
    body = spec.spawn(world=empty_world, name="renamed")
    assert body.name == PrefixedName(name="renamed")
    root_T_body = empty_world.compute_forward_kinematics(
        root=empty_world.root, tip=body
    )
    np.testing.assert_allclose(root_T_body.position.to_np()[:3], [1, 2, 3])


def test_body_and_connection_spawn_arg_overrides_stored_pose(empty_world):
    spec = BodySpecification.box(name="box", scale=Scale(x=1, y=1, z=1))
    spec.parent_T_self = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1)
    body = spec.spawn(
        world=empty_world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=5),
    )
    root_T_body = empty_world.compute_forward_kinematics(
        root=empty_world.root, tip=body
    )
    np.testing.assert_allclose(root_T_body.position.to_np()[0], 5)


def test_body_and_connection_active(empty_world):
    spec = BodySpecification.box(
        name="drawer",
        scale=Scale(x=1, y=1, z=1),
        connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
        ),
    )
    body = spec.spawn(world=empty_world)
    assert body.parent_connection.behaves_like_a_prismatic_connection


def test_child_specification_recursion(empty_world):
    parent_spec = BodySpecification.box(name="parent", scale=Scale(x=1, y=1, z=1))
    parent_spec.child_specifications.append(
        BodySpecification.box(name="child", scale=Scale(x=1, y=1, z=1))
    )
    parent_body = parent_spec.spawn(world=empty_world)
    child = empty_world.get_body_by_name(name="child")
    assert child.parent_connection.parent is parent_body


def test_fixed_annotation_spawns(empty_world):
    spec = Milk.get_annotation_specification(
        name="milk",
        root_specification=BodySpecification.box(
            name="milk", scale=Scale(x=0.1, y=0.1, z=0.2)
        ),
    )
    annotation = spec.spawn(world=empty_world)
    assert isinstance(annotation, Milk)
    assert annotation in empty_world.semantic_annotations
    assert isinstance(annotation.root.parent_connection, FixedConnection)


def test_active_annotation_spawns(empty_world):
    spec = Drawer.get_annotation_specification(
        name="drawer",
        root_specification=BodySpecification.box(
            name="drawer", scale=Scale(x=0.4, y=0.5, z=0.6)
        ),
        parent_connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional.X()
            ),
        ),
    )
    annotation = spec.spawn(world=empty_world)
    assert isinstance(annotation, Drawer)
    assert annotation.movable_joint.behaves_like_a_prismatic_connection


def test_annotation_root_connection_specification_overrides_type(empty_world):
    # Milk fixes its root connection to fixed by type, but a connection set on the root
    # specification wins.
    spec = Milk.get_annotation_specification(
        name="milk",
        root_specification=BodySpecification.box(
            name="milk",
            scale=Scale(x=0.1, y=0.1, z=0.2),
            connection_specification=Connection6DoFSpecification(),
        ),
    )
    annotation = spec.spawn(world=empty_world)
    assert isinstance(annotation.root.parent_connection, Connection6DoF)


def test_screw_axis_connection_specification_requires_screw_axis():
    # A single-DoF connection without a screw axis is meaningless, so it cannot be built.
    with pytest.raises(TypeError):
        ScrewAxisConnectionSpecification()


def test_nested_annotation_on_non_part_whole_field_raises():
    # Milk has no part-whole field, so a nested annotation spec cannot be mounted onto it.
    # Part bindings are validated at construction.
    """
    A nested part specification for a field that is not a part-whole relationship field
    raises.
    """
    with pytest.raises(UnknownSemanticRelationshipField):
        Milk.get_annotation_specification(
            name="milk",
            root_specification=BodySpecification.box(
                name="milk", scale=Scale(x=0.1, y=0.1, z=0.2)
            ),
            part_specifications={
                "handle": Handle.get_annotation_specification(
                    name="handle",
                    root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                        scale=Scale(x=0.1, y=0.05, z=0.05)
                    ),
                )
            },
        )


# %% world specifications


def test_world_specification_robotless():
    world = WorldSpecification(
        world_source=None,
        objects=[BodySpecification.box(name="obj", scale=Scale(x=1, y=1, z=1))],
    ).create_world()
    assert not world.is_empty()
    assert world.get_body_by_name(name="obj") is not None


def test_create_world_is_repeatable():
    spec = WorldSpecification(
        world_source=None,
        objects=[BodySpecification.box(name="obj", scale=Scale(x=1, y=1, z=1))],
    )
    first = spec.create_world()
    second = spec.create_world()

    assert first is not second
    assert len(first.bodies) == 2
    assert len(second.bodies) == 2


def test_world_specification_from_urdf_environment():
    """
    A world specification from a URDF creates a non-empty world.
    """
    world = WorldSpecification.from_urdf(
        file_path="package://iai_objects/urdf/table.urdf"
    ).create_world()
    assert not world.is_empty()
    assert world.root is not None


def test_materialized_environments_share_no_entity_ids():
    """
    Two worlds created from one specification share no entity IDs.
    """
    specification = WorldSpecification.from_urdf(
        file_path="package://iai_objects/urdf/table.urdf"
    )
    first = specification.create_world()
    second = specification.create_world()

    first_ids = {body.id for body in first.bodies}
    second_ids = {body.id for body in second.bodies}
    assert len(first_ids) == len(first.bodies)
    assert first_ids.isdisjoint(second_ids)


def test_world_specification_builds_on_a_map_written_in_code():
    specification = WorldSpecification(
        world_source=KitchenEnvironment(),
        objects=[BodySpecification.box(name="obj", scale=Scale(x=1, y=1, z=1))],
    )
    world = specification.create_world()

    assert len(world.bodies) == len(KitchenEnvironment().create_world().bodies) + 1
    assert (
        world.get_body_by_name(name="obj").parent_kinematic_structure_entity
        == world.root
    )


def test_world_specification_builds_on_another_world_specification():
    inner = WorldSpecification(
        objects=[BodySpecification.box(name="inner_obj", scale=Scale(x=1, y=1, z=1))]
    )
    world = WorldSpecification(
        world_source=inner,
        objects=[BodySpecification.box(name="outer_obj", scale=Scale(x=1, y=1, z=1))],
    ).create_world()

    assert {body.name.name for body in world.bodies} == {
        world.root.name.name,
        "inner_obj",
        "outer_obj",
    }


@pytest.mark.parametrize(
    "world_source",
    [KitchenEnvironment(), ApartmentEnvironment()],
    ids=["kitchen", "apartment"],
)
def test_predefined_maps_share_no_entity_ids(world_source: WorldSource):
    first = world_source.create_world()
    second = world_source.create_world()

    first_ids = {body.id for body in first.bodies}
    assert len(first_ids) == len(first.bodies)
    assert first_ids.isdisjoint(body.id for body in second.bodies)


def test_world_specification_from_mjcf_environment():
    pytest.importorskip("mujoco")
    world = WorldSpecification.from_mjcf(
        file_path=os.path.join(RESOURCES, "mjcf", "table.xml")
    ).create_world()
    assert not world.is_empty()
    assert world.root is not None


def test_world_specification_from_mjcf_keeps_visual_only_geoms_out_of_collision():
    pytest.importorskip("mujoco")
    world = WorldSpecification.from_mjcf(
        file_path=VISUAL_ONLY_GEOM_SCENE
    ).create_world()

    shelf = world.get_body_by_name(name="shelf")
    assert len(shelf.visual.shapes) == 1
    assert len(shelf.collision.shapes) == 0


def test_world_specification_from_mjcf_collides_every_geom_when_asked():
    pytest.importorskip("mujoco")
    world = WorldSpecification.from_mjcf(
        file_path=VISUAL_ONLY_GEOM_SCENE, use_visual_as_collision_backup=True
    ).create_world()

    shelf = world.get_body_by_name(name="shelf")
    assert len(shelf.collision.shapes) == 1


def test_world_specification_from_gazebo_environment():
    world = WorldSpecification.from_gazebo(
        file_path=os.path.join(
            RESOURCES, "gazebo", "mini_warehouse", "worlds", "mini.world"
        ),
        objects=[BodySpecification.box(name="obj", scale=Scale(x=1, y=1, z=1))],
    ).create_world()

    assert not world.is_empty()
    assert world.get_body_by_name(name="obj") is not None


# %% shape constructors


@pytest.mark.parametrize(
    "make_spec",
    [
        lambda: BodySpecification.box(name="shape", scale=Scale(x=1, y=1, z=1)),
        lambda: BodySpecification.sphere(name="shape", radius=0.5),
        lambda: BodySpecification.cylinder(name="shape", width=0.4, height=1.0),
        lambda: BodySpecification.mesh(
            name="shape", filename="package://iai_objects/objects/milk.stl"
        ),
    ],
)
def test_shape_constructors_spawn(empty_world, make_spec):
    """
    Each shape constructor spawns a body with collision on a fixed connection.
    """
    body = make_spec().spawn(world=empty_world)
    assert isinstance(body, Body)
    assert len(body.collision.shapes) >= 1
    assert isinstance(body.parent_connection, FixedConnection)


def test_from_event_constructor_spawns(empty_world):
    event = Scale(x=1, y=1, z=1).to_simple_event().as_composite_set()
    body = BodySpecification.from_event(name="event_body", event=event).spawn(
        world=empty_world
    )
    assert isinstance(body, Body)
    assert len(body.collision.shapes) >= 1


@pytest.mark.parametrize(
    "make_spec",
    [
        lambda pose: BodySpecification.box(
            name="shape", scale=Scale(x=1, y=1, z=1), parent_T_self=pose
        ),
        lambda pose: BodySpecification.sphere(
            name="shape", radius=0.5, parent_T_self=pose
        ),
        lambda pose: BodySpecification.cylinder(
            name="shape", width=0.4, height=1.0, parent_T_self=pose
        ),
        lambda pose: BodySpecification.mesh(
            name="shape",
            filename="package://iai_objects/objects/milk.stl",
            parent_T_self=pose,
        ),
        lambda pose: BodySpecification.from_event(
            name="shape",
            event=Scale(x=1, y=1, z=1).to_simple_event().as_composite_set(),
            parent_T_self=pose,
        ),
        lambda pose: BodySpecification.from_3d_points(
            name="shape",
            points_3d=[
                Point3Dimensional(0, 0, 0),
                Point3Dimensional(1, 0, 0),
                Point3Dimensional(0, 1, 0),
                Point3Dimensional(1, 1, 1),
            ],
            parent_T_self=pose,
        ),
        lambda pose: RegionSpecification.box(
            name="shape", scale=Scale(x=1, y=1, z=1), parent_T_self=pose
        ),
    ],
)
def test_shape_constructors_apply_parent_T_self(empty_world, make_spec):
    """
    Each shape constructor places its entity at the pose it is given.
    """
    pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1, y=2, z=3)
    entity = make_spec(pose).spawn(world=empty_world)
    root_T_entity = empty_world.compute_forward_kinematics(
        root=empty_world.root, tip=entity
    )
    np.testing.assert_allclose(root_T_entity.position.to_np()[:3], [1, 2, 3])


def test_body_specification_from_3d_points_matches_direct_construction():
    """
    ``from_3d_points`` mirrors :meth:`Body.from_3d_points`.
    """
    points = [
        Point3Dimensional(0, 0, 0),
        Point3Dimensional(1, 0, 0),
        Point3Dimensional(0, 1, 0),
        Point3Dimensional(1, 1, 1),
    ]
    name = "polytope"

    materialized = BodySpecification.from_3d_points(
        name=name, points_3d=points
    ).to_domain_object(name=name)
    directly_built = Body.from_3d_points(name=PrefixedName(name=name), points_3d=points)

    assert (
        len(materialized.collision.shapes) == len(directly_built.collision.shapes) == 1
    )


# %% visual shapes fall back to the collision shapes only when unset


def test_unset_visual_shapes_are_shared_with_the_collision_shapes():
    """
    A ``None`` visual collection makes the body reuse `shapes` for both purposes.
    """
    specification = BodySpecification.box(name="box", scale=Scale(x=1, y=1, z=1))
    assert specification.visual_shapes is None

    body = specification.to_domain_object()

    assert len(body.visual.shapes) == len(body.collision.shapes) == 1


def test_empty_visual_shapes_leave_the_body_without_visual_geometry():
    """
    An empty visual collection means no visual geometry, unlike an unset one.
    """
    specification = BodySpecification.box(name="box", scale=Scale(x=1, y=1, z=1))
    specification.visual_shapes = ShapeCollection(shapes=[])

    body = specification.to_domain_object()

    assert len(body.collision.shapes) == 1
    assert len(body.visual.shapes) == 0


def test_has_root_body_default_specification_without_scale_is_geometryless(empty_world):
    """
    A scale-less body factory yields a bare body, mirrored by an empty body spec.
    """
    spec = HasRootBody.get_default_root_kinematic_structure_entity_specification(
        name="bare_body"
    )
    assert isinstance(spec, BodySpecification)

    body = spec.spawn(world=empty_world)
    assert isinstance(body, Body)
    assert len(body.collision.shapes) == 0


def test_has_root_region_default_specification_without_scale_is_geometryless(
    empty_world,
):
    """
    The base region factory creates a bare region, mirrored by an empty region spec.
    """
    spec = HasRootRegion.get_default_root_kinematic_structure_entity_specification(
        name="bare_region"
    )
    assert isinstance(spec, RegionSpecification)

    region = spec.spawn(world=empty_world)
    assert isinstance(region, Region)
    assert len(region.area.shapes) == 0


def test_constructor_child_specification_param(empty_world):
    parent = BodySpecification.box(
        name="parent",
        scale=Scale(x=1, y=1, z=1),
        child_specifications=[
            BodySpecification.box(name="child", scale=Scale(x=1, y=1, z=1))
        ],
    )
    parent_body = parent.spawn(world=empty_world)
    child = empty_world.get_body_by_name(name="child")
    assert child.parent_connection.parent is parent_body


def test_body_specification_distinct_visual_and_inertial(empty_world):
    spec = BodySpecification(
        name="box",
        shapes=Box(scale=Scale(x=1, y=1, z=1)).as_shape_collection(),
        visual_shapes=ShapeCollection(shapes=[Box(scale=Scale(x=2, y=2, z=2))]),
        inertial=Inertial(mass=2.0),
    )
    body = spec.spawn(world=empty_world)
    assert body.visual is not body.collision
    assert len(body.visual.shapes) == 1
    assert body.inertial.mass == 2.0


def test_to_domain_object_is_reusable():
    spec = BodySpecification.box(name="box", scale=Scale(x=1, y=1, z=1))
    first = spec.to_domain_object(name="first")
    second = spec.to_domain_object(name="second")
    assert first is not second
    assert first.name == PrefixedName(name="first")
    assert second.name == PrefixedName(name="second")
    # Shapes are copied, not shared with the spec or between materializations.
    assert first.collision is not second.collision
    assert first.collision is not spec.shapes


def test_spawn_does_not_alias_or_mutate_stored_pose(empty_world):
    """
    A specification is reusable: spawning it must neither bind nor mutate its stored
    pose, and each materialized connection must own a distinct pose bound to its own
    child.
    """
    spec = BodySpecification.box(name="box", scale=Scale(x=1, y=1, z=1))
    first = spec.spawn(world=empty_world, name="first")

    assert spec.parent_T_self.reference_frame is None
    assert spec.parent_T_self.child_frame is None

    second = spec.spawn(world=empty_world, name="second")
    first_expression = first.parent_connection.parent_T_connection_expression
    second_expression = second.parent_connection.parent_T_connection_expression

    assert first_expression is not second_expression
    assert first_expression.child_frame is first
    assert second_expression.child_frame is second


def test_to_domain_object_generic_resolution():
    assert isinstance(
        BodySpecification.box(name="b", scale=Scale(x=1, y=1, z=1)).to_domain_object(),
        Body,
    )
    assert isinstance(
        RegionSpecification.box(
            name="r", scale=Scale(x=1, y=1, z=1)
        ).to_domain_object(),
        Region,
    )


def test_body_and_connection_6dof(empty_world):
    spec = BodySpecification.box(
        name="free",
        scale=Scale(x=1, y=1, z=1),
        connection_specification=Connection6DoFSpecification(),
    )
    body = spec.spawn(world=empty_world)
    assert isinstance(body.parent_connection, Connection6DoF)


def test_spawn_positional_name(empty_world):
    body = BodySpecification.box(name="b", scale=Scale(x=1, y=1, z=1)).spawn(
        world=empty_world, name="renamed"
    )
    assert body.name == PrefixedName(name="renamed")


# %% robot specifications


def _localization_of(robot: MinimalRobot) -> Connection:
    """
    :return: The connection attaching a spawned robot without a mobile base to the
        world root.
    """
    return robot.root.parent_connection


def _odometry_bodies(world: World, mobile_base_class: type[MobileBase]) -> list[Body]:
    """
    Every odometry body of the robots with a mobile base of a class in a world,
    regardless of the prefix disambiguating it.
    """
    return [
        body
        for body in world.bodies
        if body.name.name == mobile_base_class.odometry_body_name
    ]


def test_world_specification_with_robot():
    try:
        world = WorldSpecification(
            world_source=None,
            robots=[
                RobotSpecification(
                    semantic_annotation_type=PR2,
                    localization_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=1.0
                    ),
                    odometry_T_robot_start=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        y=2.0
                    ),
                )
            ],
        ).create_world()
    except ParsingError as error:
        pytest.skip(f"PR2 URDF not available: {error}")

    odometry_body = world.get_body_by_name(name=PR2MobileBase.odometry_body_name)
    assert odometry_body is not None
    assert isinstance(odometry_body.parent_connection, FixedConnection)
    assert odometry_body.parent_connection.parent is world.root

    drive = world.get_body_by_name(name="base_footprint").parent_connection
    assert isinstance(drive, OmniDrive)

    root_T_odometry = world.compute_forward_kinematics(
        root=world.root, tip=odometry_body
    )
    np.testing.assert_allclose(root_T_odometry.position.to_np()[0], 1.0)


def test_a_spawned_robot_drives_at_the_velocity_limits_its_mobile_base_declares():
    try:
        world = WorldSpecification(
            robots=[RobotSpecification(semantic_annotation_type=PR2)],
        ).create_world()
    except ParsingError as error:
        pytest.skip(f"PR2 URDF not available: {error}")

    drive = world.get_body_by_name(name="base_footprint").parent_connection
    limits = PR2MobileBase.drive_velocity_limits
    assert drive.x_velocity.limits.upper.velocity == limits.translation
    assert drive.x_velocity.limits.lower.velocity == -limits.translation
    assert drive.y_velocity.limits.upper.velocity == limits.translation
    assert drive.yaw.limits.upper.velocity == limits.rotation
    assert drive.yaw.limits.lower.velocity == -limits.rotation


@dataclass(eq=False, kw_only=True)
class RobotDescribedInCode(MinimalRobot):
    """
    A robot whose description is not a URDF, read by a parser of its own.
    """

    @classmethod
    def from_description(cls) -> Self:
        world = World()
        with world.modify_world():
            world.add_kinematic_structure_entity(
                kinematic_structure_entity=Body(
                    name=PrefixedName(name="chassis", prefix="described_in_code")
                )
            )
        return cls.from_world(world=world)

    @classmethod
    def _get_root_body_name(cls) -> str:
        return "chassis"


def test_a_robot_is_spawned_from_the_description_it_reads_itself(empty_world):
    robot = RobotSpecification(semantic_annotation_type=RobotDescribedInCode).spawn(
        world=empty_world
    )

    assert robot.root.name.name == RobotDescribedInCode._get_root_body_name()
    assert robot.root._world is empty_world


def test_world_specification_from_urdf_with_robot():
    """
    A robot specification places the PR2 on an omnidirectional drive below the world
    root.
    """
    try:
        world = WorldSpecification.from_urdf(
            file_path="package://iai_objects/urdf/table.urdf",
            robots=[RobotSpecification(semantic_annotation_type=PR2)],
        ).create_world()
    except ParsingError as error:
        pytest.skip(f"PR2 URDF not available: {error}")

    odometry_body = world.get_body_by_name(name=PR2MobileBase.odometry_body_name)
    assert odometry_body is not None
    assert odometry_body.parent_connection.parent is world.root
    drive = world.get_body_by_name(name="base_footprint").parent_connection
    assert isinstance(drive, OmniDrive)


def test_robot_specification_returns_spawned_annotation(empty_world):
    try:
        robot = RobotSpecification(semantic_annotation_type=PR2).spawn(
            world=empty_world
        )
    except ParsingError as error:
        pytest.skip(f"PR2 URDF not available: {error}")

    assert isinstance(robot, PR2)
    assert robot in empty_world.get_semantic_annotations_by_type(
        semantic_annotation_type=PR2
    )


def test_world_specification_with_several_robots():
    try:
        world = WorldSpecification(
            world_source=None,
            robots=[
                RobotSpecification(
                    semantic_annotation_type=PR2,
                    localization_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=1.0
                    ),
                ),
                RobotSpecification(
                    semantic_annotation_type=PR2,
                    localization_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=-1.0
                    ),
                ),
            ],
        ).create_world()
    except ParsingError as error:
        pytest.skip(f"PR2 URDF not available: {error}")

    assert (
        len(world.get_semantic_annotations_by_type(semantic_annotation_type=PR2)) == 2
    )

    odometry_bodies = _odometry_bodies(world, PR2MobileBase)
    assert len(odometry_bodies) == 2
    for odometry_body in odometry_bodies:
        assert isinstance(odometry_body.parent_connection, FixedConnection)
        assert odometry_body.parent_connection.parent is world.root

    odometry_positions = sorted(
        world.compute_forward_kinematics(
            root=world.root, tip=odometry_body
        ).position.to_np()[0]
        for odometry_body in odometry_bodies
    )
    np.testing.assert_allclose(odometry_positions, [-1.0, 1.0])


# %% robot specifications: a movable localization


def _adapter_dataset_file(file_name: str) -> Path:
    """
    :return: The path of a description file of the adapter test dataset.
    """
    return Path(__file__).resolve().parent / "test_adapters" / "dataset" / file_name


def _parser_of_robot_rooted_at_map(prefix: str | None = None) -> URDFParser:
    """
    :param prefix: The prefix of every name the parser reads.
    :return: A parser of a robot whose root link is called ``map``.
    """
    return URDFParser.from_file(
        file_path=str(_adapter_dataset_file("robot_rooted_at_map.urdf")), prefix=prefix
    )


def test_a_localization_is_fixed_by_default(empty_world):
    robot = RobotSpecification(
        semantic_annotation_type=MinimalRobot,
        description_parser=_parser_of_robot_rooted_at_map(),
    ).spawn(world=empty_world)

    assert type(_localization_of(robot)) is FixedConnection


def test_a_movable_localization_starts_at_the_localization_pose(empty_world):
    localization_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.0, y=2.0
    )

    robot = RobotSpecification(
        semantic_annotation_type=MinimalRobot,
        description_parser=_parser_of_robot_rooted_at_map(),
        localization_pose=localization_pose,
        localization_connection_type=Connection6DoF,
    ).spawn(world=empty_world)

    localization = _localization_of(robot)
    assert isinstance(localization, Connection6DoF)
    assert localization.parent is empty_world.root
    np.testing.assert_allclose(localization.origin.to_np(), localization_pose.to_np())


def test_a_movable_localization_moves(empty_world):
    robot = RobotSpecification(
        semantic_annotation_type=MinimalRobot,
        description_parser=_parser_of_robot_rooted_at_map(),
        localization_connection_type=Connection6DoF,
    ).spawn(world=empty_world)
    localization = _localization_of(robot)
    moved_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=3.0, reference_frame=empty_world.root
    )

    localization.origin = moved_pose

    np.testing.assert_allclose(
        empty_world.compute_forward_kinematics(
            root=empty_world.root, tip=robot.root
        ).to_np(),
        moved_pose.to_np(),
    )


# %% robot specifications: a robot read by the parser it is given


def test_a_robot_is_spawned_from_the_description_its_parser_reads(empty_world):
    robot = RobotSpecification(
        semantic_annotation_type=MinimalRobot,
        description_parser=_parser_of_robot_rooted_at_map(),
    ).spawn(world=empty_world)

    assert {body.name.name for body in robot.bodies_of_branch} == {"map", "base_link"}


def test_a_spawned_robot_keeps_the_names_its_parser_gives_it(empty_world):
    robot = RobotSpecification(
        semantic_annotation_type=MinimalRobot,
        description_parser=_parser_of_robot_rooted_at_map(prefix=""),
    ).spawn(world=empty_world)

    assert str(robot.root.name) == "map"


def test_a_robot_without_a_description_and_without_a_parser_cannot_be_spawned(
    empty_world,
):
    with pytest.raises(RobotDescriptionMissingError) as raised:
        RobotSpecification(semantic_annotation_type=MinimalRobot).spawn(
            world=empty_world
        )

    assert raised.value.robot_class is MinimalRobot


# %% robot specifications: a robot without a mobile base


@dataclass(eq=False, kw_only=True)
class RobotBelowTheRootOfItsDescription(MinimalRobot):
    """
    A robot whose description places it below a frame that is not part of the robot.
    """

    @classmethod
    def from_world(cls, world: World) -> Self:
        return cls.from_branch_in_world(
            branch_root=world.get_body_by_name(name="base_link")
        )


def test_a_robot_without_a_mobile_base_hangs_from_the_world_root_by_its_localization(
    empty_world,
):
    robot = RobotSpecification(
        semantic_annotation_type=MinimalRobot,
        description_parser=_parser_of_robot_rooted_at_map(),
    ).spawn(world=empty_world)

    assert _localization_of(robot).parent is empty_world.root


def test_a_robot_without_a_mobile_base_starts_at_the_localization_pose(empty_world):
    localization_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.0, y=2.0
    )

    robot = RobotSpecification(
        semantic_annotation_type=MinimalRobot,
        description_parser=_parser_of_robot_rooted_at_map(),
        localization_pose=localization_pose,
    ).spawn(world=empty_world)

    np.testing.assert_allclose(
        empty_world.compute_forward_kinematics(
            root=empty_world.root, tip=robot.root
        ).to_np(),
        localization_pose.to_np(),
    )


def test_a_localization_attaches_the_root_of_the_robots_description(empty_world):
    robot = RobotSpecification(
        semantic_annotation_type=RobotBelowTheRootOfItsDescription,
        description_parser=_parser_of_robot_rooted_at_map(),
    ).spawn(world=empty_world)

    description_root = robot.root.parent_connection.parent
    assert description_root.name.name == "map"
    assert description_root.parent_connection.parent is empty_world.root


def test_a_start_pose_is_rejected_for_a_robot_without_a_mobile_base():
    with pytest.raises(StartPoseWithoutMobileBaseError) as raised:
        RobotSpecification(
            semantic_annotation_type=MinimalRobot,
            odometry_T_robot_start=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1.0
            ),
        )

    assert raised.value.robot_class is MinimalRobot


# %% robot specifications: a robot whose description leaves parts without collision


@dataclass(eq=False, kw_only=True)
class RobotWithVisualOnlyCovers(MinimalRobot):
    """
    A robot whose description draws a cover without describing it for contact.
    """

    @classmethod
    def get_ros_file_path(cls) -> str:
        """
        A description whose cover link has only visual geometry.
        """
        return VISUAL_ONLY_LINK_URDF

    @classproperty
    def uses_visual_as_collision_backup(cls) -> bool:
        """
        True, unlike :meth:`AbstractRobot.uses_visual_as_collision_backup`, so the cover
        collides.
        """
        return True


def test_a_parser_without_the_collision_backup_its_robot_needs_is_rejected():
    """
    The robot class asks for the backup, so a parser leaving it out is refused before
    anything is read.
    """
    with pytest.raises(VisualCollisionBackupDisabledError) as raised:
        RobotSpecification(
            semantic_annotation_type=RobotWithVisualOnlyCovers,
            description_parser=URDFParser.from_file(file_path=VISUAL_ONLY_LINK_URDF),
        )

    assert raised.value.robot_class is RobotWithVisualOnlyCovers


# %% robot specifications: a robot as it runs on the real robot


def test_a_real_robot_keeps_the_names_of_its_description(empty_world):
    """
    The names carry no prefix, so they match the frames the robot publishes.
    """
    urdf = _adapter_dataset_file("robot_rooted_at_map.urdf").read_text()

    robot = RobotSpecification.specify_real_robot(
        semantic_annotation_type=MinimalRobot, urdf=urdf
    ).spawn(world=empty_world)

    assert str(robot.root.name) == "map"


def test_a_real_robot_is_read_from_its_own_description_by_default(empty_world):
    """
    Without a published description, the file the robot class declares is read.
    """
    robot = RobotSpecification.specify_real_robot(
        semantic_annotation_type=RobotWithVisualOnlyCovers
    ).spawn(world=empty_world)

    assert {str(body.name) for body in robot.bodies_of_branch} == {
        "base_link",
        "cover_link",
    }


def test_a_real_robot_collides_with_the_visuals_its_class_asks_for(empty_world):
    """
    A part the description draws without collision geometry collides with its visual.
    """
    RobotSpecification.specify_real_robot(
        semantic_annotation_type=RobotWithVisualOnlyCovers
    ).spawn(world=empty_world)

    assert empty_world.get_body_by_name(name="cover_link").has_collision()


def test_a_real_robot_without_a_mobile_base_is_localized_by_a_fixed_connection():
    """
    A robot that cannot drive stays where it is placed.
    """
    specification = RobotSpecification.specify_real_robot(
        semantic_annotation_type=RobotWithVisualOnlyCovers
    )

    assert specification.localization_connection_type is FixedConnection


def test_a_real_robot_with_a_mobile_base_is_localized_by_a_movable_connection():
    """
    The localization of a driving robot is updated while it runs.
    """
    try:
        specification = RobotSpecification.specify_real_robot(
            semantic_annotation_type=PR2
        )
    except ParsingError as error:
        pytest.skip(f"PR2 URDF not available: {error}")

    assert specification.localization_connection_type is Connection6DoF


# %% robot specifications: the odometry body


def test_an_odometry_body_is_named_as_its_mobile_base_declares_in_the_namespace_of_the_robot(
    empty_world,
):
    try:
        robot = RobotSpecification(
            semantic_annotation_type=PR2,
            description_parser=URDFParser.from_file(
                file_path=PR2.get_ros_file_path(), prefix="described"
            ),
        ).spawn(world=empty_world)
    except ParsingError as error:
        pytest.skip(f"PR2 URDF not available: {error}")

    assert robot.mobile_base.drive.parent.name == PrefixedName(
        name=PR2MobileBase.odometry_body_name, prefix=robot.root.name.prefix
    )


def test_a_pr2_reports_its_odometry_relative_to_the_body_its_mobile_base_declares(
    empty_world,
):
    try:
        robot = RobotSpecification(
            semantic_annotation_type=PR2,
            description_parser=URDFParser.from_file(
                file_path=PR2.get_ros_file_path(), prefix=""
            ),
        ).spawn(world=empty_world)
    except ParsingError as error:
        pytest.skip(f"PR2 URDF not available: {error}")

    assert str(robot.mobile_base.drive.parent.name) == PR2MobileBase.odometry_body_name


def test_a_robot_specification_survives_orm_round_trip():
    specification = RobotSpecification(
        semantic_annotation_type=MinimalRobot,
        description_parser=_parser_of_robot_rooted_at_map(prefix=""),
        localization_connection_type=Connection6DoF,
    )

    reconstructed = to_data_access_object(
        source_object=specification
    ).from_data_access_object()

    assert (
        reconstructed.localization_connection_type
        is specification.localization_connection_type
    )
    assert reconstructed.description_parser == specification.description_parser


# %% world specifications with starting objects


def test_world_specification_annotation_starting_object():
    world = WorldSpecification(
        world_source=None,
        objects=[
            Milk.get_annotation_specification(
                name="milk",
                root_specification=BodySpecification.box(
                    name="milk", scale=Scale(x=0.1, y=0.1, z=0.2)
                ),
            )
        ],
    ).create_world()
    milks = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)
    assert len(milks) == 1


# %% connection specification parameters
# ConnectionSpecification captures a connection type and the keyword
# arguments forwarded to its create_with_dofs.


def test_fixed_connection_spec_binds_type_without_params():
    spec = FixedConnectionSpecification()
    assert spec.connection_type is FixedConnection
    assert spec._create_with_dofs_kwargs() == {}


def test_connection_6dof_spec_binds_type_without_params():
    spec = Connection6DoFSpecification()
    assert spec.connection_type is Connection6DoF
    assert spec._create_with_dofs_kwargs() == {}


def test_active_1dof_spec_captures_parameters():
    limits = DegreeOfFreedomLimits.from_position_range_and_speed(maximum_speed=1.0)
    screw_axis = ScrewAxis(translation_per_unit_position=Vector3Dimensional.Z())
    spec = ScrewAxisConnectionSpecification(
        screw_axis=screw_axis,
        multiplier=2.0,
        offset=0.5,
        dof_limits=limits,
    )
    assert spec.connection_type is ScrewAxisConnection
    assert spec.screw_axis is screw_axis
    assert spec.multiplier == 2.0
    assert spec.offset == 0.5
    assert spec.dof_limits is limits


def test_active_1dof_spec_defaults():
    screw_axis = ScrewAxis(rotation_per_unit_position=Vector3Dimensional.Z())
    spec = ScrewAxisConnectionSpecification(screw_axis=screw_axis)
    assert spec.connection_type is ScrewAxisConnection
    assert spec._create_with_dofs_kwargs() == {
        "multiplier": 1.0,
        "offset": 0.0,
        "dof_limits": None,
        "dynamics": JointDynamics(),
        "screw_axis": screw_axis,
    }


def test_fixed_spec_rejects_active_parameters():
    # Each connection family carries exactly its own parameters, so an inapplicable one
    # is a construction error instead of being silently dropped.
    with pytest.raises(TypeError):
        FixedConnectionSpecification(axis=Vector3Dimensional.Z())


def _connection_specification_types() -> list[type[ConnectionSpecification]]:
    # Specifications that still carry an unbound type parameter have not committed to a
    # connection type yet, so they have no signature to be checked against.
    return [
        specification_type
        for specification_type in recursive_subclasses(ConnectionSpecification)
        if not specification_type.__parameters__
    ]


def _build_connection_specification(
    specification_type: type[ConnectionSpecification],
) -> ConnectionSpecification:
    """
    Build a specification, supplying the parameters its own family requires.
    """
    if issubclass(specification_type, ScrewAxisConnectionSpecification):
        return specification_type(
            screw_axis=ScrewAxisConnection.create_helical_screw_axis(
                axis=Vector3Dimensional.Z(), pitch=0.005
            ),
        )
    return specification_type()


@pytest.mark.parametrize("specification_type", _connection_specification_types())
def test_spec_kwargs_match_create_with_dofs_signature(specification_type):
    # The forwarded kwargs must be keyword arguments that create_with_dofs accepts,
    # otherwise the specification cannot materialize its connection.
    spec = _build_connection_specification(specification_type)
    accepted_parameters = inspect.signature(
        spec.connection_type.create_with_dofs
    ).parameters
    assert set(spec._create_with_dofs_kwargs()).issubset(accepted_parameters)


def test_connection_specification_is_not_a_spawn_specification():
    # A connection joins two existing entities; it must not be substitutable for a spawn spec,
    # so it cannot be placed in a child_specification / objects list.
    assert not issubclass(ConnectionSpecification, SpawnSpecification)


def test_connection_spec_connect_fixed(empty_world):
    child = BodySpecification.box(
        name="child", scale=Scale(x=1, y=1, z=1)
    ).to_domain_object()
    connection = FixedConnectionSpecification().connect(
        world=empty_world, parent=empty_world.root, child=child
    )
    assert isinstance(connection, FixedConnection)
    assert connection.parent is empty_world.root
    assert connection.child is child
    assert child in empty_world.bodies


def test_connection_spec_connect_defaults_parent_to_root(empty_world):
    child = BodySpecification.box(
        name="child", scale=Scale(x=1, y=1, z=1)
    ).to_domain_object()
    connection = Connection6DoFSpecification().connect(world=empty_world, child=child)
    assert isinstance(connection, Connection6DoF)
    assert connection.parent is empty_world.root


def test_connection_spec_connect_active_forwards_kwargs(empty_world):
    limits = DegreeOfFreedomLimits.from_position_range_and_speed(maximum_speed=1.5)
    child = BodySpecification.box(
        name="slider", scale=Scale(x=1, y=1, z=1)
    ).to_domain_object()
    connection = ScrewAxisConnectionSpecification(
        screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
            axis=Vector3Dimensional.Z()
        ),
        dof_limits=limits,
    ).connect(world=empty_world, child=child)
    assert connection.behaves_like_a_prismatic_connection
    assert connection.dof.limits.upper.velocity == 1.5
    assert connection.dof.limits.lower.velocity == -1.5


@pytest.mark.parametrize(
    "specification",
    [
        ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            dynamics=JointDynamics(damping=0.7, dry_friction=0.3),
        ),
        ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_helical_screw_axis(
                axis=Vector3Dimensional.Z(), pitch=0.005
            ),
            dynamics=JointDynamics(damping=0.7, dry_friction=0.3),
        ),
    ],
    ids=["revolute", "screw"],
)
def test_connection_spec_connect_applies_dynamics(
    empty_world, specification: ActiveConnection1DOFSpecification
):
    child = BodySpecification.box(
        name="child", scale=Scale(x=1, y=1, z=1)
    ).to_domain_object()
    connection = specification.connect(world=empty_world, child=child)
    assert connection.dynamics == specification.dynamics


def test_screw_connection_spec_connect_forwards_pitch(empty_world):
    child = BodySpecification.box(
        name="cap", scale=Scale(x=1, y=1, z=1)
    ).to_domain_object()
    connection = ScrewAxisConnectionSpecification(
        screw_axis=ScrewAxisConnection.create_helical_screw_axis(
            axis=Vector3Dimensional.Z(), pitch=0.005
        ),
    ).connect(world=empty_world, child=child)
    assert np.allclose(
        connection.screw_axis.translation_per_unit_position,
        connection.screw_axis.rotation_per_unit_position * (0.005 / (2 * np.pi)),
    )


def test_connection_spec_connect_applies_pose(empty_world):
    child = BodySpecification.box(
        name="child", scale=Scale(x=1, y=1, z=1)
    ).to_domain_object()
    FixedConnectionSpecification().connect(
        world=empty_world,
        parent_T_connection=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=2, z=3
        ),
        child=child,
    )
    root_T_child = empty_world.compute_forward_kinematics(
        root=empty_world.root, tip=child
    )
    np.testing.assert_allclose(root_T_child.position.to_np()[:3], [1, 2, 3])


def test_connection_spec_connect_without_pose_places_the_child_at_the_parent(
    empty_world,
):
    """
    An omitted ``parent_T_connection`` places the connection at the parent's origin.
    """
    child = BodySpecification.box(
        name="child", scale=Scale(x=1, y=1, z=1)
    ).to_domain_object()
    FixedConnectionSpecification().connect(
        world=empty_world, parent_T_connection=None, child=child
    )
    root_T_child = empty_world.compute_forward_kinematics(
        root=empty_world.root, tip=child
    )
    np.testing.assert_allclose(root_T_child.position.to_np()[:3], [0, 0, 0])


def test_connection_spec_connect_requires_child(empty_world):
    # The child a connection joins is mandatory in the signature, so omitting it is
    # rejected at call time rather than by a runtime guard inside connect.
    with pytest.raises(TypeError):
        FixedConnectionSpecification().connect(world=empty_world)


def test_connection_spec_connect_without_name_matches_direct_creation(empty_world):
    # A nameless spec must auto-generate the same connection name as creating the
    # connection directly between an identically-named parent and child.
    spec_child = BodySpecification.box(
        name="child", scale=Scale(x=1, y=1, z=1)
    ).to_domain_object()
    spec_connection = FixedConnectionSpecification().connect(
        world=empty_world, parent=empty_world.root, child=spec_child
    )

    direct_world = _fresh_world()
    direct_child = BodySpecification.box(
        name="child", scale=Scale(x=1, y=1, z=1)
    ).to_domain_object()
    with direct_world.modify_world():
        direct_connection = FixedConnection.create_with_dofs(
            world=direct_world, parent=direct_world.root, child=direct_child
        )
        direct_world.add_connection(connection=direct_connection)

    assert spec_connection.name == direct_connection.name


# %% the child's constant offset from its connection frame
# connection_T_child lets a child sit away from the frame its connection moves about,
# like a door whose origin is its centre hanging on a hinge at its edge.


def _hinge_T_door() -> HomogeneousTransformationMatrix3Dimensional:
    """
    The pose of a door's centre relative to the hinge it swings on.
    """
    return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=0.5)


def _door_on_hinge_specification() -> BodySpecification:
    return BodySpecification.box(
        name="door",
        scale=Scale(x=0.03, y=1, z=2),
        connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            connection_T_child=_hinge_T_door(),
        ),
    )


def test_connect_places_the_child_at_its_offset_from_the_connection(empty_world):
    child = BodySpecification.box(
        name="child", scale=Scale(x=1, y=1, z=1)
    ).to_domain_object()
    parent_T_connection = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1)
    connection = FixedConnectionSpecification(
        connection_T_child=_hinge_T_door()
    ).connect(world=empty_world, child=child, parent_T_connection=parent_T_connection)

    np.testing.assert_allclose(
        connection.connection_T_child_expression.to_np(), _hinge_T_door().to_np()
    )
    np.testing.assert_allclose(
        empty_world.compute_forward_kinematics(
            root=empty_world.root, tip=child
        ).to_np(),
        (parent_T_connection @ _hinge_T_door()).to_np(),
    )


def test_spawn_places_the_child_at_parent_T_self_when_its_joint_is_at_zero(
    empty_world,
):
    parent_T_door = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=2, yaw=0.3
    )
    door = _door_on_hinge_specification().spawn(
        world=empty_world, parent_T_self=parent_T_door
    )

    np.testing.assert_allclose(
        empty_world.compute_forward_kinematics(root=empty_world.root, tip=door).to_np(),
        parent_T_door.to_np(),
    )


def test_child_swings_about_its_connection_frame_not_its_own_origin(empty_world):
    door = _door_on_hinge_specification().spawn(world=empty_world)
    angle = np.pi / 2

    door.parent_connection.position = angle
    empty_world.notify_state_change()

    expected_root_T_door = (
        _hinge_T_door().inverse()
        @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(yaw=angle)
        @ _hinge_T_door()
    )
    np.testing.assert_allclose(
        empty_world.compute_forward_kinematics(root=empty_world.root, tip=door).to_np(),
        expected_root_T_door.to_np(),
        atol=1e-12,
    )


def test_connection_T_child_is_not_bound_to_the_children_it_connected(empty_world):
    specification = FixedConnectionSpecification(connection_T_child=_hinge_T_door())
    first_child = BodySpecification.box(
        name="first", scale=Scale(x=1, y=1, z=1)
    ).to_domain_object()
    second_child = BodySpecification.box(
        name="second", scale=Scale(x=1, y=1, z=1)
    ).to_domain_object()

    first = specification.connect(world=empty_world, child=first_child)
    second = specification.connect(world=empty_world, child=second_child)

    assert first.connection_T_child_expression.child_frame is first_child
    assert second.connection_T_child_expression.child_frame is second_child
    assert specification.connection_T_child.child_frame is None


def test_reconnect_keeps_the_child_and_its_branch_where_they_are(empty_world):
    door_specification = BodySpecification.box(
        name="door", scale=Scale(x=0.03, y=1, z=2)
    )
    door_specification.child_specifications.append(
        BodySpecification.box(name="handle", scale=Scale(x=0.05, y=0.1, z=0.02))
    )
    door = door_specification.spawn(
        world=empty_world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, yaw=0.3
        ),
    )
    handle = empty_world.get_body_by_name(name="handle")
    root_T_door = empty_world.compute_forward_kinematics(
        root=empty_world.root, tip=door
    )

    connection = ScrewAxisConnectionSpecification(
        screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
            axis=Vector3Dimensional.Z()
        ),
        connection_T_child=_hinge_T_door(),
    ).reconnect(world=empty_world, child=door)

    assert door.parent_connection.behaves_like_a_revolute_connection
    assert door.parent_connection is connection
    assert connection.parent is empty_world.root
    assert handle.parent_kinematic_structure_entity is door
    np.testing.assert_allclose(
        empty_world.compute_forward_kinematics(root=empty_world.root, tip=door).to_np(),
        root_T_door.to_np(),
        atol=1e-12,
    )


def test_reconnect_swings_the_child_about_the_new_connection_frame(empty_world):
    door = BodySpecification.box(name="door", scale=Scale(x=0.03, y=1, z=2)).spawn(
        world=empty_world
    )
    connection = ScrewAxisConnectionSpecification(
        screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
            axis=Vector3Dimensional.Z()
        ),
        connection_T_child=_hinge_T_door(),
    ).reconnect(world=empty_world, child=door)
    angle = np.pi / 2

    connection.position = angle
    empty_world.notify_state_change()

    expected_root_T_door = (
        _hinge_T_door().inverse()
        @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(yaw=angle)
        @ _hinge_T_door()
    )
    np.testing.assert_allclose(
        empty_world.compute_forward_kinematics(root=empty_world.root, tip=door).to_np(),
        expected_root_T_door.to_np(),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "joint_specification",
    [
        ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            offset=0.3,
            connection_T_child=_hinge_T_door(),
        ),
        ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            dof_limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=0.2, upper_position=1.0
            ),
            connection_T_child=_hinge_T_door(),
        ),
    ],
    ids=["offset", "limits_excluding_zero"],
)
def test_reconnect_keeps_the_child_where_it_is_when_the_joint_starts_away_from_zero(
    empty_world, joint_specification
):
    door = BodySpecification.box(name="door", scale=Scale(x=0.03, y=1, z=2)).spawn(
        world=empty_world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, yaw=0.3
        ),
    )
    root_T_door = empty_world.compute_forward_kinematics(
        root=empty_world.root, tip=door
    )

    connection = joint_specification.reconnect(world=empty_world, child=door)

    assert connection.position != 0
    np.testing.assert_allclose(
        empty_world.compute_forward_kinematics(root=empty_world.root, tip=door).to_np(),
        root_T_door.to_np(),
        atol=1e-12,
    )


def test_reconnect_keeps_the_name_of_the_specification(empty_world):
    door = BodySpecification.box(name="door", scale=Scale(x=0.03, y=1, z=2)).spawn(
        world=empty_world
    )
    specification = ScrewAxisConnectionSpecification(
        screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
            axis=Vector3Dimensional.Z()
        ),
        name="front_door_hinge",
        connection_T_child=_hinge_T_door(),
    )

    connection = specification.reconnect(world=empty_world, child=door)

    assert empty_world.get_connection_by_name(name=specification.name) is connection


def test_reconnect_releases_the_degrees_of_freedom_of_the_replaced_connection(
    empty_world,
):
    drawer = BodySpecification.box(
        name="drawer",
        scale=Scale(x=0.5, y=0.5, z=0.2),
        connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional.X()
            ),
        ),
    ).spawn(world=empty_world)
    [replaced_degree_of_freedom] = drawer.parent_connection.dofs

    connection = ScrewAxisConnectionSpecification(
        screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
            axis=Vector3Dimensional.Z()
        ),
    ).reconnect(world=empty_world, child=drawer)

    assert set(empty_world.degrees_of_freedom) == set(connection.dofs)
    assert replaced_degree_of_freedom not in empty_world.degrees_of_freedom


def test_connection_T_child_survives_orm_round_trip(empty_world):
    specification = Door.get_annotation_specification(
        name="door",
        root_specification=Door.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.03, y=1, z=2)
        ),
        parent_connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            connection_T_child=_hinge_T_door(),
        ),
    )

    door = (
        to_data_access_object(source_object=specification)
        .from_data_access_object()
        .spawn(world=empty_world)
    )

    np.testing.assert_allclose(
        door.root.parent_connection.connection_T_child_expression.to_np(),
        _hinge_T_door().to_np(),
    )


# %% default geometry specifications match the factories
# get_default_root_kinematic_structure_entity_specification reproduces
# the geometry that create_with_new_body_in_world(scale=...)
# (and Aperture's region factory) generate, for every class that
# implements its own geometry-generating factory override.


def _assert_same_geometry(
    spec_collection: ShapeCollection, factory_collection: ShapeCollection
):
    np.testing.assert_allclose(
        spec_collection.combined_mesh.bounds,
        factory_collection.combined_mesh.bounds,
    )
    assert len(spec_collection) == len(factory_collection)


def test_default_spec_matches_base_body(empty_world):
    scale = Scale(x=0.2, y=0.3, z=0.4)
    with empty_world.modify_world():
        factory = Milk.create_with_new_body_in_world(
            name="milk", world=empty_world, scale=scale
        )
    spec_body = Milk.get_default_root_kinematic_structure_entity_specification(
        name="milk", scale=scale
    ).to_domain_object()
    _assert_same_geometry(spec_body.collision, factory.root.collision)
    assert spec_body.collision is spec_body.visual


def test_default_spec_matches_case_body(empty_world):
    scale = Scale(x=0.3, y=0.4, z=0.5)
    with empty_world.modify_world():
        factory = Drawer.create_with_new_body_in_world(
            name="drawer", world=empty_world, scale=scale
        )
    spec_body = Drawer.get_default_root_kinematic_structure_entity_specification(
        name="drawer", scale=scale
    ).to_domain_object()
    _assert_same_geometry(spec_body.collision, factory.root.collision)
    assert spec_body.collision is spec_body.visual


def test_default_spec_matches_case_body_with_wall_thickness(empty_world):
    scale = Scale(x=0.4, y=0.5, z=0.6)
    with empty_world.modify_world():
        factory = Drawer.get_annotation_specification(
            name="drawer",
            root_specification=Drawer.get_default_root_kinematic_structure_entity_specification(
                scale=scale, wall_thickness=0.05
            ),
        ).spawn(world=empty_world)
    spec_body = Drawer.get_default_root_kinematic_structure_entity_specification(
        name="drawer", scale=scale, wall_thickness=0.05
    ).to_domain_object()
    _assert_same_geometry(spec_body.collision, factory.root.collision)


def test_default_spec_matches_handle(empty_world):
    scale = Scale(x=0.1, y=0.05, z=0.05)
    with empty_world.modify_world():
        factory = Handle.get_annotation_specification(
            name="handle",
            root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                scale=scale, thickness=0.01
            ),
        ).spawn(world=empty_world)
    spec_body = Handle.get_default_root_kinematic_structure_entity_specification(
        name="handle", scale=scale, thickness=0.01
    ).to_domain_object()
    _assert_same_geometry(spec_body.collision, factory.root.collision)


def test_default_spec_matches_handle_without_explicit_scale(empty_world):
    # Both sides must fall back to the same default scale, otherwise the factory and the
    # specification silently produce differently shaped handles.
    with empty_world.modify_world():
        factory = Handle.create_with_new_body_in_world(name="handle", world=empty_world)
    spec_body = Handle.get_default_root_kinematic_structure_entity_specification(
        name="handle"
    ).to_domain_object()
    _assert_same_geometry(spec_body.collision, factory.root.collision)


def test_default_spec_handle_rejects_width_above_length():
    with pytest.raises(HandleWiderThanLong):
        Handle.get_default_root_kinematic_structure_entity_specification(
            name="handle", scale=Scale(x=0.068, y=0.5, z=0.015)
        )


def test_default_spec_matches_door(empty_world):
    scale = Scale(x=0.03, y=1, z=2)
    with empty_world.modify_world():
        factory = Door.create_with_new_body_in_world(
            name="door", world=empty_world, scale=scale
        )
    spec_body = Door.get_default_root_kinematic_structure_entity_specification(
        name="door", scale=scale
    ).to_domain_object()
    _assert_same_geometry(spec_body.collision, factory.root.collision)


def test_default_spec_door_validates_plane():
    with pytest.raises(InvalidPlaneDimensions):
        Door.get_default_root_kinematic_structure_entity_specification(
            name="door", scale=Scale(x=2, y=1, z=1)
        )


def test_default_spec_matches_floor(empty_world):
    scale = Scale(x=2, y=2, z=0.1)
    with empty_world.modify_world():
        factory = Floor.create_with_new_body_in_world(
            name="floor", world=empty_world, scale=scale
        )
    spec_body = Floor.get_default_root_kinematic_structure_entity_specification(
        name="floor", scale=scale
    ).to_domain_object()
    _assert_same_geometry(spec_body.collision, factory.root.collision)


def test_default_spec_matches_wall(empty_world):
    scale = Scale(x=0.1, y=4, z=2)
    with empty_world.modify_world():
        factory = Wall.create_with_new_body_in_world(
            name="wall", world=empty_world, scale=scale
        )
    spec_body = Wall.get_default_root_kinematic_structure_entity_specification(
        name="wall", scale=scale
    ).to_domain_object()
    _assert_same_geometry(spec_body.collision, factory.root.collision)


def test_default_spec_matches_aperture_region(empty_world):
    scale = Scale(x=0.1, y=1, z=2)
    with empty_world.modify_world():
        factory = Aperture.create_with_new_region_in_world(
            name="aperture", world=empty_world, scale=scale
        )
    spec_region = Aperture.get_default_root_kinematic_structure_entity_specification(
        name="aperture", scale=scale
    ).to_domain_object()
    _assert_same_geometry(spec_region.area, factory.root.area)


def test_default_spec_robot_part_raises():
    # AbstractRobotPart's geometry must come from URDF parsing, not from scale,
    # so it raises just like its create_with_new_body_in_world override.
    with pytest.raises(UselessConceptError):
        AbstractRobotPart.get_default_root_kinematic_structure_entity_specification(
            name="part", scale=Scale(x=1, y=1, z=1)
        )


# %% annotation specifications
# get_annotation_specification wraps a geometry spec into a
# SemanticAnnotationWithRootSpecification that spawns an annotation
# equivalent to create_with_new_body_in_world.


def test_annotation_spec_base_body(empty_world):
    scale = Scale(x=0.2, y=0.3, z=0.4)
    spec = Milk.get_annotation_specification(
        name="milk",
        root_specification=Milk.get_default_root_kinematic_structure_entity_specification(
            scale=scale
        ),
    )
    assert isinstance(spec, SemanticAnnotationWithRootSpecification)
    assert spec.semantic_annotation_type is Milk
    assert isinstance(spec.root_specification, BodySpecification)

    annotation = spec.spawn(world=empty_world)
    assert isinstance(annotation, Milk)
    assert annotation in empty_world.semantic_annotations
    assert isinstance(annotation.root.parent_connection, FixedConnection)

    factory_world = _fresh_world()
    with factory_world.modify_world():
        factory = Milk.create_with_new_body_in_world(
            name="milk_factory", world=factory_world, scale=scale
        )
    _assert_same_geometry(annotation.root.collision, factory.root.collision)


def test_annotation_spec_active_door(empty_world):
    spec = Door.get_annotation_specification(
        name="door",
        root_specification=Door.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.03, y=1, z=2)
        ),
        parent_connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
        ),
    )
    annotation = spec.spawn(world=empty_world)
    assert isinstance(annotation, Door)
    assert annotation.movable_joint.behaves_like_a_revolute_connection


def test_annotation_spec_aperture_region(empty_world):
    scale = Scale(x=0.1, y=1, z=2)
    spec = Aperture.get_annotation_specification(
        name="aperture",
        root_specification=Aperture.get_default_root_kinematic_structure_entity_specification(
            scale=scale
        ),
    )
    assert isinstance(spec.root_specification, RegionSpecification)

    annotation = spec.spawn(world=empty_world)
    assert isinstance(annotation, Aperture)
    factory_world = _fresh_world()
    with factory_world.modify_world():
        factory = Aperture.create_with_new_region_in_world(
            name="aperture_factory", world=factory_world, scale=scale
        )
    _assert_same_geometry(annotation.root.area, factory.root.area)


def test_annotation_spec_robot_part_raises():
    with pytest.raises(UselessConceptError):
        AbstractRobotPart.get_annotation_specification(
            name="part",
            root_specification=AbstractRobotPart.get_default_root_kinematic_structure_entity_specification(
                scale=Scale(x=1, y=1, z=1)
            ),
        )


# %% nested annotation parts
# Nested annotations: part_specifications entries are spawned and
# mounted via the part-whole `add`, keyed by the target field name.


def _spawn_with_parts(world, whole_type, whole_scale, parts):
    """
    Spawn ``whole_type`` from its default annotation spec, with ``parts`` as nested
    annotations.
    """
    return whole_type.get_annotation_specification(
        name="whole",
        root_specification=whole_type.get_default_root_kinematic_structure_entity_specification(
            scale=whole_scale
        ),
        part_specifications=parts,
    ).spawn(world=world)


def test_nested_handle_attaches_as_child(empty_world):
    handle_part = Handle.get_annotation_specification(
        name="handle",
        root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.1, y=0.05, z=0.05)
        ),
    )
    drawer = _spawn_with_parts(
        empty_world, Drawer, Scale(x=0.4, y=0.5, z=0.6), {"handle": handle_part}
    )
    assert isinstance(drawer.handle, Handle)
    assert drawer.handle.root.parent_connection.parent is drawer.root
    assert isinstance(drawer.handle.root.parent_connection, FixedConnection)


def test_door_joint_survives_mounting_the_door_as_a_part(empty_world):
    """
    A door swings on its hinge, and mounting the door onto a cabinet must keep that
    hinge, including where the door sits relative to it: a door attached rigidly to the
    cabinet can no longer be opened.
    """
    door_part = Door.get_annotation_specification(
        name="door",
        root_specification=Door.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.03, y=1, z=2)
        ),
        parent_connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            connection_T_child=_hinge_T_door(),
        ),
    )

    cabinet = _spawn_with_parts(
        empty_world, Cabinet, Scale(x=0.5, y=1, z=2), {"doors": door_part}
    )

    [door] = cabinet.doors
    assert door.movable_joint.behaves_like_a_revolute_connection
    assert door.movable_joint.parent is cabinet.root
    np.testing.assert_allclose(
        door.movable_joint.connection_T_child_expression.to_np(),
        _hinge_T_door().to_np(),
    )


def test_drawer_joint_survives_mounting_the_drawer_as_a_part(empty_world):
    """
    A drawer slides on its rails, and mounting the drawer into a cabinet must keep
    them: a drawer attached rigidly to the cabinet can no longer be pulled out.
    """
    drawer_part = Drawer.get_annotation_specification(
        name="drawer",
        root_specification=Drawer.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.4, y=0.5, z=0.6)
        ),
        parent_connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional.X()
            ),
        ),
    )

    cabinet = _spawn_with_parts(
        empty_world, Cabinet, Scale(x=0.5, y=1, z=2), {"drawers": drawer_part}
    )

    [drawer] = cabinet.drawers
    assert drawer.movable_joint.behaves_like_a_prismatic_connection
    assert drawer.movable_joint.parent is cabinet.root


def test_nested_aperture_cuts_geometry(empty_world):
    plain_wall = Wall.get_annotation_specification(
        name="plain_wall",
        root_specification=Wall.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.1, y=2, z=2)
        ),
    ).spawn(world=empty_world)
    plain_shape_count = len(plain_wall.root.collision.shapes)

    aperture_part = Aperture.get_annotation_specification(
        name="hole",
        root_specification=Aperture.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.1, y=0.5, z=0.5)
        ),
    )
    wall = _spawn_with_parts(
        empty_world, Wall, Scale(x=0.1, y=2, z=2), {"apertures": aperture_part}
    )
    assert len(wall.apertures) == 1
    assert isinstance(wall.apertures[0], Aperture)
    # cutting the aperture out of the wall changes its collision geometry
    assert len(wall.root.collision.shapes) != plain_shape_count


def test_nested_list_valued_parts_on_to_many_field(empty_world):
    aperture_a = Aperture.get_annotation_specification(
        name="hole_a",
        root_specification=Aperture.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.1, y=0.5, z=0.5)
        ),
    )
    aperture_a.root_specification.parent_T_self = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=-0.8)
    )
    aperture_b = Aperture.get_annotation_specification(
        name="hole_b",
        root_specification=Aperture.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.1, y=0.5, z=0.5)
        ),
    )
    aperture_b.root_specification.parent_T_self = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=0.8)
    )
    wall = Wall.get_annotation_specification(
        name="wall",
        root_specification=Wall.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.1, y=3, z=3)
        ),
        part_specifications={"apertures": [aperture_a, aperture_b]},
    ).spawn(world=empty_world)
    assert len(wall.apertures) == 2
    assert all(isinstance(aperture, Aperture) for aperture in wall.apertures)


def test_list_value_on_singular_part_field_raises():
    # part_specifications are validated at construction.
    with pytest.raises(PartWholeCardinalityError):
        Drawer.get_annotation_specification(
            name="drawer",
            root_specification=Drawer.get_default_root_kinematic_structure_entity_specification(
                scale=Scale(x=0.4, y=0.5, z=0.6)
            ),
            part_specifications={
                "handle": [
                    Handle.get_annotation_specification(
                        name="h1",
                        root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                            scale=Scale(x=0.1, y=0.05, z=0.05)
                        ),
                    ),
                    Handle.get_annotation_specification(
                        name="h2",
                        root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                            scale=Scale(x=0.1, y=0.05, z=0.05)
                        ),
                    ),
                ]
            },
        )


def test_nested_part_placement_is_relative_to_whole(empty_world):
    handle_part = Handle.get_annotation_specification(
        name="handle",
        root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.1, y=0.05, z=0.05)
        ),
    )
    handle_part.root_specification.parent_T_self = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=0.5)
    )
    drawer = _spawn_with_parts(
        empty_world, Drawer, Scale(x=0.4, y=0.5, z=0.6), {"handle": handle_part}
    )
    drawer_T_handle = empty_world.compute_forward_kinematics(
        root=drawer.root, tip=drawer.handle.root
    )
    np.testing.assert_allclose(
        drawer_T_handle.position.to_np()[:3], [0, 0.5, 0], atol=1e-9
    )


def test_annotation_connection_limits_threaded(empty_world):
    limits = DegreeOfFreedomLimits.from_position_range_and_speed(maximum_speed=1.5)
    spec = Drawer.get_annotation_specification(
        name="drawer",
        root_specification=Drawer.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.4, y=0.5, z=0.6)
        ),
        parent_connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            dof_limits=limits,
        ),
    )
    drawer = spec.spawn(world=empty_world)
    dof_limits = drawer.movable_joint.dof.limits
    assert dof_limits.upper.velocity == 1.5
    assert dof_limits.lower.velocity == -1.5


def test_inert_annotation_kwargs_reach_constructor(empty_world):
    # supporting_surface is a plain (non-part-whole) constructor field, so it is allowed in
    # annotation_kwargs and reaches the constructor unchanged.
    surface = RegionSpecification.box(
        name="surface", scale=Scale(x=1, y=1, z=0.01)
    ).spawn(world=empty_world)
    table = Table.get_annotation_specification(
        name="table",
        root_specification=Table.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=1, y=1, z=0.5)
        ),
        annotation_kwargs={"supporting_surface": surface},
    ).spawn(world=empty_world)
    assert table.supporting_surface is surface


def test_part_whole_field_in_annotation_kwargs_raises():
    # A part-whole relationship field (Drawer.handle) must not be passed via annotation_kwargs;
    # it belongs in part_specifications. This is rejected at spec construction.
    with pytest.raises(PartWholeFieldInAnnotationKwargs):
        Drawer.get_annotation_specification(
            name="drawer",
            root_specification=Drawer.get_default_root_kinematic_structure_entity_specification(
                scale=Scale(x=0.4, y=0.5, z=0.6)
            ),
            annotation_kwargs={
                "handle": Handle.get_annotation_specification(
                    name="handle",
                    root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                        scale=Scale(x=0.1, y=0.05, z=0.05)
                    ),
                )
            },
        )


def test_non_part_whole_field_in_part_specifications_raises():
    # supporting_surface is not a part-whole relationship, so it cannot hold a nested part spec.
    # part_specifications are validated at construction.
    """
    A part specification for a supporting surface, which is not a part, raises.
    """
    with pytest.raises(UnknownSemanticRelationshipField):
        Table.get_annotation_specification(
            name="table",
            root_specification=Table.get_default_root_kinematic_structure_entity_specification(
                scale=Scale(x=1, y=1, z=0.5)
            ),
            part_specifications={
                "supporting_surface": RegionSpecification.box(
                    name="surface", scale=Scale(x=1, y=1, z=0.01)
                )
            },
        )


def test_storage_objects_in_part_specifications_raises():
    # IsStorageSpace.objects is not a part-whole relationship, so spec-based occupants are unsupported.
    """
    A part specification for the objects of a storage space, which are not parts,
    raises.
    """
    with pytest.raises(UnknownSemanticRelationshipField):
        Table.get_annotation_specification(
            name="table",
            root_specification=Table.get_default_root_kinematic_structure_entity_specification(
                scale=Scale(x=1, y=1, z=0.5)
            ),
            part_specifications={
                "objects": [
                    Milk.get_annotation_specification(
                        name="milk",
                        root_specification=Milk.get_default_root_kinematic_structure_entity_specification(
                            scale=Scale(x=0.1, y=0.1, z=0.2)
                        ),
                    )
                ]
            },
        )


def test_complex_spawned_world_is_deepcopyable(empty_world):
    Drawer.get_annotation_specification(
        name="drawer",
        root_specification=Drawer.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.4, y=0.5, z=0.6)
        ),
        parent_connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            connection_T_child=_hinge_T_door(),
        ),
        part_specifications={
            "handle": Handle.get_annotation_specification(
                name="handle",
                root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(x=0.1, y=0.05, z=0.05)
                ),
            ),
        },
    ).spawn(world=empty_world)
    Wall.get_annotation_specification(
        name="wall",
        root_specification=Wall.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.1, y=2, z=2)
        ),
        part_specifications={
            "apertures": Aperture.get_annotation_specification(
                name="hole",
                root_specification=Aperture.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(x=0.1, y=0.5, z=0.5)
                ),
            )
        },
    ).spawn(world=empty_world)
    Milk.get_annotation_specification(
        name="milk",
        root_specification=Milk.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.1, y=0.1, z=0.2)
        ),
    ).spawn(world=empty_world)

    world_copy = copy.deepcopy(empty_world)

    assert world_copy is not empty_world
    assert len(world_copy.kinematic_structure_entities) == len(
        empty_world.kinematic_structure_entities
    )
    assert len(world_copy.connections) == len(empty_world.connections)
    assert len(list(world_copy.semantic_annotations)) == len(
        list(empty_world.semantic_annotations)
    )


def test_nested_composite_matches_manual_construction(empty_world):
    """
    A drawer with its handle built from nested specifications matches one built part by
    part.
    """
    scale = Scale(x=0.4, y=0.5, z=0.6)
    handle_scale = Scale(x=0.1, y=0.05, z=0.05)

    drawer = Drawer.get_annotation_specification(
        name="drawer",
        root_specification=Drawer.get_default_root_kinematic_structure_entity_specification(
            scale=scale
        ),
        parent_connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional.X()
            ),
        ),
        part_specifications={
            "handle": Handle.get_annotation_specification(
                name="handle",
                root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                    scale=handle_scale
                ),
            ),
        },
    ).spawn(world=empty_world)

    assert isinstance(drawer.handle, Handle)
    assert drawer.movable_joint.behaves_like_a_prismatic_connection
    assert drawer.handle.root.parent_connection.parent is drawer.root

    manual_world = _fresh_world()
    with manual_world.modify_world():
        manual_drawer = Drawer.create_with_new_body_in_world(
            name="drawer_manual",
            world=manual_world,
            scale=scale,
            parent_connection_specification=ScrewAxisConnectionSpecification(
                screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                    axis=Vector3Dimensional.X()
                ),
            ),
        )
        manual_handle = Handle.create_with_new_body_in_world(
            name="handle_manual",
            world=manual_world,
            scale=handle_scale,
        )
        manual_drawer.add(part=manual_handle)

    _assert_same_geometry(drawer.root.collision, manual_drawer.root.collision)
    _assert_same_geometry(drawer.handle.root.collision, manual_handle.root.collision)


# %% factory defaults are not shared mutable state
# Factory overrides must not carry shared mutable spatial defaults:
# a Vector3Dimensional default is constructed once at definition time and would
# be aliased by every caller that mutates it.


def _factory_overrides():
    """
    Yield every ``create_with_new_*_in_world`` factory declared on an annotation class,
    as ``(owner, method_name, signature)``.
    """
    roots = [HasRootBody, HasRootRegion]
    annotation_types = {
        subclass for root in roots for subclass in [root, *recursive_subclasses(root)]
    }
    for annotation_type in annotation_types:
        for method_name, method in vars(annotation_type).items():
            if not method_name.startswith("create_with_new_"):
                continue
            yield (
                annotation_type,
                method_name,
                inspect.signature(
                    method.__func__ if isinstance(method, classmethod) else method
                ),
            )


def test_factories_have_no_shared_mutable_spatial_defaults():
    offenders = [
        f"{owner.__name__}.{method_name}({parameter.name})"
        for owner, method_name, signature in _factory_overrides()
        for parameter in signature.parameters.values()
        if isinstance(parameter.default, (Vector3Dimensional, Point3Dimensional, Scale))
    ]
    assert not offenders, f"shared mutable defaults: {offenders}"


# %% default geometry builders take a connection
# The per-class default geometry builders take a connection just like
# BodySpecification's own builders do.


@pytest.mark.parametrize(
    "annotation_type, builder_name",
    [
        (Milk, "get_default_root_kinematic_structure_entity_specification"),
        (Drawer, "get_default_root_kinematic_structure_entity_specification"),
        (Handle, "get_default_root_kinematic_structure_entity_specification"),
        (Aperture, "get_default_root_kinematic_structure_entity_specification"),
    ],
)
def test_default_geometry_builder_takes_a_connection(annotation_type, builder_name):
    # Without this, custom geometry would force the connection to be assigned afterwards.
    specification = getattr(annotation_type, builder_name)(
        name="entity",
        scale=Scale(x=0.1, y=0.1, z=0.1),
        connection_specification=Connection6DoFSpecification(),
    )
    assert isinstance(
        specification.connection_specification, Connection6DoFSpecification
    )


def test_custom_geometry_and_connection_build_in_one_expression(empty_world):
    annotation = Handle.get_annotation_specification(
        name="handle",
        root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.1, y=0.05, z=0.05),
            connection_specification=Connection6DoFSpecification(),
            thickness=0.01,
        ),
    ).spawn(world=empty_world)
    assert isinstance(annotation.root.parent_connection, Connection6DoF)


# %% door entry way as a nested part
# A door's entry way is declared on the door's default specification and mounted
# through the part-whole `add`. It is coextensive with the door leaf, so mounting it
# must not cut the door; mounting the same instance onto a wall must still cut.


def test_entry_way_matches_custom_door_geometry(empty_world):
    # The entry way is coextensive with the door leaf, so a door built from custom
    # geometry must get an entry way sized from that geometry rather than from the
    # type's default scale.
    with empty_world.modify_world():
        door = Door.get_annotation_specification(
            name="door",
            root_specification=Door.get_default_root_kinematic_structure_entity_specification(
                scale=Scale(x=0.05, y=2.0, z=2.5)
            ),
        ).spawn(world=empty_world)
    door_scale = door.root.collision.scale
    entry_way_scale = door.entry_way.root.area.scale
    assert (entry_way_scale.x, entry_way_scale.y, entry_way_scale.z) == pytest.approx(
        (door_scale.x, door_scale.y, door_scale.z)
    )


def test_door_keeps_geometry_when_entry_way_is_mounted(empty_world):
    scale = Scale(x=0.03, y=1, z=2)
    with empty_world.modify_world():
        door = Door.create_with_new_body_in_world(
            name="door", world=empty_world, scale=scale
        )
    assert len(door.root.collision.shapes) > 0
    expected = Door.get_default_root_kinematic_structure_entity_specification(
        name="door", scale=scale
    ).to_domain_object()
    _assert_same_geometry(expected.collision, door.root.collision)


def test_entry_way_still_cuts_a_wall(empty_world):
    """
    Adding a door entry way to a wall as a part still cuts the wall geometry.
    """
    with empty_world.modify_world():
        wall = Wall.create_with_new_body_in_world(
            name="wall", world=empty_world, scale=Scale(x=0.1, y=4, z=3)
        )
        door = Door.create_with_new_body_in_world(
            name="door", world=empty_world, scale=Scale(x=0.03, y=1, z=2)
        )
    shape_count_before = len(wall.root.collision.shapes)

    with empty_world.modify_world():
        wall.add(part=door.entry_way)

    assert door.entry_way in wall.apertures
    assert len(wall.root.collision.shapes) != shape_count_before
    assert door.entry_way.root.parent_connection.parent is wall.root


def test_door_spawns_its_entry_way_as_a_part(empty_world):
    with empty_world.modify_world():
        door = Door.create_with_new_body_in_world(name="door", world=empty_world)
    assert isinstance(door.entry_way, EntryWay)
    assert (
        door.entry_way.root.parent_connection.parent
        is door.root.parent_kinematic_structure_entity
    )
    assert isinstance(door.entry_way.root.parent_connection, FixedConnection)
    assert door.entry_way in empty_world.get_semantic_annotations_by_type(
        semantic_annotation_type=EntryWay
    )


def _door_on_hinge(world: World, name: str) -> Door:
    """
    Spawn a door that swings about a hinge on its edge, at the root of ``world``.
    """
    return Door.get_annotation_specification(
        name=name,
        root_specification=Door.get_default_root_kinematic_structure_entity_specification(),
        parent_connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            connection_T_child=_hinge_T_door(),
        ),
    ).spawn(world=world)


def test_entry_way_stays_in_place_when_the_door_swings(empty_world):
    """
    The entry way is the passage the door covers, so opening the door must leave it
    where it is.
    """
    door = _door_on_hinge(empty_world, "door")
    world_T_entry_way_closed = door.entry_way.root.global_transform.to_np()

    door.movable_joint.position = np.pi / 2
    empty_world.update_forward_kinematics()

    np.testing.assert_allclose(
        door.entry_way.root.global_transform.to_np(), world_T_entry_way_closed
    )


def test_entry_way_follows_the_door_mounted_on_a_cabinet(empty_world):
    door = _door_on_hinge(empty_world, "door")
    cabinet = Cabinet.create_with_new_body_in_world(
        name="cabinet", world=empty_world, scale=Scale(x=0.5, y=1, z=2)
    )

    with empty_world.modify_world():
        cabinet.add(part=door)

    assert door.entry_way.root.parent_kinematic_structure_entity is cabinet.root


def test_entry_way_cut_into_a_wall_stays_in_the_wall_when_the_door_is_mounted(
    empty_world,
):
    door = _door_on_hinge(empty_world, "door")
    wall = Wall.create_with_new_body_in_world(
        name="wall", world=empty_world, scale=Scale(x=0.1, y=4, z=3)
    )
    cabinet = Cabinet.create_with_new_body_in_world(
        name="cabinet", world=empty_world, scale=Scale(x=0.5, y=1, z=2)
    )
    with empty_world.modify_world():
        wall.add(part=door.entry_way)

    with empty_world.modify_world():
        cabinet.add(part=door)

    assert door.entry_way.root.parent_kinematic_structure_entity is wall.root


def test_entry_way_stays_in_place_when_a_sliding_door_opens(empty_world):
    door = Door.get_annotation_specification(
        name="door",
        root_specification=Door.get_default_root_kinematic_structure_entity_specification(),
        parent_connection_specification=ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3Dimensional.Y()
            ),
            dof_limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=0.0, upper_position=1.0
            ),
        ),
    ).spawn(world=empty_world)
    world_T_entry_way_closed = door.entry_way.root.global_transform.to_np()

    door.movable_joint.position = 1.0
    empty_world.update_forward_kinematics()

    np.testing.assert_allclose(
        door.entry_way.root.global_transform.to_np(), world_T_entry_way_closed
    )


def test_mounting_a_door_carries_its_handle_and_entry_way_along(empty_world):
    door = _door_on_hinge(empty_world, "door")
    handle = Handle.create_with_new_body_in_world(name="handle", world=empty_world)
    elevator = Elevator.create_with_new_body_in_world(
        name="elevator", world=empty_world, scale=Scale(x=2, y=2, z=2)
    )
    with empty_world.modify_world():
        door.add(part=handle)

    with empty_world.modify_world():
        elevator.add(part=door)

    elevator_branch = empty_world.get_kinematic_structure_entities_of_branch(
        root=elevator.root
    )
    assert door.handle.root in elevator_branch
    assert door.entry_way.root in elevator_branch


def test_entry_way_is_coextensive_with_the_door_leaf(empty_world):
    with empty_world.modify_world():
        door = Door.create_with_new_body_in_world(
            name="door", world=empty_world, scale=Scale(x=0.03, y=1, z=2)
        )
    np.testing.assert_allclose(
        door.entry_way.root.area.combined_mesh.bounds,
        door.root.collision.combined_mesh.bounds,
    )


def test_entry_way_geometry_is_translucent_white(empty_world):
    with empty_world.modify_world():
        door = Door.create_with_new_body_in_world(name="door", world=empty_world)
    assert door.entry_way.root.area[0].color == Color.from_red_green_blue(
        red=1.0, green=1.0, blue=1.0, opacity=0.2
    )


def test_entry_way_is_named_after_the_door(empty_world):
    with empty_world.modify_world():
        door = Door.create_with_new_body_in_world(name="door", world=empty_world)
    assert door.entry_way.name == PrefixedName(name="door_entry_way")


def test_door_default_specification_declares_the_entry_way_part():
    specification = Door.get_annotation_specification(
        name="door",
        root_specification=Door.get_default_root_kinematic_structure_entity_specification(),
    )
    [entry_way_binding] = [
        binding
        for binding in specification.part_bindings
        if binding.field_name == "entry_way"
    ]
    [entry_way_specification] = entry_way_binding.specifications
    assert entry_way_specification.semantic_annotation_type is EntryWay


def test_caller_supplied_entry_way_specification_replaces_the_default(empty_world):
    custom = EntryWay.get_annotation_specification(
        name="custom",
        root_specification=EntryWay.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.03, y=0.5, z=1)
        ),
    )
    door = Door.get_annotation_specification(
        name="door",
        root_specification=Door.get_default_root_kinematic_structure_entity_specification(),
        part_specifications={"entry_way": custom},
    ).spawn(world=empty_world)
    assert door.entry_way.name == PrefixedName(name="custom")
    assert (
        len(
            empty_world.get_semantic_annotations_by_type(
                semantic_annotation_type=EntryWay
            )
        )
        == 1
    )


def test_caller_supplied_parts_survive_entry_way_injection(empty_world):
    handle_part = Handle.get_annotation_specification(
        name="handle",
        root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.1, y=0.05, z=0.05)
        ),
    )
    door = Door.get_annotation_specification(
        name="door",
        root_specification=Door.get_default_root_kinematic_structure_entity_specification(),
        part_specifications={"handle": handle_part},
    ).spawn(world=empty_world)
    assert isinstance(door.handle, Handle)
    assert isinstance(door.entry_way, EntryWay)


def test_entry_way_in_annotation_kwargs_raises():
    with pytest.raises(PartWholeFieldInAnnotationKwargs):
        Door.get_annotation_specification(
            name="door",
            root_specification=Door.get_default_root_kinematic_structure_entity_specification(),
            annotation_kwargs={"entry_way": None},
        )


def test_door_with_type_spawns_an_entry_way(empty_world):
    with empty_world.modify_world():
        door = DoorWithType.create_with_new_body_in_world(
            name="typed_door", world=empty_world
        )
    assert isinstance(door.entry_way, EntryWay)


def test_only_aperture_fields_remove_geometry_from_the_whole():
    # The cut is declared by the relationship, not by the part's type: the same EntryWay
    # cuts a wall it is mounted into but not the door it belongs to.
    apertures = IsPartWholeRelationship.of_field(
        clazz=HasApertures, field_name="apertures"
    )
    entry_way = IsPartWholeRelationship.of_field(clazz=Door, field_name="entry_way")
    assert apertures.removes_part_geometry_from_whole
    assert not entry_way.removes_part_geometry_from_whole


def test_aperture_default_annotation_specification_without_scale_uses_default_scale(
    empty_world,
):
    # Aperture overrides get_default_root_kinematic_structure_entity_specification to fall back to Scale()
    # where the base yields a geometry-less spec; dispatch must reach that override.
    annotation = Aperture.get_annotation_specification(
        name="aperture",
        root_specification=Aperture.get_default_root_kinematic_structure_entity_specification(),
    ).spawn(world=empty_world)
    expected = Aperture.get_default_root_kinematic_structure_entity_specification(
        name="aperture", scale=Scale()
    ).to_domain_object()
    _assert_same_geometry(expected.area, annotation.root.area)


# %% specification persistence
# A specification that survives a database round trip must still describe the same
# annotation, otherwise persisting one silently loses its geometry and its parts.


def _drawer_specification_with_handle() -> SemanticAnnotationWithRootSpecification:
    return Drawer.get_annotation_specification(
        name="drawer",
        root_specification=Drawer.get_default_root_kinematic_structure_entity_specification(
            scale=Scale(x=0.2, y=0.3, z=0.2)
        ),
        part_specifications={
            "handle": Handle.get_annotation_specification(
                name="handle",
                root_specification=Handle.get_default_root_kinematic_structure_entity_specification(
                    scale=Scale(x=0.1, y=0.05, z=0.05)
                ),
            )
        },
    )


def test_part_bindings_survive_orm_round_trip():
    # The parts a specification declares are part of what is persisted: the annotation
    # type and the part-whole fields the parts were bound to come back unchanged.
    reconstructed = to_data_access_object(
        source_object=_drawer_specification_with_handle()
    ).from_data_access_object()

    assert reconstructed.semantic_annotation_type is Drawer
    assert [binding.field_name for binding in reconstructed.part_bindings] == ["handle"]


def test_annotation_specification_survives_orm_round_trip(empty_world):
    reconstructed = to_data_access_object(
        source_object=_drawer_specification_with_handle()
    ).from_data_access_object()

    drawer = reconstructed.spawn(world=empty_world)
    assert isinstance(drawer, Drawer)
    assert isinstance(drawer.handle, Handle)
    assert len(drawer.root.collision.shapes) > 0
