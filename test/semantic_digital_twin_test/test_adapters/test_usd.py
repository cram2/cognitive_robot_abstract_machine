"""
Tests of the USD parsers: joints, component scenes, shapes, materials and triangulation
of USD stages built in memory.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image
from trimesh.visual.color import linear_to_srgb
from typing_extensions import Any

from krrood_image.color import Color

from semantic_digital_twin.adapters.usd.exceptions import (
    ScaledArticulatedUSDComponentError,
    UnsupportedUSDGeometryTypeError,
    UnreadUSDPhysicsJointsError,
    UnsupportedUSDPhysicsJointTypeError,
    USDJointChildIsComponentError,
    USDJointLinkOutsideComponentError,
    USDPhysicsJointMissingChildBodyError,
)
from semantic_digital_twin.adapters.usd.parser import (
    FlatDiffuseColor,
    OmniGlassInput,
    OmniPBRInput,
    PreviewSurfaceInput,
    ShaderInput,
    TexturedDiffuseColor,
    UnstatedDiffuseColor,
    USDComponentParser,
    USDParser,
    USDMeshShapeBuilder,
    USDRenderContext,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.usd_semantics import USDSemanticLabels
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import (
    Box,
    Cylinder,
    Mesh,
    Sphere,
)
from semantic_digital_twin.world_description.world_entity import Body

from .usd_stages import (
    PXR_AVAILABLE,
    USD_SEMANTICS_AVAILABLE,
    build_component_scene_stage,
    build_component_scene_stage_with_a_joint_into_another_component,
    build_component_scene_stage_with_a_joint_moving_its_component,
    build_component_scene_stage_with_a_scaled_articulated_component,
    build_component_scene_stage_with_an_articulated_component,
    build_component_scene_stage_with_an_instanceable_component,
    build_component_scene_stage_without_a_default_prim,
    build_jointless_stage_with_a_default_prim,
    build_jointless_stage_with_a_mesh_without_surface_area,
    build_jointless_stage_with_multiple_top_level_prims,
    build_jointless_stage_with_posed_top_level_prims,
    build_jointless_stage_with_unsupported_geometry,
    build_single_joint_stage,
    build_single_joint_stage_with_mass,
    build_single_joint_stage_with_semantic_labels,
    build_stage_with_ambiguous_root_and_a_joint,
    build_stage_with_joint_missing_body1,
    build_stage_with_mesh_targeted_body0,
    build_stage_with_primitive_shapes,
    build_stage_with_scaled_mesh,
    build_stage_with_a_face_varying_uv_seam,
    build_stage_with_a_quad_bound_to_a_preview_surface,
    build_stage_with_a_quad_bound_to_a_material_definition_language_shader,
    build_stage_with_textured_mesh,
    build_stage_with_two_material_subsets,
)

if PXR_AVAILABLE:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

if USD_SEMANTICS_AVAILABLE:
    from pxr import UsdSemantics

pytestmark = pytest.mark.skipif(
    not PXR_AVAILABLE, reason="usd-core (pxr) not installed"
)


def parse(stage) -> World:
    return USDParser(stage=stage, prefix="object").create_world()


# %% joints


def test_parse_connects_a_revolute_joint():
    stage = build_single_joint_stage("RevoluteJoint")
    world = parse(stage)

    assert len(world.bodies) == 2  # root + child
    [connection] = world.connections
    assert connection.behaves_like_a_revolute_connection


def test_parse_connects_a_prismatic_joint():
    stage = build_single_joint_stage("PrismaticJoint")
    world = parse(stage)

    [connection] = world.connections
    assert connection.behaves_like_a_prismatic_connection


def test_parse_connects_a_fixed_joint():
    stage = build_single_joint_stage("FixedJoint")
    world = parse(stage)

    [connection] = world.connections
    assert isinstance(connection, FixedConnection)


def test_parse_inverts_the_joints_local_pos1_into_connection_t_child():
    # UsdPhysics.Joint documents localPos1/localRot1 as the joint frame's pose relative
    # to body1 (child_T_connection) - the inverse of what Connection needs
    # (connection_T_child). A pure translation makes a missing inversion visible as a
    # sign flip: authoring local_pos1=(1, 0, 0) must place the child's own origin at
    # (-1, 0, 0) relative to the connection frame, not (1, 0, 0).
    stage = build_single_joint_stage("FixedJoint", local_pos1=(1.0, 0.0, 0.0))
    world = parse(stage)

    [connection] = world.connections
    translation = connection.connection_T_child_expression.to_np()[:3, 3]
    np.testing.assert_allclose(translation, [-1.0, 0.0, 0.0], atol=1e-6)


def test_parse_raises_on_an_unsupported_joint_type_instead_of_building_an_incomplete_world():
    # An unrecognized joint type name must not be silently skipped like a non-joint
    # prim would be, or a stage using only unsupported joints builds a World with no
    # bodies but the root - not an error, just quietly missing every link.
    stage = build_single_joint_stage("SphericalJoint")

    with pytest.raises(UnsupportedUSDPhysicsJointTypeError) as excinfo:
        parse(stage)

    assert excinfo.value.joint_type == "PhysicsSphericalJoint"


def test_parse_swaps_inverted_revolute_limits():
    # Seen on a real ArtVIP object (one blade of a pair of scissors): the USD data
    # itself authors lower > upper.
    stage = build_single_joint_stage("RevoluteJoint", lower_limit=30.0, upper_limit=0.0)
    world = parse(stage)

    [connection] = world.connections
    assert connection.raw_dof.limits.lower.position == pytest.approx(0.0)
    assert connection.raw_dof.limits.upper.position == pytest.approx(math.radians(30.0))


def test_parse_resolves_a_mesh_targeted_body0_to_its_enclosing_link():
    # body0 pointing directly at a link's mesh prim (rather than its enclosing Xform)
    # must not create a second, disconnected Body for the same physical link.
    stage = build_stage_with_mesh_targeted_body0()
    world = parse(stage)

    assert len(world.bodies) == 3  # root + carcass + handle
    assert world.root is not None


def test_parse_raises_on_a_joint_with_no_body1_target():
    stage = build_stage_with_joint_missing_body1()

    with pytest.raises(USDPhysicsJointMissingChildBodyError) as excinfo:
        parse(stage)

    assert excinfo.value.joint_path == "/object/joint"


# %% joint-less stages


def test_parse_builds_a_single_body_world_for_a_stage_without_joints():
    stage = build_jointless_stage_with_a_default_prim()
    world = parse(stage)

    assert len(world.bodies) == 1
    assert len(world.connections) == 0
    assert len(world.root.visual.shapes) == 1


def test_parse_connects_a_joint_to_a_synthetic_root_with_an_ambiguous_root_prim():
    # A joint's unset body0 never depended on the stage having an identifiable root
    # prim: it works the same against a synthetic root as against a real one.
    stage = build_stage_with_ambiguous_root_and_a_joint()
    world = parse(stage)

    [connection] = world.connections
    assert isinstance(connection, FixedConnection)
    assert connection.parent is world.root


def test_parse_attaches_multiple_top_level_prims_to_a_synthetic_root():
    # A joint-less stage's ambiguous root is not an error the way one with a joint
    # graph to name is: each top-level prim becomes its own freely posable body instead.
    stage = build_jointless_stage_with_multiple_top_level_prims()
    world = parse(stage)

    assert len(world.bodies) == 3  # synthetic root + object_a + object_b
    non_root_bodies = [body for body in world.bodies if body is not world.root]
    assert {body.name.name for body in non_root_bodies} == {"object_a", "object_b"}
    for body in non_root_bodies:
        assert len(body.visual.shapes) == 1

    [connection_a, connection_b] = world.connections
    assert isinstance(connection_a, Connection6DoF)
    assert isinstance(connection_b, Connection6DoF)
    assert connection_a.parent is world.root
    assert connection_b.parent is world.root


def test_parse_places_a_top_level_prim_at_its_authored_pose():
    """
    A top-level prim's body sits at the prim's authored translation and rotation.
    """
    world = parse(build_jointless_stage_with_posed_top_level_prims())

    [body] = [body for body in world.bodies if body.name.name == "object_a"]
    root_T_body = world.compute_forward_kinematics_np(root=world.root, tip=body)

    np.testing.assert_allclose(root_T_body[:3, 3], [2.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(
        root_T_body[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-6
    )


def test_parse_keeps_a_top_level_prims_scale_in_its_shapes():
    """
    A top-level prim's authored scale stays in its shapes, since a body frame has none.
    """
    world = parse(build_jointless_stage_with_posed_top_level_prims())

    [body] = [body for body in world.bodies if body.name.name == "object_a"]
    [mesh] = body.visual.shapes

    np.testing.assert_allclose(
        mesh.unscaled_mesh.vertices.max(axis=0), [2.0, 1.0, 0.0], atol=1e-6
    )


def test_parse_raises_on_unsupported_geometry_instead_of_silently_dropping_it():
    # A Cone prim is a UsdGeom.Gprim this parser does not build a Shape for - it must
    # not be silently skipped like a non-geometry Xform/Scope/Camera prim would be, or
    # a stage using it builds a World quietly missing that piece of geometry.
    stage = build_jointless_stage_with_unsupported_geometry()

    with pytest.raises(UnsupportedUSDGeometryTypeError) as excinfo:
        parse(stage)

    assert excinfo.value.geometry_type == "Cone"


def test_parse_leaves_out_a_mesh_without_surface_area():
    """
    A mesh whose triangles enclose no area has nothing to show or collide with, so it
    gets no shape.
    """
    world = parse(build_jointless_stage_with_a_mesh_without_surface_area())

    [shape] = world.root.collision.shapes
    np.testing.assert_allclose(
        shape.mesh.vertices.max(axis=0), [1.0, 1.0, 0.0], atol=1e-6
    )


# %% component scenes


def parse_components(stage: Usd.Stage) -> World:
    """
    :param stage: The scene to parse.
    :return: The world :class:`USDComponentParser` builds from ``stage``.
    """
    return USDComponentParser(stage=stage, prefix="scene").create_world()


def component_body(world: World, name: str) -> Body:
    """
    :param world: The world to search.
    :param name: The body's name without its prefix.
    :return: The one body of ``world`` with that name.
    """
    [body] = [body for body in world.bodies if body.name.name == name]
    return body


def test_component_parser_builds_one_body_per_component():
    """
    Every component becomes its own body, attached to the root by a 6-DoF connection.
    """
    world = parse_components(build_component_scene_stage())

    non_root_bodies = [body for body in world.bodies if body is not world.root]
    assert {body.name.name for body in non_root_bodies} == {
        "chairs/chair_0",
        "chairs/chair_1",
    }
    assert world.root.name.name == "scene"
    assert all(
        isinstance(connection, Connection6DoF) for connection in world.connections
    )
    assert all(connection.parent is world.root for connection in world.connections)


def test_component_parser_places_a_component_at_its_authored_pose():
    """
    A component's body sits at the component's authored translation and rotation.
    """
    world = parse_components(build_component_scene_stage())

    root_T_chair = world.compute_forward_kinematics_np(
        root=world.root, tip=component_body(world, "chairs/chair_0")
    )

    np.testing.assert_allclose(root_T_chair[:3, 3], [2.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(
        root_T_chair[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-6
    )


def test_component_parser_keeps_a_components_scale_in_its_shapes():
    """
    A component's authored scale stays in its shapes, since a body frame has none.
    """
    world = parse_components(build_component_scene_stage())

    [mesh] = component_body(world, "chairs/chair_0").visual.shapes

    np.testing.assert_allclose(
        mesh.unscaled_mesh.vertices.max(axis=0), [2.0, 1.0, 0.0], atol=1e-6
    )


def test_component_parser_gives_geometry_outside_every_component_to_the_root():
    """
    Geometry outside every component becomes a shape of the root body.
    """
    world = parse_components(build_component_scene_stage())

    [floor] = world.root.visual.shapes

    np.testing.assert_allclose(
        floor.unscaled_mesh.vertices.max(axis=0), [5.0, 5.0, 0.0], atol=1e-6
    )


def test_component_parser_names_the_root_after_the_prefix_without_a_default_prim():
    """
    Without a root prim, the root body takes the prefix and components their full path.
    """
    world = parse_components(build_component_scene_stage_without_a_default_prim())

    assert world.root.name.name == "scene"
    assert {body.name.name for body in world.bodies if body is not world.root} == {
        "chair_0",
        "chair_1",
    }


def test_component_parser_raises_on_physics_joints_outside_every_component():
    """
    A stage with physics joints outside every component is rejected instead of parsed as
    rigid objects.
    """
    stage = build_single_joint_stage("FixedJoint")

    with pytest.raises(UnreadUSDPhysicsJointsError) as excinfo:
        parse_components(stage)

    assert excinfo.value.joint_paths == ["/object/joint"]


def test_component_parser_connects_a_link_inside_a_component_to_the_component():
    """
    A physics joint inside a component connects its link to the component's body.
    """
    world = parse_components(
        build_component_scene_stage_with_an_articulated_component()
    )
    cabinet = component_body(world, "cabinet")
    door = component_body(world, "cabinet/door")

    [door_connection] = [
        connection for connection in world.connections if connection.child is door
    ]
    assert door_connection.behaves_like_a_revolute_connection
    assert door_connection.parent is cabinet


def test_component_parser_places_a_link_inside_a_component_where_its_joint_puts_it():
    """
    A component's link sits where its joint puts it relative to the component.
    """
    world = parse_components(
        build_component_scene_stage_with_an_articulated_component()
    )

    root_T_door = world.compute_forward_kinematics_np(
        root=world.root, tip=component_body(world, "cabinet/door")
    )

    np.testing.assert_allclose(root_T_door[:3, 3], [3.0, 0.0, 0.0], atol=1e-6)


def test_component_parser_keeps_the_geometry_of_a_link_out_of_its_component():
    """
    The component's body holds its own geometry and its link's body the link's.
    """
    world = parse_components(
        build_component_scene_stage_with_an_articulated_component()
    )

    assert len(component_body(world, "cabinet").visual.shapes) == 1
    assert len(component_body(world, "cabinet/door").visual.shapes) == 1


def test_component_parser_keeps_a_component_without_joints_free_next_to_one_with():
    """
    A component without joints stays attached to the root by a 6-DoF connection when
    another component of the scene has joints.
    """
    world = parse_components(
        build_component_scene_stage_with_an_articulated_component()
    )
    chair = component_body(world, "chair")

    [chair_connection] = [
        connection for connection in world.connections if connection.child is chair
    ]
    assert isinstance(chair_connection, Connection6DoF)
    assert chair_connection.parent is world.root


def test_component_parser_raises_on_a_joint_inside_a_scaled_component():
    """
    A component with joints whose links are scaled is rejected, since the joints'
    offsets would not scale with them.
    """
    with pytest.raises(ScaledArticulatedUSDComponentError) as excinfo:
        parse_components(
            build_component_scene_stage_with_a_scaled_articulated_component()
        )

    assert excinfo.value.joint_path == "/scene/cabinet/door_joint"
    assert excinfo.value.scaled_prim_path == "/scene/cabinet"


def test_component_parser_raises_on_a_joint_whose_child_is_its_component():
    """
    A joint whose ``body1`` is its own component is rejected, since the component is
    already attached to the root.
    """
    with pytest.raises(USDJointChildIsComponentError) as excinfo:
        parse_components(
            build_component_scene_stage_with_a_joint_moving_its_component()
        )

    assert excinfo.value.joint_path == "/scene/cabinet/door_joint"
    assert excinfo.value.component_path == "/scene/cabinet"


def test_component_parser_raises_on_a_joint_connecting_a_link_of_another_component():
    """
    A joint inside one component that targets a link outside it is rejected.
    """
    with pytest.raises(USDJointLinkOutsideComponentError) as excinfo:
        parse_components(
            build_component_scene_stage_with_a_joint_into_another_component()
        )

    assert excinfo.value.joint_path == "/scene/cabinet/door_joint"
    assert excinfo.value.component_path == "/scene/cabinet"
    assert excinfo.value.link_path == "/scene/chair"


def test_component_parser_reads_the_geometry_of_an_instanceable_component():
    """
    The geometry of a component placed as an instance of an instanceable prim becomes
    the shapes of its body.
    """
    world = parse_components(
        build_component_scene_stage_with_an_instanceable_component()
    )

    [mesh] = component_body(world, "chair_0").visual.shapes

    np.testing.assert_allclose(
        mesh.unscaled_mesh.vertices.max(axis=0), [1.0, 1.0, 0.0], atol=1e-6
    )


@pytest.mark.skipif(
    not USD_SEMANTICS_AVAILABLE, reason="UsdSemantics not available in this usd-core"
)
def test_component_parser_attaches_a_components_semantic_labels_to_its_body():
    """
    Semantic labels authored on a component annotate the component's body.
    """
    stage = build_component_scene_stage()
    chair_prim = stage.GetPrimAtPath("/scene/chairs/chair_0")
    UsdSemantics.LabelsAPI.Apply(chair_prim, "class").CreateLabelsAttr().Set(["chair"])
    world = parse_components(stage)

    [annotation] = [
        annotation
        for annotation in world.semantic_annotations
        if isinstance(annotation, USDSemanticLabels)
    ]
    assert annotation.root is component_body(world, "chairs/chair_0")
    assert annotation.labels == ["chair"]


# %% shapes


def test_create_mesh_shape_applies_a_non_uniform_scale():
    """
    A mesh under a non-uniformly scaled ``Xform`` keeps that scale in its vertices.
    """
    stage = build_stage_with_scaled_mesh(scale=(2.0, 3.0, 4.0))
    mesh_prim = stage.GetPrimAtPath("/object/scaled/mesh")

    [shape] = USDMeshShapeBuilder(prim=mesh_prim, link_to_world=Gf.Matrix4d(1)).build()

    vertices = shape.unscaled_mesh.vertices
    np.testing.assert_allclose(vertices.max(axis=0), [2.0, 3.0, 0.0], atol=1e-5)


def test_parse_builds_a_box_for_a_cube_prim():
    stage = build_stage_with_primitive_shapes(cube_scale=(1.0, 2.0, 3.0))
    world = parse(stage)

    [box] = [shape for shape in world.root.visual.shapes if isinstance(shape, Box)]
    np.testing.assert_allclose([box.scale.x, box.scale.y, box.scale.z], [2.0, 4.0, 6.0])


def test_parse_builds_a_sphere_for_a_sphere_prim():
    stage = build_stage_with_primitive_shapes()
    world = parse(stage)

    [sphere] = [
        shape for shape in world.root.visual.shapes if isinstance(shape, Sphere)
    ]
    assert sphere.radius == pytest.approx(0.5)


def test_parse_builds_a_cylinder_for_a_z_axis_cylinder_prim():
    stage = build_stage_with_primitive_shapes(cylinder_axis="Z")
    world = parse(stage)

    [cylinder] = [
        shape for shape in world.root.visual.shapes if isinstance(shape, Cylinder)
    ]
    assert cylinder.width == pytest.approx(1.0)
    assert cylinder.height == pytest.approx(2.0)


def test_parse_aligns_an_x_axis_cylinder_prim_to_the_shapes_local_z_axis():
    stage = build_stage_with_primitive_shapes(cylinder_axis="X")
    world = parse(stage)

    [cylinder] = [
        shape for shape in world.root.visual.shapes if isinstance(shape, Cylinder)
    ]
    rotation = cylinder.origin.to_np()[:3, :3]
    local_z_in_link_frame = rotation @ np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(local_z_in_link_frame, [1.0, 0.0, 0.0], atol=1e-6)


def test_parse_applies_scale_along_the_cylinders_own_axis_not_the_shapes():
    # scale is authored in the prim's own local axes, unaffected by the alignment
    # rotation that reorients an X/Y-axis cylinder to the shape's local Z: for an
    # X-axis cylinder, scale[0] is height and scale[1]/scale[2] are radial, not
    # scale[2]/scale[0:2] as for the default Z-axis case.
    stage = build_stage_with_primitive_shapes(
        cylinder_axis="X", cylinder_scale=(5.0, 1.0, 1.0)
    )
    world = parse(stage)

    [cylinder] = [
        shape for shape in world.root.visual.shapes if isinstance(shape, Cylinder)
    ]
    assert cylinder.height == pytest.approx(2.0 * 5.0)
    assert cylinder.width == pytest.approx(1.0)


# %% inertials


def test_parse_inertial_reads_mass_api_properties():
    stage = build_single_joint_stage_with_mass(
        mass=2.0, center_of_mass=(0.1, 0.2, 0.3), diagonal_inertia=(1.0, 2.0, 3.0)
    )
    link_prim = stage.GetPrimAtPath("/object/child")
    body = Body(name=PrefixedName(name="test_body"))

    inertial = USDParser._parse_inertial(link_prim=link_prim, body=body)

    assert inertial is not None
    assert inertial.mass == pytest.approx(2.0)
    np.testing.assert_allclose(
        inertial.center_of_mass.to_np()[:3], [0.1, 0.2, 0.3], atol=1e-6
    )


def test_parse_inertial_is_none_without_mass_api():
    stage = build_single_joint_stage("FixedJoint")
    link_prim = stage.GetPrimAtPath("/object/child")
    body = Body(name=PrefixedName(name="test_body"))

    assert USDParser._parse_inertial(link_prim=link_prim, body=body) is None


def test_parse_sets_body_inertial_from_mass_api():
    stage = build_single_joint_stage_with_mass(mass=2.0)
    world = parse(stage)

    [child] = [body for body in world.bodies if body is not world.root]
    assert child.inertial.mass == pytest.approx(2.0)


# %% semantics


@pytest.mark.skipif(
    not USD_SEMANTICS_AVAILABLE, reason="UsdSemantics not available in this usd-core"
)
def test_read_semantic_labels_reads_every_taxonomy():
    stage = build_single_joint_stage_with_semantic_labels()
    link_prim = stage.GetPrimAtPath("/object/child")

    labels_by_taxonomy = USDParser._read_semantic_labels(prim=link_prim)

    assert labels_by_taxonomy == {
        "class": ["chair", "furniture"],
        "category": ["seating"],
    }


def test_read_semantic_labels_is_empty_without_any_applied():
    stage = build_single_joint_stage("FixedJoint")
    link_prim = stage.GetPrimAtPath("/object/child")

    assert USDParser._read_semantic_labels(prim=link_prim) == {}


@pytest.mark.skipif(
    not USD_SEMANTICS_AVAILABLE, reason="UsdSemantics not available in this usd-core"
)
def test_parse_attaches_one_usd_semantic_labels_annotation_per_taxonomy():
    stage = build_single_joint_stage_with_semantic_labels()
    world = parse(stage)

    [child] = [body for body in world.bodies if body is not world.root]
    annotations = [
        annotation
        for annotation in world.semantic_annotations
        if isinstance(annotation, USDSemanticLabels)
    ]
    labels_by_taxonomy = {
        annotation.taxonomy: annotation.labels for annotation in annotations
    }
    assert all(annotation.root is child for annotation in annotations)
    assert labels_by_taxonomy == {
        "class": ["chair", "furniture"],
        "category": ["seating"],
    }


def test_parse_attaches_no_annotation_for_an_unlabelled_body():
    stage = build_single_joint_stage("FixedJoint")
    world = parse(stage)

    assert not any(
        isinstance(annotation, USDSemanticLabels)
        for annotation in world.semantic_annotations
    )


# %% materials


@pytest.fixture
def texture_file(tmp_path):
    path = tmp_path / "wood.png"
    Image.new("RGB", (2, 2), color=(120, 80, 40)).save(path)
    return str(path)


def test_diffuse_color_resolves_the_bound_texture(texture_file):
    stage = build_stage_with_textured_mesh(texture_file)
    mesh_prim = stage.GetPrimAtPath("/object/mesh")

    diffuse_color = USDMeshShapeBuilder._diffuse_color(mesh_prim=mesh_prim)

    assert diffuse_color == TexturedDiffuseColor(texture_file_path=texture_file)


def test_diffuse_color_is_unstated_without_a_bound_material(texture_file):
    stage = build_stage_with_textured_mesh(texture_file)
    unbound_mesh_prim = stage.DefinePrim("/object/unbound_mesh", "Mesh")

    diffuse_color = USDMeshShapeBuilder._diffuse_color(mesh_prim=unbound_mesh_prim)

    assert diffuse_color == UnstatedDiffuseColor()


def test_uv_coordinates_reads_the_per_point_st_primvar(texture_file):
    stage = build_stage_with_textured_mesh(texture_file)
    mesh_prim = stage.GetPrimAtPath("/object/mesh")

    uv = USDMeshShapeBuilder._uv_coordinates(mesh_prim=mesh_prim)

    np.testing.assert_array_equal(uv, [[0, 0], [1, 0], [1, 1], [0, 1]])


def test_uv_coordinates_is_none_without_an_st_primvar(texture_file):
    stage = build_stage_with_textured_mesh(texture_file)
    unbound_mesh_prim = stage.DefinePrim("/object/unbound_mesh", "Mesh")

    uv = USDMeshShapeBuilder._uv_coordinates(mesh_prim=unbound_mesh_prim)

    assert uv is None


def test_create_mesh_shape_applies_the_bound_texture(texture_file):
    """
    A mesh bound to a textured material becomes a textured shape with UVs.
    """
    stage = build_stage_with_textured_mesh(texture_file)
    mesh_prim = stage.GetPrimAtPath("/object/mesh")

    [shape] = USDMeshShapeBuilder(prim=mesh_prim, link_to_world=Gf.Matrix4d(1)).build()

    mesh = shape.unscaled_mesh
    assert mesh.visual.kind == "texture"
    assert mesh.visual.uv is not None


def test_create_mesh_shape_has_no_texture_without_a_bound_material(texture_file):
    """
    A mesh bound to no material becomes an untextured shape.
    """
    stage = build_stage_with_textured_mesh(texture_file)
    unbound_mesh = UsdGeom.Mesh.Define(stage, "/object/unbound_mesh")
    unbound_mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0)])
    unbound_mesh.CreateFaceVertexCountsAttr([3])
    unbound_mesh.CreateFaceVertexIndicesAttr([0, 1, 2])

    [shape] = USDMeshShapeBuilder(
        prim=unbound_mesh.GetPrim(), link_to_world=Gf.Matrix4d(1)
    ).build()

    assert shape.unscaled_mesh.visual.kind != "texture"


@dataclass(kw_only=True)
class SolidColorTexture:
    """
    A texture image of a single colour, so a shape's texture can be told by its colour.
    """

    file_path: str
    """
    The image file.
    """

    color: tuple[int, int, int]
    """
    The colour of every pixel.
    """


def solid_color_texture(
    directory: Path, color: tuple[int, int, int]
) -> SolidColorTexture:
    """
    Writes a 2 x 2 image of a single colour into ``directory``.
    """
    path = directory / f"{'_'.join(map(str, color))}.png"
    Image.new("RGB", (2, 2), color=color).save(path)
    return SolidColorTexture(file_path=str(path), color=color)


@pytest.fixture
def red_texture(tmp_path) -> SolidColorTexture:
    """
    A red texture image.
    """
    return solid_color_texture(tmp_path, (200, 20, 20))


@pytest.fixture
def blue_texture(tmp_path) -> SolidColorTexture:
    """
    A blue texture image.
    """
    return solid_color_texture(tmp_path, (20, 20, 200))


def texture_color(shape: Mesh) -> tuple[int, int, int]:
    """
    The colour of the first pixel of a textured shape's texture.
    """
    image = shape.unscaled_mesh.visual.material.baseColorTexture
    return tuple(int(channel) for channel in np.asarray(image)[0, 0, :3])


def build_subset_mesh_shapes(stage) -> list[Mesh]:
    """
    The shapes the mesh ``/object/mesh`` of ``stage`` becomes.
    """
    return USDMeshShapeBuilder(
        prim=stage.GetPrimAtPath("/object/mesh"), link_to_world=Gf.Matrix4d(1)
    ).build()


def texture_colors_by_side(shapes: list[Mesh]) -> dict[str, tuple[int, int, int]]:
    """
    The texture colour of each shape, keyed by whether it is the left or right quad of
    :func:`build_stage_with_two_material_subsets`.
    """
    return {
        "left" if shape.unscaled_mesh.vertices[:, 0].max() <= 1.0 else "right": (
            texture_color(shape)
        )
        for shape in shapes
    }


def test_uv_coordinates_reads_a_face_varying_st_primvar_per_corner(texture_file):
    """
    A ``faceVarying`` ``st`` primvar already holds one UV per face corner.
    """
    stage = build_stage_with_a_face_varying_uv_seam(texture_file)
    mesh_prim = stage.GetPrimAtPath("/object/mesh")

    uv = USDMeshShapeBuilder._uv_coordinates(mesh_prim=mesh_prim)

    authored = UsdGeom.PrimvarsAPI(mesh_prim).GetPrimvar("st").Get()
    np.testing.assert_array_equal(uv, np.array(authored))


def test_create_mesh_shape_keeps_the_uvs_of_a_face_varying_seam(texture_file):
    """
    Two triangles share two corners whose UVs differ per triangle; each triangle keeps
    its own.
    """
    stage = build_stage_with_a_face_varying_uv_seam(texture_file)
    mesh_prim = stage.GetPrimAtPath("/object/mesh")

    [shape] = USDMeshShapeBuilder(prim=mesh_prim, link_to_world=Gf.Matrix4d(1)).build()

    authored = UsdGeom.PrimvarsAPI(mesh_prim).GetPrimvar("st").Get()
    np.testing.assert_allclose(shape.unscaled_mesh.visual.uv, np.array(authored))


def test_create_mesh_shapes_splits_a_mesh_by_the_textures_of_its_subsets(
    red_texture, blue_texture
):
    """
    A mesh whose two face subsets show different textures becomes one shape per texture,
    each covering its subset's faces.
    """
    stage = build_stage_with_two_material_subsets(
        left_texture_file_path=red_texture.file_path,
        right_texture_file_path=blue_texture.file_path,
    )

    shapes = build_subset_mesh_shapes(stage)

    assert texture_colors_by_side(shapes) == {
        "left": red_texture.color,
        "right": blue_texture.color,
    }


def test_create_mesh_shapes_gives_faces_in_no_subset_the_mesh_material(
    red_texture, blue_texture
):
    """
    Faces in no subset show the material bound on the mesh itself.
    """
    stage = build_stage_with_two_material_subsets(
        left_texture_file_path=red_texture.file_path,
        right_texture_file_path=blue_texture.file_path,
        bind_left_on_the_mesh=True,
    )

    shapes = build_subset_mesh_shapes(stage)

    assert texture_colors_by_side(shapes) == {
        "left": red_texture.color,
        "right": blue_texture.color,
    }


def test_create_mesh_shapes_keeps_one_shape_for_subsets_of_one_texture(red_texture):
    """
    Subsets that show the same texture leave the mesh one shape.
    """
    stage = build_stage_with_two_material_subsets(
        left_texture_file_path=red_texture.file_path,
        right_texture_file_path=red_texture.file_path,
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert len(shape.unscaled_mesh.faces) == 4


def test_parse_gives_a_body_one_shape_per_texture_of_its_mesh(
    red_texture, blue_texture
):
    """
    The parsed body holds every shape its mesh splits into.
    """
    stage = build_stage_with_two_material_subsets(
        left_texture_file_path=red_texture.file_path,
        right_texture_file_path=blue_texture.file_path,
    )

    world = parse(stage)

    assert len(world.root.visual.shapes) == 2


# %% MDL and flat-colour materials


def material_shader(stage) -> UsdShade.Shader:
    """
    The surface shader of the material the quad of
    :func:`build_stage_with_a_quad_bound_to_a_material_definition_language_shader` and
    :func:`build_stage_with_a_quad_bound_to_a_preview_surface` is bound to.
    """
    return UsdShade.Shader(stage.GetPrimAtPath("/object/material/Shader"))


def author_color(*, shader: UsdShade.Shader, shader_input: ShaderInput) -> Color:
    """
    Authors an orange colour, as linear light, on the shader's input.

    :return: The sRGB-encoded colour a shape of the material shows.
    """
    color_input = shader.CreateInput(shader_input.base_name, Sdf.ValueTypeNames.Color3f)
    color_input.Set(Gf.Vec3f(0.9, 0.5, 0.1))
    red, green, blue = linear_to_srgb(color_input.Get())
    return Color.from_red_green_blue(red=red, green=green, blue=blue)


def test_create_mesh_shape_shows_the_flat_colour_of_an_omni_pbr_material():
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniPBRInput.shader_identifier
    )
    color = author_color(
        shader=material_shader(stage),
        shader_input=OmniPBRInput.DIFFUSE_COLOR_CONSTANT.value,
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color == color


def test_create_mesh_shape_shows_omni_pbrs_default_colour_when_none_is_authored():
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniPBRInput.shader_identifier
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color == OmniPBRInput.DIFFUSE_COLOR_CONSTANT.value.default


def test_create_mesh_shape_applies_the_diffuse_texture_of_an_omni_pbr_material(
    red_texture,
):
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniPBRInput.shader_identifier
    )
    material_shader(stage).CreateInput(
        OmniPBRInput.DIFFUSE_TEXTURE.value.base_name, Sdf.ValueTypeNames.Asset
    ).Set(red_texture.file_path)

    [shape] = build_subset_mesh_shapes(stage)

    assert texture_color(shape) == red_texture.color


def test_create_mesh_shape_scales_then_translates_the_uvs_as_omni_pbr_does(
    red_texture,
):
    """
    OmniPBR looks a corner up in its texture at its texture coordinates times
    ``texture_scale`` plus ``texture_translate``; the quad's texture coordinates equal
    its corners' x and y.
    """
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniPBRInput.shader_identifier
    )
    shader = material_shader(stage)
    shader.CreateInput(
        OmniPBRInput.DIFFUSE_TEXTURE.value.base_name, Sdf.ValueTypeNames.Asset
    ).Set(red_texture.file_path)
    scale = shader.CreateInput(
        OmniPBRInput.TEXTURE_SCALE.value.base_name, Sdf.ValueTypeNames.Float2
    )
    scale.Set(Gf.Vec2f(8.0, 2.0))
    translation = shader.CreateInput(
        OmniPBRInput.TEXTURE_TRANSLATE.value.base_name, Sdf.ValueTypeNames.Float2
    )
    translation.Set(Gf.Vec2f(4.5, 0.25))

    [shape] = build_subset_mesh_shapes(stage)

    mesh = shape.unscaled_mesh
    texture_coordinates_per_vertex = mesh.vertices[:, :2]
    np.testing.assert_allclose(
        mesh.visual.uv,
        texture_coordinates_per_vertex * np.array(scale.Get())
        + np.array(translation.Get()),
    )


def test_create_mesh_shape_shows_the_glass_colour_of_an_omni_glass_material():
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniGlassInput.shader_identifier
    )
    color = author_color(
        shader=material_shader(stage), shader_input=OmniGlassInput.GLASS_COLOR.value
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color.to_red_green_blue() == color.to_red_green_blue()


def test_create_mesh_shape_reads_a_material_whose_surface_drives_only_mdl():
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniPBRInput.shader_identifier,
        render_context=USDRenderContext.MATERIAL_DEFINITION_LANGUAGE,
    )
    color = author_color(
        shader=material_shader(stage),
        shader_input=OmniPBRInput.DIFFUSE_COLOR_CONSTANT.value,
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color == color


def test_create_mesh_shape_shows_the_flat_diffuse_colour_of_a_preview_surface():
    stage = build_stage_with_a_quad_bound_to_a_preview_surface()
    color = author_color(
        shader=material_shader(stage),
        shader_input=PreviewSurfaceInput.DIFFUSE_COLOR.value,
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color == color


def test_create_mesh_shape_leaves_the_colour_of_an_unknown_mdl_shader_unstated():
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        "OmniSurface"
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color == Color()


def test_create_mesh_shape_reads_the_mdl_surface_when_the_universal_one_is_unknown():
    """
    The universal surface output drives a MaterialX shader the parser reads no colour
    from, the MDL one an OmniPBR.
    """
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniPBRInput.shader_identifier,
        render_context=USDRenderContext.MATERIAL_DEFINITION_LANGUAGE,
    )
    color = author_color(
        shader=material_shader(stage),
        shader_input=OmniPBRInput.DIFFUSE_COLOR_CONSTANT.value,
    )
    material = UsdShade.Material(stage.GetPrimAtPath("/object/material"))
    standard_surface = UsdShade.Shader.Define(stage, "/object/material/StandardSurface")
    standard_surface.CreateIdAttr("ND_standard_surface_surfaceshader")
    material.CreateSurfaceOutput().ConnectToSource(
        standard_surface.ConnectableAPI(), "out"
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color == color


# %% opacity


def author_value(
    *,
    shader: UsdShade.Shader,
    shader_input: ShaderInput,
    value_type: Sdf.ValueTypeName,
    value: Any,
) -> Any:
    """
    Authors ``value`` on the shader's input.

    :return: The value as the stage stores it.
    """
    authored_input = shader.CreateInput(shader_input.base_name, value_type)
    authored_input.Set(value)
    return authored_input.Get()


def test_create_mesh_shape_shows_the_opacity_of_an_omni_pbr_material():
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniPBRInput.shader_identifier
    )
    shader = material_shader(stage)
    author_value(
        shader=shader,
        shader_input=OmniPBRInput.ENABLE_OPACITY.value,
        value_type=Sdf.ValueTypeNames.Bool,
        value=True,
    )
    opacity = author_value(
        shader=shader,
        shader_input=OmniPBRInput.OPACITY_CONSTANT.value,
        value_type=Sdf.ValueTypeNames.Float,
        value=0.1,
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color.opacity == opacity


def test_create_mesh_shape_keeps_an_omni_pbr_material_opaque_unless_opacity_is_enabled():
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniPBRInput.shader_identifier
    )
    author_value(
        shader=material_shader(stage),
        shader_input=OmniPBRInput.OPACITY_CONSTANT.value,
        value_type=Sdf.ValueTypeNames.Float,
        value=0.1,
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color.opacity == 1.0


def test_create_mesh_shape_keeps_an_omni_pbr_material_with_an_opacity_texture_opaque():
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniPBRInput.shader_identifier
    )
    shader = material_shader(stage)
    for shader_input in (
        OmniPBRInput.ENABLE_OPACITY.value,
        OmniPBRInput.ENABLE_OPACITY_TEXTURE.value,
    ):
        author_value(
            shader=shader,
            shader_input=shader_input,
            value_type=Sdf.ValueTypeNames.Bool,
            value=True,
        )
    author_value(
        shader=shader,
        shader_input=OmniPBRInput.OPACITY_CONSTANT.value,
        value_type=Sdf.ValueTypeNames.Float,
        value=0.1,
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color.opacity == 1.0


@pytest.mark.parametrize(
    "opacity, threshold, shown_opacity", [(0.25, 0.5, 0.0), (0.75, 0.5, 1.0)]
)
def test_create_mesh_shape_cuts_an_omni_pbr_materials_opacity_at_its_threshold(
    opacity, threshold, shown_opacity
):
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniPBRInput.shader_identifier
    )
    shader = material_shader(stage)
    author_value(
        shader=shader,
        shader_input=OmniPBRInput.ENABLE_OPACITY.value,
        value_type=Sdf.ValueTypeNames.Bool,
        value=True,
    )
    author_value(
        shader=shader,
        shader_input=OmniPBRInput.OPACITY_CONSTANT.value,
        value_type=Sdf.ValueTypeNames.Float,
        value=opacity,
    )
    author_value(
        shader=shader,
        shader_input=OmniPBRInput.OPACITY_THRESHOLD.value,
        value_type=Sdf.ValueTypeNames.Float,
        value=threshold,
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color.opacity == shown_opacity


def test_create_mesh_shape_shows_the_opacity_of_a_preview_surface():
    stage = build_stage_with_a_quad_bound_to_a_preview_surface()
    opacity = author_value(
        shader=material_shader(stage),
        shader_input=PreviewSurfaceInput.OPACITY.value,
        value_type=Sdf.ValueTypeNames.Float,
        value=0.4,
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color.opacity == opacity


def test_create_mesh_shape_shows_an_omni_glass_pane_as_opaque_as_the_light_it_holds_back():
    """
    A pane of index of refraction 1.5 reflects 4 % of the light at each of its two
    surfaces, and its colour (0.9, 0.5, 0.1) lets half of the rest through.
    """
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniGlassInput.shader_identifier
    )
    shader = material_shader(stage)
    author_color(shader=shader, shader_input=OmniGlassInput.GLASS_COLOR.value)
    author_value(
        shader=shader,
        shader_input=OmniGlassInput.GLASS_INDEX_OF_REFRACTION.value,
        value_type=Sdf.ValueTypeNames.Float,
        value=1.5,
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color.opacity == pytest.approx(1.0 - 0.96**2 * 0.5)


def test_flat_diffuse_color_gives_every_mesh_its_own_color():
    diffuse_color = FlatDiffuseColor(
        color=Color.from_red_green_blue(red=0.9, green=0.5)
    )
    first_mesh, second_mesh = (
        diffuse_color.create_mesh(part=trimesh.creation.box(), texture_coordinates=None)
        for _ in range(2)
    )

    first_mesh.color.opacity = 0.5

    assert second_mesh.color == Color.from_red_green_blue(red=0.9, green=0.5)


# %% inputs connected to the material's interface


def connect_to_material_interface(
    *,
    stage: Usd.Stage,
    shader_input: ShaderInput,
    value_type: Sdf.ValueTypeName,
    value: Any,
) -> Any:
    """
    Authors ``value`` on an input of the quad's material and connects the shader's input
    to it, so the shader's input has no value of its own.

    :return: The value as the stage stores it.
    """
    material = UsdShade.Material(stage.GetPrimAtPath("/object/material"))
    interface_input = material.CreateInput(shader_input.base_name, value_type)
    interface_input.Set(value)
    material_shader(stage).CreateInput(
        shader_input.base_name, value_type
    ).ConnectToSource(interface_input)
    return interface_input.Get()


def test_create_mesh_shape_reads_an_omni_pbr_colour_from_the_material_interface():
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniPBRInput.shader_identifier
    )
    linear_color = connect_to_material_interface(
        stage=stage,
        shader_input=OmniPBRInput.DIFFUSE_COLOR_CONSTANT.value,
        value_type=Sdf.ValueTypeNames.Color3f,
        value=Gf.Vec3f(0.9, 0.5, 0.1),
    )

    [shape] = build_subset_mesh_shapes(stage)

    red, green, blue = linear_to_srgb(linear_color)
    assert shape.color == Color.from_red_green_blue(red=red, green=green, blue=blue)


def test_create_mesh_shape_reads_an_omni_pbr_texture_from_the_material_interface(
    red_texture,
):
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniPBRInput.shader_identifier
    )
    connect_to_material_interface(
        stage=stage,
        shader_input=OmniPBRInput.DIFFUSE_TEXTURE.value,
        value_type=Sdf.ValueTypeNames.Asset,
        value=red_texture.file_path,
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert texture_color(shape) == red_texture.color


def test_create_mesh_shape_reads_a_preview_surface_colour_from_the_material_interface():
    stage = build_stage_with_a_quad_bound_to_a_preview_surface()
    linear_color = connect_to_material_interface(
        stage=stage,
        shader_input=PreviewSurfaceInput.DIFFUSE_COLOR.value,
        value_type=Sdf.ValueTypeNames.Color3f,
        value=Gf.Vec3f(0.9, 0.5, 0.1),
    )

    [shape] = build_subset_mesh_shapes(stage)

    red, green, blue = linear_to_srgb(linear_color)
    assert shape.color == Color.from_red_green_blue(red=red, green=green, blue=blue)


# %% values outside what a screen shows


def test_create_mesh_shape_shows_a_colour_brighter_than_white_at_full_brightness():
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniPBRInput.shader_identifier
    )
    linear_color = author_value(
        shader=material_shader(stage),
        shader_input=OmniPBRInput.DIFFUSE_COLOR_CONSTANT.value,
        value_type=Sdf.ValueTypeNames.Color3f,
        value=Gf.Vec3f(2.0, 0.5, 0.1),
    )

    [shape] = build_subset_mesh_shapes(stage)

    _, green, blue = linear_to_srgb(linear_color)
    assert shape.color == Color.from_red_green_blue(red=1.0, green=green, blue=blue)


def test_create_mesh_shape_shows_an_opacity_above_one_as_fully_opaque():
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniPBRInput.shader_identifier
    )
    shader = material_shader(stage)
    author_value(
        shader=shader,
        shader_input=OmniPBRInput.ENABLE_OPACITY.value,
        value_type=Sdf.ValueTypeNames.Bool,
        value=True,
    )
    author_value(
        shader=shader,
        shader_input=OmniPBRInput.OPACITY_CONSTANT.value,
        value_type=Sdf.ValueTypeNames.Float,
        value=1.5,
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color.opacity == 1.0


def test_create_mesh_shape_shows_glass_brighter_than_white_as_white_glass():
    """
    OmniGlass's default glass colour is white.
    """
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniGlassInput.shader_identifier
    )
    author_value(
        shader=material_shader(stage),
        shader_input=OmniGlassInput.GLASS_COLOR.value,
        value_type=Sdf.ValueTypeNames.Color3f,
        value=Gf.Vec3f(2.0, 2.0, 2.0),
    )
    white_glass_stage = (
        build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
            OmniGlassInput.shader_identifier
        )
    )

    [shape] = build_subset_mesh_shapes(stage)
    [white_glass_shape] = build_subset_mesh_shapes(white_glass_stage)

    assert shape.color.to_red_green_blue_opacity() == pytest.approx(
        white_glass_shape.color.to_red_green_blue_opacity()
    )


def test_create_mesh_shape_shows_glass_of_an_index_of_refraction_below_one_as_reflecting_nothing():
    stage = build_stage_with_a_quad_bound_to_a_material_definition_language_shader(
        OmniGlassInput.shader_identifier
    )
    shader = material_shader(stage)
    linear_color = author_value(
        shader=shader,
        shader_input=OmniGlassInput.GLASS_COLOR.value,
        value_type=Sdf.ValueTypeNames.Color3f,
        value=Gf.Vec3f(0.9, 0.5, 0.1),
    )
    author_value(
        shader=shader,
        shader_input=OmniGlassInput.GLASS_INDEX_OF_REFRACTION.value,
        value_type=Sdf.ValueTypeNames.Float,
        value=-1.0,
    )

    [shape] = build_subset_mesh_shapes(stage)

    assert shape.color.opacity == pytest.approx(1.0 - np.mean(linear_color))


# %% triangulation


def test_triangulate_keeps_a_triangle_as_is():
    faces = USDMeshShapeBuilder._triangulate(
        face_vertex_counts=[3], face_vertex_indices=[0, 1, 2]
    )
    np.testing.assert_array_equal(faces, [[0, 1, 2]])


def test_triangulate_fans_a_quad_into_two_triangles():
    faces = USDMeshShapeBuilder._triangulate(
        face_vertex_counts=[4], face_vertex_indices=[0, 1, 2, 3]
    )
    np.testing.assert_array_equal(faces, [[0, 1, 2], [0, 2, 3]])


def test_triangulate_fans_a_pentagon_into_three_triangles():
    faces = USDMeshShapeBuilder._triangulate(
        face_vertex_counts=[5], face_vertex_indices=[0, 1, 2, 3, 4]
    )
    np.testing.assert_array_equal(faces, [[0, 1, 2], [0, 2, 3], [0, 3, 4]])


def test_triangulate_handles_multiple_faces_of_different_sizes():
    # A triangle followed by a quad, sharing no vertex indices.
    faces = USDMeshShapeBuilder._triangulate(
        face_vertex_counts=[3, 4], face_vertex_indices=[0, 1, 2, 3, 4, 5, 6]
    )
    np.testing.assert_array_equal(faces, [[0, 1, 2], [3, 4, 5], [3, 5, 6]])
