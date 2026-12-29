"""
Tests of the shapes of bodies: their geometry, the mesh files they read and write, their
textures and colours, and their serialization.
"""

from __future__ import annotations

import gc
import math
import os
import shutil
import tracemalloc
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image
from trimesh.visual import TextureVisuals, color
from trimesh.visual.material import PBRMaterial, SimpleMaterial

from krrood.adapters.json_serializer import from_json, to_json
from semantic_digital_twin.adapters.package_resolver import PackageUriResolver
from semantic_digital_twin.world_description.exceptions import (
    MeshFileNotPlaceableByAPose,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import (
    Box,
    Cylinder,
    Mesh,
    MeshFileFormat,
    Scale,
    Sphere,
    SurfaceFinish,
    Texture,
    TrimeshMetadataKey,
)
from krrood_image.color import Color
from semantic_digital_twin.world_description.mesh_file_storage import MeshFileStorage
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body


def test_recenter_origin_centers_bounding_box():
    # A non-planar point cloud whose bounding box is offset from the origin.
    mesh = Mesh.from_3d_points(
        points_3d=[
            Point3Dimensional(0, 0, 0),
            Point3Dimensional(2, 0, 0),
            Point3Dimensional(0, 4, 0),
            Point3Dimensional(0, 0, 6),
        ]
    )
    bounding_box = mesh.local_frame_bounding_box
    expected_center = np.array(
        [
            (bounding_box.min_x + bounding_box.max_x) / 2,
            (bounding_box.min_y + bounding_box.max_y) / 2,
            (bounding_box.min_z + bounding_box.max_z) / 2,
        ]
    )

    mesh.recenter_origin()

    np.testing.assert_allclose(mesh.origin.position.to_np()[:3], -expected_center)


def test_recenter_origin_preserves_existing_rotation():
    # Recentering only moves the origin's translation; a pre-existing rotation must
    # survive so the shape is not silently re-oriented.
    mesh = Mesh.from_3d_points(
        points_3d=[
            Point3Dimensional(0, 0, 0),
            Point3Dimensional(2, 0, 0),
            Point3Dimensional(0, 4, 0),
            Point3Dimensional(0, 0, 6),
        ]
    )
    mesh.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0, y=0, z=0, roll=0, pitch=0, yaw=np.pi / 2
    )
    expected_rotation = mesh.origin.rotation_matrix.to_np()

    mesh.recenter_origin()

    np.testing.assert_allclose(
        mesh.origin.rotation_matrix.to_np(), expected_rotation, atol=1e-12
    )


def test_shape():
    mesh = Mesh.from_ply_file(
        ply_file_path=os.path.join(
            Path(files("semantic_digital_twin")).parent.parent,
            "resources",
            "ply",
            "chair.ply",
        ),
        texture_file_path=os.path.join(
            Path(files("semantic_digital_twin")).parent.parent,
            "resources",
            "ply",
            "chair_texture.png",
        ),
    )
    assert mesh.filename.startswith("/tmp/")
    assert mesh.filename.endswith(".obj")
    assert len(mesh.mesh.visual.uv) == 8527


def test_mesh_color_survives_serialization(tmp_path):
    """
    Per-vertex mesh color survives the to_json/from_json round-trip.

    Color travels inside the serialized geometry (re-exported as GLB, which keeps it),
    so a receiver renders it without needing the original mesh file.
    """
    source = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    source.visual.vertex_colors = np.tile([200, 50, 50, 255], (len(source.vertices), 1))

    mesh = Mesh.from_trimesh(mesh=source, directory=tmp_path, file_type="ply")
    restored = Mesh.from_json(data=mesh.to_json())

    assert Path(restored.filename).suffix == f".{MeshFileFormat.GLB}"
    assert (restored.mesh.visual.vertex_colors[:, :3] == [200, 50, 50]).all()


def test_mesh_shape_color_survives_serialization(tmp_path):
    """
    The color a mesh shape is given, beside the colors of its vertices, is read back
    from its json.
    """
    mesh = Mesh.from_trimesh(
        mesh=trimesh.creation.box(extents=(1.0, 1.0, 1.0)), directory=tmp_path
    )
    mesh.color = Color.from_red_green_blue(red=0.9, green=0.1, blue=0.2)

    restored = Mesh.from_json(data=mesh.to_json())

    assert restored.color == mesh.color


def test_mesh_color_is_lost_without_color_preserving_format(tmp_path):
    """
    A format that cannot store per-vertex color (STL) drops it on export.

    The contrast to the PLY round-trip: without a color-preserving format the color
    is lost.
    """
    source = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    source.visual.vertex_colors = np.tile([200, 50, 50, 255], (len(source.vertices), 1))

    mesh = Mesh.from_trimesh(mesh=source, directory=tmp_path, file_type="stl")

    assert not (mesh.mesh.visual.vertex_colors[:, :3] == [200, 50, 50]).all()


# %% where an exported mesh file is written


def test_exported_mesh_gets_a_directory_of_its_own():
    """
    An export writes into a directory holding nothing else, so the material file trimesh
    writes beside the mesh belongs to that mesh alone and a consumer resolving the
    material relative to the mesh finds the right one.
    """
    mesh = Mesh.from_ply_file(
        ply_file_path=os.path.join(
            Path(files("semantic_digital_twin")).parent.parent,
            "resources",
            "ply",
            "chair.ply",
        ),
        texture_file_path=os.path.join(
            Path(files("semantic_digital_twin")).parent.parent,
            "resources",
            "ply",
            "chair_texture.png",
        ),
    )

    mesh_directory = Path(mesh.filename).parent
    assert mesh_directory.parent.name.startswith(MeshFileStorage.root_prefix)
    assert {path.suffix for path in mesh_directory.iterdir()} == {
        ".obj",
        ".mtl",
        ".png",
    }


def test_exported_mesh_basenames_are_unique(tmp_path):
    """
    Two exports never share a file name, because a consumer identifies a mesh by that
    name and would otherwise treat the second mesh as the first.
    """
    first = Mesh.from_trimesh(
        mesh=trimesh.creation.box(extents=(1.0, 1.0, 1.0)), directory=tmp_path
    )
    second = Mesh.from_trimesh(
        mesh=trimesh.creation.box(extents=(2.0, 2.0, 2.0)), directory=tmp_path
    )

    assert Path(first.filename).stem != Path(second.filename).stem


def test_a_mesh_made_from_a_trimesh_is_written_as_glb(tmp_path):
    mesh = Mesh.from_trimesh(mesh=trimesh.creation.box(), directory=tmp_path)

    assert Path(mesh.filename).suffix == f".{MeshFileFormat.GLB}"


def test_explicit_directory_overrides_session_root(tmp_path):
    mesh = Mesh.from_trimesh(
        mesh=trimesh.creation.box(extents=(1.0, 1.0, 1.0)), directory=tmp_path
    )

    assert Path(mesh.filename).parent.parent == tmp_path
    assert MeshFileStorage.root_prefix not in mesh.filename


def coplanar_triangles_with_shared_positions() -> trimesh.Trimesh:
    """
    Two triangles that repeat two vertex positions, each triangle in its own color.

    Welding the duplicate positions would merge vertices carrying different colors, so
    this geometry distinguishes a faithful reload from a processed one.
    """
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=np.array([[0, 1, 2], [3, 4, 5]]), process=False
    )
    mesh.visual.vertex_colors = np.array(
        [[200, 50, 50, 255]] * 3 + [[50, 50, 200, 255]] * 3
    )
    return mesh


def test_vertices_sharing_a_position_keep_their_own_colors(tmp_path):
    """
    Reloading a mesh must not weld vertices that share a position, because welding
    collapses their differing colors into one.
    """
    source = coplanar_triangles_with_shared_positions()

    mesh = Mesh.from_trimesh(mesh=source, directory=tmp_path, file_type="obj")

    np.testing.assert_array_equal(
        np.asarray(mesh.mesh.visual.vertex_colors),
        np.asarray(source.visual.vertex_colors),
    )


def test_per_vertex_colors_survive_serialization_unwelded(tmp_path):
    """
    Every per-vertex color survives ``to_json``/``from_json``, not just the subset that
    happens to remain after duplicate positions are merged.
    """
    source = coplanar_triangles_with_shared_positions()
    mesh = Mesh.from_trimesh(mesh=source, directory=tmp_path, file_type="obj")

    restored = Mesh.from_json(data=mesh.to_json())

    np.testing.assert_array_equal(
        np.asarray(restored.mesh.visual.vertex_colors),
        np.asarray(source.visual.vertex_colors),
    )


@pytest.fixture
def milk_file_outside_any_package(tmp_path) -> Path:
    """
    :return: A copy of the milk carton mesh outside any ROS package, which a mesh
        serializes with its geometry.
    """
    milk_file = tmp_path / "milk.stl"
    shutil.copy(
        PackageUriResolver().resolve(uri="package://iai_objects/objects/milk.stl"),
        milk_file,
    )
    return milk_file


def test_serialization_reproduces_the_same_mesh(milk_file_outside_any_package):
    """
    A deserialized mesh is the mesh that was serialized, not a differently tessellated
    reading of the same file: same vertices, same faces, and the same answer to whether
    it bounds a volume.
    """
    original = Mesh(filename=str(milk_file_outside_any_package))

    restored = Mesh.from_json(data=original.to_json())

    np.testing.assert_allclose(
        np.asarray(restored.mesh.vertices),
        np.asarray(original.mesh.vertices),
        atol=1e-6,
    )
    np.testing.assert_array_equal(
        np.asarray(restored.mesh.faces), np.asarray(original.mesh.faces)
    )
    assert restored.mesh.is_volume == original.mesh.is_volume


def test_serialization_preserves_watertightness_of_a_closed_mesh(
    milk_file_outside_any_package,
):
    """
    Volume and boolean operations need a watertight mesh, so a closed mesh must still
    bound a volume after a round-trip.
    """
    original = Mesh(filename=str(milk_file_outside_any_package))
    assert original.mesh.is_volume

    restored = Mesh.from_json(data=original.to_json())

    assert restored.mesh.is_volume
    np.testing.assert_allclose(restored.mesh.volume, original.mesh.volume, rtol=1e-6)


def test_texture_defaults():
    texture = Texture(file_path="/textures/wood.png")

    assert texture.repeat == (1.0, 1.0)
    assert texture.uniform is False


def test_texture_survives_serialization():
    """
    A texture's fields survive the to_json/from_json round-trip, so a receiver renders
    the same tiling as the sender without needing the original scene.
    """
    texture = Texture(file_path="/textures/wood.png", repeat=(2.0, 3.0), uniform=True)

    restored = from_json(to_json(texture))

    assert restored == texture


def test_textured_primitive_survives_serialization():
    """
    A primitive shape carrying a texture round-trips through serialization with the
    texture intact, rather than silently collapsing to its flat color.
    """
    box = Box(
        scale=Scale(x=1.0, y=1.0, z=1.0),
        texture=Texture(file_path="/textures/marble.png"),
    )

    restored = Box.from_json(data=box.to_json())

    assert restored.texture == box.texture
    assert restored == box


# %% how a surface takes light


SHAPE_CONSTRUCTORS = [
    pytest.param(Box, id="box"),
    pytest.param(Sphere, id="sphere"),
    pytest.param(Cylinder, id="cylinder"),
    pytest.param(Mesh.box, id="mesh"),
]
"""
A no-argument callable per concrete shape class, since each reconstructs itself from
JSON in its own way and the finish has to survive all of them.
"""


@pytest.mark.parametrize("build_shape", SHAPE_CONSTRUCTORS)
def test_a_shape_states_no_finish_until_one_is_declared(build_shape):
    """
    An unannotated shape reports that its finish is unknown rather than defaulting to
    one, so a reader can tell a surface nobody described from a surface described as
    matte.
    """
    assert build_shape().finish is None


@pytest.mark.parametrize("build_shape", SHAPE_CONSTRUCTORS)
@pytest.mark.parametrize("finish", list(SurfaceFinish))
def test_a_declared_finish_survives_serialization(build_shape, finish):
    """
    A shape's finish round-trips through serialization, so a receiver reads the same
    light behaviour the sender declared.
    """
    shape = build_shape()
    shape.finish = finish

    restored = from_json(to_json(shape))

    assert restored.finish is finish


@pytest.mark.parametrize("build_shape", SHAPE_CONSTRUCTORS)
def test_an_undeclared_finish_survives_serialization_as_undeclared(build_shape):
    """
    A shape whose finish was never declared keeps saying so after a round-trip, instead
    of arriving with one the sender never stated.
    """
    restored = from_json(to_json(build_shape()))

    assert restored.finish is None


# %% the volume a shape encloses


def test_box_volume():
    assert Box(scale=Scale(x=0.5, y=2.0, z=3.0)).volume == pytest.approx(3.0)


def test_sphere_volume():
    assert Sphere(radius=2.0).volume == pytest.approx(4.0 / 3.0 * math.pi * 8.0)


def test_cylinder_volume():
    """
    A cylinder's volume follows from the circle its width spans, not from the polygon
    its mesh approximates that circle with.
    """
    cylinder = Cylinder(width=2.0, height=3.0)

    assert cylinder.volume == pytest.approx(math.pi * 3.0)
    assert cylinder.volume > cylinder.mesh.volume


def test_mesh_volume(tmp_path):
    source = trimesh.creation.box(extents=(1.0, 2.0, 4.0))

    mesh = Mesh.from_trimesh(mesh=source, directory=tmp_path, file_type="stl")

    assert mesh.volume == pytest.approx(8.0)


# %% what a mesh read from a file keeps


def test_a_mesh_read_from_a_ply_file_keeps_no_copy_of_the_raw_file(tmp_path):
    mesh = Mesh.from_trimesh(
        mesh=trimesh.creation.box(), directory=tmp_path, file_type="ply"
    )

    assert TrimeshMetadataKey.RAW_PLY_FILE not in mesh.mesh.metadata


def test_a_file_of_one_mesh_in_place_is_read_without_merging_its_scene(
    tmp_path, monkeypatch
):
    """
    Every serialization of a mesh reads its file again, and merging the file's scene
    copies the mesh twice, converting its colours each time.
    """
    mesh = Mesh.from_trimesh(mesh=trimesh.creation.box(), directory=tmp_path)

    def merge_scene(scene: trimesh.Scene) -> trimesh.Trimesh:
        raise AssertionError("the scene of a file of one mesh in place was merged")

    monkeypatch.setattr(trimesh.Scene, "to_mesh", merge_scene)

    np.testing.assert_array_equal(
        mesh.unscaled_mesh.faces, trimesh.creation.box().faces
    )


def test_a_file_of_several_meshes_reads_as_all_of_them_in_place(tmp_path):
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box(extents=(1.0, 1.0, 1.0)), node_name="first")
    scene.add_geometry(
        trimesh.creation.box(extents=(1.0, 1.0, 1.0)),
        node_name="moved",
        transform=trimesh.transformations.translation_matrix([3.0, 0.0, 0.0]),
    )
    file_path = tmp_path / "two_boxes.glb"
    scene.export(str(file_path))

    mesh = Mesh(filename=str(file_path))

    np.testing.assert_allclose(mesh.unscaled_mesh.bounds, scene.bounds)


def textured_triangle(*, texture_file_path: Path) -> Mesh:
    """
    :return: A triangle painted with the texture, written to a file of its own.
    """
    return Mesh.from_trimesh(
        mesh=trimesh.Trimesh(
            vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], process=False
        ),
        uv=np.array([[0, 0], [1, 0], [0, 1]], dtype=float),
        texture_file_path=str(texture_file_path),
    )


def test_meshes_painted_with_one_texture_share_its_decoded_image(tmp_path):
    """
    A scene of thousands of meshes painted with a few textures holds each texture in
    memory once, not once per mesh.
    """
    texture_file_path = tmp_path / "wood.png"
    Image.new("RGB", (4, 4), color=(120, 80, 40)).save(texture_file_path)
    first = textured_triangle(texture_file_path=texture_file_path)
    second = textured_triangle(texture_file_path=texture_file_path)

    assert (
        first.mesh.visual.material.baseColorTexture
        is second.mesh.visual.material.baseColorTexture
    )


def test_meshes_painted_with_different_textures_keep_their_own_images(tmp_path):
    """
    Sharing texture images never paints a mesh with another mesh's texture.
    """
    wood_colour = (120, 80, 40)
    wood_file_path = tmp_path / "wood.png"
    Image.new("RGB", (4, 4), color=wood_colour).save(wood_file_path)
    stone_colour = (90, 90, 90)
    stone_file_path = tmp_path / "stone.png"
    Image.new("RGB", (4, 4), color=stone_colour).save(stone_file_path)

    wood = textured_triangle(texture_file_path=wood_file_path)
    stone = textured_triangle(texture_file_path=stone_file_path)

    assert wood.mesh.visual.material.baseColorTexture.getpixel((0, 0)) == wood_colour
    assert stone.mesh.visual.material.baseColorTexture.getpixel((0, 0)) == stone_colour


def test_meshes_painted_with_palettes_of_different_colours_keep_their_own_images(
    tmp_path,
):
    """
    Two palette textures whose pixels point at the same palette entries, but whose
    palettes give those entries different colours, stay two textures.
    """
    red = (255, 0, 0)
    blue = (0, 0, 255)
    texture_file_paths = []
    for colour in (red, blue):
        texture = Image.new("P", (4, 4), color=0)
        texture.putpalette(colour)
        texture_file_paths.append(tmp_path / f"{colour}.png")
        texture.save(texture_file_paths[-1])

    red_mesh, blue_mesh = (
        textured_triangle(texture_file_path=texture_file_path)
        for texture_file_path in texture_file_paths
    )

    red_texture = red_mesh.mesh.visual.material.baseColorTexture
    blue_texture = blue_mesh.mesh.visual.material.baseColorTexture
    assert red_texture.convert("RGB").getpixel((0, 0)) == red
    assert blue_texture.convert("RGB").getpixel((0, 0)) == blue


def test_combining_shapes_painted_with_one_texture_keeps_its_image(tmp_path):
    """
    Combining a body of hundreds of parts painted with a few textures holds each texture
    once, not once per part.
    """
    texture_file_path = tmp_path / "wood.png"
    Image.new("RGB", (4, 4), color=(120, 80, 40)).save(texture_file_path)
    first = textured_triangle(texture_file_path=texture_file_path)
    second = textured_triangle(texture_file_path=texture_file_path)

    combined = ShapeCollection(shapes=[first, second]).combined_mesh

    assert (
        combined.visual.material.baseColorTexture
        is first.mesh.visual.material.baseColorTexture
    )


def test_combining_shapes_painted_with_different_textures_keeps_their_colours(
    tmp_path,
):
    """
    Shapes of different textures are combined into one image holding every texture, each
    showing its own colours.
    """
    wood_file_path = tmp_path / "wood.png"
    Image.new("RGB", (4, 4), color=(246, 201, 145)).save(wood_file_path)
    stone_file_path = tmp_path / "stone.png"
    Image.new("RGB", (4, 4), color=(90, 90, 90)).save(stone_file_path)
    shapes = [
        textured_triangle(texture_file_path=wood_file_path),
        textured_triangle(texture_file_path=stone_file_path),
    ]

    combined = ShapeCollection(shapes=shapes).combined_mesh

    image = np.asarray(combined.visual.material.baseColorTexture.convert("RGBA"))
    colours = {tuple(pixel[:3]) for pixel in image.reshape(-1, 4) if pixel[3] > 0}
    assert colours == {(246, 201, 145), (90, 90, 90)}


def tinted_textured_triangle(
    *, texture_file_path: Path, base_colour_factor: list[int]
) -> Mesh:
    """
    :param texture_file_path: The image the triangle is painted with.
    :param base_colour_factor: The RGBA tint the material multiplies the texture by,
        in 0-255 as trimesh stores it.
    :return: A triangle painted with the texture tinted by the base colour factor,
        written to a file of its own.
    """
    triangle = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], process=False
    )
    triangle.visual = TextureVisuals(
        uv=np.array([[0, 0], [1, 0], [0, 1]], dtype=float),
        material=PBRMaterial(
            baseColorTexture=Image.open(texture_file_path),
            baseColorFactor=base_colour_factor,
        ),
    )
    return Mesh.from_trimesh(mesh=triangle)


def test_combining_shapes_of_tinted_textures_shows_their_tinted_colours(tmp_path):
    """
    Shapes of different textures tinted by a base colour factor are combined into one
    image showing each texture tinted as glTF defines it: the factor scales the linear
    light of the sRGB texture.
    """
    base_colour_factor = [204, 204, 204, 255]
    texture_colours = [(246, 201, 145), (90, 90, 90)]
    shapes = []
    for texture_colour in texture_colours:
        texture_file_path = tmp_path / f"{texture_colour}.png"
        Image.new("RGB", (4, 4), color=texture_colour).save(texture_file_path)
        shapes.append(
            tinted_textured_triangle(
                texture_file_path=texture_file_path,
                base_colour_factor=base_colour_factor,
            )
        )

    combined = ShapeCollection(shapes=shapes).combined_mesh

    image = np.asarray(combined.visual.material.baseColorTexture.convert("RGBA"))
    colours = {tuple(pixel[:3]) for pixel in image.reshape(-1, 4) if pixel[3] > 0}
    linear_factor = color.to_float(np.array(base_colour_factor, dtype=np.uint8))[:3]
    tinted_colours = {
        tuple(
            np.round(
                color.linear_to_srgb(
                    color.srgb_to_linear(np.array(texture_colour, dtype=np.uint8))
                    * linear_factor
                )
                * np.iinfo(np.uint8).max
            ).astype(np.uint8)
        )
        for texture_colour in texture_colours
    }
    assert colours == tinted_colours


def test_combining_a_single_textured_shape_keeps_its_image(tmp_path):
    """
    A body of one textured part holds its texture once after combining its shapes.
    """
    texture_file_path = tmp_path / "wood.png"
    Image.new("RGB", (4, 4), color=(120, 80, 40)).save(texture_file_path)
    board = textured_triangle(texture_file_path=texture_file_path)

    combined = ShapeCollection(shapes=[board]).combined_mesh

    assert (
        combined.visual.material.baseColorTexture
        is board.mesh.visual.material.baseColorTexture
    )


# %% the units a mesh file declares


def collada_fixture_path(file_name: str) -> str:
    """
    :param file_name: The name of the COLLADA file inside the collada resources.
    :return: The absolute path of that file.
    """
    return os.path.join(
        Path(files("semantic_digital_twin")).parent.parent,
        "resources",
        "collada",
        file_name,
    )


def test_mesh_declaring_centimeters_loads_in_meters():
    """
    A mesh file stating that its coordinates are centimeters loads at its real size.

    The world is in meters throughout, so a file measuring its cube as 100 across in
    centimeters must arrive as a cube of one meter.
    """
    mesh = Mesh(filename=collada_fixture_path("centimeter_cube.dae"))

    assert mesh.mesh.extents == pytest.approx([1.0, 1.0, 1.0])


def test_mesh_declaring_no_units_is_taken_as_meters():
    """
    A mesh file that states no units is read as it is written.

    Without a declaration there is nothing to convert from, so the coordinates are
    already the meters the world expects.
    """
    mesh = Mesh(filename=collada_fixture_path("unitless_cube.dae"))

    assert mesh.mesh.extents == pytest.approx([100.0, 100.0, 100.0])


def test_declared_units_compose_with_the_meshs_own_scale():
    """
    A mesh keeps scaling by its own :attr:`~Mesh.scale` on top of the file's units.

    The two are independent: the file says what its numbers mean, the shape says how
    much to resize the result.
    """
    mesh = Mesh(
        filename=collada_fixture_path("centimeter_cube.dae"), scale=Scale(x=2, y=2, z=2)
    )

    assert mesh.mesh.extents == pytest.approx([2.0, 2.0, 2.0])


def test_stl_without_unit_metadata_loads_unchanged(tmp_path):
    """
    An STL carries no unit metadata at all, which must not be mistaken for a conversion
    request.
    """
    source = trimesh.creation.box(extents=(1.0, 2.0, 4.0))

    mesh = Mesh.from_trimesh(mesh=source, directory=tmp_path, file_type="stl")

    assert mesh.mesh.extents == pytest.approx([1.0, 2.0, 4.0])


# %% expressing a shape's mesh in another frame


def test_mesh_in_frame_applies_the_owning_bodys_world_transform():
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="map"))
        world.add_kinematic_structure_entity(kinematic_structure_entity=root)
        obstacle = Body(name=PrefixedName(name="obstacle"))
        world.add_connection(
            connection=FixedConnection(
                parent=root,
                child=obstacle,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=2.0, y=0.0, z=0.0, reference_frame=root
                ),
            )
        )
        shape = Box(scale=Scale(x=1.0, y=1.0, z=1.0))
        obstacle.collision.append(shape=shape)

    world_mesh = shape.mesh_in_frame(target_frame=root)

    np.testing.assert_allclose(
        world_mesh.bounds, shape.mesh.bounds + np.array([2.0, 0.0, 0.0])
    )


def test_mesh_in_frame_in_the_shapes_own_frame_matches_its_local_mesh():
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="map"))
        world.add_kinematic_structure_entity(kinematic_structure_entity=root)
        obstacle = Body(name=PrefixedName(name="obstacle"))
        world.add_connection(
            connection=FixedConnection.create_with_dofs(
                world=world, parent=root, child=obstacle
            )
        )
        shape = Box(scale=Scale(x=1.0, y=1.0, z=1.0))
        obstacle.collision.append(shape=shape)

    world_mesh = shape.mesh_in_frame(target_frame=obstacle)

    np.testing.assert_allclose(world_mesh.bounds, shape.mesh.bounds)


# %% json round trips


@pytest.mark.parametrize(
    "shape",
    [
        Sphere(radius=0.3),
        Cylinder(width=0.2, height=0.4),
        Box(scale=Scale(x=1.0, y=2.0, z=3.0)),
        Box(
            scale=Scale(x=1.0, y=1.0, z=1.0),
            color=Color.from_red_green_blue(red=0.1, green=0.2, blue=0.3, opacity=0.4),
            texture=Texture(file_path="/textures/wood.png"),
        ),
    ],
)
def test_a_shape_survives_a_json_round_trip(shape):
    """
    Shapes are read back by the same code that writes them, so what one half spells and
    the other half looks for can drift apart with nothing else noticing.
    """
    payload = shape.to_json()

    restored = from_json(payload)

    assert restored == shape
    assert restored.to_json() == payload


def test_a_mesh_restored_from_json_is_written_as_glb_whatever_file_it_came_from(
    tmp_path,
):
    mesh = Mesh.from_trimesh(
        mesh=trimesh.creation.box(), directory=tmp_path, file_type="stl"
    )

    restored = Mesh.from_json(data=mesh.to_json())

    assert Path(restored.filename).suffix == f".{MeshFileFormat.GLB}"


def test_a_mesh_keeps_its_positions_exactly_through_a_json_round_trip(tmp_path):
    """
    A mesh holds the positions its file stores, so serializing it loses nothing more,
    however far from the origin it lies.
    """
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.3)
    sphere.apply_translation([10.123456789, -7.3, 2.0])
    mesh = Mesh.from_trimesh(mesh=sphere, directory=tmp_path)

    restored = Mesh.from_json(data=mesh.to_json())

    np.testing.assert_array_equal(restored.mesh.vertices, mesh.mesh.vertices)


def test_serializing_a_mesh_holds_less_than_twice_the_memory_of_its_arrays(tmp_path):
    """
    A mesh is serialized whenever it changes or is synchronized, so its json must not
    take many times the memory of the mesh itself.
    """
    sphere = trimesh.creation.icosphere(subdivisions=5)
    sphere.visual.vertex_colors = np.tile([200, 50, 50, 128], (len(sphere.vertices), 1))
    mesh = Mesh.from_trimesh(mesh=sphere, directory=tmp_path)
    arrays = [mesh.mesh.vertices, mesh.mesh.faces, mesh.mesh.visual.vertex_colors]

    tracemalloc.start()
    payload = mesh.to_json()
    gc.collect()
    held, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert held < 2 * sum(np.asarray(array).nbytes for array in arrays)


# %% meshes of a ROS package in json


def test_a_mesh_in_a_package_is_serialized_without_its_geometry(installed_mesh_file):
    """
    A mesh whose file lies in an installed package is serialized by reference only.
    """
    payload = Mesh(filename=str(installed_mesh_file)).to_json()

    assert "mesh" not in payload


def test_a_received_package_mesh_reads_the_file_of_the_receiving_install(
    mesh_package_installer, tmp_path
):
    """
    A mesh received by its package URI reads the file of the receiver's install, not the
    sender's.
    """
    sender_file = mesh_package_installer(tmp_path / "sender")
    payload = Mesh(filename=str(sender_file)).to_json()
    receiver_file = mesh_package_installer(tmp_path / "receiver")

    received = Mesh.from_json(data=payload)

    assert received.local_file == receiver_file


def test_a_package_mesh_turned_within_its_file_keeps_its_vertices_through_serialization(
    installed_mesh_file,
):
    """
    A JSON round trip by package URI keeps the vertices of a mesh turned within its
    file.
    """
    mesh = Mesh(
        filename=str(installed_mesh_file),
        file_T_mesh=HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            pos_x=0.01, quat_w=math.sqrt(0.5), quat_x=math.sqrt(0.5)
        ),
    )

    deserialized = from_json(to_json(mesh))

    assert np.sort(deserialized.mesh.vertices, axis=0) == pytest.approx(
        np.sort(mesh.mesh.vertices, axis=0)
    )


# %% a prism of equilateral cross-section

PRISM_SIDE = 0.04
"""
Side of the triangular cross-section of the prism a test builds.
"""

PRISM_HEIGHT = 0.03
"""
Height of the prism a test builds.
"""

MESH_FILE_PRECISION = 1e-6
"""
How closely a mesh written to a file keeps its coordinates, in metres.
"""


def test_a_triangular_prism_has_the_side_and_height_it_is_built_with():
    prism = Mesh.triangular_prism(side=PRISM_SIDE, height=PRISM_HEIGHT)
    lower, upper = prism.mesh.bounds

    np.testing.assert_allclose(
        upper[1] - lower[1], PRISM_SIDE, atol=MESH_FILE_PRECISION
    )
    np.testing.assert_allclose(
        upper[2] - lower[2], PRISM_HEIGHT, atol=MESH_FILE_PRECISION
    )
    np.testing.assert_allclose(
        upper[0] - lower[0], PRISM_SIDE * math.sqrt(3) / 2, atol=MESH_FILE_PRECISION
    )


def test_a_triangular_prism_is_centred_on_its_bounding_box():
    """
    Centred on its bounding box rather than its centroid, the flat face and the apex
    stand equally far from the middle, so two fingers closing along x meet both.
    """
    prism = Mesh.triangular_prism(side=PRISM_SIDE, height=PRISM_HEIGHT)
    lower, upper = prism.mesh.bounds

    np.testing.assert_allclose(
        (lower + upper) / 2, np.zeros(3), atol=MESH_FILE_PRECISION
    )


def test_a_triangular_prism_points_its_apex_along_x():
    prism = Mesh.triangular_prism(side=PRISM_SIDE, height=PRISM_HEIGHT)
    vertices = prism.mesh.vertices
    apex_x = vertices[:, 0].max()
    face_x = vertices[:, 0].min()

    assert np.sum(np.isclose(vertices[:, 0], apex_x)) < np.sum(
        np.isclose(vertices[:, 0], face_x)
    )


# %% whether a mesh file is textured


@pytest.fixture
def two_textured_parts(tmp_path) -> Path:
    """
    :return: A file holding two boxes, each painted with a texture of its own.
    """
    scene = trimesh.Scene()
    for index in range(2):
        box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        box.apply_translation((2.0 * index, 0.0, 0.0))
        generator = np.random.default_rng(index)
        image = Image.fromarray(
            generator.integers(0, 255, (1024, 1024, 3), dtype=np.uint8)
        )
        box.visual = TextureVisuals(
            uv=generator.random((len(box.vertices), 2)),
            material=SimpleMaterial(image=image),
        )
        scene.add_geometry(box, geom_name=f"part_{index}")
    path = tmp_path / "two_textured_parts.glb"
    scene.export(path)
    return path


def test_a_file_painting_its_parts_with_textures_is_textured(two_textured_parts):
    assert Mesh(filename=str(two_textured_parts)).is_textured


def test_a_file_without_textures_is_not_textured(tmp_path):
    path = tmp_path / "box.stl"
    trimesh.creation.box(extents=(1.0, 1.0, 1.0)).export(path)

    assert not Mesh(filename=str(path)).is_textured


def test_telling_a_file_textured_does_not_merge_the_textures_of_its_parts(
    two_textured_parts,
):
    """
    Merging the parts of a file into one mesh packs their textures into one image, so
    telling whether the file is textured must not merge them.
    """
    tracemalloc.start()
    trimesh.load_mesh(str(two_textured_parts), process=False)
    _, merging_peak = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    Mesh(filename=str(two_textured_parts)).is_textured
    _, checking_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert checking_peak < merging_peak / 2


# %% meshes turned within their file

CYLINDER_FILE = (
    Path(files("semantic_digital_twin")).parent.parent
    / "resources"
    / "obj"
    / "cylinder.obj"
)
"""
A mesh file whose vertices are not symmetric under a quarter turn about the x axis.
"""


def turned_cylinder(scale: Scale) -> Mesh:
    """
    :param scale: The scale of the mesh.
    :return: The cylinder, whose own frame lies shifted and a quarter turn about the x
        axis within its file, placed off the origin of its body.
    """
    return Mesh(
        filename=str(CYLINDER_FILE),
        scale=scale,
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.3, y=-0.2, z=1.0, yaw=0.4
        ),
        file_T_mesh=HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            pos_x=0.01,
            pos_y=0.02,
            pos_z=0.03,
            quat_w=math.sqrt(0.5),
            quat_x=math.sqrt(0.5),
        ),
    )


def bounds_in_the_body(vertices: np.ndarray, body_T_vertices: np.ndarray) -> np.ndarray:
    """
    :return: The lower and upper corner of the vertices, given in a frame placed by
        ``body_T_vertices``, in the body's frame.
    """
    in_body = vertices @ body_T_vertices[:3, :3].T + body_T_vertices[:3, 3]
    return np.stack([in_body.min(axis=0), in_body.max(axis=0)])


def test_a_mesh_turned_within_its_file_keeps_its_vertices_through_serialization():
    """
    A JSON round trip keeps the vertices of a mesh turned within its file.
    """
    mesh = turned_cylinder(scale=Scale(x=0.5, y=0.6, z=0.7))

    deserialized = from_json(to_json(mesh))

    assert np.sort(deserialized.mesh.vertices, axis=0) == pytest.approx(
        np.sort(mesh.mesh.vertices, axis=0)
    )


def test_the_scaled_file_placed_at_its_file_origin_lies_where_the_mesh_does():
    """
    The file's scaled vertices, placed at the file origin, cover the mesh's bounds.
    """
    mesh = turned_cylinder(scale=Scale(x=0.5, y=0.5, z=0.5))

    placed_file = bounds_in_the_body(
        mesh.stored_mesh.vertices * mesh.scale.to_np(), mesh.file_origin.to_np()
    )

    assert placed_file == pytest.approx(
        bounds_in_the_body(mesh.mesh.vertices, mesh.origin.to_np())
    )


def test_an_unevenly_scaled_mesh_turned_within_its_file_has_no_file_origin():
    """
    No pose places the file of a mesh that is turned within it and scaled unevenly.
    """
    mesh = turned_cylinder(scale=Scale(x=0.5, y=0.6, z=0.7))

    with pytest.raises(MeshFileNotPlaceableByAPose):
        mesh.file_origin


# %% the colours a textured mesh shows


def test_a_textured_mesh_shows_its_texture_undimmed(tmp_path):
    """
    A texture-mapped mesh's material leaves the texture's colours as they are: its base
    colour factor, which a renderer multiplies into the texture, is white.
    """
    texture_file_path = tmp_path / "paint.png"
    Image.new("RGB", (2, 2), color=(240, 235, 230)).save(texture_file_path)
    triangle = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], process=False
    )

    mesh = Mesh.from_trimesh(
        mesh=triangle,
        uv=np.array([[0, 0], [1, 0], [0, 1]], dtype=float),
        texture_file_path=str(texture_file_path),
    )

    base_color_factor = mesh.unscaled_mesh.visual.material.baseColorFactor
    np.testing.assert_array_equal(base_color_factor, [255, 255, 255, 255])
