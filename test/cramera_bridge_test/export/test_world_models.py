"""
The models and free objects of a world written into a bundle.
"""

from __future__ import annotations

import numpy
import trimesh
import pytest

from cramera_bridge.exceptions import MissingMeshFile
from cramera_bridge.export.assets import FileWork, MeshFormat
from cramera_bridge.export.textures import TexturedSurface
from cramera_bridge.export.world_models import (
    ENVIRONMENT_MODEL_NAME,
    ObjectFiles,
    WorldModels,
)
from cramera_bridge.geometry import NumericPose, PublishedColor, PublishedScale
from cramera_bridge.names import class_path
from cramera_bridge.robots import RobotParts, RobotRoster
from cramera_bridge.world_objects import WorldObjects
from cramera_protocol.bundle.files import BundleFile
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Milk,
    Table,
)
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from semantic_digital_twin.world_description.geometry import Box, Color, Scale

from cramera_protocol.bundle.scene import ModelKey

from ..dataset.worlds import (
    BRICKS_TEXTURE,
    CollidingBoxes,
    CUP_MESH,
    PACKAGED_CUP,
    UV_MAPPED_MESH,
    WrittenSurface,
)

MESH_DIRECTORY = "test"
"""
The folder below ``meshes`` the tests write meshes to.
"""

# %% models


def test_free_objects_are_left_out_of_the_environment(kitchen, tmp_path):
    objects = WorldObjects(kitchen.world).objects()
    bundle = WorldModels(kitchen.world, tmp_path, MESH_DIRECTORY).write(objects, None)
    [environment] = bundle.models
    assert environment.name == ENVIRONMENT_MODEL_NAME
    assert environment.robot is False
    assert environment.links == len(kitchen.world.bodies) - len(objects) + 1
    assert (tmp_path / environment.urdf).is_file()
    assert bundle.robot is None


def test_the_environment_names_no_cameras(kitchen, tmp_path):
    bundle = WorldModels(kitchen.world, tmp_path, MESH_DIRECTORY).write([], None)
    [environment] = bundle.models
    assert environment.cameras is None


@pytest.fixture(scope="module")
def robot_bundle(robot_world, tmp_path_factory):
    directory = tmp_path_factory.mktemp("robot_bundle")
    models = WorldModels(robot_world.world, directory, MESH_DIRECTORY)
    return models.write([], robot_world.robot)


def test_a_robot_model_is_identified_and_posed(robot_world, robot_bundle):
    [robot_model] = [model for model in robot_bundle.models if model.robot]
    assert robot_model.identifier == RobotRoster.identifier(robot_world.robot)
    assert (
        robot_model.pose
        == NumericPose.of_entity(robot_world.world, robot_world.robot.root).published()
    )
    assert "pr2/torso_lift_joint" in robot_model.movable_joints


def test_the_selected_robot_carries_its_parts(robot_world, robot_bundle):
    parts = RobotParts(robot_world.world, robot_world.robot).descriptions()
    assert robot_bundle.robot.part_annotations == parts
    assert robot_bundle.robot.base_body == str(robot_world.robot.root.name)
    assert robot_bundle.robot.parts == {part.name: part.links for part in parts}


def test_each_robot_model_carries_its_label_and_cameras(robot_world, robot_bundle):
    cameras = RobotParts(robot_world.world, robot_world.robot).camera_descriptions()
    [robot_model] = [model for model in robot_bundle.models if model.robot]
    assert robot_model.cameras == cameras
    assert robot_model.label == RobotRoster.label(robot_world.robot)


def test_a_robot_without_cameras_names_none(tmp_path):
    # readers from before robot cameras read the model as they always did
    boxes = CollidingBoxes.build()
    bundle = WorldModels(boxes.world, tmp_path, MESH_DIRECTORY).write([], boxes.robot)
    [robot_model] = [model for model in bundle.models if model.robot]
    assert ModelKey.CAMERAS not in robot_model.to_json()


def test_the_bundle_names_the_class_of_each_entity(robot_world, robot_bundle):
    classes = robot_bundle.classes
    [robot_model] = [model for model in robot_bundle.models if model.robot]
    parts = RobotParts(robot_world.world, robot_world.robot).annotations()
    assert classes.world == class_path(type(robot_world.world))
    assert classes.models == {robot_model.name: class_path(type(robot_world.robot))}
    assert classes.bodies[str(robot_world.robot.root.name)] == class_path(
        type(robot_world.robot.root)
    )
    assert classes.connections["pr2/torso_lift_joint"] == class_path(
        ScrewAxisConnection
    )
    assert classes.annotations == {
        str(part.name): class_path(type(part)) for part in parts
    }
    assert set(classes.annotations) == {
        part.name for part in robot_bundle.robot.part_annotations
    }


def test_a_free_object_is_named_with_its_class(kitchen, tmp_path):
    objects = WorldObjects(kitchen.world).objects()
    bundle = WorldModels(kitchen.world, tmp_path, MESH_DIRECTORY).write(objects, None)
    assert bundle.classes.bodies[str(kitchen.cup.name)] == class_path(type(kitchen.cup))
    assert bundle.classes.annotations == {}


def test_the_bundle_names_the_annotations_of_the_environment(kitchen, tmp_path):
    with kitchen.world.modify_world():
        kitchen.world.add_semantic_annotation(
            semantic_annotation=Table(
                name=PrefixedName(name="kitchen_table"), root=kitchen.table
            )
        )
        kitchen.world.add_semantic_annotation(
            semantic_annotation=Milk(
                name=PrefixedName(name="milk_carton"), root=kitchen.milk
            )
        )
    objects = WorldObjects(kitchen.world).objects()
    bundle = WorldModels(kitchen.world, tmp_path, MESH_DIRECTORY).write(objects, None)
    [table, milk] = bundle.annotations
    assert (table.name, table.class_path) == ("kitchen_table", class_path(Table))
    assert table.bodies == [str(kitchen.table.name)]
    assert (milk.name, milk.class_path) == ("milk_carton", class_path(Milk))
    assert milk.bodies == [str(kitchen.milk.name)]
    assert str(kitchen.milk.name) in {str(body.name) for body in objects}


def test_the_robot_and_its_parts_are_no_annotations_of_the_scene(robot_bundle):
    assert robot_bundle.classes.annotations
    assert robot_bundle.annotations == []


def test_the_robot_alone_leaves_no_environment(robot_bundle):
    assert all(model.robot for model in robot_bundle.models)


# %% objects


def spawn_of(world, body):
    return NumericPose.of_entity(world, body).published()


def test_a_single_box_is_written_as_a_box(kitchen, tmp_path):
    description = ObjectFiles(tmp_path).describe(
        kitchen.table, "table", spawn_of(kitchen.world, kitchen.table)
    )
    shape = kitchen.table.visual.shapes[0]
    assert description.box == PublishedScale(shape.scale).published()
    assert description.color == PublishedColor(shape.color).hexadecimal()
    assert description.mesh is None
    assert description.height == shape.scale.z


def test_a_single_mesh_is_copied_with_its_material_library(kitchen, tmp_path):
    key = str(kitchen.cup.id)
    description = ObjectFiles(tmp_path).describe(
        kitchen.cup, key, spawn_of(kitchen.world, kitchen.cup)
    )
    assert description.key == key
    assert description.identifier == str(kitchen.cup.name)
    assert description.mesh == f"{BundleFile.OBJECT_MESHES}/{key}/{CUP_MESH.name}"
    assert (tmp_path / description.mesh).read_bytes() == CUP_MESH.read_bytes()
    assert description.material_library == f"{BundleFile.OBJECT_MESHES}/{key}/cup.mtl"


def test_a_mesh_named_by_its_ros_package_is_copied(kitchen, tmp_path, ros_package):
    [mesh] = kitchen.cup.visual.shapes
    mesh.filename = PACKAGED_CUP
    key = str(kitchen.cup.id)
    description = ObjectFiles(tmp_path / "bundle").describe(
        kitchen.cup, key, spawn_of(kitchen.world, kitchen.cup)
    )
    assert description.mesh == f"{BundleFile.OBJECT_MESHES}/{key}/{CUP_MESH.name}"
    copied = tmp_path / "bundle" / description.mesh
    assert copied.read_bytes() == CUP_MESH.read_bytes()


def test_a_missing_mesh_file_is_an_error(kitchen, tmp_path):
    [mesh] = kitchen.cup.visual.shapes
    mesh.filename = str(tmp_path / "absent" / CUP_MESH.name)
    with pytest.raises(MissingMeshFile):
        ObjectFiles(tmp_path / "bundle").describe(
            kitchen.cup, str(kitchen.cup.id), spawn_of(kitchen.world, kitchen.cup)
        )


def test_other_shapes_become_one_combined_mesh(kitchen, tmp_path):
    cylinder = kitchen.milk.visual.shapes[0]
    cylinder.color = Color.from_red_green_blue(red=0.2, green=0.4, blue=0.8)
    description = ObjectFiles(tmp_path).describe(
        kitchen.milk, "milk", spawn_of(kitchen.world, kitchen.milk)
    )
    assert description.mesh.endswith(".obj")
    assert (tmp_path / description.mesh).is_file()
    assert description.height == pytest.approx(cylinder.height)
    assert description.color == PublishedColor(cylinder.color).hexadecimal()


def written_materials(path):
    """
    :param path: A binary glTF file.
    :return: The materials of its meshes.
    """
    return [
        mesh.visual.material for mesh in trimesh.load_scene(str(path)).geometry.values()
    ]


def test_a_translucent_shape_keeps_its_opacity(kitchen, tmp_path):
    description = ObjectFiles(tmp_path).describe(
        kitchen.milk, "milk", spawn_of(kitchen.world, kitchen.milk)
    )
    [material] = written_materials(tmp_path / description.mesh)
    assert description.mesh.endswith(MeshFormat.GLB)
    assert material.alphaMode == "BLEND"
    assert material.baseColorFactor[3] == round(0.5 * 255)


def test_only_the_translucent_shapes_of_a_body_blend(kitchen, tmp_path):
    kitchen.milk.visual.shapes.append(
        Box(
            scale=Scale(x=0.1, y=0.1, z=0.1),
            color=Color.from_red_green_blue(red=0.6, green=0.4, blue=0.2),
        )
    )
    description = ObjectFiles(tmp_path).describe(
        kitchen.milk, "milk", spawn_of(kitchen.world, kitchen.milk)
    )
    materials = written_materials(tmp_path / description.mesh)
    assert sorted(material.alphaMode for material in materials) == [
        "BLEND",
        "OPAQUE",
    ]
    assert sorted(material.baseColorFactor[3] for material in materials) == [
        round(0.5 * 255),
        255,
    ]


def test_a_textured_box_is_written_with_its_image(textured, tmp_path):
    description = ObjectFiles(tmp_path).describe(
        textured.wall, "wall", spawn_of(textured.world, textured.wall)
    )
    [box] = textured.wall.visual.shapes
    surface = WrittenSurface(tmp_path / description.mesh)
    assert description.box is None
    assert surface.path.suffix == MeshFormat.GLB
    assert numpy.array_equal(surface.image(), WrittenSurface.pixels_of(BRICKS_TEXTURE))
    assert surface.mesh().extents == pytest.approx(box.scale.to_np()[:3])
    assert description.height == box.scale.z


def test_a_mesh_with_a_texture_its_file_does_not_name_is_written_with_it(
    textured, tmp_path
):
    description = ObjectFiles(tmp_path).describe(
        textured.panel, "panel", spawn_of(textured.world, textured.panel)
    )
    surface = WrittenSurface(tmp_path / description.mesh)
    assert surface.path.suffix == MeshFormat.GLB
    assert numpy.array_equal(surface.image(), WrittenSurface.pixels_of(BRICKS_TEXTURE))
    assert description.material_library is None


def test_a_mesh_without_a_texture_is_copied(textured, tmp_path):
    description = ObjectFiles(tmp_path).describe(
        textured.bare_panel,
        "bare_panel",
        spawn_of(textured.world, textured.bare_panel),
    )
    assert (tmp_path / description.mesh).read_bytes() == UV_MAPPED_MESH.read_bytes()


def test_textured_parts_keep_their_repeated_textures(textured, tmp_path):
    """
    Parts of one body whose mesh files carry their textures keep each texture repeating
    across them, rather than squeezed into one combined image.
    """
    description = ObjectFiles(tmp_path).describe(
        textured.tiled_floor,
        "tiled_floor",
        spawn_of(textured.world, textured.tiled_floor),
    )
    surface = WrittenSurface(tmp_path / description.mesh)
    parts = list(trimesh.load_scene(str(surface.path)).geometry.values())
    expected_uv = [shape.mesh.visual.uv for shape in textured.tiled_floor.visual.shapes]
    assert surface.path.suffix == MeshFormat.GLB
    assert [part.visual.uv.max() for part in parts] == [uv.max() for uv in expected_uv]
    for part in parts:
        assert numpy.array_equal(
            numpy.asarray(part.visual.material.baseColorTexture.convert("RGB")),
            WrittenSurface.pixels_of(BRICKS_TEXTURE),
        )


def test_a_body_without_shapes_gets_no_geometry_and_no_colour(kitchen, tmp_path):
    spawn = spawn_of(kitchen.world, kitchen.frame)
    description = ObjectFiles(tmp_path).describe(kitchen.frame, "frame", spawn)
    assert description.spawn == spawn
    assert (description.mesh, description.box, description.color) == (None,) * 3
    assert not tmp_path.joinpath(BundleFile.OBJECT_MESHES).exists()


# %% file work set aside


def bundle_files(directory):
    """
    :return: Every file below the directory by its relative path, with its content.
    """
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("world_fixture", ["kitchen", "textured"])
def test_file_work_set_aside_writes_the_same_bundle_once_done(
    world_fixture, request, tmp_path
):
    world = request.getfixturevalue(world_fixture).world
    objects = WorldObjects(world).objects()
    drawn = [body for body in world.bodies if ObjectFiles.shapes_of(body)]

    def write(directory, work):
        models = WorldModels(world, directory, MESH_DIRECTORY, work).write(
            objects, None
        )
        files = ObjectFiles(directory, work)
        return models, [
            files.describe(body, body.name.name, spawn_of(world, body))
            for body in drawn
        ]

    at_once = write(tmp_path / "at_once", FileWork())
    work = FileWork(deferred=True)
    set_aside = write(tmp_path / "set_aside", work)
    assert not (tmp_path / "set_aside").exists()
    work.finish()
    assert set_aside == at_once
    assert bundle_files(tmp_path / "set_aside") == bundle_files(tmp_path / "at_once")


def test_set_aside_file_work_reads_no_mesh_file_for_its_textures_until_done(
    textured, tmp_path, monkeypatch
):
    told = []
    of = TexturedSurface.of
    monkeypatch.setattr(
        TexturedSurface, "of", lambda shape: told.append(shape) or of(shape)
    )
    work = FileWork(deferred=True)
    WorldModels(textured.world, tmp_path, MESH_DIRECTORY, work).write([], None)
    drafted = len(told)
    work.finish()
    assert drafted == 0
    assert len(told) == len(
        [shape for body in textured.world.bodies for shape in body.visual.shapes]
    )
