"""
Tests of converting between the world's types and ROS 2 messages.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import geometry_msgs.msg as geometry_msgs
import pytest
from importlib.resources import files
from pathlib import Path

from krrood.utils import get_full_class_name
from semantic_digital_twin.adapters.package_resolver import PackageUriResolver
from semantic_digital_twin.adapters.ros.exceptions import (
    CannotConvertRos2ToSemDTError,
    CannotConvertSemDTToRos2Error,
)
from semantic_digital_twin.adapters.ros.msg_converter import (
    Ros2ToSemDTConverter,
    SemDTToRos2Converter,
)
from semantic_digital_twin.adapters.ros.ros2_to_semdt_converters import (
    LaserScanToSemDTConverter,
)
from semantic_digital_twin.adapters.ros.semdt_to_ros2_converters import (
    BoxToRos2Converter,
    PoseToRos2Converter,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Vector3Dimensional,
    Quaternion,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world_description.geometry import (
    Box,
    Scale,
    Cylinder,
    Sphere,
    Mesh,
)
from krrood_image.color import Color


# %% transforms naming both frames


def test_convert_transform(cylinder_bot_world):
    transform = geometry_msgs.TransformStamped()
    transform.header.frame_id = "map"
    transform.child_frame_id = "bot"
    transform.transform.translation.x = 1.0
    transform.transform.rotation.x = 1.0
    transform.transform.rotation.w = 0.0
    transformation_matrix = Ros2ToSemDTConverter.convert(
        data=transform, world=cylinder_bot_world
    )
    position = transformation_matrix.position.evaluate()
    rotation = transformation_matrix.quaternion.evaluate()
    assert position[0] == transform.transform.translation.x
    assert position[1] == transform.transform.translation.y
    assert position[2] == transform.transform.translation.z

    assert rotation[0] == transform.transform.rotation.x
    assert rotation[1] == transform.transform.rotation.y
    assert rotation[2] == transform.transform.rotation.z
    assert rotation[3] == transform.transform.rotation.w
    assert transformation_matrix.child_frame == cylinder_bot_world.get_body_by_name(
        name="bot"
    )
    assert transformation_matrix.reference_frame == cylinder_bot_world.get_body_by_name(
        name="map"
    )

    transform2 = SemDTToRos2Converter.convert(data=transformation_matrix)
    assert transform == transform2


# %% transforms that name fewer frames


def test_convert_transform_without_frames(cylinder_bot_world):
    transform = geometry_msgs.Transform()
    transform.translation.x = 1.0
    transform.translation.y = -2.0
    transform.translation.z = 0.5
    transform.rotation.z = 1.0
    transform.rotation.w = 0.0

    transformation_matrix = Ros2ToSemDTConverter.convert(
        data=transform, world=cylinder_bot_world
    )

    expected = HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
        pos_x=transform.translation.x,
        pos_y=transform.translation.y,
        pos_z=transform.translation.z,
        quat_x=transform.rotation.x,
        quat_y=transform.rotation.y,
        quat_z=transform.rotation.z,
        quat_w=transform.rotation.w,
    )
    assert (transformation_matrix.to_np() == expected.to_np()).all()
    assert transformation_matrix.reference_frame is None
    assert transformation_matrix.child_frame is None


def test_convert_transform_stamped_without_a_child_frame(cylinder_bot_world):
    transform = geometry_msgs.TransformStamped()
    transform.header.frame_id = "map"
    transform.transform.rotation.w = 1.0

    transformation_matrix = Ros2ToSemDTConverter.convert(
        data=transform, world=cylinder_bot_world
    )

    assert transformation_matrix.reference_frame == cylinder_bot_world.get_body_by_name(
        name="map"
    )
    assert transformation_matrix.child_frame is None


# %% other spatial messages


def test_convert_point_stamped(cylinder_bot_world):
    point_msg = geometry_msgs.PointStamped()
    point_msg.header.frame_id = "map"
    point_msg.point.x = 1.0
    point_msg.point.y = 2.0
    point_msg.point.z = 3.0

    point = Ros2ToSemDTConverter.convert(data=point_msg, world=cylinder_bot_world)
    coords = point.evaluate()

    assert coords[0] == point_msg.point.x
    assert coords[1] == point_msg.point.y
    assert coords[2] == point_msg.point.z

    assert point.reference_frame == cylinder_bot_world.get_body_by_name(name="map")

    point_msg2 = SemDTToRos2Converter.convert(data=point)
    assert point_msg == point_msg2


def test_convert_quaternion(cylinder_bot_world):
    quat_msg = geometry_msgs.QuaternionStamped()
    quat_msg.header.frame_id = "map"
    quat_msg.quaternion.x = 1.0
    quat_msg.quaternion.y = 0.0
    quat_msg.quaternion.z = 0.0
    quat_msg.quaternion.w = 0.0

    quat = Ros2ToSemDTConverter.convert(data=quat_msg, world=cylinder_bot_world)
    values = quat.evaluate()

    assert values[0] == quat_msg.quaternion.x
    assert values[1] == quat_msg.quaternion.y
    assert values[2] == quat_msg.quaternion.z
    assert values[3] == quat_msg.quaternion.w

    assert quat.reference_frame == cylinder_bot_world.get_body_by_name(name="map")

    quat_msg2 = SemDTToRos2Converter.convert(data=quat)
    assert quat_msg == quat_msg2


def test_convert_vector3(cylinder_bot_world):
    vec_msg = geometry_msgs.Vector3Stamped()
    vec_msg.header.frame_id = "map"
    vec_msg.vector.x = -1.0
    vec_msg.vector.y = 0.5
    vec_msg.vector.z = 2.5

    vec = Ros2ToSemDTConverter.convert(data=vec_msg, world=cylinder_bot_world)
    values = vec.evaluate()

    assert values[0] == vec_msg.vector.x
    assert values[1] == vec_msg.vector.y
    assert values[2] == vec_msg.vector.z

    assert vec.reference_frame == cylinder_bot_world.get_body_by_name(name="map")

    vec_msg2 = SemDTToRos2Converter.convert(data=vec)
    assert vec_msg == vec_msg2


def test_convert_pose_stamped(cylinder_bot_world):
    pose_msg = geometry_msgs.PoseStamped()
    pose_msg.header.frame_id = "map"
    pose_msg.pose.position.x = 1.2
    pose_msg.pose.position.y = -0.4
    pose_msg.pose.position.z = 0.7
    pose_msg.pose.orientation.x = 0.0
    pose_msg.pose.orientation.y = 0.0
    pose_msg.pose.orientation.z = 0.0
    pose_msg.pose.orientation.w = 1.0

    pose = Ros2ToSemDTConverter.convert(data=pose_msg, world=cylinder_bot_world)

    pos = pose.position.evaluate()
    quat = pose.quaternion.evaluate()

    assert pos[0] == pose_msg.pose.position.x
    assert pos[1] == pose_msg.pose.position.y
    assert pos[2] == pose_msg.pose.position.z

    assert quat[0] == pose_msg.pose.orientation.x
    assert quat[1] == pose_msg.pose.orientation.y
    assert quat[2] == pose_msg.pose.orientation.z
    assert quat[3] == pose_msg.pose.orientation.w

    assert pose.reference_frame == cylinder_bot_world.get_body_by_name(name="map")

    pose_msg2 = SemDTToRos2Converter.convert(data=pose)
    assert pose_msg == pose_msg2


def test_convert_pose(cylinder_bot_world):
    pose_msg = geometry_msgs.Pose()
    pose_msg.position.x = 1.2
    pose_msg.position.y = -0.4
    pose_msg.position.z = 0.7
    pose_msg.orientation.x = 0.0
    pose_msg.orientation.y = 0.0
    pose_msg.orientation.z = 0.0
    pose_msg.orientation.w = 1.0

    pose = Ros2ToSemDTConverter.convert(data=pose_msg, world=cylinder_bot_world)

    pos = pose.position.evaluate()
    quat = pose.quaternion.evaluate()

    assert pos[0] == pose_msg.position.x
    assert pos[1] == pose_msg.position.y
    assert pos[2] == pose_msg.position.z

    assert quat[0] == pose_msg.orientation.x
    assert quat[1] == pose_msg.orientation.y
    assert quat[2] == pose_msg.orientation.z
    assert quat[3] == pose_msg.orientation.w

    pose_msg2 = PoseToRos2Converter.convert(data=pose)
    assert pose_msg == pose_msg2


def test_no_frame_id(cylinder_bot_world):
    transform = SemDTToRos2Converter.convert(
        data=HomogeneousTransformationMatrix3Dimensional()
    )
    assert transform.header.frame_id == ""
    assert transform.child_frame_id == ""
    for spatial_type in [
        Pose3Dimensional(),
        Point3Dimensional(),
        Vector3Dimensional(),
        Quaternion(),
    ]:
        assert SemDTToRos2Converter.convert(data=spatial_type).header.frame_id == ""

    transformation_matrix = Ros2ToSemDTConverter.convert(
        data=geometry_msgs.TransformStamped(), world=cylinder_bot_world
    )
    assert transformation_matrix.reference_frame is None
    assert transformation_matrix.child_frame is None
    for message in [
        geometry_msgs.PointStamped(),
        geometry_msgs.QuaternionStamped(),
        geometry_msgs.Vector3Stamped(),
        geometry_msgs.PoseStamped(),
    ]:
        spatial_type = Ros2ToSemDTConverter.convert(
            data=message, world=cylinder_bot_world
        )
        assert spatial_type.reference_frame is None


def test_convert_box_shape(cylinder_bot_world):
    box = Box(
        scale=Scale(x=1, y=2, z=3),
        color=Color(),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1,
            y=2,
            z=3,
            reference_frame=cylinder_bot_world.get_body_by_name(name="map"),
        ),
    )
    shape = SemDTToRos2Converter.convert(data=box)

    box2 = Ros2ToSemDTConverter.convert(data=shape, world=cylinder_bot_world)
    assert box == box2

    shape2 = SemDTToRos2Converter.convert(data=box2)
    assert shape == shape2


def test_convert_cylinder_shape(cylinder_bot_world):
    cylinder = Cylinder(
        width=1.0,
        height=2.0,
        color=Color(),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1.0,
            y=2.0,
            z=3.0,
            reference_frame=cylinder_bot_world.get_body_by_name(name="map"),
        ),
    )
    shape = SemDTToRos2Converter.convert(data=cylinder)

    cylinder2 = Ros2ToSemDTConverter.convert(data=shape, world=cylinder_bot_world)
    assert cylinder == cylinder2

    shape2 = SemDTToRos2Converter.convert(data=cylinder2)
    assert shape == shape2


def test_convert_sphere_shape(cylinder_bot_world):
    sphere = Sphere(
        radius=1.0,
        color=Color(),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1.0,
            y=2.0,
            z=3.0,
            reference_frame=cylinder_bot_world.get_body_by_name(name="map"),
        ),
    )
    shape = SemDTToRos2Converter.convert(data=sphere)

    sphere2 = Ros2ToSemDTConverter.convert(data=shape, world=cylinder_bot_world)
    assert sphere == sphere2

    shape2 = SemDTToRos2Converter.convert(data=sphere2)
    assert shape == shape2


def test_convert_mesh_shape(cylinder_bot_world):
    """
    A mesh survives the round-trip through a ROS 2 marker.
    """
    stl_file = PackageUriResolver().resolve(
        uri="package://iai_objects/objects/jeroen_cup.stl"
    )
    mesh = Mesh(
        filename=stl_file,
        color=Color.from_red_green_blue(red=0.0, green=0.0, blue=0.0, opacity=0.0),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1,
            y=2,
            z=3,
            reference_frame=cylinder_bot_world.get_body_by_name(name="map"),
        ),
    )
    shape = SemDTToRos2Converter.convert(data=mesh)

    mesh2 = Ros2ToSemDTConverter.convert(data=shape, world=cylinder_bot_world)
    assert mesh == mesh2

    shape2 = SemDTToRos2Converter.convert(data=mesh2)
    assert shape == shape2


# %% drawing a mesh from its file


def textured_chair(cylinder_bot_world) -> Mesh:
    """
    :return: A mesh whose file paints it with a texture, placed in the map of
        `cylinder_bot_world`.
    """
    ply_directory = os.path.join(
        Path(files("semantic_digital_twin")).parent.parent, "resources", "ply"
    )
    return Mesh.from_ply_file(
        ply_file_path=os.path.join(ply_directory, "chair.ply"),
        texture_file_path=os.path.join(ply_directory, "chair_texture.png"),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            reference_frame=cylinder_bot_world.get_body_by_name(name="map")
        ),
    )


def test_a_textured_mesh_is_drawn_with_the_materials_of_its_file(cylinder_bot_world):
    marker = SemDTToRos2Converter.convert(data=textured_chair(cylinder_bot_world))

    assert marker.mesh_use_embedded_materials


def test_drawing_a_mesh_leaves_its_geometry_unloaded(cylinder_bot_world):
    """
    The marker refers to the mesh's file, so converting it must not keep the mesh's
    geometry and textures in memory.
    """
    mesh = textured_chair(cylinder_bot_world)

    SemDTToRos2Converter.convert(data=mesh)

    assert "mesh" not in vars(mesh)


# %% mesh files that move between machines


def map_origin(world) -> HomogeneousTransformationMatrix3Dimensional:
    """
    :return: The identity pose in the map of the given world.
    """
    return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        reference_frame=world.get_body_by_name(name="map")
    )


def test_a_mesh_in_a_package_is_published_by_package_uri(
    cylinder_bot_world, installed_mesh_file
):
    mesh = Mesh(
        filename=str(installed_mesh_file), origin=map_origin(cylinder_bot_world)
    )

    marker = SemDTToRos2Converter.convert(data=mesh)

    assert marker.mesh_resource == "package://mesh_package/meshes/jeroen_cup.stl"


def test_a_mesh_outside_any_package_is_published_by_file_uri(
    cylinder_bot_world, tmp_path
):
    """
    A mesh whose file lies in no package is published with a ``file://`` URI.
    """
    mesh_file = tmp_path / "jeroen_cup.stl"
    shutil.copy(
        PackageUriResolver().resolve(
            uri="package://iai_objects/objects/jeroen_cup.stl"
        ),
        mesh_file,
    )
    mesh = Mesh(filename=str(mesh_file), origin=map_origin(cylinder_bot_world))

    marker = SemDTToRos2Converter.convert(data=mesh)

    assert marker.mesh_resource == f"file://{mesh_file}"


def test_a_package_uri_mesh_is_found_in_the_local_install(
    cylinder_bot_world, installed_mesh_file
):
    marker = SemDTToRos2Converter.convert(
        data=Mesh(
            filename=str(installed_mesh_file), origin=map_origin(cylinder_bot_world)
        )
    )

    mesh = Ros2ToSemDTConverter.convert(data=marker, world=cylinder_bot_world)

    assert mesh.filename == str(installed_mesh_file)


def test_a_package_mesh_received_as_json_is_published_by_package_uri(
    cylinder_bot_world, installed_mesh_file
):
    """
    A visualizer on another machine can open a received mesh only through the package it
    lies in, never through a file the receiving process wrote.
    """
    sent = Mesh(filename=str(installed_mesh_file))
    received = Mesh.from_json(data=sent.to_json())
    for mesh in (sent, received):
        mesh.origin.reference_frame = cylinder_bot_world.get_body_by_name(name="map")

    marker = SemDTToRos2Converter.convert(data=received)

    assert marker.mesh_resource == SemDTToRos2Converter.convert(data=sent).mesh_resource


# %% meshes turned within their file


def test_a_mesh_turned_within_its_file_is_drawn_from_its_file_origin(
    cylinder_bot_world, tmp_path
):
    """
    The marker of a mesh turned within its file is posed at the mesh's file origin.
    """
    mesh_file = tmp_path / "jeroen_cup.stl"
    shutil.copy(
        PackageUriResolver().resolve(
            uri="package://iai_objects/objects/jeroen_cup.stl"
        ),
        mesh_file,
    )
    mesh = Mesh(
        filename=str(mesh_file),
        origin=map_origin(cylinder_bot_world),
        file_T_mesh=HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            pos_x=0.01, quat_w=0.5**0.5, quat_x=0.5**0.5
        ),
    )

    marker = SemDTToRos2Converter.convert(data=mesh)

    assert marker.pose == PoseToRos2Converter.convert(data=mesh.file_origin.pose)


# %% nothing converts the given object


def test_a_message_no_converter_handles_is_reported_as_unconvertible_to_semdt():
    with pytest.raises(CannotConvertRos2ToSemDTError):
        Ros2ToSemDTConverter.get_to_converter(input_obj=object())


def test_an_object_no_converter_handles_is_reported_as_unconvertible_to_ros2():
    with pytest.raises(CannotConvertSemDTToRos2Error):
        SemDTToRos2Converter.get_to_converter(input_obj=object())


# %% discovery in a process that imported nothing else


def run_cold_import_script(script_name: str) -> str:
    """
    :param script_name: Name of the script beside this module to run.
    :return: What the script printed, with surrounding whitespace removed.
    """
    result = subprocess.run(
        [sys.executable, str(Path(__file__).parent / script_name)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout.strip()


def test_converters_are_found_without_anything_having_imported_them():
    found = run_cold_import_script("converter_lookup_from_cold_import.py")

    assert found.splitlines() == [
        LaserScanToSemDTConverter.__name__,
        BoxToRos2Converter.__name__,
    ]


def test_a_message_is_serializable_once_its_serializer_module_is_imported():
    serialized_type = run_cold_import_script(
        "message_serialization_from_cold_import.py"
    )

    assert serialized_type == get_full_class_name(geometry_msgs.Point)
