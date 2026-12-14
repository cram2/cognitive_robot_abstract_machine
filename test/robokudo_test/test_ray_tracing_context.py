"""
Tests that the ray tracing camera configuration selects the rendering camera and its
pose.
"""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from robokudo.descriptors.camera_configs.config_ray_tracing import (
    RayTracingCameraConfiguration,
    RuntimeRobotWorldSource,
    WorldDescriptorSource,
)
from robokudo.descriptors.worlds.world_semdt_raytracer_cylinders import WorldDescriptor
from robokudo.io.exceptions import (
    CameraAnnotationMissing,
    CameraPoseOverrideUnavailable,
    RobotAnnotationAmbiguous,
    RobotAnnotationMissing,
)
from robokudo.io.ray_tracing_context import (
    RayTracingContext,
    RayTracingContextResolver,
)
from semantic_digital_twin.datastructures.camera_model import (
    FieldOfViewCameraModel,
)
from semantic_digital_twin.datastructures.field_of_view import FieldOfView
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Camera, RobotCamera
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

# %% Semantic camera selection


def test_resolver_selects_named_descriptor_camera() -> None:
    """
    A camera named by the source is the one taken from the descriptor's world.
    """
    world = WorldDescriptor().world
    [camera] = world.get_semantic_annotations_by_type(semantic_annotation_type=Camera)
    source = WorldDescriptorSource(camera_name=camera.name)

    selected_camera = RayTracingContextResolver._select_descriptor_camera(
        world=world, source=source
    )

    assert selected_camera is camera


def test_resolver_rejects_unknown_camera_name() -> None:
    """
    A camera name the descriptor's world lacks raises :class:`CameraAnnotationMissing`.
    """
    world = WorldDescriptor().world
    source = WorldDescriptorSource(camera_name=PrefixedName(name="unknown_camera"))

    with pytest.raises(CameraAnnotationMissing):
        RayTracingContextResolver._select_descriptor_camera(world=world, source=source)


def test_resolver_rejects_world_without_camera_annotation() -> None:
    """
    A ray-traced world must declare the semantic camera it renders from.
    """
    world = World()
    with pytest.raises(CameraAnnotationMissing):
        RayTracingContextResolver._select_descriptor_camera(
            world=world, source=WorldDescriptorSource()
        )


# %% Runtime robot camera selection


def test_resolver_uses_runtime_robots_default_camera() -> None:
    """
    Without a camera name, the camera is the default camera of the robot in the world.
    """
    world = Mock(spec=World)
    robot = Mock(spec=AbstractRobot)
    camera = Mock(spec=RobotCamera)
    robot.get_default_camera.return_value = camera
    world.get_semantic_annotations_by_type.return_value = [robot]
    resolver = RayTracingContextResolver(
        camera_configuration=RayTracingCameraConfiguration(
            source=RuntimeRobotWorldSource()
        )
    )

    context = resolver.resolve(perception_world=world)

    assert isinstance(context, RayTracingContext)
    assert context.world is world
    assert context.camera is camera
    robot.get_default_camera.assert_called_once_with()


def test_resolver_retries_runtime_lookup_after_world_becomes_available() -> None:
    """
    A robot that appears in the world after a failed lookup is found by the next lookup.
    """
    unavailable_world = Mock(spec=World)
    unavailable_world.get_semantic_annotations_by_type.return_value = []
    available_world = Mock(spec=World)
    robot = Mock(spec=AbstractRobot)
    camera = Mock(spec=RobotCamera)
    robot.get_default_camera.return_value = camera
    available_world.get_semantic_annotations_by_type.return_value = [robot]
    resolver = RayTracingContextResolver(
        camera_configuration=RayTracingCameraConfiguration(
            source=RuntimeRobotWorldSource()
        )
    )

    with pytest.raises(RobotAnnotationMissing):
        resolver.resolve(perception_world=unavailable_world)

    context = resolver.resolve(perception_world=available_world)
    assert context.world is available_world
    assert context.camera is camera


def test_resolver_selects_named_robot_default_camera() -> None:
    """
    The default camera of the robot named by the source is taken, not another robot's.
    """
    world = Mock(spec=World)
    selected_robot = Mock(spec=AbstractRobot)
    selected_robot.name = PrefixedName(name="selected_robot")
    other_robot = Mock(spec=AbstractRobot)
    other_robot.name = PrefixedName(name="other_robot")
    camera = Mock(spec=RobotCamera)
    selected_robot.get_default_camera.return_value = camera
    world.get_semantic_annotations_by_type.return_value = [
        other_robot,
        selected_robot,
    ]
    source = RuntimeRobotWorldSource(robot_name=selected_robot.name)
    selected_camera = RayTracingContextResolver._select_runtime_robot_camera(
        world=world, source=source
    )

    assert selected_camera is camera
    other_robot.get_default_camera.assert_not_called()


def test_resolver_rejects_ambiguous_runtime_robot_selection() -> None:
    """
    Without a robot name, a world holding two robots raises
    :class:`RobotAnnotationAmbiguous`.
    """
    world = Mock(spec=World)
    first_robot = Mock(spec=AbstractRobot)
    first_robot.name = PrefixedName(name="first_robot")
    second_robot = Mock(spec=AbstractRobot)
    second_robot.name = PrefixedName(name="second_robot")
    world.get_semantic_annotations_by_type.return_value = [first_robot, second_robot]
    source = RuntimeRobotWorldSource()
    with pytest.raises(RobotAnnotationAmbiguous):
        RayTracingContextResolver._select_runtime_robot_camera(
            world=world, source=source
        )


# %% Camera pose


def test_resolver_preserves_camera_pose_without_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Resolution without an override preserves the descriptor pose without applying one.
    """
    descriptor = WorldDescriptor()
    world = descriptor.world
    [camera] = world.get_semantic_annotations_by_type(semantic_annotation_type=Camera)
    descriptor_pose = camera.root.global_transform.to_np().copy()
    module_loader = Mock()
    module_loader.load_world_descriptor.return_value = descriptor
    resolver = RayTracingContextResolver(
        camera_configuration=RayTracingCameraConfiguration(
            source=WorldDescriptorSource()
        ),
        module_loader=module_loader,
    )
    apply_camera_pose = Mock(wraps=RayTracingContextResolver._apply_camera_pose)
    monkeypatch.setattr(resolver, "_apply_camera_pose", apply_camera_pose)

    context = resolver.resolve(perception_world=World())

    apply_camera_pose.assert_not_called()
    assert context.camera is camera
    np.testing.assert_array_equal(camera.root.global_transform.to_np(), descriptor_pose)


def test_resolver_applies_camera_pose_override_once() -> None:
    """
    The first camera load applies the override without pinning later motion.
    """
    camera_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=-0.8,
        y=0.2,
        z=1.4,
        roll=-2.0,
        yaw=-0.4,
    )
    descriptor = WorldDescriptor()
    world = descriptor.world
    [camera] = world.get_semantic_annotations_by_type(semantic_annotation_type=Camera)
    config = RayTracingCameraConfiguration(
        source=WorldDescriptorSource(camera_pose=camera_pose)
    )
    module_loader = Mock()
    module_loader.load_world_descriptor.return_value = descriptor
    resolver = RayTracingContextResolver(
        camera_configuration=config, module_loader=module_loader
    )

    context = resolver.resolve(perception_world=World())

    assert context.camera is camera
    np.testing.assert_allclose(
        camera.root.parent_connection.origin.to_np(), camera_pose.to_np()
    )

    later_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=-0.7,
        y=0.3,
        z=1.2,
        reference_frame=camera.root.parent_connection.parent,
        child_frame=camera.root,
    )
    with world.modify_world():
        camera.root.parent_connection.origin = later_pose

    assert resolver.resolve(perception_world=World()).camera is camera
    np.testing.assert_allclose(
        camera.root.parent_connection.origin.to_np(), later_pose.to_np()
    )


def test_resolver_rejects_pose_override_for_world_root_camera() -> None:
    """
    A camera without a mutable parent connection cannot be repositioned.
    """
    world = World()
    camera_body = Body(name=PrefixedName(name="root_camera"))
    camera = Camera(
        name=PrefixedName(name="root_camera"),
        root=camera_body,
        camera_model=FieldOfViewCameraModel(angular_extent=FieldOfView()),
    )
    with world.modify_world():
        world.add_body(body=camera_body)
        world.add_semantic_annotation(semantic_annotation=camera)
    with pytest.raises(CameraPoseOverrideUnavailable):
        RayTracingContextResolver._apply_camera_pose(
            world=world,
            camera=camera,
            camera_pose=HomogeneousTransformationMatrix3Dimensional(),
        )
