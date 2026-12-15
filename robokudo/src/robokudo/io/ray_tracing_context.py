"""
Resolve the Semantic Digital Twin world and camera used for rendering.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Camera
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF

from robokudo.descriptors.camera_configs.config_ray_tracing import (
    RayTracingCameraConfiguration,
    RuntimeRobotWorldSource,
    WorldDescriptorSource,
)
from robokudo.io.exceptions import (
    CameraAnnotationAmbiguous,
    CameraAnnotationMissing,
    CameraPoseOverrideUnavailable,
    RobotAnnotationAmbiguous,
    RobotAnnotationMissing,
)
from robokudo.utils.module_loader import ModuleLoader

# %% Resolved camera context


@dataclass(kw_only=True)
class RayTracingContext:
    """
    Pair the semantic world with the camera used to render it.
    """

    world: World
    """
    Semantic world rendered for the current camera source.
    """

    camera: Camera
    """
    Semantic camera that supplies pose, calibration, and range.
    """


# %% Context resolution


@dataclass(eq=False, kw_only=True)
class RayTracingContextResolver:
    """
    Resolve and cache a ray-tracing context from a configured world source.
    """

    camera_configuration: RayTracingCameraConfiguration
    """
    Camera configuration whose source is resolved.
    """

    module_loader: ModuleLoader = field(default_factory=ModuleLoader)
    """
    Loader for configured Semantic Digital Twin world descriptors.
    """

    _context: RayTracingContext | None = field(default=None, init=False, repr=False)
    """
    Cached world-camera pair after successful source resolution.
    """

    def resolve(self, *, perception_world: World) -> RayTracingContext:
        """
        Resolve and cache a complete world-camera pair.

        A descriptor source renders a scene world of its own; a runtime robot source
        renders ``perception_world``. Failed runtime resolution remains uncached so a
        later synchronization attempt can make the robot and its camera available.

        :param perception_world: The world perception perceives into.
        :return: World and camera used for rendered frames.
        """
        if self._context is not None:
            return self._context

        source = self.camera_configuration.source
        if isinstance(source, WorldDescriptorSource):
            world = self._load_descriptor_world(source=source)
            camera = self._select_descriptor_camera(world=world, source=source)
            if source.camera_pose is not None:
                self._apply_camera_pose(
                    world=world, camera=camera, camera_pose=source.camera_pose
                )
        else:
            world = perception_world
            camera = self._select_runtime_robot_camera(world=world, source=source)
        self._context = RayTracingContext(world=world, camera=camera)
        return self._context

    @staticmethod
    def _apply_camera_pose(
        *,
        world: World,
        camera: Camera,
        camera_pose: HomogeneousTransformationMatrix3Dimensional,
    ) -> None:
        """
        Apply the configured initial camera pose.

        :param world: Scene world that owns the camera connection.
        :param camera: Selected semantic camera.
        :param camera_pose: Initial camera-root pose.
        :raises CameraPoseOverrideUnavailable: If the camera attachment is immutable.
        """
        parent_connection = camera.root.parent_connection
        if not isinstance(parent_connection, Connection6DoF):
            raise CameraPoseOverrideUnavailable(
                camera_name=camera.name.name,
                connection_type=(
                    None
                    if parent_connection is None
                    else parent_connection.__class__.__name__
                ),
            )

        reference_frame = camera_pose.reference_frame or parent_connection.parent
        reference_T_camera = HomogeneousTransformationMatrix3Dimensional(
            data=camera_pose,
            reference_frame=reference_frame,
            child_frame=camera.root,
        )
        with world.modify_world():
            parent_connection.origin = reference_T_camera

    @staticmethod
    def _select_descriptor_camera(
        *,
        world: World,
        source: WorldDescriptorSource,
    ) -> Camera:
        """
        Select a camera declared by a standalone world descriptor.

        :param world: Descriptor world containing camera annotations.
        :param source: Descriptor source carrying the optional exact camera name.
        :return: Camera that provides the rendered frame.
        :raises CameraAnnotationMissing: If a configured camera does not exist.
        :raises CameraAnnotationAmbiguous: If automatic selection is ambiguous.
        """
        cameras = world.get_semantic_annotations_by_type(
            semantic_annotation_type=Camera
        )
        camera_name = source.camera_name
        if camera_name is not None:
            named_cameras = [camera for camera in cameras if camera.name == camera_name]
            if len(named_cameras) == 0:
                raise CameraAnnotationMissing(camera_name=str(camera_name))
            if len(named_cameras) > 1:
                raise CameraAnnotationAmbiguous(
                    camera_names=tuple(str(camera.name) for camera in named_cameras)
                )
            return named_cameras[0]

        if len(cameras) == 1:
            return cameras[0]
        if len(cameras) > 1:
            raise CameraAnnotationAmbiguous(
                camera_names=tuple(str(camera.name) for camera in cameras)
            )
        raise CameraAnnotationMissing()

    def _load_descriptor_world(self, *, source: WorldDescriptorSource) -> World:
        """
        Load the standalone world described by ``source``.

        :param source: Descriptor module coordinates.
        :return: Newly constructed descriptor world.
        """
        world_descriptor = self.module_loader.load_world_descriptor(
            ros_package_name=source.ros_package,
            module_name=source.descriptor_name,
        )
        return world_descriptor.world

    @staticmethod
    def _select_runtime_robot_camera(
        *,
        world: World,
        source: RuntimeRobotWorldSource,
    ) -> Camera:
        """
        Select the runtime robot and return its default camera.

        :param world: Runtime world containing robot annotations.
        :param source: Runtime source carrying the optional exact robot name.
        :return: Default camera selected through the robot's Coraplex-compatible API.
        """
        robots = world.get_semantic_annotations_by_type(
            semantic_annotation_type=AbstractRobot
        )
        robot_name = source.robot_name
        if robot_name is not None:
            robots = [robot for robot in robots if robot.name == robot_name]
            if len(robots) == 0:
                raise RobotAnnotationMissing(robot_name=str(robot_name))

        if len(robots) == 1:
            return robots[0].get_default_camera()
        if len(robots) > 1:
            raise RobotAnnotationAmbiguous(
                robot_names=tuple(str(robot.name) for robot in robots)
            )
        raise RobotAnnotationMissing()
