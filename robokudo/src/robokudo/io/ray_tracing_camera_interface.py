"""
Simulated RGB-D camera interfaces that render a SemDT world, and the one backed by the
SemDT ray tracer.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel
from semantic_digital_twin.datastructures.camera_rendering import RenderedRGBDFrame
from semantic_digital_twin.world import World

from robokudo.cas import CAS, CASViews
from robokudo.descriptors.camera_configs.config_ray_tracing import (
    RayTracingCameraConfiguration,
    RenderedCameraConfiguration,
)
from robokudo.io.camera_interface import CameraInterface
from robokudo.io.ray_tracing_context import (
    RayTracingContext,
    RayTracingContextResolver,
)
from robokudo.types.camera import CameraObservation

# %% Semantic Digital Twin rendering interface


class RenderedCameraInterface(CameraInterface, ABC):
    """
    Render RGB-D camera data from a Semantic Digital Twin world.

    The interface orchestrates context resolution, rendering, and publication of one
    coherent semantic camera observation into the CAS.
    """

    def __init__(self, camera_configuration: RenderedCameraConfiguration) -> None:
        """
        Initialize the camera interface.

        :param camera_configuration: Rendered camera configuration descriptor.
        """
        super().__init__(camera_configuration)
        self.context_resolver = RayTracingContextResolver(
            camera_configuration=camera_configuration
        )
        """
        Resolver for the configured world and semantic camera.
        """

    def has_new_data(self) -> bool:
        """
        Report whether rendered camera data is available.

        :return: Always ``True`` because simulated frames are rendered on demand.
        """
        return True

    def set_data(self, *, cas: CAS, world: World) -> None:
        """
        Render a simulated RGB-D frame and write it into the CAS.

        A camera rendering a scene world of its own is placed in ``world`` at its pose
        in that scene.

        :param cas: CAS that receives rendered camera data and frame metadata.
        :param world: The world perception perceives into.
        """
        context = self.context_resolver.resolve(perception_world=world)
        frame = self.render_frame(context=context)
        camera_model = frame.camera_model

        timestamp_ns = time.time_ns()
        self._write_frame_to_cas(
            cas=cas,
            world=world,
            context=context,
            frame=frame,
            camera_model=camera_model,
            timestamp_ns=timestamp_ns,
        )

    @abstractmethod
    def render_frame(self, *, context: RayTracingContext) -> RenderedRGBDFrame:
        """
        Render the camera of a resolved context.

        :param context: World and camera to render.
        :return: Aligned rendered image products.
        """

    def _write_frame_to_cas(
        self,
        *,
        cas: CAS,
        world: World,
        context: RayTracingContext,
        frame: RenderedRGBDFrame,
        camera_model: PinholeCameraModel,
        timestamp_ns: int,
    ) -> None:
        """
        Publish one rendered frame and its semantic camera state.

        :param cas: CAS receiving the frame.
        :param world: The world perception perceives into.
        :param context: World and camera used to render the frame.
        :param frame: Aligned rendered image products.
        :param camera_model: Effective pinhole model used for rendering.
        :param timestamp_ns: Frame timestamp in nanoseconds since the epoch.
        """
        camera = context.camera

        cas.set(
            view_name=CASViews.COLOR_IMAGE, value=frame.color_bgr.swapaxes(0, 1).copy()
        )
        cas.set(
            view_name=CASViews.DEPTH_IMAGE,
            value=frame.depth_in_millimeters.swapaxes(0, 1).copy(),
        )
        cas.set(
            view_name=CASViews.COLOR_TO_DEPTH_RATIO,
            value=self.camera_configuration.color_to_depth_ratio,
        )
        cas.set(
            view_name=CASViews.OBJECT_IMAGE,
            value=frame.segmentation.swapaxes(0, 1).copy(),
        )
        cas.set(view_name=CASViews.BODY_COLORS, value=frame.body_colors)
        cas.set_ref(
            view_name=CASViews.GROUND_TRUTH_WORLD_REFERENCE, value=context.world
        )
        if context.world is world:
            cas.camera_observation = CameraObservation(
                camera=camera,
                effective_camera_model=camera_model,
                world_T_camera=camera.root.global_transform,
                timestamp_nanoseconds=timestamp_ns,
            )
            return
        camera_frame = camera.root.name.name
        self.store_camera_observation(
            cas=cas,
            world=world,
            camera_model=camera_model,
            camera_frame=camera_frame,
            timestamp_nanoseconds=timestamp_ns,
            modalities=camera.modalities,
            world_T_camera=self.bind_world_T_camera(
                world=world,
                reference_frame=context.world.root.name.name,
                camera_frame=camera_frame,
                world_T_camera=camera.root.global_transform,
            ),
        )


# %% Semantic Digital Twin ray-tracer interface


class RayTracingCameraInterface(RenderedCameraInterface):
    """
    Render RGB-D camera data from a Semantic Digital Twin world with its ray tracer.
    """

    def __init__(self, camera_configuration: RayTracingCameraConfiguration) -> None:
        """
        Initialize the camera interface.

        :param camera_configuration: Ray-tracer camera configuration descriptor.
        """
        super().__init__(camera_configuration)

    def render_frame(self, *, context: RayTracingContext) -> RenderedRGBDFrame:
        return context.world.ray_tracer.render(
            camera=context.camera,
            rgb_mode=self.camera_configuration.color_rendering_mode,
        )
