"""
Simulated RGB-D camera interface backed by the SemDT ray tracer.
"""

from __future__ import annotations

import time

from robokudo.common_analysis_structure import (
    CommonAnalysisStructure,
    CommonAnalysisStructureViews,
)
from robokudo.descriptors.camera_configs.config_ray_tracing import (
    RayTracingCameraConfiguration,
)
from robokudo.io.camera_interface import CameraInterface
from robokudo.io.ray_tracing_context import (
    RayTracingContext,
    RayTracingContextResolver,
)
from robokudo.types.camera import CameraObservation
from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel
from semantic_digital_twin.datastructures.camera_rendering import RenderedRGBDFrame
from semantic_digital_twin.world import World

# %% Semantic Digital Twin ray-tracer interface


class RayTracingCameraInterface(CameraInterface):
    """
    Render RGB-D camera data from a Semantic Digital Twin world.

    The interface orchestrates context resolution, rendering, and publication of one
    coherent semantic camera observation into the common analysis structure.
    """

    def __init__(self, camera_config: RayTracingCameraConfiguration) -> None:
        """
        Initialize the camera interface.

        :param camera_config: Ray-tracer camera configuration descriptor.
        """
        super().__init__(camera_config)
        self.context_resolver = RayTracingContextResolver(camera_config=camera_config)
        """
        Resolver for the configured world and semantic camera.
        """

    def has_new_data(self) -> bool:
        """
        Report whether rendered camera data is available.

        :return: Always ``True`` because simulated frames are rendered on demand.
        """
        return True

    def set_data(
        self, *, common_analysis_structure: CommonAnalysisStructure, world: World
    ) -> None:
        """
        Render a simulated RGB-D frame and write it into the common analysis structure.

        A camera rendering a scene world of its own is placed in ``world`` at its pose
        in that scene.

        :param common_analysis_structure: Common analysis structure that receives
            rendered camera data and frame metadata.
        :param world: The world perception perceives into.
        """
        context = self.context_resolver.resolve(perception_world=world)
        frame = context.world.ray_tracer.render(
            context.camera, rgb_mode=self.camera_config.rgb_mode
        )
        camera_model = frame.camera_model

        timestamp_ns = time.time_ns()
        self._write_frame_to_common_analysis_structure(
            common_analysis_structure=common_analysis_structure,
            world=world,
            context=context,
            frame=frame,
            camera_model=camera_model,
            timestamp_ns=timestamp_ns,
        )

    def _write_frame_to_common_analysis_structure(
        self,
        *,
        common_analysis_structure: CommonAnalysisStructure,
        world: World,
        context: RayTracingContext,
        frame: RenderedRGBDFrame,
        camera_model: PinholeCameraModel,
        timestamp_ns: int,
    ) -> None:
        """
        Publish one rendered frame and its semantic camera state.

        :param common_analysis_structure: Common analysis structure receiving the frame.
        :param world: The world perception perceives into.
        :param context: World and camera used to render the frame.
        :param frame: Aligned rendered image products.
        :param camera_model: Effective pinhole model used for rendering.
        :param timestamp_ns: Frame timestamp in nanoseconds since the epoch.
        """
        camera = context.camera

        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.COLOR_IMAGE,
            value=frame.color_bgr.swapaxes(0, 1).copy(),
        )
        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.DEPTH_IMAGE,
            value=frame.depth_in_millimeters.swapaxes(0, 1).copy(),
        )
        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.COLOR_TO_DEPTH_RATIO,
            value=self.camera_config.color_to_depth_ratio,
        )
        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.OBJECT_IMAGE,
            value=frame.segmentation.swapaxes(0, 1).copy(),
        )
        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.BODY_COLORS, value=frame.body_colors
        )
        common_analysis_structure.set_ref(
            view_name=CommonAnalysisStructureViews.GROUND_TRUTH_WORLD_REFERENCE,
            value=context.world,
        )
        if context.world is world:
            common_analysis_structure.camera_observation = CameraObservation(
                camera=camera,
                effective_camera_model=camera_model,
                world_T_camera=camera.root.global_transform,
                timestamp_nanoseconds=timestamp_ns,
            )
            return
        camera_frame = camera.root.name.name
        self.store_camera_observation(
            common_analysis_structure=common_analysis_structure,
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
