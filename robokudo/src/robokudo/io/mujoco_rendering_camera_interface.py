"""
Simulated RGB-D camera interface that renders a SemDT world with MuJoCo.
"""

from __future__ import annotations

from semantic_digital_twin.adapters.mujoco_camera_rendering import MujocoCameraRenderer
from semantic_digital_twin.datastructures.camera_rendering import RenderedRGBDFrame

from robokudo.descriptors.camera_configs.config_mujoco_rendering import (
    MujocoRenderingCameraConfiguration,
)
from robokudo.io.ray_tracing_camera_interface import RenderedCameraInterface
from robokudo.io.ray_tracing_context import RayTracingContext

# %% MuJoCo rendering interface


class MujocoRenderingCameraInterface(RenderedCameraInterface):
    """
    Render RGB-D camera data from a Semantic Digital Twin world with MuJoCo.
    """

    def __init__(
        self, camera_configuration: MujocoRenderingCameraConfiguration
    ) -> None:
        """
        Initialize the camera interface.

        :param camera_configuration: MuJoCo rendering camera configuration descriptor.
        """
        super().__init__(camera_configuration)
        self.camera_renderer: MujocoCameraRenderer | None = None
        """
        Renderer of the resolved world, created with the first frame.
        """

    def render_frame(self, *, context: RayTracingContext) -> RenderedRGBDFrame:
        if self.camera_renderer is None:
            self.camera_renderer = MujocoCameraRenderer(
                world=context.world, lighting=self.camera_configuration.lighting
            )
        return self.camera_renderer.render(camera=context.camera)
