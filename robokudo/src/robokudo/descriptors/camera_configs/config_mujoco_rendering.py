"""
The camera configuration that renders images of a world with MuJoCo.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.adapters.mujoco_camera_rendering import MujocoCameraLighting

from robokudo.descriptors.camera_configs.base_camera_config import BaseCameraConfig
from robokudo.descriptors.camera_configs.config_ray_tracing import (
    RenderedCameraConfiguration,
)

# %% MuJoCo rendering configuration


@dataclass(slots=True, kw_only=True)
class MujocoRenderingCameraConfiguration(RenderedCameraConfiguration, BaseCameraConfig):
    """
    Configuration for a simulated RGB-D camera whose images MuJoCo renders of the visual
    shapes of a SemDT world, in the colors of the ray tracer unless :attr:`lighting`
    shades them.

    .. note:: Needs an OpenGL context: without a display, set ``MUJOCO_GL=egl`` before
        MuJoCo is imported.
    """

    @classproperty
    def registry_name(cls) -> str:
        """
        Identifier selecting this camera configuration.
        """
        return "mujoco_rendering"

    interface_type: str = "MujocoRenderingCameraInterface"
    """
    Camera interface selected by the collection-reader factory.
    """
    lighting: MujocoCameraLighting = field(default_factory=MujocoCameraLighting)
    """
    Light the colors of the rendered images are rendered in.
    """
