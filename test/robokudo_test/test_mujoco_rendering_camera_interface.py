"""
Tests for the camera interface that renders a world with MuJoCo, and for the camera
configuration that selects it.
"""

from __future__ import annotations

# %% Imports
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.typing import NDArray
from physics_simulators.mujoco_simulator import MujocoSimulator
from robokudo.cas import CAS, CASViews
from robokudo.descriptors.camera_configs.base_camera_config import BaseCameraConfig
from robokudo.descriptors.camera_configs.config_mujoco_rendering import (
    MujocoRenderingCameraConfiguration,
)
from robokudo.descriptors.camera_configs.config_ray_tracing import (
    RayTracingCameraConfiguration,
    RenderedCameraConfiguration,
    WorldDescriptorSource,
)
from robokudo.descriptors.camera_configs.registry import CameraConfigRegistry
from robokudo.descriptors.factories.cr_descriptor_factory import (
    CollectionReaderDescriptorFactory,
)
from robokudo.io.mujoco_rendering_camera_interface import (
    MujocoRenderingCameraInterface,
)
from robokudo.io.ray_tracing_camera_interface import RayTracingCameraInterface
from semantic_digital_twin.adapters.mujoco_camera_rendering import (
    MujocoCameraLighting,
    MujocoCameraRenderer,
)
from semantic_digital_twin.datastructures.camera_rendering import RenderedRGBDFrame
from semantic_digital_twin.world import World
from typing_extensions import Iterator

# %% Configuration and interface selection


def test_descriptor_factory_creates_the_configuration_and_selects_the_interface() -> (
    None
):
    """
    A collection reader created for the registry name of the configuration holds a
    configuration with the given world source and lighting and reads from the interface
    that renders with MuJoCo.
    """
    source = WorldDescriptorSource(descriptor_name="world_semdt_raytracer_cylinders")
    lighting = MujocoCameraLighting(ambient_intensity=0.3, diffuse_intensity=0.7)

    descriptor = CollectionReaderDescriptorFactory.create_descriptor(
        camera=MujocoRenderingCameraConfiguration.registry_name,
        source=source,
        lighting=lighting,
    )

    configuration = descriptor.parameters.camera_configuration
    assert type(configuration) is MujocoRenderingCameraConfiguration
    assert configuration.source is source
    assert configuration.lighting is lighting
    assert descriptor.parameters.camera_interface_type is MujocoRenderingCameraInterface


def test_rendered_cameras_are_configured_alike() -> None:
    """
    A MuJoCo-rendered camera is configured with the world source and the color-to-depth
    ratio a ray-traced camera is configured with, and defaults to the same.
    """
    mujoco_rendering = MujocoRenderingCameraConfiguration()
    ray_tracing = RayTracingCameraConfiguration()

    assert isinstance(mujoco_rendering, RenderedCameraConfiguration)
    assert isinstance(ray_tracing, RenderedCameraConfiguration)
    assert mujoco_rendering.source == ray_tracing.source
    assert mujoco_rendering.color_to_depth_ratio == ray_tracing.color_to_depth_ratio


def test_configuration_defaults_to_the_default_lighting_of_the_renderer() -> None:
    """
    A camera that is configured with no lighting renders in the lighting a renderer has
    by default.
    """
    assert (
        MujocoRenderingCameraConfiguration().lighting
        == MujocoCameraRenderer(world=World()).lighting
    )


def test_what_rendered_cameras_share_is_no_camera_configuration() -> None:
    """
    The registry takes what rendered cameras share for no camera configuration, so
    registering anew leaves each rendered camera under its own name.
    """
    CameraConfigRegistry.register_all()

    assert not issubclass(RenderedCameraConfiguration, BaseCameraConfig)
    assert (
        type(
            CameraConfigRegistry.create_config(
                config_type=RayTracingCameraConfiguration.registry_name
            )
        )
        is RayTracingCameraConfiguration
    )


# %% Published frames


@pytest.fixture
def tabletop_interface() -> Iterator[MujocoRenderingCameraInterface]:
    """
    An interface that renders the tabletop world, whose renderer is closed after the
    test.
    """
    interface = MujocoRenderingCameraInterface(
        MujocoRenderingCameraConfiguration(
            source=WorldDescriptorSource(
                descriptor_name="world_semdt_raytracer_tabletop"
            )
        )
    )
    yield interface
    if interface.camera_renderer is not None:
        interface.camera_renderer.close()


@pytest.fixture
def mocked_render(
    tabletop_interface: MujocoRenderingCameraInterface, monkeypatch: pytest.MonkeyPatch
) -> Mock:
    """
    The rendering of every camera renderer, replaced by a mock that returns a small
    frame of the tabletop camera whose pixels all show the root of the camera.
    """
    camera = tabletop_interface.context_resolver.resolve(
        perception_world=World()
    ).camera
    frame = RenderedRGBDFrame(
        color_bgr=np.zeros((2, 3, 3), dtype=np.uint8),
        depth_in_millimeters=np.full((2, 3), 1000, dtype=np.uint16),
        segmentation=np.full((2, 3), camera.root.index, dtype=np.int32),
        body_colors=[],
        camera_model=camera.camera_model,
    )
    render = Mock(return_value=frame)
    monkeypatch.setattr(MujocoCameraRenderer, "render", render)
    return render


def test_interface_publishes_the_frame_mujoco_renders(
    tabletop_interface: MujocoRenderingCameraInterface, mocked_render: Mock
) -> None:
    """
    The interface renders the resolved camera with a renderer of the resolved world and
    publishes row-first images from the width-first frame.
    """
    world = World()
    context = tabletop_interface.context_resolver.resolve(perception_world=world)
    frame = mocked_render.return_value
    cas = CAS()

    tabletop_interface.set_data(cas=cas, world=world)

    mocked_render.assert_called_once_with(camera=context.camera)
    assert tabletop_interface.camera_renderer.world is context.world
    np.testing.assert_array_equal(cas.color_image, frame.color_bgr.swapaxes(0, 1))
    np.testing.assert_array_equal(
        cas.depth_image, frame.depth_in_millimeters.swapaxes(0, 1)
    )
    np.testing.assert_array_equal(
        cas.get(view_name=CASViews.OBJECT_IMAGE), frame.segmentation.swapaxes(0, 1)
    )
    assert cas.get(view_name=CASViews.BODY_COLORS) == frame.body_colors
    assert cas.camera_observation.effective_camera_model is frame.camera_model
    assert cas.ground_truth_world_ref is context.world


def test_interface_keeps_its_renderer_between_frames(
    tabletop_interface: MujocoRenderingCameraInterface, mocked_render: Mock
) -> None:
    """
    Every frame is rendered by the renderer the first frame created.
    """
    tabletop_interface.set_data(cas=CAS(), world=World())
    first_renderer = tabletop_interface.camera_renderer
    tabletop_interface.set_data(cas=CAS(), world=World())

    assert tabletop_interface.camera_renderer is first_renderer


def test_interface_renders_in_the_lighting_of_its_configuration(
    tabletop_interface: MujocoRenderingCameraInterface, mocked_render: Mock
) -> None:
    """
    The renderer of the interface renders in the lighting its camera is configured with.
    """
    lighting = MujocoCameraLighting(ambient_intensity=0.3, diffuse_intensity=0.7)
    tabletop_interface.camera_configuration.lighting = lighting

    tabletop_interface.set_data(cas=CAS(), world=World())

    assert tabletop_interface.camera_renderer.lighting is lighting


def bodies_around_each_pixel(*, object_image: NDArray[np.int32]) -> NDArray[np.int32]:
    """
    :param object_image: The body each pixel of an image shows.
    :return: Along a last axis, the bodies each pixel and its eight neighbours show.
    """
    height, width = object_image.shape
    padded_image = np.pad(object_image, 1, mode="edge")
    return np.stack(
        [
            padded_image[row : row + height, column : column + width]
            for row in range(3)
            for column in range(3)
        ],
        axis=-1,
    )


@pytest.mark.skipif(
    not MujocoSimulator.offscreen_rendering_available(),
    reason="MuJoCo can create no OpenGL context here",
)
def test_interface_publishes_what_the_ray_tracing_interface_publishes(
    tabletop_interface: MujocoRenderingCameraInterface,
) -> None:
    """
    The frame MuJoCo renders of the tabletop world shows each body of the world where
    the ray-traced frame shows it, up to the pixel on its outline, in the same color, at
    the same depth and with the same camera state.
    """
    ray_tracing_interface = RayTracingCameraInterface(
        RayTracingCameraConfiguration(
            source=tabletop_interface.camera_configuration.source
        )
    )
    ray_traced_cas, cas = CAS(), CAS()
    ray_tracing_interface.set_data(cas=ray_traced_cas, world=World())

    tabletop_interface.set_data(cas=cas, world=World())

    object_image = cas.get(view_name=CASViews.OBJECT_IMAGE)
    ray_traced_object_image = ray_traced_cas.get(view_name=CASViews.OBJECT_IMAGE)
    shows_the_same_body = object_image == ray_traced_object_image
    assert cas.color_image.shape == ray_traced_cas.color_image.shape
    assert cas.color_image.dtype == ray_traced_cas.color_image.dtype
    assert object_image.dtype == ray_traced_object_image.dtype
    assert set(np.unique(object_image)) == set(np.unique(ray_traced_object_image))
    assert np.all(
        np.any(
            bodies_around_each_pixel(object_image=ray_traced_object_image)
            == object_image[:, :, np.newaxis],
            axis=-1,
        )
    )
    np.testing.assert_array_equal(
        cas.color_image[shows_the_same_body],
        ray_traced_cas.color_image[shows_the_same_body],
    )
    np.testing.assert_allclose(
        cas.depth_image[shows_the_same_body].astype(np.int64),
        ray_traced_cas.depth_image[shows_the_same_body].astype(np.int64),
        atol=1,
    )
    assert (
        cas.camera_observation.effective_camera_model
        == ray_traced_cas.camera_observation.effective_camera_model
    )
    np.testing.assert_allclose(
        cas.camera_observation.world_T_camera.to_np(),
        ray_traced_cas.camera_observation.world_T_camera.to_np(),
    )
