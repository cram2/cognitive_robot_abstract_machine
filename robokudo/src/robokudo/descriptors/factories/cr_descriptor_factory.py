"""
Build declarative camera-reader configurations without acquiring resources.
"""

from __future__ import annotations

from dataclasses import dataclass

# %% Imports
from krrood.patterns.classproperty import classproperty
from typing_extensions import Any

from robokudo.annotators.collection_reader import (
    CollectionReaderDescriptor,
    CollectionReaderParameters,
)
from robokudo.descriptors.camera_configs.config_cv_camera_without_depth import (
    OpenCVCameraConfig,
)
from robokudo.descriptors.camera_configs.config_filereader_playback import (
    FileReaderCameraConfig,
)
from robokudo.descriptors.camera_configs.config_foundation_stereo import (
    FoundationStereoCameraConfig,
)
from robokudo.descriptors.camera_configs.config_hsr_ros2 import HsrRos2CameraConfig
from robokudo.descriptors.camera_configs.config_kinect_robot import KinectCameraConfig
from robokudo.descriptors.camera_configs.config_kinect_robot_wo_transform import (
    KinectWoTfCameraConfig,
)
from robokudo.descriptors.camera_configs.config_mongodb_playback import (
    MongoCameraConfig,
)
from robokudo.descriptors.camera_configs.config_mujoco_rendering import (
    MujocoRenderingCameraConfiguration,
)
from robokudo.descriptors.camera_configs.config_orbbec import OrbbecCameraConfig
from robokudo.descriptors.camera_configs.config_orbbec_wo_transform import (
    OrbbecCameraConfig as OrbbecWithoutTransformCameraConfig,
)
from robokudo.descriptors.camera_configs.config_ray_tracing import (
    RayTracingCameraConfiguration,
)
from robokudo.descriptors.camera_configs.config_realsense import RealsenseCameraConfig
from robokudo.descriptors.camera_configs.config_stereo import StereoCameraConfig
from robokudo.descriptors.camera_configs.config_tiago import TiagoCameraConfig
from robokudo.descriptors.camera_configs.config_zed import ZedCameraConfig
from robokudo.descriptors.camera_configs.registry import CameraConfigRegistry
from robokudo.io.camera_interface import CameraInterface, KinectCameraInterface
from robokudo.io.camera_without_depth_interface import OpenCVCameraWithoutDepthInterface
from robokudo.io.file_reader_interface import RGBDFileReaderInterface
from robokudo.io.mujoco_rendering_camera_interface import (
    MujocoRenderingCameraInterface,
)
from robokudo.io.ray_tracing_camera_interface import (
    RayTracingCameraInterface,
)
from robokudo.io.rectified_depth_camera_interface import RectifiedDepthCameraInterface
from robokudo.io.storage_reader_interface import StorageReaderInterface


# %% Camera descriptor construction
@dataclass(kw_only=True)
class CollectionReaderDescriptorFactory:
    """
    Factory class for creating CollectionReader descriptors.
    """

    @classproperty
    def _camera_interface_types(cls) -> dict[str, type[CameraInterface]]:
        """
        Acquisition implementations selected by registered camera names.
        """
        return {
            MongoCameraConfig.registry_name: StorageReaderInterface,
            KinectCameraConfig.registry_name: KinectCameraInterface,
            KinectWoTfCameraConfig.registry_name: KinectCameraInterface,
            RealsenseCameraConfig.registry_name: KinectCameraInterface,
            TiagoCameraConfig.registry_name: KinectCameraInterface,
            OpenCVCameraConfig.registry_name: OpenCVCameraWithoutDepthInterface,
            OrbbecCameraConfig.registry_name: KinectCameraInterface,
            OrbbecWithoutTransformCameraConfig.registry_name: KinectCameraInterface,
            FileReaderCameraConfig.registry_name: RGBDFileReaderInterface,
            RayTracingCameraConfiguration.registry_name: RayTracingCameraInterface,
            MujocoRenderingCameraConfiguration.registry_name: MujocoRenderingCameraInterface,
            HsrRos2CameraConfig.registry_name: KinectCameraInterface,
            StereoCameraConfig.registry_name: RectifiedDepthCameraInterface,
            FoundationStereoCameraConfig.registry_name: RectifiedDepthCameraInterface,
            ZedCameraConfig.registry_name: RectifiedDepthCameraInterface,
        }

    @classmethod
    def create_descriptor(
        cls, *, camera: str, **kwargs: Any
    ) -> CollectionReaderDescriptor:
        """
        Create a CollectionReader descriptor for the specified camera.

        :param camera: The name of the camera to create a descriptor for.
        :param kwargs: Additional keyword arguments to pass to the camera configuration.
        :returns: A CollectionReader descriptor for the specified camera.
        :raises ValueError: If the given camera config name is not registered in the
            camera config registry.
        :raises TypeError: If the keyword arguments are invalid for the camera config
            class.
        """
        camera_configuration = CameraConfigRegistry.create_config(
            config_type=camera, **kwargs
        )
        return CollectionReaderDescriptor(
            parameters=CollectionReaderParameters.from_defaults(
                camera_configuration=camera_configuration,
                camera_interface_type=cls._camera_interface_types[camera],
            ),
        )
