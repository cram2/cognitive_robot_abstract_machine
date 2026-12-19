"""
Run tabletop segmentation on the Kinect topics used by the legacy demo.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.statechart.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.statechart.plane import PlaneAnnotator
from robokudo.annotators.statechart.pointcloud_cluster_extractor import (
    PointCloudClusterExtractor,
)
from robokudo.annotators.statechart.pointcloud_crop import PointcloudCropAnnotator
from robokudo.annotators.statechart.world_updating import WorldUpdatingAnnotator
from robokudo.descriptors.camera_configs.config_kinect_robot_wo_transform import (
    KinectWoTfCameraConfig,
)
from robokudo.io.camera_interface import KinectCameraInterface
from robokudo.statechart.nodes import CameraReaderNode, PerceptionPipeline
from robokudo.statechart.analysis_engine import StatechartAnalysisEngine
from robokudo.statechart.perception_context import PerceptionContext

if TYPE_CHECKING:
    from cramph.context import StatechartContext

# %% Tabletop perception


@dataclass(kw_only=True)
class AnalysisEngine(StatechartAnalysisEngine):
    """
    Segment objects on a tabletop and update the world when the camera pose is known.
    """

    def build(self, *, context: StatechartContext) -> PerceptionPipeline:
        perception = context.require_extension(extension_type=PerceptionContext)
        configuration = KinectWoTfCameraConfig()
        perception.register_camera(
            camera_name=configuration.registry_name,
            camera=KinectCameraInterface(camera_configuration=configuration),
        )
        return PerceptionPipeline(
            name="RGBDDemo",
            camera_name=configuration.registry_name,
            nodes=[
                CameraReaderNode(),
                ImagePreprocessorAnnotator(),
                PointcloudCropAnnotator(),
                PlaneAnnotator(),
                PointCloudClusterExtractor(),
                WorldUpdatingAnnotator(),
            ],
        )
