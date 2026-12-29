"""
Analysis engine segmenting tabletop objects in the depth of a stereo camera.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

from robokudo.analysis_engine import AnalysisEngineInterface
from robokudo.annotators.collection_reader import CollectionReaderAnnotator
from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.plane import PlaneAnnotator
from robokudo.annotators.pointcloud_cluster_extractor import PointCloudClusterExtractor
from robokudo.annotators.pointcloud_crop import (
    PointcloudCropAnnotator,
    PointcloudCropDescriptor,
    PointcloudCropParameters,
)
from robokudo.annotators.world_updating import WorldUpdatingAnnotator
from robokudo.descriptors.camera_configs.config_stereo import StereoCameraConfig
from robokudo.descriptors.camera_configs.config_zed import ZedCameraConfig
from robokudo.descriptors.factories.cr_descriptor_factory import (
    CollectionReaderDescriptorFactory,
)
from robokudo.idioms import pipeline_init
from robokudo.pipeline import Pipeline

# %% Analysis engine


@dataclass(kw_only=True)
class AnalysisEngine(AnalysisEngineInterface):
    """
    Segments the objects on the dominant plane in front of a stereo camera.

    .. note::
        The camera needs no pose in TF. Without one, the segmented objects are
        visualized but not added to the world.
    """

    camera_configuration_type: type[StereoCameraConfig] = ZedCameraConfig
    """
    Preset naming the topics and the optical frame of the connected stereo camera.
    """

    maximum_distance: float = 1.5
    """
    Depth in meters beyond which everything is background.
    """

    def name(self) -> str:
        return "stereo_tabletop"

    def implementation(self) -> Pipeline:
        camera_descriptor = CollectionReaderDescriptorFactory.create_descriptor(
            camera=self.camera_configuration_type.registry_name,
            lookup_viewpoint=False,
        )
        pipeline = Pipeline(name="StereoTabletopPipeline")
        pipeline.add_children(
            [
                pipeline_init(),
                CollectionReaderAnnotator(descriptor=camera_descriptor),
                ImagePreprocessorAnnotator(name="ImagePreprocessor"),
                PointcloudCropAnnotator(
                    descriptor=PointcloudCropDescriptor(
                        parameters=PointcloudCropParameters(
                            maximum_z=self.maximum_distance
                        )
                    )
                ),
                PlaneAnnotator(),
                PointCloudClusterExtractor(),
                WorldUpdatingAnnotator(),
            ]
        )
        return pipeline
