"""
Analysis engine for simulated RGB-D input from SemDT RayTracer with query functionality.

This pipeline mirrors the standard tabletop segmentation flow but uses the
``ray_tracing`` camera descriptor, which renders color/depth images from a
world descriptor instead of reading a physical camera stream.
"""

from __future__ import annotations

# %% Imports
from robokudo.analysis_engine import AnalysisEngineInterface
from robokudo.annotators.cluster_color import ClusterColorAnnotator
from robokudo.annotators.cluster_pose_bounding_box import (
    ClusterPoseBoundingBoxAnnotator,
)
from robokudo.annotators.collection_reader import CollectionReaderAnnotator
from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.plane import PlaneAnnotator
from robokudo.annotators.pointcloud_cluster_extractor import PointCloudClusterExtractor
from robokudo.annotators.pointcloud_crop import PointcloudCropAnnotator
from robokudo.annotators.query import QueryAnnotator, GenerateQueryResult
from robokudo.behaviours.action_server_checks import ActionServerCheck
from robokudo.descriptors.camera_configs.config_ray_tracing import (
    RayTracingCameraConfiguration,
    WorldDescriptorSource,
)
from robokudo.descriptors.factories.cr_descriptor_factory import (
    CollectionReaderDescriptorFactory,
)
from robokudo.idioms import pipeline_init
from robokudo.pipeline import Pipeline
from robokudo.annotators.world_updating import WorldUpdatingAnnotator


class AnalysisEngine(AnalysisEngineInterface):
    """
    Answers a query with the tabletop objects it segments in images rendered from the
    ``world_semdt_raytracer_tabletop`` world descriptor, and puts them into the world.
    """

    def name(self) -> str:
        return "semdt_raytracer_query_demo"

    def implementation(self) -> Pipeline:
        """
        :return: A pipeline that waits for a query, renders the tabletop world, segments
            the
            objects on the table plane, estimates their color and pose, puts them into
            the
            world and answers the query with the matching ones.
        """
        raytracer_config = CollectionReaderDescriptorFactory.create_descriptor(
            camera=RayTracingCameraConfiguration.registry_name,
            source=WorldDescriptorSource(
                descriptor_name="world_semdt_raytracer_tabletop"
            ),
        )
        plane_desc = PlaneAnnotator.descriptor_type()
        plane_desc.parameters.distance_threshold = 0.01

        query_result_desc = GenerateQueryResult.descriptor_type()
        query_result_desc.parameters.filter_by_query = True

        seq = Pipeline("SemDTRayTracerPipeline")
        seq.add_children(
            [
                pipeline_init(),
                QueryAnnotator(),
                CollectionReaderAnnotator(descriptor=raytracer_config),
                ImagePreprocessorAnnotator(name="ImagePreprocessor"),
                PointcloudCropAnnotator(),
                PlaneAnnotator(descriptor=plane_desc),
                PointCloudClusterExtractor(),
                ClusterColorAnnotator(),
                ClusterPoseBoundingBoxAnnotator(),
                WorldUpdatingAnnotator(),
                GenerateQueryResult(descriptor=query_result_desc),
                ActionServerCheck(),
            ]
        )
        return seq
