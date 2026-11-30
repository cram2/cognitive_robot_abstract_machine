"""
Tests that a complete analysis engine runs on recorded RGB-D frames.
"""

from __future__ import annotations

# %% Imports
from pathlib import Path

import numpy as np
import py_trees

from robokudo.types.cv import ColorToDepthRatio
import robokudo.common_analysis_structure
import robokudo.defs
import robokudo.descriptors.camera_configs.config_filereader_playback
import robokudo.descriptors.camera_configs.config_mongodb_playback
import robokudo.io.file_reader_interface
import robokudo.io.ray_tracing_camera_interface
import robokudo.io.storage_reader_interface
import robokudo.behaviours.clear_annotator_outputs
import robokudo.pipeline
import robokudo.types.annotation
import robokudo.types.scene
import robokudo.utils.tree_execution
from robokudo.annotators.cluster_color import ClusterColorAnnotator
from robokudo.annotators.cluster_pose_bb import ClusterPoseBBAnnotator
from robokudo.annotators.collection_reader import CollectionReaderAnnotator
from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.plane import PlaneAnnotator
from robokudo.annotators.pointcloud_cluster_extractor import PointCloudClusterExtractor
from robokudo.annotators.pointcloud_crop import PointcloudCropAnnotator
from robokudo.annotators.shape_estimator import ShapeEstimatorAnnotator
from robokudo.annotators.world_updating import WorldUpdatingAnnotator
from robokudo.descriptors.camera_configs.config_ray_tracing import (
    RayTracingCameraConfiguration,
    WorldDescriptorSource,
)
from robokudo.descriptors.factories.cr_descriptor_factory import (
    CollectionReaderDescriptorFactory,
)
from semantic_digital_twin.robots.robot_parts import Camera
from rclpy.node import Node
from semantic_digital_twin.semantic_annotations.mixins import IsPerceivable

from ._perception_process import EngineRunningABehaviour, robokudo_of_its_own


class TestFullAEExecution(object):
    """
    A complete analysis engine run on recorded RGB-D frames.
    """

    def test_run_simple_ae_successfully(
        self, node, cup_on_counter_directory: Path
    ) -> None:
        # rclpy.init()
        # node = Node(robokudo.defs.TEST_ROS_NODE_NAME)

        cr_fr_config = CollectionReaderDescriptorFactory.create_descriptor(
            camera="file_reader",
            loop=False,
            target_dir=cup_on_counter_directory,
            color_to_depth_ratio=ColorToDepthRatio(horizontal=0.5, vertical=0.5),
            static_camera_transform_enabled=True,
            static_world_frame="map",
        )

        # Restrict FOV of pointcloud to robustly get only one object
        pc_crop_config = (
            robokudo.annotators.pointcloud_crop.PointcloudCropAnnotator.Descriptor()
        )
        pc_crop_config.parameters.min_x = -0.3
        pc_crop_config.parameters.max_x = 0.3

        seq = robokudo.pipeline.Pipeline("TestPipeline")
        seq.add_children(
            [
                robokudo.behaviours.clear_annotator_outputs.ClearAnnotatorOutputs(),
                CollectionReaderAnnotator(descriptor=cr_fr_config),
                ImagePreprocessorAnnotator("ImagePreprocessor"),
                PointcloudCropAnnotator(descriptor=pc_crop_config),
                PlaneAnnotator(),
                PointCloudClusterExtractor(),
            ]
        )

        tree_result = robokudo.utils.tree_execution.run_tree_once(seq, node)
        assert tree_result is py_trees.common.Status.SUCCESS

        # We should have found a plane and an object
        assert len(seq.common_analysis_structure.annotations) > 0
        types_of_annotations = list(
            map(type, seq.common_analysis_structure.annotations)
        )

        assert types_of_annotations.count(robokudo.types.annotation.Plane) == 1
        assert types_of_annotations.count(robokudo.types.scene.ObjectHypothesis) == 1

    def test_run_file_reader_ae_keeps_the_perceived_object_in_the_semantic_digital_twin(
        self, node, cup_on_counter_directory: Path
    ) -> None:
        cr_fr_config = CollectionReaderDescriptorFactory.create_descriptor(
            camera="file_reader",
            loop=False,
            target_dir=cup_on_counter_directory,
            color_to_depth_ratio=ColorToDepthRatio(horizontal=0.5, vertical=0.5),
            static_camera_transform_enabled=True,
            static_world_frame="map",
        )

        pc_crop_config = (
            robokudo.annotators.pointcloud_crop.PointcloudCropAnnotator.Descriptor()
        )
        pc_crop_config.parameters.min_x = -0.3
        pc_crop_config.parameters.max_x = 0.3

        seq = robokudo.pipeline.Pipeline("SemanticDigitalTwinFileReaderTestPipeline")
        seq.add_children(
            [
                robokudo.behaviours.clear_annotator_outputs.ClearAnnotatorOutputs(),
                CollectionReaderAnnotator(descriptor=cr_fr_config),
                ImagePreprocessorAnnotator("ImagePreprocessor"),
                PointcloudCropAnnotator(descriptor=pc_crop_config),
                PlaneAnnotator(),
                PointCloudClusterExtractor(),
                ClusterPoseBBAnnotator(),
                WorldUpdatingAnnotator(),
            ]
        )

        perceiving_node = Node("perceiving_into_the_semantic_digital_twin")
        perceiving_robokudo = robokudo_of_its_own(
            perceiving_node, EngineRunningABehaviour()
        )
        seq.world = perceiving_robokudo.world
        body_ids_after_each_successful_common_analysis_structure = []

        def assert_current_common_analysis_structure_keeps_a_single_object(
            common_analysis_structure,
        ):
            """
            Assert that ``common_analysis_structure`` holds a single object hypothesis,
            which the pass put into the world.
            """
            object_hypotheses = common_analysis_structure.filter_annotations_by_type(
                type_to_include=robokudo.types.scene.ObjectHypothesis
            )
            assert len(object_hypotheses) == 1, (
                "Each successful common analysis structure should already contain the "
                "object hypothesis to be synchronized."
            )

            [perceivable_object] = seq.world.get_semantic_annotations_by_type(
                IsPerceivable
            )
            body_ids_after_each_successful_common_analysis_structure.append(
                perceivable_object.root.id
            )

        successful_common_analysis_structure_instances = robokudo.utils.tree_execution.run_tree_until_successful_common_analysis_structure_count(
            seq,
            node,
            expected_common_analysis_structure_count=2,
            max_iterations=120,
            tick_rate=20,
            on_successful_common_analysis_structure=assert_current_common_analysis_structure_keeps_a_single_object,
        )

        assert len(successful_common_analysis_structure_instances) == 2, (
            "The file-reader integration fixture should yield the two available "
            "successful common analysis structure instances."
        )
        assert len(body_ids_after_each_successful_common_analysis_structure) == 2, (
            "The integration test should inspect the world immediately after both "
            "successful common analysis structure instances."
        )
        assert (
            body_ids_after_each_successful_common_analysis_structure[0]
            == body_ids_after_each_successful_common_analysis_structure[1]
        ), (
            "The second percept should move the same body created from the first percept."
        )

        common_analysis_structure_ids = [
            common_analysis_structure.common_analysis_structure_id
            for common_analysis_structure in successful_common_analysis_structure_instances
        ]
        assert len(set(common_analysis_structure_ids)) == len(
            common_analysis_structure_ids
        ), (
            "The repeated runner should count distinct common analysis structure ids, "
            "not repeated ticks of the same common analysis structure."
        )

        first_common_analysis_structure, second_common_analysis_structure = (
            successful_common_analysis_structure_instances
        )
        same_color_image = np.array_equal(
            first_common_analysis_structure.get(
                view_name=robokudo.common_analysis_structure.CommonAnalysisStructureViews.COLOR_IMAGE
            ),
            second_common_analysis_structure.get(
                view_name=robokudo.common_analysis_structure.CommonAnalysisStructureViews.COLOR_IMAGE
            ),
        )
        same_depth_image = np.array_equal(
            first_common_analysis_structure.get(
                view_name=robokudo.common_analysis_structure.CommonAnalysisStructureViews.DEPTH_IMAGE
            ),
            second_common_analysis_structure.get(
                view_name=robokudo.common_analysis_structure.CommonAnalysisStructureViews.DEPTH_IMAGE
            ),
        )
        assert not (same_color_image and same_depth_image), (
            "The two successful common analysis structure instances should come from "
            "distinct RGB-D percepts."
        )

        all_hypotheses = []
        for common_analysis_structure in successful_common_analysis_structure_instances:
            types_of_annotations = list(
                map(type, common_analysis_structure.annotations)
            )
            assert types_of_annotations.count(robokudo.types.annotation.Plane) == 1, (
                "The file-reader baseline should detect one support plane per percept."
            )
            assert (
                types_of_annotations.count(robokudo.types.scene.ObjectHypothesis) == 1
            ), (
                "The cropped file-reader baseline should produce one object hypothesis per percept."
            )

            object_hypotheses = common_analysis_structure.filter_annotations_by_type(
                type_to_include=robokudo.types.scene.ObjectHypothesis
            )
            object_hypothesis = object_hypotheses[0]
            all_hypotheses.append(object_hypothesis)

            pose_annotations = common_analysis_structure.filter_by_type(
                type_to_include=robokudo.types.annotation.PoseAnnotation,
                input_list=object_hypothesis.annotations,
            )
            bbox_annotations = common_analysis_structure.filter_by_type(
                type_to_include=robokudo.types.annotation.BoundingBox3DAnnotation,
                input_list=object_hypothesis.annotations,
            )
            assert len(pose_annotations) == 1
            assert len(bbox_annotations) == 1

        [perceived_object] = seq.world.get_semantic_annotations_by_type(IsPerceivable)
        assert perceived_object.root.parent_connection is not None, (
            "The body of the perceived object should be attached to the SemDT world frame."
        )
        assert len(perceived_object.root.visual.shapes) == 1, (
            "The body of the perceived object should contain one visual shape derived from its bounding box."
        )
        perceiving_robokudo.close()
        perceiving_node.destroy_node()

    def test_run_semdt_raytracer_ae_successfully(self, node) -> None:
        raytracer_config = CollectionReaderDescriptorFactory.create_descriptor(
            camera=RayTracingCameraConfiguration.registry_name,
            source=WorldDescriptorSource(
                descriptor_name="world_semdt_raytracer_cylinders"
            ),
        )

        plane_desc = PlaneAnnotator.Descriptor()
        plane_desc.parameters.distance_threshold = 0.01
        plane_desc.parameters.random_seed = 0

        cluster_desc = PointCloudClusterExtractor.Descriptor()
        cluster_desc.parameters.dbscan_min_cluster_count = 8
        cluster_desc.parameters.min_cluster_count = 20
        cluster_desc.parameters.min_on_plane_point_count = 10
        cluster_desc.parameters.eps = 0.05

        shape_desc = ShapeEstimatorAnnotator.Descriptor()
        shape_desc.parameters.minimum_point_count = 20
        shape_desc.parameters.distance_threshold = 0.015
        shape_desc.parameters.cylinder_minimum_inlier_ratio = 0.5
        shape_desc.parameters.cuboid_minimum_inlier_ratio = 0.3
        shape_desc.parameters.log_candidate_metrics = False
        shape_desc.parameters.log_rejection_reasons = False

        seq = robokudo.pipeline.Pipeline("SemDTRayTracerTestPipeline")
        seq.add_children(
            [
                robokudo.behaviours.clear_annotator_outputs.ClearAnnotatorOutputs(),
                CollectionReaderAnnotator(descriptor=raytracer_config),
                ImagePreprocessorAnnotator("ImagePreprocessor"),
                PointcloudCropAnnotator(),
                PlaneAnnotator(descriptor=plane_desc),
                PointCloudClusterExtractor(descriptor=cluster_desc),
                ClusterColorAnnotator(),
                ClusterPoseBBAnnotator(),
                ShapeEstimatorAnnotator(descriptor=shape_desc),
            ]
        )

        tree_result = robokudo.utils.tree_execution.run_tree_once(
            seq, node, max_iterations=80, tick_rate=20
        )
        assert tree_result is py_trees.common.Status.SUCCESS

        camera_observation = seq.common_analysis_structure.camera_observation
        assert (
            camera_observation.effective_camera_model
            is camera_observation.camera.camera_model
        )
        assert seq.world.get_semantic_annotations_by_type(Camera) == [
            camera_observation.camera
        ]

        types_of_annotations = list(
            map(type, seq.common_analysis_structure.annotations)
        )
        assert types_of_annotations.count(robokudo.types.annotation.Plane) == 1
        assert types_of_annotations.count(robokudo.types.scene.ObjectHypothesis) == 2

        object_hypotheses = seq.common_analysis_structure.filter_annotations_by_type(
            type_to_include=robokudo.types.scene.ObjectHypothesis
        )
        dominant_colors = {
            colors[0].color
            for object_hypothesis in object_hypotheses
            if (
                colors := seq.common_analysis_structure.filter_by_type(
                    type_to_include=robokudo.types.annotation.SemanticColor,
                    input_list=object_hypothesis.annotations,
                )
            )
        }
        assert dominant_colors == {"red", "blue"}

        object_shapes = [
            seq.common_analysis_structure.filter_by_type(
                type_to_include=robokudo.types.annotation.Shape,
                input_list=object_hypothesis.annotations,
            )
            for object_hypothesis in object_hypotheses
        ]
        assert [len(shapes) for shapes in object_shapes] == [1, 1]
        assert all(
            isinstance(shapes[0], robokudo.types.annotation.Cylinder)
            for shapes in object_shapes
        )
        assert all(len(shapes[0].inliers) > 0 for shapes in object_shapes)

    def test_run_semdt_raytracer_tabletop_ae_loads_mesh_world_descriptor(
        self, node
    ) -> None:
        raytracer_config = CollectionReaderDescriptorFactory.create_descriptor(
            camera=RayTracingCameraConfiguration.registry_name,
            source=WorldDescriptorSource(
                descriptor_name="world_semdt_raytracer_tabletop"
            ),
        )

        plane_desc = PlaneAnnotator.Descriptor()
        plane_desc.parameters.distance_threshold = 0.01
        plane_desc.parameters.random_seed = 0

        cluster_desc = PointCloudClusterExtractor.Descriptor()
        cluster_desc.parameters.dbscan_min_cluster_count = 8
        cluster_desc.parameters.min_cluster_count = 20
        cluster_desc.parameters.min_on_plane_point_count = 10
        cluster_desc.parameters.eps = 0.05

        seq = robokudo.pipeline.Pipeline("SemDTRayTracerTabletopTestPipeline")
        seq.add_children(
            [
                robokudo.behaviours.clear_annotator_outputs.ClearAnnotatorOutputs(),
                CollectionReaderAnnotator(descriptor=raytracer_config),
                ImagePreprocessorAnnotator("ImagePreprocessor"),
                PointcloudCropAnnotator(),
                PlaneAnnotator(descriptor=plane_desc),
                PointCloudClusterExtractor(descriptor=cluster_desc),
                ClusterColorAnnotator(),
                ClusterPoseBBAnnotator(),
            ]
        )

        tree_result = robokudo.utils.tree_execution.run_tree_once(
            seq, node, max_iterations=80, tick_rate=20
        )
        assert tree_result is py_trees.common.Status.SUCCESS

        types_of_annotations = list(
            map(type, seq.common_analysis_structure.annotations)
        )
        assert types_of_annotations.count(robokudo.types.annotation.Plane) == 1
        assert types_of_annotations.count(robokudo.types.scene.ObjectHypothesis) == 4
