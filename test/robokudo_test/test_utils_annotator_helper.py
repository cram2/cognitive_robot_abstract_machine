"""
Tests of the annotator helper utilities.
"""

from __future__ import annotations

# %% Imports

import copy

import numpy as np
import open3d
import pytest

from robokudo.types.cv import ColorToDepthRatio
import robokudo.types.tf
from robokudo.annotators.core import BaseAnnotator
from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.common_analysis_structure import (
    CommonAnalysisStructure,
    CommonAnalysisStructureViews,
)
from robokudo.pipeline import Pipeline
from robokudo.types.annotation import PoseAnnotation
from robokudo.types.camera import CameraObservation
from robokudo.types.scene import ObjectHypothesis
from robokudo.utils.annotator_helper import (
    transform_pose_from_camera_to_world,
    transform_pose_from_world_to_camera,
    transform_cloud_from_world_to_camera,
    transform_cloud_from_camera_to_world,
    get_camera_to_world_transform_matrix,
    get_world_to_camera_transform_matrix,
    draw_bounding_boxes_from_object_hypotheses,
    get_color_image,
    scale_camera_intrinsics,
    resize_mask,
    generate_source_name,
)
from krrood_spatial_math.spatial_types import Point2
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel
from semantic_digital_twin.datastructures.camera_resolution import CameraResolution
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import Camera
from semantic_digital_twin.world_description.world_entity import Body

# %% Camera behavior


def _camera_observation(
    world_T_camera: HomogeneousTransformationMatrix,
) -> CameraObservation:
    model = PinholeCameraModel(
        image_resolution=CameraResolution(width=1024, height=1280),
        focal_length_x=1050.0,
        focal_length_y=1050.0,
        principal_point=Point2(x=639.5, y=479.5),
    )
    camera_body = Body(name=PrefixedName(name="camera"))
    world_frame = Body(name=PrefixedName(name="world"))
    world_T_camera = HomogeneousTransformationMatrix(
        data=world_T_camera,
        reference_frame=world_frame,
        child_frame=camera_body,
    )
    return CameraObservation(
        camera=Camera(
            name=PrefixedName(name="camera"),
            root=camera_body,
            camera_model=model,
        ),
        effective_camera_model=model,
        world_T_camera=world_T_camera,
        timestamp_nanoseconds=123,
    )


class TestUtilsAnnotatorHelper(object):
    """
    Tests of transforming poses and clouds between camera and world, and of the image
    helpers.
    """

    @pytest.fixture()
    def annotator_in_pipeline(self) -> BaseAnnotator:
        root = Pipeline("Sequence")
        annotator = ImagePreprocessorAnnotator("1")
        root.add_child(annotator)
        return annotator

    @pytest.fixture()
    def kinect_intrinsics(self) -> open3d.camera.PinholeCameraIntrinsic:
        camera_intrinsics = open3d.camera.PinholeCameraIntrinsic()
        camera_intrinsics.set_intrinsics(
            width=1024, height=1280, fx=1050.0, fy=1050.0, cx=639.5, cy=479.5
        )
        return camera_intrinsics

    @pytest.fixture()
    def identity_common_analysis_structure(self) -> CommonAnalysisStructure:
        """
        Creates a common analysis structure containing an identify camera to world
        transform.
        """
        common_analysis_structure = CommonAnalysisStructure()

        common_analysis_structure.camera_observation = _camera_observation(
            HomogeneousTransformationMatrix.from_xyz_quaternion(
                pos_x=0.0,
                pos_y=0.0,
                pos_z=0.0,
                quat_x=0.0,
                quat_y=0.0,
                quat_z=0.0,
                quat_w=1.0,
            )
        )
        return common_analysis_structure

    @pytest.fixture()
    def camera_to_world_common_analysis_structure(self) -> CommonAnalysisStructure:
        """
        Creates a common analysis structure containing a valid non-identity camera to
        world transform.
        """
        common_analysis_structure = CommonAnalysisStructure()

        common_analysis_structure.camera_observation = _camera_observation(
            HomogeneousTransformationMatrix.from_xyz_quaternion(
                pos_x=2.6818742474793744,
                pos_y=1.9778799779168073,
                pos_z=0.9607137539544703,
                quat_x=0.6586514783471038,
                quat_y=-0.009324217076086938,
                quat_z=0.006825388323024484,
                quat_w=-0.7523594241593126,
            )
        )
        return common_analysis_structure

    ######################
    # Pose Transforms #
    ######################

    def test_pose_transform_helper(
        self, camera_to_world_common_analysis_structure: CommonAnalysisStructure
    ) -> None:
        """
        Test pose transform round trip.
        """
        pos = PoseAnnotation()
        pos.source = "test"
        pos.translation.insert(0, 1)
        pos.translation.insert(1, 2)
        pos.translation.insert(2, 3)

        pos.rotation.insert(0, 0)
        pos.rotation.insert(1, 0)
        pos.rotation.insert(2, 0)
        pos.rotation.insert(3, 1)

        pose_in_world = transform_pose_from_camera_to_world(
            camera_to_world_common_analysis_structure, pos
        )
        pose_back = transform_pose_from_world_to_camera(
            camera_to_world_common_analysis_structure, pose_in_world
        )

        np.testing.assert_array_almost_equal(pos.translation, pose_back.translation)
        np.testing.assert_array_almost_equal(pos.rotation, pose_back.rotation)

    def test_pose_transform_helper_identy_tf(
        self, identity_common_analysis_structure: CommonAnalysisStructure
    ) -> None:
        """
        Test pose transform with identity transform.
        """
        pos = PoseAnnotation()
        pos.source = "test"
        pos.translation.insert(0, 1)
        pos.translation.insert(1, 2)
        pos.translation.insert(2, 3)

        pos.rotation.insert(0, 0)
        pos.rotation.insert(1, 0)
        pos.rotation.insert(2, 0)
        pos.rotation.insert(3, 1)

        pose_in_world = transform_pose_from_camera_to_world(
            identity_common_analysis_structure, pos
        )

        np.testing.assert_array_almost_equal(
            pos.translation,
            pose_in_world.translation,
            err_msg="pose translation was modified during identity transform",
        )
        np.testing.assert_array_almost_equal(
            pos.rotation,
            pose_in_world.rotation,
            err_msg="pose rotation was modified during identity transform",
        )

        pose_in_camera = transform_pose_from_world_to_camera(
            identity_common_analysis_structure, pos
        )

        np.testing.assert_array_almost_equal(
            pos.translation,
            pose_in_camera.translation,
            err_msg="pose translation was modified during identity transform",
        )
        np.testing.assert_array_almost_equal(
            pos.rotation,
            pose_in_camera.rotation,
            err_msg="pose rotation was modified during identity transform",
        )

    ######################
    # Cloud Transforms #
    ######################

    def test_cloud_transform_helper(
        self, camera_to_world_common_analysis_structure: CommonAnalysisStructure
    ) -> None:
        """
        Test cloud transform round trip.
        """
        x = np.linspace(-10, 10, 20)
        y = np.linspace(-10, 10, 20)
        z = np.linspace(-10, 10, 20)
        xx, yy, zz = np.meshgrid(x, y, z)
        points = np.vstack((xx.ravel(), yy.ravel(), zz.ravel())).T

        cloud = open3d.geometry.PointCloud()
        cloud.points = open3d.utility.Vector3dVector(points)

        cloud_in_world = transform_cloud_from_camera_to_world(
            camera_to_world_common_analysis_structure, cloud
        )
        cloud_back = transform_cloud_from_world_to_camera(
            camera_to_world_common_analysis_structure, cloud_in_world
        )

        dists = cloud.compute_point_cloud_distance(cloud_back)
        assert np.all(np.asarray(dists) < 1.0e-6)

    def test_cloud_transform_helper_in_place(
        self, camera_to_world_common_analysis_structure: CommonAnalysisStructure
    ) -> None:
        """
        Test cloud transform round trip.
        """
        x = np.linspace(-10, 10, 20)
        y = np.linspace(-10, 10, 20)
        z = np.linspace(-10, 10, 20)
        xx, yy, zz = np.meshgrid(x, y, z)
        points = np.vstack((xx.ravel(), yy.ravel(), zz.ravel())).T

        cloud = open3d.geometry.PointCloud()
        cloud.points = open3d.utility.Vector3dVector(points)

        cloud_in_world = transform_cloud_from_camera_to_world(
            camera_to_world_common_analysis_structure, cloud, transform_inplace=True
        )
        assert cloud_in_world == cloud, (
            "different object instance was returned on in-place transform"
        )

        cloud_back = transform_cloud_from_world_to_camera(
            camera_to_world_common_analysis_structure,
            cloud_in_world,
            transform_inplace=True,
        )

        assert cloud_back == cloud, (
            "different object instance was returned on in-place transform"
        )

        dists = cloud.compute_point_cloud_distance(cloud_back)
        assert np.all(np.asarray(dists) < 1.0e-6)

    def test_cloud_transform_helper_identy_tf(
        self, identity_common_analysis_structure: CommonAnalysisStructure
    ) -> None:
        """
        Test cloud transform with identity transform.
        """
        points = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        cloud = open3d.geometry.PointCloud()
        cloud.points = open3d.utility.Vector3dVector(points)

        cloud_in_world = transform_cloud_from_camera_to_world(
            identity_common_analysis_structure, cloud
        )

        dists_in_world = cloud.compute_point_cloud_distance(cloud_in_world)
        assert np.all(np.asarray(dists_in_world) < 1.0e-6), (
            "transform_cloud_from_camera_to_world changed points in identify transform"
        )

        cloud_in_camera = transform_cloud_from_world_to_camera(
            identity_common_analysis_structure, cloud
        )

        dists_in_camera = cloud.compute_point_cloud_distance(cloud_in_camera)
        assert np.all(np.asarray(dists_in_camera) < 1.0e-6), (
            "transform_cloud_from_world_to_camera changed points in identify transform"
        )

    ######################
    # Transform Matrices #
    ######################

    def test_get_camera_to_world_transform_matrix(
        self, camera_to_world_common_analysis_structure: CommonAnalysisStructure
    ) -> None:
        tf_matrix = get_camera_to_world_transform_matrix(
            camera_to_world_common_analysis_structure
        )
        np.testing.assert_allclose(
            tf_matrix,
            np.array(
                [
                    [
                        0.999732946100316,
                        -0.0020125282664391515,
                        0.023021429398708673,
                        2.6818742474793744,
                    ],
                    [
                        -0.022553109179936744,
                        0.132263288290829,
                        0.9909580111371092,
                        1.9778799779168073,
                    ],
                    [
                        -0.005039220961696124,
                        -0.9912125767465192,
                        0.1321825780941852,
                        0.9607137539544703,
                    ],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            ),
        )

    def test_get_camera_to_world_transform_matrix_identity_tf(
        self, identity_common_analysis_structure: CommonAnalysisStructure
    ) -> None:
        tf_matrix = get_camera_to_world_transform_matrix(
            identity_common_analysis_structure
        )
        np.testing.assert_allclose(tf_matrix, np.eye(4))

    def test_get_world_to_camera_transform_matrix(
        self, camera_to_world_common_analysis_structure: CommonAnalysisStructure
    ) -> None:
        tf_matrix = get_world_to_camera_transform_matrix(
            camera_to_world_common_analysis_structure
        )
        np.testing.assert_allclose(
            tf_matrix,
            np.linalg.inv(
                np.array(
                    [
                        [
                            0.999732946100316,
                            -0.0020125282664391515,
                            0.023021429398708673,
                            2.6818742474793744,
                        ],
                        [
                            -0.022553109179936744,
                            0.132263288290829,
                            0.9909580111371092,
                            1.9778799779168073,
                        ],
                        [
                            -0.005039220961696124,
                            -0.9912125767465192,
                            0.1321825780941852,
                            0.9607137539544703,
                        ],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                )
            ),
        )

    def test_get_world_to_camera_transform_matrix_identity_tf(
        self, identity_common_analysis_structure: CommonAnalysisStructure
    ) -> None:
        tf_matrix = get_world_to_camera_transform_matrix(
            identity_common_analysis_structure
        )
        np.testing.assert_allclose(tf_matrix, np.eye(4))

    def test_draw_bounding_boxes(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)

        oh = ObjectHypothesis()
        oh.roi.roi.pos.x = 10
        oh.roi.roi.pos.y = 10
        oh.roi.roi.width = 20
        oh.roi.roi.height = 20

        def text_function(oh):
            return "Test Label"

        draw_bounding_boxes_from_object_hypotheses(img, [oh], text_function)

        assert np.any(img[10, 10] != 0)  # Top-left corner of the box
        assert np.any(img[30, 10] != 0)  # Bottom-right corner of the box
        assert np.any(img[10, 30] != 0)  # Top-right corner of the box
        assert np.any(img[30, 30] != 0)  # Bottom-right corner of the box

        text_roi = img[0:9, 10:30]  # Text area
        assert np.any(text_roi != 0)

    def test_draw_bounding_boxes_empty_list(self) -> None:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img_copy = img.copy()
        draw_bounding_boxes_from_object_hypotheses(img, [], lambda oh: "Test")
        assert np.array_equal(img, img_copy)

    def test_draw_bounding_boxes_invalid_objects(self) -> None:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img_copy = img.copy()
        invalid_oh = "Not an ObjectHypothesis"
        draw_bounding_boxes_from_object_hypotheses(img, [invalid_oh], lambda oh: "Test")
        assert np.array_equal(img, img_copy)

    @pytest.mark.parametrize(
        "scale_factor",
        [
            (1.0, 1.0),  # No scaling
            (2.0, 2.0),  # Upscaling
            (0.5, 0.5),  # Downscaling
            (3.0, 2.0),  # Non-uniform scaling
        ],
    )
    def test_scale_camera_intrinsics(
        self,
        scale_factor: tuple[float, float],
        annotator_in_pipeline: BaseAnnotator,
        kinect_intrinsics: open3d.camera.PinholeCameraIntrinsic,
        identity_common_analysis_structure: CommonAnalysisStructure,
    ):
        annotator_in_pipeline.descriptor.parameters.global_with_depth = True
        width, height = kinect_intrinsics.width, kinect_intrinsics.height
        scalex, scaley = scale_factor

        common_analysis_structure = (
            annotator_in_pipeline.get_common_analysis_structure()
        )
        common_analysis_structure.camera_observation = (
            identity_common_analysis_structure.require_camera_observation()
        )
        common_analysis_structure.set(
            view_name=robokudo.common_analysis_structure.CommonAnalysisStructureViews.COLOR_TO_DEPTH_RATIO,
            value=ColorToDepthRatio(horizontal=scalex, vertical=scaley),
        )
        annotator_in_pipeline.camera_intrinsics = copy.deepcopy(kinect_intrinsics)

        scale_camera_intrinsics(annotator_in_pipeline)
        assert annotator_in_pipeline.camera_intrinsics.width == int(width * scalex), (
            f"Width should be scaled to {scalex}"
        )
        assert annotator_in_pipeline.camera_intrinsics.height == int(height * scaley), (
            f"Height should be scaled to {scaley}"
        )

        scaled_matrix = copy.deepcopy(kinect_intrinsics.intrinsic_matrix)
        scaled_matrix[0, [0, 2]] *= scalex
        scaled_matrix[1, [1, 2]] *= scaley
        assert np.array_equal(
            annotator_in_pipeline.camera_intrinsics.intrinsic_matrix, scaled_matrix
        ), f"Intrinsics should be scaled to {scalex}, {scaley}"

    @pytest.mark.parametrize(
        "scale_factor",
        [
            (1.0, 1.0),  # No scaling
            (2.0, 2.0),  # Upscaling
            (0.5, 0.5),  # Downscaling
            (3.0, 2.0),  # Non-uniform scaling
            (2.0, 3.0),  # Non-uniform scaling
        ],
    )
    def test_get_color_image(
        self,
        scale_factor: tuple[float, float],
        annotator_in_pipeline: BaseAnnotator,
        kinect_intrinsics: open3d.camera.PinholeCameraIntrinsic,
    ) -> None:
        annotator_in_pipeline.descriptor.parameters.global_with_depth = True
        common_analysis_structure = (
            annotator_in_pipeline.get_common_analysis_structure()
        )
        width, height = kinect_intrinsics.width, kinect_intrinsics.height
        scalex, scaley = scale_factor

        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.COLOR_IMAGE,
            value=np.zeros((height, width, 3), dtype=np.uint8),
        )
        common_analysis_structure.set(
            view_name=robokudo.common_analysis_structure.CommonAnalysisStructureViews.COLOR_TO_DEPTH_RATIO,
            value=ColorToDepthRatio(horizontal=scalex, vertical=scaley),
        )

        annotator_in_pipeline.camera_intrinsics = copy.deepcopy(kinect_intrinsics)

        image = get_color_image(annotator_in_pipeline)
        assert image.shape[:2] == (
            height * scaley,
            width * scalex,
        ), f"Image should be scaled to {scalex}, {scaley}"

    def test_get_color_image_no_depth(
        self,
        annotator_in_pipeline: BaseAnnotator,
        kinect_intrinsics: open3d.camera.PinholeCameraIntrinsic,
    ) -> None:
        annotator_in_pipeline.descriptor.parameters.global_with_depth = False
        common_analysis_structure = (
            annotator_in_pipeline.get_common_analysis_structure()
        )
        width, height = kinect_intrinsics.width, kinect_intrinsics.height
        image = np.zeros((height, width, 3), dtype=np.uint8)

        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.COLOR_IMAGE, value=image
        )

        resized_image = get_color_image(annotator_in_pipeline)

        assert np.array_equal(image, resized_image)

    def test_get_color_image_invalid_depth(
        self,
        annotator_in_pipeline: BaseAnnotator,
        kinect_intrinsics: open3d.camera.PinholeCameraIntrinsic,
    ) -> None:
        annotator_in_pipeline.descriptor.parameters.global_with_depth = True
        common_analysis_structure = (
            annotator_in_pipeline.get_common_analysis_structure()
        )
        width, height = kinect_intrinsics.width, kinect_intrinsics.height
        image = np.zeros((height, width, 3), dtype=np.uint8)

        common_analysis_structure.set(
            view_name=robokudo.common_analysis_structure.CommonAnalysisStructureViews.COLOR_IMAGE,
            value=image,
        )
        common_analysis_structure.set(
            view_name=robokudo.common_analysis_structure.CommonAnalysisStructureViews.COLOR_TO_DEPTH_RATIO,
            value=None,
        )

        assert get_color_image(annotator_in_pipeline) is None

    @pytest.mark.parametrize(
        "scale_factor",
        [
            (1.0, 1.0),  # No scaling
            (2.0, 2.0),  # Upscaling
            (0.5, 0.5),  # Downscaling
            (3.0, 2.0),  # Non-uniform scaling
            (2.0, 3.0),  # Non-uniform scaling
        ],
    )
    def test_resize_mask(
        self,
        scale_factor: tuple[float, float],
        annotator_in_pipeline: BaseAnnotator,
        kinect_intrinsics: open3d.camera.PinholeCameraIntrinsic,
    ) -> None:
        annotator_in_pipeline.descriptor.parameters.global_with_depth = True
        common_analysis_structure = (
            annotator_in_pipeline.get_common_analysis_structure()
        )
        width, height = kinect_intrinsics.width, kinect_intrinsics.height
        scalex, scaley = scale_factor

        common_analysis_structure.set(
            view_name=robokudo.common_analysis_structure.CommonAnalysisStructureViews.COLOR_TO_DEPTH_RATIO,
            value=ColorToDepthRatio(horizontal=scalex, vertical=scaley),
        )
        mask = np.zeros((int(height * scaley), int(width * scalex), 3), dtype=np.uint8)
        mask = resize_mask(annotator_in_pipeline, mask)
        assert mask.shape[:2] == (
            1280,
            1024,
        ), f"Mask should be rescaled by scalex={scalex}, scaley={scaley}"

    def test_resize_mask_invalid_depth(
        self, annotator_in_pipeline: BaseAnnotator
    ) -> None:
        annotator_in_pipeline.descriptor.parameters.global_with_depth = True

        common_analysis_structure = (
            annotator_in_pipeline.get_common_analysis_structure()
        )
        common_analysis_structure.set(
            view_name=robokudo.common_analysis_structure.CommonAnalysisStructureViews.COLOR_TO_DEPTH_RATIO,
            value=None,
        )

        mask = np.zeros((640, 480, 3), dtype=np.uint8)
        assert pytest.raises(RuntimeError, resize_mask, annotator_in_pipeline, mask)

    def test_resize_mask_no_depth(
        self,
        annotator_in_pipeline: BaseAnnotator,
        kinect_intrinsics: open3d.camera.PinholeCameraIntrinsic,
    ) -> None:
        annotator_in_pipeline.descriptor.parameters.global_with_depth = False
        width, height = kinect_intrinsics.width, kinect_intrinsics.height
        mask = np.zeros((height, width, 3), dtype=np.uint8)

        resized_mask = resize_mask(annotator_in_pipeline, mask)

        assert np.array_equal(mask, resized_mask)

    def test_generate_source_name(self, annotator_in_pipeline: BaseAnnotator) -> None:
        name = generate_source_name(annotator_in_pipeline)
        assert name == type(annotator_in_pipeline).__name__
