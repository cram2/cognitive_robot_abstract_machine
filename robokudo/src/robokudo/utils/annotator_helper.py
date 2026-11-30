"""
Annotator utility functions for Robokudo.

This module provides helper functions for working with annotators and their data.
It supports:

* Coordinate frame transformations
* Point cloud manipulation
* Image processing
* Bounding box visualization
* Camera parameter handling
"""

from __future__ import annotations

# %% Imports
import logging
from copy import deepcopy

import cv2
import numpy as np
import open3d
from typing_extensions import Callable, TYPE_CHECKING

from robokudo.common_analysis_structure import CommonAnalysisStructureViews
from robokudo.exceptions import ColorToDepthRatioMissing
from robokudo.io.camera_model_adapters import Open3DCameraModelAdapter
from robokudo.types.annotation import PoseAnnotation
from robokudo.types.scene import ObjectHypothesis
from robokudo.utils.cv_helper import get_scaled_color_image_for_depth_image
from robokudo.utils.transform import (
    get_transform_matrix_from_q,
    get_translation_from_transform_matrix,
    get_quaternion_from_transform_matrix,
)

if TYPE_CHECKING:
    import numpy.typing as npt
    from robokudo.annotators.core import BaseAnnotator
    from robokudo.common_analysis_structure import CommonAnalysisStructure

logger = logging.getLogger(__name__)


def transform_pose_from_camera_to_world(
    common_analysis_structure: CommonAnalysisStructure, pose: PoseAnnotation
) -> PoseAnnotation:
    """
    Transform pose from camera to world coordinates.

    Uses transform from common analysis structure to convert pose from camera frame to
    world frame.

    :param common_analysis_structure: Common analysis structure containing camera-to-
        world transform
    :param pose: Pose in camera coordinates
    :return: Transformed pose in world coordinates
    :raises AssertionError: If camera-to-world transform not in common analysis
        structure
    """
    pose_mat = get_transform_matrix_from_q(pose.rotation, pose.translation)

    camera_to_world_transform = get_camera_to_world_transform_matrix(
        common_analysis_structure
    )

    pose_in_world_mat = np.matmul(camera_to_world_transform, pose_mat)

    new_pose = PoseAnnotation()
    new_pose.rotation = list(get_quaternion_from_transform_matrix(pose_in_world_mat))
    new_pose.translation = list(
        get_translation_from_transform_matrix(pose_in_world_mat)
    )
    new_pose.source = pose.source

    return new_pose


def transform_pose_from_world_to_camera(
    common_analysis_structure: CommonAnalysisStructure, pose: PoseAnnotation
) -> PoseAnnotation:
    """
    Transform pose from world to camera coordinates.

    Uses transform from common analysis structure to convert pose from world frame to
    camera frame.

    :param common_analysis_structure: Common analysis structure containing camera-to-
        world transform
    :param pose: Pose in world coordinates
    :return: Transformed pose in camera coordinates
    :raises AssertionError: If camera-to-world transform not in common analysis
        structure
    """
    pose_mat = get_transform_matrix_from_q(pose.rotation, pose.translation)
    world_to_camera_transform = get_world_to_camera_transform_matrix(
        common_analysis_structure
    )

    pose_in_camera_mat = np.matmul(world_to_camera_transform, pose_mat)

    new_pose = PoseAnnotation()
    new_pose.rotation = list(get_quaternion_from_transform_matrix(pose_in_camera_mat))
    new_pose.translation = list(
        get_translation_from_transform_matrix(pose_in_camera_mat)
    )

    return new_pose


def transform_cloud_from_camera_to_world(
    common_analysis_structure: CommonAnalysisStructure,
    cloud: open3d.geometry.PointCloud,
    transform_inplace: bool = False,
) -> open3d.geometry.PointCloud:
    """
    Transform point cloud from camera to world coordinates.

    Uses transform from common analysis structure to convert point cloud from camera
    frame to world frame.

    :param common_analysis_structure: Common analysis structure containing camera-to-
        world transform
    :param cloud: Point cloud in camera coordinates
    :param transform_inplace: Whether to modify input cloud directly
    :return: Transformed point cloud in world coordinates
    :raises KeyError: If camera-to-world transform not in common analysis structure
    """
    t = get_camera_to_world_transform_matrix(common_analysis_structure)

    if transform_inplace:
        return cloud.transform(t)
    return deepcopy(cloud).transform(t)


def transform_cloud_from_world_to_camera(
    common_analysis_structure: CommonAnalysisStructure,
    cloud: open3d.geometry.PointCloud,
    transform_inplace: bool = False,
) -> open3d.geometry.PointCloud:
    """
    Transform point cloud from world to camera coordinates.

    Uses transform from common analysis structure to convert point cloud from world
    frame to camera frame.

    :param common_analysis_structure: Common analysis structure containing camera-to-
        world transform
    :param cloud: Point cloud in world coordinates
    :param transform_inplace: This bool will control if the given 'cloud' is deepcopied
        before the transformation is done. Set this value to True, if it is OK that the
        given cloud variable is changed. Set this to value to False (default), if a
        deepcopy should performed beforehand.
    :return: Transformed point cloud in camera coordinates
    :raises KeyError: If camera-to-world transform not in common analysis structure
    """
    t = get_world_to_camera_transform_matrix(common_analysis_structure)

    if transform_inplace:
        return cloud.transform(t)
    return deepcopy(cloud).transform(t)


def get_camera_to_world_transform_matrix(
    common_analysis_structure: CommonAnalysisStructure,
) -> npt.NDArray:
    """
    Get camera-to-world transform matrix from common analysis structure.

    :param common_analysis_structure: Common analysis structure containing camera-to-
        world transform
    :return: 4x4 camera-to-world transform matrix
    :raises CameraObservationMissing: If the common analysis structure has no camera
        observation.
    :raises CameraPoseMissing: If the observation has no sampled pose.
    """
    return (
        common_analysis_structure.require_camera_observation()
        .world_T_camera_or_raise()
        .to_np()
    )


def get_world_to_camera_transform_matrix(
    common_analysis_structure: CommonAnalysisStructure,
) -> npt.NDArray:
    """
    Get world-to-camera transform matrix from common analysis structure.

    :param common_analysis_structure: Common analysis structure containing camera-to-
        world transform
    :return: 4x4 world-to-camera transform matrix
    :raises CameraObservationMissing: If the common analysis structure has no camera
        observation.
    :raises CameraPoseMissing: If the observation has no sampled pose.
    """
    return common_analysis_structure.require_camera_observation().camera_T_world.to_np()


def draw_bounding_boxes_from_object_hypotheses(
    img: npt.NDArray,
    object_hypotheses: list[ObjectHypothesis],
    text_function: Callable[[ObjectHypothesis], str],
) -> None:
    """
    Draw bounding boxes for object hypotheses on the image.

    Draws rectangles and labels for each object hypothesis ROI.

    :param img: Input image to draw on
    :param object_hypotheses: List of object hypotheses
    :param text_function: Function to generate label text from hypothesis
    """
    for oh in object_hypotheses:
        if not isinstance(oh, ObjectHypothesis):
            continue

        oh_roi = oh.roi.roi
        upper_left = (oh_roi.pos.x, oh_roi.pos.y)
        upper_left_text = (oh_roi.pos.x, oh_roi.pos.y - 5)

        font = cv2.FONT_HERSHEY_COMPLEX
        img = cv2.putText(
            img, text_function(oh), upper_left_text, font, 0.5, (0, 0, 255), 1, 2
        )
        img = cv2.rectangle(
            img,
            upper_left,
            (oh_roi.pos.x + oh_roi.width, oh_roi.pos.y + oh_roi.height),
            (0, 0, 255),
            2,
        )


def scale_camera_intrinsics(annotator: BaseAnnotator) -> None:
    """
    Scale the camera intrinsics of an annotator to the depth image resolution.

    If the depth image has a different resolution than the color image, the color image
    is usually scaled to the depth image resolution, which requires the camera
    intrinsics to be scaled as well.

    :param annotator: Annotator whose ``camera_intrinsics`` attribute is replaced by the
        scaled intrinsics.
    """
    common_analysis_structure = annotator.get_common_analysis_structure()
    color_to_depth_ratio = common_analysis_structure.color_to_depth_ratio
    camera_model = common_analysis_structure.require_camera_observation().effective_camera_model.scaled(
        scale_x=color_to_depth_ratio.horizontal,
        scale_y=color_to_depth_ratio.vertical,
    )
    annotator.camera_intrinsics = Open3DCameraModelAdapter.to_intrinsic(
        camera_model=camera_model
    )


def get_color_image(annotator: BaseAnnotator) -> npt.NDArray:
    """
    Load the color image from the common analysis structure, resized to the resolution
    of the depth image, so that a point cloud built from both can be cropped to a
    bounding box given in color image coordinates.

    :param annotator: Annotator to get image from
    :return: The resized color image.
    """
    img = annotator.get_common_analysis_structure().get_copy(
        view_name=CommonAnalysisStructureViews.COLOR_IMAGE
    )
    resized_color = None

    if annotator.descriptor.parameters.global_with_depth:
        try:
            resized_color = get_scaled_color_image_for_depth_image(
                annotator.get_common_analysis_structure(), img
            )
        except ColorToDepthRatioMissing as e:  # pylint: disable=invalid-name
            logger.error(
                f"No color to depth ratio set by your camera driver! Can't preprocess: {e}"
            )
    else:
        resized_color = img

    return resized_color


def resize_mask(annotator: BaseAnnotator, mask: npt.NDArray) -> npt.NDArray:
    """
    Resize mask to match color image resolution.

    The mask is potentially created after the input image has been scaled down (see
    get_scaled_color_image_for_depth_image, we usually scale the RGB down). If that's
    the case, we have to bring it back to the original resolution. This method checks
    some usual error cases and decides if we need to resize at all.

    :param annotator: Annotator containing resolution info
    :param mask: A binary image.
    :return: The mask scaled back by the color-to-depth ratio.
    """
    if not annotator.descriptor.parameters.global_with_depth:
        # nothing to do
        return mask

    color_to_depth_ratio = (
        annotator.get_common_analysis_structure().color_to_depth_ratio
    )

    if color_to_depth_ratio is None:
        raise ColorToDepthRatioMissing(operation="resize mask")

    if color_to_depth_ratio.is_identity:
        return mask
    return cv2.resize(
        mask,
        None,
        fx=1 / color_to_depth_ratio.horizontal,
        fy=1 / color_to_depth_ratio.vertical,
        interpolation=cv2.INTER_NEAREST,
    )


def generate_source_name(annotator: BaseAnnotator) -> str:
    """
    Helper to create the standard name for the 'source' field of Annotations.

    :param annotator: The annotator to generate the source name for
    :return: The source name as string
    """
    return type(annotator).__name__
