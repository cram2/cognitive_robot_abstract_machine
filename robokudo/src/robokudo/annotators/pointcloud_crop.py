"""
Point cloud cropping and visualization.

This module provides an annotator for:

* Cropping point clouds using axis-aligned bounding boxes
* Supporting both sensor and world coordinate frames
* Generating and visualizing point cloud masks
* Combining masks with color images

.. note::
   Cropping can be done in either sensor coordinates (default) or world coordinates.
"""

# %% Imports
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from timeit import default_timer

import cv2
import open3d

from py_trees.common import Status
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import BaseAnnotator
from robokudo.cas import CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.utils.annotator_helper import (
    transform_cloud_from_camera_to_world,
    transform_cloud_from_world_to_camera,
)
from robokudo.utils.error_handling import catch_and_raise_to_blackboard
from robokudo.utils.o3d_helper import get_mask_from_pointcloud

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from robokudo.cas import CAS

logger = logging.getLogger(__name__)


# %% PointcloudCrop parameters


@dataclass(kw_only=True)
class PointcloudCropParameters(AnnotatorParameters):
    """Parameters for configuring point cloud cropping."""

    minimum_x: float = -2.0
    """Minimum X coordinate"""

    minimum_y: float = -2.0
    """Minimum Y coordinate"""

    minimum_z: float = -9.0
    """Minimum Z coordinate"""

    maximum_x: float = 2.0
    """Maximum X coordinate"""

    maximum_y: float = 2.0
    """Maximum Y coordinate"""

    maximum_z: float = 3.0
    """Maximum Z coordinate"""

    relative_to_world: bool = False
    """Whether to crop the PC in camera/sensor coordinates or whether it shoudl be transformed to world coordinates beforehand."""


# %% PointcloudCrop descriptor


@dataclass(kw_only=True)
class PointcloudCropDescriptor(AnnotatorDescriptor[PointcloudCropParameters]):
    """Declarative configuration of :class:`PointcloudCropAnnotator`."""

    parameters: PointcloudCropParameters = field(
        default_factory=PointcloudCropParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% Point cloud crop


@dataclass(kw_only=True)
class CroppedPointCloud:
    """The retained geometry and its projection over the source image."""

    cloud: open3d.geometry.PointCloud
    """Retained points in camera coordinates."""

    overlay: npt.NDArray[np.uint8]
    """Source image with the retained points highlighted."""


@dataclass(kw_only=True)
class PointCloudCrop:
    """Crop a camera point cloud and generate its projected overlay."""

    parameters: PointcloudCropParameters
    """Bounds and reference frame of the crop."""

    def crop(self, *, cas: CAS, color: npt.NDArray[np.uint8]) -> CroppedPointCloud:
        """
        Replace the CAS cloud with the points inside the configured bounds.

        :param cas: CAS containing the cloud and its camera model.
        :param color: Color image on which to project the retained points.
        """
        cloud = cas.get(view_name=CASViews.CLOUD)
        camera_model = cas.pointcloud_camera_model
        color_to_depth_ratio = cas.color_to_depth_ratio
        parameters = self.parameters
        if parameters.relative_to_world:
            cloud = transform_cloud_from_camera_to_world(cas, cloud)

        bounding_box = open3d.geometry.AxisAlignedBoundingBox(
            [parameters.minimum_x, parameters.minimum_y, parameters.minimum_z],
            [parameters.maximum_x, parameters.maximum_y, parameters.maximum_z],
        )
        cropped_cloud = cloud.crop(bounding_box)
        if parameters.relative_to_world:
            cropped_cloud = transform_cloud_from_world_to_camera(cas, cropped_cloud)

        cas.cloud = cropped_cloud
        mask = get_mask_from_pointcloud(
            cropped_cloud,
            color,
            camera_model,
            mask_scale_factor=1.0 / color_to_depth_ratio.horizontal,
            crop_to_ref=True,
        )
        overlay = cv2.addWeighted(color, 0.5, mask, 0.5, 0)
        return CroppedPointCloud(cloud=cropped_cloud, overlay=overlay)


# %% PointcloudCrop annotator


@dataclass(kw_only=True, eq=False)
class PointcloudCropAnnotator(BaseAnnotator[PointcloudCropDescriptor]):
    """
    Point cloud cropping using axis-aligned bounding boxes.

    Crop a subset of points from a pointcloud data based on min/max X,Y,Z values.
    The crop is either done in sensor coordinates (default) or relative to the world frame.

    .. warning::
       When using world coordinates, requires valid camera-to-world transform in CAS.
    """

    color: npt.NDArray | None = field(default=None, init=False, repr=False)
    """A copy of the color image currently being worked with."""

    @catch_and_raise_to_blackboard
    def update(self) -> Status:
        """Crop the CAS cloud and record failures on the blackboard."""
        start_timer = default_timer()
        logger.warning(f"{self.__class__.__name__} called for update()")

        cas = self.get_cas()
        self.color = cas.get(view_name=CASViews.COLOR_IMAGE)
        cropped = PointCloudCrop(parameters=self.descriptor.parameters).crop(
            cas=cas, color=self.color
        )
        output = self.get_annotator_output_struct()
        output.set_geometries(geometries=cropped.cloud)
        output.set_image(img=cropped.overlay)
        self.feedback_message = (
            f"Processing took {(default_timer() - start_timer):.4f}s"
        )
        return Status.SUCCESS
