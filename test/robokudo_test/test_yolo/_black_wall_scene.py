"""
A camera facing a black wall, which the YOLO annotators under test are run on.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import Point2
from semantic_digital_twin.datastructures.camera_resolution import CameraResolution

from robokudo.annotators.core import BaseAnnotator
from robokudo.common_analysis_structure import CommonAnalysisStructureViews
from robokudo.types.camera import CameraObservation
from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import Camera
from semantic_digital_twin.world_description.world_entity import Body
from robokudo.pipeline import Pipeline
from robokudo.types.cv import ColorToDepthRatio

# %% black wall scene


@dataclass(kw_only=True)
class BlackWallScene:
    """
    A camera facing a black wall square-on: a black color image and a depth image that
    measures the wall's distance at every pixel.
    """

    models_directory: Path
    """
    Directory the annotators under test load pretrained models from.
    """

    resolution: CameraResolution = field(
        default_factory=lambda: CameraResolution(width=80, height=40)
    )
    """
    Resolution of the color images in the common analysis structure.
    """

    wall_distance: float = 1.0
    """
    Distance in meters between the camera and the wall, which every depth image pixel
    measures.
    """

    @classproperty
    def depth_image_units_per_meter(cls) -> float:
        """
        Depth image value per meter of measured distance, since RoboKudo stores depth
        images in millimeters.
        """
        return 1000.0

    def color_image(self) -> np.ndarray:
        """
        :return: A black color image of the scene's resolution.
        """
        return np.zeros(
            (self.resolution.height, self.resolution.width, 3), dtype=np.uint8
        )

    def place_in_pipeline(
        self, *, annotator: BaseAnnotator, color_to_depth_ratio: float = 1.0
    ) -> None:
        """
        Set the annotator up in a pipeline whose common analysis structure holds the
        scene's color image and a matching depth image.

        :param color_to_depth_ratio: Size of the depth image relative to the color
            image.
        """
        annotator.setup()
        pipeline = Pipeline("Sequence")
        pipeline.add_child(annotator)
        pipeline.setup()

        color_height, color_width = self.resolution.height, self.resolution.width
        depth_height = int(color_height * color_to_depth_ratio)
        depth_width = int(color_width * color_to_depth_ratio)
        common_analysis_structure = annotator.get_common_analysis_structure()
        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.COLOR_IMAGE, value=self.color_image()
        )
        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.DEPTH_IMAGE,
            value=np.full(
                (depth_height, depth_width),
                round(self.wall_distance * self.depth_image_units_per_meter),
                dtype=np.uint16,
            ),
        )
        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.COLOR_TO_DEPTH_RATIO,
            value=ColorToDepthRatio(
                horizontal=color_to_depth_ratio, vertical=color_to_depth_ratio
            ),
        )
        camera_model = PinholeCameraModel(
            image_resolution=self.resolution,
            focal_length_x=100.0,
            focal_length_y=100.0,
            principal_point=Point2(x=color_width / 2.0, y=color_height / 2.0),
        )
        camera = Camera(
            name=PrefixedName(name="camera"),
            root=Body(name=PrefixedName(name="camera")),
            camera_model=camera_model,
        )
        common_analysis_structure.camera_observation = CameraObservation(
            camera=camera,
            effective_camera_model=camera_model,
            timestamp_nanoseconds=common_analysis_structure.timestamp,
            world_T_camera=None,
        )
