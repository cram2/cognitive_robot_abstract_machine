"""
Analysis engine posing the textured objects of the ROS package ``iai_objects`` with
FoundationPose in the images of a stereo camera.

.. note::
    Needs the ROS packages ``iai_objects`` and ``robokudo_suturo`` and everything
    :mod:`robokudo.annotators.foundation_pose_estimator` needs.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from robokudo.analysis_engine import AnalysisEngineInterface
from robokudo.annotators.collection_reader import CollectionReaderAnnotator
from robokudo.annotators.foundation_pose import (
    FoundationPoseAnnotator,
    FoundationPoseDescriptor,
    FoundationPoseParameters,
    ObjectClassMesh,
)
from robokudo.annotators.foundation_pose_estimator import FoundationPoseEstimator
from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.yolo_annotator import (
    YoloAnnotator,
    YoloDescriptor,
    YoloParameters,
)
from robokudo.descriptors.camera_configs.config_stereo import StereoCameraConfig
from robokudo.descriptors.camera_configs.config_zed import ZedCameraConfig
from robokudo.descriptors.factories.cr_descriptor_factory import (
    CollectionReaderDescriptorFactory,
)
from robokudo.idioms import pipeline_init
from robokudo.pipeline import Pipeline
from robokudo.utils.file_loader import FileLoader
from semantic_digital_twin.world_description.geometry import Mesh

# %% Textured objects


class TexturedObject(StrEnum):
    """
    The objects of ``iai_objects`` that have a textured mesh, by the class name the YOLO
    model detects them as.

    A member's value is also the name of the object's directory in ``iai_objects``.
    """

    CHIPS_STACKED_CAN_ORIGINAL = "chips_stacked_can_original"
    CRACKER_CHEEZIT_BOX_ORIGINAL = "cracker_cheezit_box_original"
    MAYONNAISE_REMIA_BOTTLE = "mayonnaise_remia_bottle"
    MUESLI_VITALIS_BOX_NUTMIX = "muesli_vitalis_box_nutmix"
    MUSTARD_FRENCHS_BOTTLE = "mustard_frenchs_bottle"
    SODA_FANTA_CAN_ZERO = "soda_fanta_can_zero"
    SUGAR_DOMINO_BOX = "sugar_domino_box"
    TOMATOSOUP_CAMPBELLI_CAN = "tomatosoup_campbelli_can"

    @property
    def mesh_file(self) -> Path:
        """
        The textured mesh of the object, in meters.

        :raises RosPackageMissing: If ``iai_objects`` is not installed.
        :raises PackageFileMissing: If the object has no textured mesh.
        """
        return FileLoader.get_path_to_file_in_ros_package(
            ros_package_name="iai_objects",
            relative_path=f"objects/{self.value}/textured.obj",
        )

    @property
    def class_mesh(self) -> ObjectClassMesh:
        """
        The mesh FoundationPose poses the detections of this object with.
        """
        return ObjectClassMesh(
            class_name=self.value, shape=Mesh(filename=str(self.mesh_file))
        )


# %% Analysis engine


@dataclass(kw_only=True)
class AnalysisEngine(AnalysisEngineInterface):
    """
    Detects the textured objects of ``iai_objects`` with the YOLO model of
    ``robokudo_suturo``, segments them with Segment Anything and estimates and tracks
    their 6D pose with FoundationPose.
    """

    camera_configuration_type: type[StereoCameraConfig] = ZedCameraConfig
    """
    Preset naming the topics and the optical frame of the connected stereo camera.
    """

    detection_threshold: float = 0.6
    """
    Minimum confidence of a detection to be posed.
    """

    def name(self) -> str:
        return "stereo_foundation_pose"

    @property
    def detection_parameters(self) -> YoloParameters:
        """
        Settings of the YOLO model that detects the textured objects.
        """
        return YoloParameters(
            ros_package_name="robokudo_suturo",
            weights_path="weights/ultimate_model_v11_1.26.4.pt",
            class_names_path="data/json/id2name_ultimate_model_v11_1.26.4.json",
            threshold=self.detection_threshold,
            precision_mode=True,
        )

    def implementation(self) -> Pipeline:
        camera_descriptor = CollectionReaderDescriptorFactory.create_descriptor(
            camera=self.camera_configuration_type.registry_name,
            lookup_viewpoint=False,
        )
        pose_parameters = FoundationPoseParameters(
            class_meshes=[
                textured_object.class_mesh for textured_object in TexturedObject
            ],
            visualize_object_mesh=True,
        )
        pipeline = Pipeline(name="StereoFoundationPosePipeline")
        pipeline.add_children(
            [
                pipeline_init(),
                CollectionReaderAnnotator(descriptor=camera_descriptor),
                ImagePreprocessorAnnotator(name="ImagePreprocessor"),
                YoloAnnotator(
                    descriptor=YoloDescriptor(parameters=self.detection_parameters)
                ),
                FoundationPoseAnnotator(
                    pose_estimator=FoundationPoseEstimator(),
                    descriptor=FoundationPoseDescriptor(parameters=pose_parameters),
                ),
            ]
        )
        return pipeline
