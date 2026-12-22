"""
Tests of the objects the stereo FoundationPose engine detects and poses.
"""

from __future__ import annotations

# %% Imports
import json

import pytest
from ament_index_python.packages import get_packages_with_prefixes

pytest.importorskip(
    "robokudo_foundation_pose_tensorrt",
    reason="needs the GPU build of the ROS package robokudo_foundation_pose_tensorrt",
)

from robokudo.descriptors.analysis_engines.stereo_foundation_pose import (  # noqa: E402
    AnalysisEngine,
    TexturedObject,
)


# %% Skip condition

pytestmark = pytest.mark.skipif(
    not {"iai_objects", "robokudo_suturo"} <= get_packages_with_prefixes().keys(),
    reason="needs the ROS packages iai_objects and robokudo_suturo",
)


# %% Textured object meshes


@pytest.mark.parametrize("textured_object", list(TexturedObject))
def test_textured_mesh_is_posed_from_its_own_file(
    textured_object: TexturedObject,
) -> None:
    """
    Each textured mesh is a single mesh in meters, so FoundationPose loads it unchanged.
    """
    assert textured_object.class_mesh.estimator_mesh_file == textured_object.mesh_file


# %% Detected classes


def test_yolo_model_detects_every_textured_object() -> None:
    """
    Each textured object is a class of the configured YOLO model.
    """
    parameters = AnalysisEngine().detection_parameters
    class_names_file = parameters.file_in_ros_package(
        relative_path=parameters.class_names_path
    )

    detected_classes = set(json.loads(class_names_file.read_text()).values())

    assert detected_classes.issuperset(TexturedObject)
