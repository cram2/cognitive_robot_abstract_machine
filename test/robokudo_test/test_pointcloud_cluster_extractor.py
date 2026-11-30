"""
Tests for point cloud cluster extractor preconditions.
"""

import open3d
import pytest

from robokudo.annotators.core import ThreadedAnnotator
from robokudo.annotators.pointcloud_cluster_extractor import (
    NaivePointCloudClusterExtractor,
    PointCloudClusterExtractor,
)
from robokudo.types.cv import ColorToDepthRatio
from robokudo.common_analysis_structure import (
    CommonAnalysisStructure,
    CommonAnalysisStructureViews,
)
from robokudo.exceptions import PointCloudCameraModelMissing

# %% Required point cloud camera model


@pytest.mark.parametrize(
    "extractor_type",
    [PointCloudClusterExtractor, NaivePointCloudClusterExtractor],
)
def test_cluster_extractor_requires_pointcloud_camera_model(
    extractor_type: type[ThreadedAnnotator], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Both clustering paths report a missing point cloud projection model.
    """
    common_analysis_structure = CommonAnalysisStructure()
    common_analysis_structure.set_ref(
        view_name=CommonAnalysisStructureViews.CLOUD, value=open3d.geometry.PointCloud()
    )
    common_analysis_structure.set_ref(
        view_name=CommonAnalysisStructureViews.COLOR_TO_DEPTH_RATIO,
        value=ColorToDepthRatio(),
    )
    extractor = extractor_type()
    monkeypatch.setattr(
        extractor, "get_common_analysis_structure", lambda: common_analysis_structure
    )

    with pytest.raises(PointCloudCameraModelMissing):
        extractor_type.compute.__wrapped__(extractor)
