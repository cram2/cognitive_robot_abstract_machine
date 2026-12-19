"""Detect the dominant plane and visualize its inliers and fitted model."""

# %% Imports
from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from enum import StrEnum
from timeit import default_timer

import numpy as np
import open3d

from krrood.patterns.classproperty import classproperty
from py_trees.common import Status
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import ThreadedAnnotator
from robokudo.cas import CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.types.annotation import Plane
from robokudo.utils.transform import get_transform_from_plane_equation

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

logger = logging.getLogger(__name__)


@contextmanager
def _deterministic_ransac(seed: int) -> Iterator[None]:
    """
    Make Open3D's RANSAC-based geometry fitting reproducible for one call.

    Seeding Open3D's random generator is not enough on its own: Open3D
    distributes RANSAC's iterations across threads, and the reduction that
    picks the best-scoring candidate among several near-tied ones depends on
    the order in which those threads finish, which OS scheduling makes
    unpredictable. Restricting Open3D to a single thread for the call removes
    that source of nondeterminism; the previous thread limit is restored
    afterwards.

    :param seed: Seed for the random samples RANSAC draws.
    """
    open3d.utility.random.seed(seed)
    previous_max_threads = open3d.utility.get_max_threads()
    open3d.utility.set_max_threads(1)
    try:
        yield
    finally:
        open3d.utility.set_max_threads(previous_max_threads)


# %% Geometry labels


class PlaneGeometryLabel(StrEnum):
    """Names of the plane geometries displayed together in the viewer."""

    INLIER_CLOUD = "plane_cloud"
    FITTED_MODEL = "plane_model"


# %% Plane parameters


@dataclass(kw_only=True)
class PlaneParameters(AnnotatorParameters):
    """Parameters for configuring plane detection."""

    visualize_plane_model: bool = True
    """Show plane model mesh"""

    distance_threshold: float = 0.02
    """"""

    number_of_iterations: int = 50
    """"""

    random_seed: int | None = None
    """Seed for the random samples RANSAC draws, so that the same cloud gives the same plane every time; ``None`` leaves the samples unseeded."""


# %% Plane descriptor


@dataclass(kw_only=True)
class PlaneDescriptor(AnnotatorDescriptor[PlaneParameters]):
    """Declarative configuration of :class:`PlaneAnnotator`."""

    parameters: PlaneParameters = field(default_factory=PlaneParameters.from_defaults)
    """Effective settings initialized from application and annotator defaults."""


# %% Plane fitting


@dataclass(kw_only=True)
class DominantPlaneDetector:
    """Fit the dominant plane and record its model and inliers in the CAS."""

    parameters: PlaneParameters
    """RANSAC settings and the choice to draw the fitted plane mesh."""

    @classproperty
    def minimum_point_count(cls) -> int:
        """Number of points Open3D samples to fit a plane in one RANSAC iteration."""
        return 3

    def detect(self, *, cas: CAS, output: AnnotatorOutputStruct | None) -> None:
        """
        Fit the plane of the current cloud and prepare its 3D visualization.

        :param cas: CAS containing the cloud and receiving the fitted plane.
        :param output: Destination for the plane drawing, or None to skip drawing.
        """
        cloud = cas.get(view_name=CASViews.CLOUD)
        random_seed = self.parameters.random_seed
        segmentation_context = (
            _deterministic_ransac(random_seed)
            if random_seed is not None
            else nullcontext()
        )
        with segmentation_context:
            plane_model, inliers = cloud.segment_plane(
                distance_threshold=self.parameters.distance_threshold,
                ransac_n=self.minimum_point_count,
                num_iterations=self.parameters.number_of_iterations,
            )

        plane_annotation = Plane()
        plane_annotation.model = plane_model
        plane_annotation.inliers = inliers
        cas.annotations.append(plane_annotation)

        if output is not None and self.parameters.visualize_plane_model:
            plane_cloud = cloud.select_by_index(inliers)
            plane_model_mesh = open3d.geometry.TriangleMesh.create_box(
                width=1.0, height=1.0, depth=0.01
            )
            plane_model_mesh.translate(np.array([-0.5, -0.5, 0]))
            plane_model_mesh.paint_uniform_color(np.array([1, 0, 0]))
            plane_model_mesh.transform(get_transform_from_plane_equation(plane_model))
            output.set_geometries(
                geometries=[
                    {
                        "name": PlaneGeometryLabel.INLIER_CLOUD.value,
                        "geometry": plane_cloud,
                    },
                    {
                        "name": PlaneGeometryLabel.FITTED_MODEL.value,
                        "geometry": plane_model_mesh,
                    },
                ],
            )


# %% Plane annotator


@dataclass(kw_only=True, eq=False)
class PlaneAnnotator(ThreadedAnnotator[PlaneDescriptor]):
    """Annotate the dominant plane and visualize its model and inliers."""

    def compute(self) -> Status:
        """Fit the plane in the current CAS at :meth:`ThreadedAnnotator.compute`."""
        logger.info("Plane compute start")
        start_timer = default_timer()
        DominantPlaneDetector(parameters=self.descriptor.parameters).detect(
            cas=self.get_cas(),
            output=(
                self.get_annotator_output_struct()
                if self.descriptor.parameters.visualize_plane_model
                else None
            ),
        )
        self.feedback_message = (
            f"Processing took {(default_timer() - start_timer):.4f}s"
        )
        logger.info("Plane compute end")
        return Status.SUCCESS
