"""
Approximation of the volume a shape encloses by a set of spheres, by the method of
Nechyporenko et al., *MorphIt: Flexible Spherical Approximation of Robot Morphology for
Representation-driven Adaptation*, 2025, https://arxiv.org/abs/2507.14061.
"""

from __future__ import annotations

# %% Imports
import math
from dataclasses import asdict, dataclass
from enum import Enum
from functools import cached_property

import casadi as ca
import numpy as np
import numpy.typing as npt
import scipy.optimize
import trimesh
from typing_extensions import Self

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.spatial_computations.exceptions import (
    InteriorSamplingFailed,
    InvalidRadiusLimits,
    InvalidSphereCount,
    InvalidSurfacePointCount,
    ShapeEnclosesNoVolume,
)
from semantic_digital_twin.world_description.geometry import Shape, Sphere


# %% Loss weights
@dataclass(kw_only=True, frozen=True)
class SphereApproximationLossWeights:
    """
    Weights of the terms of :class:`SphereApproximationLoss`, which trade how much of
    the volume the spheres cover against how closely they follow the surface.
    """

    interior_coverage: float
    """
    Weight of the mean distance by which points inside the mesh lie outside every sphere.
    """

    sphere_overlap: float
    """
    Weight of the mean depth by which two spheres overlap.
    """

    protrusion: float
    """
    Weight of the mean depth by which points on the mesh surface lie inside a sphere,
    which is how far the spheres reach out of the mesh.
    """

    surface_distance: float
    """
    Weight of the mean distance between points on the mesh surface and the surface of
    their nearest sphere.
    """

    sphere_containment: float
    """
    Weight of the mean squared depth by which a sphere lies inside another sphere.
    """

    spherical_quadric_error: float
    """
    Weight of the mean squared distance between the tangent plane at a surface point and
    the surface of its nearest sphere, measured along the surface normal.
    """

    def blend(self, *, other: Self, other_share: float) -> Self:
        """
        :param other: The weights to blend these with, all above zero, as these are.
        :param other_share: The share of the other weights, from 0 for only these to 1
            for only the others.
        :return: The geometric mean of each pair of weights, weighted by their shares.
        """
        other_weights = asdict(other)
        return type(self)(
            **{
                name: weight ** (1 - other_share) * other_weights[name] ** other_share
                for name, weight in asdict(self).items()
            }
        )


class SphereApproximationFocus(Enum):
    """
    Loss weights that make the spheres favour covering the volume, following the
    surface, or a balance of both.
    """

    VOLUME = SphereApproximationLossWeights(
        interior_coverage=4e3,
        sphere_overlap=1e-1,
        protrusion=1e1,
        surface_distance=1e-1,
        sphere_containment=5e1,
        spherical_quadric_error=1e2,
    )
    """
    Spheres cover nearly the whole volume and may reach out of the mesh, as collision
    avoidance needs.
    """

    SURFACE = SphereApproximationLossWeights(
        interior_coverage=1e-2,
        sphere_overlap=1e-2,
        protrusion=1e3,
        surface_distance=1e2,
        sphere_containment=1.0,
        spherical_quadric_error=1e3,
    )
    """
    Spheres stay inside the mesh and follow its surface closely, as contact-rich
    manipulation needs. Its protrusion weight is a fifth of the paper's, so the spheres
    cover more of the volume and reach out of the mesh by about 1% of it at most.
    """

    BALANCED = SphereApproximationLossWeights(
        interior_coverage=1e2,
        sphere_overlap=1.0,
        protrusion=5.0,
        surface_distance=5.0,
        sphere_containment=5.0,
        spherical_quadric_error=8e2,
    )
    """
    Spheres balance covering the volume against following the surface.
    """


# %% Sphere sets
@dataclass(kw_only=True)
class SphereSet:
    """
    Spheres in the frame of the mesh they approximate.
    """

    centers: npt.NDArray[np.float64]
    """
    The center of every sphere, one per row.
    """

    radii: npt.NDArray[np.float64]
    """
    The radius of every sphere, in the order of :attr:`centers`.
    """

    @property
    def sphere_count(self) -> int:
        """
        The number of spheres in this set.
        """
        return len(self.radii)

    @classmethod
    def from_flat_array(cls, *, values: npt.NDArray[np.float64]) -> Self:
        """
        :param values: The array :meth:`to_flat_array` returns.
        :return: The sphere set *values* describes.
        """
        sphere_count = len(values) // 4
        return cls(
            centers=values[: 3 * sphere_count].reshape(sphere_count, 3),
            radii=values[3 * sphere_count :].copy(),
        )

    def to_flat_array(self) -> npt.NDArray[np.float64]:
        """
        :return: The centers, row after row, followed by the radii.
        """
        return np.concatenate([self.centers.ravel(), self.radii])

    def signed_distances(
        self, *, points: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        :param points: Points in the frame of the spheres, one per row.
        :return: The distance from each point to the surface of its nearest sphere,
            negative inside a sphere and infinite for an empty set.
        """
        distances = np.full(len(points), np.inf)
        for center, radius in zip(self.centers, self.radii):
            distances = np.minimum(
                distances, np.linalg.norm(points - center, axis=1) - radius
            )
        return distances

    def to_spheres(
        self, *, origin: HomogeneousTransformationMatrix3Dimensional
    ) -> list[Sphere]:
        """
        :param origin: The origin of the shape the spheres approximate.
        :return: One :class:`Sphere` per sphere of this set, each placed relative to the
            reference frame of *origin*.
        """
        return [
            Sphere(
                origin=origin
                @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=float(center[0]), y=float(center[1]), z=float(center[2])
                ),
                radius=float(radius),
            )
            for center, radius in zip(self.centers, self.radii)
        ]


# %% Mesh samples
@dataclass(kw_only=True)
class MeshSamples:
    """
    Points drawn from a mesh once, against which the spheres approximating it are
    measured.
    """

    interior_points: npt.NDArray[np.float64]
    """
    Points inside the mesh, one per row.
    """

    surface_points: npt.NDArray[np.float64]
    """
    Points on the surface of the mesh, one per row.
    """

    surface_normals: npt.NDArray[np.float64]
    """
    The outward unit normal of the face each of :attr:`surface_points` lies on.
    """

    @classmethod
    def from_mesh(
        cls,
        *,
        mesh: trimesh.Trimesh,
        interior_point_count: int,
        surface_point_count: int,
        random_generator: np.random.Generator,
        maximum_interior_sampling_rounds: int = 10,
    ) -> Self:
        """
        Interior points are drawn in the oriented bounding box of *mesh*, as many per
        round as are expected to give *interior_point_count* inside it.

        :param mesh: A mesh that encloses a volume.
        :param interior_point_count: The number of points to draw inside *mesh*.
        :param surface_point_count: The number of points to draw on its surface.
        :param random_generator: The source of randomness of every draw.
        :param maximum_interior_sampling_rounds: The rounds of drawing after which too
            few interior points mean that *mesh* misreports which points it contains.
        :return: Points drawn uniformly from the volume and the surface of *mesh*.
        :raises InteriorSamplingFailed: If too few interior points were found.
        """
        bounding_box = mesh.bounding_box_oriented
        candidate_count = math.ceil(
            interior_point_count * bounding_box.volume / mesh.volume
        )
        interior_points = np.empty((0, 3))
        for _ in range(maximum_interior_sampling_rounds):
            candidates = trimesh.transform_points(
                random_generator.uniform(
                    -bounding_box.primitive.extents / 2,
                    bounding_box.primitive.extents / 2,
                    size=(candidate_count, 3),
                ),
                bounding_box.primitive.transform,
            )
            interior_points = np.concatenate(
                [interior_points, candidates[mesh.contains(candidates)]]
            )
            if len(interior_points) >= interior_point_count:
                break
        else:
            raise InteriorSamplingFailed(
                interior_point_count=interior_point_count,
                found_point_count=len(interior_points),
                round_count=maximum_interior_sampling_rounds,
            )
        surface_points, face_indices = trimesh.sample.sample_surface(
            mesh, surface_point_count, seed=random_generator
        )
        return cls(
            interior_points=interior_points[:interior_point_count],
            surface_points=surface_points,
            surface_normals=mesh.face_normals[face_indices],
        )


# %% Loss
@dataclass(kw_only=True)
class NearestSphere:
    """
    The sphere nearest to each of a set of points, blended with the spheres nearly as
    near when the loss is smoothed.
    """

    signed_distances: ca.MX
    """
    The distance from each point to the surface of its nearest sphere, negative inside.
    """

    sphere_shares: list[ca.MX]
    """
    For every sphere, the share it has in being the nearest sphere of each point; the
    shares of a point add up to one.
    """


@dataclass(kw_only=True)
class SphereApproximationLoss:
    """
    The weighted loss of a fixed number of spheres approximating the mesh that
    :attr:`samples` were drawn from, with its gradient.
    """

    samples: MeshSamples
    """
    The points the spheres are measured against.
    """

    weights: SphereApproximationLossWeights
    """
    The weight of every term of the loss.
    """

    sphere_count: int
    """
    The number of spheres the loss is defined for.
    """

    smoothing: float = 0.0
    """
    The length over which the loss rounds its kinks, where the nearest sphere of a point
    changes and where a term starts to count, so that a quasi-Newton optimiser does not
    stall on them. Zero keeps the kinks.
    """

    squared_distance_offset: float = 1e-12
    """
    Added to every squared distance before its root is taken, so the gradient of a
    distance stays finite where it is zero.
    """

    @cached_property
    def value_and_gradient(self) -> ca.Function:
        """
        The loss and its gradient, both taking the array :meth:`SphereSet.to_flat_array`
        returns.
        """
        variables = ca.MX.sym("spheres", 4 * self.sphere_count)
        centers = ca.reshape(variables[: 3 * self.sphere_count], 3, self.sphere_count)
        radii = variables[3 * self.sphere_count :]
        loss = self._weighted_sum(centers=centers, radii=radii)
        return ca.Function(
            "sphere_approximation_loss",
            [variables],
            [loss, ca.gradient(loss, variables)],
        )

    def evaluate(
        self, *, values: npt.NDArray[np.float64]
    ) -> tuple[float, npt.NDArray[np.float64]]:
        """
        :param values: The array :meth:`SphereSet.to_flat_array` returns.
        :return: The loss of the spheres *values* describes, and its gradient.
        """
        loss, gradient = self.value_and_gradient(values)
        return float(loss), np.asarray(gradient).ravel()

    def _weighted_sum(self, *, centers: ca.MX, radii: ca.MX) -> ca.MX:
        """
        :param centers: The center of every sphere, one per column.
        :param radii: The radius of every sphere.
        :return: The sum of all loss terms, each multiplied by its weight.
        """
        surface_points = ca.DM(self.samples.surface_points.T)
        interior = self._nearest_sphere(
            signed_distances=self._signed_distances(
                points=ca.DM(self.samples.interior_points.T),
                centers=centers,
                radii=radii,
            )
        )
        surface = self._nearest_sphere(
            signed_distances=self._signed_distances(
                points=surface_points, centers=centers, radii=radii
            )
        )
        squared_quadric_residuals = ca.MX(1, surface_points.shape[1])
        for share, residuals in zip(
            surface.sphere_shares,
            self._quadric_residuals(centers=centers, radii=radii),
        ):
            squared_quadric_residuals += share * residuals**2
        center_distances = self._center_distances(centers=centers)
        return (
            self.weights.interior_coverage
            * self._mean(values=self._positive_part(values=interior.signed_distances))
            + self.weights.protrusion
            * self._mean(values=self._positive_part(values=-surface.signed_distances))
            + self.weights.surface_distance
            * self._mean(values=self._absolute_value(values=surface.signed_distances))
            + self.weights.spherical_quadric_error
            * self._mean(values=squared_quadric_residuals)
            + self.weights.sphere_overlap
            * self._sphere_overlap(center_distances=center_distances, radii=radii)
            + self.weights.sphere_containment
            * self._sphere_containment(center_distances=center_distances, radii=radii)
        )

    def _distances(self, *, points: ca.DM | ca.MX, center: ca.MX) -> ca.MX:
        """
        :param points: Points, one per column.
        :param center: A single point.
        :return: The distance from every column of *points* to *center*.
        """
        return ca.sqrt(ca.sum1((points - center) ** 2) + self.squared_distance_offset)

    def _signed_distances(
        self, *, points: ca.DM, centers: ca.MX, radii: ca.MX
    ) -> list[ca.MX]:
        """
        :param points: Points, one per column.
        :param centers: The center of every sphere, one per column.
        :param radii: The radius of every sphere.
        :return: For every sphere, the distance from every point to its surface.
        """
        return [
            self._distances(points=points, center=centers[:, index]) - radii[index]
            for index in range(self.sphere_count)
        ]

    def _quadric_residuals(self, *, centers: ca.MX, radii: ca.MX) -> list[ca.MX]:
        """
        :param centers: The center of every sphere, one per column.
        :param radii: The radius of every sphere.
        :return: For every sphere, the distance from the tangent plane at every surface
            sample to its surface, measured along the surface normal.
        """
        points = ca.DM(self.samples.surface_points.T)
        normals = ca.DM(self.samples.surface_normals.T)
        return [
            ca.sum1((points - centers[:, index]) * normals) - radii[index]
            for index in range(self.sphere_count)
        ]

    def _nearest_sphere(self, *, signed_distances: list[ca.MX]) -> NearestSphere:
        """
        :param signed_distances: The list :meth:`_signed_distances` returns.
        :return: The nearest sphere of every point; when smoothed, the distance is a
            soft minimum and the shares are the matching softmax over the spheres.
        """
        nearest = signed_distances[0]
        for distances in signed_distances[1:]:
            nearest = ca.fmin(nearest, distances)
        if self.smoothing == 0:
            weights = [distances <= nearest for distances in signed_distances]
        else:
            weights = [
                ca.exp((nearest - distances) / self.smoothing)
                for distances in signed_distances
            ]
        total = weights[0]
        for weight in weights[1:]:
            total += weight
        if self.smoothing != 0:
            nearest = nearest - self.smoothing * ca.log(total)
        return NearestSphere(
            signed_distances=nearest,
            sphere_shares=[weight / total for weight in weights],
        )

    def _positive_part(self, *, values: ca.MX) -> ca.MX:
        """
        :param values: Any values.
        :return: The positive part of *values*, as a softplus when smoothed.
        """
        if self.smoothing == 0:
            return ca.fmax(0, values)
        return ca.fmax(0, values) + self.smoothing * ca.log1p(
            ca.exp(-ca.fabs(values) / self.smoothing)
        )

    def _absolute_value(self, *, values: ca.MX) -> ca.MX:
        """
        :param values: Any values.
        :return: The absolute value of *values*, rounded near zero when smoothed.
        """
        if self.smoothing == 0:
            return ca.fabs(values)
        return ca.sqrt(values**2 + self.smoothing**2) - self.smoothing

    def _center_distances(self, *, centers: ca.MX) -> ca.MX:
        """
        :param centers: The center of every sphere, one per column.
        :return: The matrix of distances between every pair of centers.
        """
        return ca.vertcat(
            *(
                self._distances(points=centers, center=centers[:, index])
                for index in range(self.sphere_count)
            )
        )

    def _sphere_overlap(self, *, center_distances: ca.MX, radii: ca.MX) -> ca.MX:
        """
        :param center_distances: The matrix :meth:`_center_distances` returns.
        :param radii: The radius of every sphere.
        :return: The mean depth by which two different spheres overlap.
        """
        depths = (
            ca.repmat(radii, 1, self.sphere_count)
            + ca.repmat(radii.T, self.sphere_count, 1)
            - center_distances
        )
        return self._mean_between_different_spheres(
            values=self._positive_part(values=depths)
        )

    def _sphere_containment(self, *, center_distances: ca.MX, radii: ca.MX) -> ca.MX:
        """
        :param center_distances: The matrix :meth:`_center_distances` returns.
        :param radii: The radius of every sphere.
        :return: The mean squared depth by which the sphere of a column lies inside the
            sphere of a row.
        """
        depths = (
            ca.repmat(radii.T, self.sphere_count, 1)
            - center_distances
            - ca.repmat(radii, 1, self.sphere_count)
        )
        return self._mean_between_different_spheres(
            values=self._positive_part(values=depths) ** 2
        )

    def _mean_between_different_spheres(self, *, values: ca.MX) -> ca.MX:
        """
        :param values: A value for every ordered pair of spheres, as a square matrix.
        :return: The mean of *values* off the diagonal, or zero for a single sphere.
        """
        if self.sphere_count == 1:
            return ca.MX(0)
        off_diagonal = ca.DM(
            np.ones((self.sphere_count, self.sphere_count)) - np.eye(self.sphere_count)
        )
        return ca.sum1(ca.sum2(off_diagonal * values)) / (
            self.sphere_count * (self.sphere_count - 1)
        )

    @staticmethod
    def _mean(*, values: ca.MX) -> ca.MX:
        """
        :param values: A row of values.
        :return: The mean of *values*.
        """
        return ca.sum2(values) / values.shape[1]


# %% Approximation
@dataclass(kw_only=True)
class SphereApproximation:
    """
    Approximates the volume a shape encloses by a fixed number of spheres, by
    minimising :class:`SphereApproximationLoss` and moving spheres that collapse or
    leave the mesh to where the volume is covered least.
    """

    shape: Shape
    """
    The shape to approximate. Its mesh has to enclose a volume.
    """

    sphere_count: int
    """
    The number of spheres to approximate :attr:`shape` with.
    """

    loss_weights: SphereApproximationLossWeights = (
        SphereApproximationFocus.BALANCED.value
    )
    """
    The weight of every term of the loss.
    """

    minimum_radius: float = 0.0
    """
    The smallest radius a sphere may have, in meters.
    """

    maximum_radius: float = math.inf
    """
    The largest radius a sphere may have, in meters.
    """

    interior_point_count: int = 2000
    """
    The number of points drawn inside the mesh to measure how much of it is covered.
    """

    surface_point_count: int = 2000
    """
    The number of points drawn on the surface of the mesh to measure how closely the
    spheres follow it.
    """

    initial_radius_spread: float = 0.1
    """
    The standard deviation of the logarithm of the initial radii.
    """

    minimum_radius_ratio: float = 0.1
    """
    A sphere whose radius falls below this fraction of :attr:`mean_radius` has
    collapsed and is moved.
    """

    smoothing_ratio: float = 0.02
    """
    The length over which the loss rounds its kinks, as a fraction of
    :attr:`mean_radius`; see :attr:`SphereApproximationLoss.smoothing`.
    """

    maximum_refinement_rounds: int = 3
    """
    How often collapsed spheres and spheres outside the mesh are moved and the spheres
    optimised again.
    """

    maximum_iterations_per_round: int = 500
    """
    The maximum number of optimiser iterations between two refinement rounds.
    """

    seed: int = 0
    """
    The seed of every random draw, so that the same inputs give the same spheres.
    """

    def __post_init__(self) -> None:
        """
        :raises ShapeEnclosesNoVolume: If the mesh of :attr:`shape` bounds no volume.
        :raises InvalidSphereCount: If :attr:`sphere_count` spheres cannot be seeded on
            the interior samples.
        :raises InvalidRadiusLimits: If no positive, finite radius lies between
            :attr:`minimum_radius` and :attr:`maximum_radius`, or the former is negative.
        :raises InvalidSurfacePointCount: If no point would be drawn on the surface.
        """
        if not self.mesh.is_volume:
            raise ShapeEnclosesNoVolume(face_count=len(self.mesh.faces))
        if (
            not 0 <= self.minimum_radius <= self.maximum_radius
            or self.maximum_radius == 0
            or math.isinf(self.minimum_radius)
        ):
            raise InvalidRadiusLimits(
                minimum_radius=self.minimum_radius, maximum_radius=self.maximum_radius
            )
        if not 1 <= self.sphere_count <= self.interior_point_count:
            raise InvalidSphereCount(
                sphere_count=self.sphere_count,
                interior_point_count=self.interior_point_count,
            )
        if self.surface_point_count < 1:
            raise InvalidSurfacePointCount(surface_point_count=self.surface_point_count)

    @cached_property
    def mesh(self) -> trimesh.Trimesh:
        """
        The mesh of :attr:`shape`, in the frame of its origin.
        """
        return self.shape.mesh

    @cached_property
    def mean_radius(self) -> float:
        """
        The radius that :attr:`sphere_count` equal spheres have when their volumes add
        up to the volume of the mesh, moved to the nearest one between
        :attr:`minimum_radius` and :attr:`maximum_radius`.
        """
        unlimited_radius = (
            3 * self.mesh.volume / (4 * math.pi * self.sphere_count)
        ) ** (1 / 3)
        return min(max(unlimited_radius, self.minimum_radius), self.maximum_radius)

    @cached_property
    def random_generator(self) -> np.random.Generator:
        """
        The source of randomness of every draw.
        """
        return np.random.default_rng(self.seed)

    @cached_property
    def samples(self) -> MeshSamples:
        """
        The points the spheres are measured against.
        """
        return MeshSamples.from_mesh(
            mesh=self.mesh,
            interior_point_count=self.interior_point_count,
            surface_point_count=self.surface_point_count,
            random_generator=self.random_generator,
        )

    @cached_property
    def loss(self) -> SphereApproximationLoss:
        """
        The loss the spheres minimise.
        """
        return SphereApproximationLoss(
            samples=self.samples,
            weights=self.loss_weights,
            sphere_count=self.sphere_count,
            smoothing=self.smoothing_ratio * self.mean_radius,
        )

    def compute_spheres(self) -> list[Sphere]:
        """
        :return: The spheres approximating :attr:`shape`, placed relative to the
            reference frame of its origin.
        """
        return self.compute_sphere_set().to_spheres(origin=self.shape.origin)

    def compute_sphere_set(self) -> SphereSet:
        """
        :return: The spheres approximating :attr:`shape`, in the frame of its origin.

        .. note:: A sphere can still be collapsed or outside the mesh once
            :attr:`maximum_refinement_rounds` are used up.
        """
        sphere_set = self._optimise(sphere_set=self._initial_sphere_set())
        for _ in range(self.maximum_refinement_rounds):
            if not self.misplaced_sphere_mask(sphere_set=sphere_set).any():
                break
            sphere_set = self._optimise(
                sphere_set=self.move_misplaced_spheres(sphere_set=sphere_set)
            )
        return sphere_set

    def misplaced_sphere_mask(self, *, sphere_set: SphereSet) -> npt.NDArray[np.bool_]:
        """
        :param sphere_set: Spheres in the frame of the mesh.
        :return: For every sphere, whether it has collapsed or its center lies outside
            the mesh.
        """
        return (
            sphere_set.radii < self.minimum_radius_ratio * self.mean_radius
        ) | ~self.mesh.contains(sphere_set.centers)

    def move_misplaced_spheres(self, *, sphere_set: SphereSet) -> SphereSet:
        """
        :param sphere_set: Spheres in the frame of the mesh.
        :return: *sphere_set* with every sphere :meth:`misplaced_sphere_mask` flags moved,
            one after the other, to the interior sample the other spheres cover least.
            Its radius is the largest that reaches neither the other spheres nor out of
            the mesh, kept between the collapse threshold, or :attr:`minimum_radius` if that is
            larger, and :attr:`mean_radius`.
        """
        misplaced = self.misplaced_sphere_mask(sphere_set=sphere_set)
        centers = sphere_set.centers.copy()
        radii = sphere_set.radii.copy()
        points = self.samples.interior_points
        uncovered_depths = SphereSet(
            centers=centers[~misplaced], radii=radii[~misplaced]
        ).signed_distances(points=points)
        for index in np.flatnonzero(misplaced):
            least_covered = int(np.argmax(uncovered_depths))
            centers[index] = points[least_covered]
            radii[index] = np.clip(
                min(
                    uncovered_depths[least_covered],
                    trimesh.proximity.signed_distance(
                        self.mesh, points[least_covered : least_covered + 1]
                    )[0],
                ),
                max(self.minimum_radius_ratio * self.mean_radius, self.minimum_radius),
                self.mean_radius,
            )
            uncovered_depths = np.minimum(
                uncovered_depths,
                np.linalg.norm(points - centers[index], axis=1) - radii[index],
            )
        return SphereSet(centers=centers, radii=radii)

    @cached_property
    def variable_bounds(self) -> scipy.optimize.Bounds:
        """
        The bounds of the array :meth:`SphereSet.to_flat_array` returns, which keep
        every center within the bounding box of the mesh and every radius between
        :attr:`minimum_radius` and :attr:`maximum_radius`.
        """
        return scipy.optimize.Bounds(
            lb=np.concatenate(
                [
                    np.tile(self.mesh.bounds[0], self.sphere_count),
                    np.full(self.sphere_count, self.minimum_radius),
                ]
            ),
            ub=np.concatenate(
                [
                    np.tile(self.mesh.bounds[1], self.sphere_count),
                    np.full(self.sphere_count, self.maximum_radius),
                ]
            ),
        )

    def _initial_sphere_set(self) -> SphereSet:
        """
        :return: Spheres centred on distinct interior samples, with log-normally
            distributed radii whose mean is :attr:`mean_radius` before they are
            limited to :attr:`minimum_radius` and :attr:`maximum_radius`.
        """
        points = self.samples.interior_points
        centers = points[
            self.random_generator.choice(
                len(points), size=self.sphere_count, replace=False
            )
        ].copy()
        radii = self.random_generator.lognormal(
            mean=math.log(self.mean_radius) - self.initial_radius_spread**2 / 2,
            sigma=self.initial_radius_spread,
            size=self.sphere_count,
        )
        return SphereSet(
            centers=centers,
            radii=np.clip(radii, self.minimum_radius, self.maximum_radius),
        )

    def _optimise(self, *, sphere_set: SphereSet) -> SphereSet:
        """
        :param sphere_set: The spheres to start from.
        :return: The spheres at the end of a bounded minimisation of :attr:`loss`.
        """
        result = scipy.optimize.minimize(
            lambda values: self.loss.evaluate(values=values),
            sphere_set.to_flat_array(),
            jac=True,
            method="L-BFGS-B",
            bounds=self.variable_bounds,
            options={"maxiter": self.maximum_iterations_per_round},
        )
        return SphereSet.from_flat_array(values=result.x)


# %% Approximation quality
@dataclass(kw_only=True)
class SphereApproximationQuality:
    """
    How well a set of spheres approximates a mesh, as volume ratios and surface
    distances estimated from random samples.
    """

    inside_volume_ratio: float
    """
    The fraction of the volume of the mesh that the spheres cover.
    """

    outside_volume_ratio: float
    """
    The volume the spheres cover outside the mesh, as a fraction of the volume of the
    mesh.
    """

    mean_surface_distance: float
    """
    The mean distance between points on the mesh surface and the nearest sphere surface.
    """

    maximum_surface_distance: float
    """
    The largest distance between a point on the mesh surface and the nearest sphere
    surface.
    """

    @classmethod
    def from_sphere_set(
        cls,
        *,
        mesh: trimesh.Trimesh,
        sphere_set: SphereSet,
        volume_sample_count: int = 100_000,
        surface_sample_count: int = 5_000,
        seed: int = 0,
    ) -> Self:
        """
        :param mesh: A mesh that encloses a volume.
        :param sphere_set: Spheres in the frame of *mesh*.
        :param volume_sample_count: The number of points drawn uniformly from the box
            that bounds both *mesh* and the spheres.
        :param surface_sample_count: The number of points drawn on the surface of *mesh*.
        :param seed: The seed of every random draw.
        :return: The quality of *sphere_set* as an approximation of *mesh*.
        """
        random_generator = np.random.default_rng(seed)
        lower = np.minimum(
            mesh.bounds[0], (sphere_set.centers - sphere_set.radii[:, None]).min(axis=0)
        )
        upper = np.maximum(
            mesh.bounds[1], (sphere_set.centers + sphere_set.radii[:, None]).max(axis=0)
        )
        points = random_generator.uniform(lower, upper, size=(volume_sample_count, 3))
        inside_mesh = mesh.contains(points)
        inside_spheres = sphere_set.signed_distances(points=points) <= 0
        surface_points, _ = trimesh.sample.sample_surface(
            mesh, surface_sample_count, seed=random_generator
        )
        surface_distances = np.abs(sphere_set.signed_distances(points=surface_points))
        return cls(
            inside_volume_ratio=float(
                (inside_spheres & inside_mesh).sum() / inside_mesh.sum()
            ),
            outside_volume_ratio=float(
                (inside_spheres & ~inside_mesh).sum() / inside_mesh.sum()
            ),
            mean_surface_distance=float(surface_distances.mean()),
            maximum_surface_distance=float(surface_distances.max()),
        )
