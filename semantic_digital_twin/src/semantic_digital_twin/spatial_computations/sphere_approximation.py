"""
Approximation of the volume a shape encloses by a set of spheres, by the method of
Nechyporenko et al., *MorphIt: Flexible Spherical Approximation of Robot Morphology for
Representation-driven Adaptation*, 2025, https://arxiv.org/abs/2507.14061.
"""

from __future__ import annotations

# %% Imports
import math
from dataclasses import asdict, dataclass
from enum import IntEnum
from functools import cached_property

import numpy as np
import numpy.typing as npt
import scipy.optimize
import scipy.special
import trimesh
from typing_extensions import Self

from krrood.patterns.dataclass_instance_enumeration import DataclassInstanceEnum

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.spatial_computations.exceptions import (
    InteriorSamplingFailed,
    InvalidRadiusLimits,
    InvalidSphereCount,
    InvalidSurfacePointCount,
    MeshPartsOverlap,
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

    def blend(
        self, *, other: SphereApproximationLossWeights, other_share: float
    ) -> SphereApproximationLossWeights:
        """
        :param other: The weights to blend these with, all above zero, as these are.
        :param other_share: The share of the other weights, from 0 for only these to 1
            for only the others.
        :return: The geometric mean of each pair of weights, weighted by their shares.
        """
        other_weights = asdict(other)
        return SphereApproximationLossWeights(
            **{
                name: weight ** (1 - other_share) * other_weights[name] ** other_share
                for name, weight in asdict(self).items()
            }
        )

    def scale_squared_length_terms(
        self, *, factor: float
    ) -> SphereApproximationLossWeights:
        """
        :param factor: The factor to scale by.
        :return: These weights with those of :attr:`sphere_containment` and
            :attr:`spherical_quadric_error`, whose terms are squared lengths, multiplied
            by *factor*.
        """
        return SphereApproximationLossWeights(
            interior_coverage=self.interior_coverage,
            sphere_overlap=self.sphere_overlap,
            protrusion=self.protrusion,
            surface_distance=self.surface_distance,
            sphere_containment=self.sphere_containment * factor,
            spherical_quadric_error=self.spherical_quadric_error * factor,
        )


class SphereApproximationFocus(SphereApproximationLossWeights, DataclassInstanceEnum):
    """
    Loss weights that make the spheres favour covering the volume, following the
    surface, or a balance of both.
    """

    # MorphIt-V, -S and -B of Section 4.1 of the paper. The authors' implementation has
    # retuned them since, together with loss terms this loss does not have, so the
    # paper's values are the ones that belong to this loss.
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
        # Lowered from the paper's 5e3 after comparing fits with the authors'
        # implementation on four meshes, whose spheres also reach out by about 1%.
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


# %% Parts of a mesh
@dataclass(kw_only=True)
class OutwardMeshParts:
    """
    The closed parts of a mesh that face outward.

    A cavity faces inward, so it is no such part.
    """

    mesh: trimesh.Trimesh
    """
    The mesh the parts belong to.
    """

    @cached_property
    def parts(self) -> list[trimesh.Trimesh]:
        """
        The parts, each as a mesh of its own.
        """
        return [
            part for part in self.mesh.split(only_watertight=False) if part.volume > 0
        ]

    @cached_property
    def overlap_volume(self) -> float:
        """
        The volume that the parts count more than once; zero for a single part.
        """
        if len(self.parts) < 2:
            return 0.0
        union = trimesh.boolean.union(self.parts, engine="manifold")
        return sum(part.volume for part in self.parts) - union.volume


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
class SphereApproximationLossTerm:
    """
    A part of :class:`SphereApproximationLoss`, with its gradient by the center and the
    radius of every sphere.
    """

    value: float
    """
    The value of this part of the loss.
    """

    center_gradient: npt.NDArray[np.float64]
    """
    The derivative of :attr:`value` by every coordinate of every center, one sphere per
    row.
    """

    radius_gradient: npt.NDArray[np.float64]
    """
    The derivative of :attr:`value` by the radius of every sphere.
    """

    def __add__(
        self, other: SphereApproximationLossTerm
    ) -> SphereApproximationLossTerm:
        """
        :param other: Another part of the same loss.
        :return: The sum of both parts, with the sum of their gradients.
        """
        return SphereApproximationLossTerm(
            value=self.value + other.value,
            center_gradient=self.center_gradient + other.center_gradient,
            radius_gradient=self.radius_gradient + other.radius_gradient,
        )

    @property
    def flat_gradient(self) -> npt.NDArray[np.float64]:
        """
        The gradient by the array :meth:`SphereSet.to_flat_array` returns.
        """
        return np.concatenate([self.center_gradient.ravel(), self.radius_gradient])


@dataclass(kw_only=True)
class ResidualPenalty:
    """
    The penalty a loss term puts on each of several residuals, with its derivative by
    each residual.
    """

    values: npt.NDArray[np.float64]
    """
    The penalty of every residual.
    """

    slopes: npt.NDArray[np.float64]
    """
    The derivative of the penalty by every residual.
    """


@dataclass(kw_only=True)
class NearestSphereDistances:
    """
    How far each of a set of points is from the spheres and from its nearest sphere,
    which is blended with the spheres nearly as near when the loss is smoothed.
    """

    offsets_from_centers: npt.NDArray[np.float64]
    """
    The vector from the center of every sphere to every point, indexed by point, then
    sphere, then coordinate.
    """

    distances_to_centers: npt.NDArray[np.float64]
    """
    The distance from every point to the center of every sphere, one point per row.
    """

    signed_distances: npt.NDArray[np.float64]
    """
    The distance from each point to the surface of its nearest sphere, negative inside.
    """

    sphere_shares: npt.NDArray[np.float64]
    """
    The share every sphere has in being the nearest sphere of each point, one point per
    row; the shares of a point add up to one.
    """

    @classmethod
    def from_points(
        cls,
        *,
        points: npt.NDArray[np.float64],
        sphere_set: SphereSet,
        smoothing: float,
        squared_distance_offset: float,
    ) -> Self:
        """
        :param points: Points in the frame of the spheres, one per row.
        :param sphere_set: The spheres to measure the points against.
        :param smoothing: See :attr:`SphereApproximationLoss.smoothing`; when it is not
            zero, the distance is a soft minimum and the shares its softmax weights.
        :param squared_distance_offset: See
            :attr:`SphereApproximationLoss.squared_distance_offset`.
        :return: The distances of every point to the spheres.
        """
        offsets = points[:, None, :] - sphere_set.centers[None, :, :]
        distances_to_centers = np.sqrt(
            np.einsum("psi,psi->ps", offsets, offsets) + squared_distance_offset
        )
        sphere_distances = distances_to_centers - sphere_set.radii
        nearest = sphere_distances.min(axis=1, keepdims=True)
        if smoothing == 0:
            weights = (sphere_distances <= nearest).astype(np.float64)
        else:
            weights = np.exp((nearest - sphere_distances) / smoothing)
        weight_sums = weights.sum(axis=1, keepdims=True)
        return cls(
            offsets_from_centers=offsets,
            distances_to_centers=distances_to_centers,
            signed_distances=(nearest - smoothing * np.log(weight_sums))[:, 0],
            sphere_shares=weights / weight_sums,
        )

    def loss_term(
        self, *, value: float, sphere_distance_gradient: npt.NDArray[np.float64]
    ) -> SphereApproximationLossTerm:
        """
        :param value: A loss term that depends on the spheres only through the distance
            from every point to the surface of every sphere.
        :param sphere_distance_gradient: The derivative of *value* by those distances,
            one point per row.
        :return: The loss term with its gradient by the centers and radii.
        """
        return SphereApproximationLossTerm(
            value=value,
            center_gradient=-np.einsum(
                "ps,psi->si",
                sphere_distance_gradient / self.distances_to_centers,
                self.offsets_from_centers,
            ),
            radius_gradient=-sphere_distance_gradient.sum(axis=0),
        )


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

    def evaluate(
        self, *, values: npt.NDArray[np.float64]
    ) -> tuple[float, npt.NDArray[np.float64]]:
        """
        :param values: The array :meth:`SphereSet.to_flat_array` returns.
        :return: The loss of the spheres *values* describes, and its gradient.
        """
        sphere_set = SphereSet.from_flat_array(values=values)
        loss = (
            self._interior_term(sphere_set=sphere_set)
            + self._surface_term(sphere_set=sphere_set)
            + self._sphere_pair_term(sphere_set=sphere_set)
        )
        return float(loss.value), loss.flat_gradient

    def _interior_term(self, *, sphere_set: SphereSet) -> SphereApproximationLossTerm:
        """
        :param sphere_set: The spheres to measure.
        :return: The weighted mean distance by which the interior samples lie outside
            every sphere.
        """
        interior = NearestSphereDistances.from_points(
            points=self.samples.interior_points,
            sphere_set=sphere_set,
            smoothing=self.smoothing,
            squared_distance_offset=self.squared_distance_offset,
        )
        uncovered = self._positive_part(values=interior.signed_distances)
        weight = self.weights.interior_coverage / len(uncovered.values)
        return interior.loss_term(
            value=weight * uncovered.values.sum(),
            sphere_distance_gradient=(weight * uncovered.slopes)[:, None]
            * interior.sphere_shares,
        )

    def _surface_term(self, *, sphere_set: SphereSet) -> SphereApproximationLossTerm:
        """
        :param sphere_set: The spheres to measure.
        :return: The weighted means of how far the surface samples lie inside the
            spheres, of their distance to their nearest sphere, and of the squared
            distance from their tangent plane to the surface of that sphere.
        """
        surface = NearestSphereDistances.from_points(
            points=self.samples.surface_points,
            sphere_set=sphere_set,
            smoothing=self.smoothing,
            squared_distance_offset=self.squared_distance_offset,
        )
        protrusion = self._positive_part(values=-surface.signed_distances)
        surface_distance = self._absolute_value(values=surface.signed_distances)
        quadric_residuals = (
            np.einsum(
                "psi,pi->ps", surface.offsets_from_centers, self.samples.surface_normals
            )
            - sphere_set.radii
        )
        squared_quadric_residuals = (surface.sphere_shares * quadric_residuals**2).sum(
            axis=1
        )
        point_count = len(surface.signed_distances)
        nearest_distance_gradient = (
            self.weights.surface_distance * surface_distance.slopes
            - self.weights.protrusion * protrusion.slopes
        ) / point_count
        sphere_distance_gradient = (
            nearest_distance_gradient[:, None] * surface.sphere_shares
        )
        if self.smoothing != 0:
            # The derivative of the softmax shares that weigh the quadric residuals.
            sphere_distance_gradient -= (
                self.weights.spherical_quadric_error
                / (point_count * self.smoothing)
                * surface.sphere_shares
                * (quadric_residuals**2 - squared_quadric_residuals[:, None])
            )
        residual_gradient = (
            2
            * self.weights.spherical_quadric_error
            / point_count
            * surface.sphere_shares
            * quadric_residuals
        )
        return surface.loss_term(
            value=(
                self.weights.protrusion * protrusion.values.mean()
                + self.weights.surface_distance * surface_distance.values.mean()
                + self.weights.spherical_quadric_error
                * squared_quadric_residuals.mean()
            ),
            sphere_distance_gradient=sphere_distance_gradient,
        ) + SphereApproximationLossTerm(
            value=0.0,
            center_gradient=-residual_gradient.T @ self.samples.surface_normals,
            radius_gradient=-residual_gradient.sum(axis=0),
        )

    def _sphere_pair_term(
        self, *, sphere_set: SphereSet
    ) -> SphereApproximationLossTerm:
        """
        :param sphere_set: The spheres to measure.
        :return: The weighted means, over every ordered pair of different spheres, of
            the depth by which they overlap and of the squared depth by which the sphere
            of a row lies inside the sphere of a column; zero for a single sphere.
        """
        if self.sphere_count == 1:
            return SphereApproximationLossTerm(
                value=0.0, center_gradient=np.zeros((1, 3)), radius_gradient=np.zeros(1)
            )
        offsets = sphere_set.centers[:, None, :] - sphere_set.centers[None, :, :]
        center_distances = np.sqrt(
            np.einsum("rci,rci->rc", offsets, offsets) + self.squared_distance_offset
        )
        radii = sphere_set.radii
        pair_weights = (
            np.ones((self.sphere_count, self.sphere_count)) - np.eye(self.sphere_count)
        ) / (self.sphere_count * (self.sphere_count - 1))
        overlap = self._positive_part(
            values=radii[:, None] + radii[None, :] - center_distances
        )
        containment = self._positive_part(
            values=radii[None, :] - center_distances - radii[:, None]
        )
        overlap_gradient = self.weights.sphere_overlap * pair_weights * overlap.slopes
        containment_gradient = (
            self.weights.sphere_containment
            * pair_weights
            * 2
            * containment.values
            * containment.slopes
        )
        distance_gradient = -(overlap_gradient + containment_gradient)
        return SphereApproximationLossTerm(
            value=(
                self.weights.sphere_overlap * (pair_weights * overlap.values).sum()
                + self.weights.sphere_containment
                * (pair_weights * containment.values**2).sum()
            ),
            center_gradient=np.einsum(
                "rc,rci->ri",
                (distance_gradient + distance_gradient.T) / center_distances,
                offsets,
            ),
            radius_gradient=overlap_gradient.sum(axis=0)
            + overlap_gradient.sum(axis=1)
            + containment_gradient.sum(axis=0)
            - containment_gradient.sum(axis=1),
        )

    def _positive_part(self, *, values: npt.NDArray[np.float64]) -> ResidualPenalty:
        """
        :param values: Any values.
        :return: The positive part of *values*, as a softplus when smoothed.
        """
        if self.smoothing == 0:
            return ResidualPenalty(
                values=np.maximum(0, values), slopes=(values > 0).astype(np.float64)
            )
        return ResidualPenalty(
            values=np.maximum(0, values)
            + self.smoothing * np.log1p(np.exp(-np.abs(values) / self.smoothing)),
            slopes=scipy.special.expit(values / self.smoothing),
        )

    def _absolute_value(self, *, values: npt.NDArray[np.float64]) -> ResidualPenalty:
        """
        :param values: Any values.
        :return: The absolute value of *values*, rounded near zero when smoothed.
        """
        if self.smoothing == 0:
            return ResidualPenalty(values=np.abs(values), slopes=np.sign(values))
        rounded = np.sqrt(values**2 + self.smoothing**2)
        return ResidualPenalty(values=rounded - self.smoothing, slopes=values / rounded)


# %% Approximation
class RandomDraw(IntEnum):
    """
    The random draws of a fit, each from a stream of its own that depends only on
    :attr:`SphereApproximation.seed`.
    """

    MESH_SAMPLES = 0
    """
    The points drawn inside and on the surface of the mesh.
    """

    INITIAL_SPHERES = 1
    """
    The centers and radii the optimisation starts from.
    """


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

    loss_weights: SphereApproximationLossWeights = SphereApproximationFocus.BALANCED
    """
    The weight of every term of the loss, for a mesh of :attr:`reference_diagonal`.
    """

    reference_diagonal: float = 0.3
    """
    The diagonal of the oriented bounding box of a mesh, in meters, at which
    :attr:`loss_weights` apply as given. For other meshes the weights of the terms in
    squared meters are scaled by the ratio of this diagonal to theirs, so the same
    weights cover meshes of every size alike.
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

    relative_loss_tolerance: float = 1e-6
    """
    An optimisation round ends once an iteration lowers the loss by less than this
    fraction of it, or by less than this much while the loss is below one.
    """

    seed: int = 0
    """
    The seed of every random draw, so that the same inputs give the same spheres.
    """

    part_overlap_tolerance: float = 1e-6
    """
    The fraction of the volume of the mesh that its closed parts may count more than
    once before the mesh is rejected, which absorbs the rounding of their union.
    """

    def __post_init__(self) -> None:
        """
        :raises ShapeEnclosesNoVolume: If the mesh of :attr:`shape` bounds no volume.
        :raises MeshPartsOverlap: If closed parts of the mesh overlap by more than
            :attr:`part_overlap_tolerance` of its volume.
        :raises InvalidSphereCount: If :attr:`sphere_count` spheres cannot be seeded on
            the interior samples.
        :raises InvalidRadiusLimits: If no positive, finite radius lies between
            :attr:`minimum_radius` and :attr:`maximum_radius`, or the former is negative.
        :raises InvalidSurfacePointCount: If no point would be drawn on the surface.
        """
        if not self.mesh.is_volume:
            raise ShapeEnclosesNoVolume(face_count=len(self.mesh.faces))
        if self.part_overlap_volume > self.part_overlap_tolerance * self.mesh.volume:
            raise MeshPartsOverlap(
                overlap_volume=self.part_overlap_volume, mesh_volume=self.mesh.volume
            )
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
    def part_overlap_volume(self) -> float:
        """
        The volume that the outward-facing closed parts of the mesh count more than
        once; zero for a mesh of one part.
        """
        return OutwardMeshParts(mesh=self.mesh).overlap_volume

    def random_generator(self, *, draw: RandomDraw) -> np.random.Generator:
        """
        :param draw: The draw to make.
        :return: A generator that starts the stream of *draw* anew each time.
        """
        return np.random.default_rng(
            np.random.SeedSequence(self.seed, spawn_key=(draw,))
        )

    @cached_property
    def samples(self) -> MeshSamples:
        """
        The points the spheres are measured against.
        """
        return MeshSamples.from_mesh(
            mesh=self.mesh,
            interior_point_count=self.interior_point_count,
            surface_point_count=self.surface_point_count,
            random_generator=self.random_generator(draw=RandomDraw.MESH_SAMPLES),
        )

    @cached_property
    def loss(self) -> SphereApproximationLoss:
        """
        The loss the spheres minimise.
        """
        mesh_diagonal = np.linalg.norm(
            self.mesh.bounding_box_oriented.primitive.extents
        )
        return SphereApproximationLoss(
            samples=self.samples,
            weights=self.loss_weights.scale_squared_length_terms(
                factor=self.reference_diagonal / mesh_diagonal
            ),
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
        random_generator = self.random_generator(draw=RandomDraw.INITIAL_SPHERES)
        points = self.samples.interior_points
        centers = points[
            random_generator.choice(len(points), size=self.sphere_count, replace=False)
        ].copy()
        radii = random_generator.lognormal(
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
            options={
                "maxiter": self.maximum_iterations_per_round,
                "ftol": self.relative_loss_tolerance,
            },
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
