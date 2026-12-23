"""
Fits spheres to the collision shapes of bodies, measures how well they fit, and keeps
several fits of a body to choose from.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property

import numpy as np
import numpy.typing as npt
import trimesh
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from typing_extensions import TYPE_CHECKING, Callable, Self

from semantic_digital_twin.collision_checking.exceptions import (
    InvalidSphereFitGoal,
)
from semantic_digital_twin.collision_checking.pybullet_collision_detector import (
    trimesh_quantized_hash,
)
from semantic_digital_twin.spatial_computations.sphere_approximation import (
    OutwardMeshParts,
    SphereApproximation,
    SphereApproximationFocus,
    SphereApproximationLossWeights,
    SphereSet,
)
from semantic_digital_twin.world_description.geometry import Mesh, Sphere
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

if TYPE_CHECKING:
    from semantic_digital_twin.world import World

# %% options of a fit


class SphereFitTarget(StrEnum):
    """
    The volume spheres are fitted to.
    """

    COLLISION_MESH = "collision mesh"
    """
    The collision shapes as they are, before any convex decomposition.
    """

    CONVEX_HULL = "convex hull"
    """
    The convex hull of all collision shapes, which fills hollows and gaps.
    """


@dataclass(kw_only=True, frozen=True)
class SphereFitAccuracy:
    """
    How closely spheres follow the collision shapes of a body, estimated from samples.
    """

    uncovered_depth: float
    """
    How far the surface of the body reaches out of the spheres at most, in meters.
    """

    protrusion: float
    """
    How far the spheres reach out of the body at most, in meters.
    """

    def largest_goal_ratio(self, *, goal: SphereFitAccuracy) -> float:
        """
        :param goal: The distances to reach, both above zero.
        :return: How many times as large as its goal the distance is that misses its
            goal most, which is at most 1 if both are reached.
        """
        return max(
            self.uncovered_depth / goal.uncovered_depth,
            self.protrusion / goal.protrusion,
        )

    def misses_protrusion_most(self, *, goal: SphereFitAccuracy) -> bool:
        """
        :param goal: The distances to reach, both above zero.
        :return: Whether the protrusion is larger relative to its goal than the uncovered
            depth.
        """
        return (
            self.protrusion / goal.protrusion
            > self.uncovered_depth / goal.uncovered_depth
        )


@dataclass(kw_only=True, frozen=True)
class SphereFitOptions:
    """
    What to fit spheres to, and how many to use.

    Numbers of spheres are tried from the fewest to the most until one reaches the goal.
    If both are equal, that number is used.

    .. note:: The goal is not a limit, the spheres can miss it.
    """

    fewest_spheres: int = 1
    """
    The smallest number of spheres to try.
    """

    most_spheres: int = 8
    """
    The largest number of spheres to try.
    """

    minimum_radius: float = 0.0
    """
    The smallest radius a sphere may have, in meters.
    """

    maximum_radius: float = math.inf
    """
    The largest radius a sphere may have, in meters.
    """

    goal: SphereFitAccuracy = SphereFitAccuracy(uncovered_depth=0.015, protrusion=0.01)
    """
    The accuracy to reach, at which no more spheres are added. Fits that miss it are
    compared by :meth:`SphereFitAccuracy.largest_goal_ratio`.
    """

    attempts: int = 3
    """
    How many random starts to compare for each number of spheres and each choice of loss
    weights.
    """

    target: SphereFitTarget = SphereFitTarget.COLLISION_MESH
    """
    The volume the spheres are fitted to.
    """

    focus: SphereApproximationFocus | None = None
    """
    Whether the spheres favour covering the volume or following the surface, or None to
    choose what comes closest to the goal.
    """

    def __post_init__(self) -> None:
        """
        :raises InvalidSphereFitGoal: If a distance of the goal is not above zero.
        """
        if min(self.goal.uncovered_depth, self.goal.protrusion) <= 0:
            raise InvalidSphereFitGoal(
                uncovered_depth=self.goal.uncovered_depth,
                protrusion=self.goal.protrusion,
            )


# %% fits


@dataclass(kw_only=True, frozen=True)
class SphereFit:
    """
    Spheres standing in for a body, and how well they fit.
    """

    spheres: list[Sphere]
    """
    The spheres in the frame of the body.
    """

    accuracy: SphereFitAccuracy
    """
    How closely the spheres follow the collision shapes of the body.
    """

    options: SphereFitOptions | None = None
    """
    The options the spheres were fitted with, or None if they were not fitted here.
    """

    surface_share: float | None = None
    """
    The chosen one of :attr:`BodySphereFitter.surface_shares`, or None if it was not
    chosen by the goal.
    """

    @property
    def misses_goal(self) -> bool:
        """
        Whether the spheres were fitted here and a distance is larger than its goal.
        """
        return (
            self.options is not None
            and self.accuracy.largest_goal_ratio(goal=self.options.goal) > 1
        )


@dataclass(kw_only=True, eq=False)
class BodySphereFitter:
    """
    Fits spheres to the collision shapes of one body.

    .. note:: A shape that encloses no volume is replaced by its convex hull, since
        spheres can only be fitted to a volume. So is a union of shapes or of
        overlapping parts that is not closed.
    """

    body: Body
    """
    The body to fit spheres to.
    """

    surface_point_count: int = 4000
    """
    The number of points drawn on the surface of the body to measure how much of it is
    uncovered, in addition to its vertices.
    """

    surface_shares: tuple[float, ...] = (0.0, 0.125, 0.25, 0.375, 1.0)
    """
    The shares of :attr:`SphereApproximationFocus.SURFACE` in the loss weights to choose
    from, in ascending order; :attr:`SphereApproximationFocus.VOLUME` has the rest.
    """

    unit_sphere: trimesh.Trimesh = field(
        default_factory=lambda: trimesh.creation.icosphere(subdivisions=2), repr=False
    )
    """
    A sphere of radius 1 whose vertices are the points at which spheres are checked for
    reaching out of the body.
    """

    @cached_property
    def has_open_shape(self) -> bool:
        """
        Whether any collision shape encloses no volume.
        """
        return any(not shape.mesh.is_volume for shape in self.body.collision.shapes)

    @cached_property
    def shape_volumes(self) -> list[trimesh.Trimesh]:
        """
        The volumes the collision shapes enclose, in the frame of the body. Overlapping
        parts of one shape are volumes of their own.
        """
        volumes = []
        for shape in self.body.collision.shapes:
            mesh = shape.mesh if shape.mesh.is_volume else shape.mesh.convex_hull
            if mesh.is_volume:
                volume = mesh.copy().apply_transform(shape.origin.to_np())
                volumes.extend(self._separate_overlapping_parts(mesh=volume))
        return volumes

    @cached_property
    def united_shapes(self) -> trimesh.Trimesh:
        """
        The union of :attr:`shape_volumes`, or the collision shapes as they are if they
        enclose none.
        """
        if not self.shape_volumes:
            return self.body.collision.combined_mesh
        if len(self.shape_volumes) == 1:
            return self.shape_volumes[0]
        return self._merge_coincident_vertices(
            mesh=trimesh.boolean.union(self.shape_volumes)
        )

    @staticmethod
    def _separate_overlapping_parts(*, mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
        """
        :param mesh: A mesh that encloses a volume.
        :return: The outward-facing parts of the mesh if :class:`SphereApproximation`
            rejects it because they overlap, or else only the mesh itself.
        """
        outward_parts = OutwardMeshParts(mesh=mesh)
        tolerated_volume = SphereApproximation.part_overlap_tolerance * mesh.volume
        if outward_parts.overlap_volume <= tolerated_volume:
            return [mesh]
        return outward_parts.parts

    @staticmethod
    def _merge_coincident_vertices(*, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """
        :param mesh: A union, whose slivers would tear it open when it is stored.
        :return: The mesh without the faces that collapse when vertices closer together
            than the rounding of a stored mesh are merged.
        """
        merged_mesh = mesh.copy()
        merged_mesh.merge_vertices()
        sorted_faces = np.sort(merged_mesh.faces, axis=1)
        merged_mesh.update_faces(np.diff(sorted_faces, axis=1).all(axis=1))
        merged_mesh.remove_unreferenced_vertices()
        return merged_mesh

    @cached_property
    def has_open_union(self) -> bool:
        """
        Whether :attr:`united_shapes` is not closed when it is stored as a shape, though
        there are :attr:`shape_volumes`.
        """
        return (
            len(self.shape_volumes) > 0
            and not Mesh.from_trimesh(mesh=self.united_shapes).mesh.is_volume
        )

    @cached_property
    def collision_mesh(self) -> trimesh.Trimesh:
        """
        The volume of all collision shapes together, in the frame of the body.
        """
        if self.has_open_union:
            return self.united_shapes.convex_hull
        return self.united_shapes

    @property
    def can_fit_spheres(self) -> bool:
        """
        Whether the collision shapes enclose a volume to fit spheres to.
        """
        return self.collision_mesh.is_volume

    def target_mesh(self, *, target: SphereFitTarget) -> trimesh.Trimesh:
        """
        :param target: The volume to fit spheres to.
        :return: The mesh of that volume, in the frame of the body.
        """
        if target is SphereFitTarget.CONVEX_HULL:
            return self.collision_mesh.convex_hull
        return self.collision_mesh

    def fit_spheres(
        self,
        *,
        options: SphereFitOptions,
        first_seed: int,
        progress_callback: Callable[[float], None] | None = None,
    ) -> SphereFit:
        """
        :param options: What to fit spheres to, and how many to use.
        :param first_seed: The seed of the first attempt with each number of spheres;
            every further attempt uses the next one.
        :param progress_callback: Called after every attempt with the fraction of the
            spheres of all attempts that are fitted or skipped, which can stay below 1
            if not all attempts are needed.
        :return: The first fit that reaches the goal of the options, or else the one with
            the smallest :meth:`SphereFitAccuracy.largest_goal_ratio`.
        :raises ShapeEnclosesNoVolume: If :attr:`can_fit_spheres` is False.
        """
        shape = Mesh.from_trimesh(mesh=self.target_mesh(target=options.target))
        surface_shares = self.surface_shares if options.focus is None else (None,)
        sphere_counts = range(options.fewest_spheres, options.most_spheres + 1)
        attempts_per_count = options.attempts * len(surface_shares)
        total_sphere_count = attempts_per_count * sum(sphere_counts)
        finished_sphere_count = 0
        fits = []
        for sphere_count in sphere_counts:
            for share_index, surface_share in enumerate(surface_shares):
                attempts = []
                for attempt_index in range(options.attempts):
                    attempts.append(
                        self._fit_once(
                            shape=shape,
                            sphere_count=sphere_count,
                            seed=first_seed + attempt_index,
                            options=options,
                            surface_share=surface_share,
                        )
                    )
                    if progress_callback is not None:
                        finished_attempts = (
                            share_index * options.attempts + attempt_index + 1
                        )
                        progress_callback(
                            (finished_sphere_count + finished_attempts * sphere_count)
                            / total_sphere_count
                        )
                fits.append(self._closest_to_goal(fits=attempts, goal=options.goal))
                if not fits[-1].misses_goal:
                    return fits[-1]
                if not fits[-1].accuracy.misses_protrusion_most(goal=options.goal):
                    break
            finished_sphere_count += attempts_per_count * sphere_count
        return self._closest_to_goal(fits=fits, goal=options.goal)

    @staticmethod
    def _closest_to_goal(
        *, fits: list[SphereFit], goal: SphereFitAccuracy
    ) -> SphereFit:
        """
        :param fits: The fits to choose from, at least one.
        :param goal: The accuracy to reach.
        :return: The fit with the smallest
            :meth:`SphereFitAccuracy.largest_goal_ratio`.
        """
        return min(fits, key=lambda fit: fit.accuracy.largest_goal_ratio(goal=goal))

    def _fit_once(
        self,
        *,
        shape: Mesh,
        sphere_count: int,
        seed: int,
        options: SphereFitOptions,
        surface_share: float | None,
    ) -> SphereFit:
        """
        :param shape: The volume to fit spheres to, in the frame of the body.
        :param sphere_count: The number of spheres.
        :param seed: The seed of the random start.
        :param options: The options the fit is a part of.
        :param surface_share: One of :attr:`surface_shares`, or None to use the focus of
            the options.
        :return: The fit from that random start.
        """
        sphere_set = SphereApproximation(
            shape=shape,
            sphere_count=sphere_count,
            loss_weights=self._loss_weights(
                options=options, surface_share=surface_share
            ),
            minimum_radius=options.minimum_radius,
            maximum_radius=options.maximum_radius,
            seed=seed,
        ).compute_sphere_set()
        spheres = [
            Sphere(
                origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=float(center[0]),
                    y=float(center[1]),
                    z=float(center[2]),
                    reference_frame=self.body,
                ),
                radius=float(radius),
            )
            for center, radius in zip(sphere_set.centers, sphere_set.radii)
        ]
        return replace(
            self.create_fit(spheres=spheres),
            options=options,
            surface_share=surface_share,
        )

    @staticmethod
    def _loss_weights(
        *, options: SphereFitOptions, surface_share: float | None
    ) -> SphereApproximationLossWeights:
        """
        :param options: The options of the fit.
        :param surface_share: See :meth:`_fit_once`.
        :return: The loss weights to fit spheres with.
        """
        if surface_share is None:
            return options.focus
        return SphereApproximationFocus.VOLUME.blend(
            other=SphereApproximationFocus.SURFACE, other_share=surface_share
        )

    def create_fit(self, *, spheres: list[Sphere]) -> SphereFit:
        """
        :param spheres: Spheres in the frame of the body, at least one.
        :return: These spheres and how well they fit.
        """
        return SphereFit(
            spheres=spheres, accuracy=self.measure_accuracy(spheres=spheres)
        )

    def measure_accuracy(self, *, spheres: list[Sphere]) -> SphereFitAccuracy:
        """
        :param spheres: Spheres in the frame of the body, at least one.
        :return: How closely they follow the collision shapes, whatever they were fitted
            to.
        """
        sphere_set = SphereSet(
            centers=np.array([sphere.origin.to_np()[:3, 3] for sphere in spheres]),
            radii=np.array([sphere.radius for sphere in spheres]),
        )
        points_on_spheres = (
            sphere_set.centers[:, None]
            + sphere_set.radii[:, None, None] * self.unit_sphere.vertices
        ).reshape(-1, 3)
        depths_in_body = trimesh.proximity.signed_distance(
            self.collision_mesh, points_on_spheres
        )
        return SphereFitAccuracy(
            uncovered_depth=max(
                0.0,
                float(
                    sphere_set.signed_distances(points=self._points_on_surface).max()
                ),
            ),
            protrusion=max(0.0, float(-depths_in_body.min())),
        )

    @cached_property
    def _points_on_surface(self) -> npt.NDArray[np.float64]:
        """
        The vertices of all collision shapes and points drawn on them, one per row.
        """
        mesh = self.body.collision.combined_mesh
        sampled_points, _ = trimesh.sample.sample_surface(
            mesh, self.surface_point_count, seed=0
        )
        return np.concatenate([mesh.vertices, sampled_points])


# %% choosing between fits


@dataclass(kw_only=True, eq=False)
class BodySphereHistory:
    """
    The fits made for one body, one of which is selected.

    A fit of None stands for the exact shape of the body.
    """

    fitter: BodySphereFitter
    """
    Fits spheres to the body.
    """

    fits: list[SphereFit | None] = field(default_factory=lambda: [None])
    """
    All fits in the order they were added, at least one.
    """

    selected_index: int = 0
    """
    The index of the selected fit in :attr:`fits`.
    """

    next_seed: int = 0
    """
    The first seed that no fit has tried.
    """

    @property
    def selected_fit(self) -> SphereFit | None:
        """
        The selected fit, or None if the body keeps its exact shape.
        """
        return self.fits[self.selected_index]

    def compute_fit(
        self,
        *,
        options: SphereFitOptions,
        progress_callback: Callable[[float], None] | None = None,
    ) -> SphereFit:
        """
        Fit spheres from random starts that were not used before, without adding the fit.

        :param options: What to fit spheres to, and how many to use.
        :param progress_callback: See :meth:`BodySphereFitter.fit_spheres`.
        :return: The fit.
        """
        fit = self.fitter.fit_spheres(
            options=options,
            first_seed=self.next_seed,
            progress_callback=progress_callback,
        )
        self.next_seed += options.attempts
        return fit

    def add_fit(self, *, fit: SphereFit | None) -> None:
        """
        Add a fit after all others and select it.

        :param fit: The fit, or None for the exact shape of the body.
        """
        self.fits.append(fit)
        self.selected_index = len(self.fits) - 1

    def select_previous(self) -> None:
        """
        Select the fit before the selected one, if there is one.
        """
        self.selected_index = max(self.selected_index - 1, 0)

    def select_next(self) -> None:
        """
        Select the fit after the selected one, if there is one.
        """
        self.selected_index = min(self.selected_index + 1, len(self.fits) - 1)


# %% editing the spheres of several bodies


@dataclass(kw_only=True, eq=False)
class SphereEditor:
    """
    Fits spheres to several bodies and keeps the fits of each of them.
    """

    histories: dict[Body, BodySphereHistory]
    """
    The fits of each body.
    """

    @classmethod
    def from_bodies(cls, *, bodies: list[Body]) -> Self:
        """
        :param bodies: The bodies to edit, all of which have collision shapes.
        :return: An editor in which every body keeps its exact shape.
        """
        return cls(
            histories={
                body: BodySphereHistory(fitter=BodySphereFitter(body=body))
                for body in bodies
            }
        )

    @cached_property
    def _shape_hashes(self) -> dict[Body, str]:
        """
        A hash of the collision shapes of each body, equal for equal shapes.
        """
        return {
            body: trimesh_quantized_hash(body.collision.combined_mesh)
            for body in self.histories
        }

    def group_by_shape(self, *, bodies: list[Body]) -> list[list[Body]]:
        """
        :param bodies: Bodies of this editor.
        :return: For each shape among the given bodies, all bodies of this editor that
            have this shape in the same place relative to their frame.
        """
        hashes = dict.fromkeys(self._shape_hashes[body] for body in bodies)
        return [
            [
                body
                for body, other_hash in self._shape_hashes.items()
                if other_hash == shape_hash
            ]
            for shape_hash in hashes
        ]

    def fit_group(
        self,
        *,
        bodies: list[Body],
        options: SphereFitOptions,
        progress_callback: Callable[[float], None] | None = None,
    ) -> None:
        """
        Fit spheres to the first body and select the fit for all of them.

        :param bodies: Bodies of this editor that have the same shape, at least one.
        :param options: What to fit spheres to, and how many to use.
        :param progress_callback: See :meth:`BodySphereFitter.fit_spheres`.
        """
        fit = self.histories[bodies[0]].compute_fit(
            options=options, progress_callback=progress_callback
        )
        for body in bodies:
            self.histories[body].add_fit(fit=fit)

    def add_spheres(self, *, body: Body, spheres: list[Sphere]) -> None:
        """
        Select spheres that were not fitted here.

        :param body: A body of this editor.
        :param spheres: Spheres in the frame of the body, at least one.
        """
        history = self.histories[body]
        history.add_fit(fit=history.fitter.create_fit(spheres=spheres))

    def selected_spheres(self, *, bodies: list[Body]) -> dict[Body, list[Sphere]]:
        """
        :param bodies: Bodies of this editor.
        :return: The selected spheres of those of the given bodies that have any, in the
            frame of each body.
        """
        return {
            body: self._copy_spheres(spheres=fit.spheres, body=body)
            for body in bodies
            if (fit := self.histories[body].selected_fit) is not None
        }

    @staticmethod
    def _copy_spheres(*, spheres: list[Sphere], body: Body) -> list[Sphere]:
        """
        :param spheres: The spheres of a fit, which bodies of the same shape share.
        :param body: One of these bodies.
        :return: Spheres of its own for that body.
        """
        return [
            Sphere(
                origin=HomogeneousTransformationMatrix3Dimensional(
                    data=sphere.origin.to_np(), reference_frame=body
                ),
                radius=sphere.radius,
            )
            for sphere in spheres
        ]

    def update_collision_spheres(self, *, world: World) -> None:
        """
        Replace :attr:`Body.collision_spheres` of every body of this editor by its
        selected spheres, so that it is checked by them, or by its exact shape if it has
        none.

        :param world: The world of the bodies.
        """
        selected_spheres = self.selected_spheres(bodies=list(self.histories))
        with world.modify_world():
            for body in self.histories:
                body.update_collision_spheres(
                    collision_spheres=ShapeCollection(
                        shapes=selected_spheres.get(body, [])
                    )
                )
