"""
Tests of approximating the volume a shape encloses by spheres.
"""

from __future__ import annotations

# %% Imports
import dataclasses

import numpy as np
import pytest
import scipy.optimize
import trimesh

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
from semantic_digital_twin.spatial_computations.sphere_approximation import (
    MeshSamples,
    SphereApproximation,
    SphereApproximationFocus,
    SphereApproximationLoss,
    SphereApproximationLossWeights,
    SphereApproximationQuality,
    SphereSet,
)
from semantic_digital_twin.world_description.geometry import Box, Mesh, Scale


# %% Fixtures
def zero_weights() -> SphereApproximationLossWeights:
    """
    :return: Loss weights that switch every term off.
    """
    return SphereApproximationLossWeights(
        interior_coverage=0.0,
        sphere_overlap=0.0,
        protrusion=0.0,
        surface_distance=0.0,
        sphere_containment=0.0,
        spherical_quadric_error=0.0,
    )


@pytest.fixture(scope="module")
def flat_box() -> Box:
    """
    A flat, elongated box, which a few spheres cannot cover without a trade-off between
    covering its volume and staying inside it.
    """
    return Box(scale=Scale(x=0.3, y=0.1, z=0.05))


@pytest.fixture(scope="module")
def qualities(
    flat_box: Box,
) -> dict[SphereApproximationFocus, SphereApproximationQuality]:
    """
    The quality of eight spheres fitted to :func:`flat_box` with the weights of every
    focus.
    """
    return {
        focus: SphereApproximationQuality.from_sphere_set(
            mesh=flat_box.mesh,
            sphere_set=SphereApproximation(
                shape=flat_box, sphere_count=8, loss_weights=focus
            ).compute_sphere_set(),
        )
        for focus in SphereApproximationFocus
    }


@pytest.fixture(scope="module")
def dumbbell() -> Mesh:
    """
    Two balls joined by a thin bar, on which spheres pushed out of the mesh by the
    protrusion term once escaped it entirely.
    """
    return Mesh.from_trimesh(
        mesh=trimesh.boolean.union(
            [
                trimesh.creation.cylinder(radius=0.03, height=0.5),
                trimesh.creation.icosphere(radius=0.07).apply_translation([0, 0, 0.25]),
                trimesh.creation.icosphere(radius=0.07).apply_translation(
                    [0, 0, -0.25]
                ),
            ]
        )
    )


@pytest.fixture
def two_spheres() -> SphereSet:
    """
    A unit sphere at the origin, and a sphere of radius 0.5 whose center is 0.2 along x.
    """
    return SphereSet(
        centers=np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]]), radii=np.array([1.0, 0.5])
    )


@pytest.fixture
def single_point_samples() -> MeshSamples:
    """
    One interior point at 3 along x, and one surface point at 0.5 along x whose normal
    points along x.
    """
    return MeshSamples(
        interior_points=np.array([[3.0, 0.0, 0.0]]),
        surface_points=np.array([[0.5, 0.0, 0.0]]),
        surface_normals=np.array([[1.0, 0.0, 0.0]]),
    )


# %% Loss terms
@pytest.mark.parametrize(
    "weights, expected_loss",
    [
        (dataclasses.replace(zero_weights(), interior_coverage=1.0), 2.0),
        (dataclasses.replace(zero_weights(), protrusion=1.0), 0.5),
        (dataclasses.replace(zero_weights(), surface_distance=1.0), 0.5),
        (dataclasses.replace(zero_weights(), spherical_quadric_error=1.0), 0.25),
        (dataclasses.replace(zero_weights(), sphere_overlap=1.0), 1.3),
        (dataclasses.replace(zero_weights(), sphere_containment=1.0), 0.045),
    ],
)
def test_loss_term_measures_its_residual(
    weights: SphereApproximationLossWeights,
    expected_loss: float,
    two_spheres: SphereSet,
    single_point_samples: MeshSamples,
) -> None:
    """
    Each loss term alone evaluates to the residual worked out by hand for
    :func:`two_spheres` and :func:`single_point_samples`.
    """
    loss = SphereApproximationLoss(
        samples=single_point_samples, weights=weights, sphere_count=2
    )
    value, _ = loss.evaluate(values=two_spheres.to_flat_array())
    assert value == pytest.approx(expected_loss)


def test_smoothed_loss_approaches_the_exact_loss(
    two_spheres: SphereSet, single_point_samples: MeshSamples
) -> None:
    """
    As the smoothing shrinks, the smoothed loss tends to the loss with its kinks kept.
    """
    weights = SphereApproximationFocus.BALANCED
    exact, _ = SphereApproximationLoss(
        samples=single_point_samples, weights=weights, sphere_count=2
    ).evaluate(values=two_spheres.to_flat_array())
    smoothed, _ = SphereApproximationLoss(
        samples=single_point_samples, weights=weights, sphere_count=2, smoothing=1e-6
    ).evaluate(values=two_spheres.to_flat_array())
    assert smoothed == pytest.approx(exact, rel=1e-4)


def test_loss_gradient_matches_finite_differences(flat_box: Box) -> None:
    """
    The gradient of the loss is the derivative of its value.
    """
    approximation = SphereApproximation(
        shape=flat_box,
        sphere_count=3,
        interior_point_count=200,
        surface_point_count=200,
    )
    values = approximation.compute_sphere_set().to_flat_array() + 1e-3
    _, gradient = approximation.loss.evaluate(values=values)
    finite_differences = scipy.optimize.approx_fprime(
        values, lambda point: approximation.loss.evaluate(values=point)[0], 1e-7
    )
    np.testing.assert_allclose(gradient, finite_differences, rtol=1e-3, atol=1e-3)


def test_unsmoothed_loss_gradient_matches_finite_differences(flat_box: Box) -> None:
    """
    Away from its kinks, the gradient of the loss without smoothing is the derivative of
    its value.
    """
    approximation = SphereApproximation(
        shape=flat_box,
        sphere_count=3,
        interior_point_count=200,
        surface_point_count=200,
    )
    loss = SphereApproximationLoss(
        samples=approximation.samples,
        weights=approximation.loss_weights,
        sphere_count=approximation.sphere_count,
    )
    values = approximation.compute_sphere_set().to_flat_array() + 1e-3
    _, gradient = loss.evaluate(values=values)
    finite_differences = scipy.optimize.approx_fprime(
        values, lambda point: loss.evaluate(values=point)[0], 1e-7
    )
    np.testing.assert_allclose(gradient, finite_differences, rtol=1e-3, atol=1e-3)


# %% Stopping the optimisation
def test_looser_loss_tolerance_stops_after_fewer_evaluations(
    flat_box: Box, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A larger relative loss tolerance ends the fit after fewer evaluations of the loss.
    """
    evaluations = []
    evaluate = SphereApproximationLoss.evaluate

    def counting_evaluate(
        self: SphereApproximationLoss, *, values: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """
        :return: What :meth:`SphereApproximationLoss.evaluate` returns, once the call
            is counted.
        """
        evaluations.append(values)
        return evaluate(self, values=values)

    monkeypatch.setattr(SphereApproximationLoss, "evaluate", counting_evaluate)
    evaluation_counts = {}
    for tolerance in [1e-9, 1e-3]:
        evaluations.clear()
        SphereApproximation(
            shape=flat_box,
            sphere_count=8,
            relative_loss_tolerance=tolerance,
            maximum_refinement_rounds=0,
        ).compute_sphere_set()
        evaluation_counts[tolerance] = len(evaluations)
    assert evaluation_counts[1e-3] < evaluation_counts[1e-9]


# %% Focus presets
def test_volume_focus_covers_nearly_the_whole_volume(
    qualities: dict[SphereApproximationFocus, SphereApproximationQuality],
) -> None:
    """
    Spheres fitted for volume cover nearly the whole box.
    """
    assert qualities[SphereApproximationFocus.VOLUME].inside_volume_ratio > 0.95


def test_surface_focus_stays_inside_the_mesh(
    qualities: dict[SphereApproximationFocus, SphereApproximationQuality],
) -> None:
    """
    Spheres fitted for the surface hardly reach out of the box.
    """
    assert qualities[SphereApproximationFocus.SURFACE].outside_volume_ratio < 0.02


def test_focus_orders_coverage_and_protrusion(
    qualities: dict[SphereApproximationFocus, SphereApproximationQuality],
) -> None:
    """
    Balanced spheres lie between volume and surface spheres both in how much of the box
    they cover and in how far they reach out of it.
    """
    volume = qualities[SphereApproximationFocus.VOLUME]
    balanced = qualities[SphereApproximationFocus.BALANCED]
    surface = qualities[SphereApproximationFocus.SURFACE]
    assert (
        volume.inside_volume_ratio
        > balanced.inside_volume_ratio
        > surface.inside_volume_ratio
    )
    assert (
        volume.outside_volume_ratio
        > balanced.outside_volume_ratio
        > surface.outside_volume_ratio
    )


@pytest.mark.parametrize(
    "surface_share, expected_weight", [(0.0, 1.0), (0.5, 10.0), (1.0, 100.0)]
)
def test_loss_weights_are_blended_by_their_ratio(
    surface_share: float,
    expected_weight: float,
) -> None:
    volume_weights, surface_weights = (
        SphereApproximationLossWeights(
            **dict.fromkeys(dataclasses.asdict(zero_weights()), weight)
        )
        for weight in (1.0, 100.0)
    )

    blended = volume_weights.blend(other=surface_weights, other_share=surface_share)

    assert dataclasses.astuple(blended) == pytest.approx(
        (expected_weight,) * len(dataclasses.fields(blended))
    )


def test_presets_blend_into_plain_loss_weights() -> None:
    """
    A preset is a set of loss weights itself, and blending it gives plain weights.
    """
    blended = SphereApproximationFocus.VOLUME.blend(
        other=SphereApproximationFocus.SURFACE, other_share=0.0
    )
    assert type(blended) is SphereApproximationLossWeights
    assert blended == SphereApproximationFocus.VOLUME


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_surface_focus_keeps_spheres_inside_a_thin_mesh(
    dumbbell: Mesh, seed: int
) -> None:
    """
    Spheres fitted for the surface of a mesh with a thin part stay inside it, rather
    than leaving it once they reach out of it.
    """
    approximation = SphereApproximation(
        shape=dumbbell,
        sphere_count=8,
        loss_weights=SphereApproximationFocus.SURFACE,
        seed=seed,
    )
    quality = SphereApproximationQuality.from_sphere_set(
        mesh=approximation.mesh, sphere_set=approximation.compute_sphere_set()
    )
    assert quality.outside_volume_ratio < 0.02


# %% Mesh size
def test_a_larger_mesh_is_covered_as_well(flat_box: Box) -> None:
    """
    The same weights cover a mesh ten times as large as much, and let the spheres reach
    out of it as far, relative to its volume.
    """
    larger_box = Box(
        scale=Scale(
            x=flat_box.scale.x * 10, y=flat_box.scale.y * 10, z=flat_box.scale.z * 10
        )
    )
    original, larger = (
        SphereApproximationQuality.from_sphere_set(
            mesh=box.mesh,
            sphere_set=SphereApproximation(
                shape=box, sphere_count=8
            ).compute_sphere_set(),
        )
        for box in (flat_box, larger_box)
    )
    assert larger.inside_volume_ratio == pytest.approx(
        original.inside_volume_ratio, abs=0.01
    )
    assert larger.outside_volume_ratio == pytest.approx(
        original.outside_volume_ratio, abs=0.01
    )


# %% Placement in the shape's frame
def test_spheres_move_and_turn_with_the_shape_origin() -> None:
    """
    The spheres of a shape with a moved and turned origin are the spheres of the same
    shape at the identity, moved and turned by that origin.
    """
    scale = Scale(x=0.2, y=0.1, z=0.1)
    origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.0, y=-2.0, z=0.5, roll=0.3, pitch=-0.2, yaw=1.1
    )
    spheres = SphereApproximation(
        shape=Box(scale=scale, origin=origin), sphere_count=4
    ).compute_spheres()
    spheres_at_identity = SphereApproximation(
        shape=Box(scale=scale), sphere_count=4
    ).compute_spheres()
    np.testing.assert_allclose(
        [sphere.origin.to_np() for sphere in spheres],
        [origin.to_np() @ sphere.origin.to_np() for sphere in spheres_at_identity],
    )
    assert [sphere.radius for sphere in spheres] == [
        sphere.radius for sphere in spheres_at_identity
    ]


# %% Reproducibility
def test_repeated_fits_give_the_same_spheres(flat_box: Box) -> None:
    """
    Fitting the same approximation twice draws the same random numbers both times.
    """
    approximation = SphereApproximation(shape=flat_box, sphere_count=4)
    first_fit = approximation.compute_sphere_set()
    second_fit = approximation.compute_sphere_set()
    np.testing.assert_array_equal(first_fit.centers, second_fit.centers)
    np.testing.assert_array_equal(first_fit.radii, second_fit.radii)


# %% Moving misplaced spheres
def test_collapsed_and_outside_spheres_are_misplaced(flat_box: Box) -> None:
    """
    A sphere is misplaced when its radius collapsed or its center left the mesh.
    """
    approximation = SphereApproximation(shape=flat_box, sphere_count=3)
    sphere_set = SphereSet(
        centers=np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        radii=np.full(3, approximation.mean_radius),
    )
    sphere_set.radii[1] = 0.0
    np.testing.assert_array_equal(
        approximation.misplaced_sphere_mask(sphere_set=sphere_set),
        [False, True, True],
    )


def test_misplaced_sphere_moves_to_the_least_covered_point(flat_box: Box) -> None:
    """
    A collapsed sphere moves to the interior sample farthest outside the other spheres.
    """
    approximation = SphereApproximation(shape=flat_box, sphere_count=2)
    left_half = SphereSet(
        centers=np.array([[-0.075, 0.0, 0.0]]), radii=np.array([0.08])
    )
    sphere_set = SphereSet(
        centers=np.vstack([left_half.centers, [[0.0, 0.0, 0.0]]]),
        radii=np.append(left_half.radii, 0.0),
    )
    points = approximation.samples.interior_points
    least_covered = points[np.argmax(left_half.signed_distances(points=points))]
    moved = approximation.move_misplaced_spheres(sphere_set=sphere_set)
    np.testing.assert_array_equal(moved.centers[1], least_covered)
    np.testing.assert_array_equal(moved.centers[0], left_half.centers[0])


# %% Limiting the radius
def test_no_sphere_is_larger_than_the_maximum_radius(flat_box: Box) -> None:
    """
    Spheres that would grow larger without a limit stay within it.
    """
    maximum_radius = 0.02
    unlimited, limited = (
        SphereApproximation(
            shape=flat_box, sphere_count=4, maximum_radius=radius
        ).compute_sphere_set()
        for radius in (np.inf, maximum_radius)
    )

    assert unlimited.radii.max() > maximum_radius
    assert limited.radii.max() <= maximum_radius


def test_no_sphere_is_smaller_than_the_minimum_radius(flat_box: Box) -> None:
    """
    Spheres that would shrink further without a limit stay at or above it; the limit
    lies halfway between the smallest and the largest radius of the unlimited fit.
    """
    unlimited = SphereApproximation(shape=flat_box, sphere_count=4).compute_sphere_set()
    minimum_radius = (unlimited.radii.min() + unlimited.radii.max()) / 2
    limited = SphereApproximation(
        shape=flat_box, sphere_count=4, minimum_radius=minimum_radius
    ).compute_sphere_set()

    assert unlimited.radii.min() < minimum_radius
    assert limited.radii.min() >= minimum_radius


def test_equal_limits_give_all_spheres_the_same_radius(flat_box: Box) -> None:
    """
    Only the centers are optimised when both limits are equal.
    """
    radius = 0.03

    sphere_set = SphereApproximation(
        shape=flat_box, sphere_count=4, minimum_radius=radius, maximum_radius=radius
    ).compute_sphere_set()

    np.testing.assert_array_equal(sphere_set.radii, np.full(4, radius))


def test_a_moved_sphere_keeps_the_minimum_radius(flat_box: Box) -> None:
    """
    A sphere moved to where only a smaller one fits still has the minimum radius.
    """
    minimum_radius = 0.1
    approximation = SphereApproximation(
        shape=flat_box, sphere_count=1, minimum_radius=minimum_radius
    )
    outside = SphereSet(
        centers=np.array([[1.0, 0.0, 0.0]]), radii=np.array([minimum_radius])
    )

    moved = approximation.move_misplaced_spheres(sphere_set=outside)

    np.testing.assert_array_equal(moved.radii, [minimum_radius])


def test_spheres_at_a_small_maximum_radius_have_not_collapsed(flat_box: Box) -> None:
    """
    A limit far below the size of the mesh does not make every sphere count as
    collapsed.
    """
    maximum_radius = 0.001
    approximation = SphereApproximation(
        shape=flat_box, sphere_count=1, maximum_radius=maximum_radius
    )
    sphere_set = SphereSet(centers=np.zeros((1, 3)), radii=np.array([maximum_radius]))

    assert not approximation.misplaced_sphere_mask(sphere_set=sphere_set).any()


# %% Interior samples
class MeshThatContainsNoPoint(trimesh.Trimesh):
    """
    A closed mesh whose point-containment test misreports every point as outside.
    """

    def contains(self, points: np.ndarray) -> np.ndarray:
        return np.zeros(len(points), dtype=bool)


def test_interior_of_a_diagonal_rod_is_sampled_in_few_rounds() -> None:
    """
    A thin rod along the diagonal of its axis-aligned bounds fills a tiny share of them,
    but most of its oriented bounding box, so two rounds find its interior.
    """
    rod = trimesh.creation.cylinder(radius=0.005, height=1.0)
    rod.apply_transform(
        trimesh.geometry.align_vectors([0.0, 0.0, 1.0], [1.0, 1.0, 1.0])
    )
    samples = MeshSamples.from_mesh(
        mesh=rod,
        interior_point_count=500,
        surface_point_count=10,
        random_generator=np.random.default_rng(0),
        maximum_interior_sampling_rounds=2,
    )
    assert len(samples.interior_points) == 500
    assert rod.contains(samples.interior_points).all()


def test_interior_sampling_that_finds_no_point_stops() -> None:
    """
    When the mesh reports no candidate as inside, sampling gives up instead of drawing
    forever.
    """
    box = trimesh.creation.box()
    mesh = MeshThatContainsNoPoint(vertices=box.vertices, faces=box.faces)
    with pytest.raises(InteriorSamplingFailed):
        MeshSamples.from_mesh(
            mesh=mesh,
            interior_point_count=10,
            surface_point_count=10,
            random_generator=np.random.default_rng(0),
        )


# %% Invalid inputs
@pytest.mark.parametrize(
    "minimum_radius, maximum_radius",
    [(0.0, 0.0), (0.0, -1.0), (-1.0, 1.0), (2.0, 1.0), (np.inf, np.inf)],
)
def test_radius_limits_no_sphere_can_have_are_rejected(
    flat_box: Box, minimum_radius: float, maximum_radius: float
) -> None:
    """
    The limits have to leave a positive, finite radius, and not be negative.
    """
    with pytest.raises(InvalidRadiusLimits):
        SphereApproximation(
            shape=flat_box,
            sphere_count=1,
            minimum_radius=minimum_radius,
            maximum_radius=maximum_radius,
        )


def test_mesh_without_volume_is_rejected() -> None:
    """
    A mesh with a hole encloses no volume, so it cannot be approximated.
    """
    box = trimesh.creation.box()
    open_box = Mesh.from_trimesh(
        mesh=trimesh.Trimesh(vertices=box.vertices, faces=box.faces[:-1])
    )
    with pytest.raises(ShapeEnclosesNoVolume):
        SphereApproximation(shape=open_box, sphere_count=4)


@pytest.mark.parametrize("sphere_count", [0, 11])
def test_sphere_count_outside_the_interior_samples_is_rejected(
    flat_box: Box, sphere_count: int
) -> None:
    """
    At least one sphere, and at most one per interior sample, can be fitted.
    """
    with pytest.raises(InvalidSphereCount):
        SphereApproximation(
            shape=flat_box, sphere_count=sphere_count, interior_point_count=10
        )


def test_fit_without_surface_points_is_rejected(flat_box: Box) -> None:
    """
    The surface terms of the loss average over the surface samples, so there has to be
    at least one.
    """
    with pytest.raises(InvalidSurfacePointCount):
        SphereApproximation(shape=flat_box, sphere_count=1, surface_point_count=0)


# %% Meshes made of several closed parts
def test_mesh_of_overlapping_parts_is_rejected() -> None:
    """
    Two crossing bars, each closed on its own, overlap where they cross; the mesh
    reports that overlap as outside and counts its volume twice.
    """
    crossing_bars = Mesh.from_trimesh(
        mesh=trimesh.util.concatenate(
            [
                trimesh.creation.box(extents=[0.3, 0.05, 0.05]),
                trimesh.creation.box(extents=[0.05, 0.3, 0.05]),
            ]
        )
    )
    with pytest.raises(MeshPartsOverlap):
        SphereApproximation(shape=crossing_bars, sphere_count=4)


def test_mesh_of_separate_parts_has_no_part_overlap() -> None:
    """
    Two boxes apart from each other share no volume.
    """
    separate_boxes = Mesh.from_trimesh(
        mesh=trimesh.util.concatenate(
            [
                trimesh.creation.box(extents=[0.1, 0.1, 0.1]),
                trimesh.creation.box(extents=[0.1, 0.1, 0.1]).apply_translation(
                    [0.3, 0.0, 0.0]
                ),
            ]
        )
    )
    approximation = SphereApproximation(shape=separate_boxes, sphere_count=4)
    assert approximation.part_overlap_volume == pytest.approx(0.0, abs=1e-12)


def test_mesh_with_a_cavity_has_no_part_overlap() -> None:
    """
    The inward-facing surface of a cavity bounds no material of its own, so it does not
    overlap the box around it.
    """
    cavity = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    cavity.invert()
    hollow_box = Mesh.from_trimesh(
        mesh=trimesh.util.concatenate(
            [trimesh.creation.box(extents=[0.3, 0.3, 0.3]), cavity]
        )
    )
    approximation = SphereApproximation(shape=hollow_box, sphere_count=4)
    assert approximation.part_overlap_volume == 0.0
