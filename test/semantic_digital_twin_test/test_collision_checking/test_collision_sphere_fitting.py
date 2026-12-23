"""
Fitting spheres to the collision shapes of a body, and choosing between several fits.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import trimesh

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.collision_checking.collision_sphere_fitting import (
    BodySphereFitter,
    BodySphereHistory,
    SphereEditor,
    SphereFit,
    SphereFitAccuracy,
    SphereFitOptions,
    SphereFitTarget,
)
from semantic_digital_twin.collision_checking.exceptions import (
    InvalidSphereFitGoal,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.spatial_computations.sphere_approximation import (
    SphereApproximationFocus,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import (
    Box,
    Mesh,
    Scale,
    Shape,
    Sphere,
)
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% bodies to fit spheres to


def body_with_shapes(shapes: list[Shape]) -> Body:
    """
    :return: A body whose collision shapes are the given ones.
    """
    return Body(
        name=PrefixedName(name="body"), collision=ShapeCollection(shapes=shapes)
    )


def box_at(*, x: float, size: float) -> Box:
    """
    :return: A cube with edges of the given size, moved along the x-axis.
    """
    return Box(
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=x),
        scale=Scale(x=size, y=size, z=size),
    )


@pytest.fixture()
def cube_body() -> Body:
    """
    :return: A body shaped like a cube with edges of 2 m around its origin.
    """
    return body_with_shapes([box_at(x=0, size=2)])


@pytest.fixture()
def unreachable_goal() -> SphereFitAccuracy:
    """
    :return: An accuracy no fit of a cube has.
    """
    return SphereFitAccuracy(uncovered_depth=1e-9, protrusion=1e-9)


def unit_sphere(*, radius: float = 1.0) -> Sphere:
    """
    :return: A sphere around the origin.
    """
    return Sphere(radius=radius)


# %% the shape spheres are fitted to


def test_overlapping_shapes_are_fitted_as_one_volume():
    body = body_with_shapes([box_at(x=0, size=1), box_at(x=0.5, size=1)])

    assert BodySphereFitter(body=body).collision_mesh.volume == pytest.approx(1.5)


def test_an_open_mesh_is_fitted_by_its_convex_hull():
    cube = trimesh.creation.box((1, 1, 1))
    open_cube = trimesh.Trimesh(vertices=cube.vertices, faces=cube.faces[2:])
    fitter = BodySphereFitter(
        body=body_with_shapes([Mesh.from_trimesh(mesh=open_cube)])
    )

    assert fitter.has_open_shape
    assert fitter.collision_mesh.volume == pytest.approx(cube.volume)


def test_a_closed_shape_is_not_open(cube_body: Body):
    assert not BodySphereFitter(body=cube_body).has_open_shape


def test_a_flat_shape_cannot_be_fitted():
    flat = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        faces=[[0, 1, 2], [0, 2, 3]],
    )
    fitter = BodySphereFitter(body=body_with_shapes([Mesh.from_trimesh(mesh=flat)]))

    assert not fitter.can_fit_spheres


def mesh_of_two_parts(
    part: trimesh.Trimesh, angle: float, offset: tuple[float, float, float]
) -> Mesh:
    """
    :param part: A closed part around the origin.
    :param angle: How far the second part is turned, in radians.
    :param offset: Where the second part is moved to.
    :return: One mesh of the part and a second one like it.
    """
    second_part = part.copy()
    second_part.apply_transform(
        trimesh.transformations.rotation_matrix(angle, (1, 1, 0))
    )
    second_part.apply_translation(offset)
    return Mesh.from_trimesh(mesh=trimesh.util.concatenate([part, second_part]))


@pytest.mark.parametrize(
    "angle, offset",
    [
        pytest.param(0, (0.05, 0, 0), id="aligned"),
        pytest.param(0.5, (0.05, 0, 0), id="sharing_an_edge_point"),
    ],
)
def test_overlapping_parts_of_one_mesh_are_fitted_as_their_union(
    angle: float, offset: tuple[float, float, float]
) -> None:
    """
    Parts of one mesh that overlap count the overlap once, and the result can be fitted.
    """
    part = trimesh.creation.box((0.1, 0.1, 0.1))
    shape = mesh_of_two_parts(part=part, angle=angle, offset=offset)
    fitter = BodySphereFitter(body=body_with_shapes([shape]))
    overlap = trimesh.boolean.intersection(shape.mesh.split())

    fit = fitter.fit_spheres(
        options=SphereFitOptions(fewest_spheres=2, most_spheres=2, attempts=1),
        first_seed=0,
    )

    assert len(fit.spheres) == 2
    assert not fitter.has_open_union
    assert fitter.collision_mesh.volume == pytest.approx(
        2 * part.volume - overlap.volume
    )


def test_shapes_whose_union_is_open_are_fitted_by_its_convex_hull() -> None:
    """
    The union of two boxes that only share an edge is not a closed surface at that edge,
    so it can only be fitted by its convex hull.
    """
    size = 0.1
    diagonal_box = Box(
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=size, y=size),
        scale=Scale(x=size, y=size, z=size),
    )
    fitter = BodySphereFitter(
        body=body_with_shapes([box_at(x=0, size=size), diagonal_box])
    )

    fit = fitter.fit_spheres(
        options=SphereFitOptions(fewest_spheres=2, most_spheres=2, attempts=1),
        first_seed=0,
    )

    assert len(fit.spheres) == 2
    assert fitter.has_open_union
    assert fitter.collision_mesh.volume == pytest.approx(3 * size**3)


def test_a_cavity_is_kept_if_no_parts_overlap() -> None:
    """
    A cavity faces inward and overlaps nothing, so the mesh is fitted as it is.
    """
    box = trimesh.creation.box((0.3, 0.3, 0.3))
    cavity = trimesh.creation.box((0.1, 0.1, 0.1))
    inverted_cavity = cavity.copy()
    inverted_cavity.invert()
    hollow_box = Mesh.from_trimesh(
        mesh=trimesh.util.concatenate([box, inverted_cavity])
    )

    collision_mesh = BodySphereFitter(
        body=body_with_shapes([hollow_box])
    ).collision_mesh

    assert collision_mesh.volume == pytest.approx(box.volume - cavity.volume)


def test_the_convex_hull_fills_the_gap_between_two_shapes():
    fitter = BodySphereFitter(
        body=body_with_shapes([box_at(x=0, size=1), box_at(x=2, size=1)])
    )

    assert {
        target: pytest.approx(fitter.target_mesh(target=target).volume)
        for target in SphereFitTarget
    } == {SphereFitTarget.COLLISION_MESH: 2, SphereFitTarget.CONVEX_HULL: 3}


# %% how well spheres fit


def test_corners_outside_the_sphere_are_uncovered(cube_body: Body):
    accuracy = BodySphereFitter(body=cube_body).measure_accuracy(
        spheres=[unit_sphere()]
    )

    assert accuracy.uncovered_depth == pytest.approx(math.sqrt(3) - 1)
    assert accuracy.protrusion == pytest.approx(0, abs=1e-6)


def test_a_sphere_around_the_body_sticks_out(cube_body: Body):
    accuracy = BodySphereFitter(body=cube_body).measure_accuracy(
        spheres=[unit_sphere(radius=math.sqrt(3))]
    )

    assert accuracy.uncovered_depth == pytest.approx(0, abs=1e-6)
    assert accuracy.protrusion == pytest.approx(math.sqrt(3) - 1, rel=0.01)


@pytest.mark.parametrize(
    "accuracy, expected_ratio",
    [
        (SphereFitAccuracy(uncovered_depth=0.01, protrusion=0.08), 2),
        (SphereFitAccuracy(uncovered_depth=0.03, protrusion=0.08), 3),
    ],
)
def test_the_distance_that_misses_its_goal_most_counts(
    accuracy: SphereFitAccuracy, expected_ratio: float
):
    goal = SphereFitAccuracy(uncovered_depth=0.01, protrusion=0.04)

    assert accuracy.largest_goal_ratio(goal=goal) == pytest.approx(expected_ratio)


@pytest.mark.parametrize("uncovered_depth, protrusion", [(0, 0.04), (0.015, 0)])
def test_a_goal_that_no_distance_can_be_compared_with_is_rejected(
    uncovered_depth: float, protrusion: float
):
    with pytest.raises(InvalidSphereFitGoal):
        SphereFitOptions(
            goal=SphereFitAccuracy(
                uncovered_depth=uncovered_depth, protrusion=protrusion
            )
        )


# %% fitting


def test_spheres_are_fitted_in_the_frame_of_the_body():
    body = body_with_shapes([box_at(x=5, size=1)])

    fit = BodySphereFitter(body=body).fit_spheres(
        options=SphereFitOptions(fewest_spheres=1, most_spheres=1), first_seed=0
    )

    (sphere,) = fit.spheres
    assert sphere.origin.reference_frame is body
    assert sphere.origin.to_np()[:3, 3] == pytest.approx((5, 0, 0), abs=0.1)


def test_fitting_stops_at_the_fewest_spheres_that_reach_the_goal(cube_body: Body):
    options = SphereFitOptions(
        most_spheres=3, goal=SphereFitAccuracy(uncovered_depth=10, protrusion=10)
    )

    fit = BodySphereFitter(body=cube_body).fit_spheres(options=options, first_seed=0)

    assert len(fit.spheres) == options.fewest_spheres


def test_the_number_of_spheres_can_be_fixed(
    cube_body: Body, unreachable_goal: SphereFitAccuracy
):
    options = SphereFitOptions(
        fewest_spheres=3,
        most_spheres=3,
        goal=unreachable_goal,
        attempts=2,
        focus=SphereApproximationFocus.VOLUME,
    )

    fit = BodySphereFitter(body=cube_body).fit_spheres(options=options, first_seed=0)

    assert (len(fit.spheres), fit.options) == (options.most_spheres, options)


def test_more_attempts_never_give_a_worse_fit(cube_body: Body):
    fitter = BodySphereFitter(body=cube_body)
    options = SphereFitOptions(
        fewest_spheres=3,
        most_spheres=3,
        attempts=3,
        focus=SphereApproximationFocus.VOLUME,
    )
    single_ratios = [
        fitter.fit_spheres(
            options=replace(options, attempts=1), first_seed=seed
        ).accuracy.largest_goal_ratio(goal=options.goal)
        for seed in range(options.attempts)
    ]

    best_fit = fitter.fit_spheres(options=options, first_seed=0)

    assert best_fit.accuracy.largest_goal_ratio(goal=options.goal) == min(single_ratios)


@pytest.fixture()
def goals_by_allowed_protrusion() -> dict[float, SphereFitAccuracy]:
    """
    :return: Goals for a cube that differ only in how far spheres may stick out.
    """
    return {
        protrusion: SphereFitAccuracy(uncovered_depth=0.2, protrusion=protrusion)
        for protrusion in (0.05, 10)
    }


def fit_three_spheres(
    *,
    body: Body,
    goal: SphereFitAccuracy,
    focus: SphereApproximationFocus | None,
) -> SphereFit:
    """
    :return: Three spheres fitted from one random start for each choice of loss weights.
    """
    return BodySphereFitter(body=body).fit_spheres(
        options=SphereFitOptions(
            fewest_spheres=3, most_spheres=3, attempts=1, goal=goal, focus=focus
        ),
        first_seed=0,
    )


def test_spheres_stick_out_less_if_the_goal_allows_less(
    cube_body: Body, goals_by_allowed_protrusion: dict[float, SphereFitAccuracy]
):
    strict_fit, lenient_fit = (
        fit_three_spheres(body=cube_body, goal=goal, focus=None)
        for goal in goals_by_allowed_protrusion.values()
    )

    assert strict_fit.accuracy.protrusion < lenient_fit.accuracy.protrusion
    assert strict_fit.surface_share > lenient_fit.surface_share


def test_the_goal_does_not_change_the_spheres_of_a_chosen_focus(
    cube_body: Body, goals_by_allowed_protrusion: dict[float, SphereFitAccuracy]
):
    strict_fit, lenient_fit = (
        fit_three_spheres(
            body=cube_body, goal=goal, focus=SphereApproximationFocus.VOLUME
        )
        for goal in goals_by_allowed_protrusion.values()
    )

    assert strict_fit.spheres == lenient_fit.spheres
    assert strict_fit.surface_share is None


def test_spheres_that_stick_out_little_enough_are_not_fitted_to_the_surface(
    cube_body: Body,
):
    """
    More weight on the surface would only leave more uncovered.
    """
    fit = fit_three_spheres(
        body=cube_body,
        goal=SphereFitAccuracy(uncovered_depth=1e-9, protrusion=10),
        focus=None,
    )

    assert fit.surface_share == 0


@pytest.mark.parametrize(
    "minimum_radius, maximum_radius", [(0.0, 0.5), (2.0, math.inf)]
)
def test_fitted_spheres_stay_within_the_radius_limits(
    cube_body: Body, minimum_radius: float, maximum_radius: float
):
    options = SphereFitOptions(
        fewest_spheres=2,
        most_spheres=2,
        attempts=1,
        minimum_radius=minimum_radius,
        maximum_radius=maximum_radius,
    )

    fit = BodySphereFitter(body=cube_body).fit_spheres(options=options, first_seed=0)

    assert all(
        options.minimum_radius <= sphere.radius <= options.maximum_radius
        for sphere in fit.spheres
    )


def test_every_attempt_reports_progress_by_its_number_of_spheres(
    cube_body: Body, unreachable_goal: SphereFitAccuracy
):
    options = SphereFitOptions(
        fewest_spheres=1,
        most_spheres=2,
        goal=unreachable_goal,
        attempts=2,
        focus=SphereApproximationFocus.VOLUME,
    )
    reported_progress = []

    BodySphereFitter(body=cube_body).fit_spheres(
        options=options, first_seed=0, progress_callback=reported_progress.append
    )

    assert reported_progress == pytest.approx([1 / 6, 2 / 6, 4 / 6, 1])


def test_progress_skips_the_loss_weights_that_are_not_tried(cube_body: Body):
    """
    Only the first of two choices of loss weights is tried for each number of spheres.
    """
    options = SphereFitOptions(
        fewest_spheres=1,
        most_spheres=2,
        goal=SphereFitAccuracy(uncovered_depth=1e-9, protrusion=10),
        attempts=1,
    )
    reported_progress = []

    BodySphereFitter(body=cube_body, surface_shares=(0.0, 1.0)).fit_spheres(
        options=options, first_seed=0, progress_callback=reported_progress.append
    )

    assert reported_progress == pytest.approx([1 / 6, 4 / 6])


# %% choosing between fits


def test_a_new_history_keeps_the_exact_shape(cube_body: Body):
    history = BodySphereHistory(fitter=BodySphereFitter(body=cube_body))

    assert history.selected_fit is None


def test_resampling_tries_seeds_that_were_not_tried_before(cube_body: Body):
    history = BodySphereHistory(fitter=BodySphereFitter(body=cube_body))
    options = SphereFitOptions(fewest_spheres=3, most_spheres=3, attempts=1)

    first_fit, second_fit = (history.compute_fit(options=options) for _ in range(2))

    assert first_fit.spheres != second_fit.spheres


def test_earlier_and_later_fits_can_be_selected_again(cube_body: Body):
    history = BodySphereHistory(fitter=BodySphereFitter(body=cube_body))
    fit = history.fitter.create_fit(spheres=[unit_sphere()])
    history.add_fit(fit=fit)
    history.add_fit(fit=None)

    selected_fits = [history.selected_fit]
    for select in (
        history.select_previous,
        history.select_previous,
        history.select_previous,
        history.select_next,
        history.select_next,
        history.select_next,
    ):
        select()
        selected_fits.append(history.selected_fit)

    assert selected_fits == [None, fit, None, None, fit, None, None]


# %% editing the spheres of several bodies


@pytest.fixture()
def single_sphere_options() -> SphereFitOptions:
    """
    :return: Options that fit one sphere from one random start.
    """
    return SphereFitOptions(
        fewest_spheres=1,
        most_spheres=1,
        attempts=1,
        focus=SphereApproximationFocus.VOLUME,
    )


@pytest.fixture()
def left_right_and_base() -> list[Body]:
    """
    :return: Two bodies of the same shape, and one of another.
    """
    return [
        Body(
            name=PrefixedName(name=name),
            collision=ShapeCollection(shapes=[box_at(x=0, size=s)]),
        )
        for name, s in (("left", 1), ("right", 1), ("base", 2))
    ]


def test_bodies_of_the_same_shape_are_grouped(left_right_and_base: list[Body]):
    left, right, base = left_right_and_base
    editor = SphereEditor.from_bodies(bodies=left_right_and_base)

    assert editor.group_by_shape(bodies=[right, base]) == [[left, right], [base]]


def test_a_group_shares_the_fit_of_one_body(
    left_right_and_base: list[Body], single_sphere_options: SphereFitOptions
):
    left, right, base = left_right_and_base
    editor = SphereEditor.from_bodies(bodies=left_right_and_base)

    editor.fit_group(bodies=[left, right], options=single_sphere_options)

    left_fit, right_fit, base_fit = (
        editor.histories[body].selected_fit for body in left_right_and_base
    )
    assert left_fit.options == single_sphere_options
    assert left_fit is right_fit
    assert base_fit is None


def test_fitting_a_group_reports_progress(
    left_right_and_base: list[Body], single_sphere_options: SphereFitOptions
):
    editor = SphereEditor.from_bodies(bodies=left_right_and_base)
    reported_progress = []

    editor.fit_group(
        bodies=left_right_and_base[:2],
        options=single_sphere_options,
        progress_callback=reported_progress.append,
    )

    assert reported_progress == [1]


def test_the_selected_spheres_are_those_of_the_given_bodies(
    left_right_and_base: list[Body],
):
    left, right, base = left_right_and_base
    editor = SphereEditor.from_bodies(bodies=left_right_and_base)
    for body in (left, right):
        editor.add_spheres(body=body, spheres=[unit_sphere()])

    assert editor.selected_spheres(bodies=[left, base]) == {left: [unit_sphere()]}


def test_bodies_with_the_same_fit_are_checked_by_spheres_of_their_own(
    left_right_and_base: list[Body], single_sphere_options: SphereFitOptions
):
    """
    A body without selected spheres loses those it had.
    """
    left, right, base = left_right_and_base
    world = World()
    with world.modify_world():
        world.add_body(body=base)
        for body in (left, right):
            world.add_connection(connection=FixedConnection(parent=base, child=body))
        base.update_collision_spheres(
            collision_spheres=ShapeCollection(shapes=[unit_sphere()])
        )
    editor = SphereEditor.from_bodies(bodies=left_right_and_base)
    editor.fit_group(bodies=[left, right], options=single_sphere_options)

    editor.update_collision_spheres(world=world)

    fitted_spheres = editor.histories[left].selected_fit.spheres
    assert [body.collision_spheres.shapes for body in left_right_and_base] == [
        fitted_spheres,
        fitted_spheres,
        [],
    ]
    assert [
        body.collision_spheres[0].origin.reference_frame for body in (left, right)
    ] == [left, right]
