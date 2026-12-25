"""
The geometry and stiffness of cables described by their centreline.
"""

from __future__ import annotations

import math

import numpy
import pytest
from krrood_spatial_math.spatial_types import Point3Dimensional
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.deformable_cable import (
    CircularCrossSection,
    DeformableCable,
    Polyline,
    RodMaterial,
    RodStiffness,
)
from semantic_digital_twin.semantic_annotations.exceptions import (
    ArcLengthOutsideCableError,
    TooFewCableSegmentsError,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

# %% fixtures


@pytest.fixture
def empty_world() -> World:
    """
    A world of nothing but its root.
    """
    world = World()
    with world.modify_world():
        world.add_body(body=Body(name=PrefixedName(name="root")))
    return world


@pytest.fixture
def l_shaped_cable(empty_world) -> DeformableCable:
    """
    A cable running 0.3 m down and then 0.2 m along x, in ten segments.
    """
    return DeformableCable.along_polyline(
        world=empty_world,
        name=PrefixedName(name="cable"),
        polyline=[
            Point3Dimensional(0, 0, 0.3),
            Point3Dimensional(0, 0, 0),
            Point3Dimensional(0.2, 0, 0),
        ],
        number_of_segments=10,
        radius=0.0025,
    )


# %% polyline


def test_a_polyline_is_as_long_as_its_segments():
    """
    The length of a polyline is the sum of its segments' lengths.
    """
    polyline = Polyline(
        corners=numpy.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [3.0, 4.0, 2.0]])
    )

    assert polyline.length == pytest.approx(7.0)


def test_a_resampled_polyline_spaces_its_corners_evenly():
    """
    Resampling a polyline into segments puts its corners at equal distances along it.
    """
    polyline = Polyline(
        corners=numpy.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [2.0, 0.0, 1.0]])
    )

    resampled = polyline.resampled(number_of_segments=6)

    segment_lengths = numpy.diff(resampled.arc_lengths)
    numpy.testing.assert_allclose(segment_lengths, polyline.length / 6)


# %% cable geometry


def test_a_cable_along_a_polyline_starts_and_ends_at_its_ends(l_shaped_cable):
    """
    The first and last node of a cable laid along a polyline are the polyline's ends.
    """
    corners = l_shaped_cable.centreline.corners
    numpy.testing.assert_allclose(corners[0], [0, 0, 0.3], atol=1e-12)
    numpy.testing.assert_allclose(corners[-1], [0.2, 0, 0], atol=1e-12)


def test_a_cable_along_a_polyline_has_one_node_more_than_segments(l_shaped_cable):
    """
    A cable of ten segments has eleven nodes.
    """
    assert len(l_shaped_cable.node_bodies) == 11


def test_each_node_body_points_along_the_segment_after_it(l_shaped_cable):
    """
    The z axis of every node body but the last points along the segment after its node,
    and that of the last along the segment before it.
    """
    world = l_shaped_cable._world
    corners = l_shaped_cable.centreline.corners
    segments = numpy.diff(corners, axis=0)
    directions = segments / numpy.linalg.norm(segments, axis=1, keepdims=True)
    expected = numpy.vstack([directions, directions[-1:]])

    z_axes = numpy.array(
        [
            world.compute_forward_kinematics_np(root=world.root, tip=body)[:3, 2]
            for body in l_shaped_cable.node_bodies
        ]
    )

    numpy.testing.assert_allclose(z_axes, expected, atol=1e-12)


def test_moving_the_nodes_moves_the_node_bodies_in_the_world(l_shaped_cable):
    """
    Moving a cable's nodes puts its node bodies there in the world's state.
    """
    moved = l_shaped_cable.centreline.corners + [0.1, -0.2, 0.05]

    l_shaped_cable.move_nodes_to(positions=moved)

    numpy.testing.assert_allclose(l_shaped_cable.centreline.corners, moved, atol=1e-12)


def test_a_cable_along_a_polyline_is_as_long_as_the_polyline(l_shaped_cable):
    """
    Laying a cable along a polyline keeps the polyline's length, as long as the
    resampled nodes still pass through its corners.
    """
    assert l_shaped_cable.length == pytest.approx(0.5)


def test_a_point_along_a_cable_lies_that_far_along_its_centreline(l_shaped_cable):
    """
    The point 0.4 m along the L-shaped cable lies 0.1 m along its second leg.
    """
    point = l_shaped_cable.point_at_arc_length(arc_length=0.4)

    numpy.testing.assert_allclose(point.to_np()[:3], [0.1, 0, 0], atol=1e-12)


def test_no_point_lies_beyond_the_end_of_a_cable(l_shaped_cable):
    """
    Asking for a point further along a cable than it is long is an error.
    """
    with pytest.raises(ArcLengthOutsideCableError):
        l_shaped_cable.point_at_arc_length(arc_length=0.6)


def test_a_cable_needs_at_least_one_segment(empty_world):
    """
    A cable cannot be laid along a polyline in zero segments.
    """
    with pytest.raises(TooFewCableSegmentsError):
        DeformableCable.along_polyline(
            world=empty_world,
            name=PrefixedName(name="cable"),
            polyline=[Point3Dimensional(0, 0, 0), Point3Dimensional(1, 0, 0)],
            number_of_segments=0,
            radius=0.0025,
        )


# %% stiffness


def test_a_solid_rod_bends_with_its_young_modulus_times_its_second_moment_of_area():
    """
    A solid rod resists bending with Young's modulus times the second moment of area of
    a circle.
    """
    material = RodMaterial()
    radius = 0.0025

    stiffness = RodStiffness.from_solid_rod(
        material=material, cross_section=CircularCrossSection(radius=radius)
    )

    assert stiffness.bending == pytest.approx(
        material.young_modulus * math.pi * radius**4 / 4
    )


def test_a_solid_rod_twists_with_twice_its_second_moment_of_area():
    """
    A solid rod resists twisting with its shear modulus times the polar moment of a
    circle, twice its second moment of area.
    """
    cross_section = CircularCrossSection(radius=0.002)

    stiffness = RodStiffness.from_solid_rod(
        material=RodMaterial(young_modulus=2.6e6, poisson_ratio=0.3),
        cross_section=cross_section,
    )

    assert stiffness.torsional == pytest.approx(
        1.0e6 * 2 * cross_section.second_moment_of_area
    )


def test_a_cable_without_a_stiffness_is_as_stiff_as_a_solid_rod(l_shaped_cable):
    """
    A cable laid without a stiffness of its own is as stiff as a solid rod of its
    material and cross section.
    """
    assert l_shaped_cable.stiffness == RodStiffness.from_solid_rod(
        material=l_shaped_cable.material, cross_section=l_shaped_cable.cross_section
    )


def test_a_cable_keeps_the_stiffness_it_was_laid_with(empty_world):
    """
    A cable laid with a stiffness of its own keeps it, whatever its material.
    """
    stiffness = RodStiffness(axial=500.0, bending=1.0e-5, torsional=2.0e-5)

    cable = DeformableCable.along_polyline(
        world=empty_world,
        name=PrefixedName(name="cable"),
        polyline=[Point3Dimensional(0, 0, 0), Point3Dimensional(1, 0, 0)],
        number_of_segments=2,
        radius=0.0025,
        stiffness=stiffness,
    )

    assert cable.stiffness is stiffness


# %% the cable in a world


def test_two_cables_of_different_names_are_both_part_of_a_world(empty_world):
    """
    A world holds two cables of different names side by side.
    """
    for name in ("first", "second"):
        DeformableCable.along_polyline(
            world=empty_world,
            name=PrefixedName(name=name),
            polyline=[Point3Dimensional(0, 0, 0), Point3Dimensional(1, 0, 0)],
            number_of_segments=2,
            radius=0.0025,
        )

    assert (
        len(
            empty_world.get_semantic_annotations_by_type(
                semantic_annotation_type=DeformableCable
            )
        )
        == 2
    )
