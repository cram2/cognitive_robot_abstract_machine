import numpy as np
import pytest
from krrood.random_events.interval import Bound, SimpleInterval

from krrood.bounds import BoundsInterface
from krrood.utils import get_generic_type_parameters
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import (
    AxisAlignedBox,
    CoordinateBounds,
    PlanarBoundingBox,
    VolumetricBoundingBox,
)
from semantic_digital_twin.world_description.world_entity import Body

# %% boxes in space


@pytest.fixture
def origin() -> HomogeneousTransformationMatrix3Dimensional:
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(
            kinematic_structure_entity=Body(name=PrefixedName(name="map"))
        )
    return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1, y=2, z=3, reference_frame=world.root
    )


@pytest.fixture(params=[PlanarBoundingBox, VolumetricBoundingBox])
def box(request, origin):
    if request.param is PlanarBoundingBox:
        return PlanarBoundingBox(min_x=-1, min_y=-2, max_x=4, max_y=5, origin=origin)
    return VolumetricBoundingBox(
        min_x=-1, min_y=-2, min_z=-3, max_x=4, max_y=5, max_z=6, origin=origin
    )


def test_a_box_in_space_implements_the_bounds_interface(box):
    assert isinstance(box, BoundsInterface)


def test_a_box_has_its_corners_as_points_of_its_own_type(box):
    [point_type] = get_generic_type_parameters(type(box), AxisAlignedBox)
    assert (type(box.lower), type(box.upper)) == (point_type, point_type)


def test_the_corners_of_a_box_are_where_its_intervals_start_and_end(box):
    coordinates = box.to_array_bounds()
    dimensionality = box.dimensionality()
    assert np.array_equal(box.lower.to_np()[:dimensionality], coordinates.lower)
    assert np.array_equal(box.upper.to_np()[:dimensionality], coordinates.upper)


def test_the_corners_of_a_box_are_in_the_frame_of_its_origin(box, origin):
    assert box.lower.reference_frame is origin.reference_frame
    assert box.upper.reference_frame is origin.reference_frame


# %% coordinate bounds


def test_a_box_gives_its_coordinates_as_bounds_that_clip_segments(box):
    assert isinstance(box.to_array_bounds(), CoordinateBounds)


# %% clipping a segment


def test_a_segment_through_the_bounds_is_clipped_to_the_part_inside():
    bounds = CoordinateBounds(lower=np.array([0.0, 0.0]), upper=np.array([1.0, 1.0]))
    start = np.array([-1.0, 0.5])
    direction = np.array([4.0, 0.0])
    assert bounds.clip_segment(
        start=start, direction=direction
    ) == SimpleInterval.from_data(
        lower=0.25, upper=0.5, left=Bound.CLOSED, right=Bound.CLOSED
    )


def test_a_segment_that_misses_the_bounds_is_not_clipped():
    bounds = CoordinateBounds(lower=np.array([0.0, 0.0]), upper=np.array([1.0, 1.0]))
    start = np.array([-1.0, 2.0])
    direction = np.array([4.0, 0.0])
    assert bounds.clip_segment(start=start, direction=direction) is None
