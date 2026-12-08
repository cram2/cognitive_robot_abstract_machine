"""
What the laboratory's robot demos share in observing a run.
"""

from __future__ import annotations

import pytest

from cramera_bridge.laboratory.handling import smallest_collision_distance

from ..dataset.worlds import BOX_SIZE, OBSTACLE_PLACES, CollidingBoxes

NEAREST_GAP = OBSTACLE_PLACES["near"][0] - BOX_SIZE
"""
The gap between the arm and the nearest obstacle of :class:`CollidingBoxes`, in metres.
"""


@pytest.fixture
def boxes() -> CollidingBoxes:
    """
    :return: An arm among obstacles whose collisions are not avoided yet.
    """
    return CollidingBoxes.build()


def test_no_collision_matrix_leaves_the_smallest_collision_distance_as_it_was(boxes):
    assert not hasattr(boxes.world.collision_manager, "collision_matrix")
    assert smallest_collision_distance(boxes.world, None) is None
    assert smallest_collision_distance(boxes.world, 0.5) == 0.5


def test_the_smallest_collision_distance_keeps_the_smallest_of_every_check(boxes):
    boxes.avoid_collisions()
    assert smallest_collision_distance(boxes.world, None) == pytest.approx(NEAREST_GAP)
    assert smallest_collision_distance(boxes.world, 0.5) == pytest.approx(NEAREST_GAP)
    assert smallest_collision_distance(boxes.world, -0.01) == -0.01
