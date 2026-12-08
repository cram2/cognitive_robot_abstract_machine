"""
The collision checks a recording keeps, each pair and each result once, and those of a
saved stretch of it; the tests import nothing of CRAM.
"""

from __future__ import annotations

from cramera_bridge.live.recorded_collision_checks import (
    CollisionCheckClipping,
    RecordedCollisionCheckSets,
)
from cramera_bridge.live.recording import FrameRange
from cramera_protocol.bundle.collision_checks import (
    NO_COLLISION_CHECKS,
    CollisionCheck,
    CollisionPair,
    CollisionProximity,
)
from cramera_protocol.geometry import Vector3
from cramera_protocol.live_messages import CollisionChecks

ARM = "robot/arm"
"""
The body every test pair checks.
"""

# %% helpers


def pair(name: str) -> CollisionPair:
    """
    :param name: An obstacle's name.
    :return: The pair of the arm and the obstacle.
    """
    return CollisionPair(
        bodies=[ARM, name],
        names=[ARM, name],
        violated_distance=0.02,
        buffer_zone_distance=0.1,
    )


def check(position: int, distance: float) -> CollisionCheck:
    """
    :param position: The position of the checked pair.
    :param distance: The distance of the pair.
    :return: A check of the pair.
    """
    return CollisionCheck(
        pair=position,
        distance=distance,
        points=[Vector3(0, 0, 0), Vector3(distance, 0, 0)],
        proximity=CollisionProximity.CLEAR,
    )


def result(version: int, *checked: CollisionCheck) -> CollisionChecks:
    """
    :param version: The result's version.
    :param checked: Its checks, of the pairs of :func:`two_pairs`.
    :return: A live result.
    """
    return CollisionChecks(version=version, pairs=two_pairs(), checks=list(checked))


def two_pairs():
    """
    :return: The arm checked against a near and a far obstacle.
    """
    return [pair("room/near"), pair("room/far")]


# %% collection


def test_each_result_and_each_pair_is_recorded_once():
    first = CollisionChecks(
        version=1,
        pairs=[pair("room/near"), pair("room/close")],
        checks=[check(0, 0.01), check(1, 0.05)],
    )
    second = CollisionChecks(
        version=2, pairs=[pair("room/close")], checks=[check(0, 0.06)]
    )
    document = RecordedCollisionCheckSets.of_frames(
        [None, first, first, second]
    ).document()
    assert document.frames == [NO_COLLISION_CHECKS, 0, 0, 1]
    assert document.pairs == [pair("room/near"), pair("room/close")]
    assert [check.pair for check in document.sets[1]] == [1]


def test_a_result_equal_to_an_earlier_one_is_recorded_once():
    first = result(1, check(0, 0.1))
    again = result(2, check(0, 0.1))
    moved = result(3, check(0, 0.2))
    document = RecordedCollisionCheckSets.of_frames([first, again, moved]).document()
    assert document.frames == [0, 0, 1]


def test_frames_before_the_first_check_record_nothing():
    recorded = RecordedCollisionCheckSets.of_frames([None, None])
    assert recorded.is_empty()
    assert recorded.document().frames == [NO_COLLISION_CHECKS, NO_COLLISION_CHECKS]


def test_a_pair_with_another_rule_is_another_pair():
    loosened = pair("room/near")
    loosened.violated_distance = 0.0
    document = RecordedCollisionCheckSets.of_frames(
        [
            CollisionChecks(
                version=1, pairs=[pair("room/near")], checks=[check(0, 0.01)]
            ),
            CollisionChecks(version=2, pairs=[loosened], checks=[check(0, 0.01)]),
        ]
    ).document()
    assert document.pairs == [pair("room/near"), loosened]
    assert document.frames == [0, 1]


# %% saved stretches


def test_a_saved_stretch_keeps_the_results_and_pairs_its_frames_show():
    recorded = RecordedCollisionCheckSets.of_frames(
        [None, result(1, check(0, 0.01)), result(2, check(1, 0.5))]
    ).document()
    clipped = CollisionCheckClipping(FrameRange(2, 2)).clip(recorded)
    assert clipped.frames == [0]
    assert clipped.pairs == [pair("room/far")]
    assert [(check.pair, check.distance) for check in clipped.sets[0]] == [(0, 0.5)]


def test_a_saved_stretch_before_the_first_check_keeps_none():
    recorded = RecordedCollisionCheckSets.of_frames(
        [None, result(1, check(0, 0.01))]
    ).document()
    clipped = CollisionCheckClipping(FrameRange(0, 0)).clip(recorded)
    assert (clipped.frames, clipped.sets, clipped.pairs) == (
        [NO_COLLISION_CHECKS],
        [],
        [],
    )
