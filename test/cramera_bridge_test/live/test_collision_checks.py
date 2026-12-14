"""
Collision checks classified against the rules of their pairs, published with the state
and recorded with every frame.
"""

from __future__ import annotations

import dataclasses
import json

import pytest
from typing_extensions import Dict, Iterator

from cramera.http.messages import HttpMethod
from cramera_bridge.documents import DocumentFile
from cramera_bridge.live.collision_checks import CollisionCheckBoard
from cramera_bridge.live.marker_topics import (
    CollisionMarkerNamespace,
    DefaultMarkerTopic,
)
from cramera_bridge.live.publisher import LivePublisher
from cramera_bridge.live.server import LiveServer
from cramera_bridge.questions.live import BodyHighlightKeys
from cramera_bridge.questions.workspace_classes import WorkspaceClassIndex
from cramera_protocol.bundle.collision_checks import (
    NO_COLLISION_CHECKS,
    CollisionCheck,
    CollisionProximity,
    RecordedCollisionChecks,
)
from cramera_protocol.bundle.files import BundleFile
from cramera_protocol.bundle.index import ReservedSceneName
from cramera_protocol.bundle.scene import SceneDescription
from cramera_protocol.live import Capability, LiveRoute
from cramera_protocol.live_messages import CollisionChecks, RecordingSaveRequest
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidExternalCollisions,
)

from ..dataset.worlds import (
    BUFFER_ZONE_DISTANCE,
    LIFT_HEIGHT,
    VIOLATED_DISTANCE,
    CollidingBoxes,
)
from .conftest import live_request

ARM = "robot/arm"
"""
The name, and key, of the robot's arm.
"""

# %% fixtures and helpers


@pytest.fixture
def boxes() -> CollidingBoxes:
    """
    :return: The boxes, the arm kept away from the obstacles.
    """
    boxes = CollidingBoxes.build()
    boxes.avoid_collisions()
    return boxes


@pytest.fixture
def board(boxes) -> Iterator[CollisionCheckBoard]:
    """
    :return: A board watching the boxes' collision checks.
    """
    board = CollisionCheckBoard()
    board.watch(boxes.world)
    yield board
    board.stop()


@pytest.fixture
def box_publisher(boxes, locations) -> Iterator[LivePublisher]:
    """
    :return: A publisher attached to the boxes, taking a snapshot of every change.
    """
    publisher = LivePublisher(
        locations=locations, class_index=WorkspaceClassIndex(), snapshot_interval=0.0
    )
    publisher.attach(boxes.world)
    yield publisher
    publisher.collision_checks.stop()


def names(body) -> str:
    """
    :param body: A body.
    :return: Its full name, as the key the tests give it.
    """
    return str(body.name)


def by_obstacle(document: CollisionChecks) -> Dict[str, CollisionCheck]:
    """
    :param document: Published checks of the boxes.
    :return: Each check by the short name of the obstacle it is about.
    """
    checks = {}
    for check in document.checks:
        pair = document.pairs[check.pair]
        (obstacle,) = [name for name in pair.names if name != ARM]
        checks[obstacle.split("/")[-1]] = check
    return checks


def recorded(locations) -> RecordedCollisionChecks:
    """
    :return: The collision checks of the ``__recording__`` bundle.
    """
    bundle = locations.local_scenes / ReservedSceneName.RECORDING
    return DocumentFile(bundle / BundleFile.COLLISION_CHECKS).read(
        RecordedCollisionChecks
    )


def record_two_results(boxes, publisher) -> None:
    """
    Record a frame before any check, two frames of the first result and one of a second,
    empty result once the arm was lifted clear of every obstacle.
    """
    boxes.check()
    publisher.observe_state_change()
    boxes.lift.position = LIFT_HEIGHT
    boxes.check()


# %% classification


def test_each_contact_is_classified_against_the_rule_of_its_pair(boxes, board):
    boxes.check()
    checks = by_obstacle(board.refresh(names))
    assert {name: check.proximity for name, check in checks.items()} == {
        "near": CollisionProximity.VIOLATED,
        "close": CollisionProximity.BUFFER_ZONE,
        "clear": CollisionProximity.CLEAR,
    }
    assert checks["near"].distance == pytest.approx(0.01, abs=1e-3)


def test_a_pair_names_both_bodies_and_its_rule(boxes, board):
    boxes.check()
    document = board.refresh(names)
    near = document.pairs[by_obstacle(document)["near"].pair]
    assert sorted(near.names) == [ARM, "room/near"]
    assert near.bodies == near.names
    assert near.violated_distance == VIOLATED_DISTANCE
    assert near.buffer_zone_distance == BUFFER_ZONE_DISTANCE
    assert len(document.pairs) == len(document.checks) == 3


def test_a_check_joins_the_closest_points_in_the_order_of_its_bodies(boxes, board):
    boxes.check()
    document = board.refresh(names)
    near = by_obstacle(document)["near"]
    points = dict(zip(document.pairs[near.pair].names, near.points))
    assert points[ARM].x == pytest.approx(0.1, abs=1e-3)
    assert points["room/near"].x == pytest.approx(0.11, abs=1e-3)


def test_a_rule_put_in_force_classifies_the_next_check(boxes, board):
    boxes.check()
    boxes.world.collision_manager.put_temporary_rules_in_force(
        rules=[
            AvoidExternalCollisions(
                robot=boxes.robot,
                buffer_zone_distance=BUFFER_ZONE_DISTANCE,
                violated_distance=0.0,
            )
        ]
    )
    boxes.check()
    document = board.refresh(names)
    near = by_obstacle(document)["near"]
    assert near.proximity is CollisionProximity.BUFFER_ZONE
    assert document.pairs[near.pair].violated_distance == 0.0


# %% publishing


def test_nothing_is_published_before_collisions_were_checked(board):
    document = board.refresh(names)
    assert (document.version, document.checks) == (0, [])
    assert document.marker_namespaces == [
        CollisionMarkerNamespace.LINES,
        CollisionMarkerNamespace.LABELS,
    ]


def test_a_new_version_is_published_only_after_a_new_check(boxes, board):
    boxes.check()
    first = board.refresh(names)
    assert board.refresh(names) is first
    boxes.check()
    assert board.refresh(names).version == first.version + 1


def test_the_results_of_a_run_share_their_pairs(boxes, board):
    boxes.check()
    first = board.refresh(names)
    boxes.check()
    second = board.refresh(names)
    assert {id(pair) for pair in first.pairs} == {id(pair) for pair in second.pairs}


def test_a_check_without_contacts_clears_the_published_checks(boxes, board):
    boxes.check()
    board.refresh(names)
    boxes.lift.position = LIFT_HEIGHT
    boxes.check()
    assert board.refresh(names).checks == []


def test_the_throttle_keeps_every_nth_result(boxes):
    board = CollisionCheckBoard(throttle=2)
    board.watch(boxes.world)
    boxes.check()
    assert board.refresh(names).version == 0
    boxes.check()
    assert len(board.refresh(names).checks) == 3
    board.stop()


def test_watching_another_world_leaves_the_first_and_drops_its_checks(boxes, board):
    boxes.check()
    board.refresh(names)
    other = CollidingBoxes.build()
    board.watch(other.world)
    assert board not in boxes.world.collision_manager.collision_consumers
    assert board in other.world.collision_manager.collision_consumers
    assert board.refresh(names).checks == []
    board.stop()
    assert board not in other.world.collision_manager.collision_consumers
    assert not board.is_watching()


def test_stopping_one_board_keeps_another(boxes, board):
    other = CollisionCheckBoard()
    other.watch(boxes.world)
    other.stop()
    assert board in boxes.world.collision_manager.collision_consumers


# %% publisher


def test_the_publisher_offers_the_collision_checks_of_its_world(box_publisher):
    assert Capability.COLLISION_CHECKS in box_publisher.capabilities()


def test_a_check_while_the_world_rests_reaches_the_state(box_publisher, boxes):
    before = box_publisher.current_state().collision_checks_version
    boxes.check()
    assert box_publisher.current_state().collision_checks_version == before + 1
    assert len(box_publisher.current_collision_checks().checks) == 3


def test_the_route_answers_the_newest_checks(box_publisher, boxes):
    boxes.check()
    answer = (
        LiveServer(box_publisher)
        .answerer()
        .answer(live_request(HttpMethod.GET, LiveRoute.COLLISION_CHECKS))
    )
    document = CollisionChecks.from_json(json.loads(answer.body))
    assert len(document.checks) == 3
    assert {key for pair in document.pairs for key in pair.bodies} == {
        ARM,
        "room/near",
        "room/close",
        "room/clear",
    }


def test_a_free_object_is_keyed_by_its_key_and_any_other_body_by_its_name(kitchen):
    keys = BodyHighlightKeys.of_objects([kitchen.milk, kitchen.cup])
    assert keys.key_of(kitchen.milk) == str(kitchen.milk.id)
    assert keys.key_of(kitchen.table) == str(kitchen.table.name)


# %% recording


def test_the_checks_of_each_frame_are_recorded(box_publisher, boxes, locations):
    record_two_results(boxes, box_publisher)
    box_publisher.finish_recording()
    checks = recorded(locations)
    scene = DocumentFile(
        locations.local_scenes / ReservedSceneName.RECORDING / BundleFile.SCENE
    ).read(SceneDescription)
    assert scene.collision_checks == BundleFile.COLLISION_CHECKS
    assert checks.frames == [NO_COLLISION_CHECKS, 0, 0, 1]
    assert [len(result) for result in checks.sets] == [3, 0]
    assert len(checks.pairs) == 3


def test_a_run_without_collision_checks_records_none(publisher, kitchen, locations):
    publisher.observe_state_change()
    publisher.finish_recording()
    bundle = locations.local_scenes / ReservedSceneName.RECORDING
    scene = DocumentFile(bundle / BundleFile.SCENE).read(SceneDescription)
    assert scene.collision_checks is None
    assert not (bundle / BundleFile.COLLISION_CHECKS).exists()


def test_a_saved_stretch_keeps_only_the_checks_of_its_frames(
    box_publisher, boxes, locations
):
    record_two_results(boxes, box_publisher)
    box_publisher.finish_recording()
    saved = box_publisher.save_recording(
        RecordingSaveRequest(name="lifted", first_frame=3, last_frame=3)
    )
    bundle = locations.local_scenes / saved.scene
    checks = DocumentFile(bundle / BundleFile.COLLISION_CHECKS).read(
        RecordedCollisionChecks
    )
    assert (checks.frames, checks.sets, checks.pairs) == ([0], [[]], [])


# %% names


def test_the_ros_namespaces_are_those_crams_publisher_draws_the_checks_in():
    pytest.importorskip("rclpy")
    pytest.importorskip("visualization_msgs")
    from semantic_digital_twin.adapters.ros.visualization.collision_viz_marker import (
        CollisionVisualizationMarkerPublisher,
    )

    defaults = {
        field.name: field.default
        for field in dataclasses.fields(CollisionVisualizationMarkerPublisher)
    }
    assert (
        defaults["topic_name"],
        defaults["namespace"],
        defaults["label_namespace"],
    ) == (
        DefaultMarkerTopic.SEMANTIC_WORLD,
        CollisionMarkerNamespace.LINES,
        CollisionMarkerNamespace.LABELS,
    )
