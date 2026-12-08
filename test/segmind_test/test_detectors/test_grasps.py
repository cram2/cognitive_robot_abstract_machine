"""
Tests for detecting that an agent has taken hold of an object: a gripper holding
something touches it with the hand, and the grasp is named by the tool frame that
carries it.
"""

from __future__ import annotations

from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from typing_extensions import List, Tuple, Type

from segmind.datastructures.events import (
    ContactEvent,
    DetectionEvent,
    GraspEvent,
    LossOfGraspEvent,
    PickUpEvent,
    PlacingEvent,
    SupportEvent,
)
from segmind.detectors.atomic_event_detectors_nodes import ContactDetector
from segmind.detectors.base import AbstractDetector, SegmindContext
from segmind.detectors.coarse_event_detector_nodes import (
    PickUpDetector,
    PlacingDetector,
)
from segmind.detectors.spatial_relation_detector_nodes import (
    SupportDetector,
)
from segmind.detectors.agent_event_detector_nodes import (
    GraspDetector,
)
from segmind.episode_segmenter import EpisodeSegmentation
from segmind.statecharts.segmind_statechart import DetectorStatechartBuilder
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import EndEffector
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

BOX_SIZE = 0.05
"""
The edge length of the box a gripper holds in these tests.
"""

BESIDE_THE_THUMB = 0.03
"""
How far past the thumb a test stands a box, so that it lies against the outside of that
side of the hand rather than between the fingers.

The fingertips are 30 mm apart and a box needs some size to be collided with at all, so
a box that touches one side alone has to stand outside the hand, which is where one
brushes a gripper reaching past it.
"""

CARRIED_AWAY = 5.0
"""
How far a test moves the box to take it out of every gripper's reach.
"""


def _left_gripper(world: World) -> EndEffector:
    """
    :return: The end effector whose palm is the left one.
    """
    [gripper] = [
        end_effector
        for end_effector in world.get_semantic_annotations_by_type(
            semantic_annotation_type=EndEffector
        )
        if end_effector.root.name.name.startswith("l_")
    ]
    return gripper


def _bottom_of(body: Body) -> float:
    """
    :return: How low the bottom of ``body``'s collision geometry hangs in the world.
    """
    boxes = body.collision.bounding_box_collection_in_frame(
        reference_frame=body._world.root
    )
    return min(box.min_z for box in boxes)


def _box_at(
    world: World, position: tuple[float, float, float], size: float = BOX_SIZE
) -> Body:
    """
    Add a box free to move to ``world``, standing at ``position``.

    :param size: The box's edge length.
    """
    box = Body(
        name=PrefixedName(name="held_box"),
        collision=ShapeCollection(shapes=[Box(scale=Scale(x=size, y=size, z=size))]),
    )
    with world.modify_world():
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                world=world, parent=world.root, child=box
            )
        )
    _move_to(box, position)
    return box


def _move_to(box: Body, position: tuple[float, float, float]) -> None:
    """
    Stand ``box`` at ``position``, in the world's own frame.
    """
    box.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=position[0],
            y=position[1],
            z=position[2],
            reference_frame=box.parent_connection.parent,
        )
    )


def _box_in_the_hand_of(world: World, gripper: EndEffector) -> Body:
    """
    Add a box free to move to ``world``, standing where ``gripper``'s tool frame is.

    That is where a held object sits: between the fingers, clear of the wrist and the
    rest of the arm.
    """
    return _box_at(world, gripper.tool_frame.global_pose.position.to_np()[:3])


def _executor_for(
    world: World, detectors: list[AbstractDetector]
) -> StatechartExecutor:
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[EpisodeSegmentation()]
    )
    executor.compile(
        statechart=DetectorStatechartBuilder(detectors=detectors).build(
            context=executor.context
        )
    )
    return executor


def _events_of(
    executor: StatechartExecutor,
    event_type: type[DetectionEvent],
    body: Body,
    with_object: bool = False,
) -> list[DetectionEvent]:
    """
    :param with_object: Whether to answer with what each event happened with, rather
        than the events themselves.
    """
    events = [
        event
        for event in executor.context.require_extension(
            extension_type=SegmindContext
        ).logger.get_events()
        if type(event) is event_type and event.tracked_object is body
    ]
    return [event.with_object for event in events] if with_object else events


# %% taking hold of something


def test_a_body_a_gripper_has_hold_of_is_grasped(pr2_world_copy):
    """
    The grasp names the tool frame the object is carried by, though what touches the
    object is the hand around it.
    """
    gripper = _left_gripper(pr2_world_copy)
    box = _box_in_the_hand_of(pr2_world_copy, gripper)

    executor = _executor_for(
        pr2_world_copy,
        [ContactDetector(tracked_object=box), GraspDetector(tracked_object=box)],
    )
    executor.tick()

    [grasp] = _events_of(executor, GraspEvent, box)
    assert grasp.with_object is gripper.tool_frame


def test_a_body_only_one_side_of_a_hand_touches_is_not_grasped(pr2_world_copy):
    """
    A hand holds what is between its fingers.

    Brushing something with one of them, as a gripper does on its way past whatever
    stands near what it is reaching for, is not taking hold of it. The contact detector
    is asked to read the robot too, so that the touch against the hand can be seen at
    all.
    """
    gripper = _left_gripper(pr2_world_copy)
    thumb_x, thumb_y, thumb_z = gripper.thumb.tip.global_pose.position.to_np()[:3]
    _, finger_y, _ = gripper.finger.tip.global_pose.position.to_np()[:3]
    past_the_thumb = thumb_y + BESIDE_THE_THUMB * (1 if thumb_y > finger_y else -1)
    box = _box_at(pr2_world_copy, (thumb_x, past_the_thumb, thumb_z))

    executor = _executor_for(
        pr2_world_copy,
        [
            GraspDetector(tracked_object=box),
            ContactDetector(tracked_object=box, exclude_robot=False),
        ],
    )
    executor.tick()

    assert any(
        body in gripper.thumb.bodies
        for body in _events_of(executor, ContactEvent, box, with_object=True)
    )
    assert _events_of(executor, GraspEvent, box) == []


def test_a_grasp_is_read_from_the_contacts_found_with_the_hand(pr2_world_copy):
    """
    The grasp detector looks at no geometry of its own: a hand holds what every side of
    it was found touching.

    The box stands far from every hand, and only the contacts say it is held.
    """
    gripper = _left_gripper(pr2_world_copy)
    box = _box_at(pr2_world_copy, (CARRIED_AWAY, CARRIED_AWAY, CARRIED_AWAY))
    executor = _executor_for(pr2_world_copy, [GraspDetector(tracked_object=box)])
    executor.context.require_extension(
        extension_type=SegmindContext
    ).latest_contact_bodies[box] = {
        gripper.thumb.tip,
        gripper.finger.tip,
    }

    executor.tick()

    [grasp] = _events_of(executor, GraspEvent, box)
    assert grasp.with_object is gripper.tool_frame


def test_a_hand_touching_a_body_is_recorded_as_touching_it(pr2_world_copy):
    """
    The robot is left out of the contacts a run reports, but what its hands touch is
    still found, since that is what a grasp is read from.
    """
    gripper = _left_gripper(pr2_world_copy)
    box = _box_in_the_hand_of(pr2_world_copy, gripper)
    executor = _executor_for(pr2_world_copy, [ContactDetector(tracked_object=box)])

    executor.tick()

    touching = executor.context.require_extension(
        extension_type=SegmindContext
    ).latest_contact_bodies[box]
    assert touching & set(gripper.thumb.bodies) and touching & set(
        gripper.finger.bodies
    )


def test_a_body_the_gripper_no_longer_holds_is_let_go_of(pr2_world_copy):
    gripper = _left_gripper(pr2_world_copy)
    box = _box_in_the_hand_of(pr2_world_copy, gripper)
    executor = _executor_for(
        pr2_world_copy,
        [ContactDetector(tracked_object=box), GraspDetector(tracked_object=box)],
    )
    executor.tick()

    box.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=CARRIED_AWAY,
            y=CARRIED_AWAY,
            z=CARRIED_AWAY,
            reference_frame=pr2_world_copy.root,
        )
    )
    executor.tick()

    [let_go] = _events_of(executor, LossOfGraspEvent, box)
    assert let_go.with_object is gripper.tool_frame


# %% what a grasp makes of a pick-up and a placing

TABLE_SIZE = 0.3
"""
The edge length of the surface a test rests the held box on.
"""

RESTING_PLACE = (1.0, 1.0, 0.5)
"""
Where a test stands the box before any hand reaches it, clear of the robot.
"""

IN_THE_AIR = (1.0, 1.0, 1.5)
"""
Where a test holds the box clear of every hand and every surface.
"""

MOVED_ASIDE = 0.3
"""
How far a test moves the box to take it out of the hand, which is far enough to clear
every part of the gripper.
"""


def _surface_under(world: World, box: Body, aside: float = 0.0) -> Body:
    """
    Add a fixed surface to ``world``, its top where the underside of ``box`` is.

    :param aside: How far to the side of ``box`` the surface stands, so that the box
        reaches it only once it is moved that far.
    """
    surface = Body(
        name=PrefixedName(name="surface"),
        collision=ShapeCollection(
            shapes=[Box(scale=Scale(x=TABLE_SIZE, y=TABLE_SIZE, z=TABLE_SIZE))]
        ),
    )
    x, y, _ = box.global_pose.position.to_np()[:3]
    x += aside
    bottom = _bottom_of(box)
    with world.modify_world():
        world.add_connection(
            connection=FixedConnection(
                parent=world.root,
                child=surface,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=x, y=y, z=bottom - TABLE_SIZE / 2, reference_frame=world.root
                ),
            )
        )
    return surface


def _raise_by(box: Body, height: float) -> None:
    """
    Move ``box`` straight up by ``height``.
    """
    x, y, z = box.global_pose.position.to_np()[:3]
    box.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=x, y=y, z=z + height, reference_frame=box.parent_connection.parent
        )
    )


def test_an_object_is_picked_up_when_an_agent_lifts_it_off_what_it_rested_on(
    pr2_world_copy,
):
    """
    A pick-up is one agent taking hold of an object and lifting it: the object rests on
    something, is grasped, and leaves what held it up.
    """
    gripper = _left_gripper(pr2_world_copy)
    box = _box_at(pr2_world_copy, RESTING_PLACE)
    _surface_under(pr2_world_copy, box)
    executor = _executor_for(
        pr2_world_copy,
        [
            ContactDetector(tracked_object=box),
            GraspDetector(tracked_object=box),
            SupportDetector(tracked_object=box),
            PickUpDetector(),
        ],
    )

    executor.tick()
    assert _events_of(executor, PickUpEvent, box) == []

    _move_to(box, gripper.tool_frame.global_pose.position.to_np()[:3])
    executor.tick()

    assert len(_events_of(executor, PickUpEvent, box)) == 1


def test_an_object_is_placed_where_the_agent_let_go_of_it(pr2_world_copy):
    """
    A placing is where the object was released, so a surface it has not been let go onto
    is not somewhere it was put down.

    The box is moved out of the hand and onto the surface beside it.
    """
    gripper = _left_gripper(pr2_world_copy)
    box = _box_in_the_hand_of(pr2_world_copy, gripper)
    surface = _surface_under(pr2_world_copy, box, aside=MOVED_ASIDE)
    executor = _executor_for(
        pr2_world_copy,
        [
            ContactDetector(tracked_object=box),
            GraspDetector(tracked_object=box),
            SupportDetector(tracked_object=box),
            PlacingDetector(),
        ],
    )

    executor.tick()
    assert _events_of(executor, PlacingEvent, box) == []

    x, y, z = box.global_pose.position.to_np()[:3]
    box.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=x + MOVED_ASIDE, y=y, z=z, reference_frame=pr2_world_copy.root
        )
    )
    executor.tick()

    [placing] = _events_of(executor, PlacingEvent, box)
    assert placing.with_object is surface


def test_a_held_object_does_not_come_to_rest_on_what_it_brushes(pr2_world_copy):
    """
    An object being carried is held, so a surface it touches on the way does not become
    something it rests on.
    """
    gripper = _left_gripper(pr2_world_copy)
    box = _box_in_the_hand_of(pr2_world_copy, gripper)
    _surface_under(pr2_world_copy, box)
    executor = _executor_for(
        pr2_world_copy,
        [
            ContactDetector(tracked_object=box),
            GraspDetector(tracked_object=box),
            SupportDetector(tracked_object=box),
        ],
    )

    executor.tick()

    assert _events_of(executor, SupportEvent, box) == []


def test_taking_hold_again_mid_carry_is_not_a_second_pick_up(pr2_world_copy):
    """
    One loss of what held an object up is one pick-up: a hand that loses its grip and
    takes hold again while carrying has not picked the object up a second time.

    The box goes into the air and back into the hand, with nothing holding it up in
    between.
    """
    gripper = _left_gripper(pr2_world_copy)
    box = _box_at(pr2_world_copy, RESTING_PLACE)
    _surface_under(pr2_world_copy, box)
    executor = _executor_for(
        pr2_world_copy,
        [
            ContactDetector(tracked_object=box),
            GraspDetector(tracked_object=box),
            SupportDetector(tracked_object=box),
            PickUpDetector(),
        ],
    )
    held = gripper.tool_frame.global_pose.position.to_np()[:3]

    executor.tick()
    _move_to(box, held)
    executor.tick()
    assert len(_events_of(executor, PickUpEvent, box)) == 1

    _move_to(box, IN_THE_AIR)
    executor.tick()
    _move_to(box, held)
    executor.tick()

    assert len(_events_of(executor, PickUpEvent, box)) == 1
