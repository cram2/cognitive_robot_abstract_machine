"""
Tests for concluding pick-ups from the translations and losses of support already
detected: one pick-up for each time an object is lifted.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta


from segmind.datastructures.events import (
    DetectionEvent,
    GraspEvent,
    LossOfSupportEvent,
    PickUpEvent,
    PlacingEvent,
    SupportEvent,
    TranslationEvent,
)
from segmind.detectors.base import SegmindContext
from segmind.detectors.coarse_event_detector_nodes import (
    AbstractInteractionDetector,
    PickUpDetector,
)
from segmind.detectors.agent_event_detector_nodes import GraspDetector
from cramph.context import StatechartContext
from segmind.statecharts.segmind_statechart import DetectorStatechartBuilder
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

LIFTS_APART = timedelta(minutes=5)
"""
How far apart in time a test lifts the same object twice; farther than any interaction
is allowed to span.
"""


def _logged(events: list[DetectionEvent]) -> SegmindContext:
    """
    :return: A context whose logger holds ``events``.
    """
    segmind_context = SegmindContext()
    for event in events:
        segmind_context.logger.log_event(
            event=event, factory=segmind_context.tracker_registry
        )
    return segmind_context


def _translation_of(body: Body, at: datetime) -> TranslationEvent:
    pose = body.global_pose
    return TranslationEvent(
        tracked_object=body,
        world_T_start_pose=pose,
        world_T_current_pose=pose,
        timestamp=at,
    )


def _pick_ups_concluded_from(segmind_context: SegmindContext) -> list[DetectionEvent]:
    return [
        event
        for event in PickUpDetector().update_context_and_events(
            segmind_context=segmind_context, tracked_objects=[]
        )
        if isinstance(event, PickUpEvent)
    ]


def test_losing_several_supports_in_one_lift_is_one_pick_up(milk_in_the_apartment):
    world, milk, box = milk_in_the_apartment
    lifted_at = datetime.now()
    segmind_context = _logged(
        [
            _translation_of(milk, lifted_at),
            LossOfSupportEvent(
                tracked_object=milk, with_object=box, timestamp=lifted_at
            ),
            LossOfSupportEvent(
                tracked_object=milk,
                with_object=world.get_body_by_name(name="box_2"),
                timestamp=lifted_at,
            ),
        ]
    )

    assert len(_pick_ups_concluded_from(segmind_context)) == 1


def test_each_lift_of_the_same_object_is_a_pick_up_of_its_own(milk_in_the_apartment):
    _, milk, box = milk_in_the_apartment
    first_lift = datetime.now()
    second_lift = first_lift + LIFTS_APART
    segmind_context = _logged(
        [
            _translation_of(milk, first_lift),
            LossOfSupportEvent(
                tracked_object=milk, with_object=box, timestamp=first_lift
            ),
            _translation_of(milk, second_lift),
            LossOfSupportEvent(
                tracked_object=milk, with_object=box, timestamp=second_lift
            ),
        ]
    )

    assert len(_pick_ups_concluded_from(segmind_context)) == 2


def test_one_loss_of_support_is_the_pick_up_of_one_translation(milk_in_the_apartment):
    """
    An object carried in starts and stops is translated many times after it was lifted,
    but it lost its support only once.
    """
    _, milk, box = milk_in_the_apartment
    lifted_at = datetime.now()
    segmind_context = _logged(
        [
            _translation_of(milk, lifted_at),
            LossOfSupportEvent(
                tracked_object=milk, with_object=box, timestamp=lifted_at
            ),
            _translation_of(milk, lifted_at + timedelta(seconds=1)),
        ]
    )

    assert len(_pick_ups_concluded_from(segmind_context)) == 1


# %% where grasps are watched for


def _pick_ups_concluded_beside_a_grasp_detector(
    segmind_context: SegmindContext,
) -> list[DetectionEvent]:
    """
    What a pick-up detector makes of ``segmind_context`` while a grasp detector runs in
    the same statechart.
    """
    pick_up = PickUpDetector()
    DetectorStatechartBuilder(detectors=[GraspDetector(), pick_up]).build(
        context=StatechartContext(world=World())
    )
    return [
        event
        for event in pick_up.update_context_and_events(
            segmind_context=segmind_context, tracked_objects=[]
        )
        if isinstance(event, PickUpEvent)
    ]


def test_a_lift_no_agent_took_hold_for_is_no_pick_up_where_grasps_are_watched_for(
    milk_in_the_apartment,
):
    """
    Where a grasp detector runs, a pick-up is an agent taking hold of an object and
    lifting it, so an object leaving its surface by itself is not one.
    """
    _, milk, box = milk_in_the_apartment
    lifted_at = datetime.now()
    segmind_context = _logged(
        [
            _translation_of(milk, lifted_at),
            LossOfSupportEvent(
                tracked_object=milk, with_object=box, timestamp=lifted_at
            ),
        ]
    )

    assert _pick_ups_concluded_beside_a_grasp_detector(segmind_context) == []


def test_a_grasp_and_a_lift_are_a_pick_up_where_grasps_are_watched_for(
    milk_in_the_apartment,
):
    _, milk, box = milk_in_the_apartment
    lifted_at = datetime.now()
    segmind_context = _logged(
        [
            GraspEvent(tracked_object=milk, timestamp=lifted_at),
            _translation_of(milk, lifted_at),
            LossOfSupportEvent(
                tracked_object=milk, with_object=box, timestamp=lifted_at
            ),
        ]
    )

    assert len(_pick_ups_concluded_beside_a_grasp_detector(segmind_context)) == 1


# %% concluding another kind of interaction


@dataclass(kw_only=True)
class DetectorOfAPlacingFollowingALossOfSupport(AbstractInteractionDetector):
    """
    Concludes a placing from a loss of support detected close to a support, stating only
    which events it is concluded from and what it concludes.
    """

    @property
    def primary_event_type(self):
        return SupportEvent

    @property
    def secondary_event_type(self):
        return LossOfSupportEvent

    def make_event(self, *, primary, secondary):
        return PlacingEvent(
            tracked_object=primary.tracked_object, with_object=secondary.with_object
        )

    def interaction_key(self, *, primary, secondary):
        return secondary.tracked_object, secondary.with_object


def test_an_interaction_is_concluded_from_the_events_a_detector_states(
    milk_in_the_apartment,
):
    _, milk, box = milk_in_the_apartment
    at = datetime.now()
    segmind_context = _logged(
        [
            SupportEvent(tracked_object=milk, with_object=box, timestamp=at),
            LossOfSupportEvent(tracked_object=milk, with_object=box, timestamp=at),
        ]
    )

    [concluded] = DetectorOfAPlacingFollowingALossOfSupport().update_context_and_events(
        segmind_context=segmind_context, tracked_objects=[]
    )

    assert isinstance(concluded, PlacingEvent)
    assert concluded.tracked_object is milk
    assert concluded.with_object is box
