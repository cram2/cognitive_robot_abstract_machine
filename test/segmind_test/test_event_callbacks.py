"""
Tests for the callbacks an event logger calls: one registered for a kind of event is
called once for every event of that kind or of a kind derived from it, and for no other.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from segmind.datastructures.events import (
    DetectionEvent,
    PickUpEvent,
    RotationEvent,
    StopTranslationEvent,
    SupportEvent,
    TranslationEvent,
)
from segmind.datastructures.object_tracker import ObjectTrackerFactory
from segmind.event_logger import EventCallbacks, EventLogger
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world_description.world_entity import Body

# %% what a callback receives


@dataclass(kw_only=True)
class NotedEvents:
    """
    Keeps every event it is called with, in order.
    """

    events: list[DetectionEvent] = field(default_factory=list)
    """
    The events, as they arrived.
    """

    def note(self, event: DetectionEvent) -> None:
        """
        :param event: The event to keep.
        """
        self.events.append(event)


@dataclass(kw_only=True, eq=False)
class EventDerivedAlongTwoPaths(SupportEvent, PickUpEvent):
    """
    An event whose kind derives from the base kind through two others.
    """


def tracked_body() -> Body:
    """
    :return: The body the events are about.
    """
    return Body(name=PrefixedName(name="cube", prefix="event_callbacks_test"))


# %% which events a callback is called for


def test_a_callback_is_called_once_for_each_event_of_a_derived_kind():
    noted = NotedEvents()
    logger = EventLogger()
    logger.add_callback(event_type=DetectionEvent, callback=noted.note)
    body = tracked_body()
    events = [SupportEvent(tracked_object=body), PickUpEvent(tracked_object=body)]

    for event in events:
        logger.log_event(event=event, factory=ObjectTrackerFactory())

    assert noted.events == events


def test_a_callback_for_a_derived_kind_is_not_called_for_other_kinds():
    """
    A registration for the base kind reaches every kind; one made afterwards for a
    derived kind still belongs to that kind alone.
    """
    noted_every, noted_support = NotedEvents(), NotedEvents()
    logger = EventLogger()
    logger.add_callback(event_type=DetectionEvent, callback=noted_every.note)
    logger.add_callback(event_type=SupportEvent, callback=noted_support.note)
    body = tracked_body()
    support, pick_up = (
        SupportEvent(tracked_object=body),
        PickUpEvent(tracked_object=body),
    )

    for event in (support, pick_up):
        logger.log_event(event=event, factory=ObjectTrackerFactory())

    assert noted_every.events == [support, pick_up]
    assert noted_support.events == [support]


def test_a_second_callback_for_the_base_kind_is_called_once_per_event():
    noted_first, noted_second = NotedEvents(), NotedEvents()
    logger = EventLogger()
    logger.add_callback(event_type=DetectionEvent, callback=noted_first.note)
    logger.add_callback(event_type=DetectionEvent, callback=noted_second.note)
    event = SupportEvent(tracked_object=tracked_body())

    logger.log_event(event=event, factory=ObjectTrackerFactory())

    assert noted_first.events == [event]
    assert noted_second.events == [event]


# %% what is registered for each kind


def test_a_callback_is_registered_once_for_each_derived_kind():
    callbacks = EventCallbacks()
    condition, callback = (lambda event: True), (lambda event: None)

    callbacks[DetectionEvent] = [(condition, callback)]

    for kind in (
        DetectionEvent,
        SupportEvent,
        PickUpEvent,
        TranslationEvent,
        RotationEvent,
        StopTranslationEvent,
        EventDerivedAlongTwoPaths,
    ):
        assert callbacks[kind] == [(condition, callback)]


def test_registering_leaves_the_given_callbacks_unchanged():
    given = [((lambda event: True), (lambda event: None))]
    callbacks = EventCallbacks()
    callbacks[SupportEvent] = given

    callbacks[SupportEvent] = [((lambda event: False), (lambda event: None))]

    assert len(given) == 1
