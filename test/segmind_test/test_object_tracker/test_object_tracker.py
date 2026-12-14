from unittest.mock import MagicMock
from semantic_digital_twin.world_description.world_entity import Body
from segmind.datastructures.object_tracker import (
    ObjectEventTracker,
    ObjectTrackerFactory,
)
from segmind.datastructures.events import (
    DetectionEvent,
    ContactEvent,
    PickUpEvent,
    PlacingEvent,
)
import pytest
from datetime import timedelta
import time


class MockEvent(DetectionEvent):
    def __init__(self, timestamp=None):
        if timestamp is not None:
            self.timestamp = timestamp
        else:
            self.timestamp = time.time()

    def __eq__(self, other):
        return isinstance(other, MockEvent) and self.timestamp == other.timestamp

    def __hash__(self):
        return hash(self.timestamp)

    def __str__(self):
        return f"MockEvent(timestamp={self.timestamp})"


@pytest.fixture
def body():
    mock_body = MagicMock(spec=Body)
    mock_body.name = "test_body"
    return mock_body


@pytest.fixture
def tracker(body):
    return ObjectEventTracker(body=body, context=None, _event_history=[])


def test_add_event(tracker):
    event = MockEvent()
    tracker.add_event(event=event)
    assert tracker.get_event_history() == [event]
    assert tracker.get_latest_event() == event


def test_clear_event_history(tracker):
    event = MockEvent()
    tracker.add_event(event=event)
    tracker.clear_event_history()
    assert tracker.get_event_history() == []


def test_get_latest_event_of_type(tracker, body):
    # We need to use real event classes or mocks that isinstance can check
    contact_event = MagicMock(spec=ContactEvent)
    contact_event.timestamp = 10.0
    pickup_event = MagicMock(spec=PickUpEvent)
    pickup_event.timestamp = 20.0

    tracker.add_event(event=contact_event)
    tracker.add_event(event=pickup_event)

    assert tracker.get_latest_event_of_type(event_type=ContactEvent) == contact_event
    assert tracker.get_latest_event_of_type(event_type=PickUpEvent) == pickup_event


def test_get_events_between_timestamps(tracker):
    e1 = MockEvent(timestamp=10.0)
    e2 = MockEvent(timestamp=20.0)
    e3 = MockEvent(timestamp=30.0)

    tracker.add_event(event=e1)
    tracker.add_event(event=e2)
    tracker.add_event(event=e3)

    events = tracker.get_events_between_timestamps(timestamp1=15.0, timestamp2=25.0)
    assert events == [e2]

    events = tracker.get_events_between_timestamps(timestamp1=10.0, timestamp2=30.0)
    assert events == [e1, e2, e3]


def test_get_nearest_event_to(tracker):
    e1 = MockEvent(timestamp=10.0)
    e2 = MockEvent(timestamp=20.0)

    tracker.add_event(event=e1)
    tracker.add_event(event=e2)

    assert tracker.get_nearest_event_to(timestamp=11.0) == e1
    assert tracker.get_nearest_event_to(timestamp=19.0) == e2
    assert tracker.get_nearest_event_to(timestamp=15.0) == e1


def test_get_event_where(tracker):
    e1 = MockEvent(timestamp=10.0)
    e2 = MockEvent(timestamp=20.0)

    tracker.add_event(event=e1)
    tracker.add_event(event=e2)

    found = tracker.get_event_where(conditions=lambda e: e.timestamp > 15.0)
    assert found == [e2]


def test_object_tracker_factory(body):
    # 1. Instantiate the factory
    factory = ObjectTrackerFactory()

    # 2. Use the instance to get trackers
    tracker1 = factory.get_tracker(obj=body)
    tracker2 = factory.get_tracker(obj=body)

    # 3. Assertions using the instance
    assert tracker1 is tracker2
    assert body in factory._trackers.keys()
    assert tracker1 in factory.get_all_trackers()


def test_get_first_event_before_after(tracker):
    e1 = MockEvent(timestamp=10.0)
    e2 = MockEvent(timestamp=20.0)
    e3 = MockEvent(timestamp=30.0)

    tracker.add_event(event=e1)
    tracker.add_event(event=e2)
    tracker.add_event(event=e3)

    assert tracker.get_first_event_before(timestamp=25.0) == e2
    assert tracker.get_first_event_after(timestamp=15.0) == e2
    assert tracker.get_first_event_before(timestamp=10.0) == None
    assert tracker.get_first_event_after(timestamp=30.0) == None


def test_get_nearest_event_with_tolerance(tracker):
    e1 = MockEvent(timestamp=10.0)
    tracker.add_event(event=e1)

    assert (
        tracker.get_nearest_event_to(timestamp=15.0, tolerance=timedelta(seconds=2))
        == None
    )
    assert (
        tracker.get_nearest_event_to(timestamp=15.0, tolerance=timedelta(seconds=6))
        == e1
    )


def test_get_events_between_two_events(tracker):
    e1 = MockEvent(timestamp=10.0)
    e2 = MockEvent(timestamp=20.0)
    em = MockEvent(timestamp=25.0)
    e3 = MockEvent(timestamp=30.0)
    e4 = MockEvent(timestamp=40.0)

    tracker.add_event(event=e1)
    tracker.add_event(event=e2)
    tracker.add_event(event=em)
    tracker.add_event(event=e3)
    tracker.add_event(event=e4)

    events = tracker.get_events_between_two_events(event1=e2, event2=e3)
    assert events == [em]


def test_get_nearest_event_to_event_with_conditions(tracker):
    e1 = MockEvent(timestamp=10.0)
    e2 = MockEvent(timestamp=20.0)
    e3 = MockEvent(timestamp=30.0)

    tracker.add_event(event=e1)
    tracker.add_event(event=e2)
    tracker.add_event(event=e3)

    found = tracker.get_nearest_event_to_event_with_conditions(
        event=e2, conditions=lambda e: e.timestamp > 25.0
    )
    assert found == e3


def test_get_events_sorted_by_nearest(tracker):
    e1 = MockEvent(timestamp=10.0)
    e2 = MockEvent(timestamp=20.0)
    e3 = MockEvent(timestamp=22.0)

    tracker.add_event(event=e1)
    tracker.add_event(event=e2)
    tracker.add_event(event=e3)

    sorted_events_with_diff = tracker.get_events_sorted_by_nearest_to_timestamp(
        timestamp=21.0
    )
    assert [e for e, dt in sorted_events_with_diff] == [e2, e3, e1]
    assert sorted_events_with_diff[0][1] == 1.0


def test_time_stamps(tracker):
    e1 = MockEvent(timestamp=10.0)
    e2 = MockEvent(timestamp=20.0)

    tracker.add_event(event=e1)
    tracker.add_event(event=e2)

    assert tracker.time_stamps == [10.0, 20.0]


def test_get_all_events_of_type_latest_first(tracker):
    contact_event = MagicMock(spec=ContactEvent)
    contact_event.timestamp = 10.0
    contact_event2 = MagicMock(spec=ContactEvent)
    contact_event2.timestamp = 20.0
    pickup_event = MagicMock(spec=PickUpEvent)
    pickup_event.timestamp = 15.0

    tracker.add_event(event=contact_event)
    tracker.add_event(event=contact_event2)
    tracker.add_event(event=pickup_event)

    result = tracker.get_all_events_of_type(type_=ContactEvent, latest_first=True)
    assert result == [contact_event2, contact_event]


def test_get_all_events_of_type_oldest_first(tracker):
    contact_event = MagicMock(spec=ContactEvent)
    contact_event.timestamp = 10.0
    contact_event2 = MagicMock(spec=ContactEvent)
    contact_event2.timestamp = 20.0

    tracker.add_event(event=contact_event)
    tracker.add_event(event=contact_event2)

    result = tracker.get_all_events_of_type(type_=ContactEvent, latest_first=False)
    assert result == [contact_event, contact_event2]


def test_get_nearest_event_of_type_to_timestamp(tracker):
    contact_event = MagicMock(spec=ContactEvent)
    contact_event.timestamp = 10.0
    pickup_event = MagicMock(spec=PickUpEvent)
    pickup_event.timestamp = 20.0

    tracker.add_event(event=contact_event)
    tracker.add_event(event=pickup_event)

    assert (
        tracker.get_nearest_event_of_type_to_timestamp(
            timestamp=12.0, event_type=ContactEvent
        )
        == contact_event
    )
    assert (
        tracker.get_nearest_event_of_type_to_timestamp(
            timestamp=18.0, event_type=PickUpEvent
        )
        == pickup_event
    )
    assert (
        tracker.get_nearest_event_of_type_to_timestamp(
            timestamp=12.0, event_type=ContactEvent, tolerance=timedelta(seconds=1)
        )
        is None
    )


def test_get_nearest_event_of_type_to_event(tracker):
    contact_event = MagicMock(spec=ContactEvent)
    contact_event.timestamp = 10.0
    pickup_event = MagicMock(spec=PickUpEvent)
    pickup_event.timestamp = 20.0
    reference_event = MockEvent(timestamp=12.0)

    tracker.add_event(event=contact_event)
    tracker.add_event(event=pickup_event)

    assert (
        tracker.get_nearest_event_of_type_to_event(
            event=reference_event, event_type=ContactEvent
        )
        == contact_event
    )
    assert (
        tracker.get_nearest_event_of_type_to_event(
            event=reference_event, event_type=PickUpEvent
        )
        == pickup_event
    )


def test_get_first_event_of_type_after_timestamp(tracker):
    contact_event = MagicMock(spec=ContactEvent)
    contact_event.timestamp = 10.0
    pickup_event = MagicMock(spec=PickUpEvent)
    pickup_event.timestamp = 20.0
    contact_event2 = MagicMock(spec=ContactEvent)
    contact_event2.timestamp = 30.0

    tracker.add_event(event=contact_event)
    tracker.add_event(event=pickup_event)
    tracker.add_event(event=contact_event2)

    assert (
        tracker.get_first_event_of_type_after_timestamp(
            event_type=ContactEvent, timestamp=15.0
        )
        == contact_event2
    )
    assert (
        tracker.get_first_event_of_type_after_timestamp(
            event_type=PickUpEvent, timestamp=5.0
        )
        == pickup_event
    )
    assert (
        tracker.get_first_event_of_type_after_timestamp(
            event_type=ContactEvent, timestamp=30.0
        )
        is None
    )


def test_get_first_event_of_type_after_event(tracker):
    contact_event = MagicMock(spec=ContactEvent)
    contact_event.timestamp = 10.0
    contact_event2 = MagicMock(spec=ContactEvent)
    contact_event2.timestamp = 20.0
    reference_event = MockEvent(timestamp=15.0)

    tracker.add_event(event=contact_event)
    tracker.add_event(event=contact_event2)

    assert (
        tracker.get_first_event_of_type_after_event(
            event_type=ContactEvent, event=reference_event
        )
        == contact_event2
    )


def test_get_first_event_of_type_before_timestamp(tracker):
    contact_event = MagicMock(spec=ContactEvent)
    contact_event.timestamp = 10.0
    contact_event2 = MagicMock(spec=ContactEvent)
    contact_event2.timestamp = 20.0
    pickup_event = MagicMock(spec=PickUpEvent)
    pickup_event.timestamp = 30.0

    tracker.add_event(event=contact_event)
    tracker.add_event(event=contact_event2)
    tracker.add_event(event=pickup_event)

    assert (
        tracker.get_first_event_of_type_before_timestamp(
            event_type=ContactEvent, timestamp=25.0
        )
        == contact_event2
    )
    assert (
        tracker.get_first_event_of_type_before_timestamp(
            event_type=PickUpEvent, timestamp=35.0
        )
        == pickup_event
    )
    assert (
        tracker.get_first_event_of_type_before_timestamp(
            event_type=ContactEvent, timestamp=5.0
        )
        is None
    )


def test_get_first_event_of_type_before_event(tracker):
    contact_event = MagicMock(spec=ContactEvent)
    contact_event.timestamp = 10.0
    contact_event2 = MagicMock(spec=ContactEvent)
    contact_event2.timestamp = 20.0
    reference_event = MockEvent(timestamp=15.0)

    tracker.add_event(event=contact_event)
    tracker.add_event(event=contact_event2)

    assert (
        tracker.get_first_event_of_type_before_event(
            event_type=ContactEvent, event=reference_event
        )
        == contact_event
    )


def test_get_index_of_first_event_after(tracker):
    e1 = MockEvent(timestamp=10.0)
    e2 = MockEvent(timestamp=20.0)
    e3 = MockEvent(timestamp=30.0)

    tracker.add_event(event=e1)
    tracker.add_event(event=e2)
    tracker.add_event(event=e3)

    assert tracker.get_index_of_first_event_after(timestamp=15.0) == 1
    assert tracker.get_index_of_first_event_after(timestamp=25.0) == 2
    assert tracker.get_index_of_first_event_after(timestamp=30.0) is None


def test_get_index_of_first_event_before(tracker):
    e1 = MockEvent(timestamp=10.0)
    e2 = MockEvent(timestamp=20.0)
    e3 = MockEvent(timestamp=30.0)

    tracker.add_event(event=e1)
    tracker.add_event(event=e2)
    tracker.add_event(event=e3)

    assert tracker.get_index_of_first_event_before(timestamp=25.0) == 1
    assert tracker.get_index_of_first_event_before(timestamp=15.0) == 0
    assert tracker.get_index_of_first_event_before(timestamp=10.0) is None


def test_get_events_sorted_by_nearest_to_event(tracker):
    e1 = MockEvent(timestamp=10.0)
    e2 = MockEvent(timestamp=20.0)
    e3 = MockEvent(timestamp=22.0)
    reference_event = MockEvent(timestamp=21.0)

    tracker.add_event(event=e1)
    tracker.add_event(event=e2)
    tracker.add_event(event=e3)

    sorted_events = tracker.get_events_sorted_by_nearest_to_event(event=reference_event)
    assert [e for e, _ in sorted_events] == [e2, e3, e1]
