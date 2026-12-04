"""
Tests for choosing the detectors a run uses: asking for what is to be detected brings
along every detector it is read from, and every detector brings along the one reporting
that what it reports has ended.
"""

from __future__ import annotations

from dataclasses import dataclass

from segmind.detectors.base import AbstractDetector
from segmind.detector_selection import DetectorSelection
from segmind.detectors.atomic_event_detectors_nodes import (
    ContactDetector,
    MotionDetector,
    TranslationDetector,
)
from segmind.detectors.coarse_event_detector_nodes import (
    PickUpDetector,
    PlacingDetector,
)
from segmind.detectors.agent_event_detector_nodes import (
    GraspDetector,
)
from segmind.detectors.spatial_relation_detector_nodes import (
    ContainmentDetector,
    InsertionDetector,
    SupportDetector,
)


@dataclass(kw_only=True, eq=False, repr=False)
class DetectorDefinedOutsideSegMind(AbstractDetector):
    """
    A kind of detector some other package defines.
    """

    def update_context_and_events(self, *, segmind_context, tracked_objects):
        return []


PICK_UP_AND_WHAT_IT_IS_READ_FROM = {
    PickUpDetector,
    SupportDetector,
    TranslationDetector,
}
"""
The detectors a run asking only for pick-ups uses.
"""


# %% what is brought along


def test_asking_for_pick_ups_brings_what_they_are_read_from():
    selection = DetectorSelection.from_detector_types(PickUpDetector)

    assert set(selection.detector_types) == PICK_UP_AND_WHAT_IT_IS_READ_FROM


def test_grasping_is_brought_along_only_when_asked_for():
    """
    A pick-up can be read from a grasp, but a run that did not ask to watch for grasps
    reads it from the object's own motion.
    """
    selection = DetectorSelection.from_detector_types(PickUpDetector, GraspDetector)

    assert set(selection.detector_types) == PICK_UP_AND_WHAT_IT_IS_READ_FROM | {
        ContactDetector,
        GraspDetector,
    }


def test_asking_for_grasps_brings_the_contacts_they_are_read_from():
    selection = DetectorSelection.from_detector_types(GraspDetector)

    assert selection.detector_types == (ContactDetector, GraspDetector)


def test_insertions_bring_contact_containment_and_the_supports_it_is_read_from():
    selection = DetectorSelection.from_detector_types(InsertionDetector)

    assert set(selection.detector_types) == {
        InsertionDetector,
        ContactDetector,
        ContainmentDetector,
        SupportDetector,
    }


def test_containment_brings_the_supports_it_is_read_from():
    """
    An object is put into something by being set down in it, so containment is looked
    for once an object comes to rest.
    """
    selection = DetectorSelection.from_detector_types(ContainmentDetector)

    assert selection.detector_types == (SupportDetector, ContainmentDetector)


# %% one detector reports both ends of a relation


def test_a_detector_reporting_a_relation_is_chosen_alone():
    assert DetectorSelection.from_detector_types(ContactDetector).detector_types == (
        ContactDetector,
    )


# %% the order they tick in


def test_a_detector_ticks_after_what_it_is_read_from():
    order = DetectorSelection.from_detector_types(PickUpDetector).detector_types

    assert order.index(PickUpDetector) > order.index(SupportDetector)
    assert order.index(PickUpDetector) > order.index(TranslationDetector)


def test_each_kind_of_detector_is_chosen_once():
    order = DetectorSelection.from_detector_types(
        PickUpDetector, PlacingDetector
    ).detector_types

    assert len(order) == len(set(order))


# %% everything SegMind can detect


def test_everything_holds_every_kind_of_detector_segmind_defines():
    kinds = set(DetectorSelection.from_all_detector_types().detector_types)

    assert {
        PickUpDetector,
        PlacingDetector,
        InsertionDetector,
        GraspDetector,
        ContactDetector,
        TranslationDetector,
    } <= kinds


def test_everything_holds_no_kind_that_is_abstract_or_defined_elsewhere():
    kinds = set(DetectorSelection.from_all_detector_types().detector_types)

    assert AbstractDetector not in kinds
    assert MotionDetector not in kinds
    assert DetectorDefinedOutsideSegMind not in kinds


def test_everything_ticks_each_kind_after_what_it_is_read_from():
    order = DetectorSelection.from_all_detector_types().detector_types

    assert order.index(PickUpDetector) > order.index(SupportDetector)
    assert order.index(InsertionDetector) > order.index(ContainmentDetector)
    assert len(order) == len(set(order))


# %% what a detector watches


@dataclass(kw_only=True, eq=False, repr=False)
class DetectorWatchingABodyBesideAnother(AbstractDetector):
    """
    Watches one body and is read from the events of another kind of detector.
    """

    @classmethod
    def get_required_detector_types(cls):
        return (ContactDetector,)

    def update_context_and_events(self, *, segmind_context, tracked_objects):
        return []


def test_a_detector_read_from_another_kind_still_watches_a_body_of_its_own(
    milk_in_the_apartment,
):
    _, milk, box = milk_in_the_apartment

    detectors = DetectorWatchingABodyBesideAnother.create_for_run(
        watched_bodies=[milk, box], detector_types=[ContactDetector]
    )

    assert [detector.tracked_object for detector in detectors] == [milk, box]


def test_a_detector_combining_events_is_one_for_all_watched_bodies(
    milk_in_the_apartment,
):
    _, milk, box = milk_in_the_apartment

    detectors = PickUpDetector.create_for_run(
        watched_bodies=[milk, box], detector_types=[PickUpDetector]
    )

    assert [type(detector) for detector in detectors] == [PickUpDetector]
    assert detectors[0].tracked_object is None
