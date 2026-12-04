from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from segmind.datastructures.events import (
    DetectionEvent,
    SupportEvent,
    LossOfSupportEvent,
    ContainmentEvent,
    LossOfContainmentEvent,
    ContactEvent,
    InsertionEvent,
)

from semantic_digital_twin.reasoning.predicates import SupportedBy, InsideOf
from semantic_digital_twin.world_description.world_entity import Body

from segmind.detectors.atomic_event_detectors_nodes import ContactDetector
from segmind.detectors.base import (
    AbstractDetector,
    EventCombiningDetector,
    IndexedBodyPairs,
    SegmindContext,
)


@dataclass(eq=False, repr=False, kw_only=True)
class SupportDetector(AbstractDetector):
    """
    Detects supports being established and being lost.

    A support is one body resting on another. The detector reports a
    :class:`SupportEvent` when a body starts resting on something and a
    :class:`LossOfSupportEvent` when it stops resting on something it rested on.
    """

    def update_context_and_events(
        self,
        *,
        segmind_context: SegmindContext,
        tracked_objects: list[Body],
    ) -> list[DetectionEvent]:
        """
        Detects newly established and newly lost support relationships.

        A held object is carried rather than resting, so what it brushes on the way does
        not become something it rests on. What already holds it up is left alone, so
        taking hold of something that still stands on a surface does not take that
        surface away from it.

        :param segmind_context: The shared SegmindContext containing the information
            required to track events.
        :param tracked_objects: Bodies that should be evaluated for supports.
        :return: The supports established, then the supports lost.
        """
        supports_now = self.get_relation(
            tracked_objects=tracked_objects,
            relation=SupportedBy,
            candidates=self.bodies_outside_end_effectors(world=self.context.world),
        )
        latest_supports = segmind_context.latest_support
        not_held = {
            body: supporters
            for body, supporters in supports_now.items()
            if not segmind_context.latest_grasps.get(body)
        }
        new_supports = self.remember_new_relations(
            remembered=latest_supports, holding=not_held
        )
        lost_supports = self.forget_lost_relations(
            remembered=latest_supports, holding=supports_now, bodies=tracked_objects
        )
        return [
            SupportEvent(tracked_object=body, with_object=supporter)
            for body, supporters in new_supports.items()
            for supporter in supporters
        ] + [
            LossOfSupportEvent(tracked_object=body, with_object=supporter)
            for body, supporters in lost_supports.items()
            for supporter in supporters
        ]


@dataclass(eq=False, repr=False, kw_only=True)
class ContainmentDetector(AbstractDetector):
    """
    Detects containments between bodies being established and being lost.

    The detector reports a :class:`ContainmentEvent` when a body ends up inside
    something and a :class:`LossOfContainmentEvent` when it leaves something it was
    inside. Containment is only looked for once a body comes to rest on something new,
    as read from a :class:`SupportDetector`.
    """

    containment_threshold: float = 0.9
    """
    The threshold for the containment ratio between two bodies to be considered
    containment.
    """

    _supports_seen: IndexedBodyPairs = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What each tracked body rested on at the previous tick.
    """

    @classmethod
    def get_required_detector_types(cls) -> tuple[type[AbstractDetector], ...]:
        return (SupportDetector,)

    def bodies_come_to_rest(
        self, *, segmind_context: SegmindContext, tracked_objects: list[Body]
    ) -> list[Body]:
        """
        The tracked objects resting on something they did not rest on when their
        supports were last remembered (see :meth:`remember_supports`).

        :param segmind_context: The shared SegmindContext holding what each body rests
            on.
        :param tracked_objects: Bodies that should be checked.
        """
        return [
            tracked_object
            for tracked_object in tracked_objects
            if segmind_context.latest_support.get(tracked_object, set())
            - self._supports_seen.get(tracked_object, set())
        ]

    def remember_supports(
        self, *, segmind_context: SegmindContext, tracked_objects: list[Body]
    ) -> None:
        """
        Remember what each tracked object rests on now, for :meth:`bodies_come_to_rest`
        to compare against at the next tick.

        :param segmind_context: The shared SegmindContext holding what each body rests
            on.
        :param tracked_objects: Bodies whose supports are remembered.
        """
        for tracked_object in tracked_objects:
            self._supports_seen[tracked_object] = set(
                segmind_context.latest_support.get(tracked_object, set())
            )

    def containers_still_holding(
        self, *, tracked_object: Body, containers: set[Body]
    ) -> set[Body]:
        """
        :param tracked_object: The body found inside ``containers``.
        :param containers: What ``tracked_object`` was found inside.
        :return: Those of ``containers`` it is still inside.
        """
        return {
            container
            for container in containers
            if InsideOf(
                body=tracked_object, other=container
            ).compute_containment_ratio()
            > self.containment_threshold
        }

    def get_containment_pairs(
        self, *, tracked_objects: list[Body]
    ) -> dict[Body, set[Body]]:
        """
        Computes containment relationships.

        A tracked object is never checked against the bodies :meth:`bodies_left_out`
        names.

        :param tracked_objects: Bodies that should be checked.
        :return: Mapping of body → containing bodies.
        """
        containment_pairs: dict[Body, set[Body]] = {}
        if not tracked_objects:
            return containment_pairs
        left_out = self.bodies_left_out(world=self.context.world)
        candidates = [
            body
            for body in self.bodies_outside_end_effectors(world=self.context.world)
            if body not in left_out
        ]

        for tracked_object in tracked_objects:
            containers = {
                body
                for body in candidates
                if tracked_object is not body
                and InsideOf(
                    body=tracked_object, other=body
                ).compute_containment_ratio()
                > self.containment_threshold
            }
            if containers:
                containment_pairs[tracked_object] = containers

        return containment_pairs

    def update_context_and_events(
        self,
        *,
        segmind_context: SegmindContext,
        tracked_objects: list[Body],
    ) -> list[DetectionEvent]:
        """
        Detects newly established and newly lost containments and updates the stored
        containment state.

        :param segmind_context: The shared SegmindContext containing the information
            required to track events.
        :param tracked_objects: List of Body objects to check for containment changes.
        :return: The containments established, then the containments lost.
        """
        latest_containments = segmind_context.latest_containments
        come_to_rest = self.bodies_come_to_rest(
            segmind_context=segmind_context, tracked_objects=tracked_objects
        )
        self.remember_supports(
            segmind_context=segmind_context, tracked_objects=tracked_objects
        )
        containments_now = self.get_containment_pairs(tracked_objects=come_to_rest)
        inside_something = [
            body
            for body in tracked_objects
            if body not in come_to_rest and latest_containments.get(body)
        ]
        for body in inside_something:
            containments_now[body] = self.containers_still_holding(
                tracked_object=body, containers=latest_containments[body]
            )
        checked = come_to_rest + inside_something
        new_containments = self.remember_new_relations(
            remembered=latest_containments, holding=containments_now
        )
        lost_containments = self.forget_lost_relations(
            remembered=latest_containments, holding=containments_now, bodies=checked
        )
        return [
            ContainmentEvent(tracked_object=body, with_object=container)
            for body, containers in new_containments.items()
            for container in containers
        ] + [
            LossOfContainmentEvent(tracked_object=body, with_object=container)
            for body, containers in lost_containments.items()
            for container in containers
        ]


@dataclass(eq=False, repr=False, kw_only=True)
class InsertionDetector(EventCombiningDetector):
    """
    Detects insertion events based on object interaction context.

    The InsertionDetector class is used to analyze the interaction between tracked
    objects and identify insertion events. It tracks specific events such as contacts
    and containment, and generates an InsertionEvent when specific conditions are met.
    The class leverages a context that holds relevant event logs and tracked objects.
    """

    @classmethod
    def get_required_detector_types(cls) -> tuple[type[AbstractDetector], ...]:
        return (ContactDetector, ContainmentDetector)

    shift_threshold: timedelta = timedelta(seconds=15.0)
    """
    The threshold for the time difference between two events to be considered an
    insertion.
    """

    def update_context_and_events(
        self,
        *,
        segmind_context: SegmindContext,
        tracked_objects: list[Body],
    ) -> list[DetectionEvent]:
        """
        Updates context and processes tracked objects to generate a list of events.

        This method analyzes contact and containment events within the tracked objects,
        compares their timestamps with a threshold, and generates insertion events if
        specific conditions are met. It modifies the context state to track insertion
        pairs that have already been processed and ensures exclusivity during event
        generation.

        :param segmind_context: The shared SegmindContext containing the information
            required to track events.
        :param tracked_objects: List of Body objects to analyze for insertion events.
            :return List of InsertionEvent objects representing detected insertions.
        """
        events = []
        contact_events = [
            event
            for event in segmind_context.logger.get_events()
            if isinstance(event, ContactEvent)
        ]
        contact_events_with_holes = [
            contact_event
            for contact_event in contact_events
            if contact_event.with_object in segmind_context.holes
        ]
        containment_events = [
            event
            for event in segmind_context.logger.get_events()
            if isinstance(event, ContainmentEvent)
        ]

        contacts_by_object = defaultdict(list)
        for contact_event in contact_events_with_holes:
            contacts_by_object[contact_event.tracked_object].append(contact_event)

        for containment_event in containment_events:
            for contact_event in contacts_by_object.get(
                containment_event.tracked_object, []
            ):
                if (
                    abs(contact_event.timestamp - containment_event.timestamp)
                    >= self.shift_threshold
                ):
                    continue

                key = (contact_event.tracked_object.id, contact_event.with_object.id)
                if key in segmind_context.insertion_pairs:
                    continue

                segmind_context.insertion_pairs.add(key)

                events.append(
                    InsertionEvent(
                        tracked_object=contact_event.tracked_object,
                        with_object=contact_event.with_object,
                        inserted_into_objects=[containment_event.with_object],
                    )
                )
                break

        return events
