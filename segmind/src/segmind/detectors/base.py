"""
The base classes of segmind's event detectors and the context extension they share.
"""

from __future__ import annotations

from abc import abstractmethod, ABC
from dataclasses import dataclass, field
from typing_extensions import TypeVar, Any, Sequence


from krrood.patterns.classproperty import classproperty
from cramph.node import EndedByOwner
from cramph.context import ContextExtension
from cramph.data_types import Framework, ObservationStateValue
from cramph.node import StatechartNode
from krrood.entity_query_language.predicate import Triple
from segmind.datastructures.events import MotionEvent, DetectionEvent, RotationEvent
from segmind.datastructures.object_tracker import ObjectTrackerFactory
from segmind.event_logger import EventLogger
from semantic_digital_twin.robots.robot_parts import EndEffector
from semantic_digital_twin.semantic_annotations.semantic_annotations import Aperture
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.world_entity import Body

IndexedBodyPairs = dict[Body, set[Body]]
"""
Type hint for dictionaries mapping bodies to sets of bodies
"""

BodyRelation = TypeVar("BodyRelation", bound=Triple[Body, Body])
"""
A relation whose subject and object are both bodies.
"""


@dataclass(kw_only=True)
class SegmindContext(ContextExtension):
    """
    Context object shared across the statechart detectors.

    Stores the latest detected contact and support relationships
    between bodies in the simulation as well as the event logger.
    """

    latest_contact_bodies: IndexedBodyPairs = field(default_factory=dict)
    """
    Dictionary mapping each body to the set of bodies it is currently in contact with.
    """

    latest_support: IndexedBodyPairs = field(default_factory=dict)
    """
    Dictionary mapping each body to the set of bodies that currently support it.
    """

    latest_grasps: IndexedBodyPairs = field(default_factory=dict)
    """
    Dictionary mapping each body to the tool frames that currently have hold of it.
    """

    latest_containments: IndexedBodyPairs = field(default_factory=dict)
    """
    Dictionary mapping each body to the set of bodies that currently contain it.
    """

    latest_motion_events: dict[Body, MotionEvent] = field(default_factory=dict)
    """
    Dictionary mapping each body to its currently active motion event, if any.
    """

    latest_rotation_events: dict[Body, RotationEvent] = field(default_factory=dict)
    """
    Dictionary mapping each body to its currently active rotation event, if any.
    """

    logger: EventLogger = field(default_factory=EventLogger)
    """
    The event logger used to record detected events.
    """

    spent_interaction_events: set[Any] = field(default_factory=set)
    """
    The events already taken as evidence of an interaction, per detector, so that none
    of them is counted twice: a hand that loses its grip and takes hold again has not
    picked the object up a second time.
    """

    placing_pairs: set[Any] = field(default_factory=set)
    """
    Set of placing pairs, to avoid duplicate events
    """

    holes: list[Aperture] = field(default_factory=list)
    """
    List of bodies that can be considered holes
    """

    insertion_pairs: set[Any] = field(default_factory=set)
    """
    List of insertion pairs, to avoid duplicate events
    """

    tracker_registry: ObjectTrackerFactory = field(default_factory=ObjectTrackerFactory)
    """
    The object tracker registry.    
    """


@dataclass(repr=False, eq=False, kw_only=True)
class AbstractDetector(EndedByOwner, StatechartNode, ABC):
    """
    Abstract base class for all detectors.

    .. warning::
        A subclass lists this class before every other base that derives from
        :class:`~cramph.node.StatechartNode`, since a dataclass takes a field's default
        from the first such base.
    """

    ticking_framework: Framework | None = Framework.SEGMIND
    """
    segmind, which ticks every detector, see
    :attr:`~cramph.node.StatechartNode.ticking_framework`.
    """

    tracked_object: Body | None = None
    """
    Optional body that should be monitored. If None, all trackable objects in the world
    are checked.
    """

    exclude_robot: bool = True
    """
    Whether every body of every robot is left out of what a tracked object is checked
    against.

    A run reads what happens in the scene, and a robot carrying an object touches it
    throughout; what the robot does with it is read from the grasp instead.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        return super().required_context_extensions + (SegmindContext,)

    def on_tick(self) -> ObservationStateValue | None:
        """
        Executes one update cycle of the detector.

        Determines the objects that should be checked for contacts,
        computes new contact relationships, and triggers events if
        contact changes are detected.

        :return: ObservationStateValue.TRUE if events were triggered,
        otherwise ObservationStateValue.FALSE.
        """
        segmind_context_extension = self.context.require_extension(
            extension_type=SegmindContext
        )

        objects_to_check = (
            [self.tracked_object]
            if self.tracked_object
            else [
                body
                for body in self.context.world.bodies
                if type(body.parent_connection) is Connection6DoF
            ]
        )
        events = self.update_context_and_events(
            segmind_context=segmind_context_extension, tracked_objects=objects_to_check
        )
        for event in events:
            segmind_context_extension.logger.log_event(
                event=event, factory=segmind_context_extension.tracker_registry
            )
        return ObservationStateValue.TRUE if events else ObservationStateValue.FALSE

    @classmethod
    def get_required_detector_types(cls) -> tuple[type[AbstractDetector], ...]:
        """
        :return: The kinds of detector whose events this one is read from. A run using
            this detector uses them too.
        """
        return ()

    @classmethod
    def create_for_run(
        cls,
        *,
        watched_bodies: Sequence[Body],
        detector_types: Sequence[type[AbstractDetector]],
    ) -> list[AbstractDetector]:
        """
        The detectors of this kind a run ticks: one for each body it watches.

        :param watched_bodies: The bodies the run watches.
        :param detector_types: Every kind of detector the run ticks.
        """
        return [cls(tracked_object=body) for body in watched_bodies]

    @staticmethod
    def remember_new_relations(
        *, remembered: IndexedBodyPairs, holding: IndexedBodyPairs
    ) -> IndexedBodyPairs:
        """
        Remember the relations that hold now and were not remembered before.

        :param remembered: The relations detected so far, per body; the new ones are
            added to it.
        :param holding: The relations that hold now, per body.
        :return: The relations that are new, per body.
        """
        new: IndexedBodyPairs = {}
        for body, relations in holding.items():
            added = relations - remembered.get(body, set())
            if not added:
                continue
            remembered.setdefault(body, set()).update(added)
            new[body] = added
        return new

    @staticmethod
    def forget_lost_relations(
        *, remembered: IndexedBodyPairs, holding: IndexedBodyPairs, bodies: list[Body]
    ) -> IndexedBodyPairs:
        """
        Forget the relations of ``bodies`` that no longer hold.

        Only the relations of ``bodies`` are judged, so a detector never declares lost a
        relation of a body it did not check.

        :param remembered: The relations detected so far, per body; the lost ones are
            removed from it.
        :param holding: The relations that hold now, per body.
        :param bodies: The bodies whose relations were checked.
        :return: The relations that were lost, per body.
        """
        lost: IndexedBodyPairs = {}
        for body in bodies:
            relations = remembered.get(body)
            if not relations:
                continue
            gone = relations - holding.get(body, set())
            if not gone:
                continue
            relations -= gone
            if not relations:
                remembered.pop(body)
            lost[body] = gone
        return lost

    @staticmethod
    def end_effector_bodies(*, world: World) -> set[Body]:
        """
        The bodies of every end effector in ``world``.
        """
        return {
            body
            for end_effector in world.get_semantic_annotations_by_type(
                semantic_annotation_type=EndEffector
            )
            for body in end_effector.bodies
        }

    @classmethod
    def bodies_outside_end_effectors(cls, *, world: World) -> list[Body]:
        """
        The collidable bodies of ``world`` that are part of no end effector.

        An end effector holds what it grasps; it is not what objects rest on or are
        contained in.
        """
        end_effector_bodies = cls.end_effector_bodies(world=world)
        return [
            body
            for body in world.bodies_with_collision
            if body not in end_effector_bodies
        ]

    def bodies_left_out(self, *, world: World) -> set[Body]:
        """
        The bodies of ``world`` a tracked object is never checked against: every body of
        every robot, unless :attr:`exclude_robot` says otherwise.
        """
        return set(world.robot_bodies_with_collision) if self.exclude_robot else set()

    def get_relation(
        self,
        *,
        tracked_objects: list[Body],
        relation: type[BodyRelation],
        candidates: list[Body] | None = None,
    ) -> dict[Body, set[Body]]:
        """
        Get the relation between tracked objects.

        :param tracked_objects: List of bodies to check for contact changes.
        :param relation: The relation between two bodies, with each tracked body as its
            subject and each other body as its object.
        :param candidates: The bodies a tracked object may be related to; every
            collidable body of the world when not given. The bodies
            :meth:`bodies_left_out` names are left out of them.
        :return: Dictionary mapping bodies to sets of related bodies; a tracked body
            without collision geometry is related to none.
        """

        related_bodies: dict[Body, set[Body]] = {}
        if candidates is None:
            candidates = self.context.world.bodies_with_collision
        left_out = self.bodies_left_out(world=self.context.world)
        candidates = [body for body in candidates if body not in left_out]
        for tracked_object in tracked_objects:
            if not tracked_object.has_collision():
                continue
            for body in candidates:
                if body is tracked_object:
                    continue
                if relation.from_subject_object(subject=tracked_object, object_=body)():
                    related_bodies.setdefault(tracked_object, set()).add(body)
        return related_bodies

    @abstractmethod
    def update_context_and_events(
        self,
        *,
        segmind_context: SegmindContext,
        tracked_objects: list[Body],
    ) -> list[DetectionEvent]:
        """
        Core detection logic that updates the internal state and identifies new events.

        This method is called during every tick of the detector. Implementations should
        examine the current state of the world (via the context) for the given
        `tracked_objects`, update the relevant fields in `context` (e.g.,
        `latest_contact_bodies`, `latest_support`), and return a list of any
        `DetectionEvent`s that occurred since the last update.

        Specific implementations may detect:
        * State changes: e.g., a new contact (ContactEvent) or loss of contact.
        * Continuous processes: e.g., ongoing motion or containment.
        * Complex interactions: e.g., insertion or picking up objects.

        :param segmind_context: The SegmindContext extension containing additional states.
        :param tracked_objects: A list of bodies that this detector should focus on
                                during this update cycle.
        :return: A list of DetectionEvent objects representing the events detected
                 in this cycle. Returns an empty list if no events were found.
        """
        pass


@dataclass(repr=False, eq=False, kw_only=True)
class EventCombiningDetector(AbstractDetector, ABC):
    """
    A detector concluding from the events other detectors detected, over every body
    those watch.
    """

    @classmethod
    def create_for_run(
        cls,
        *,
        watched_bodies: Sequence[Body],
        detector_types: Sequence[type[AbstractDetector]],
    ) -> list[AbstractDetector]:
        """
        The detectors of this kind a run ticks: one, for all the bodies it watches.
        """
        return [cls()]
