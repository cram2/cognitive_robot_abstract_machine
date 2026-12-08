"""
The collision checks of the live world, classified the way CRAM's
``CollisionVisualizationMarkerPublisher`` classifies them for RViz: each body pair's
closest points against the distances of the pair's collision rule.

The board is a consumer of the world's collision manager. Whoever checks collisions
reports the closest points to it on their own thread; the publisher turns the newest
report into a document with every state snapshot, so the checks are published and
recorded at the snapshots' pace.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy
from typing_extensions import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

from cramera_bridge.live.marker_topics import CollisionMarkerNamespace
from cramera_protocol.bundle.collision_checks import (
    CollisionCheck,
    CollisionPair,
    CollisionPairIdentity,
    CollisionProximity,
)
from cramera_protocol.geometry import Vector3
from cramera_protocol.live_messages import CollisionChecks
from semantic_digital_twin.collision_checking.collision_detector import (
    ClosestPoints,
    CollisionCheckingResult,
)
from semantic_digital_twin.collision_checking.collision_manager import (
    CollisionConsumer,
    CollisionManager,
)

if TYPE_CHECKING:
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.world_entity import Body

DISTANCE_PRECISION = 4
"""
Decimal places of a published distance.
"""

POINT_PRECISION = 3
"""
Decimal places of a published closest point; a millimetre is finer than a line shows.
"""

BodyKeys = Callable[["Body"], str]
"""
Gives a body the key the viewer lights it up under.
"""

# %% one check


@dataclass(frozen=True)
class ClassifiedContact:
    """
    The closest points of one body pair with the distances of the pair's rule, copied
    when the collisions were checked.
    """

    body_a: Body
    """
    The first body.
    """

    body_b: Body
    """
    The second body.
    """

    distance: float
    """
    The distance between the bodies.
    """

    point_a: Tuple[float, float, float]
    """
    The closest point on the first body in the world root's frame.
    """

    point_b: Tuple[float, float, float]
    """
    The closest point on the second body in the world root's frame.
    """

    violated_distance: float
    """
    The distance below which the rule of the pair is violated.
    """

    buffer_zone_distance: float
    """
    The distance below which the pair is within the buffer zone of its rule.
    """

    @classmethod
    def of_contact(
        cls, contact: ClosestPoints, rule: RuleDistances
    ) -> ClassifiedContact:
        """
        :param contact: The closest points a collision check reported.
        :param rule: The distances of the rule of the pair.
        :return: The contact with the distances of its rule.
        """
        return cls(
            body_a=contact.body_a,
            body_b=contact.body_b,
            distance=float(contact.distance),
            point_a=RootPoint.of(contact.root_P_point_on_body_a),
            point_b=RootPoint.of(contact.root_P_point_on_body_b),
            violated_distance=rule.violated,
            buffer_zone_distance=rule.buffer_zone,
        )

    def proximity(self) -> CollisionProximity:
        """
        :return: How close the bodies are compared with the distances of their rule.
        """
        if self.distance < self.violated_distance:
            return CollisionProximity.VIOLATED
        if self.distance < self.buffer_zone_distance:
            return CollisionProximity.BUFFER_ZONE
        return CollisionProximity.CLEAR

    def pair(self, keys: BodyKeys) -> CollisionPair:
        """
        :param keys: Gives each body its key.
        :return: The checked pair with its rule.
        """
        return CollisionPair(
            bodies=[keys(self.body_a), keys(self.body_b)],
            names=[str(self.body_a.name), str(self.body_b.name)],
            violated_distance=round(self.violated_distance, DISTANCE_PRECISION),
            buffer_zone_distance=round(self.buffer_zone_distance, DISTANCE_PRECISION),
        )

    def check(self, pair: int) -> CollisionCheck:
        """
        :param pair: The position of the pair among the document's pairs.
        :return: The published check.
        """
        return CollisionCheck(
            pair=pair,
            distance=round(self.distance, DISTANCE_PRECISION),
            points=[
                Vector3(*(round(value, POINT_PRECISION) for value in point))
                for point in (self.point_a, self.point_b)
            ],
            proximity=self.proximity(),
        )


@dataclass(frozen=True)
class RuleDistances:
    """
    The distances the collision rule of a body pair sets.
    """

    violated: float
    """
    The distance below which the rule is violated.
    """

    buffer_zone: float
    """
    The distance below which the pair is within the rule's buffer zone.
    """

    @classmethod
    def of_pair(
        cls, collision_manager: CollisionManager, body_a: Body, body_b: Body
    ) -> RuleDistances:
        """
        :param collision_manager: The manager whose rules apply.
        :param body_a: The first body of the pair.
        :param body_b: The second body of the pair.
        :return: The distances of the rule the manager applies to the pair.
        """
        return cls(
            violated=float(
                collision_manager.get_violated_distance(body_a=body_a, body_b=body_b)
            ),
            buffer_zone=float(
                collision_manager.get_buffer_zone_distance(body_a=body_a, body_b=body_b)
            ),
        )


@dataclass(frozen=True)
class RootPoint:
    """
    A point a collision detector reports in the world root's frame.
    """

    @staticmethod
    def of(point: numpy.ndarray) -> Tuple[float, float, float]:
        """
        :param point: A point as three or four homogeneous coordinates.
        :return: Its x, y and z, copied, so the detector may reuse its arrays.
        """
        x, y, z = numpy.asarray(point, dtype=float)[:3].tolist()
        return x, y, z


# %% board


@dataclass(eq=False)
class CollisionCheckBoard(CollisionConsumer):
    """
    Watches a world's collision checks: the thread checking reports each result, the
    simulation thread turns the newest into a document, HTTP threads read it.
    """

    throttle: int = 1
    """
    Keep only every nth result, for a world checked so often that classifying every
    result costs too much.
    """

    change_listener: Callable[[], None] = lambda: None
    """
    Called, without :attr:`lock`, whenever a result was kept, so that a result reported
    while the world rests is published.
    """

    world: Optional[World] = field(default=None, init=False)
    """
    The world whose collision manager reports to the board.
    """

    reports: int = field(default=0, init=False)
    """
    How many results were reported, for :attr:`throttle`.
    """

    rules: Dict[Tuple[Body, Body], RuleDistances] = field(
        default_factory=dict, init=False
    )
    """
    The distances of the rule of each pair reported since the collision matrix or the
    world's model last changed, so that a pair checked every tick looks its rule up
    once, as the collision manager's own cache does.
    """

    pairs: Dict[Tuple[Body, Body, float, float], CollisionPair] = field(
        default_factory=dict, init=False
    )
    """
    The published pair of each body pair and its rule's distances since the collision
    matrix or the world's model last changed, so that the results of a run, which every
    recorded frame keeps, share their pairs.
    """

    newest: Tuple[ClassifiedContact, ...] = field(default=(), init=False)
    """
    The contacts of the newest result kept.
    """

    revision: int = field(default=0, init=False)
    """
    Grows with every result kept.
    """

    published_revision: int = field(default=0, init=False)
    """
    The revision :attr:`document` was built from.
    """

    document: CollisionChecks = field(
        default_factory=lambda: CollisionChecks(
            marker_namespaces=[
                namespace.value for namespace in CollisionMarkerNamespace
            ]
        ),
        init=False,
    )
    """
    The newest checks as published.
    """

    lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    """
    Guards the results and the document.
    """

    def __eq__(self, other: object) -> bool:
        """
        Boards are told apart by identity, since the collision manager finds the
        consumer it removes by equality and CRAM's consumers compare their manager.
        """
        return self is other

    def __hash__(self) -> int:
        return id(self)

    def watch(self, world: World) -> None:
        """
        Receive the results of a world's collision checks instead of the ones of the
        world watched so far, dropping what that world reported.

        :param world: The world.
        """
        self.stop()
        with self.lock:
            had_checks = bool(self.newest)
            self.newest = ()
            if had_checks:
                self.revision += 1
        self.world = world
        world.collision_manager.add_collision_consumer(consumer=self)

    def stop(self) -> None:
        """
        Stop receiving the watched world's results.
        """
        if self.world is None:
            return
        collision_manager = self.world.collision_manager
        if self in collision_manager.collision_consumers:
            collision_manager.remove_collision_consumer(consumer=self)
        self.world = None

    def is_watching(self) -> bool:
        """
        :return: Whether a world reports its collision checks to the board.
        """
        return self.world is not None

    # %% collision consumer

    def on_compute_collisions(self, collision_results: CollisionCheckingResult):
        self.reports += 1
        if self.reports % self.throttle != 0:
            return
        contacts = tuple(
            ClassifiedContact.of_contact(contact, self.rule_of(contact))
            for contact in collision_results.contacts
        )
        with self.lock:
            self.newest = contacts
            self.revision += 1
        self.change_listener()

    def on_world_model_update(self, world: World):
        self.rules = {}
        self.pairs = {}

    def on_collision_matrix_update(self):
        self.rules = {}
        self.pairs = {}

    def rule_of(self, contact: ClosestPoints) -> RuleDistances:
        """
        :param contact: The closest points of a pair.
        :return: The distances of the pair's rule.
        """
        pair = (contact.body_a, contact.body_b)
        rule = self.rules.get(pair)
        if rule is None:
            rule = RuleDistances.of_pair(self.collision_manager, *pair)
            self.rules[pair] = rule
        return rule

    # %% publishing

    def refresh(self, keys: BodyKeys) -> CollisionChecks:
        """
        Publish the newest result if it is not published yet.

        :param keys: Gives each body its key.
        :return: The newest checks as published.
        """
        with self.lock:
            if self.revision == self.published_revision:
                return self.document
            revision, contacts = self.revision, self.newest
            version = self.document.version
        document = CollisionCheckDocument.of_contacts(
            contacts, lambda contact: self.pair_of(contact, keys), version + 1
        )
        with self.lock:
            self.published_revision = revision
            self.document = document
            return document

    def pair_of(self, contact: ClassifiedContact, keys: BodyKeys) -> CollisionPair:
        """
        :param contact: A contact of a result being published.
        :param keys: Gives each body its key.
        :return: The published pair of its bodies and rule, the one published before
            while the collision matrix and the model stayed the same.
        """
        identity = (
            contact.body_a,
            contact.body_b,
            contact.violated_distance,
            contact.buffer_zone_distance,
        )
        pair = self.pairs.get(identity)
        if pair is None:
            pair = contact.pair(keys)
            self.pairs[identity] = pair
        return pair

    def current(self) -> CollisionChecks:
        """
        :return: The newest checks as published.
        """
        with self.lock:
            return self.document


@dataclass(frozen=True)
class CollisionCheckDocument:
    """
    Builds the document of one result.
    """

    @staticmethod
    def of_contacts(
        contacts: Tuple[ClassifiedContact, ...],
        pair_of: Callable[[ClassifiedContact], CollisionPair],
        version: int,
    ) -> CollisionChecks:
        """
        :param contacts: The contacts of the result.
        :param pair_of: Gives each contact its published pair.
        :param version: The document's version.
        :return: The document, with each pair and rule once.
        """
        pairs: List[CollisionPair] = []
        positions: Dict[CollisionPairIdentity, int] = {}
        checks: List[CollisionCheck] = []
        for contact in contacts:
            pair = pair_of(contact)
            identity = pair.identity()
            if identity not in positions:
                positions[identity] = len(pairs)
                pairs.append(pair)
            checks.append(contact.check(positions[identity]))
        return CollisionChecks(
            version=version,
            pairs=pairs,
            checks=checks,
            marker_namespaces=[
                namespace.value for namespace in CollisionMarkerNamespace
            ],
        )
