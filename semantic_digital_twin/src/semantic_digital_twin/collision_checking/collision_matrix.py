"""
Collision checks between pairs of bodies, the collision matrix that collects them, and
the rules that build it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from itertools import combinations, product
from typing_extensions import TYPE_CHECKING, Self, Any


from krrood.adapters.json_serializer import (
    SubclassJSONSerializer,
    to_json,
    from_json,
)
from krrood.class_diagrams.attribute_introspector import DataclassOnlyIntrospector
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.collision_checking.collision_spheres import (
    CollisionSphere,
    SphereSubstitution,
)
from semantic_digital_twin.exceptions import (
    NegativeCollisionCheckingDistanceError,
    InvalidBodiesInCollisionCheckError,
    BodyHasNoGeometryError,
)
from semantic_digital_twin.world_description.world_entity import Body, WorldEntityWithID

if TYPE_CHECKING:
    from semantic_digital_twin.collision_checking.collision_groups import CollisionGroup
    from ..world import World


@dataclass(kw_only=True)
class CollisionCheck(SubclassJSONSerializer):
    """
    Represents a collision check between two bodies.
    """

    body_a: Body
    """
    First body in the collision check.
    """

    body_b: Body
    """
    Second body in the collision check.
    """

    distance: float | None = None
    """
    Minimum distance to check for collisions.
    """

    def copy_for_world(self, *, world: World) -> Self:
        """
        :return: This check between the bodies with the same ids in ``world``.
        """
        return CollisionCheck(
            body_a=world.get_world_entity_with_id_by_id(entity_id=self.body_a.id),
            body_b=world.get_world_entity_with_id_by_id(entity_id=self.body_b.id),
            distance=self.distance,
        )

    @classmethod
    def create_for_bodies_with_collision(
        cls, *, body_a: Body, body_b: Body, distance: float | None = None
    ) -> Self:
        """
        Creates a CollisionCheck instance for two bodies that are already known to have
        collision geometry, for example because they come from
        :attr:`World.bodies_with_collision`.

        Makes sure body_a and body_b are sorted properly.
        .. note:: Inspecting the geometry of a body builds a mesh of every collision
            shape, so a caller that covers every body pair would pay for it
            quadratically. Use :meth:`create_and_validate` where the bodies were not
            filtered yet.
        :param body_a: First body in the collision check.
        :param body_b: Second body in the collision check.
        :param distance: Minimum distance to check for collisions.
        :return: CollisionCheck instance with sorted bodies.
        """
        self = cls(body_a=body_a, body_b=body_b, distance=distance)
        if self.distance is not None and self.distance < 0:
            raise NegativeCollisionCheckingDistanceError(collision_check=self)

        if self.body_a == self.body_b:
            raise InvalidBodiesInCollisionCheckError(collision_check=self)
        self.sort_bodies()
        return self

    @classmethod
    def create_and_validate(
        cls, *, body_a: Body, body_b: Body, distance: float | None = None
    ) -> Self:
        """
        Creates a CollisionCheck instance and validates its properties, including that
        both bodies have collision geometry.

        Makes sure body_a and body_b are sorted properly.
        :param body_a: First body in the collision check.
        :param body_b: Second body in the collision check.
        :param distance: Minimum distance to check for collisions.
        :return: Validated CollisionCheck instance.
        """
        self = cls.create_for_bodies_with_collision(
            body_a=body_a, body_b=body_b, distance=distance
        )
        if not self.body_a.has_collision():
            raise BodyHasNoGeometryError(collision_check=self)

        if not self.body_b.has_collision():
            raise BodyHasNoGeometryError(collision_check=self)
        return self

    def __repr__(self):
        return f"{self.__class__.__name__}({self.body_a.name}, {self.body_b.name}, {self.distance})"

    def __hash__(self):
        return hash((self.body_a, self.body_b))

    def __eq__(self, other: CollisionCheck):
        return self.body_a == other.body_a and self.body_b == other.body_b

    def bodies(self) -> tuple[Body, Body]:
        return self.body_a, self.body_b

    def sort_bodies(self):
        if self.body_a.id > self.body_b.id:
            self.body_a, self.body_b = self.body_b, self.body_a

    def to_json(self, **kwargs) -> dict[str, Any]:
        return {
            **super().to_json(**kwargs),
            "body_a": to_json(self.body_a.id, **kwargs),
            "body_b": to_json(self.body_b.id, **kwargs),
            "distance": to_json(self.distance, **kwargs),
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        tracker = WorldEntityWithIDKwargsTracker.from_kwargs(from_json_kwargs=kwargs)
        return cls(
            body_a=tracker.get(key=from_json(data["body_a"])),
            body_b=tracker.get(key=from_json(data["body_b"])),
            distance=data["distance"],
        )


@dataclass(kw_only=True)
class CollisionMatrix:
    """
    Describes a matrix in sparse format by storing only unique pairs of bodies with
    collision checks.

    This is the input for collision checking algorithms.
    .. note:: CollisionRule objects are the intended way to modify collision matrices.
    """

    collision_checks: set[CollisionCheck] = field(default_factory=set)
    """
    Set of collision checks that should be performed.
    """

    sphere_substitutions: list[SphereSubstitution] = field(default_factory=list)
    """
    The spheres standing in for bodies, where a later substitution takes precedence over
    an earlier one.

    .. note:: A detector that cannot check spheres checks the exact shapes instead.
    """

    def __post_init__(self):
        self.sort_bodies()

    def find_spheres(
        self, *, body: Body, collision_check: CollisionCheck
    ) -> list[CollisionSphere]:
        """
        :param body: One of the two bodies of `collision_check`.
        :param collision_check: A check of this matrix.
        :return: The spheres standing in for `body` in this check, empty if it keeps its
            exact shape.
        """
        for substitution in reversed(self.sphere_substitutions):
            spheres = substitution.find_spheres(
                body=body, collision_check=collision_check
            )
            if spheres:
                return spheres
        return []

    def sort_bodies(self):
        for collision in self.collision_checks:
            collision.sort_bodies()

    def __hash__(self):
        return hash(id(self))

    def apply_buffer(self, *, buffer: float) -> None:
        """
        Widen the distance of every check that has one by ``buffer``.
        """
        self.collision_checks = {
            CollisionCheck(
                body_a=check.body_a,
                body_b=check.body_b,
                distance=check.distance + buffer
                if check.distance is not None
                else None,
            )
            for check in self.collision_checks
        }

    @classmethod
    def create_all_checks(cls, *, distance: float, world: World) -> Self:
        """
        :return: A matrix checking every pair of bodies with collision shapes in ``world``
            at ``distance``.
        """
        return CollisionMatrix(
            collision_checks={
                CollisionCheck(body_a=body_a, body_b=body_b, distance=distance)
                for body_a, body_b in combinations(world.bodies_with_collision, 2)
            }
        )

    def add_collision_checks(self, *, collision_checks: set[CollisionCheck]) -> None:
        """
        Adds collision checks to the matrix.

        A check for a body pair the matrix already contains replaces the distance of
        that pair.
        """
        self.collision_checks = (
            self.collision_checks - collision_checks
        ) | collision_checks

    def remove_collision_checks(self, *, collision_checks: set[CollisionCheck]) -> None:
        """
        Remove the checks of the given body pairs from the matrix.
        """
        self.collision_checks -= collision_checks

    def is_collision_groups_combination_checked(
        self, *, group_a: CollisionGroup, group_b: CollisionGroup
    ) -> bool:
        """
        Checks if any combination of bodies between groups is in the collision matrix.

        :param group_a: The first collision group.
        :param group_b: The second collision group.
        :return: True if any combination of bodies between the groups is in the
            collision matrix, False otherwise.
        """
        return any(
            CollisionCheck.create_and_validate(body_a=body_a, body_b=body_b)
            in self.collision_checks
            for body_a, body_b in product(group_a.bodies, group_b.bodies)
        )


@dataclass(kw_only=True)
class CollisionRule(ABC):
    """
    Base class for collision rules.

    They modify collision matrices by adding or removing collision checks.
    """

    _last_world_model_version: int = field(init=False, default=-1, compare=False)
    """
    Used to prevent updating the collision matrix when the world model has not changed.
    """

    @abstractmethod
    def apply_to_collision_matrix(self, *, collision_matrix: CollisionMatrix) -> None:
        """
        Modifies the collision matrix by adding or removing collision checks.
        """

    def is_up_to_date(self, *, world: World) -> bool:
        """
        Checks if the collision rule is up to date with the current state of the world.
        """
        return self._last_world_model_version == world._model_manager.version

    def update(self, *, world: World) -> None:
        """
        Updates the collision rule based on the current state of the world, if the world
        model has changed.

        :param world: The world used for updating
        """
        if self.is_up_to_date(world=world):
            return
        self._update(world=world)
        self._last_world_model_version = world._model_manager.version

    @abstractmethod
    def _update(self, *, world: World) -> None:
        """
        Specific update logic for the collision rule.

        :param world: The world used for updating.
        """


@dataclass(kw_only=True)
class MaxAvoidedCollisionsRule(ABC):
    """
    Base class for collision rules that define the maximum number of collisions that can
    be avoided for a given body.
    """

    @abstractmethod
    def get_max_avoided_collisions(self, *, body: Body) -> int | None:
        """
        :param body: The body for which to get the maximum number of collisions that can be avoided.
        :return: The maximum number of collisions that can be avoided for the given body, or None if no rule is defined for it.
        """


@dataclass(kw_only=True)
class DefaultMaxAvoidedCollisions(MaxAvoidedCollisionsRule):
    """
    Default implementation of MaxAvoidedCollisionsRule that sets the maximum number of
    avoided collisions to 1 for all bodies.
    """

    def get_max_avoided_collisions(self, *, body: Body) -> int | None:
        return 1


@dataclass(kw_only=True)
class MaxAvoidedCollisionsOverride(MaxAvoidedCollisionsRule, SubclassJSONSerializer):
    """
    Implementation of MaxAvoidedCollisionsRule that overrides the maximum number of
    avoided collisions for specific bodies.
    """

    value: int
    """
    Maximum number of avoided collisions for the given bodies.
    """

    bodies: set[Body]
    """
    Bodies for which the maximum number of avoided collisions is overridden.
    """

    def get_max_avoided_collisions(self, *, body: Body) -> int | None:
        if body not in self.bodies:
            return None
        return self.value

    def to_json(self, **kwargs) -> dict[str, Any]:
        return {
            **super().to_json(**kwargs),
            "value": self.value,
            "bodies": to_json(
                {b.id for b in self.bodies} if self.bodies else None, **kwargs
            ),
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        tracker = WorldEntityWithIDKwargsTracker.from_kwargs(from_json_kwargs=kwargs)
        body_subset_ids = from_json(data["bodies"], **kwargs)
        body_subset = None
        if body_subset_ids is not None:
            body_subset = {tracker.get(key=body_id) for body_id in body_subset_ids}
        return cls(value=data["value"], bodies=body_subset)
