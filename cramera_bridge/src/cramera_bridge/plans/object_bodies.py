"""
The bodies an object of a plan is made of: a library model may have several links fixed
to its root, such as a tote whose floor is a link of its own and whose walls are another.
The object is all of them, while what rests in it or hangs from it free to move, such as
the parts put into a tote, is not.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import List

from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
)
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)


@dataclass(frozen=True)
class ObjectBodies:
    """
    The bodies of one object: its root and every body fixed to it.
    """

    root: Body
    """
    The object's root body, the one a plan names it by.
    """

    def own(self) -> List[Body]:
        """
        :return: The root and every body below it joined to it by fixed connections
            alone, root first.
        """
        bodies: List[Body] = []
        pending: List[KinematicStructureEntity] = [self.root]
        while pending:
            entity = pending.pop(0)
            if isinstance(entity, Body):
                bodies.append(entity)
            pending.extend(
                child
                for child in entity.child_kinematic_structure_entities
                if isinstance(child.parent_connection, FixedConnection)
            )
        return bodies

    def with_collision(self) -> List[Body]:
        """
        :return: The bodies of :meth:`own` that have collision shapes.
        """
        return [body for body in self.own() if body.has_collision()]

    def has_collision(self) -> bool:
        """
        :return: Whether any of the object's bodies has collision shapes.
        """
        return bool(self.with_collision())

    def boxes_in_frame(self, frame: KinematicStructureEntity) -> BoundingBoxCollection:
        """
        :param frame: The frame to express the boxes in.
        :return: The box around each collision shape of every body of the object.
        """
        return BoundingBoxCollection.merge_all(
            collections=(
                body.collision.bounding_box_collection_in_frame(reference_frame=frame)
                for body in self.with_collision()
            ),
            reference_frame=frame,
        )
