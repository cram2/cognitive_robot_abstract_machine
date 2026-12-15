"""
Objects that hold other objects put into them from above, such as a tote: where inside
one an object fits, how high above its rim it is let go, and the objects resting inside
it, which move with it.

A container is read from its collision shapes alone: the shapes in the lowest part of
its height are its floor, every other shape (a wall, a rail across its top) keeps the
objects put into it, and the gripper letting go of them, away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from typing_extensions import Iterator, List, Optional, Tuple

from cramera_bridge.plans.object_bodies import ObjectBodies
from cramph.world_modification_nodes import MoveBranch
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

# %% the shape of a container


@dataclass(frozen=True, eq=False)
class ShapeBox:
    """
    The box around one collision shape of a container, in the container's own frame; the
    shapes of every body of the container count, see :class:`ObjectBodies`.
    """

    low: np.ndarray
    """
    The box's lowest corner.
    """

    high: np.ndarray
    """
    The box's highest corner.
    """

    def overlaps(self, low: np.ndarray, high: np.ndarray) -> bool:
        """
        :param low: The lowest corner of a rectangle on the floor, x and y.
        :param high: Its highest corner.
        :return: Whether the box reaches over the rectangle, seen from above.
        """
        return bool(np.all(low < self.high[:2]) and np.all(high > self.low[:2]))

    def covers(self, low: np.ndarray, high: np.ndarray) -> bool:
        """
        :param low: The lowest corner of a rectangle on the floor, x and y.
        :param high: Its highest corner.
        :return: Whether the box reaches over all of the rectangle, seen from above.
        """
        return bool(np.all(low >= self.low[:2]) and np.all(high <= self.high[:2]))


@dataclass(frozen=True)
class ContainerInterior:
    """
    The inside of a container, read from its collision shapes.
    """

    container: Body
    """
    The container.
    """

    floor_share: float = 0.25
    """
    Which share of the container's height, from its bottom, its floor shapes end in.
    """

    @cached_property
    def shape_boxes(self) -> List[ShapeBox]:
        """
        The box around each collision shape, in the container's own frame, read once.
        """
        return [
            ShapeBox(
                low=np.array([box.min_x, box.min_y, box.min_z], dtype=float),
                high=np.array([box.max_x, box.max_y, box.max_z], dtype=float),
            )
            for box in ObjectBodies(self.container).boxes_in_frame(self.container)
        ]

    def extent(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        :return: The lowest and the highest corner of the box around all its shapes,
            in its own frame.
        """
        boxes = self.shape_boxes
        return (
            np.min([box.low for box in boxes], axis=0),
            np.max([box.high for box in boxes], axis=0),
        )

    def floor_ceiling(self) -> float:
        """
        :return: The height, in the container's own frame, below which its floor
            shapes end: :attr:`floor_share` of its height above its bottom.
        """
        low, high = self.extent()
        return float(low[2] + self.floor_share * (high[2] - low[2]))

    def floor(self) -> List[ShapeBox]:
        """
        :return: The shapes objects put into the container rest on: those ending below
            its :meth:`floor_ceiling`.
        """
        ceiling = self.floor_ceiling()
        return [box for box in self.shape_boxes if box.high[2] <= ceiling]

    def walls(self) -> List[ShapeBox]:
        """
        :return: The shapes keeping what is put into the container in: every shape
            reaching above its :meth:`floor_ceiling`.
        """
        ceiling = self.floor_ceiling()
        return [box for box in self.shape_boxes if box.high[2] > ceiling]

    def holds_things(self) -> bool:
        """
        :return: Whether the container has a floor to rest things on and walls to keep
            them in.
        """
        return bool(self.floor()) and bool(self.walls())

    def floor_height(self, low: np.ndarray, high: np.ndarray) -> Optional[float]:
        """
        :param low: The lowest corner of an object's footprint, x and y in the
            container's frame.
        :param high: Its highest corner.
        :return: The height, in the container's frame, of the top of the floor below
            the footprint, or None where no floor shape lies below all of it.
        """
        below = [box for box in self.floor() if box.overlaps(low, high)]
        if not any(box.covers(low, high) for box in below):
            return None
        return float(max(box.high[2] for box in below))

    def is_clear(self, low: np.ndarray, high: np.ndarray, clearance: float) -> bool:
        """
        :param low: The lowest corner of an object's footprint, x and y in the
            container's frame.
        :param high: Its highest corner.
        :param clearance: How far the object keeps from the walls.
        :return: Whether no wall reaches over the footprint grown by the clearance, so
            an object let go over it falls onto the floor.
        """
        return not any(
            wall.overlaps(low - clearance, high + clearance) for wall in self.walls()
        )

    def contains(self, position: np.ndarray, margin: float = 0.01) -> bool:
        """
        :param position: A point in the container's own frame.
        :param margin: How far, in metres, the point may lie outside.
        :return: Whether it lies inside the box around the container's shapes, above
            its floor's lowest point.
        """
        low, high = self.extent()
        return bool(
            np.all(position >= low - margin) and np.all(position <= high + margin)
        )

    def candidate_points(
        self, step: float, low: np.ndarray, high: np.ndarray, clearance: float
    ) -> Iterator[Tuple[float, float]]:
        """
        :param step: How far apart, in metres, the points of a grid over the container
            lie.
        :param low: The lowest corner of an object's footprint, x and y relative to its
            origin.
        :param high: Its highest corner.
        :param clearance: How far the object keeps from the walls.
        :return: Where in the container's frame the object's origin may stand: the
            points of a grid over its footprint, and those that put the object flush
            against a wall at the clearance, so objects pack tight where the grid
            misses a narrow gap.
        """
        extent_low, extent_high = self.extent()
        nudge = 1e-6
        axes = []
        for axis in (0, 1):
            points = set(
                np.round(
                    np.arange(extent_low[axis], extent_high[axis] + step / 2, step), 6
                )
            )
            for wall in self.walls():
                points.add(round(wall.low[axis] - high[axis] - clearance - nudge, 6))
                points.add(round(wall.high[axis] - low[axis] + clearance + nudge, 6))
            axes.append(sorted(points))
        for x in axes[0]:
            for y in axes[1]:
                yield float(x), float(y)


# %% an object put inside


@dataclass(frozen=True)
class ContainedObject:
    """
    An object as it stands in a container's frame, keeping its own orientation or turned
    about the container's z-axis.
    """

    body: Body
    """
    The object.
    """

    container: Body
    """
    The container.
    """

    turn: float = 0.0
    """
    How far, in radians, the object is turned about the container's z-axis from how it
    stands now.
    """

    def container_T_body(self) -> np.ndarray:
        """
        :return: Where the object stands in the container's frame now, turned by
            :attr:`turn` about its own origin.
        """
        container_T_body = self.body._world.compute_forward_kinematics_np(
            root=self.container, tip=self.body
        )
        container_T_body[:3, :3] = turn_about_z(self.turn) @ container_T_body[:3, :3]
        return container_T_body

    def corners(self) -> np.ndarray:
        """
        :return: The corners of the box around the object's collision shapes in its own
            frame, turned as the object is turned in the container's frame, relative to
            the object's origin.
        """
        return self.turned_corners

    @cached_property
    def interior(self) -> ContainerInterior:
        """
        The container's inside.
        """
        return ContainerInterior(self.container)

    @cached_property
    def turned_corners(self) -> np.ndarray:
        """
        The corners :meth:`corners` gives, read once.
        """
        box = ObjectBodies(self.body).boxes_in_frame(self.body).bounding_box()
        rotation = self.container_T_body()[:3, :3]
        corners = np.array(
            [
                [x, y, z]
                for x in (box.min_x, box.max_x)
                for y in (box.min_y, box.max_y)
                for z in (box.min_z, box.max_z)
            ],
            dtype=float,
        )
        return corners @ rotation.T

    def footprint(self, x: float, y: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        :param x: Where the object's origin stands, in the container's frame.
        :param y: Where the object's origin stands, in the container's frame.
        :return: The lowest and highest corner of the object's footprint there.
        """
        corners = self.corners()
        origin = np.array([x, y])
        return origin + corners[:, :2].min(axis=0), origin + corners[:, :2].max(axis=0)

    def bottom_offset(self) -> float:
        """
        :return: How far the object's origin lies above its lowest point, in the
            container's frame.
        """
        return -float(self.corners()[:, 2].min())

    def resting_height(self, x: float, y: float) -> Optional[float]:
        """
        :param x: Where the object's origin stands, in the container's frame.
        :param y: Where the object's origin stands, in the container's frame.
        :return: The height of its origin, in the container's frame, resting on the
            floor there; None where no floor lies below all of it.
        """
        floor = self.interior.floor_height(*self.footprint(x, y))
        return None if floor is None else floor + self.bottom_offset()

    def resting(self) -> np.ndarray:
        """
        :return: Where the object comes to rest in the container's frame, fallen
            straight down from where it stands now onto the floor below it; where it
            stands, when no floor lies below all of it.
        """
        container_T_body = self.container_T_body()
        height = self.resting_height(*container_T_body[:2, 3])
        if height is not None:
            container_T_body[2, 3] = height
        return container_T_body


# %% the objects inside


@dataclass(frozen=True)
class ContainerContents:
    """
    The objects of a world resting inside containers, which move with them.
    """

    world: World
    """
    The world.
    """

    def put_in(self, body: Body, container: Body) -> None:
        """
        Let an object let go above a container fall onto the floor below it, and hang
        it from the container from then on, so it moves with the container: a world
        without physics, where nothing falls and nothing is carried by contact.

        :param body: The object, free below the world's root.
        :param container: The container.
        """
        resting = ContainedObject(body=body, container=container).resting()
        self.world.move_branch(branch_root=body, new_parent=container)
        body.parent_connection.origin = HomogeneousTransformationMatrix3Dimensional(
            resting, reference_frame=container
        )

    def let_contact_carry(self) -> None:
        """
        Put every graspable object hanging from another object back under the world's
        root where it stands, as a physics run needs it: free, so the container carries
        it by contact.
        """
        graspable_bodies = {
            graspable.root
            for graspable in self.world.get_semantic_annotations_by_type(semantic_annotation_type=IsGraspable)
        }
        for body in graspable_bodies:
            if body.parent_connection.parent in graspable_bodies:
                self.world.move_branch(branch_root=body, new_parent=self.world.root)


@dataclass(eq=False, repr=False, kw_only=True)
class SettleIntoContainer(MoveBranch):
    """
    Lets an object a place let go above a container fall onto the container's floor and
    hangs it from the container, when it starts, see :meth:`ContainerContents.put_in`:
    in a run without physics, where nothing falls and nothing is carried by contact.
    """

    def on_start(self) -> None:
        ContainerContents(self.context.world).put_in(self.branch_root, self.new_parent)


def distance_on_floor(first: np.ndarray, second: np.ndarray) -> float:
    """
    :return: How far apart two points lie, seen from above.
    """
    return math.dist(first[:2], second[:2])


def turn_about_z(angle: float) -> np.ndarray:
    """
    :param angle: An angle in radians.
    :return: The rotation by the angle about the z-axis.
    """
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
