"""
Reading ProcTHOR houses into worlds.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing_extensions import assert_never, Any, Self

import numpy as np
from sqlalchemy import select
from sqlalchemy.exc import NoResultFound, MultipleResultsFound
from sqlalchemy.orm import Session

from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from semantic_digital_twin.adapters.procthor.exceptions import (
    ProcthorDoorWallNotFound,
    UnpairedProcthorWalls,
)
from semantic_digital_twin.specifications.connections import (
    ScrewAxisConnectionSpecification,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.datastructures.variables import SpatialVariables

from semantic_digital_twin.semantic_annotations.position_descriptions import (
    SemanticPositionDescription,
    HorizontalSemanticDirection,
    VerticalSemanticDirection,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Room,
    Floor,
    Handle,
    Door,
    DoubleDoor,
    Wall,
    Kitchen,
    Bedroom,
    Bathroom,
    LivingRoom,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Scale
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world_source import WorldSource


@dataclass(kw_only=True)
class ProcthorDoor:
    """
    Processes a door dictionary from Procthor, extracting the door's hole polygon and computing its scale and
    transformation matrix relative to the parent wall's horizontal center.
    """

    door_dict: dict
    """
    Dictionary representing a door from Procthors' JSON format
    """

    parent_wall_width: float
    """
    Width of the parent wall, since we define the door relative to the wall's horizontal center.
    """

    world_T_parent_wall: HomogeneousTransformationMatrix3Dimensional
    """
    Transformation matrix from world root to the parent wall's origin.
    """

    thickness: float = 0.02
    """
    Thickness of the door, since the door dictionary only provides a 2d polygon.
    """

    name: str = field(init=False)
    """
    Name of the door, constructed from the assetId and room numbers.
    """

    min_x: float = field(init=False)
    """
    Minimum x-coordinate of the door's hole polygon.
    """

    min_y: float = field(init=False)
    """
    Minimum y-coordinate of the door's hole polygon.
    """

    max_x: float = field(init=False)
    """
    Maximum x-coordinate of the door's hole polygon.
    """

    max_y: float = field(init=False)
    """
    Maximum y-coordinate of the door's hole polygon.
    """

    def __post_init__(self):
        """
        Extracts the hole polygon, and preprocesses the name and min/max coordinates of the door's hole polygon.
        """
        asset_id = self.door_dict["assetId"]
        room_numbers = self.door_dict["id"].split("|")[1:]

        self.name = f"{asset_id}_room{room_numbers[0]}_room{room_numbers[1]}"

        hole_polygon = self.door_dict["holePolygon"]

        x0, y0 = float(hole_polygon[0]["x"]), float(hole_polygon[0]["y"])
        x1, y1 = float(hole_polygon[1]["x"]), float(hole_polygon[1]["y"])

        self.x_min, self.x_max = (x0, x1) if x0 <= x1 else (x1, x0)
        self.y_min, self.y_max = (y0, y1) if y0 <= y1 else (y1, y0)

    @cached_property
    def scale(self) -> Scale:
        """
        Computes the door scale from the door's hole polygon. Converts the scale from Unity's left-handed Y-up, Z-forward
        convention to the semantic digital twin's right-handed Z-up, X-forward convention.

        :return: Scale representing the door's geometry.
        """
        width = self.x_max - self.x_min
        height = self.y_max - self.y_min
        return Scale(x=self.thickness, y=width, z=height)

    @cached_property
    def wall_T_door(self) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Computes the door position from the wall's horizontal center. Converts the Unity's left-handed Y-up, Z-forward
        convention to the semantic digital twin's right-handed Z-up, X-forward convention.

        :return: TransformationMatrix representing the door's transform from the wall's perspective.
        """
        # Door center origin expressed from the wall's horizontal center. Unity's wall origin is in one of the corners
        width_origin_wall_corner = 0.5 * (self.x_min + self.x_max)
        height_origin_center = 0.5 * (self.y_min + self.y_max)
        width_origin_center = width_origin_wall_corner - 0.5 * self.parent_wall_width

        # In unity, doors are defined as holes in the wall, so we express them as children of walls.
        # This means we just need to translate them, and can assume no rotation
        return HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
            point=Point3Dimensional(0, -width_origin_center, height_origin_center)
        )

    def _add_double_door_to_world(self, *, world: World) -> DoubleDoor:
        """
        Parses the parameters according to the double door assumptions, and returns a double door factory.
        """
        one_door_scale = Scale(x=self.thickness, y=self.scale.y * 0.5, z=self.scale.z)
        x_direction: float = one_door_scale.x / 2
        y_direction: float = one_door_scale.y / 2
        handle_directions = [Vector3Dimensional.Y(), Vector3Dimensional.NEGATIVE_Y()]

        doors = []

        for index, direction in enumerate(handle_directions):
            single_door_name = f"{self.name}_{index}"

            horizontal_direction = (
                HorizontalSemanticDirection.RIGHT
                if np.allclose(direction, Vector3Dimensional.Y())
                else HorizontalSemanticDirection.LEFT
            )
            semantic_position = SemanticPositionDescription(
                horizontal_direction_chain=[
                    horizontal_direction,
                    HorizontalSemanticDirection.FULLY_CENTER,
                ],
                vertical_direction_chain=[VerticalSemanticDirection.FULLY_CENTER],
            )

            wall_T_door = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x_direction,
                y=(
                    (-y_direction)
                    if np.allclose(direction, Vector3Dimensional.Y())
                    else y_direction
                ),
            )
            world_T_door = self.world_T_parent_wall @ wall_T_door

            door = self._add_single_door_to_world(
                semantic_handle_position=semantic_position,
                world=world,
                name=single_door_name,
                scale=one_door_scale,
                world_T_door=world_T_door,
            )

            doors.append(door)

        double_door = DoubleDoor(
            name=PrefixedName(name=self.name),
            door_0=doors[0],
            door_1=doors[1],
        )
        with world.modify_world():
            world.add_semantic_annotation(semantic_annotation=double_door)
        return double_door

    def _add_single_door_to_world(
        self,
        *,
        semantic_handle_position: SemanticPositionDescription,
        world: World,
        name: str | None = None,
        scale: Scale | None = None,
        world_T_door: HomogeneousTransformationMatrix3Dimensional | None = None,
    ) -> Door:
        """
        Parses the parameters according to the single door assumptions, and returns a single door factory.
        """
        name = self.name if name is None else name
        scale = self.scale if scale is None else scale

        sampled_2d_point = semantic_handle_position.sample_point_from_event(
            event=scale.to_simple_event()
            .as_composite_set()
            .marginal(variables=SpatialVariables.yz)
        )
        door_T_handle = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=scale.x / 2, y=sampled_2d_point[0], z=sampled_2d_point[1]
        )

        world_T_door = world_T_door or self.world_T_parent_wall @ self.wall_T_door
        world_T_handle = world_T_door @ door_T_handle

        handle_name = f"{name}_handle"
        with world.modify_world():
            handle = Handle.create_with_new_body_in_world(
                name=handle_name,
                world=world,
                world_root_T_self=world_T_handle,
            )

            door = Door.create_with_new_body_in_world(
                name=name,
                world=world,
                scale=scale,
                world_root_T_self=world_T_door,
            )
            door.add(part=handle)

        door.mount_on_movable_joint(
            connection_specification=ScrewAxisConnectionSpecification(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Z()
                ),
            )
        )
        return door

    def add_to_world(self, *, world: World) -> Door | DoubleDoor:
        """
        Returns a Factory for the door, either a DoorFactory or a DoubleDoorFactory,
        depending on its name. If the door's name contains "double", it is treated as a double door.
        """

        if "double" in self.name.lower():
            return self._add_double_door_to_world(world=world)
        else:
            semantic_position = SemanticPositionDescription(
                horizontal_direction_chain=[
                    HorizontalSemanticDirection.RIGHT,
                    HorizontalSemanticDirection.FULLY_CENTER,
                ],
                vertical_direction_chain=[VerticalSemanticDirection.FULLY_CENTER],
            )
            return self._add_single_door_to_world(
                semantic_handle_position=semantic_position, world=world
            )


@dataclass(kw_only=True)
class ProcthorWall:
    """
    Processes a wall dictionary from Procthor, extracting the wall's polygon and computing its scale and
    transformation matrix. Its center will be at the horizontal center of its polygon, at height 0.
     It also processes any doors associated with the wall, creating ProcthorDoor instances for each door.
    The wall is defined by two polygons, one for each side of the physical wall, and the door is defined as a hole in
    the wall polygon.
    """

    wall_dicts: list[dict] = field(default_factory=list)
    """
    List of dictionaries, where each dictionary represents one wall polygon in procthor
    """

    door_dicts: list[dict] = field(default_factory=list)
    """
    List of dictionaries, where each dictionary represents one door hole in the wall polygon
    """

    wall_thickness: float = 0.02
    """
    Thickness of the wall, since the wall dictionary only provides a 2d polygon.
    """

    name: str = field(init=False)
    """
    Name of the wall, constructed from the corners of the wall polygon and the room numbers associated with the wall.
    """

    x_coords: list[float] = field(init=False)
    """
    List of unique X-coordinates of the wall polygon, extracted in order from the wall dictionary. 
    """

    y_coords: list[float] = field(init=False)
    """
    List of unique Y-coordinates of the wall polygon, extracted in order from the wall dictionary.
    """

    z_coords: list[float] = field(init=False)
    """
    List of unique Z-coordinates of the wall polygon, extracted in order from the wall dictionary.
    """

    delta_x: float = field(init=False)
    """
    Difference between the first and last X-coordinates of the wall polygon.
    """

    delta_z: float = field(init=False)
    """
    Difference between the first and last Z-coordinates of the wall polygon.
    """

    def __post_init__(self):
        """
        Processes the wall polygons and doors, extracting the min/max coordinates and computing the name of the wall.
        If no doors are present, it uses the first wall polygon as the reference for min/max coordinates.
        If doors are present, it uses the wall polygon that corresponds to the first door's 'wall0' reference.
         This is because the door hole is defined relative to that wall polygon and using the other wall would result
         in the hole being on the wrong side of the wall.
        """
        if self.door_dicts:
            used_wall = (
                self.wall_dicts[0]
                if self.wall_dicts[0]["id"] == self.door_dicts[0]["wall0"]
                else self.wall_dicts[1]
            )
        else:
            used_wall = self.wall_dicts[0]

        polygon = used_wall["polygon"]

        def unique_in_order(seq):
            return list(dict.fromkeys(seq))

        self.x_coords = unique_in_order(float(p["x"]) for p in polygon)
        self.y_coords = unique_in_order(float(p["y"]) for p in polygon)
        self.z_coords = unique_in_order(float(p["z"]) for p in polygon)

        # ProcTHOR wall polygons always have exactly four corners, and are perfectly vertical, so we have at
        # most two unique x and two unique z coordinates. If they line up perfectly, we may have only one unique
        # x or z coordinate, which is why we need to access -1 for generality.
        self.delta_x, self.delta_z = (
            self.x_coords[0] - self.x_coords[-1],
            self.z_coords[0] - self.z_coords[-1],
        )

        room_numbers = [w["id"].split("|")[1] for w in self.wall_dicts]
        corners = used_wall["id"].split("|")[2:]
        self.name = f"wall_{corners[0]}_{corners[1]}_{corners[2]}_{corners[3]}_room{room_numbers[0]}_room{room_numbers[1]}"

    @cached_property
    def scale(self) -> Scale:
        """
        Computes the wall scale from the first wall polygon. Converts the scale from Unity's left-handed Y-up, Z-forward
        convention to the semantic digital twin's right-handed Z-up, X-forward convention.

        :return: Scale representing the wall's geometry.
        """
        width = math.hypot(self.delta_x, self.delta_z)
        min_y, max_y = min(self.y_coords), max(self.y_coords)

        height = max_y - min_y

        return Scale(x=self.wall_thickness, y=width, z=height)

    @cached_property
    def world_T_wall(self) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Computes the wall's world position matrix from the wall's x and z coordinates.
        Calculates the yaw angle using the atan2 function based on the wall's width and depth.
        The wall is artificially set to height=0, because
        1. as of now, procthor house floors have the same floor value at 0
        2. Since doors origins are in 3d center, positioning the door correctly at the floor given potentially varying
           wall heights is unnecessarily complex given the assumption stated in 1.
        """

        yaw = math.atan2(self.delta_z, -self.delta_x)
        x_center = (self.x_coords[0] + self.x_coords[-1]) * 0.5
        z_center = (self.z_coords[0] + self.z_coords[-1]) * 0.5

        world_T_wall = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=x_center, y=0, z=z_center, roll=0.0, pitch=yaw, yaw=0
        )

        return unity_to_semantic_digital_twin_transform(world_T_wall)

    def add_to_world(self, *, world: World) -> Wall:
        """
        Returns a World instance with this wall at its root.
        """
        with world.modify_world():
            wall = Wall.create_with_new_body_in_world(
                name=self.name,
                scale=self.scale,
                world=world,
                world_root_T_self=self.world_T_wall,
            )

        for door_dict in self.door_dicts:
            procthor_door = ProcthorDoor(
                door_dict=door_dict,
                parent_wall_width=self.scale.y,
                world_T_parent_wall=self.world_T_wall,
            )
            door = procthor_door.add_to_world(world=world)
            with world.modify_world():
                if isinstance(door, Door):
                    wall.add(part=door.entry_way)
                elif isinstance(door, DoubleDoor):
                    wall.add(part=door.door_0.entry_way)
                    wall.add(part=door.door_1.entry_way)
                else:
                    assert_never(door)

        return wall


@dataclass(kw_only=True)
class ProcthorRoom:
    """
    Processes a room dictionary from Procthor, extracting the room's floor polygon and computing its center.
    """

    room_dict: dict
    """
    Dictionary representing a room from Procthor's JSON format.
    """

    name: str = field(init=False)
    """
    Name of the room, constructed from the room type and room ID.
    """

    centered_polytope: list[Point3Dimensional] = field(init=False)
    """
    Polytope representing the room's floor polygon, centered around its local 0, 0, 0 coordinate
    """

    def __post_init__(self):
        """
        Extracts the room's floor polygon, computes its center, and constructs the centered polytope.
        """
        room_polytope = self.room_dict["floorPolygon"]

        polytope_length = len(room_polytope)
        coords = ((v["x"], v["y"], v["z"]) for v in room_polytope)
        x_coords, y_coords, z_coords = zip(*coords)
        self.x_center = sum(x_coords) / polytope_length
        self.y_center = sum(y_coords) / polytope_length
        self.z_center = sum(z_coords) / polytope_length

        self.centered_polytope = [
            Point3Dimensional(
                v["z"] - self.z_center,
                -(v["x"] - self.x_center),
                v["y"] - self.y_center,
            )
            for v in room_polytope
        ]

        room_id = self.room_dict["id"].split("|")[-1]
        self.name = f"{self.room_dict['roomType']}_{room_id}"

    @cached_property
    def world_T_room(self) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Computes the room's world transform
        """

        world_P_room = Point3Dimensional(self.z_center, -self.x_center, self.y_center)

        return HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
            point=world_P_room
        )

    def add_to_world(self, *, world: World):
        """
        Returns a World instance with this room as a Region at its root.
        """
        floor_name = f"{self.name}_floor"
        with world.modify_world():
            floor = Floor.create_with_new_body_from_polytope_in_world(
                name=floor_name,
                world=world,
                floor_polytope=self.centered_polytope,
                world_root_T_self=self.world_T_room,
            )
        room_name = PrefixedName(name=self.name)
        if "Bedroom" in self.name:
            room = Bedroom(name=room_name, floor=floor)
        elif "LivingRoom" in self.name:
            room = LivingRoom(name=room_name, floor=floor)
        elif "Kitchen" in self.name:
            room = Kitchen(name=room_name, floor=floor)
        elif "Bathroom" in self.name:
            room = Bathroom(name=room_name, floor=floor)
        else:
            assert_never(self.name)

        with world.modify_world():
            world.add_semantic_annotation(semantic_annotation=room)


@dataclass(kw_only=True)
class ProcthorObject:
    """
    Processes an object dictionary from Procthor, extracting the object's position and rotation,
    and computing its world transformation matrix. It also handles the import of child objects recursively.
    """

    object_dict: dict
    """
    Dictionary representing an object from Procthor's JSON format.
    """

    session: Session
    """
    SQLAlchemy session to interact with the database to import objects.
    """

    @cached_property
    def world_T_obj(self) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Computes the object's world transformation matrix from its position and rotation. Converts Unity's
        left-handed Y-up, Z-forward convention to the right-handed Z-up, X-forward convention.
        """
        obj_position = self.object_dict["position"]
        obj_rotation = self.object_dict["rotation"]
        world_T_obj = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=obj_position["x"],
            y=obj_position["y"],
            z=obj_position["z"],
            roll=math.radians(obj_rotation["x"]),
            pitch=math.radians(obj_rotation["y"]),
            yaw=math.radians(obj_rotation["z"]),
        )

        return HomogeneousTransformationMatrix3Dimensional(
            unity_to_semantic_digital_twin_transform(world_T_obj)
        )

    def get_world(self) -> World | None:
        """
        Returns a World instance with this object at its root, importing it from the database using its assetId.
        If the object has children, they are imported recursively and connected to the parent object.
        If the object cannot be found in the database, it's children are skipped as well.
        """
        asset_id = self.object_dict["assetId"]
        body_world: World = get_world_by_asset_id(self.session, asset_id=asset_id)

        if body_world is None:
            logging.error(
                f"Could not find asset {asset_id} in the database. Skipping object and its children."
            )
            return None

        with body_world.modify_world():
            for child in self.object_dict.get("children", {}):
                child_object = ProcthorObject(object_dict=child, session=self.session)
                world_T_child = child_object.world_T_obj
                child_world = child_object.get_world()
                if child_world is None:
                    continue
                obj_T_child = self.world_T_obj.inverse() @ world_T_child
                child_connection = FixedConnection(
                    parent=body_world.root,
                    child=child_world.root,
                    parent_T_connection_expression=obj_T_child,
                )
                body_world.merge_world(
                    other=child_world, root_connection=child_connection
                )

            return body_world


def unity_to_semantic_digital_twin_transform(
    unity_transform_matrix: HomogeneousTransformationMatrix3Dimensional,
) -> HomogeneousTransformationMatrix3Dimensional:
    """
    Convert a left-handed Y-up, Z-forward Unity transform to the right-handed Z-up, X-forward convention used in the
    semantic digital twin.

    :param unity_transform_matrix:  The transformation matrix in Unity coordinates.
    :return: TransformationMatrix in semantic digital twin coordinates.
    """

    unity_transform_matrix = unity_transform_matrix.to_np()

    permutation_matrix = np.array(
        [
            [0, 0, 1],
            [1, 0, 0],
            [0, 1, 0],
        ],
        dtype=float,
    )

    reflection_vector = np.diag([1, -1, 1])
    R = reflection_vector @ permutation_matrix
    conjugation_matrix = np.eye(4)
    conjugation_matrix[:3, :3] = R
    inverse_conjugation_matrix = conjugation_matrix.T

    unity_transform_matrix = np.asarray(unity_transform_matrix, float).reshape(4, 4)

    return HomogeneousTransformationMatrix3Dimensional(
        data=conjugation_matrix @ unity_transform_matrix @ inverse_conjugation_matrix
    )


@dataclass(kw_only=True)
class ProcTHORParser(WorldSource):
    """
    Parses a Procthor JSON file into a semantic digital twin World.
    """

    name: str
    """
    The name of the world that is extracted from the house."""

    house: dict[str, Any]
    """
    The house as JSON.
    """

    session: Session | None = field(default=None)
    """
    SQLAlchemy session to interact with the database to import objects.
    """

    @classmethod
    def from_file(cls, *, file_path: str, session: Session | None = None) -> Self:
        """
        :return: A parser for the ProcTHOR house in the JSON file, named after the file.
        """
        return cls(
            name=Path(file_path).stem, house=json.load(open(file_path)), session=session
        )

    def create_world(self) -> World:
        """
        :return: A world holding the house's rooms, walls and doors, and its objects if
            :attr:`session` is given to import them from.
        """

        house_name = self.name
        world = World(name=house_name)
        with world.modify_world():
            world_root = Body(name=PrefixedName(name=house_name))
            world.add_kinematic_structure_entity(kinematic_structure_entity=world_root)

        self.import_rooms(world=world, rooms=self.house["rooms"])

        if self.session is not None:
            self.import_objects(world=world, objects=self.house["objects"])
        else:
            logging.warning("No database session provided, skipping object import.")

        self.import_walls_and_doors(
            world=world, walls=self.house["walls"], doors=self.house["doors"]
        )

        return world

    @staticmethod
    def import_rooms(*, world: World, rooms: list[dict]) -> None:
        """
        Imports rooms from the Procthor JSON file into ProcthorRoom instances.

        :param world: The World instance to which the rooms will be added.
        :param rooms: List of room dictionaries from the Procthor JSON file.
        """
        for room in rooms:
            procthor_room = ProcthorRoom(room_dict=room)
            procthor_room.add_to_world(world=world)

    def import_objects(self, *, world: World, objects: list[dict]) -> None:
        """
        Imports objects from the Procthor JSON file into ProcthorObject instances.

        :param world: The World instance to which the objects will be added.
        :param objects: List of object dictionaries from the Procthor JSON file.
        """
        for index, obj in enumerate(objects):
            procthor_object = ProcthorObject(object_dict=obj, session=self.session)
            obj_world = procthor_object.get_world()
            if obj_world is None:
                continue
            obj_connection = FixedConnection(
                parent=world.root,
                child=obj_world.root,
                parent_T_connection_expression=procthor_object.world_T_obj,
            )
            world.merge_world(other=obj_world, root_connection=obj_connection)

    def import_walls_and_doors(
        self, *, world: World, walls: list[dict], doors: list[dict]
    ):
        """
        Imports walls from the Procthor JSON file into ProcthorWall instances.

        :param world: The World instance to which the walls will be added.
        :param walls: List of wall dictionaries from the Procthor JSON file.
        :param doors: List of door dictionaries from the Procthor JSON file.
        """
        procthor_walls = self._build_procthor_walls(walls=walls, doors=doors)

        for procthor_wall in procthor_walls:
            procthor_wall.add_to_world(world=world)

    @staticmethod
    def _build_procthor_wall_from_polygon(
        *,
        walls: list[dict],
    ) -> list[ProcthorWall]:
        """
        Groups walls by their polygon and creates ProcthorWall instances for each group.

        :param walls: List of walls without doors

        :return: List of ProcthorWall instances, each representing a pair of walls with the same polygon.
        :raises UnpairedProcthorWalls: If the number of walls is not even.
        """

        if len(walls) % 2 != 0:
            raise UnpairedProcthorWalls(wall_count=len(walls))

        def _polygon_key(poly):
            return frozenset((p["x"], p["y"], p["z"]) for p in poly)

        groups = {}
        for wall in walls:
            key = _polygon_key(wall.get("polygon", []))
            groups.setdefault(key, []).append(wall)

        procthor_walls = [
            ProcthorWall(wall_dicts=matched_walls) for matched_walls in groups.values()
        ]

        return procthor_walls

    @staticmethod
    def _build_procthor_wall_from_door(
        *, walls: list[dict], doors: list[dict]
    ) -> tuple[list[ProcthorWall], set[str]]:
        """
        Builds ProcthorWall instances from the provided walls and doors, associating each door with its corresponding walls.

        :param walls: List of wall dictionaries
        :param doors: List of door dictionaries

        :returns: Tuple containing a list of ProcthorWall instances and a set of used wall IDs.
        :raises ProcthorDoorWallNotFound: If a door refers to a wall that is not given.
        """
        walls_by_id = {wall["id"]: wall for wall in walls}
        used_wall_ids = set()
        procthor_walls = []

        for door in doors:
            wall_ids = [door.get("wall0"), door.get("wall1")]
            found_walls = []
            for wall_id in wall_ids:
                if wall_id not in walls_by_id:
                    raise ProcthorDoorWallNotFound(door_id=door["id"], wall_id=wall_id)
                found_walls.append(walls_by_id[wall_id])
                used_wall_ids.add(wall_id)

            procthor_walls.append(
                ProcthorWall(door_dicts=[door], wall_dicts=found_walls)
            )

        return procthor_walls, used_wall_ids

    def _build_procthor_walls(
        self, *, walls: list[dict], doors: list[dict]
    ) -> list[ProcthorWall]:
        """
        Builds ProcthorWall instances from the provided walls and doors.

        :param doors: List of door dictionaries
        :param walls: List of wall dictionaries

        :returns: List of ProcthorWall
        """

        procthor_walls, used_wall_ids = self._build_procthor_wall_from_door(
            walls=walls, doors=doors
        )
        remaining_walls = [wall for wall in walls if wall["id"] not in used_wall_ids]
        paired_walls = self._build_procthor_wall_from_polygon(walls=remaining_walls)

        procthor_walls.extend(paired_walls)

        return procthor_walls


def get_world_by_asset_id(session: Session, asset_id: str) -> World | None:
    """
    Queries the database for a WorldMapping with the given asset_id provided by the procthor file.
    """
    from semantic_digital_twin.orm.ormatic_interface import WorldMappingDAO

    asset_id = asset_id.lower()
    other_possible_name = "_".join(asset_id.split("_")[:-1])

    expr = select(WorldMappingDAO).where(WorldMappingDAO.name == asset_id)
    expr2 = select(WorldMappingDAO).where(WorldMappingDAO.name == other_possible_name)
    logging.info(f"Querying name: {asset_id}")
    try:
        world_mapping = session.scalars(expr).one()
    except (NoResultFound, MultipleResultsFound):
        try:
            logging.info(f"Querying name: {other_possible_name}")
            world_mapping = session.scalars(expr2).one()
        except (NoResultFound, MultipleResultsFound):
            world_mapping = None
            logging.warning(
                f"Could not find world with name {asset_id} or {other_possible_name}; Skipping."
            )

    return world_mapping.from_data_access_object() if world_mapping else None
