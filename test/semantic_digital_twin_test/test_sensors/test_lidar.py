from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest
from typing_extensions import Self

from semantic_digital_twin.adapters.sensors.lidar import (
    Lidar,
    LidarSource,
    SimulatedLidarSource,
)
from semantic_digital_twin.datastructures.lidar_reading import LidarReading
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.datastructures.scan_pattern import ScanPattern
from semantic_digital_twin.exceptions import InvalidScanPattern
from semantic_digital_twin.robots.exceptions import (
    MissingInputSourceError,
    UnexpectedInputSourceError,
)
from semantic_digital_twin.robots.input_source import SimulatedJointPositionSource
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.robots.robot_parts import Sensor
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)

# %% scan patterns and scene geometry shared by the cases below

WALL_THICKNESS = 0.5
"""
Extent of every wall box along the axis the beams travel.
"""

NEAR_WALL_DISTANCE = 0.5
"""
Distance from the lidar to the center of the wall used to exercise the minimum range.
"""

FAR_WALL_DISTANCE = 2.0
"""
Distance from the lidar to the center of the wall the beams are meant to find.
"""


def wall_surface_distance(wall_center_distance: float) -> float:
    """
    :param wall_center_distance: Distance from the lidar to the center of the wall.
    :return: Distance from the lidar to the wall surface facing it.
    """
    return wall_center_distance - WALL_THICKNESS / 2


def forward_beam_pattern(
    minimum_range: float = 0.0, maximum_range: float = 10.0
) -> ScanPattern:
    """
    :return: A pattern of a single beam along the lidar's forward axis.
    """
    return ScanPattern(
        minimum_angle=0.0,
        maximum_angle=0.0,
        angle_increment=np.pi / 4,
        minimum_range=minimum_range,
        maximum_range=maximum_range,
    )


@dataclass(eq=False, kw_only=True)
class BodyMountedLidar(Lidar):
    """
    A lidar mounted on a body that is already present in the world.
    """

    @classmethod
    def from_source(
        cls, *, robot_root: KinematicStructureEntity, source: LidarSource
    ) -> Self:
        return cls(root=robot_root, scan_pattern=forward_beam_pattern(), source=source)


@dataclass(kw_only=True)
class ConstantLidarSource(LidarSource):
    """
    A source that answers every request with the same prepared reading.
    """

    reading: LidarReading
    """
    The reading handed back on every call.
    """

    @property
    def has_reading(self) -> bool:
        return True

    def get_lidar_reading(self, *, lidar: Lidar) -> LidarReading:
        return self.reading


@dataclass(eq=False, kw_only=True)
class RobotCarryingLidar(MinimalRobot):
    """
    A robot whose only part is a lidar.
    """

    lidar: BodyMountedLidar
    """
    The lidar the robot carries.
    """


def forward_beam_reading(mount: Body) -> LidarReading:
    """
    :return: A reading of :func:`forward_beam_pattern` taken by a lidar on the given body.
    """
    return LidarReading(
        reference_frame=mount,
        scan_pattern=forward_beam_pattern(),
        ranges=np.array([FAR_WALL_DISTANCE]),
    )


def simulated_lidar(mount: Body, scan_pattern: ScanPattern) -> BodyMountedLidar:
    """
    :return: A lidar on the given body that measures the world it stands in.
    """
    return BodyMountedLidar(
        root=mount, scan_pattern=scan_pattern, source=SimulatedLidarSource()
    )


def world_with_walls(*wall_center_distances: float) -> tuple[World, Body]:
    """
    Builds a world holding the lidar's mount body at the origin and a wall box centered
    on the positive x axis at each given distance.

    :return: The world and the body the lidar is mounted on.
    """
    world = World.create_with_root_body(root_body_name="map")
    mount = Body(name=PrefixedName(name="lidar_mount"))
    with world.modify_world():
        world.add_body(body=mount)
        world.add_connection(connection=FixedConnection(parent=world.root, child=mount))
        for index, distance in enumerate(wall_center_distances):
            wall = Body(
                name=PrefixedName(name=f"wall_{index}"),
                collision=ShapeCollection(
                    shapes=[Box(scale=Scale(x=WALL_THICKNESS, y=2.0, z=2.0))]
                ),
            )
            world.add_body(body=wall)
            world.add_connection(
                connection=FixedConnection(
                    parent=world.root,
                    child=wall,
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=distance
                    ),
                )
            )
    return world, mount


# %% scan pattern


def test_beam_directions_cover_the_pattern_from_its_minimum_to_its_maximum_angle():
    pattern = ScanPattern(
        minimum_angle=-np.pi / 2,
        maximum_angle=np.pi / 2,
        angle_increment=np.pi / 4,
        minimum_range=0.0,
        maximum_range=10.0,
    )

    directions = pattern.beam_directions

    assert len(directions) == pattern.beam_count == 5
    assert np.allclose(directions[0], [0.0, -1.0, 0.0])
    assert np.allclose(directions[-1], [0.0, 1.0, 0.0])


def test_scan_pattern_rejects_a_non_positive_angle_increment():
    with pytest.raises(InvalidScanPattern):
        ScanPattern(
            minimum_angle=-np.pi / 2,
            maximum_angle=np.pi / 2,
            angle_increment=0.0,
            minimum_range=0.0,
            maximum_range=10.0,
        )


def test_scan_pattern_rejects_a_maximum_range_below_its_minimum_range():
    with pytest.raises(InvalidScanPattern):
        ScanPattern(
            minimum_angle=0.0,
            maximum_angle=0.0,
            angle_increment=np.pi / 4,
            minimum_range=5.0,
            maximum_range=1.0,
        )


# %% simulated source


def test_simulated_source_reports_the_distance_to_the_wall_surface():
    _, mount = world_with_walls(FAR_WALL_DISTANCE)
    lidar = simulated_lidar(mount, forward_beam_pattern())

    reading = lidar.get_lidar_reading()

    [distance] = reading.ranges
    assert distance == pytest.approx(wall_surface_distance(FAR_WALL_DISTANCE))


def test_simulated_source_reports_infinity_for_a_beam_that_hits_nothing():
    _, mount = world_with_walls(FAR_WALL_DISTANCE)
    backward_beam = ScanPattern(
        minimum_angle=np.pi,
        maximum_angle=np.pi,
        angle_increment=np.pi / 4,
        minimum_range=0.0,
        maximum_range=10.0,
    )
    lidar = simulated_lidar(mount, backward_beam)

    reading = lidar.get_lidar_reading()

    assert reading.ranges.tolist() == [math.inf]


def test_simulated_source_reports_the_surface_behind_a_wall_closer_than_its_minimum_range():
    _, mount = world_with_walls(NEAR_WALL_DISTANCE, FAR_WALL_DISTANCE)
    minimum_range = wall_surface_distance(NEAR_WALL_DISTANCE) + WALL_THICKNESS + 0.1
    lidar = simulated_lidar(mount, forward_beam_pattern(minimum_range=minimum_range))

    reading = lidar.get_lidar_reading()

    [distance] = reading.ranges
    assert distance == pytest.approx(wall_surface_distance(FAR_WALL_DISTANCE))


def test_simulated_source_reports_infinity_beyond_its_maximum_range():
    _, mount = world_with_walls(FAR_WALL_DISTANCE)
    lidar = simulated_lidar(
        mount,
        forward_beam_pattern(
            maximum_range=wall_surface_distance(FAR_WALL_DISTANCE) / 2
        ),
    )

    reading = lidar.get_lidar_reading()

    assert reading.ranges.tolist() == [math.inf]


def box_in_front_of_the_lidar() -> ShapeCollection:
    """
    :return: A box centered :data:`NEAR_WALL_DISTANCE` ahead of the body it belongs to,
        across the beam of a lidar mounted at that body's origin.
    """
    return ShapeCollection(
        shapes=[
            Box(
                origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=NEAR_WALL_DISTANCE
                ),
                scale=Scale(x=WALL_THICKNESS, y=2.0, z=2.0),
            )
        ]
    )


def carry_mount_on_robot_root(
    world: World, mount: Body, robot_root_collision: ShapeCollection | None = None
) -> Body:
    """
    Hangs the lidar's mount from a new robot root body fixed to the world root.

    :param robot_root_collision: The collision geometry of the robot root, none if not
        given.
    :return: The robot root.
    """
    robot_root = Body(
        name=PrefixedName(name="robot_root"),
        collision=(
            ShapeCollection() if robot_root_collision is None else robot_root_collision
        ),
    )
    with world.modify_world():
        world.add_body(body=robot_root)
        world.remove_connection(connection=mount.parent_connection)
        world.add_connection(
            connection=FixedConnection(parent=world.root, child=robot_root)
        )
        world.add_connection(connection=FixedConnection(parent=robot_root, child=mount))
    return robot_root


def add_box_in_front_of_the_lidar(
    world: World,
    parent: Body,
    name: str,
    connection_type: type[FixedConnection] | type[Connection6DoF],
) -> Body:
    """
    Adds a body holding :func:`box_in_front_of_the_lidar` at the origin of ``parent``.

    :return: The body.
    """
    box = Body(name=PrefixedName(name=name), collision=box_in_front_of_the_lidar())
    with world.modify_world():
        world.add_body(body=box)
        world.add_connection(
            connection=connection_type.create_with_dofs(
                world=world, parent=parent, child=box
            )
        )
    return box


def test_simulated_source_does_not_see_the_robot_carrying_it():
    world, mount = world_with_walls(FAR_WALL_DISTANCE)
    lidar = simulated_lidar(mount, forward_beam_pattern())
    robot_root = carry_mount_on_robot_root(
        world, mount, robot_root_collision=box_in_front_of_the_lidar()
    )
    with world.modify_world():
        world.add_semantic_annotation_recursively(
            semantic_annotation=RobotCarryingLidar(root=robot_root, lidar=lidar)
        )

    reading = lidar.get_lidar_reading()

    [distance] = reading.ranges
    assert distance == pytest.approx(wall_surface_distance(FAR_WALL_DISTANCE))


def test_simulated_source_sees_the_robot_beside_its_mount():
    world, mount = world_with_walls(FAR_WALL_DISTANCE)
    lidar = simulated_lidar(mount, forward_beam_pattern())
    robot_root = carry_mount_on_robot_root(world, mount)
    add_box_in_front_of_the_lidar(world, robot_root, "mast", FixedConnection)
    with world.modify_world():
        world.add_semantic_annotation_recursively(
            semantic_annotation=RobotCarryingLidar(root=robot_root, lidar=lidar)
        )

    reading = lidar.get_lidar_reading()

    [distance] = reading.ranges
    assert distance == pytest.approx(wall_surface_distance(NEAR_WALL_DISTANCE))


def test_simulated_source_sees_the_arm_of_the_robot_carrying_it():
    world, mount = world_with_walls(FAR_WALL_DISTANCE)
    lidar = simulated_lidar(mount, forward_beam_pattern())
    robot_root = carry_mount_on_robot_root(world, mount)
    add_box_in_front_of_the_lidar(world, robot_root, "arm", Connection6DoF)
    with world.modify_world():
        world.add_semantic_annotation_recursively(
            semantic_annotation=RobotCarryingLidar(root=robot_root, lidar=lidar)
        )

    reading = lidar.get_lidar_reading()

    [distance] = reading.ranges
    assert distance == pytest.approx(wall_surface_distance(NEAR_WALL_DISTANCE))


def test_simulated_source_sees_what_the_robot_carrying_it_holds():
    world, mount = world_with_walls(FAR_WALL_DISTANCE)
    lidar = simulated_lidar(mount, forward_beam_pattern())
    robot_root = carry_mount_on_robot_root(world, mount)
    gripper = Body(name=PrefixedName(name="gripper"))
    with world.modify_world():
        world.add_body(body=gripper)
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                world=world, parent=robot_root, child=gripper
            )
        )
    add_box_in_front_of_the_lidar(world, gripper, "held_box", FixedConnection)
    with world.modify_world():
        world.add_semantic_annotation_recursively(
            semantic_annotation=RobotCarryingLidar(root=robot_root, lidar=lidar)
        )

    reading = lidar.get_lidar_reading()

    [distance] = reading.ranges
    assert distance == pytest.approx(wall_surface_distance(NEAR_WALL_DISTANCE))


def test_simulated_source_sees_the_world_when_the_robot_root_is_the_world_root():
    world, mount = world_with_walls(FAR_WALL_DISTANCE)
    lidar = simulated_lidar(mount, forward_beam_pattern())
    with world.modify_world():
        world.add_semantic_annotation_recursively(
            semantic_annotation=RobotCarryingLidar(root=world.root, lidar=lidar)
        )

    reading = lidar.get_lidar_reading()

    [distance] = reading.ranges
    assert distance == pytest.approx(wall_surface_distance(FAR_WALL_DISTANCE))


def test_simulated_source_returns_one_range_per_beam():
    _, mount = world_with_walls(FAR_WALL_DISTANCE)
    pattern = ScanPattern(
        minimum_angle=-np.pi / 2,
        maximum_angle=np.pi / 2,
        angle_increment=np.pi / 8,
        minimum_range=0.0,
        maximum_range=10.0,
    )
    lidar = simulated_lidar(mount, pattern)

    reading = lidar.get_lidar_reading()

    assert len(reading.ranges) == pattern.beam_count


def test_simulated_source_measures_the_distances_a_reading_is_typed_to_hold():
    _, mount = world_with_walls(FAR_WALL_DISTANCE)
    lidar = simulated_lidar(mount, forward_beam_pattern())

    reading = lidar.get_lidar_reading()

    assert reading.ranges.dtype == np.float64


def test_simulated_source_expresses_its_beams_in_the_lidars_own_root():
    _, mount = world_with_walls(FAR_WALL_DISTANCE)
    lidar = simulated_lidar(mount, forward_beam_pattern())

    reading = lidar.get_lidar_reading()

    assert reading.reference_frame is mount


def test_simulated_source_reading_carries_the_lidars_scan_pattern():
    _, mount = world_with_walls(FAR_WALL_DISTANCE)
    lidar = simulated_lidar(mount, forward_beam_pattern())

    reading = lidar.get_lidar_reading()

    assert reading.scan_pattern is lidar.scan_pattern


# %% beams crossing a segment


def three_beam_pattern() -> ScanPattern:
    """
    :return: A pattern of three beams, pointing forward and an eighth turn to either side
        of it.
    """
    return ScanPattern(
        minimum_angle=-np.pi / 4,
        maximum_angle=np.pi / 4,
        angle_increment=np.pi / 4,
        minimum_range=0.0,
        maximum_range=10.0,
    )


def unobstructed_reading(mount: Body, scan_pattern: ScanPattern) -> LidarReading:
    """
    :return: A reading of the given pattern taken by a lidar on the given body, whose
        beams all hit nothing.
    """
    return LidarReading(
        reference_frame=mount,
        scan_pattern=scan_pattern,
        ranges=np.full(scan_pattern.beam_count, np.inf),
    )


def test_distances_to_segment_measure_along_the_beams_that_cross_it():
    _, mount = world_with_walls()
    reading = unobstructed_reading(mount, three_beam_pattern())

    distances = reading.distances_to_segment(
        start=Point3Dimensional(1, -0.5, 0, reference_frame=mount),
        end=Point3Dimensional(1, 0.5, 0, reference_frame=mount),
    )

    assert distances.tolist() == [math.inf, pytest.approx(1.0), math.inf]


def test_distances_to_segment_ignore_a_segment_behind_the_lidar():
    _, mount = world_with_walls()
    reading = unobstructed_reading(mount, three_beam_pattern())

    distances = reading.distances_to_segment(
        start=Point3Dimensional(-1, -0.5, 0, reference_frame=mount),
        end=Point3Dimensional(-1, 0.5, 0, reference_frame=mount),
    )

    assert distances.tolist() == [math.inf] * reading.scan_pattern.beam_count


def world_with_mount_at(mount_x: float, mount_yaw: float = 0.0) -> tuple[World, Body]:
    """
    :param mount_x: Where the lidar's mount body sits on the x axis of the world root.
    :param mount_yaw: How far the mount is turned about the z axis of the world root, in
        radians.
    :return: The world and the body the lidar is mounted on.
    """
    world = World.create_with_root_body(root_body_name="map")
    mount = Body(name=PrefixedName(name="lidar_mount"))
    with world.modify_world():
        world.add_body(body=mount)
        world.add_connection(
            connection=FixedConnection(
                parent=world.root,
                child=mount,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=mount_x, yaw=mount_yaw
                ),
            )
        )
    return world, mount


def test_distances_to_segment_are_measured_from_the_readings_frame():
    mount_x = 0.5
    world, mount = world_with_mount_at(mount_x)
    reading = unobstructed_reading(mount, forward_beam_pattern())
    segment_x = 2.0

    [distance] = reading.distances_to_segment(
        start=Point3Dimensional(segment_x, -0.5, 0, reference_frame=world.root),
        end=Point3Dimensional(segment_x, 0.5, 0, reference_frame=world.root),
    )

    assert distance == pytest.approx(segment_x - mount_x)


# %% points where the beams hit


def test_hit_points_lie_along_the_beams_in_the_world_root():
    mount_x = 0.5
    world, mount = world_with_mount_at(mount_x)
    reading = LidarReading(
        reference_frame=mount,
        scan_pattern=three_beam_pattern(),
        ranges=np.array([1.0, 2.0, 3.0]),
    )

    expected = (
        np.array([mount_x, 0.0, 0.0])
        + reading.scan_pattern.beam_directions * (reading.ranges[:, np.newaxis])
    )
    assert np.allclose(reading.root_P_hit_points, expected)


def test_hit_points_turn_with_the_mount():
    mount_x = 0.5
    _, mount = world_with_mount_at(mount_x, mount_yaw=np.pi / 2)
    beam_range = 2.0
    reading = LidarReading(
        reference_frame=mount,
        scan_pattern=forward_beam_pattern(),
        ranges=np.array([beam_range]),
    )

    assert np.allclose(reading.root_P_hit_points, [[mount_x, beam_range, 0.0]])


def test_hit_points_leave_out_beams_that_hit_nothing():
    _, mount = world_with_walls()
    reading = LidarReading(
        reference_frame=mount,
        scan_pattern=three_beam_pattern(),
        ranges=np.array([math.inf, 2.0, math.inf]),
    )

    assert np.allclose(reading.root_P_hit_points, [[2.0, 0.0, 0.0]])


# %% lidar robot part


def test_a_lidar_is_a_sensor():
    _, mount = world_with_walls()

    lidar = BodyMountedLidar(
        root=mount,
        scan_pattern=forward_beam_pattern(),
        source=ConstantLidarSource(reading=forward_beam_reading(mount)),
    )

    assert isinstance(lidar, Sensor)


def test_a_lidar_hands_back_the_reading_its_source_takes():
    _, mount = world_with_walls()
    reading = forward_beam_reading(mount)
    lidar = BodyMountedLidar(
        root=mount,
        scan_pattern=forward_beam_pattern(),
        source=ConstantLidarSource(reading=reading),
    )

    assert lidar.get_lidar_reading() is reading


def test_a_lidar_keeps_the_scan_pattern_it_was_built_with():
    _, mount = world_with_walls()
    pattern = forward_beam_pattern()

    lidar = BodyMountedLidar(
        root=mount,
        scan_pattern=pattern,
        source=ConstantLidarSource(reading=forward_beam_reading(mount)),
    )

    assert lidar.scan_pattern is pattern


# %% choosing where the readings come from


def test_a_lidar_is_built_where_its_own_class_mounts_it():
    _, mount = world_with_walls()

    lidar = BodyMountedLidar.from_simulated_source(robot_root=mount)

    assert lidar.root is mount
    assert lidar.scan_pattern == forward_beam_pattern()


def test_a_lidar_built_with_a_simulated_source_measures_the_world():
    _, mount = world_with_walls()

    lidar = BodyMountedLidar.from_simulated_source(robot_root=mount)

    assert isinstance(lidar.source, SimulatedLidarSource)


def test_a_lidar_annotated_from_a_robot_description_measures_the_world():
    _, mount = world_with_walls()

    lidar = BodyMountedLidar.setup_default_configuration_in_world_below_robot_root(
        robot_root=mount
    )

    assert isinstance(lidar.source, SimulatedLidarSource)


def test_a_lidar_is_not_read_from_a_source_of_another_kind():
    _, mount = world_with_walls()
    lidar = BodyMountedLidar.from_simulated_source(robot_root=mount)

    with pytest.raises(UnexpectedInputSourceError) as raised:
        lidar.use_source(source=SimulatedJointPositionSource())

    assert raised.value.expected_source_family is LidarSource


def test_a_lidar_that_was_not_told_where_its_readings_come_from_says_so():
    _, mount = world_with_walls()
    lidar = BodyMountedLidar(
        root=mount, scan_pattern=forward_beam_pattern(), source=None
    )

    with pytest.raises(MissingInputSourceError) as raised:
        lidar.get_lidar_reading()

    assert raised.value.robot_part is lidar
