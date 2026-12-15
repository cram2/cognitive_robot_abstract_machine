"""
The bodies of an environment standing where a layout moved them, what each covers and
what it touches.
"""

from __future__ import annotations

import math

import pytest

from cramera_bridge.exceptions import UnknownLayoutBody
from cramera_bridge.scenes.bundle_world import BundleEnvironment
from cramera_bridge.scenes.layout import EnvironmentBody
from cramera_protocol.environment_layout import EnvironmentLayout, PlacedBody, Support
from cramera_protocol.geometry import FloorRectangle, Pose

from ..dataset.bundles import FURNISHED_ROOM_BUNDLE

# %% fixtures


def turned_about_z(*, x: float, y: float, angle: float) -> Pose:
    """
    :return: A pose on the floor at the point, turned about the vertical.
    """
    return Pose(x, y, 0.0, 0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2))


def chair_moved_to(pose: Pose) -> EnvironmentLayout:
    """
    :return: The room's layout with only its chair moved to the pose.
    """
    return EnvironmentLayout(
        environment="furnished_room",
        bodies=[
            PlacedBody(
                body="Seat__chair",
                original=turned_about_z(x=3.0, y=0.0, angle=0.0),
                pose=pose,
            )
        ],
    )


def room_body(environment: BundleEnvironment, name: str) -> EnvironmentBody:
    """
    :return: A body of the room's world the environment built last.
    """
    world = next(iter(environment.links.values()))._world
    return EnvironmentBody.from_name(world=world, bodies=environment.links, name=name)


def assert_pose_close(pose: Pose, expected: Pose) -> None:
    """
    Assert both poses agree to a tenth of a millimetre.
    """
    assert pose.to_json() == pytest.approx(expected.to_json(), abs=1e-4)


# %% layouts


def test_a_moved_body_stands_where_the_layout_put_it():
    pose = turned_about_z(x=2.0, y=1.5, angle=math.pi / 2)
    environment = BundleEnvironment(
        directory=FURNISHED_ROOM_BUNDLE, layout=chair_moved_to(pose)
    )
    environment.create_world()
    assert_pose_close(room_body(environment, "Seat__chair").world_pose(), pose)


def test_a_body_the_layout_does_not_name_stays_where_the_bundle_places_it():
    environment = BundleEnvironment(
        directory=FURNISHED_ROOM_BUNDLE,
        layout=chair_moved_to(turned_about_z(x=2.0, y=1.5, angle=0.0)),
    )
    environment.create_world()
    assert_pose_close(
        room_body(environment, "Table__table").world_pose(),
        turned_about_z(x=0.5, y=-1.0, angle=0.0),
    )


def test_a_layout_naming_a_body_the_environment_lacks_is_refused():
    layout = EnvironmentLayout(
        environment="furnished_room",
        bodies=[
            PlacedBody(
                body="Seat__gone",
                original=turned_about_z(x=0.0, y=0.0, angle=0.0),
                pose=turned_about_z(x=1.0, y=0.0, angle=0.0),
            )
        ],
    )
    with pytest.raises(UnknownLayoutBody):
        BundleEnvironment(directory=FURNISHED_ROOM_BUNDLE, layout=layout).create_world()


# %% geometry


def test_the_support_of_a_table_is_the_rectangle_it_covers_and_its_top():
    environment = BundleEnvironment(directory=FURNISHED_ROOM_BUNDLE)
    environment.create_world()
    support = room_body(environment, "Table__table").support()
    expected = Support(
        area=FloorRectangle(min_x=0.5, max_x=1.5, min_y=-1.0, max_y=1.0), top=0.8
    )
    assert support.area.to_json() == pytest.approx(expected.area.to_json())
    assert support.top == pytest.approx(expected.top)


def test_a_chair_on_the_floor_touches_the_floor_only():
    environment = BundleEnvironment(directory=FURNISHED_ROOM_BUNDLE)
    environment.create_world()
    touched = room_body(environment, "Seat__chair").touched_bodies()
    assert {body.name.name for body in touched} == {"Floor__floor"}


def test_a_chair_moved_into_the_wall_touches_it():
    environment = BundleEnvironment(directory=FURNISHED_ROOM_BUNDLE)
    environment.create_world()
    chair = room_body(environment, "Seat__chair")
    chair.place(turned_about_z(x=3.9, y=0.0, angle=0.0))
    assert {body.name.name for body in chair.touched_bodies()} == {
        "Floor__floor",
        "Wall__wall",
    }
