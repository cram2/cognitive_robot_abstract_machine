"""
RoboCasa's kitchen layouts as their files state them, and the changes to their fixtures
that lower a kitchen's counters.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import yaml
from typing_extensions import Any

from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)
from semantic_digital_twin.adapters.robocasa_dataset.semantics import (
    RoboCasaKitchenApplianceCategory,
)

with robocasa_version_assertions_relaxed():
    from robocasa.models.scenes.scene_registry import LayoutType, get_layout_path


# %% the keys of a layout file


class RoboCasaLayoutKey(StrEnum):
    """
    The keys of a RoboCasa layout file that a :class:`RoboCasaLayout` reads.
    """

    NAME = "name"
    """
    A fixture's name, by which a fixture update refers to it.
    """

    TYPE = "type"
    """
    The kind of a fixture, such as a counter.
    """

    SIZE = "size"
    """
    A fixture's width, depth and height.
    """

    POSITION = "pos"
    """
    Where a fixture stands: along the wall, out from it and up.
    """

    STACK_HEIGHT = "stack_height"
    """
    How high the fixtures below a stacked fixture reach.
    """

    ROOM = "room"
    """
    The group of the walls, the floor and what hangs on the walls.
    """

    BOTTOM_ROW = "bottom_row"
    """
    The row of counters, sinks and stoves of a group.
    """

    TOP_ROW = "top_row"
    """
    The row of cabinets a group hangs on the wall, and the start of the name of every
    further such row.
    """


# %% a fixture of a layout


@dataclass(kw_only=True)
class RoboCasaLayoutFixture:
    """
    A fixture as a layout file lists it, with the entries of it a kitchen is lowered by.
    """

    name: str
    """
    The fixture's name, by which a fixture update refers to it.
    """

    group: str
    """
    The group of rows the fixture is listed in, such as the room.
    """

    row: str
    """
    The row of its group the fixture is listed in, such as the bottom row.
    """

    category: str
    """
    The kind of fixture, such as a counter.
    """

    size: list[float | None] | None = None
    """
    The fixture's width, depth and height, where the file states them; an unstated one
    is left to RoboCasa.
    """

    position: list[float | None] | None = None
    """
    Where the fixture stands along the wall, out from it and up, where the file states
    it; an unstated one is left to RoboCasa.
    """

    stack_height: float | None = None
    """
    How high the fixtures below this stacked fixture reach, if it is stacked.
    """

    @classmethod
    def from_json(
        cls, *, group: str, row: str, fixture: dict[str, Any]
    ) -> RoboCasaLayoutFixture:
        """
        :param group: The group the fixture is listed in.
        :param row: The row of the group the fixture is listed in.
        :param fixture: The fixture's entry in the layout file.
        :return: The fixture the entry states.
        """
        return cls(
            name=fixture[RoboCasaLayoutKey.NAME],
            group=group,
            row=row,
            category=fixture[RoboCasaLayoutKey.TYPE],
            size=fixture.get(RoboCasaLayoutKey.SIZE),
            position=fixture.get(RoboCasaLayoutKey.POSITION),
            stack_height=fixture.get(RoboCasaLayoutKey.STACK_HEIGHT),
        )

    @property
    def is_floor_standing(self) -> bool:
        """
        Whether the fixture stands on the floor, rather than being part of the room or
        hanging on a wall.
        """
        return self.group != RoboCasaLayoutKey.ROOM and not self.row.startswith(
            RoboCasaLayoutKey.TOP_ROW
        )

    def height_scaling_update(self, *, factor: float) -> dict[str, Any]:
        """
        :param factor: What to multiply each of the fixture's heights with.
        :return: The fixture update, in RoboCasa's format, that scales those of the
            fixture's size, position and stack height that state a height.
        """
        update = {}
        for key, value in (
            (RoboCasaLayoutKey.SIZE, self.size),
            (RoboCasaLayoutKey.POSITION, self.position),
        ):
            if value is not None and value[2] is not None:
                update[key] = [value[0], value[1], value[2] * factor]
        if self.stack_height is not None:
            update[RoboCasaLayoutKey.STACK_HEIGHT] = self.stack_height * factor
        return update


# %% the layout


@dataclass(kw_only=True)
class RoboCasaLayout:
    """
    A RoboCasa kitchen layout, as its file states it.
    """

    fixtures: list[RoboCasaLayoutFixture]
    """
    Every fixture the layout lists, in every row of every group.
    """

    @classmethod
    def from_layout_type(cls, *, layout: LayoutType) -> RoboCasaLayout:
        """
        :param layout: One of RoboCasa's layouts.
        :return: That layout, read from RoboCasa's file of it.
        """
        with open(get_layout_path(layout)) as layout_file:
            return cls.from_json(configuration=yaml.safe_load(layout_file))

    @classmethod
    def from_json(cls, *, configuration: dict[str, Any]) -> RoboCasaLayout:
        """
        :param configuration: A layout file's content: groups of rows of fixtures,
            beside the entries that place a group.
        :return: The layout the content states.
        """
        return cls(
            fixtures=[
                RoboCasaLayoutFixture.from_json(
                    group=group_name, row=row_name, fixture=fixture
                )
                for group_name, group in configuration.items()
                if isinstance(group, dict)
                for row_name, row in group.items()
                if isinstance(row, list)
                for fixture in row
                if isinstance(fixture, dict)
            ]
        )

    @property
    def floor_standing_fixtures(self) -> list[RoboCasaLayoutFixture]:
        """
        The fixtures standing on the floor.
        """
        return [fixture for fixture in self.fixtures if fixture.is_floor_standing]

    @property
    def counter_height(self) -> float:
        """
        How high the kitchen's lowest counters stand, those it is worked at; a bar or
        an island may stand higher.
        """
        return min(
            fixture.size[2]
            for fixture in self.floor_standing_fixtures
            if fixture.category == RoboCasaKitchenApplianceCategory.COUNTER
        )

    def fixture_updates_for_counter_height(
        self, *, counter_height: float
    ) -> dict[str, dict[str, Any]]:
        """
        :param counter_height: How high the lowest counters are to stand.
        :return: The fixture updates, by fixture name, that scale every height of the
            :attr:`floor_standing_fixtures` by the same factor, so that the lowest
            counters stand ``counter_height`` high. Every other fixture keeps its
            height, and every fixture keeps where it stands along and out from the wall.
        """
        factor = counter_height / self.counter_height
        return {
            fixture.name: update
            for fixture in self.floor_standing_fixtures
            if (update := fixture.height_scaling_update(factor=factor))
        }
