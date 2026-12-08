"""
A source of stored runs kept in memory, shaped as a project's source is, and the worlds
its runs are replayed in.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import Callable, Dict, List, Optional, Sequence

from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedom,
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.world_entity import Body

from .worlds import KitchenWorld

MILK_X = "kitchen/map_T_milk/x"
"""
The degree of freedom moving the kitchen's milk along the table.
"""

MILK_Y = "kitchen/map_T_milk/y"
"""
The degree of freedom moving the kitchen's milk across the table.
"""

DRAWER = "drawer"
"""
The name of the cabinet's drawer, its joint and its degree of freedom.
"""

DRAWER_TRAVEL = 0.4
"""
How far the cabinet's drawer opens, in metres.
"""

# %% a run's states


@dataclass(frozen=True)
class Moment:
    """
    The positions of the degrees of freedom a run names at one moment.
    """

    simulation_time: float
    """
    How much simulated time had passed since the run began, in seconds.
    """

    positions: List[float]
    """
    The position of every degree of freedom, in the order the run names them.
    """


@dataclass(frozen=True)
class States:
    """
    The states of a run.
    """

    degree_of_freedom_names: List[str]
    """
    The names of the degrees of freedom the run moved.
    """

    moments: List[Moment]
    """
    The moments of the run.
    """

    @classmethod
    def of(cls, names: List[str], *moments: List[float]) -> States:
        """
        :param names: The names of the degrees of freedom.
        :param moments: Each moment's simulated time followed by its positions.
        :return: The states.
        """
        return cls(
            list(names),
            [Moment(moment[0], list(moment[1:])) for moment in moments],
        )


@dataclass(frozen=True)
class Entry:
    """
    A run as a listing names it.
    """

    identifier: str
    """
    The run's identifier.
    """

    task: Optional[str] = None
    """
    What the run did.
    """

    robot: Optional[str] = None
    """
    The robot that performed it.
    """

    environment: Optional[str] = None
    """
    The environment it was performed in.
    """


@dataclass(frozen=True)
class Replayable:
    """
    A run read back, with the world it is replayed in.
    """

    world: World
    """
    The world.
    """

    robot: Optional[AbstractRobot]
    """
    The robot that performed it.
    """

    states: States
    """
    The run's states.
    """


# %% the source


@dataclass(frozen=True)
class StoredRun:
    """
    A run kept in memory, with what builds the world it is replayed in.
    """

    entry: Entry
    """
    The run as a listing names it.
    """

    states: States
    """
    The run's states.
    """

    build: Callable[[], World]
    """
    Builds the world the run is replayed in.
    """


@dataclass
class RunsInMemory:
    """
    A source of runs kept in memory, by the URI of the database they stand in for.
    """

    databases: Dict[str, List[StoredRun]]
    """
    The runs of every database, by its URI.
    """

    built: List[World] = field(default_factory=list)
    """
    The worlds the source built, in the order it built them.
    """

    def stored_runs(self, uri: str) -> List[Entry]:
        return [run.entry for run in self.databases[uri]]

    def replayable_run(self, uri: str, identifier: str) -> Replayable:
        run = next(
            run for run in self.databases[uri] if run.entry.identifier == identifier
        )
        world = run.build()
        self.built.append(world)
        return Replayable(world=world, robot=None, states=run.states)


# %% worlds


def kitchen_world() -> World:
    """
    :return: A new kitchen world, whose milk stands at x 1.0 and y 0.1.
    """
    return KitchenWorld.build().world


def cabinet_world(drawers: Sequence[str] = (DRAWER,)) -> World:
    """
    :param drawers: The names of the cabinet's drawers and their joints.
    :return: A world of a cabinet with those drawers, closed, each opening
        :data:`DRAWER_TRAVEL` metres along a degree of freedom named :data:`DRAWER`,
        so two drawers share the name of their degrees of freedom.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="cabinet"))
        world.add_body(body=root)
        for drawer in drawers:
            drawer_body = Body(name=PrefixedName(name=drawer))
            world.add_body(body=drawer_body)
            degree_of_freedom = DegreeOfFreedom(
                name=PrefixedName(name=DRAWER),
                limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                    lower_position=0.0, upper_position=DRAWER_TRAVEL
                ),
            )
            world.add_degree_of_freedom(dof=degree_of_freedom)
            world.add_connection(
                connection=ScrewAxisConnection(
                    name=PrefixedName(name=drawer),
                    parent=root,
                    child=drawer_body,
                    screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                        axis=Vector3Dimensional.X(reference_frame=root)
                    ),
                    raw_dof=degree_of_freedom,
                )
            )
    return world


def body_key(world: World, name: str) -> str:
    """
    :param world: A world.
    :param name: The prefixed name of one of its bodies.
    :return: The key a recording keeps the body's pose under.
    """
    return next(str(body.id) for body in world.bodies if str(body.name) == name)
