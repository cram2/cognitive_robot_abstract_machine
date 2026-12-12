"""
The sources of stored runs: what a project registers so that cramera can list the runs a
database of the project holds and replay one in a world the project builds.

A source is found through the entry-point group :attr:`StoredRunGroup.SOURCES`. Its
entry point names a callable that takes no argument and returns the source, such as the
source's class. The project imports nothing of cramera and cramera's own code imports
nothing of the project: a source only has to have the shape :class:`StoredRunSource`
describes, and everything it hands over only the shapes of the other protocols here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import EntryPoint, entry_points

from typing_extensions import Callable, Dict, List, Optional, Protocol, Sequence

from cramera_bridge.exceptions import (
    NoStoredRunSource,
    StoredRunSourceNotChosen,
    UnknownStoredRun,
    UnknownStoredRunSource,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World

# %% names


class StoredRunGroup(StrEnum):
    """
    The entry-point groups of stored runs.
    """

    SOURCES = "cramera.stored_runs"
    """
    The sources of stored runs, each under its own name.
    """


# %% what a source hands over


class StoredMoment(Protocol):
    """
    The positions of the world's degrees of freedom at one moment of a stored run.
    """

    @property
    def simulation_time(self) -> float:
        """
        How much simulated time had passed since the run began, in seconds.
        """

    @property
    def positions(self) -> Sequence[float]:
        """
        The position of every degree of freedom, in the order the run names them.
        """


class StoredStates(Protocol):
    """
    The states a world moved through in a stored run, kept apart from the world itself.
    """

    @property
    def degree_of_freedom_names(self) -> Sequence[str]:
        """
        The names of the degrees of freedom the run moved, in the order every moment
        lists their positions.
        """

    @property
    def moments(self) -> Sequence[StoredMoment]:
        """
        The moments of the run.
        """


class StoredRunEntry(Protocol):
    """
    One run a database holds, as a listing names it.
    """

    @property
    def identifier(self) -> str:
        """
        How the source tells the run from the others in its database.
        """

    @property
    def task(self) -> Optional[str]:
        """
        What the run did, if the source says.
        """

    @property
    def robot(self) -> Optional[str]:
        """
        The display name of the robot that performed it, if the source says.
        """

    @property
    def environment(self) -> Optional[str]:
        """
        The display name of the environment it was performed in, if the source says.
        """


class ReplayableRun(Protocol):
    """
    A stored run read back, with the world it is replayed in.
    """

    @property
    def world(self) -> World:
        """
        The world the run is replayed in, built by the project's own code and holding
        every degree of freedom the run names.
        """

    @property
    def robot(self) -> Optional[AbstractRobot]:
        """
        The robot that performed the run in :attr:`world`, if there is one.
        """

    @property
    def states(self) -> StoredStates:
        """
        The states the world moved through in the run.
        """


class StoredRunSource(Protocol):
    """
    What a project registers under :attr:`StoredRunGroup.SOURCES`.
    """

    def stored_runs(self, uri: str) -> Sequence[StoredRunEntry]:
        """
        :param uri: The URI of a database the project stored runs in.
        :return: Every run the database holds.
        """

    def replayable_run(self, uri: str, identifier: str) -> ReplayableRun:
        """
        Read a run back and build the world it is replayed in.

        :param uri: The URI of a database the project stored runs in.
        :param identifier: The identifier of one of the runs :meth:`stored_runs` lists.
        :return: The run.
        """


# %% the sources installed


@dataclass(frozen=True)
class RegisteredSource:
    """
    A source registered through an entry point, loaded when it is made.
    """

    entry_point: EntryPoint
    """
    The entry point, naming the callable that makes the source.
    """

    def __call__(self) -> StoredRunSource:
        """
        :return: The source.
        """
        return self.entry_point.load()()


@dataclass(frozen=True)
class StoredRunDatabase:
    """
    A database of stored runs, read through the source of the project that stored them.
    """

    source: StoredRunSource
    """
    The source.
    """

    uri: str
    """
    The database's URI.
    """

    def entries(self) -> List[StoredRunEntry]:
        """
        :return: Every run the database holds.
        """
        return list(self.source.stored_runs(self.uri))

    def entry(self, identifier: str) -> StoredRunEntry:
        """
        :param identifier: The identifier of a run.
        :return: The run the database holds under that identifier.
        :raises UnknownStoredRun: When it holds none.
        """
        entries = self.entries()
        entry = next(
            (entry for entry in entries if entry.identifier == identifier), None
        )
        if entry is None:
            raise UnknownStoredRun(
                identifier, [entry.identifier for entry in entries], self.uri
            )
        return entry

    def replayable_run(self, entry: StoredRunEntry) -> ReplayableRun:
        """
        :param entry: One of the runs the database holds.
        :return: The run read back, with the world the source built for it.
        """
        return self.source.replayable_run(self.uri, entry.identifier)


@dataclass(frozen=True)
class StoredRunSources:
    """
    The sources of stored runs, by the name each is registered under.
    """

    factories: Dict[str, Callable[[], StoredRunSource]]
    """
    What makes each source, by its name.
    """

    @classmethod
    def installed(cls) -> StoredRunSources:
        """
        :return: Every source an installed distribution registers under
            :attr:`StoredRunGroup.SOURCES`; none is loaded yet.
        """
        return cls(
            {
                entry_point.name: RegisteredSource(entry_point)
                for entry_point in entry_points(group=StoredRunGroup.SOURCES)
            }
        )

    def names(self) -> List[str]:
        """
        :return: The names of the sources, sorted.
        """
        return sorted(self.factories)

    def database(self, uri: str, source: Optional[str] = None) -> StoredRunDatabase:
        """
        :param uri: The URI of a database of stored runs.
        :param source: The name of the source that reads it, or None for the only source
            there is.
        :return: The database, read through that source.
        :raises NoStoredRunSource: When there is no source.
        :raises StoredRunSourceNotChosen: When no name is given and there are several.
        :raises UnknownStoredRunSource: When there is no source of that name.
        """
        names = self.names()
        if not names:
            raise NoStoredRunSource(StoredRunGroup.SOURCES)
        if source is None and len(names) > 1:
            raise StoredRunSourceNotChosen(names)
        name = names[0] if source is None else source
        if name not in self.factories:
            raise UnknownStoredRunSource(name, names)
        return StoredRunDatabase(self.factories[name](), uri)
