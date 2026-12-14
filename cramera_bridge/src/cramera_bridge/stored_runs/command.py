"""
``cramera-replay-run``: list the runs a project stored in a database, or replay one into
a scene bundle the scene picker shows like any saved recording.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from argparse import ArgumentParser
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from typing_extensions import List, Optional, Sequence

from cramera.locations import DataLocations
from cramera_bridge.exceptions import NoStoredRunNamed
from cramera_bridge.live.recording_storage import RecordingStorage
from cramera_bridge.stored_runs.database_uri import DatabaseUri
from cramera_bridge.stored_runs.replay import (
    DEFAULT_FRAMES_PER_SECOND,
    StoredRunReplay,
    TimeSpan,
    require_valid_frame_rate,
)
from cramera_bridge.stored_runs.sources import (
    StoredRunDatabase,
    StoredRunEntry,
    StoredRunSources,
)
from cramera_protocol.bundle.index import MAXIMUM_SCENE_NAME_LENGTH, SceneName
from cramera_protocol.live_messages import (
    RecordingSaveRequest,
    SavedScene,
    SceneDestination,
)

UNLABELLED = "-"
"""
What a listing shows for a label the source does not give.
"""

UNNAMED_RUN = "run"
"""
What a bundle name made from a run's labels starts with when the run names no task and
its database's URI names no database.
"""

# %% arguments


class ReplayRunArgument(StrEnum):
    """
    The arguments of ``cramera-replay-run``.
    """

    DATABASE = "database"
    """
    The URI of the database the runs are stored in.
    """

    RUN = "run"
    """
    The identifier of the run to replay; without it the runs are listed.
    """

    SOURCE = "--source"
    """
    The name of the source that reads the database, needed where several are installed.
    """

    NAME = "--name"
    """
    The bundle name the run is saved under.
    """

    SHARED = "--shared"
    """
    Save into the shared scenes directory instead of the local one.
    """

    TASK = "--task"
    """
    What the run did, in place of what the source says.
    """

    ADD_RUN = "--add-run"
    """
    Replay into the bundle of the same name, adding the run to its plan database.
    """

    START = "--from"
    """
    The simulated time, in seconds, the replay starts at.
    """

    END = "--to"
    """
    The simulated time, in seconds, the replay ends at.
    """

    FRAMES_PER_SECOND = "--frames-per-second"
    """
    The frame rate the run is recorded at.
    """


# %% scene names


def bundle_name(text: str) -> str:
    """
    :param text: Labels joined by ``-``.
    :return: The text with every run of characters a bundle name may not hold
        replaced by ``_``, cut to the longest bundle name; the end is kept, since it
        names the run.
    """
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text)[-MAXIMUM_SCENE_NAME_LENGTH:]


@dataclass(frozen=True)
class EntrySceneName:
    """
    The bundle name a run is saved under when no name is given: its task, or else the
    name of its database, and its identifier; never anything else of the database's URI,
    such as a password or the address of its server.
    """

    entry: StoredRunEntry
    """
    The run.
    """

    uri: str
    """
    The URI of the database that holds it.
    """

    def text(self) -> str:
        """
        :return: The name, with every character a bundle name may not hold replaced and
            cut to the longest bundle name.
        """
        label = self.entry.task or DatabaseUri(self.uri).database_name() or UNNAMED_RUN
        return bundle_name(f"{label}-{self.entry.identifier}")


# %% the command


@dataclass(frozen=True)
class ReplayRunCommand:
    """
    Lists the runs of a database, or replays one into a scene bundle.
    """

    database: StoredRunDatabase
    """
    The database, read through the source that stored its runs.
    """

    locations: DataLocations
    """
    Where cramera keeps its scenes.
    """

    run: Optional[str] = None
    """
    The identifier of the run to replay, or None to list the runs.
    """

    name: Optional[str] = None
    """
    The bundle name the run is saved under, or None for :class:`EntrySceneName`.
    """

    destination: SceneDestination = SceneDestination.LOCAL
    """
    The scenes directory the bundle is saved into.
    """

    task: Optional[str] = None
    """
    What the run did, in place of what the source says, as the scene picker labels it.
    """

    adds_a_run: bool = False
    """
    Whether the run joins the runs of a bundle that already holds the name in the
    destination, replacing its files, instead of the name being refused.
    """

    span: TimeSpan = field(default_factory=TimeSpan)
    """
    The stretch of the run replayed.
    """

    frames_per_second: float = DEFAULT_FRAMES_PER_SECOND
    """
    The frame rate the run is recorded at.
    """

    def __post_init__(self) -> None:
        require_valid_frame_rate(self.frames_per_second)

    @classmethod
    def parse(
        cls,
        arguments: Sequence[str],
        locations: DataLocations,
        sources: StoredRunSources,
    ) -> ReplayRunCommand:
        """
        :param arguments: The command's arguments.
        :param locations: Where cramera keeps its scenes.
        :param sources: The sources of stored runs, one of which reads the database.
        :return: The command.
        :raises NoStoredRunSource: When there is no source.
        :raises StoredRunSourceNotChosen: When no source is named and there are several.
        :raises UnknownStoredRunSource: When there is no source of the name given.
        :raises InvalidTimeSpan: When the span ends before it starts.
        :raises InvalidFramesPerSecond: When the frame rate is not a positive finite
            number; both are refused before the source builds any world.
        """
        parser = ArgumentParser(
            prog="cramera-replay-run",
            description=(
                "List the runs a project stored in a database, or replay one into a "
                "cramera scene bundle at the pace of its simulation."
            ),
        )
        parser.add_argument(
            ReplayRunArgument.DATABASE, help="the URI of the database of stored runs"
        )
        parser.add_argument(
            ReplayRunArgument.RUN,
            nargs="?",
            help="the identifier of the run to replay; without it the runs are listed",
        )
        parser.add_argument(
            ReplayRunArgument.SOURCE,
            help="the source that reads the database, if several are installed",
        )
        parser.add_argument(
            ReplayRunArgument.NAME,
            help="the bundle name; by default the run's task and identifier",
        )
        parser.add_argument(
            ReplayRunArgument.SHARED,
            action="store_true",
            help="save into the shared scenes directory",
        )
        parser.add_argument(
            ReplayRunArgument.TASK, help="what the run did, in place of its source's"
        )
        parser.add_argument(
            ReplayRunArgument.ADD_RUN,
            action="store_true",
            help="replay into the bundle of the same name as a further run",
        )
        parser.add_argument(
            ReplayRunArgument.START,
            dest="start",
            type=float,
            help="the simulated time in seconds to start at",
        )
        parser.add_argument(
            ReplayRunArgument.END,
            dest="end",
            type=float,
            help="the simulated time in seconds to end at",
        )
        parser.add_argument(
            ReplayRunArgument.FRAMES_PER_SECOND,
            dest="frames_per_second",
            type=float,
            default=DEFAULT_FRAMES_PER_SECOND,
            help=f"the frame rate of the bundle (default {DEFAULT_FRAMES_PER_SECOND:g})",
        )
        options = parser.parse_args(list(arguments))
        return cls(
            database=sources.database(options.database, options.source),
            locations=locations,
            run=options.run,
            name=options.name,
            destination=(
                SceneDestination.SHARED if options.shared else SceneDestination.LOCAL
            ),
            task=options.task,
            adds_a_run=options.add_run,
            span=TimeSpan(options.start, options.end),
            frames_per_second=options.frames_per_second,
        )

    def listing(self) -> List[str]:
        """
        :return: One line per run of the database: its identifier, task, robot and
            environment, separated by tabs.
        """
        return [
            "\t".join(
                [entry.identifier]
                + [
                    label or UNLABELLED
                    for label in (entry.task, entry.robot, entry.environment)
                ]
            )
            for entry in self.database.entries()
        ]

    def replay(self) -> SavedScene:
        """
        Replay the run :attr:`run` names into a bundle; the name is checked before the
        source builds the run's world.

        :return: The saved bundle.
        :raises NoStoredRunNamed: When the command names no run.
        :raises UnknownStoredRun: When the database holds no such run.
        :raises InvalidSceneName: When the name is no bundle name.
        :raises SharedScenesUnavailable: For an unconfigured shared directory.
        :raises SceneNameTaken: When a scenes directory already holds the name, other
            than the destination for a run that :attr:`adds_a_run`.
        """
        if self.run is None:
            raise NoStoredRunNamed()
        entry = self.database.entry(self.run)
        name = SceneName(
            self.name or EntrySceneName(entry, self.database.uri).text()
        ).text
        RecordingStorage(self.locations).require_name_free(
            name, self.destination, self.adds_a_run
        )
        replay = StoredRunReplay(
            self.database.replayable_run(entry), self.span, self.frames_per_second
        )
        saved = replay.save(
            self.locations,
            RecordingSaveRequest(
                name=name,
                destination=self.destination,
                robot=entry.robot,
                environment=entry.environment,
                task=self.task or entry.task,
                adds_a_run=self.adds_a_run,
            ),
        )
        return SavedScene(scene=saved.scene)


def main(arguments: Optional[Sequence[str]] = None) -> None:
    """
    ``cramera-replay-run DATABASE [RUN] [--source NAME] [--name NAME] [--shared] [--task
    TEXT] [--add-run] [--from SECONDS] [--to SECONDS] [--frames-per-second RATE]``: list
    the runs a database holds, or replay one into a scene bundle.

    :param arguments: The arguments, or None for the process's.
    """
    logging.basicConfig(level=logging.INFO)
    command = ReplayRunCommand.parse(
        sys.argv[1:] if arguments is None else arguments,
        DataLocations.from_environment(dict(os.environ), Path.home()),
        StoredRunSources.installed(),
    )
    if command.run is None:
        for line in command.listing():
            print(line)
        return
    print(f"saved {command.replay().scene}")
