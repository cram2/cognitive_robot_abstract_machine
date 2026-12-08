"""
The runs of the databases a viewer is configured with, as its scene picker offers them,
and their replay into the bundles the picker opens; the stored runs plugin reaches them
through the protocol's documents only.

Every URI a document or a problem names is shown without its password. A run is replayed
whole, into the local scenes directory, under the name ``cramera-replay-run`` gives it
by default, so a run replayed either way is replayed once; where several databases are
configured, the database's name goes in front, so their runs never share a bundle.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field, replace

from typing_extensions import Callable, List, Optional

from cramera.exceptions import ViewerError
from cramera.locations import DataLocations
from cramera_bridge.exceptions import (
    StoredRunDatabaseNameShared,
    UnknownStoredRunDatabase,
)
from cramera_bridge.live.recording_storage import RecordingStorage
from cramera_bridge.stored_runs.command import (
    UNNAMED_RUN,
    EntrySceneName,
    bundle_name,
)
from cramera_bridge.stored_runs.database_uri import DatabaseUri
from cramera_bridge.stored_runs.replay import StoredRunReplay
from cramera_bridge.stored_runs.sources import StoredRunEntry, StoredRunSources
from cramera_protocol.live_messages import RecordingSaveRequest, SceneDestination
from cramera_protocol.stored_runs import (
    StoredRunChoice,
    StoredRunDatabaseListing,
    StoredRunListing,
    StoredRunReplayRequest,
    StoredRunReplayState,
    StoredRunReplayStatus,
)

logger = logging.getLogger(__name__)

# %% the runs offered


@dataclass(frozen=True)
class OfferedRun:
    """
    A run of a configured database, with the bundle it is replayed into and the task
    label the picker offers it under.
    """

    entry: StoredRunEntry
    """
    The run, as its source lists it.
    """

    uri: DatabaseUri
    """
    The URI of the database that holds it.
    """

    qualified: bool
    """
    Whether the run's database is named in its bundle name and its label, as it is where
    several databases are configured.
    """

    def scene(self) -> str:
        """
        :return: The name ``cramera-replay-run`` gives the run by default, with the
            database's name in front where the run is qualified and that name does not
            already stand for a missing task.
        """
        name = EntrySceneName(self.entry, self.uri.text).text()
        database = self.uri.database_name()
        if not (self.qualified and self.entry.task and database):
            return name
        return bundle_name(f"{database}-{name}")

    def task(self) -> str:
        """
        :return: The run's task, else its database's name, with the run's identifier,
            so the picker tells apart the runs of one task; where the run is qualified,
            its database's name follows.
        """
        database = self.uri.database_name()
        label = self.entry.task or database or UNNAMED_RUN
        named = self.qualified and self.entry.task and database
        return f"{label}, run {self.entry.identifier}" + (
            f" of {database}" if named else ""
        )

    def choice(self) -> StoredRunChoice:
        """
        :return: The run as the picker offers it.
        """
        return StoredRunChoice(
            database=self.uri.shown(),
            identifier=self.entry.identifier,
            task=self.task(),
            robot=self.entry.robot,
            environment=self.entry.environment,
            scene=self.scene(),
        )


@dataclass(frozen=True)
class SourceProblem:
    """
    Why a source could not list or replay the runs of a database, as a person reads it.
    """

    error: Exception
    """
    What the source, or cramera reading through it, raised.
    """

    uri: DatabaseUri
    """
    The database's URI, hidden wherever the error names it or its password.
    """

    def text(self) -> str:
        """
        :return: The error's message, named after its class where it is not one of
            cramera's, without the database's password.
        """
        if isinstance(self.error, ViewerError):
            message = self.error.message()
        else:
            message = f"{type(self.error).__name__}: {self.error}"
        return self.uri.hidden_in(message)


@dataclass(frozen=True)
class ReplayProgress:
    """
    Tells how far the replay of a run is.
    """

    building: StoredRunReplayStatus
    """
    The replay's state while the run's world is built.
    """

    report: Callable[[StoredRunReplayStatus], None]
    """
    Told the replay's state whenever it changes.
    """

    def recorded(self, done: int, total: int) -> None:
        """
        :param done: How many frames are recorded.
        :param total: How many frames the replay records; once all are, the bundle is
            written.
        """
        self.report(
            replace(
                self.building,
                state=(
                    StoredRunReplayState.RECORDING
                    if done < total
                    else StoredRunReplayState.WRITING
                ),
                done=done,
                total=total,
            )
        )


# %% library


@dataclass(frozen=True)
class StoredRunLibrary:
    """
    The databases of stored runs a viewer offers, read through the installed sources.
    """

    uris: List[str]
    """
    The databases' URIs, in the order they are configured.
    """

    locations: DataLocations
    """
    Where cramera keeps its scenes; runs are replayed into the local scenes directory.
    """

    sources: StoredRunSources = field(default_factory=StoredRunSources.installed)
    """
    The sources of stored runs installed.
    """

    source: Optional[str] = None
    """
    The name of the source that reads every database, or None for the only one there is.
    """

    def listing(self) -> StoredRunListing:
        """
        A database that cannot be read does not keep the others from being listed.

        :return: The runs of every database, or why they could not be listed.
        """
        return StoredRunListing(databases=[self.database(uri) for uri in self.uris])

    def database(self, uri: str) -> StoredRunDatabaseListing:
        """
        :param uri: One of the databases' URIs.
        :return: The runs it holds, or why they could not be listed.
        """
        shown = DatabaseUri(uri)
        # the boundary to a project's source, whose failure becomes the listing's problem
        try:
            runs = self.offered(uri)
        except Exception as error:
            problem = SourceProblem(error, shown).text()
            logger.warning(
                "The runs of %s cannot be listed: %s", shown.shown(), problem
            )
            return StoredRunDatabaseListing(database=shown.shown(), problem=problem)
        return StoredRunDatabaseListing(
            database=shown.shown(), runs=[run.choice() for run in runs]
        )

    def offered(self, uri: str) -> List[OfferedRun]:
        """
        :param uri: One of the databases' URIs.
        :return: The runs it holds.
        :raises StoredRunDatabaseNameShared: When another configured database has its
            name.
        :raises StoredRunError: When no source can read it.
        """
        self.require_own_name(uri)
        qualified = len(self.uris) > 1
        return [
            OfferedRun(entry, DatabaseUri(uri), qualified)
            for entry in self.sources.database(uri, self.source).entries()
        ]

    def require_own_name(self, uri: str) -> None:
        """
        :param uri: One of the databases' URIs.
        :raises StoredRunDatabaseNameShared: When several databases are configured and
            another has its name, so the bundles of their runs could share names.
        """
        if len(self.uris) < 2:
            return
        names = Counter(DatabaseUri(other).database_name() for other in self.uris)
        name = DatabaseUri(uri).database_name()
        if names[name] > 1:
            raise StoredRunDatabaseNameShared(
                name,
                [
                    DatabaseUri(other).shown()
                    for other in self.uris
                    if DatabaseUri(other).database_name() == name
                ],
            )

    def uri_shown_as(self, database: str) -> str:
        """
        :param database: A database's URI as a listing shows it.
        :return: The URI it is configured with.
        :raises UnknownStoredRunDatabase: When no configured database is shown so.
        """
        shown = [DatabaseUri(uri).shown() for uri in self.uris]
        if database not in shown:
            raise UnknownStoredRunDatabase(database, shown)
        return self.uris[shown.index(database)]

    def choice(self, request: StoredRunReplayRequest) -> StoredRunChoice:
        """
        :param request: A request to replay a run.
        :return: The run, as the picker offers it.
        :raises UnknownStoredRunDatabase: When no configured database is shown as the
            request names it.
        :raises UnknownStoredRun: When the database holds no such run.
        :raises StoredRunError: When no source can read the database.
        """
        uri = self.uri_shown_as(request.database)
        self.require_own_name(uri)
        entry = self.sources.database(uri, self.source).entry(request.run)
        return OfferedRun(entry, DatabaseUri(uri), len(self.uris) > 1).choice()

    def replay(
        self,
        choice: StoredRunChoice,
        report: Callable[[StoredRunReplayStatus], None],
    ) -> StoredRunReplayStatus:
        """
        Replay a run whole into its bundle in the local scenes directory, telling how
        far it is as it goes; whatever fails is answered, not raised, since a replay
        runs where no request waits for it.

        :param choice: The run, as :meth:`choice` returned it.
        :param report: Told how far the replay is whenever that changes.
        :return: How the replay ended: replayed, or failed with its problem.
        """
        status = StoredRunReplayStatus(
            database=choice.database,
            run=choice.identifier,
            scene=choice.scene,
            state=StoredRunReplayState.BUILDING,
        )
        uri = DatabaseUri(self.uri_shown_as(choice.database))
        # the boundary to a project's source and the run it stored, whose failure
        # becomes the replay's problem
        try:
            self.write(choice, uri.text, ReplayProgress(status, report))
        except Exception as error:
            problem = SourceProblem(error, uri).text()
            logger.warning("%s could not be replayed: %s", choice.scene, problem)
            return replace(status, state=StoredRunReplayState.FAILED, problem=problem)
        logger.info("Replayed run %s of %s", choice.identifier, choice.database)
        return replace(status, state=StoredRunReplayState.REPLAYED)

    def write(
        self, choice: StoredRunChoice, uri: str, progress: ReplayProgress
    ) -> None:
        """
        :param choice: The run.
        :param uri: The URI of the database that holds it.
        :param progress: Told how far the replay is.
        :raises SceneNameTaken: When a scenes directory holds the run's bundle name.
        """
        RecordingStorage(self.locations).require_name_free(
            choice.scene, SceneDestination.LOCAL, adds_a_run=False
        )
        progress.report(progress.building)
        database = self.sources.database(uri, self.source)
        run = database.source.replayable_run(uri, choice.identifier)
        StoredRunReplay(run, progress=progress.recorded).save(
            self.locations,
            RecordingSaveRequest(
                name=choice.scene,
                destination=SceneDestination.LOCAL,
                robot=choice.robot,
                environment=choice.environment,
                task=choice.task,
            ),
        )
