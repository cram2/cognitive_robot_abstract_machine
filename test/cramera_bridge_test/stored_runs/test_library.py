"""
The runs of the configured databases as the scene picker offers them, and their replay
into bundles, as the stored runs plugin reaches them.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typing_extensions import List

from cramera.locations import DataLocations
from cramera_bridge.documents import DocumentFile
from cramera_bridge.exceptions import UnknownStoredRun, UnknownStoredRunDatabase
from cramera_bridge.stored_runs.library import StoredRunLibrary
from cramera_bridge.stored_runs.sources import StoredRunSources
from cramera_protocol.bundle.files import ScenesDirectoryFile
from cramera_protocol.bundle.index import SceneIndex
from cramera_protocol.stored_runs import (
    StoredRunChoice,
    StoredRunReplayRequest,
    StoredRunReplayState,
    StoredRunReplayStatus,
)

from ..dataset.stored_runs import (
    DRAWER,
    MILK_X,
    Entry,
    RunsInMemory,
    States,
    StoredRun,
    cabinet_world,
    kitchen_world,
)

KITCHEN = "postgresql://cram:s3cret@db.lab.org/kitchen_runs"
"""
A database of runs on a server, reached with a password.
"""

SHOWN_KITCHEN = "postgresql://cram:***@db.lab.org/kitchen_runs"
"""
That database as the listing shows it.
"""

CABINETS = "sqlite:////work/cabinet_runs.sqlite"
"""
A database of runs in a file.
"""


@pytest.fixture
def locations(tmp_path: Path) -> DataLocations:
    """
    :return: Data locations in a temporary directory.
    """
    return DataLocations(data=tmp_path / "data", shared_scenes=None)


@pytest.fixture
def source() -> RunsInMemory:
    """
    :return: A source of two databases: one of runs sliding the kitchen's milk, the
        second without a task, one of a run opening a cabinet's drawer.
    """
    return RunsInMemory(
        databases={
            KITCHEN: [
                StoredRun(
                    Entry(
                        "7", task="slide the milk", robot="pr2", environment="kitchen"
                    ),
                    States.of([MILK_X], [0.0, 1.0], [0.5, 1.5], [1.0, 2.0]),
                    kitchen_world,
                ),
                StoredRun(
                    Entry("8"),
                    States.of([MILK_X], [0.0, 1.0], [1.0, 1.2]),
                    kitchen_world,
                ),
            ],
            CABINETS: [
                StoredRun(
                    Entry("7", task="slide the milk"),
                    States.of([DRAWER], [0.0, 0.0], [1.0, 0.3]),
                    cabinet_world,
                ),
            ],
        }
    )


def library(
    source: RunsInMemory, locations: DataLocations, *uris: str
) -> StoredRunLibrary:
    """
    :return: The library of the databases, read through the source.
    """
    return StoredRunLibrary(
        uris=list(uris),
        locations=locations,
        sources=StoredRunSources({"memory": lambda: source}),
    )


def replayed(
    library: StoredRunLibrary, database: str, run: str
) -> List[StoredRunReplayStatus]:
    """
    :return: Every state the replay of a run told, then how it ended.
    """
    told: List[StoredRunReplayStatus] = []
    choice = library.choice(StoredRunReplayRequest(database=database, run=run))
    ended = library.replay(choice, told.append)
    return told + [ended]


# %% listing


def test_the_runs_of_one_database_are_named_as_cramera_replay_run_names_them(
    source, locations
):
    [database] = library(source, locations, KITCHEN).listing().databases

    assert database.database == SHOWN_KITCHEN
    assert database.problem is None
    assert database.runs == [
        StoredRunChoice(
            database=SHOWN_KITCHEN,
            identifier="7",
            task="slide the milk, run 7",
            robot="pr2",
            environment="kitchen",
            scene="slide_the_milk-7",
        ),
        StoredRunChoice(
            database=SHOWN_KITCHEN,
            identifier="8",
            task="kitchen_runs, run 8",
            scene="kitchen_runs-8",
        ),
    ]


def test_the_runs_of_several_databases_are_told_apart_by_their_database(
    source, locations
):
    kitchen, cabinets = (
        library(source, locations, KITCHEN, CABINETS).listing().databases
    )

    assert [(run.scene, run.task) for run in kitchen.runs] == [
        ("kitchen_runs-slide_the_milk-7", "slide the milk, run 7 of kitchen_runs"),
        ("kitchen_runs-8", "kitchen_runs, run 8"),
    ]
    assert [(run.scene, run.task) for run in cabinets.runs] == [
        ("cabinet_runs-slide_the_milk-7", "slide the milk, run 7 of cabinet_runs"),
    ]


def test_a_database_that_cannot_be_read_says_why_without_its_password(
    source, locations
):
    gone = "postgresql://cram:s3cret@db.lab.org/gone"

    kitchen, broken = library(source, locations, KITCHEN, gone).listing().databases

    assert len(kitchen.runs) == 2
    assert broken.database == "postgresql://cram:***@db.lab.org/gone"
    assert broken.runs == []
    assert broken.problem == "KeyError: 'postgresql://cram:***@db.lab.org/gone'"


def test_databases_of_one_name_are_refused_as_their_bundles_would_share_names(
    source, locations
):
    other = "sqlite:////elsewhere/kitchen_runs.sqlite"
    source.databases[other] = []

    listing = library(source, locations, KITCHEN, other, CABINETS).listing()

    first, second, cabinets = listing.databases
    assert first.runs == second.runs == []
    assert "are all named 'kitchen_runs'" in first.problem
    assert SHOWN_KITCHEN in first.problem and "s3cret" not in first.problem
    assert cabinets.problem is None


def test_without_a_source_every_database_says_so(locations):
    stored = StoredRunLibrary(
        uris=[KITCHEN], locations=locations, sources=StoredRunSources({})
    )

    [database] = stored.listing().databases

    assert "No installed package registers a source" in database.problem


# %% choosing


def test_a_run_is_chosen_by_its_database_as_the_listing_shows_it(source, locations):
    choice = library(source, locations, KITCHEN).choice(
        StoredRunReplayRequest(database=SHOWN_KITCHEN, run="7")
    )
    assert choice.scene == "slide_the_milk-7"


def test_a_database_that_is_not_configured_is_refused(source, locations):
    with pytest.raises(UnknownStoredRunDatabase) as refused:
        library(source, locations, KITCHEN).choice(
            StoredRunReplayRequest(database=KITCHEN, run="7")
        )
    assert "s3cret" not in refused.value.message()
    assert SHOWN_KITCHEN in refused.value.message()


def test_a_run_the_database_does_not_hold_is_refused(source, locations):
    with pytest.raises(UnknownStoredRun):
        library(source, locations, KITCHEN).choice(
            StoredRunReplayRequest(database=SHOWN_KITCHEN, run="99")
        )


# %% replaying


def test_a_run_is_replayed_into_the_local_scenes_telling_how_far_it_is(
    source, locations
):
    told = replayed(library(source, locations, KITCHEN), SHOWN_KITCHEN, "7")

    assert [status.state for status in told] == [
        StoredRunReplayState.BUILDING,
        *[StoredRunReplayState.RECORDING] * 30,
        StoredRunReplayState.WRITING,
        StoredRunReplayState.REPLAYED,
    ]
    assert [(status.done, status.total) for status in told[1:3]] == [(1, 31), (2, 31)]
    assert told[-1].problem is None
    [entry] = (
        DocumentFile(locations.local_scenes / ScenesDirectoryFile.INDEX)
        .read(SceneIndex)
        .scenes
    )
    assert (entry.name, entry.task, entry.robot, entry.environment) == (
        "slide_the_milk-7",
        "slide the milk, run 7",
        "pr2",
        "kitchen",
    )


def test_a_run_whose_bundle_name_is_taken_fails_before_its_world_is_built(
    source, locations
):
    (locations.local_scenes / "slide_the_milk-7").mkdir(parents=True)

    [ended] = replayed(library(source, locations, KITCHEN), SHOWN_KITCHEN, "7")

    assert ended.state is StoredRunReplayState.FAILED
    assert "slide_the_milk-7" in ended.problem
    assert source.built == []


def test_a_run_that_cannot_be_replayed_fails_with_its_problem_without_the_password(
    source, locations
):
    source.databases[KITCHEN][0] = StoredRun(
        Entry("7", task="slide the milk"),
        States.of(["kitchen/s3cret"], [0.0, 1.0]),
        kitchen_world,
    )

    told = replayed(library(source, locations, KITCHEN), SHOWN_KITCHEN, "7")

    assert [status.state for status in told] == [
        StoredRunReplayState.BUILDING,
        StoredRunReplayState.FAILED,
    ]
    assert "kitchen/***" in told[-1].problem
    assert not (locations.local_scenes / "slide_the_milk-7").exists()
