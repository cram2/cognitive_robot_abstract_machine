"""
``cramera-replay-run``: listing the runs of a database and replaying one into a bundle.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from cramera.locations import DataLocations
from cramera_bridge.database.runs import PlanDatabase, SavedRun
from cramera_bridge.documents import DocumentFile
from cramera_bridge.exceptions import (
    InvalidFramesPerSecond,
    NoStoredRunNamed,
    SceneNameTaken,
    UnknownStoredRun,
)
from cramera_bridge.stored_runs.command import EntrySceneName, ReplayRunCommand
from cramera_bridge.stored_runs.sources import StoredRunSources
from cramera_protocol.bundle.files import BundleFile, ScenesDirectoryFile
from cramera_protocol.bundle.index import MAXIMUM_SCENE_NAME_LENGTH, SceneIndex
from cramera_protocol.bundle.trajectory import Trajectory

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

URI = "sqlite:////work/kitchen_runs.sqlite"
"""
The database the runs stand in for.
"""


@pytest.fixture
def locations(tmp_path: Path) -> DataLocations:
    """
    :return: Data locations in a temporary directory, with a shared scenes directory.
    """
    return DataLocations(data=tmp_path / "data", shared_scenes=tmp_path / "shared")


@pytest.fixture
def source() -> RunsInMemory:
    """
    :return: A source of two runs: one sliding the kitchen's milk from x 1.0 to x 2.0 in
        a second, one opening a cabinet's drawer, which names no task.
    """
    return RunsInMemory(
        databases={
            URI: [
                StoredRun(
                    Entry("7", task="slide the milk", environment="kitchen"),
                    States.of([MILK_X], [0.0, 1.0], [0.5, 1.5], [1.0, 2.0]),
                    kitchen_world,
                ),
                StoredRun(
                    Entry("8"),
                    States.of([DRAWER], [0.0, 0.0], [1.0, 0.3]),
                    cabinet_world,
                ),
            ]
        }
    )


def command(
    source: RunsInMemory, locations: DataLocations, *arguments: str
) -> ReplayRunCommand:
    """
    :param source: The source of the database's runs.
    :param locations: Where cramera keeps its scenes.
    :param arguments: The arguments after the database's URI.
    :return: The command.
    """
    return ReplayRunCommand.parse(
        [URI, *arguments], locations, StoredRunSources({"memory": lambda: source})
    )


def index(scenes: Path) -> SceneIndex:
    """
    :param scenes: A scenes directory.
    :return: Its index.
    """
    return DocumentFile(scenes / ScenesDirectoryFile.INDEX).read(SceneIndex)


def trajectory(scenes: Path, name: str) -> Trajectory:
    """
    :param scenes: A scenes directory.
    :param name: The name of one of its bundles.
    :return: The bundle's trajectory.
    """
    return DocumentFile(scenes / name / BundleFile.TRAJECTORY).read(Trajectory)


def test_without_a_run_the_runs_are_listed(source, locations):
    assert command(source, locations).listing() == [
        "7\tslide the milk\t-\tkitchen",
        "8\t-\t-\t-",
    ]


def test_a_command_naming_no_run_replays_none(source, locations):
    with pytest.raises(NoStoredRunNamed):
        command(source, locations).replay()
    assert source.built == []


def test_a_run_is_saved_under_its_task_and_identifier(source, locations):
    replaying = command(source, locations, "7")

    saved = replaying.replay()

    assert saved.scene == "slide_the_milk-7"
    [entry] = index(locations.local_scenes).scenes
    assert (entry.name, entry.task, entry.environment) == (
        "slide_the_milk-7",
        "slide the milk",
        "kitchen",
    )


def test_a_run_without_a_task_is_named_after_its_database(source, locations):
    replaying = command(source, locations, "8")

    assert replaying.replay().scene == "kitchen_runs-8"
    assert [
        frame[DRAWER]
        for frame in trajectory(locations.local_scenes, "kitchen_runs-8").frames
    ][-1] == pytest.approx(0.3)


def test_a_name_made_of_long_labels_is_cut_and_keeps_the_identifier():
    name = EntrySceneName(Entry("42", task="put " * 40), URI).text()

    assert len(name) == MAXIMUM_SCENE_NAME_LENGTH
    assert name.endswith("_-42")


def test_a_name_made_of_a_server_uri_holds_only_the_database_name():
    uri = "postgresql://robocasa:s3cret@db.lab.org/task_runs?sslmode=require"

    assert EntrySceneName(Entry("12"), uri).text() == "task_runs-12"


def test_a_name_made_of_a_uri_naming_no_database_says_it_is_a_run():
    uri = "postgresql://robocasa:s3cret@db.lab.org"

    assert EntrySceneName(Entry("12"), uri).text() == "run-12"


def test_a_run_is_saved_under_the_name_and_task_given(source, locations):
    replaying = command(source, locations, "7", "--name", "demo", "--task", "push")

    replaying.replay()

    [entry] = index(locations.local_scenes).scenes
    assert (entry.name, entry.task) == ("demo", "push")


def test_the_span_and_frame_rate_given_shape_the_bundle(source, locations):
    replaying = command(
        source, locations, "7", "--from", "0.5", "--frames-per-second", "4"
    )

    saved = replaying.replay()

    recorded = trajectory(locations.local_scenes, saved.scene)
    assert recorded.frames_per_second == 4.0
    assert len(recorded.frames) == 3


@pytest.mark.parametrize("frames_per_second", ["0", "-30", "inf", "nan"])
def test_a_frame_rate_that_is_no_positive_finite_number_is_refused_at_once(
    source, locations, frames_per_second
):
    with pytest.raises(InvalidFramesPerSecond):
        command(source, locations, "7", "--frames-per-second", frames_per_second)
    assert source.built == []


def test_a_taken_name_is_refused_before_the_world_is_built(source, locations):
    (locations.local_scenes / "demo").mkdir(parents=True)
    replaying = command(source, locations, "7", "--name", "demo")

    with pytest.raises(SceneNameTaken):
        replaying.replay()
    assert source.built == []


def test_a_run_the_database_does_not_hold_is_refused(source, locations):
    replaying = command(source, locations, "9")

    with pytest.raises(UnknownStoredRun) as refusal:
        replaying.replay()
    assert refusal.value.offered == ["7", "8"]


def test_a_further_run_joins_the_bundle_of_the_same_name(source, locations):
    for _ in range(2):
        replaying = command(source, locations, "7", "--name", "demo", "--add-run")
        replaying.replay()

    with Session(PlanDatabase(locations.local_scenes / "demo").engine()) as session:
        assert len(session.scalars(select(SavedRun)).all()) == 2


def test_a_run_is_saved_into_the_shared_directory(source, locations):
    replaying = command(source, locations, "7", "--name", "demo", "--shared")

    replaying.replay()

    assert [entry.name for entry in index(locations.shared_scenes).scenes] == ["demo"]
    assert not (locations.local_scenes / "demo").exists()
