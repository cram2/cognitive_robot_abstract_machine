"""
Finding the sources of stored runs that installed packages register, and choosing the
one that reads a database.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from cramera_bridge.exceptions import (
    NoStoredRunSource,
    StoredRunSourceNotChosen,
    UnknownStoredRun,
    UnknownStoredRunSource,
)
from cramera_bridge.stored_runs.command import main
from cramera_bridge.stored_runs.sources import StoredRunGroup, StoredRunSources

from ..dataset.stored_runs import (
    Entry,
    RunsInMemory,
    States,
    StoredRun,
    kitchen_world,
)

DISTRIBUTION = "cramera_test_listed_runs-1.0.dist-info"
"""
The metadata directory of the package that registers a source.
"""

MODULE = "cramera_test_listed_runs"
"""
The module of the source it registers.
"""

LISTED_RUNS = Path(__file__).parent.parent / "dataset" / "listed_runs" / f"{MODULE}.py"
"""
The source the package registers, which imports nothing but the standard library.
"""

URI = "sqlite:///runs.sqlite"
"""
The database the sources are asked about.
"""


@pytest.fixture
def registered(tmp_path: Path, monkeypatch) -> Path:
    """
    :return: A directory on the module search path holding a package that registers a
        source named ``listed``.
    """
    shutil.copy(LISTED_RUNS, tmp_path / LISTED_RUNS.name)
    metadata = tmp_path / DISTRIBUTION
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: cramera-test-listed-runs\nVersion: 1.0\n",
        encoding="utf-8",
    )
    (metadata / "entry_points.txt").write_text(
        f"[{StoredRunGroup.SOURCES}]\nlisted = {MODULE}:ListedRuns\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


def sources(*names: str) -> StoredRunSources:
    """
    :param names: The names of the sources.
    :return: Sources of those names, each holding no runs.
    """
    return StoredRunSources(
        {name: (lambda: RunsInMemory(databases={URI: []})) for name in names}
    )


def test_a_source_an_installed_package_registers_is_found(registered):
    database = StoredRunSources.installed().database(URI, "listed")

    assert [entry.identifier for entry in database.entries()] == ["1", "2"]


def test_the_command_lists_the_runs_of_a_database(registered, monkeypatch, capsys):
    monkeypatch.setenv("CRAMERA_DATA", str(registered / "data"))

    main([URI, "--source", "listed"])

    assert capsys.readouterr().out.splitlines() == [
        "1\topen the drawer\tPR2\tkitchen",
        "2\t-\t-\t-",
    ]


def test_the_only_source_is_chosen_without_its_name():
    database = sources("robocasa").database(URI)

    assert database.entries() == []


def test_a_database_cannot_be_read_without_a_source():
    with pytest.raises(NoStoredRunSource) as refusal:
        sources().database(URI)
    assert StoredRunGroup.SOURCES in refusal.value.message()


def test_one_of_several_sources_must_be_named():
    with pytest.raises(StoredRunSourceNotChosen) as refusal:
        sources("robocasa", "laboratory").database(URI)
    assert refusal.value.offered == ["laboratory", "robocasa"]


def test_a_source_no_package_registers_is_refused():
    with pytest.raises(UnknownStoredRunSource) as refusal:
        sources("robocasa").database(URI, "laboratory")
    assert refusal.value.offered == ["robocasa"]


def test_a_run_the_database_does_not_hold_is_refused():
    source = RunsInMemory(databases={URI: []})
    database = StoredRunSources({"memory": lambda: source}).database(URI)

    with pytest.raises(UnknownStoredRun) as refusal:
        database.entry("3")
    assert refusal.value.message() == f"{URI} holds no run '3'; it holds 0 runs."


def test_a_run_the_database_holds_is_found_by_its_identifier():
    source = RunsInMemory(
        databases={
            URI: [
                StoredRun(Entry(identifier, task=task), States.of([]), kitchen_world)
                for identifier, task in (("1", None), ("2", "open"))
            ]
        }
    )
    database = StoredRunSources({"memory": lambda: source}).database(URI)

    assert database.entry("2").task == "open"
