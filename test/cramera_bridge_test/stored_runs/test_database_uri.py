"""
Showing the URI of a database of stored runs without its password, and naming the
database.
"""

from __future__ import annotations

import pytest

from cramera_bridge.exceptions import UnknownStoredRun
from cramera_bridge.stored_runs.database_uri import DatabaseUri

SERVER = "postgresql://robocasa:s3cret@db.lab.org:5432/task_runs?sslmode=require"
"""
A database on a server, reached with a password.
"""


def test_a_password_is_hidden():
    assert DatabaseUri(SERVER).shown() == (
        "postgresql://robocasa:***@db.lab.org:5432/task_runs?sslmode=require"
    )


@pytest.mark.parametrize(
    "uri",
    [
        "postgresql://robocasa@db.lab.org/task_runs",
        "sqlite:////work/task_runs.sqlite",
        "/work/task_runs.sqlite",
    ],
)
def test_a_uri_without_a_password_is_shown_as_it_is(uri):
    assert DatabaseUri(uri).shown() == uri


@pytest.mark.parametrize(
    "uri",
    [SERVER, "sqlite:////work/task_runs.sqlite", "/work/task_runs.sqlite"],
)
def test_the_database_is_named_without_its_server_directory_or_query(uri):
    assert DatabaseUri(uri).database_name() == "task_runs"


def test_a_uri_naming_no_database_gives_no_name():
    assert DatabaseUri("postgresql://robocasa:s3cret@db.lab.org").database_name() == ""


def test_a_refused_run_names_its_database_without_the_password():
    message = UnknownStoredRun("3", [], SERVER).message()

    assert "s3cret" not in message
    assert message.startswith("postgresql://robocasa:***@db.lab.org")


def test_a_text_naming_the_uri_or_its_password_names_neither():
    text = f"could not connect to {SERVER}: password 's3cret' refused"

    hidden = DatabaseUri(SERVER).hidden_in(text)

    assert hidden == (
        "could not connect to postgresql://robocasa:***@db.lab.org:5432/task_runs"
        "?sslmode=require: password '***' refused"
    )


def test_a_password_is_hidden_as_written_in_the_uri_and_decoded():
    uri = DatabaseUri("postgresql://robocasa:p%40ss@db.lab.org/task_runs")

    assert uri.hidden_in("p@ss and p%40ss") == "*** and ***"


def test_a_text_is_left_as_it_is_for_a_uri_without_a_password():
    assert DatabaseUri("sqlite:////work/runs.sqlite").hidden_in("no such table") == (
        "no such table"
    )
