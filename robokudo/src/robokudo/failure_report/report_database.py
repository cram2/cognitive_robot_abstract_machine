"""
A database of the failure reports a running analysis engine wrote, whose failures and
run environments can be searched instead of opening every archive.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood.ormatic.utils import create_engine
from robokudo.failure_report.failure_record import FailureRecord
from robokudo.failure_report.run_environment import RunEnvironment

# %% Written report


@dataclass(kw_only=True)
class WrittenFailureReport:
    """
    A failure report written as a zip archive, with the parts of it a search of the
    database filters by.
    """

    archive_path: Path
    """
    The archive holding the whole report.
    """

    environment: RunEnvironment
    """
    The run environment the manifest of the archive holds.
    """

    failures: list[FailureRecord]
    """
    The recent failures the report holds, oldest first.
    """


# %% Database


@dataclass(kw_only=True)
class FailureReportDatabase:
    """
    The database written failure reports are added to, in the tables of the ORM
    interface of :mod:`robokudo`.
    """

    address: str
    """
    The SQLAlchemy database URL, such as ``sqlite:///failure_reports.sqlite`` or one of
    a PostgreSQL server a team shares.
    """

    engine: Engine = field(init=False, repr=False)
    """
    Connects to the database at :attr:`address`.
    """

    def __post_init__(self) -> None:
        """
        Connect to the database, making the tables of failure reports it lacks.
        """
        from robokudo.orm.ormatic_interface import Base

        self.engine = create_engine(self.address)
        Base.metadata.create_all(self.engine)

    def add_report(self, *, report: WrittenFailureReport) -> None:
        """
        Add ``report`` to the database.
        """
        with Session(self.engine) as session:
            session.add(to_data_access_object(source_object=report))
            session.commit()
