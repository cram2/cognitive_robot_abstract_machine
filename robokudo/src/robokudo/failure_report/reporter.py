"""
The failure reporter of a running analysis engine.
"""

from __future__ import annotations

# %% Imports
import logging
import os
import shutil
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from types import TracebackType

from py_trees.display import unicode_tree
from rclpy.logging import get_logging_directory

from krrood.patterns.called_positionally import called_positionally
from robokudo.annotators.core import BaseAnnotator
from robokudo.defs import LOGGING_IDENTIFIER_MAIN_EXECUTABLE
from robokudo.failure_report.failure_record import FailureOrigin, FailureRecord
from robokudo.failure_report.recent_history import RecentFrames, RecentLogLines
from robokudo.failure_report.report import FailureReport
from robokudo.failure_report.report_database import (
    FailureReportDatabase,
    WrittenFailureReport,
)
from robokudo.failure_report.run_environment import AnnotatorParameters
from robokudo.pipeline import Pipeline

# %% Report directory


class ReportDirectoryProblem(Enum):
    """
    The situations in which no report can be written into a report directory, each with
    the reason a log line gives for it.
    """

    FILE_IN_THE_WAY = "a file is where the directory or one of its parents would be"
    """
    The directory or one of its parents that does not exist yet cannot be made.
    """

    NOT_WRITABLE = "the process may not write into it"
    """
    The directory, or the parent it would be made in, is not writable.
    """

    TOO_LITTLE_FREE_DISK_SPACE = "too little disk space is free"
    """
    The disk holding the directory has less free space than the report and the margin
    the reporter leaves free take.
    """

    FULL = "it holds as many bytes of reports as it may; move older reports away"
    """
    The zip archives in the directory and the reports being written into it, with the
    report, would take more than the reporter lets the directory hold.
    """


# %% Reports being written


@dataclass(kw_only=True)
class ReportWriting:
    """
    A report queued for or being written on the thread of a reporter.
    """

    archive_size_estimate: int
    """
    How many bytes the archive of the report takes at most, as
    :meth:`~robokudo.failure_report.report.FailureReport.estimate_archive_size` tells.
    """

    outcome: Future[Path]
    """
    The archive the report is written to, once it is written.
    """


# %% Reporter


@dataclass(kw_only=True, eq=False)
class FailureReporter:
    """
    Keeps what a running analysis engine recently saw, logged and failed with, and
    writes a failure report the first time each failure happens.

    It keeps the log lines of every logger in :attr:`recent_log_lines` until
    :meth:`close`, and writes reports one after another on a thread of their own.
    """

    analysis_engine_name: str
    """
    The name of the running analysis engine.
    """

    tree: Pipeline
    """
    The pipeline at the root of the behaviour tree of the analysis engine.
    """

    report_directory: Path = field(
        default_factory=lambda: Path.home() / "robokudo_failure_reports"
    )
    """
    The directory reports are written into; created when the first one is.
    """

    free_disk_space_margin: int = 1024 * 1024 * 1024
    """
    How many bytes a report leaves free on the disk of :attr:`report_directory` for
    everything else.
    """

    maximum_report_directory_size: int = 2 * 1024 * 1024 * 1024
    """
    How many bytes the zip archives in :attr:`report_directory` may take; no further
    reports are written once they would take more.
    """

    maximum_pending_reports: int = 4
    """
    How many reports may wait to be written at once; no further reports are written
    while that many wait.
    """

    maximum_dump_size: int = 32 * 1024 * 1024
    """
    How many bytes the failure dump of a report may take.
    """

    ros_log_capacity: int = 1024 * 1024
    """
    How many bytes of the end of the log file ROS writes for the process a report
    holds.
    """

    failure_capacity: int = 20
    """
    How many recent failures are kept and written into a report.
    """

    report_database: FailureReportDatabase | None = None
    """
    The database every written report is added to; None to add them to none.
    """

    recent_frames: RecentFrames = field(default_factory=RecentFrames)
    """
    The recent camera frames of the pipelines of :attr:`tree`.
    """

    recent_log_lines: RecentLogLines = field(default_factory=RecentLogLines)
    """
    The recent log lines of every logger.
    """

    recent_failures: deque[FailureRecord] = field(init=False, repr=False)
    """
    The recent failures, oldest first.
    """

    newest_exception: BaseException | None = field(init=False, default=None, repr=False)
    """
    The exception of the newest failure, which keeps the variables of its stack alive
    until a newer one replaces it; None until something fails.
    """

    reported_origins: set[FailureOrigin] = field(init=False, default_factory=set)
    """
    The origins of the failures a report was written for.
    """

    report_writer: ThreadPoolExecutor = field(init=False, repr=False)
    """
    Writes the reports one after another on a thread of its own.
    """

    report_writings: list[ReportWriting] = field(init=False, default_factory=list)
    """
    The reports handed to :attr:`report_writer` that were not yet written when the
    newest one was handed to it.
    """

    def __post_init__(self) -> None:
        """
        Start without failures and keep the log lines of every logger from now on.
        """
        self.recent_failures = deque(maxlen=self.failure_capacity)
        self.report_writer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="failure_report_writer"
        )
        logging.getLogger().addHandler(self.recent_log_lines)

    def remember_frames(self) -> None:
        """
        Keep the current camera frame of every pipeline of :attr:`tree`.
        """
        for behaviour in self.tree.iterate():
            if isinstance(behaviour, Pipeline):
                self.recent_frames.remember_frame(cas=behaviour.cas)

    def record_failure(self, *, exception: BaseException) -> Path | None:
        """
        Keep ``exception``, with the current camera frames, and write a report if no
        failure from the same origin was reported before.

        :return: The archive the report is written to, as :meth:`write_report` returns
            it; None if none is written.
        """
        self.remember_frames()
        failure = FailureRecord.from_exception(exception=exception)
        self.recent_failures.append(failure)
        self.newest_exception = exception
        if failure.origin in self.reported_origins:
            return None
        if self.has_full_report_queue():
            logging.getLogger(LOGGING_IDENTIFIER_MAIN_EXECUTABLE).warning(
                f"No failure report written for the {failure.origin.exception_type} in "
                f"{failure.failing_behaviour}: {self.maximum_pending_reports} reports "
                f"wait to be written; it is reported if it happens again"
            )
            return None
        self.reported_origins.add(failure.origin)
        return self.write_report()

    def has_full_report_queue(self) -> bool:
        """
        :return: Whether :attr:`maximum_pending_reports` reports wait to be written.
        """
        pending_reports = [
            writing for writing in self.report_writings if not writing.outcome.done()
        ]
        return len(pending_reports) >= self.maximum_pending_reports

    def report_directory_problem(
        self, *, archive_size_estimate: int
    ) -> ReportDirectoryProblem | None:
        """
        :param archive_size_estimate: How many bytes the archive of the report takes at
            most.
        :return: Why the report cannot be written into :attr:`report_directory`; None if
            it can.
        """
        existing_directory = next(
            directory
            for directory in (self.report_directory, *self.report_directory.parents)
            if directory.exists()
        )
        if not existing_directory.is_dir():
            return ReportDirectoryProblem.FILE_IN_THE_WAY
        if not os.access(existing_directory, os.W_OK | os.X_OK):
            return ReportDirectoryProblem.NOT_WRITABLE
        if (
            shutil.disk_usage(existing_directory).free
            < self.free_disk_space_margin + archive_size_estimate
        ):
            return ReportDirectoryProblem.TOO_LITTLE_FREE_DISK_SPACE
        written_size = sum(
            archive.stat().st_size
            for archive in self.report_directory.glob("[!.]*.zip")
        )
        writing_size = sum(
            writing.archive_size_estimate
            for writing in self.report_writings
            if not writing.outcome.done()
        )
        if (
            written_size + writing_size + archive_size_estimate
            > self.maximum_report_directory_size
        ):
            return ReportDirectoryProblem.FULL
        return None

    def write_report(self) -> Path | None:
        """
        Write what is kept now as a new report into :attr:`report_directory` on the
        thread of :attr:`report_writer`, unless :meth:`has_full_report_queue` or
        :meth:`report_directory_problem` says not to. Its archive appears once complete;
        why a report is not written or fails to be is logged.

        :return: The archive the report is written to; None if none is written.
        """
        if self.has_full_report_queue():
            logging.getLogger(LOGGING_IDENTIFIER_MAIN_EXECUTABLE).warning(
                f"No failure report written: {self.maximum_pending_reports} reports "
                f"wait to be written"
            )
            return None
        report = self.capture_report()
        archive_size_estimate = report.estimate_archive_size(
            maximum_dump_size=self.maximum_dump_size
        )
        problem = self.report_directory_problem(
            archive_size_estimate=archive_size_estimate
        )
        if problem is not None:
            logging.getLogger(LOGGING_IDENTIFIER_MAIN_EXECUTABLE).warning(
                f"No failure report written to {self.report_directory}: {problem.value}"
            )
            return None
        archive_path = self.report_directory / (
            f"robokudo_failure_report_{datetime.now():%Y-%m-%dT%H-%M-%S-%f}.zip"
        )
        outcome = self.report_writer.submit(
            self.write_report_archive, report=report, archive_path=archive_path
        )
        outcome.add_done_callback(self.log_report_write_failure)
        self.report_writings = [
            *(
                writing
                for writing in self.report_writings
                if not writing.outcome.done()
            ),
            ReportWriting(archive_size_estimate=archive_size_estimate, outcome=outcome),
        ]
        return archive_path

    def capture_report(self) -> FailureReport:
        """
        :return: A report of what is kept now, unaffected by what is kept later.
        """
        return FailureReport(
            analysis_engine_name=self.analysis_engine_name,
            annotator_parameters=[
                AnnotatorParameters.from_annotator(annotator=behaviour)
                for behaviour in self.tree.iterate()
                if isinstance(behaviour, BaseAnnotator)
            ],
            failures=list(self.recent_failures),
            log_lines=list(self.recent_log_lines.lines),
            frames=list(self.recent_frames.frames),
            newest_exception=self.newest_exception,
            ros_log=self.recent_ros_log(),
            behaviour_tree_state=unicode_tree(root=self.tree, show_status=True),
        )

    def write_report_archive(
        self, *, report: FailureReport, archive_path: Path
    ) -> Path:
        """
        Write ``report`` as the archive ``archive_path``, making its directory if needed,
        and add it to :attr:`report_database`, if there is one.

        :return: ``archive_path``.
        """
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        environment = report.write_archive(
            archive_path=archive_path, maximum_dump_size=self.maximum_dump_size
        )
        if self.report_database is not None:
            self.report_database.add_report(
                report=WrittenFailureReport(
                    archive_path=archive_path,
                    environment=environment,
                    failures=report.failures,
                )
            )
        logging.getLogger(LOGGING_IDENTIFIER_MAIN_EXECUTABLE).warning(
            f"Wrote a failure report to {archive_path}"
        )
        return archive_path

    @called_positionally
    def log_report_write_failure(self, report_write: Future[Path]) -> None:
        """
        Log the exception ``report_write`` failed with, if it failed.
        """
        exception = report_write.exception()
        if exception is None:
            return
        logging.getLogger(LOGGING_IDENTIFIER_MAIN_EXECUTABLE).error(
            f"Failed to write a failure report: {exception!r}", exc_info=exception
        )

    def wait_until_reports_written(self) -> None:
        """
        Wait until every report asked for so far is written or failed to be written.
        """
        wait([writing.outcome for writing in self.report_writings])

    def recent_ros_log(self) -> str | None:
        """
        :return: The last :attr:`ros_log_capacity` bytes of the log file ROS writes for
            this process; None if it writes none.
        """
        log_files = sorted(
            Path(get_logging_directory()).glob(f"*_{os.getpid()}_*.log"),
            key=lambda log_file: log_file.stat().st_mtime,
        )
        if not log_files:
            return None
        with log_files[-1].open("rb") as log_file:
            log_file.seek(max(0, log_files[-1].stat().st_size - self.ros_log_capacity))
            return log_file.read().decode(errors="replace")

    def close(self) -> None:
        """
        Stop keeping log lines, and stop writing reports once those asked for so far
        are written.
        """
        logging.getLogger().removeHandler(self.recent_log_lines)
        self.report_writer.shutdown(wait=True)


# %% Reporting failures of a block


@dataclass(kw_only=True)
class FailureReportingBlock:
    """
    A ``with`` block whose exception :attr:`reporter` records and reports, waiting until
    the report is written before the exception goes on.
    """

    reporter: FailureReporter
    """
    The reporter the exception is recorded with.
    """

    def __enter__(self) -> None:
        """
        Start the block.
        """
        return None

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        """
        Report ``exception``, if the block ended with one, and wait until the report is
        written.

        :return: False, so the exception goes on.
        """
        if isinstance(exception, Exception):
            self.reporter.record_failure(exception=exception)
            self.reporter.wait_until_reports_written()
        return False
