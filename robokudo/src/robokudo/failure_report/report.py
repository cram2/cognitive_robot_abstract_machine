"""
A failure report: one zip archive holding everything needed to understand a failure of
an analysis engine on another machine.
"""

from __future__ import annotations

# %% Imports
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import dill
import pydumpling
from pydumpling.options import DumpOptions
from rosidl_runtime_py import message_to_yaml

from krrood.adapters.json_serializer import to_json
from krrood.patterns.path_enumeration import PathEnumeration
from robokudo.cas import CAS
from robokudo.failure_report.failure_record import FailureRecord
from robokudo.failure_report.run_environment import (
    AnnotatorParameters,
    RunEnvironment,
)
from robokudo.io.frame_files import FrameFileWriter

# %% Archive layout


class FailureReportEntry(PathEnumeration):
    """
    The entries of a failure report archive, by their path inside it.
    """

    MANIFEST = Path("manifest.json")
    """
    The :class:`~robokudo.failure_report.run_environment.RunEnvironment`.
    """

    FAILURES = Path("failures.txt")
    """
    The recent failures, oldest first, each with the variables of its stack.
    """

    BEHAVIOUR_TREE = Path("behaviour_tree.txt")
    """
    The behaviour tree of the analysis engine, with the status of every behaviour when
    the report was written; absent if not known.

    A behaviour that raised still shows the status it had before.
    """

    LOG = Path("log.txt")
    """
    The recent log lines, oldest first.
    """

    ROS_LOG = Path("ros_log.txt")
    """
    The end of the log file ROS writes for the process, with the lines of its nodes and
    libraries such as tf2; absent if ROS writes none.

    .. note::
        ROS writes lines below the error level to the file in batches, so the newest of
        them may be missing.
    """

    FRAMES = Path("frames")
    """
    The recent camera frames, with their camera pose and color-to-depth ratio, as files
    :class:`~robokudo.io.file_reader_interface.RGBDFileReaderInterface` plays back.
    """

    QUERY = Path("query.yaml")
    """
    The query of the newest frame that has one; absent if none has.
    """

    FAILURE_DUMP = Path("failure.dump")
    """
    The stack of the newest failure with the values of all its variables, as
    :mod:`pydumpling` dumps it; absent if nothing failed.

    Open it with ``python -m pydumpling --debug failure.dump`` in a checkout of the
    reported code. Like any pickle, load only dumps from people you trust.
    """


# %% Report


@dataclass(kw_only=True)
class FailureReport:
    """
    What a running analysis engine knew about its recent failures.
    """

    analysis_engine_name: str
    """
    The name of the analysis engine.
    """

    annotator_parameters: list[AnnotatorParameters]
    """
    The parameters of every annotator in the tree of the analysis engine.
    """

    failures: list[FailureRecord]
    """
    The recent failures, oldest first.
    """

    log_lines: list[str]
    """
    The recent log lines, oldest first.
    """

    frames: list[CAS]
    """
    The recent camera frames, oldest first.
    """

    newest_exception: BaseException | None
    """
    The exception of the newest failure, with its stack; None if nothing failed.
    """

    ros_log: str | None = None
    """
    The end of the log file ROS writes for the process; None if it writes none.
    """

    behaviour_tree_state: str | None = None
    """
    The behaviour tree of the analysis engine, with the status of every behaviour, as
    :func:`py_trees.display.unicode_tree` draws it; None if not known.
    """

    def estimate_archive_size(self, *, maximum_dump_size: int) -> int:
        """
        :param maximum_dump_size: The most bytes the failure dump may take.
        :return: How many bytes the archive takes at most, counting the frames at their
            uncompressed size and leaving out the few kilobytes of the manifest, the
            query and the camera observations.
        """
        texts = [
            *self.log_lines,
            *(failure.to_text() for failure in self.failures),
            self.ros_log or "",
            self.behaviour_tree_state or "",
        ]
        text_size = sum(len(text.encode()) for text in texts)
        image_size = sum(
            frame.color_image.nbytes + frame.depth_image.nbytes for frame in self.frames
        )
        dump_size = 0 if self.newest_exception is None else maximum_dump_size
        return text_size + image_size + dump_size

    def write_archive(self, *, archive_path: Path, maximum_dump_size: int) -> None:
        """
        Write the report, with the :class:`RunEnvironment` recorded now, as the zip
        archive ``archive_path``, laid out as :class:`FailureReportEntry` lists.

        The archive appears at ``archive_path`` only once it is complete.

        :param archive_path: The path of the archive, ending in ``.zip``, in an existing
            directory.
        :param maximum_dump_size: The most bytes the failure dump may take.
        """
        partial_archive_path = archive_path.with_name(
            f".{archive_path.stem}.partial{archive_path.suffix}"
        )
        with TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            environment = RunEnvironment.from_analysis_engine(
                analysis_engine_name=self.analysis_engine_name,
                annotator_parameters=self.annotator_parameters,
            )
            (directory / FailureReportEntry.MANIFEST).write_text(
                json.dumps(to_json(environment), indent=2)
            )
            (directory / FailureReportEntry.FAILURES).write_text(
                "\n".join(failure.to_text() for failure in self.failures)
            )
            (directory / FailureReportEntry.LOG).write_text("\n".join(self.log_lines))
            if self.ros_log is not None:
                (directory / FailureReportEntry.ROS_LOG).write_text(self.ros_log)
            if self.behaviour_tree_state is not None:
                (directory / FailureReportEntry.BEHAVIOUR_TREE).write_text(
                    self.behaviour_tree_state
                )
            frame_directory = directory / FailureReportEntry.FRAMES
            frame_directory.mkdir()
            frame_writer = FrameFileWriter(
                target_directory=frame_directory,
                records_camera_pose_and_color_to_depth_ratio=True,
            )
            for frame in self.frames:
                frame_writer.write_frame(cas=frame)
            queries = [frame.query for frame in self.frames if frame.query is not None]
            if queries:
                (directory / FailureReportEntry.QUERY).write_text(
                    message_to_yaml(queries[-1])
                )
            if self.newest_exception is not None:
                self.write_failure_dump(
                    dump_path=directory / FailureReportEntry.FAILURE_DUMP,
                    maximum_dump_size=maximum_dump_size,
                )
            try:
                shutil.make_archive(
                    base_name=str(partial_archive_path.with_suffix("")),
                    format="zip",
                    root_dir=directory,
                )
                partial_archive_path.replace(archive_path)
            finally:
                partial_archive_path.unlink(missing_ok=True)

    def write_failure_dump(self, *, dump_path: Path, maximum_dump_size: int) -> None:
        """
        Write the stack of :attr:`newest_exception` with its variables whole to
        ``dump_path``, or bounded as :class:`~pydumpling.options.DumpOptions` bounds them
        by default if whole they take more than ``maximum_dump_size`` bytes.
        A variable pickle cannot find the class of by its name is dumped as a stand-in.
        """
        pickles_by_reference = dill.settings["byref"]
        dill.settings["byref"] = True
        try:
            for options in (
                DumpOptions.unlimited(),
                DumpOptions(max_dump_bytes=maximum_dump_size),
            ):
                pydumpling.save_dumping(
                    dump_path,
                    exc_info=(
                        type(self.newest_exception),
                        self.newest_exception,
                        self.newest_exception.__traceback__,
                    ),
                    options=options,
                )
                if dump_path.exists() and dump_path.stat().st_size <= maximum_dump_size:
                    return
            dump_path.unlink(missing_ok=True)
        finally:
            dill.settings["byref"] = pickles_by_reference
