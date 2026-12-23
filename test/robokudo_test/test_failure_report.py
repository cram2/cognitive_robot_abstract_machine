"""
Tests of the failure reports of :mod:`robokudo.failure_report`.
"""

from __future__ import annotations

# %% Imports
import gc
import importlib.util
import inspect
import json
import logging
import os
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path
from secrets import token_hex
from threading import Event, Thread, current_thread
from types import ModuleType, SimpleNamespace

import numpy as np
import pydumpling
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session
from py_trees.behaviours import Success
from py_trees.blackboard import Blackboard
from py_trees.display import unicode_tree
from rclpy.client import Client
from rclpy.node import Node
from std_srvs.srv import Trigger
from robokudo_msgs.action import Query
from rosidl_runtime_py import message_to_yaml
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Point2Dimensional
from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel
from semantic_digital_twin.datastructures.camera_resolution import CameraResolution
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import Camera
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from krrood.adapters.json_serializer import from_json
from robokudo.annotators.testing import SlowAnnotator
from robokudo.cas import CAS, CASViews
from robokudo.descriptors.camera_configs.config_filereader_playback import (
    FileReaderCameraConfig,
)
from robokudo.failure_report.failure_dump import (
    DumpEntry,
    ExceptionChaining,
    FileNotDumped,
    ValueTooLargeToDump,
)
from robokudo.failure_report.failure_record import FailureOrigin, FailureRecord
from robokudo.failure_report.recent_history import RecentFrames, RecentLogLines
from robokudo.failure_report.report import FailureReport, FailureReportEntry
from robokudo.failure_report.reporter import FailureReporter, ReportDirectoryProblem
from robokudo.failure_report.report_database import (
    FailureReportDatabase,
    WrittenFailureReport,
)
from robokudo.failure_report.run_environment import (
    AnnotatorParameters,
    RunEnvironment,
)
from robokudo.identifier import BBIdentifier
from robokudo.io.file_reader_interface import RGBDFileReaderInterface
from robokudo.io.frame_files import FrameFileWriter
from robokudo.pipeline import Pipeline
from robokudo.types.camera import CameraObservation
from robokudo.types.cv import ColorToDepthRatio
from robokudo.utils.error_handling import (
    clear_blackboard_exception,
    raise_to_blackboard,
)
from robokudo.vis.cv_visualizer import CVKey, CVVisualizer
from robokudo.vis.visualizer import Visualizer

from .dataset import module_of_another_checkout as module_of_another_checkout_dataset
from ._failing_behaviours import (
    CountsPicklingAttempts,
    LogsWhileSettingUp,
    PerceptionFailedOnPurpose,
    RaisesHoldingAValue,
    RaisesHoldingAnUnimportableClass,
    PicklesOnlyOnce,
    RaisesFromAFailureNeverRaised,
    RaisesFromAnotherFailure,
    RaisesInDeepRecursion,
    RaisesInItsWorkerThread,
    RaisesManyFailuresAtOnce,
    RaisesWhileCleaningUp,
    RaisesHoldingTwoValues,
    RaisesOnceThenFails,
    RaisesToTheBlackboard,
    RaisesWhileSettingUp,
    RecordsBeingPickled,
    SharesAnUnpicklablePart,
    fail_on_purpose,
    fill_the_disk,
    raised_failure,
)
from ._perception_process import (
    EngineLoggingWhileBuilt,
    EngineRunningABehaviour,
    robokudo_of_its_own,
)
from ._perception_world import wait_until

# %% Fixtures


@pytest.fixture
def recorded_frames(cup_on_counter_directory: Path) -> list[CAS]:
    """
    The recorded cup-on-counter frames, each read into a CAS of its own.
    """
    reader = RGBDFileReaderInterface(
        camera_configuration=FileReaderCameraConfig(
            target_directory=str(cup_on_counter_directory),
            loop=False,
            color_to_depth_ratio=ColorToDepthRatio(),
        )
    )
    frames = []
    while reader.has_new_data():
        cas = CAS()
        reader.set_data(cas=cas, world=World())
        frames.append(cas)
    return frames


@pytest.fixture
def frame_with_a_camera_pose() -> CAS:
    """
    A frame whose camera pose is known and whose depth image is half the size of its
    color image.
    """
    camera_model = PinholeCameraModel(
        image_resolution=CameraResolution(width=4, height=2),
        focal_length_x=10.0,
        focal_length_y=10.0,
        principal_point=Point2Dimensional(x=2.0, y=1.0),
    )
    camera_frame = Body(name=PrefixedName(name="camera_optical_frame"))
    frame = CAS(timestamp=123_456_789)
    frame.color_image = np.zeros((2, 4, 3), dtype=np.uint8)
    frame.depth_image = np.zeros((1, 2), dtype=np.uint16)
    frame.color_to_depth_ratio = ColorToDepthRatio(horizontal=0.5, vertical=0.5)
    frame.camera_observation = CameraObservation(
        camera=Camera(
            name=PrefixedName(name="camera"),
            root=camera_frame,
            camera_model=camera_model,
        ),
        effective_camera_model=camera_model,
        world_T_camera=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1.0,
            y=2.0,
            z=3.0,
            yaw=0.5,
            reference_frame=Body(name=PrefixedName(name="map")),
            child_frame=camera_frame,
        ),
        timestamp_nanoseconds=frame.timestamp,
    )
    return frame


def played_back_frame(*, frame_directory: Path) -> CAS:
    """
    :return: The first frame in ``frame_directory``, played back by a file reader
        configured for depth images as large as their color images and without a
        camera pose.
    """
    reader = RGBDFileReaderInterface(
        camera_configuration=FileReaderCameraConfig(
            target_directory=str(frame_directory),
            loop=False,
            color_to_depth_ratio=ColorToDepthRatio(),
        )
    )
    frame = CAS()
    reader.set_data(cas=frame, world=World())
    return frame


@pytest.fixture
def reporter(tmp_path: Path) -> Iterator[FailureReporter]:
    """
    A failure reporter of an empty pipeline, reporting into a temporary directory.
    """
    reporter = FailureReporter(
        analysis_engine_name="FailureReportTest",
        tree=Pipeline("Perception"),
        report_directory=tmp_path / "reports",
    )
    yield reporter
    reporter.close()


@pytest.fixture
def blocked_report_directory(tmp_path: Path) -> Path:
    """
    A report directory that cannot be made, since a file is where its parent would be.
    """
    file_in_the_way = tmp_path / "file_in_the_way"
    file_in_the_way.write_text("")
    return file_in_the_way / "reports"


@pytest.fixture
def report_database(tmp_path: Path) -> FailureReportDatabase:
    """
    A failure report database in a temporary SQLite file.
    """
    return FailureReportDatabase(
        address=f"sqlite:///{tmp_path / 'failure_reports.sqlite'}"
    )


def stored_written_reports(
    *, database: FailureReportDatabase
) -> list[WrittenFailureReport]:
    """
    :return: The written reports ``database`` holds, loaded back.
    """
    from robokudo.orm.ormatic_interface import WrittenFailureReportDAO

    with Session(database.engine) as session:
        return [
            row.from_data_access_object()
            for row in session.scalars(select(WrittenFailureReportDAO))
        ]


def extracted_report(*, archive_path: Path, directory: Path) -> Path:
    """
    :return: ``directory``, holding the extracted report ``archive_path``.
    """
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(directory)
    return directory


# %% Failure records


def test_record_names_the_failing_behaviour_and_where_it_raised() -> None:
    behaviour = RaisesHoldingAValue()

    record = FailureRecord.from_exception(exception=raised_failure(behaviour))

    assert record.failing_behaviour == behaviour.name
    assert record.origin == FailureOrigin(
        exception_type=(
            f"{PerceptionFailedOnPurpose.__module__}."
            f"{PerceptionFailedOnPurpose.__qualname__}"
        ),
        file_name=inspect.getsourcefile(RaisesHoldingAValue),
        line_number=behaviour.raising_line,
    )


def test_record_lists_the_variables_of_the_failing_frame() -> None:
    behaviour = RaisesHoldingAValue()

    record = FailureRecord.from_exception(exception=raised_failure(behaviour))

    assert repr(behaviour.held_value) in record.traceback_with_variables


def test_record_shortens_long_variables() -> None:
    behaviour = RaisesHoldingAValue(held_value="x" * 50)

    record = FailureRecord.from_exception(
        exception=raised_failure(behaviour), maximum_variable_length=10
    )

    assert repr(behaviour.held_value)[:10] in record.traceback_with_variables
    assert repr(behaviour.held_value) not in record.traceback_with_variables


def test_record_holds_the_stack_of_the_exception_a_failure_was_raised_from() -> None:
    behaviour = RaisesFromAnotherFailure()

    record = FailureRecord.from_exception(exception=raised_failure(behaviour))

    assert behaviour.fail_with_the_cause.__name__ in record.to_text()
    assert repr(behaviour.cause_value) in record.to_text()


def test_record_holds_the_stack_of_the_exception_a_failure_was_raised_handling() -> (
    None
):
    record = FailureRecord.from_exception(
        exception=raised_failure(RaisesWhileCleaningUp())
    )

    assert record.to_text().count("Traceback (most recent call last)") == 2


def test_record_holds_every_frame_of_a_deep_recursion() -> None:
    behaviour = RaisesInDeepRecursion()

    record = FailureRecord.from_exception(exception=raised_failure(behaviour))

    assert (
        record.to_text().count(f"in {behaviour.descend.__name__}\n")
        == behaviour.depth + 1
    )


def test_record_holds_every_failure_of_an_exception_group() -> None:
    behaviour = RaisesManyFailuresAtOnce()
    with pytest.raises(ExceptionGroup) as raised:
        behaviour.update()

    record = FailureRecord.from_exception(exception=raised.value)

    assert (
        record.to_text().count(PerceptionFailedOnPurpose().error_message())
        == behaviour.failure_count
    )


def test_record_holds_the_stacks_of_all_threads() -> None:
    release = Event()
    waiting = Thread(target=release.wait, name="WaitsForTheTest", daemon=True)
    waiting.start()

    record = FailureRecord.from_exception(
        exception=raised_failure(RaisesHoldingAValue())
    )
    release.set()
    waiting.join()

    assert waiting.name in record.to_text()
    assert f"in {Event.wait.__name__}\n" in record.to_text()


def test_record_of_a_threaded_annotator_holds_the_frame_its_worker_raised_in() -> None:
    annotator = RaisesInItsWorkerThread()
    annotator.initialise()
    annotator.update()

    with pytest.raises(PerceptionFailedOnPurpose) as raised:
        annotator.update()
    record = FailureRecord.from_exception(exception=raised.value)

    assert record.origin.line_number == (
        inspect.getsourcelines(RaisesInItsWorkerThread.compute)[1] + 2
    )
    assert repr(annotator.held_value) in record.to_text()


def test_record_of_an_exception_never_raised_has_no_location() -> None:
    record = FailureRecord.from_exception(exception=PerceptionFailedOnPurpose())

    assert record.origin.file_name is None
    assert record.origin.line_number is None
    assert record.failing_behaviour is None


# %% Recent history


def test_recent_log_lines_keep_only_the_newest() -> None:
    log_lines = RecentLogLines(capacity=2, line_format="%(message)s")
    logger = logging.getLogger("test_recent_log_lines_keep_only_the_newest")
    logger.addHandler(log_lines)

    for message in ("first", "second", "third"):
        logger.warning(message)
    logger.removeHandler(log_lines)

    assert list(log_lines.lines) == ["second", "third"]


def test_recent_frames_keep_only_the_newest(recorded_frames: list[CAS]) -> None:
    recent_frames = RecentFrames(capacity=1)

    for frame in recorded_frames:
        recent_frames.remember_frame(cas=frame)

    assert [frame.timestamp for frame in recent_frames.frames] == [
        recorded_frames[-1].timestamp
    ]


def test_recent_frames_keep_a_frame_once(recorded_frames: list[CAS]) -> None:
    recent_frames = RecentFrames()

    recent_frames.remember_frame(cas=recorded_frames[0])
    recent_frames.remember_frame(cas=recorded_frames[0])

    assert len(recent_frames.frames) == 1


def test_recent_frames_skip_a_cas_without_a_complete_frame() -> None:
    recent_frames = RecentFrames()

    recent_frames.remember_frame(cas=CAS())

    assert len(recent_frames.frames) == 0


def test_kept_frame_keeps_the_images_as_read(recorded_frames: list[CAS]) -> None:
    recent_frames = RecentFrames()
    read_frame = recorded_frames[0]
    color_image_as_read = read_frame.color_image.copy()

    recent_frames.remember_frame(cas=read_frame)
    read_frame.color_image[:] = 0

    assert np.array_equal(recent_frames.frames[0].color_image, color_image_as_read)


def test_kept_frame_keeps_the_color_to_depth_ratio(
    frame_with_a_camera_pose: CAS,
) -> None:
    recent_frames = RecentFrames()

    recent_frames.remember_frame(cas=frame_with_a_camera_pose)

    assert (
        recent_frames.frames[0].color_to_depth_ratio
        == frame_with_a_camera_pose.color_to_depth_ratio
    )


# %% Run environment


@pytest.fixture
def module_of_another_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> ModuleType:
    """
    A module loaded from a git checkout of its own, with one commit.
    """
    checkout = tmp_path / "another_checkout"
    checkout.mkdir()
    source_path = Path(module_of_another_checkout_dataset.__file__)
    module_path = checkout / source_path.name
    shutil.copy(source_path, module_path)
    for git_arguments in (
        ["init", "--quiet"],
        ["add", module_path.name],
        ["-c", "user.name=Test", "-c", "user.email=test@example.com", "commit"]
        + ["--quiet", "--message", "Add the module"],
    ):
        subprocess.run(["git", *git_arguments], cwd=checkout, check=True)
    specification = importlib.util.spec_from_file_location(
        "module_of_another_checkout", module_path
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, specification.name, module)
    return module


def test_environment_records_the_checkout_of_every_loaded_module(
    module_of_another_checkout: ModuleType,
) -> None:
    checkout = Path(module_of_another_checkout.__file__).parent

    environment = RunEnvironment.from_analysis_engine(
        analysis_engine_name="FailureReportTest", annotator_parameters=[]
    )

    [source_version] = [
        source_version
        for source_version in environment.source_versions
        if source_version.checkout_directory == checkout
    ]
    assert (
        source_version.commit
        == subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=checkout,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )


# %% Reports


def test_report_manifest_holds_the_environment_with_the_annotator_parameters(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "report.zip"
    failure_report = FailureReport(
        analysis_engine_name="FailureReportTest",
        annotator_parameters=[
            AnnotatorParameters(
                annotator_name="Annotator",
                annotator_type="annotators.Annotator",
                parameters={"threshold": "0.5"},
            )
        ],
        failures=[],
        log_lines=[],
        frames=[],
        newest_exception=None,
    )

    failure_report.write_archive(
        archive_path=archive_path, maximum_dump_size=1024 * 1024
    )

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    environment = from_json(
        json.loads((report / FailureReportEntry.MANIFEST).read_text())
    )
    assert isinstance(environment, RunEnvironment)
    assert environment.analysis_engine_name == failure_report.analysis_engine_name
    assert environment.annotator_parameters == failure_report.annotator_parameters


def test_report_holds_the_failures_and_log_lines(tmp_path: Path) -> None:
    failures = [
        FailureRecord.from_exception(exception=raised_failure(RaisesHoldingAValue()))
    ]
    log_lines = ["first line", "second line"]
    archive_path = tmp_path / "report.zip"

    FailureReport(
        analysis_engine_name="FailureReportTest",
        annotator_parameters=[],
        failures=failures,
        log_lines=log_lines,
        frames=[],
        newest_exception=None,
    ).write_archive(archive_path=archive_path, maximum_dump_size=1024 * 1024)

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    assert (report / FailureReportEntry.FAILURES).read_text() == failures[0].to_text()
    assert (report / FailureReportEntry.LOG).read_text() == "\n".join(log_lines)


def test_report_frames_play_back(recorded_frames: list[CAS], tmp_path: Path) -> None:
    archive_path = tmp_path / "report.zip"

    FailureReport(
        analysis_engine_name="FailureReportTest",
        annotator_parameters=[],
        failures=[],
        log_lines=[],
        frames=recorded_frames,
        newest_exception=None,
    ).write_archive(archive_path=archive_path, maximum_dump_size=1024 * 1024)

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    reader = RGBDFileReaderInterface(
        camera_configuration=FileReaderCameraConfig(
            target_directory=str(report / FailureReportEntry.FRAMES),
            loop=False,
            color_to_depth_ratio=ColorToDepthRatio(),
        )
    )
    assert reader.frame_timestamps == [
        str(frame.timestamp) for frame in recorded_frames
    ]
    for frame in recorded_frames:
        assert np.array_equal(
            reader.loaded_data[str(frame.timestamp)][CASViews.DEPTH_IMAGE],
            frame.depth_image,
        )


def test_report_frames_play_back_their_color_images_exactly(
    recorded_frames: list[CAS], tmp_path: Path
) -> None:
    archive_path = tmp_path / "report.zip"

    FailureReport(
        analysis_engine_name="FailureReportTest",
        annotator_parameters=[],
        failures=[],
        log_lines=[],
        frames=recorded_frames,
        newest_exception=None,
    ).write_archive(archive_path=archive_path, maximum_dump_size=1024 * 1024)

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    reader = RGBDFileReaderInterface(
        camera_configuration=FileReaderCameraConfig(
            target_directory=str(report / FailureReportEntry.FRAMES),
            loop=False,
            color_to_depth_ratio=ColorToDepthRatio(),
        )
    )
    for frame in recorded_frames:
        assert np.array_equal(
            reader.loaded_data[str(frame.timestamp)][CASViews.COLOR_IMAGE],
            frame.color_image,
        )


def test_report_frames_play_back_with_their_camera_pose(
    frame_with_a_camera_pose: CAS, tmp_path: Path
) -> None:
    archive_path = tmp_path / "report.zip"
    recorded_pose = frame_with_a_camera_pose.camera_observation.world_T_camera

    FailureReport(
        analysis_engine_name="FailureReportTest",
        annotator_parameters=[],
        failures=[],
        log_lines=[],
        frames=[frame_with_a_camera_pose],
        newest_exception=None,
    ).write_archive(archive_path=archive_path, maximum_dump_size=1024 * 1024)

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    played_back_pose = played_back_frame(
        frame_directory=report / FailureReportEntry.FRAMES
    ).camera_observation.world_T_camera
    assert played_back_pose.reference_frame.name == recorded_pose.reference_frame.name
    assert np.allclose(played_back_pose.to_np(), recorded_pose.to_np())


def test_report_frames_play_back_with_their_color_to_depth_ratio(
    frame_with_a_camera_pose: CAS, tmp_path: Path
) -> None:
    archive_path = tmp_path / "report.zip"

    FailureReport(
        analysis_engine_name="FailureReportTest",
        annotator_parameters=[],
        failures=[],
        log_lines=[],
        frames=[frame_with_a_camera_pose],
        newest_exception=None,
    ).write_archive(archive_path=archive_path, maximum_dump_size=1024 * 1024)

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    played_back = played_back_frame(frame_directory=report / FailureReportEntry.FRAMES)
    assert (
        played_back.color_to_depth_ratio
        == frame_with_a_camera_pose.color_to_depth_ratio
    )


def test_report_holds_the_query_of_the_newest_frame(
    recorded_frames: list[CAS], tmp_path: Path
) -> None:
    for number, frame in enumerate(recorded_frames):
        frame.query = Query.Goal(query=f"query {number}")
    archive_path = tmp_path / "report.zip"

    FailureReport(
        analysis_engine_name="FailureReportTest",
        annotator_parameters=[],
        failures=[],
        log_lines=[],
        frames=recorded_frames,
        newest_exception=None,
    ).write_archive(archive_path=archive_path, maximum_dump_size=1024 * 1024)

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    assert (report / FailureReportEntry.QUERY).read_text() == message_to_yaml(
        recorded_frames[-1].query
    )


def test_report_without_a_query_has_no_query_entry(
    recorded_frames: list[CAS], tmp_path: Path
) -> None:
    archive_path = tmp_path / "report.zip"

    FailureReport(
        analysis_engine_name="FailureReportTest",
        annotator_parameters=[],
        failures=[],
        log_lines=[],
        frames=recorded_frames,
        newest_exception=None,
    ).write_archive(archive_path=archive_path, maximum_dump_size=1024 * 1024)

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    assert not (report / FailureReportEntry.QUERY).exists()


# %% Reporter


def test_first_failure_of_an_origin_writes_a_report(
    reporter: FailureReporter,
) -> None:
    archive_path = reporter.record_failure(
        exception=raised_failure(RaisesHoldingAValue())
    )
    reporter.wait_until_reports_written()

    assert list(reporter.report_directory.iterdir()) == [archive_path]


def test_failure_from_a_reported_origin_writes_no_report(
    reporter: FailureReporter,
) -> None:
    behaviour = RaisesHoldingAValue()
    reporter.record_failure(exception=raised_failure(behaviour))

    archive_path = reporter.record_failure(exception=raised_failure(behaviour))

    assert archive_path is None
    assert len(reporter.recent_failures) == 2


def test_reporter_keeps_the_frame_the_failure_happened_on(
    reporter: FailureReporter, recorded_frames: list[CAS]
) -> None:
    reporter.tree.cas = recorded_frames[0]

    reporter.record_failure(exception=raised_failure(RaisesHoldingAValue()))

    assert [frame.timestamp for frame in reporter.recent_frames.frames] == [
        recorded_frames[0].timestamp
    ]


def test_reporter_keeps_log_lines_until_closed(reporter: FailureReporter) -> None:
    logger = logging.getLogger("test_reporter_keeps_log_lines_until_closed")

    logger.warning("while open")
    reporter.close()
    logger.warning("after closing")

    assert [line for line in reporter.recent_log_lines.lines if "while open" in line]
    assert not [
        line for line in reporter.recent_log_lines.lines if "after closing" in line
    ]


def test_exception_raised_to_the_blackboard_is_recorded(
    reporter: FailureReporter,
) -> None:
    Blackboard().set(BBIdentifier.FAILURE_REPORTER, reporter)
    exception = raised_failure(RaisesHoldingAValue())

    raise_to_blackboard(exception)

    assert reporter.recent_failures[-1].origin == (
        FailureRecord.from_exception(exception=exception).origin
    )


def test_clearing_the_blackboard_exception_records_no_failure(
    reporter: FailureReporter,
) -> None:
    Blackboard().set(BBIdentifier.FAILURE_REPORTER, reporter)
    raise_to_blackboard(raised_failure(RaisesHoldingAValue()))

    clear_blackboard_exception()

    assert len(reporter.recent_failures) == 1
    assert Blackboard().get(BBIdentifier.BLACKBOARD_EXCEPTION_NAME) is None


def test_report_is_written_on_another_thread_than_it_is_asked_for_on(
    reporter: FailureReporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    writing_threads = []
    monkeypatch.setattr(
        FailureReport,
        "write_archive",
        lambda report, *, archive_path, maximum_dump_size: writing_threads.append(
            current_thread()
        ),
    )

    reporter.write_report()
    reporter.wait_until_reports_written()

    assert writing_threads
    assert current_thread() not in writing_threads


def test_report_holds_what_was_kept_when_it_was_asked_for(
    reporter: FailureReporter, tmp_path: Path
) -> None:
    logger = logging.getLogger("test_report_holds_what_was_kept_when_it_was_asked_for")

    archive_path = reporter.write_report()
    logger.warning("logged after the report was asked for")
    reporter.wait_until_reports_written()

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    assert "logged after the report was asked for" not in (
        (report / FailureReportEntry.LOG).read_text()
    )


def test_closing_the_reporter_finishes_the_reports_asked_for(
    reporter: FailureReporter,
) -> None:
    archive_path = reporter.write_report()

    reporter.close()

    assert list(reporter.report_directory.iterdir()) == [archive_path]


def test_report_failing_to_be_written_leaves_no_file_behind(
    reporter: FailureReporter,
    recorded_frames: list[CAS],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reporter.recent_frames.remember_frame(cas=recorded_frames[0])
    monkeypatch.setattr(FrameFileWriter, "write_frame", fail_on_purpose)

    reporter.write_report()
    reporter.wait_until_reports_written()

    assert list(reporter.report_directory.iterdir()) == []


def test_failure_beyond_the_maximum_pending_reports_is_named_but_not_reported(
    reporter: FailureReporter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    writing_may_finish = Event()
    monkeypatch.setattr(
        FailureReport,
        "write_archive",
        lambda report, *, archive_path, maximum_dump_size: writing_may_finish.wait(),
    )
    reporter.maximum_pending_reports = 1
    behaviour = RaisesHoldingAValue()
    reporter.write_report()

    with caplog.at_level(logging.WARNING):
        archive_path = reporter.record_failure(exception=raised_failure(behaviour))
    writing_may_finish.set()

    assert archive_path is None
    assert [
        record for record in caplog.records if behaviour.name in record.getMessage()
    ]


def test_failure_not_reported_for_pending_reports_is_reported_when_it_happens_again(
    reporter: FailureReporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    writing_may_finish = Event()
    write_archive = FailureReport.write_archive
    monkeypatch.setattr(
        FailureReport,
        "write_archive",
        lambda report, *, archive_path, maximum_dump_size: writing_may_finish.wait(),
    )
    reporter.maximum_pending_reports = 1
    behaviour = RaisesHoldingAValue()
    reporter.write_report()
    reporter.record_failure(exception=raised_failure(behaviour))
    writing_may_finish.set()
    reporter.wait_until_reports_written()
    monkeypatch.setattr(FailureReport, "write_archive", write_archive)

    archive_path = reporter.record_failure(exception=raised_failure(behaviour))
    reporter.wait_until_reports_written()

    assert archive_path.exists()


def test_disk_filling_up_while_a_report_is_written_leaves_no_file(
    reporter: FailureReporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(zipfile.ZipFile, "write", fill_the_disk)

    reporter.write_report()
    reporter.wait_until_reports_written()

    assert list(reporter.report_directory.iterdir()) == []


def test_failure_with_a_blocked_report_directory_writes_no_report(
    reporter: FailureReporter, blocked_report_directory: Path
) -> None:
    reporter.report_directory = blocked_report_directory

    archive_path = reporter.record_failure(
        exception=raised_failure(RaisesHoldingAValue())
    )
    reporter.wait_until_reports_written()

    assert archive_path is None
    assert not blocked_report_directory.exists()


def test_report_without_free_disk_space_beyond_the_margin_is_not_written(
    reporter: FailureReporter,
) -> None:
    reporter.free_disk_space_margin = (
        shutil.disk_usage(reporter.report_directory.parent).total + 1
    )

    archive_path = reporter.write_report()
    reporter.wait_until_reports_written()

    assert archive_path is None
    assert not reporter.report_directory.exists()


def test_report_needs_free_disk_space_for_its_size_beyond_the_margin(
    reporter: FailureReporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_size_estimate = 1000
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda path: SimpleNamespace(
            free=reporter.free_disk_space_margin + archive_size_estimate
        ),
    )

    assert (
        reporter.report_directory_problem(archive_size_estimate=archive_size_estimate)
        is None
    )
    assert (
        reporter.report_directory_problem(
            archive_size_estimate=archive_size_estimate + 1
        )
        is ReportDirectoryProblem.TOO_LITTLE_FREE_DISK_SPACE
    )


def test_report_beyond_the_maximum_report_directory_size_is_not_written(
    reporter: FailureReporter,
) -> None:
    reporter.free_disk_space_margin = 0
    reporter.report_directory.mkdir()
    earlier_report = reporter.report_directory / "earlier_report.zip"
    earlier_report.write_bytes(bytes(1000))
    archive_size_estimate = 500
    reporter.maximum_report_directory_size = (
        earlier_report.stat().st_size + archive_size_estimate
    )

    assert (
        reporter.report_directory_problem(archive_size_estimate=archive_size_estimate)
        is None
    )
    assert (
        reporter.report_directory_problem(
            archive_size_estimate=archive_size_estimate + 1
        )
        is ReportDirectoryProblem.FULL
    )


def test_reports_being_written_count_towards_the_maximum_report_directory_size(
    reporter: FailureReporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    reporter.free_disk_space_margin = 0
    archive_size_estimate = reporter.capture_report().estimate_archive_size(
        maximum_dump_size=reporter.maximum_dump_size
    )
    reporter.maximum_report_directory_size = archive_size_estimate * 3 // 2
    writing_may_finish = Event()
    monkeypatch.setattr(
        FailureReport,
        "write_archive",
        lambda report, *, archive_path, maximum_dump_size: writing_may_finish.wait(),
    )

    first_archive_path = reporter.write_report()
    second_archive_path = reporter.write_report()
    writing_may_finish.set()

    assert first_archive_path is not None
    assert second_archive_path is None


def test_report_holds_the_status_of_every_behaviour_of_the_tree(
    reporter: FailureReporter, tmp_path: Path
) -> None:
    behaviour = Success(name="SucceedsAlways")
    reporter.tree.add_child(behaviour)
    behaviour.tick_once()

    archive_path = reporter.write_report()
    reporter.wait_until_reports_written()

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    assert (report / FailureReportEntry.BEHAVIOUR_TREE).read_text() == unicode_tree(
        root=reporter.tree, show_status=True
    )


# %% Report database


def test_written_report_is_added_to_the_report_database(
    reporter: FailureReporter, report_database: FailureReportDatabase
) -> None:
    reporter.report_database = report_database

    archive_path = reporter.record_failure(
        exception=raised_failure(RaisesHoldingAValue())
    )
    reporter.wait_until_reports_written()

    [stored_report] = stored_written_reports(database=report_database)
    assert stored_report.archive_path == archive_path
    assert stored_report.failures == list(reporter.recent_failures)
    assert stored_report.environment.analysis_engine_name == (
        reporter.analysis_engine_name
    )


def test_report_database_finds_failures_by_their_exception_type(
    report_database: FailureReportDatabase, tmp_path: Path
) -> None:
    from robokudo.orm.ormatic_interface import FailureOriginDAO, FailureRecordDAO

    with pytest.raises(ValueError) as raised:
        int("not a number")
    perception_failure = FailureRecord.from_exception(
        exception=raised_failure(RaisesHoldingAValue())
    )
    value_failure = FailureRecord.from_exception(exception=raised.value)
    environment = RunEnvironment.from_analysis_engine(
        analysis_engine_name="FailureReportTest", annotator_parameters=[]
    )
    for archive_name, failure in (
        ("perception.zip", perception_failure),
        ("value.zip", value_failure),
    ):
        report_database.add_report(
            report=WrittenFailureReport(
                archive_path=tmp_path / archive_name,
                environment=environment,
                failures=[failure],
            )
        )

    with Session(report_database.engine) as session:
        found = [
            row.from_data_access_object()
            for row in session.scalars(
                select(FailureRecordDAO)
                .join(FailureRecordDAO.origin)
                .where(
                    FailureOriginDAO.exception_type
                    == value_failure.origin.exception_type
                )
            )
        ]

    assert found == [value_failure]


def test_robokudo_adds_its_failure_reports_to_the_report_database(
    node: Node, tmp_path: Path
) -> None:
    behaviour = RaisesOnceThenFails()
    robokudo = robokudo_of_its_own(node, EngineRunningABehaviour(behaviour=behaviour))
    robokudo.reports_failures = True
    robokudo.failure_report_database_address = (
        f"sqlite:///{tmp_path / 'failure_reports.sqlite'}"
    )
    robokudo.start(include_gui=False)
    robokudo.failure_reporter.report_directory = tmp_path / "reports"

    robokudo.run()
    report_database = robokudo.failure_reporter.report_database
    robokudo.close()

    [stored_report] = stored_written_reports(database=report_database)
    assert [failure.failing_behaviour for failure in stored_report.failures] == [
        behaviour.name
    ]


# %% Reporting from RoboKudo


def test_robokudo_reporting_failures_has_its_reporter_on_the_blackboard_until_closed(
    node: Node,
) -> None:
    robokudo = robokudo_of_its_own(node, EngineRunningABehaviour())
    robokudo.reports_failures = True
    robokudo.start(include_gui=False)
    reporter_while_running = Blackboard().get(BBIdentifier.FAILURE_REPORTER)

    robokudo.close()

    assert isinstance(reporter_while_running, FailureReporter)
    assert not Blackboard().exists(BBIdentifier.FAILURE_REPORTER)


def test_robokudo_reports_an_exception_raised_while_ticking(
    node: Node, tmp_path: Path
) -> None:
    behaviour = RaisesOnceThenFails()
    robokudo = robokudo_of_its_own(node, EngineRunningABehaviour(behaviour=behaviour))
    robokudo.reports_failures = True
    robokudo.start(include_gui=False)
    robokudo.failure_reporter.report_directory = tmp_path
    running = Thread(target=robokudo.run, daemon=True)

    running.start()
    wait_until(lambda: not running.is_alive())
    failures = list(robokudo.failure_reporter.recent_failures)
    robokudo.close()

    assert [failure.failing_behaviour for failure in failures] == [behaviour.name]
    assert len(list(tmp_path.glob("*.zip"))) == 1


def test_closing_a_robokudo_that_never_started_keeps_the_running_reporter(
    node: Node,
) -> None:
    running = robokudo_of_its_own(node, EngineRunningABehaviour())
    running.reports_failures = True
    running.start(include_gui=False)
    running_reporter = running.failure_reporter
    never_started = robokudo_of_its_own(node, EngineRunningABehaviour())

    never_started.close()
    reporter_after_closing = Blackboard().get(BBIdentifier.FAILURE_REPORTER)
    running.close()

    assert reporter_after_closing is running_reporter


def test_robokudo_keeps_ticking_when_a_failure_report_cannot_be_written(
    node: Node, blocked_report_directory: Path
) -> None:
    behaviour = RaisesOnceThenFails()
    robokudo = robokudo_of_its_own(node, EngineRunningABehaviour(behaviour=behaviour))
    robokudo.reports_failures = True
    robokudo.start(include_gui=False)
    robokudo.failure_reporter.report_directory = blocked_report_directory

    robokudo.run()
    failures = list(robokudo.failure_reporter.recent_failures)
    robokudo.close()

    assert [failure.failing_behaviour for failure in failures] == [behaviour.name]


def test_robokudo_keeps_ticking_when_the_disk_fills_up_while_a_report_is_written(
    node: Node, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(zipfile.ZipFile, "write", fill_the_disk)
    behaviour = RaisesOnceThenFails()
    robokudo = robokudo_of_its_own(node, EngineRunningABehaviour(behaviour=behaviour))
    robokudo.reports_failures = True
    robokudo.start(include_gui=False)
    robokudo.failure_reporter.report_directory = tmp_path

    robokudo.run()
    failures = list(robokudo.failure_reporter.recent_failures)
    robokudo.close()

    assert [failure.failing_behaviour for failure in failures] == [behaviour.name]
    assert list(tmp_path.iterdir()) == []


def test_robokudo_reports_an_exception_raised_while_setting_up(
    node: Node, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    robokudo = robokudo_of_its_own(
        node, EngineRunningABehaviour(behaviour=RaisesWhileSettingUp())
    )
    robokudo.reports_failures = True

    with pytest.raises(PerceptionFailedOnPurpose):
        robokudo.start(include_gui=False)
    report_directory = robokudo.failure_reporter.report_directory
    robokudo.close()

    assert report_directory.is_relative_to(tmp_path)
    assert len(list(report_directory.glob("*.zip"))) == 1


def test_robokudo_reporting_failures_keeps_the_log_lines_of_building_its_engine(
    node: Node,
) -> None:
    engine = EngineLoggingWhileBuilt()
    robokudo = robokudo_of_its_own(node, engine)
    robokudo.reports_failures = True

    robokudo.start(include_gui=False)
    log_lines = list(robokudo.failure_reporter.recent_log_lines.lines)
    robokudo.close()

    assert [line for line in log_lines if engine.build_line in line]


def test_robokudo_reporting_failures_keeps_the_log_lines_of_setting_up(
    node: Node,
) -> None:
    behaviour = LogsWhileSettingUp()
    robokudo = robokudo_of_its_own(node, EngineRunningABehaviour(behaviour=behaviour))
    robokudo.reports_failures = True

    robokudo.start(include_gui=False)
    log_lines = list(robokudo.failure_reporter.recent_log_lines.lines)
    robokudo.close()

    assert [line for line in log_lines if behaviour.setup_line in line]


def test_report_holds_the_ros_log_of_the_process(
    reporter: FailureReporter, node: Node, tmp_path: Path
) -> None:
    ros_log_line = "a ROS log line only this test writes"
    node.get_logger().error(ros_log_line)

    archive_path = reporter.write_report()
    reporter.wait_until_reports_written()

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    assert ros_log_line in (report / FailureReportEntry.ROS_LOG).read_text()


# %% Reports on request


def failure_report_client(*, robokudo_node: Node, client_node: Node) -> Client:
    """
    :return: A client of the failure report service of the RoboKudo serving
        ``robokudo_node``.
    """
    return client_node.create_client(
        Trigger, f"{robokudo_node.get_fully_qualified_name()}/create_failure_report"
    )


def test_robokudo_reporting_failures_writes_a_report_on_request(
    node: Node, other_process_node: Node, tmp_path: Path
) -> None:
    robokudo = robokudo_of_its_own(node, EngineRunningABehaviour())
    robokudo.reports_failures = True
    robokudo.start(include_gui=False)
    robokudo.failure_reporter.report_directory = tmp_path
    client = failure_report_client(robokudo_node=node, client_node=other_process_node)
    assert client.wait_for_service(timeout_sec=5.0)

    response = client.call_async(Trigger.Request())
    wait_until(response.done)
    robokudo.close()

    assert response.result().success
    assert list(tmp_path.iterdir()) == [Path(response.result().message)]


def test_request_for_a_report_that_cannot_be_written_is_answered_unsuccessfully(
    node: Node, other_process_node: Node, blocked_report_directory: Path
) -> None:
    robokudo = robokudo_of_its_own(node, EngineRunningABehaviour())
    robokudo.reports_failures = True
    robokudo.start(include_gui=False)
    robokudo.failure_reporter.report_directory = blocked_report_directory
    client = failure_report_client(robokudo_node=node, client_node=other_process_node)
    assert client.wait_for_service(timeout_sec=5.0)

    response = client.call_async(Trigger.Request())
    wait_until(response.done)
    robokudo.close()

    assert not response.result().success


def test_closed_robokudo_no_longer_writes_reports_on_request(
    node: Node, other_process_node: Node
) -> None:
    robokudo = robokudo_of_its_own(node, EngineRunningABehaviour())
    robokudo.reports_failures = True
    robokudo.start(include_gui=False)
    robokudo.close()
    client = failure_report_client(robokudo_node=node, client_node=other_process_node)

    assert not client.wait_for_service(timeout_sec=1.0)


def test_robokudo_not_reporting_failures_serves_no_report_service(
    node: Node, other_process_node: Node
) -> None:
    robokudo = robokudo_of_its_own(node, EngineRunningABehaviour())
    robokudo.start(include_gui=False)
    client = failure_report_client(robokudo_node=node, client_node=other_process_node)

    is_served = client.wait_for_service(timeout_sec=1.0)
    robokudo.close()

    assert not is_served


def test_report_key_in_a_pipeline_window_writes_a_report(
    reporter: FailureReporter,
) -> None:
    Visualizer.clear_visualizer_instances()
    Blackboard().set(BBIdentifier.FAILURE_REPORTER, reporter)
    pipeline = Pipeline("Perception")
    pipeline.add_child(SlowAnnotator())
    visualizer = CVVisualizer.new_visualizer_instance(
        pipeline=pipeline, shared_visualizer_state=Visualizer.SharedState()
    )

    keeps_running = visualizer.handle_keycallback(key=CVKey.R)
    reporter.wait_until_reports_written()

    assert keeps_running
    assert len(list(reporter.report_directory.iterdir())) == 1


# %% Failure dumps


def variables_of_the_failing_frame(*, archive_path: Path, directory: Path) -> dict:
    """
    :return: The variables of the innermost frame of the stack the failure dump of the
        report ``archive_path`` holds, as loaded back from it.
    """
    report = extracted_report(archive_path=archive_path, directory=directory)
    traceback = pydumpling.load_dumpling(report / FailureReportEntry.FAILURE_DUMP)[
        "traceback"
    ]
    while traceback.tb_next is not None:
        traceback = traceback.tb_next
    return traceback.tb_frame.f_locals


def test_report_holds_a_dump_of_the_failure_with_its_variables(
    reporter: FailureReporter, tmp_path: Path
) -> None:
    Blackboard().set(BBIdentifier.FAILURE_REPORTER, reporter)
    behaviour = RaisesToTheBlackboard()

    behaviour.update()
    reporter.wait_until_reports_written()

    [archive_path] = reporter.report_directory.iterdir()
    variables = variables_of_the_failing_frame(
        archive_path=archive_path, directory=tmp_path / "report"
    )
    assert variables["held_value"] == behaviour.held_value


def test_report_dumps_the_newest_failure(
    reporter: FailureReporter, tmp_path: Path
) -> None:
    Blackboard().set(BBIdentifier.FAILURE_REPORTER, reporter)
    RaisesToTheBlackboard().update()
    clear_blackboard_exception()
    newest_behaviour = RaisesToTheBlackboard(
        held_value="the value of the newest failure"
    )
    newest_behaviour.update()

    archive_path = reporter.write_report()
    reporter.wait_until_reports_written()

    variables = variables_of_the_failing_frame(
        archive_path=archive_path, directory=tmp_path / "report"
    )
    assert variables["held_value"] == newest_behaviour.held_value


def test_dump_larger_than_the_maximum_dump_size_is_bounded_to_it(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "report.zip"
    maximum_dump_size = 1024 * 1024
    behaviour = RaisesHoldingAValue(held_value=token_hex(2 * maximum_dump_size))

    FailureReport(
        analysis_engine_name="FailureReportTest",
        annotator_parameters=[],
        failures=[],
        log_lines=[],
        frames=[],
        newest_exception=raised_failure(behaviour),
    ).write_archive(archive_path=archive_path, maximum_dump_size=maximum_dump_size)

    with zipfile.ZipFile(archive_path) as archive:
        dump_size = archive.getinfo(str(FailureReportEntry.FAILURE_DUMP)).file_size
    variables = variables_of_the_failing_frame(
        archive_path=archive_path, directory=tmp_path / "report"
    )
    assert dump_size <= maximum_dump_size
    assert "held_value" in variables


def test_dump_keeps_the_other_variables_when_a_value_changes_while_being_dumped(
    reporter: FailureReporter, tmp_path: Path
) -> None:
    Blackboard().set(BBIdentifier.FAILURE_REPORTER, reporter)
    behaviour = RaisesHoldingTwoValues(other_value=PicklesOnlyOnce())

    behaviour.update()
    reporter.wait_until_reports_written()

    [archive_path] = reporter.report_directory.iterdir()
    variables = variables_of_the_failing_frame(
        archive_path=archive_path, directory=tmp_path / "report"
    )
    assert variables["held_value"] == behaviour.held_value


def test_dump_tries_to_pickle_a_part_many_values_share_only_once(
    reporter: FailureReporter,
) -> None:
    Blackboard().set(BBIdentifier.FAILURE_REPORTER, reporter)
    shared_part = CountsPicklingAttempts()
    behaviour = RaisesHoldingTwoValues(
        other_value=[
            SharesAnUnpicklablePart(shared_part=shared_part) for _ in range(20)
        ]
    )

    behaviour.update()
    reporter.wait_until_reports_written()

    assert shared_part.pickling_attempts == 1


def test_dump_describes_an_array_beyond_the_maximum_dump_size_without_pickling_it(
    reporter: FailureReporter, tmp_path: Path
) -> None:
    Blackboard().set(BBIdentifier.FAILURE_REPORTER, reporter)
    reporter.maximum_dump_size = 1024 * 1024
    array = np.zeros(reporter.maximum_dump_size, dtype=np.float32).view(
        RecordsBeingPickled
    )
    behaviour = RaisesHoldingTwoValues(other_value=array)

    behaviour.update()
    reporter.wait_until_reports_written()

    [archive_path] = reporter.report_directory.iterdir()
    variables = variables_of_the_failing_frame(
        archive_path=archive_path, directory=tmp_path / "report"
    )
    assert not array.was_pickled
    assert variables["other_value"] == ValueTooLargeToDump(
        type_name=f"{type(array).__module__}.{type(array).__qualname__}",
        shape=array.shape,
        dtype=str(array.dtype),
        byte_count=array.nbytes,
    )
    assert variables["held_value"] == behaviour.held_value


def test_dump_describes_a_file_open_for_writing_without_reopening_it(
    reporter: FailureReporter, tmp_path: Path
) -> None:
    Blackboard().set(BBIdentifier.FAILURE_REPORTER, reporter)
    file_path = tmp_path / "written_by_the_failing_frame.txt"
    file_path.write_text("written before the failure")
    with file_path.open("a") as open_file:
        behaviour = RaisesHoldingTwoValues(other_value=open_file)

        behaviour.update()
        reporter.wait_until_reports_written()

        [archive_path] = reporter.report_directory.iterdir()
        variables = variables_of_the_failing_frame(
            archive_path=archive_path, directory=tmp_path / "report"
        )
        assert variables["other_value"] == FileNotDumped(
            type_name=f"{type(open_file).__module__}.{type(open_file).__qualname__}",
            representation=repr(open_file),
        )
    assert file_path.read_text() == "written before the failure"


def test_dump_describes_a_method_of_an_open_file_without_reopening_the_file(
    reporter: FailureReporter, tmp_path: Path
) -> None:
    Blackboard().set(BBIdentifier.FAILURE_REPORTER, reporter)
    with (tmp_path / "written_through_a_method.txt").open("w") as open_file:
        behaviour = RaisesHoldingTwoValues(other_value=open_file.write)

        behaviour.update()
        reporter.wait_until_reports_written()

        [archive_path] = reporter.report_directory.iterdir()
        variables = variables_of_the_failing_frame(
            archive_path=archive_path, directory=tmp_path / "report"
        )
        assert variables["other_value"] == FileNotDumped(
            type_name=f"{type(open_file.write).__module__}."
            f"{type(open_file.write).__qualname__}",
            representation=repr(behaviour.other_value),
        )


def test_loading_a_dump_holding_a_file_on_a_descriptor_leaves_the_descriptor_open(
    reporter: FailureReporter, tmp_path: Path
) -> None:
    Blackboard().set(BBIdentifier.FAILURE_REPORTER, reporter)
    file_path = tmp_path / "opened_by_descriptor.txt"
    descriptor = os.open(file_path, os.O_CREAT | os.O_WRONLY)
    with open(descriptor, "w", closefd=False) as open_file:
        behaviour = RaisesHoldingTwoValues(other_value=open_file)
        behaviour.update()
        reporter.wait_until_reports_written()
    [archive_path] = reporter.report_directory.iterdir()

    variables_of_the_failing_frame(
        archive_path=archive_path, directory=tmp_path / "report"
    )
    gc.collect()

    assert os.fstat(descriptor).st_ino == file_path.stat().st_ino
    os.close(descriptor)


def test_archive_size_estimate_is_not_exceeded_by_the_archive(
    recorded_frames: list[CAS], tmp_path: Path
) -> None:
    archive_path = tmp_path / "report.zip"
    maximum_dump_size = 1024 * 1024
    exception = raised_failure(RaisesHoldingAValue())
    report = FailureReport(
        analysis_engine_name="FailureReportTest",
        annotator_parameters=[],
        failures=[FailureRecord.from_exception(exception=exception)],
        log_lines=["a log line"],
        frames=recorded_frames,
        newest_exception=exception,
        ros_log="a line of the ROS log",
        behaviour_tree_state="the behaviour tree",
    )

    report.write_archive(archive_path=archive_path, maximum_dump_size=maximum_dump_size)

    assert archive_path.stat().st_size <= report.estimate_archive_size(
        maximum_dump_size=maximum_dump_size
    )


def test_dump_holds_the_stack_of_the_exception_a_failure_was_raised_from(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "report.zip"
    behaviour = RaisesFromAnotherFailure()

    FailureReport(
        analysis_engine_name="FailureReportTest",
        annotator_parameters=[],
        failures=[],
        log_lines=[],
        frames=[],
        newest_exception=raised_failure(behaviour),
    ).write_archive(archive_path=archive_path, maximum_dump_size=1024 * 1024)

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    [cause] = pydumpling.load_dumpling(report / FailureReportEntry.FAILURE_DUMP)[
        DumpEntry.CHAINED_EXCEPTIONS
    ]
    traceback = cause.traceback
    while traceback.tb_next is not None:
        traceback = traceback.tb_next
    assert traceback.tb_frame.f_locals["cause_value"] == behaviour.cause_value


def test_dump_holds_an_exception_a_failure_was_raised_from_without_its_stack_if_never_raised(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "report.zip"
    exception = raised_failure(RaisesFromAFailureNeverRaised())

    FailureReport(
        analysis_engine_name="FailureReportTest",
        annotator_parameters=[],
        failures=[],
        log_lines=[],
        frames=[],
        newest_exception=exception,
    ).write_archive(archive_path=archive_path, maximum_dump_size=1024 * 1024)

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    [cause] = pydumpling.load_dumpling(report / FailureReportEntry.FAILURE_DUMP)[
        DumpEntry.CHAINED_EXCEPTIONS
    ]
    assert (cause.chaining, cause.traceback) == (ExceptionChaining.CAUSE, None)


def test_dump_holds_the_frame_a_threaded_annotator_worker_raised_in(
    reporter: FailureReporter, tmp_path: Path
) -> None:
    annotator = RaisesInItsWorkerThread()
    annotator.initialise()
    annotator.update()
    with pytest.raises(PerceptionFailedOnPurpose) as raised:
        annotator.update()

    archive_path = reporter.record_failure(exception=raised.value)
    reporter.wait_until_reports_written()

    variables = variables_of_the_failing_frame(
        archive_path=archive_path, directory=tmp_path / "report"
    )
    assert variables["held_value"] == annotator.held_value


def test_variable_shortened_in_the_failures_is_whole_in_the_dump(
    reporter: FailureReporter, tmp_path: Path
) -> None:
    behaviour = RaisesHoldingAValue(held_value="a long value " * 1000)

    archive_path = reporter.record_failure(exception=raised_failure(behaviour))
    reporter.wait_until_reports_written()

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    variables = variables_of_the_failing_frame(
        archive_path=archive_path, directory=tmp_path / "dump"
    )
    assert (
        repr(behaviour.held_value)
        not in (report / FailureReportEntry.FAILURES).read_text()
    )
    assert variables["held_value"] == behaviour.held_value


def test_report_without_a_failure_holds_no_dump(
    reporter: FailureReporter, tmp_path: Path
) -> None:
    archive_path = reporter.write_report()
    reporter.wait_until_reports_written()

    report = extracted_report(archive_path=archive_path, directory=tmp_path / "report")
    assert not (report / FailureReportEntry.FAILURE_DUMP).exists()


def test_dump_keeps_the_variables_of_a_stack_referring_to_an_unimportable_class(
    reporter: FailureReporter, tmp_path: Path
) -> None:
    Blackboard().set(BBIdentifier.FAILURE_REPORTER, reporter)
    behaviour = RaisesHoldingAnUnimportableClass()

    behaviour.update()
    reporter.wait_until_reports_written()

    [archive_path] = reporter.report_directory.iterdir()
    variables = variables_of_the_failing_frame(
        archive_path=archive_path, directory=tmp_path / "report"
    )
    assert variables["held_value"] == behaviour.held_value
