"""
Replaying a stored run into a scene bundle, at the pace of its simulation.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session
from typing_extensions import List

from cramera.locations import DataLocations
from cramera_bridge.database.runs import PlanDatabase, SavedRun
from cramera_bridge.documents import DocumentFile
from cramera_bridge.exceptions import (
    AmbiguousDegreesOfFreedom,
    DegreesOfFreedomNotInTheWorld,
    InvalidFramesPerSecond,
    InvalidTimeSpan,
    MomentDoesNotMatchTheNames,
    NoMomentsToReplay,
)
from cramera_bridge.stored_runs.replay import EvenSampling, StoredRunReplay, TimeSpan
from cramera_protocol.bundle.files import BundleFile, ScenesDirectoryFile
from cramera_protocol.bundle.index import ReservedSceneName, SceneIndex
from cramera_protocol.bundle.scene import SceneDescription
from cramera_protocol.bundle.trajectory import Trajectory
from cramera_protocol.live_messages import RecordingSaveRequest

from ..dataset.stored_runs import (
    DRAWER,
    MILK_X,
    MILK_Y,
    Moment,
    Replayable,
    States,
    body_key,
    cabinet_world,
    kitchen_world,
)

STARTED = 1_000_000.0
"""
The wall-clock time a replay starts at, in seconds since the epoch.
"""


@pytest.fixture
def locations(tmp_path: Path) -> DataLocations:
    """
    :return: Data locations in a temporary directory, with a shared scenes directory.
    """
    return DataLocations(data=tmp_path / "data", shared_scenes=tmp_path / "shared")


def replay(
    states: States, span: TimeSpan = TimeSpan(), frames_per_second: float = 2.0
) -> StoredRunReplay:
    """
    :param states: The states of a run that moves the kitchen's milk.
    :param span: The stretch replayed.
    :param frames_per_second: The frame rate.
    :return: The replay of the run in a new kitchen, started at :data:`STARTED`.
    """
    return StoredRunReplay(
        Replayable(world=kitchen_world(), robot=None, states=states),
        span,
        frames_per_second,
        clock=lambda: STARTED,
    )


def milk_positions(replayed: StoredRunReplay) -> List[float]:
    """
    :param replayed: A replay of a run in the kitchen.
    :return: Where every frame of the replay has the milk along the table.
    """
    key = body_key(replayed.run.world, "kitchen/milk")
    return [frame.objects[key].x for frame in replayed.frames()]


def sliding_milk() -> States:
    """
    :return: A run sliding the milk from x 1.0 to x 2.0 in one second of simulated time.
    """
    return States.of([MILK_X], [0.0, 1.0], [0.5, 1.5], [1.0, 2.0])


# %% sampling


def test_every_frame_shows_the_latest_moment_at_or_before_its_time():
    moments = [Moment(0.0, [1.0]), Moment(0.25, [1.25]), Moment(1.0, [2.0])]

    samples = EvenSampling(moments, 0.0, 1.0, 4.0).samples()

    assert [offset for offset, _ in samples] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert [moment.positions[0] for _, moment in samples] == [
        1.0,
        1.25,
        1.25,
        1.25,
        2.0,
    ]


def test_the_last_frame_shows_the_last_moment_between_two_frame_times():
    moments = [Moment(0.0, [1.0]), Moment(0.7, [2.0])]

    samples = EvenSampling(moments, 0.0, 0.7, 2.0).samples()

    assert [offset for offset, _ in samples] == [0.0, 0.5, 1.0]
    assert samples[-1][1] is moments[-1]


def test_the_last_frame_shows_the_state_at_the_end_not_a_later_moment():
    moments = [Moment(0.0, [1.0]), Moment(1.0, [2.0])]

    samples = EvenSampling(moments, 0.0, 0.9, 2.0).samples()

    assert [moment.positions[0] for _, moment in samples] == [1.0, 1.0, 1.0]


def test_a_moment_falling_on_a_frame_time_despite_rounding_is_shown_on_it():
    moments = [Moment(0.1 * step, [float(step)]) for step in range(4)]

    samples = EvenSampling(moments, 0.0, moments[-1].simulation_time, 10.0).samples()

    assert [moment.positions[0] for _, moment in samples] == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize("frames_per_second", [0.0, math.inf, math.nan])
def test_a_frame_rate_must_be_a_positive_finite_number(frames_per_second):
    with pytest.raises(InvalidFramesPerSecond):
        EvenSampling([Moment(0.0, [1.0])], 0.0, 0.0, frames_per_second)


def test_a_time_span_within_the_run_keeps_its_ends():
    moments = [Moment(time, [time]) for time in (0.0, 0.5, 1.0, 1.5)]

    assert TimeSpan(0.3, 1.2).stretch(moments) == (0.3, 1.2)


def test_an_open_time_span_reaches_from_the_first_to_the_last_moment():
    moments = [Moment(time, [time]) for time in (0.0, 0.5, 1.5)]

    assert TimeSpan().stretch(moments) == (0.0, 1.5)


def test_a_time_span_reaching_beyond_the_run_is_cut_to_its_moments():
    moments = [Moment(time, [time]) for time in (0.5, 1.5)]

    assert TimeSpan(0.0, 9.0).stretch(moments) == (0.5, 1.5)


def test_a_time_span_that_ends_before_it_starts_is_refused():
    with pytest.raises(InvalidTimeSpan):
        TimeSpan(2.0, 1.0)


def test_a_span_after_the_last_moment_is_refused():
    with pytest.raises(NoMomentsToReplay) as refusal:
        TimeSpan(5.0, None).stretch([Moment(0.0, [0.0])])
    assert refusal.value.message() == "The run holds no state from 5.0 s to its end."


def test_a_span_before_the_first_moment_is_refused():
    with pytest.raises(NoMomentsToReplay):
        TimeSpan(None, 0.5).stretch([Moment(1.0, [0.0])])


def test_a_run_without_moments_is_refused():
    with pytest.raises(NoMomentsToReplay) as refusal:
        TimeSpan().stretch([])
    assert refusal.value.message() == "The run holds no moments."


# %% frames


def test_the_world_moves_through_the_run_at_an_even_frame_rate():
    replayed = replay(sliding_milk())

    assert milk_positions(replayed) == pytest.approx([1.0, 1.5, 2.0])


def test_every_frame_is_stamped_with_the_simulated_time_that_passed():
    replayed = replay(sliding_milk(), frames_per_second=4.0)

    assert [frame.time - STARTED for frame in replayed.frames()] == pytest.approx(
        [0.0, 0.25, 0.5, 0.75, 1.0]
    )


def test_unevenly_stored_moments_keep_the_pace_of_the_simulation():
    states = States.of([MILK_X], [0.0, 1.0], [0.25, 1.25], [1.0, 2.0])

    replayed = replay(states, frames_per_second=4.0)

    assert milk_positions(replayed) == pytest.approx([1.0, 1.25, 1.25, 1.25, 2.0])


def test_a_time_span_cuts_the_run():
    replayed = replay(sliding_milk(), span=TimeSpan(0.5, None))

    assert milk_positions(replayed) == pytest.approx([1.5, 2.0])


def test_a_span_starting_between_moments_starts_with_the_earlier_one():
    states = States.of([MILK_X], [0.0, 1.0], [1.0, 2.0])

    replayed = replay(states, span=TimeSpan(0.3, None))

    assert milk_positions(replayed) == pytest.approx([1.0, 1.0, 2.0])


def test_a_span_between_two_moments_shows_the_earlier_one_throughout():
    states = States.of([MILK_X], [0.0, 1.0], [1.0, 2.0])

    replayed = replay(states, span=TimeSpan(0.3, 0.9))

    assert milk_positions(replayed) == pytest.approx([1.0, 1.0, 1.0])


def test_moments_stored_out_of_order_are_replayed_in_the_order_of_their_time():
    states = States.of([MILK_X], [1.0, 2.0], [0.0, 1.0])

    assert milk_positions(replay(states)) == pytest.approx([1.0, 1.0, 2.0])


def test_degrees_of_freedom_the_run_does_not_name_stay_where_they_are():
    replayed = replay(sliding_milk())
    key = body_key(replayed.run.world, "kitchen/milk")

    assert [frame.objects[key].y for frame in replayed.frames()] == pytest.approx(
        [0.1, 0.1, 0.1]
    )


def test_the_run_names_its_degrees_of_freedom_in_any_order():
    states = States.of([MILK_Y, MILK_X], [0.0, 0.3, 1.0], [0.5, 0.4, 1.5])
    replayed = replay(states)
    key = body_key(replayed.run.world, "kitchen/milk")

    [first, last] = replayed.frames()

    assert (last.objects[key].x, last.objects[key].y) == pytest.approx((1.5, 0.4))


def test_the_joints_a_run_moves_are_recorded():
    states = States.of([DRAWER], [0.0, 0.0], [0.5, 0.2])
    replayed = StoredRunReplay(
        Replayable(world=cabinet_world(), robot=None, states=states),
        frames_per_second=2.0,
    )

    assert [frame.frames[DRAWER] for frame in replayed.frames()] == pytest.approx(
        [0.0, 0.2]
    )


def test_a_run_naming_degrees_of_freedom_the_world_lacks_is_refused():
    states = States.of([MILK_X, "kitchen/map_T_spoon/x"], [0.0, 1.0, 0.0])

    with pytest.raises(DegreesOfFreedomNotInTheWorld) as refusal:
        replay(states).frames()
    assert refusal.value.names == ["kitchen/map_T_spoon/x"]


def test_a_run_naming_a_degree_of_freedom_the_world_holds_twice_is_refused():
    states = States.of([DRAWER], [0.0, 0.2])
    replayed = StoredRunReplay(
        Replayable(
            world=cabinet_world(("upper_drawer", "lower_drawer")),
            robot=None,
            states=states,
        )
    )

    with pytest.raises(AmbiguousDegreesOfFreedom) as refusal:
        replayed.frames()
    assert refusal.value.names == [DRAWER]


def test_a_moment_listing_too_few_positions_is_refused():
    states = States.of([MILK_X, MILK_Y], [0.0, 1.0])

    with pytest.raises(MomentDoesNotMatchTheNames) as refusal:
        replay(states).frames()
    assert (refusal.value.position_count, refusal.value.name_count) == (1, 2)


# %% the bundle


def test_a_replayed_run_is_saved_as_a_bundle_the_scene_picker_lists(locations):
    replayed = replay(sliding_milk())

    saved = replayed.save(
        locations, RecordingSaveRequest(name="slide", task="slide the milk")
    )

    bundle = locations.local_scenes / saved.scene
    index = DocumentFile(locations.local_scenes / ScenesDirectoryFile.INDEX).read(
        SceneIndex
    )
    assert [(entry.name, entry.task) for entry in index.scenes] == [
        ("slide", "slide the milk")
    ]
    scene = DocumentFile(bundle / BundleFile.SCENE).read(SceneDescription)
    trajectory = DocumentFile(bundle / BundleFile.TRAJECTORY).read(Trajectory)
    key = body_key(replayed.run.world, "kitchen/milk")
    assert scene.frames_per_second == trajectory.frames_per_second == 2.0
    assert [poses[key].x for poses in trajectory.objects] == pytest.approx(
        [1.0, 1.5, 2.0]
    )


def test_a_replayed_run_is_kept_in_the_bundle_plan_database(locations):
    saved = replay(sliding_milk()).save(
        locations, RecordingSaveRequest(name="slide", task="slide the milk")
    )

    with Session(
        PlanDatabase(locations.local_scenes / saved.scene).engine()
    ) as session:
        [run] = session.scalars(select(SavedRun)).all()
    assert (run.scene, run.task) == ("slide", "slide the milk")


def test_a_replay_leaves_a_live_recording_alone(locations):
    recording = locations.local_scenes / ReservedSceneName.RECORDING
    recording.mkdir(parents=True)
    (recording / BundleFile.SCENE).write_text("{}", encoding="utf-8")

    replay(sliding_milk()).save(locations, RecordingSaveRequest(name="slide"))

    assert (recording / BundleFile.SCENE).read_text(encoding="utf-8") == "{}"


def test_a_replay_tells_how_many_of_its_frames_are_recorded():
    told = []
    replayed = replay(sliding_milk())
    replayed.progress = lambda done, total: told.append((done, total))

    replayed.frames()

    assert told == [(1, 3), (2, 3), (3, 3)]
