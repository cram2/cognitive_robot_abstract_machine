"""
Writing a stored run into a scene bundle.

The world is moved through the run's moments, sampled at an even frame rate, and every
sample is recorded as a frame of a live run is. Each frame is stamped with the simulated
time that passed until it, so the bundle plays at the pace of the simulation however
long the run took to store or takes to replay; nothing waits.
"""

from __future__ import annotations

import bisect
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from typing_extensions import Callable, Dict, List, Optional, Sequence, Tuple

from cramera.locations import DataLocations
from cramera_bridge.database.runs import StoredRun
from cramera_bridge.exceptions import (
    AmbiguousDegreesOfFreedom,
    DegreesOfFreedomNotInTheWorld,
    InvalidFramesPerSecond,
    InvalidTimeSpan,
    MomentDoesNotMatchTheNames,
    NoMomentsToReplay,
)
from cramera_bridge.live.bundles import LiveBundleWriter
from cramera_bridge.live.recording import RecordedFrame
from cramera_bridge.live.recording_storage import RecordingStorage
from cramera_bridge.live.world_model import WorldModelView
from cramera_bridge.live.world_state import WorldStatePublisher
from cramera_bridge.stored_runs.sources import ReplayableRun, StoredMoment
from cramera_protocol.live_messages import RecordingSaveRequest
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from semantic_digital_twin.world_description.derivatives import Derivatives

DEFAULT_FRAMES_PER_SECOND = 30.0
"""
The frame rate a stored run is replayed at unless another is asked for: the rate CRAM's
experiments keep the states of a run at.
"""

TIME_TOLERANCE = 1e-9
"""
Seconds by which two simulated times may differ and still count as the same, so the
rounding of a frame's time never makes it miss the moment it falls on.
"""

REPLAY_DIRECTORY_PREFIX = "cramera-replay-"
"""
The prefix of the temporary scenes directory a replayed run is written into before it is
saved.
"""

# %% the moments shown


def ignore_progress(done: int, total: int) -> None:
    """
    What a replay tells how far it is unless it is asked to tell someone: nobody.

    :param done: How many frames are recorded.
    :param total: How many frames the replay records.
    """


def require_valid_frame_rate(frames_per_second: float) -> None:
    """
    :param frames_per_second: A frame rate a run is to be recorded at.
    :raises InvalidFramesPerSecond: When it is not a positive finite number.
    """
    if not (math.isfinite(frames_per_second) and frames_per_second > 0):
        raise InvalidFramesPerSecond(frames_per_second)


@dataclass(frozen=True)
class TimeSpan:
    """
    A stretch of a stored run, in the simulated time of its moments; both ends are kept.

    Between two moments the world is in the state of the earlier one, so a span that
    starts between two moments starts with the earlier one, and a span that ends between
    two moments ends in its state.
    """

    start: Optional[float] = None
    """
    The simulated time the stretch starts at, in seconds, or None from the run's
    beginning.
    """

    end: Optional[float] = None
    """
    The simulated time the stretch ends at, in seconds, or None to the run's end.
    """

    def __post_init__(self) -> None:
        if self.start is not None and self.end is not None and self.end < self.start:
            raise InvalidTimeSpan(self.start, self.end)

    def stretch(self, moments: Sequence[StoredMoment]) -> Tuple[float, float]:
        """
        :param moments: The moments of a run, in the order of their simulated time.
        :return: The simulated times the replay starts and ends at: the span's own ends
            where the run knows the world's state, from its first moment to its last,
            and the run's first or last moment where the span reaches beyond them.
        :raises NoMomentsToReplay: When the run holds no moments, or the span ends
            before its first moment or starts after its last.
        """
        if not moments:
            raise NoMomentsToReplay(self.start, self.end)
        first = moments[0].simulation_time
        last = moments[-1].simulation_time
        start = first if self.start is None else max(self.start, first)
        end = last if self.end is None else min(self.end, last)
        if start > end:
            raise NoMomentsToReplay(self.start, self.end)
        return start, end


@dataclass(frozen=True)
class EvenSampling:
    """
    The moments of a run at an even frame rate: every frame shows the latest moment at
    or before its time, so the frames keep the pace of the simulation where the moments
    came unevenly, and the last frame shows the state at the end.
    """

    moments: Sequence[StoredMoment]
    """
    The moments, in the order of their simulated time, at least one of them at or before
    :attr:`start`.
    """

    start: float
    """
    The simulated time of the first frame, in seconds.
    """

    end: float
    """
    The simulated time of the state the last frame shows, in seconds.
    """

    frames_per_second: float
    """
    The frame rate.
    """

    def __post_init__(self) -> None:
        require_valid_frame_rate(self.frames_per_second)

    def offsets(self) -> List[float]:
        """
        :return: The time of every frame, in seconds after :attr:`start`.
        """
        duration = self.end - self.start
        count = math.ceil(duration * self.frames_per_second - TIME_TOLERANCE) + 1
        return [frame / self.frames_per_second for frame in range(count)]

    def samples(self) -> List[Tuple[float, StoredMoment]]:
        """
        :return: The time of every frame, in seconds after :attr:`start`, with the
            moment it shows; the last frame, which may lie up to one frame after
            :attr:`end`, shows the state at :attr:`end`.
        """
        times = [moment.simulation_time for moment in self.moments]
        return [
            (
                offset,
                self.moments[
                    bisect.bisect_right(
                        times, min(self.start + offset, self.end) + TIME_TOLERANCE
                    )
                    - 1
                ],
            )
            for offset in self.offsets()
        ]


# %% replaying


@dataclass
class StoredRunReplay:
    """
    Moves the world of a stored run through its moments and records them as the frames
    of a live run.
    """

    run: ReplayableRun
    """
    The run, with the world it is replayed in.
    """

    span: TimeSpan = field(default_factory=TimeSpan)
    """
    The stretch of the run replayed.
    """

    frames_per_second: float = DEFAULT_FRAMES_PER_SECOND
    """
    The frame rate the run is recorded at.
    """

    clock: Callable[[], float] = time.time
    """
    The wall clock the first frame is stamped with; every later frame is stamped as much
    later as simulated time passed until it.
    """

    progress: Callable[[int, int], None] = ignore_progress
    """
    Told how many of the frames are recorded after each one, with how many there are,
    such as to show how far a long replay is; once all are, the bundle is written.
    """

    def columns(self) -> List[int]:
        """
        :return: The column of the world's state each degree of freedom the run names
            stands in, in the order the run names them.
        :raises DegreesOfFreedomNotInTheWorld: When the world lacks any of them.
        :raises AmbiguousDegreesOfFreedom: When the world holds several degrees of
            freedom under a name the run names.
        """
        world = self.run.world
        by_name: Dict[str, List[DegreeOfFreedom]] = {}
        for degree_of_freedom in world.degrees_of_freedom:
            by_name.setdefault(str(degree_of_freedom.name), []).append(
                degree_of_freedom
            )
        names = list(self.run.states.degree_of_freedom_names)
        missing = [name for name in names if name not in by_name]
        if missing:
            raise DegreesOfFreedomNotInTheWorld(missing)
        ambiguous = [name for name in names if len(by_name[name]) > 1]
        if ambiguous:
            raise AmbiguousDegreesOfFreedom(ambiguous)
        return world.state.column_indices(dofs=[by_name[name][0] for name in names])

    def show(self, moment: StoredMoment, columns: List[int]) -> None:
        """
        Put the world into a moment of the run; the degrees of freedom the run does not
        name stay where they are.

        :param moment: The moment.
        :param columns: The columns of the degrees of freedom the run names.
        :raises MomentDoesNotMatchTheNames: When the moment lists more or fewer
            positions.
        """
        if len(moment.positions) != len(columns):
            raise MomentDoesNotMatchTheNames(
                moment.simulation_time, len(moment.positions), len(columns)
            )
        world = self.run.world
        positions = world.state.positions.copy()
        positions[columns] = moment.positions
        world.state.set_derivative(derivative=Derivatives.position, new_state=positions)
        world.notify_state_change()

    def frames(self) -> List[RecordedFrame]:
        """
        Move the world through the span of the run, one frame after another.

        :return: The frames, each stamped with the simulated time that passed until it.
        :raises DegreesOfFreedomNotInTheWorld: When the world lacks a degree of freedom
            the run names.
        :raises NoMomentsToReplay: When the run holds no moments, or the span ends
            before its first moment or starts after its last.
        :raises MomentDoesNotMatchTheNames: When a moment lists more or fewer positions
            than the run names degrees of freedom.
        """
        columns = self.columns()
        moments = sorted(
            self.run.states.moments, key=lambda moment: moment.simulation_time
        )
        start, end = self.span.stretch(moments)
        sampling = EvenSampling(moments, start, end, self.frames_per_second)
        model = WorldModelView.of_world(self.run.world)
        snapshots = WorldStatePublisher()
        began = self.clock()
        frames = []
        shown: Optional[StoredMoment] = None
        samples = sampling.samples()
        for offset, moment in samples:
            if moment is not shown:
                self.show(moment, columns)
                snapshots.refresh(model, self.run.robot, markers_version=0)
                shown = moment
            frames.append(
                RecordedFrame.of_state(
                    snapshots.state(), began + offset, action=None, statechart=None
                )
            )
            self.progress(len(frames), len(samples))
        return frames

    def save(
        self, locations: DataLocations, request: RecordingSaveRequest
    ) -> StoredRun:
        """
        Write the run as a recording and save it as a recording is saved, keeping it in
        the saved bundle's plan database.

        The recording is written into a scenes directory of its own, so it leaves alone
        a recording a live publisher holds in the local one. Only the replay reaches the
        run's world, so it is drafted without holding the world's lock.

        :param locations: Where cramera keeps its scenes.
        :param request: The name and labels it is saved under.
        :return: The run, kept in the saved bundle's plan database.
        """
        frames = self.frames()
        with tempfile.TemporaryDirectory(prefix=REPLAY_DIRECTORY_PREFIX) as scenes:
            writer = LiveBundleWriter(Path(scenes))
            writer.write(
                writer.recording_draft(
                    WorldModelView.of_world(self.run.world),
                    self.run.robot,
                    frames,
                    plans=[],
                    frames_per_second=self.frames_per_second,
                )
            )
            return RecordingStorage(locations, recording_scenes=Path(scenes)).save(
                request
            )
