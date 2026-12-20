"""
What a running analysis engine saw and logged most recently, kept in memory so a failure
report can show what led up to a failure.
"""

from __future__ import annotations

# %% Imports
from collections import deque
from dataclasses import dataclass, field
from logging import Formatter, Handler, LogRecord

from krrood.patterns.called_positionally import called_positionally

from robokudo.cas import CAS, CASViews

# %% Log lines


@dataclass(eq=False, kw_only=True)
class RecentLogLines(Handler):
    """
    A logging handler keeping the most recent log lines it handles.
    """

    capacity: int = 5000
    """
    How many lines are kept; older ones are dropped.
    """

    line_format: str = (
        "%(asctime)s %(levelname)-8s %(name)s %(filename)s:%(lineno)d %(message)s"
    )
    """
    The :class:`logging.Formatter` format of a line.
    """

    lines: deque[str] = field(init=False, repr=False)
    """
    The kept lines, oldest first.
    """

    def __post_init__(self) -> None:
        """
        Set up the handler, formatting lines with :attr:`line_format`.
        """
        Handler.__init__(self)
        self.setFormatter(Formatter(self.line_format))
        self.lines = deque(maxlen=self.capacity)

    @called_positionally
    def emit(self, record: LogRecord) -> None:
        """
        Keep ``record`` as a formatted line, dropping the oldest line at capacity.
        """
        self.lines.append(self.format(record))


# %% Camera frames


@dataclass(kw_only=True)
class RecentFrames:
    """
    The most recent RGB-D frames of an analysis engine, each held as a CAS of its own
    with only the views needed to replay it.
    """

    capacity: int = 5
    """
    How many frames are kept; older ones are dropped.
    """

    frames: deque[CAS] = field(init=False, repr=False)
    """
    The kept frames, oldest first.
    """

    def __post_init__(self) -> None:
        """
        Start without frames.
        """
        self.frames = deque(maxlen=self.capacity)

    def remember_frame(self, *, cas: CAS) -> None:
        """
        Keep the RGB-D frame ``cas`` holds, unless it holds no complete one or the frame
        is already kept.

        The images are copied, so annotators changing them later leave the kept frame as
        it was read.
        """
        if (
            cas.color_image is None
            or cas.depth_image is None
            or cas.camera_observation is None
        ):
            return
        if any(frame.timestamp == cas.timestamp for frame in self.frames):
            return
        frame = CAS(timestamp=cas.timestamp)
        frame.color_image = cas.get_copy(view_name=CASViews.COLOR_IMAGE)
        frame.depth_image = cas.get_copy(view_name=CASViews.DEPTH_IMAGE)
        frame.camera_observation = cas.camera_observation
        frame.color_to_depth_ratio = cas.views.get(CASViews.COLOR_TO_DEPTH_RATIO)
        frame.query = cas.query
        self.frames.append(frame)
