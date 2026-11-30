"""
The context extension that holds the perception frame the nodes of a RoboKudo statechart
work on: the CAS of the latest capture.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from cramph.context import ContextExtension

from robokudo.cas import CAS

# %% perception frame context


@dataclass(kw_only=True)
class PerceptionFrameContext(ContextExtension):
    """
    Holds the CAS of the current perception frame of a statechart, which the node that
    captures a frame replaces.

    .. note:: The CAS lives in the process that ticks the statechart and is never
        serialized with it.
    """

    cas: CAS = field(default_factory=CAS)
    """
    The CAS of the current perception frame; an empty one until the first capture.
    """

    started_perception_frame_count: int = field(default=0, init=False)
    """
    How many perception frames :meth:`start_new_perception_frame` started; the CAS of
    the latest one has this as its id.
    """

    def start_new_perception_frame(self, *, cas: CAS) -> None:
        """
        Make `cas` the CAS of the current perception frame, giving it the next id.

        A node that still works on the CAS it took before keeps working on that one.

        :param cas: The CAS of the new perception frame, filled by its capture.
        """
        self.started_perception_frame_count += 1
        cas.cas_id = self.started_perception_frame_count
        self.cas = cas
