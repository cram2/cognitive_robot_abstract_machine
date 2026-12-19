"""
The errors of keeping copies of statecharts in step over ROS 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from krrood.exceptions import DataclassException
from krrood_synchronization.messages import Sender

# %% joining a running statechart


@dataclass(kw_only=True)
class StatechartNotServedError(DataclassException):
    """
    Raised when a peer serves no snapshot of the statechart it runs in time.
    """

    peer: Sender
    """
    The peer asked for the snapshot.
    """

    timeout: timedelta
    """
    How long the snapshot was waited for.
    """

    def error_message(self) -> str:
        return (
            f"'{self.peer.node_name}' (process {self.peer.process_id}) served no "
            f"snapshot of the statechart it runs within {self.timeout}."
        )

    def suggest_correction(self) -> str:
        return (
            "Join a statechart while it is ticked: a peer takes a snapshot only "
            "between two of its ticks."
        )
