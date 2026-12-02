"""
Exceptions about streams carried over a ROS 2 topic.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from krrood.exceptions import DataclassException


@dataclass(kw_only=True)
class SynchronizerNotConnectedError(DataclassException):
    """
    Raised when a synchronizer was created but its topic never became usable, so that
    whatever it publishes would be dropped.
    """

    topic_name: str
    """
    The topic the synchronizer publishes on and listens to.
    """

    timeout: timedelta
    """
    The time that was spent waiting for the topic.
    """

    def error_message(self) -> str:
        return (
            f"The synchronizer of '{self.topic_name}' did not reach a single subscriber "
            f"within {self.timeout.total_seconds()}s, not even its own."
        )

    def suggest_correction(self) -> str:
        return "Check that the ros node of the synchronizer is alive and its middleware is running."
