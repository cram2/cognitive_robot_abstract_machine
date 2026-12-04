"""
A thread that can be asked to stop.
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import field, dataclass


logger = logging.getLogger(__name__)


@dataclass(eq=False, kw_only=True)
class PropagatingThread(threading.Thread, ABC):
    """
    A dataclass-compatible thread base that supports cooperative stopping via a kill
    event.

    ``eq=False`` preserves identity-based hashing, which ``threading.Thread`` requires
    when registering instances internally on initialization.
    """

    exception: Exception | None = field(default=None, init=False)
    """
    Exception that was raised in the thread.
    """

    def __post_init__(self):
        super().__init__()  # calls threading.Thread.__init__()
        self.kill_event = threading.Event()

    def run(self):
        self.exception = None
        self._run()

    @abstractmethod
    def _run(self):
        pass

    def stop(self):
        """
        Stop the event detector.
        """
        self.kill_event.set()
        self._join()

    @abstractmethod
    def _join(self, *, timeout: float | None = None) -> None:
        """
        Finish up after the thread was asked to stop.

        :param timeout: The longest to wait for the thread, in seconds.
        """
