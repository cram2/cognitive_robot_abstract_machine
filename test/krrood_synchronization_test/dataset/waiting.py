"""
Waiting in a test until something another thread does has happened.
"""

from __future__ import annotations

import time
from datetime import timedelta

from typing_extensions import Callable

# %% waiting for a condition


def wait_until(
    *,
    condition: Callable[[], bool],
    timeout: timedelta = timedelta(seconds=5),
    poll_interval: timedelta = timedelta(seconds=0.05),
) -> bool:
    """
    :param condition: Holds once the awaited state is reached.
    :param timeout: How long to wait at most.
    :param poll_interval: The time between two looks at `condition`.
    :return: Whether `condition` held before `timeout` passed.
    """
    deadline = time.monotonic() + timeout.total_seconds()
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(poll_interval.total_seconds())
    return condition()
