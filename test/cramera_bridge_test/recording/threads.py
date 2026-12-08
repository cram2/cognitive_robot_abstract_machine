"""
Threads the tests run with a timeout, so a deadlock fails a test instead of hanging it.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager

from typing_extensions import Any, Callable, Iterator, List

DEADLOCK_SECONDS = 20.0
"""
How long threads may take before they count as deadlocked.
"""

OVERLAP_SECONDS = 0.5
"""
How long a request handler waits for the simulation thread to take the world's lock,
which it gets only while the locks are taken in the wrong order.
"""

PROBE_SECONDS = 0.2
"""
How long a probe waits for a lock before it counts as held.
"""


def finished(*tasks: Callable[[], Any], seconds: float = DEADLOCK_SECONDS) -> bool:
    """
    :param tasks: Work for one daemon thread each, so a deadlocked one does not keep
        the test run alive.
    :param seconds: How long all of them may take together.
    :return: Whether every task finished in time.
    """
    threads = [threading.Thread(target=task, daemon=True) for task in tasks]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + seconds
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    return not any(thread.is_alive() for thread in threads)


def answered(task: Callable[[], Any]) -> Any:
    """
    :param task: A request.
    :return: Its answer, given on another thread within :data:`DEADLOCK_SECONDS`.
    """
    answers: List[Any] = []
    assert finished(lambda: answers.append(task())), "no answer in time"
    return answers[0]


def is_free(lock: Any) -> bool:
    """
    :param lock: A lock.
    :return: Whether another thread can take it.
    """
    taken: List[bool] = []

    def probe() -> None:
        if lock.acquire(timeout=PROBE_SECONDS):
            lock.release()
            taken.append(True)

    assert finished(probe)
    return bool(taken)


@contextmanager
def held_elsewhere(lock: Any) -> Iterator[None]:
    """
    Hold a lock on another thread, as the simulation thread holds the world's lock while
    it steps physics.

    :param lock: The lock.
    """
    holding, released = threading.Event(), threading.Event()

    def hold() -> None:
        with lock:
            holding.set()
            released.wait()

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert holding.wait(DEADLOCK_SECONDS)
    try:
        yield
    finally:
        released.set()
        thread.join(DEADLOCK_SECONDS)
