"""
Stand-ins that let a test decide when the threads of a threaded node run: threads that
wait for the test before they run, as threads the scheduler has not run yet, and a
function call that pauses right before it keeps the outcome of its function.
"""

from __future__ import annotations

# %% Imports
import threading
from dataclasses import dataclass, field
from datetime import timedelta

from typing_extensions import Any, Callable

from cramph.threaded_nodes import FunctionCall

# %% threads held by the test


@dataclass(kw_only=True)
class ThreadsHeldByTheTest:
    """
    Creates threads that start at once but run their target only once the test released
    them, in the order they were created.

    Installed in place of :class:`threading.Thread`, it lets a test do something before
    a thread it started got to run.
    """

    thread_type: type[threading.Thread] = threading.Thread
    """
    The type of the threads it creates; :class:`threading.Thread` even while this
    replaces it.
    """

    releases: list[threading.Event] = field(default_factory=list)
    """
    Set by the test to let the n-th created thread run its target.
    """

    threads: list[threading.Thread] = field(default_factory=list)
    """
    The threads created, in order.
    """

    timeout: timedelta = timedelta(seconds=10)
    """
    How long a thread waits to be released, and the test waits for a thread to end.
    """

    def create_thread(
        self,
        *,
        target: Callable[..., Any],
        kwargs: dict[str, Any],
        name: str,
        daemon: bool,
    ) -> threading.Thread:
        """
        :return: A thread that runs `target` with `kwargs` once the test released it,
            taking the arguments :class:`threading.Thread` takes.
        """
        release = threading.Event()
        self.releases.append(release)
        thread = self.thread_type(
            target=self.run_once_released,
            kwargs={
                "release": release,
                "target": target,
                "target_keyword_arguments": kwargs,
            },
            name=name,
            daemon=daemon,
        )
        self.threads.append(thread)
        return thread

    def run_once_released(
        self,
        *,
        release: threading.Event,
        target: Callable[..., Any],
        target_keyword_arguments: dict[str, Any],
    ) -> None:
        """
        Wait until `release` is set, then run `target` with `target_keyword_arguments`.
        """
        release.wait(timeout=self.timeout.total_seconds())
        target(**target_keyword_arguments)

    def release_thread(self, *, thread_number: int) -> None:
        """
        Let the thread created as `thread_number` (counted from 0) run its target.
        """
        self.releases[thread_number].set()

    def run_thread_to_end(self, *, thread_number: int) -> None:
        """
        Release the thread created as `thread_number` (counted from 0) and wait until it
        ended.
        """
        self.release_thread(thread_number=thread_number)
        self.threads[thread_number].join(timeout=self.timeout.total_seconds())


# %% function call pausing before it keeps an outcome


@dataclass(kw_only=True)
class LockReportingWaiters:
    """
    A lock, held with ``with``, that reports when a thread has to wait for it.
    """

    lock: threading.Lock = field(default_factory=threading.Lock)
    """
    The lock held.
    """

    waiter_arrived: threading.Event = field(default_factory=threading.Event)
    """
    Set once a thread found the lock held and had to wait for it.
    """

    def __enter__(self) -> None:
        if self.lock.acquire(blocking=False):
            return
        self.waiter_arrived.set()
        self.lock.acquire()

    def __exit__(self, *exception_info: Any) -> None:
        self.lock.release()


@dataclass(eq=False, repr=False, kw_only=True)
class FunctionCallPausingBeforeKeepingAnOutcome(FunctionCall):
    """
    A function call whose thread, the first time its function returned a value, pauses
    right before it keeps that value until the test lets it go on.
    """

    outcome_about_to_be_kept: threading.Event = field(default_factory=threading.Event)
    """
    Set once a thread paused right before keeping the value its function returned.
    """

    keep_outcome: threading.Event = field(default_factory=threading.Event)
    """
    Set by the test to let the paused thread keep its outcome.
    """

    outcome_lock_waited_for: threading.Event = field(default_factory=threading.Event)
    """
    Set once a thread had to wait for the lock that guards the outcome of this node.
    """

    timeout: timedelta = timedelta(seconds=10)
    """
    How long the paused thread waits for :attr:`keep_outcome`.
    """

    def __post_init__(self) -> None:
        """
        Guard the outcome with a lock that sets :attr:`outcome_lock_waited_for`.
        """
        super().__post_init__()
        self._outcome_lock = LockReportingWaiters(
            waiter_arrived=self.outcome_lock_waited_for
        )

    def __setattr__(self, name: str, value: Any) -> None:
        """
        Pause before the first value a function returned is kept, until the test sets
        :attr:`keep_outcome`.
        """
        if (
            name == "_result"
            and value is not None
            and not self.outcome_about_to_be_kept.is_set()
        ):
            self.outcome_about_to_be_kept.set()
            self.keep_outcome.wait(timeout=self.timeout.total_seconds())
        super().__setattr__(name, value)
