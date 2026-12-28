"""
Statechart nodes that do their work in a thread of their own, so slow work does not hold
up the ticks.
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta

from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from typing_extensions import Any, Callable, Generic, TypeVar

from cramph.node import SucceedsOnObservingTrue, FailsOnObservingFalse
from cramph.data_types import ObservationStateValue
from cramph.node import StatechartNode

logger = logging.getLogger(__name__)

WorkInput = TypeVar("WorkInput")


# %% threaded nodes


@dataclass(eq=False, repr=False, kw_only=True)
class ThreadedNode(StatechartNode, Generic[WorkInput], SubClassSafeGeneric, ABC):
    """
    Every time it starts, calls :meth:`run` in a daemon thread of its own with what
    :meth:`capture_work_input` returned at that start, and keeps what :meth:`run`
    returned or raised for :meth:`on_tick`. The thread runs on when this node ends, but
    the outcome of a run a later start superseded is discarded.

    .. warning:: The work input is usually not serializable, so such a node only works
        in a locally ticked statechart.
    """

    _thread: threading.Thread | None = field(default=None, init=False, repr=False)
    """
    The thread :meth:`run` of the latest start runs in, from the start of this node on.
    """

    _result: Any = field(default=None, init=False, repr=False)
    """
    What :meth:`run` of the latest start returned, once it returned.
    """

    _error: BaseException | None = field(default=None, init=False, repr=False)
    """
    What :meth:`run` of the latest start raised, if it raised.
    """

    _start_count: int = field(default=0, init=False, repr=False)
    """
    How often this node started; only the run of the latest start keeps its outcome.
    """

    _outcome_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    """
    Makes a start resetting the outcome, and a run checking it is still the latest and
    keeping its outcome, one step each, so a superseded run never keeps its outcome.
    """

    @abstractmethod
    def capture_work_input(self) -> WorkInput:
        """
        Called on the tick thread every time this node starts.

        :return: Everything of this node that :meth:`run` of this start reads and a
            later start may change.
        """

    @abstractmethod
    def run(self, *, work_input: WorkInput) -> Any:
        """
        The work of one start, in a thread of its own.

        It reads nothing of this node that a later start changes, since it may run only
        after that start.

        :param work_input: What :meth:`capture_work_input` returned at this start.
        :return: The outcome :meth:`on_tick` observes.
        """

    @property
    def has_finished(self) -> bool:
        """
        :return: Whether :meth:`run` of the latest start returned or raised.
        """
        return self._thread is not None and not self._thread.is_alive()

    def wait_until_finished(self, *, timeout: timedelta) -> None:
        """
        Block until :meth:`run` of the latest start returned or raised, but for no
        longer than `timeout`. A node that never started is not waited for.

        :param timeout: How long to wait at most, in real time.
        """
        if self._thread is None:
            return
        self._thread.join(timeout=timeout.total_seconds())

    def on_start(self) -> None:
        """
        Call :meth:`run` in a new thread, superseding the run of any earlier start.
        """
        work_input = self.capture_work_input()
        with self._outcome_lock:
            self._result = None
            self._error = None
            self._start_count += 1
            start_number = self._start_count
        self._thread = threading.Thread(
            target=self._run_and_keep_outcome,
            kwargs={"work_input": work_input, "start_number": start_number},
            name=self.unique_name,
            daemon=True,
        )
        self._thread.start()

    def _run_and_keep_outcome(
        self, *, work_input: WorkInput, start_number: int
    ) -> None:
        """
        Call :meth:`run` and keep what it returned or raised, unless this node started
        again since.

        :param work_input: What :meth:`capture_work_input` returned at this start.
        :param start_number: Which start of this node the run belongs to.
        """
        result = None
        error = None
        try:
            result = self.run(work_input=work_input)
        except BaseException as raised:  # noqa: BLE001 - handed to the tick
            error = raised
        with self._outcome_lock:
            if start_number != self._start_count:
                return
            self._result = result
            self._error = error


# %% function calls


@dataclass(eq=False, repr=False, kw_only=True)
class FunctionCall(
    SucceedsOnObservingTrue, FailsOnObservingFalse, ThreadedNode[Callable[[], Any]]
):
    """
    Calls a function once when it starts, in a thread of its own, and observes unknown
    while it runs.

    It succeeds once the function returned, and fails if it raised one of
    :attr:`failure_types`; any other exception is raised out of the tick.
    """

    function: Callable[[], Any]
    """
    The function to call.
    """

    failure_types: tuple[type[BaseException], ...] = ()
    """
    The exceptions that make this node fail rather than being raised out of the tick.
    """

    def capture_work_input(self) -> Callable[[], Any]:
        return self.function

    def run(self, *, work_input: Callable[[], Any]) -> Any:
        return work_input()

    def on_tick(self) -> ObservationStateValue:
        """
        Observe whether the function succeeded, once it returned or raised.

        :raises BaseException: What the function raised, unless it is one of
            :attr:`failure_types`.
        """
        if not self.has_finished:
            return ObservationStateValue.UNKNOWN
        if self._error is None:
            return ObservationStateValue.TRUE
        if isinstance(self._error, self.failure_types):
            logger.info("%s failed: %s", self.unique_name, self._error)
            return ObservationStateValue.FALSE
        raise self._error
