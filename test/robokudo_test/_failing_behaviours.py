"""
Behaviours that fail on purpose, for tests of how RoboKudo reports failures.

.. note::
    They live outside the test modules because pytest loads a test module with a
    loader that reaches the whole test session, which a dump of a failing stack would
    otherwise take along with the module's globals.
"""

from __future__ import annotations

import errno
import logging
import os
from contextlib import ExitStack
from dataclasses import dataclass
from inspect import currentframe

import numpy as np
import pytest
from py_trees.behaviour import Behaviour
from py_trees.common import Status
from typing_extensions import Any

from krrood.exceptions import DataclassException
from robokudo.annotators.core import ThreadedAnnotator
from robokudo.utils.error_handling import catch_and_raise_to_blackboard

# %% failures


@dataclass(kw_only=True)
class PerceptionFailedOnPurpose(DataclassException):
    """
    The failure the behaviours of these tests raise.
    """

    def error_message(self) -> str:
        return "Perception failed on purpose."

    def suggest_correction(self) -> str:
        return "Nothing to correct; the test raised it."


# %% failing behaviours


class RaisesHoldingAValue(Behaviour):
    """
    Raises while its update holds :attr:`held_value` in a variable.
    """

    def __init__(self, *, held_value: str = "a value only this frame holds") -> None:
        super().__init__(name="RaisesHoldingAValue")
        self.held_value = held_value
        self.raising_line: int | None = None

    def update(self) -> Status:
        held_value = self.held_value
        self.raising_line = currentframe().f_lineno + 1
        raise PerceptionFailedOnPurpose()


class RaisesToTheBlackboard(Behaviour):
    """
    Raises while its update holds :attr:`held_value` in a variable, and puts the
    exception on the blackboard as annotators do.
    """

    def __init__(self, *, held_value: str = "a value only this frame holds") -> None:
        super().__init__(name="RaisesToTheBlackboard")
        self.held_value = held_value

    @catch_and_raise_to_blackboard
    def update(self) -> Status:
        held_value = self.held_value
        raise PerceptionFailedOnPurpose()


class RaisesOnceThenFails(Behaviour):
    """
    Raises on its first update and fails on every later one.
    """

    def __init__(self) -> None:
        super().__init__(name="RaisesOnceThenFails")
        self.has_raised = False

    def update(self) -> Status:
        if self.has_raised:
            return Status.FAILURE
        self.has_raised = True
        raise PerceptionFailedOnPurpose()


class LogsWhileSettingUp(Behaviour):
    """
    Logs :attr:`setup_line` while it is set up, as annotators log what they load.
    """

    def __init__(
        self, *, setup_line: str = "set up from a file only this test has"
    ) -> None:
        super().__init__(name="LogsWhileSettingUp")
        self.setup_line = setup_line

    def setup(self, **kwargs: Any) -> None:
        logging.getLogger(type(self).__name__).warning(self.setup_line)

    def update(self) -> Status:
        return Status.SUCCESS


class ExceptionOfAnUnimportableModule(Exception):
    """
    An exception class naming a module that cannot be imported, as the classes of some
    compiled extensions do, so pickle cannot find it by its name.
    """

    __module__ = "a_module_nobody_can_import"


class RaisesHoldingAnUnimportableClass(Behaviour):
    """
    Raises while it refers to a class pickle cannot find by its name and its update
    holds :attr:`held_value` in a variable, putting the exception on the blackboard.
    """

    def __init__(self, *, held_value: str = "a value only this frame holds") -> None:
        super().__init__(name="RaisesHoldingAnUnimportableClass")
        self.held_value = held_value
        self.unimportable_class = ExceptionOfAnUnimportableModule

    @catch_and_raise_to_blackboard
    def update(self) -> Status:
        held_value = self.held_value
        raise PerceptionFailedOnPurpose()


def raised_failure(behaviour: RaisesHoldingAValue) -> PerceptionFailedOnPurpose:
    """
    :return: The exception the update of ``behaviour`` raised.
    """
    with pytest.raises(PerceptionFailedOnPurpose) as raised:
        behaviour.update()
    return raised.value


def fail_on_purpose(*arguments: Any, **keyword_arguments: Any) -> None:
    """
    Raise :class:`PerceptionFailedOnPurpose`, whatever it is called with, in place of a
    method that is to fail.
    """
    raise PerceptionFailedOnPurpose()


# %% values that resist being dumped


@dataclass(kw_only=True)
class ChangedWhileBeingDumped(DataclassException):
    """
    The failure pickling a :class:`PicklesOnlyOnce` raises after its first time.
    """

    def error_message(self) -> str:
        return "The value changed while it was being dumped."

    def suggest_correction(self) -> str:
        return "Nothing to correct; the test raised it."


class PicklesOnlyOnce:
    """
    A value that can be pickled only once, as a value another thread changes while it is
    being dumped can be pickled once but not a second time.
    """

    def __init__(self) -> None:
        self.times_pickled = 0

    def __reduce__(self) -> tuple:
        self.times_pickled += 1
        if self.times_pickled > 1:
            raise ChangedWhileBeingDumped()
        return PicklesOnlyOnce, ()


class CountsPicklingAttempts:
    """
    A value that cannot be pickled, counting in :attr:`pickling_attempts` how often
    pickling it was tried.
    """

    def __init__(self) -> None:
        self.pickling_attempts = 0

    def __reduce__(self) -> tuple:
        self.pickling_attempts += 1
        raise ChangedWhileBeingDumped()


@dataclass(kw_only=True)
class SharesAnUnpicklablePart:
    """
    A value holding a part that cannot be pickled, which other values hold as well.
    """

    shared_part: CountsPicklingAttempts
    """
    The part that cannot be pickled.
    """


class RecordsBeingPickled(np.ndarray):
    """
    An array that records in :attr:`was_pickled` whether it was pickled.
    """

    was_pickled = False

    def __reduce__(self) -> tuple:
        self.was_pickled = True
        return super().__reduce__()


class RaisesHoldingTwoValues(Behaviour):
    """
    Raises while its update holds :attr:`held_value` and :attr:`other_value` in
    variables, putting the exception on the blackboard.
    """

    def __init__(
        self, *, other_value: Any, held_value: str = "a value only this frame holds"
    ) -> None:
        super().__init__(name="RaisesHoldingTwoValues")
        self.held_value = held_value
        self.other_value = other_value

    @catch_and_raise_to_blackboard
    def update(self) -> Status:
        held_value = self.held_value
        other_value = self.other_value
        raise PerceptionFailedOnPurpose()


class RaisesWhileSettingUp(Behaviour):
    """
    Raises while it is set up, as an annotator does that cannot load what it needs.
    """

    def __init__(self) -> None:
        super().__init__(name="RaisesWhileSettingUp")

    def setup(self, **kwargs: Any) -> None:
        raise PerceptionFailedOnPurpose()

    def update(self) -> Status:
        return Status.SUCCESS


def fill_the_disk(*arguments: Any, **keyword_arguments: Any) -> None:
    """
    Raise the error writing to a full disk raises, whatever it is called with, in place
    of a method that writes.
    """
    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))


# %% failures with more than one stack


class RaisesFromAnotherFailure(Behaviour):
    """
    Raises a failure from another failure it caught, whose frame held
    :attr:`cause_value` in a variable.
    """

    def __init__(
        self, *, cause_value: str = "a value only the frame of the cause holds"
    ) -> None:
        super().__init__(name="RaisesFromAnotherFailure")
        self.cause_value = cause_value

    def fail_with_the_cause(self) -> Status:
        cause_value = self.cause_value
        raise PerceptionFailedOnPurpose()

    def update(self) -> Status:
        raise PerceptionFailedOnPurpose() from raised_failure(
            RaisesCallingAMethod(method=self.fail_with_the_cause)
        )


class RaisesFromAFailureNeverRaised(Behaviour):
    """
    Raises a failure from another failure it made but never raised.
    """

    def __init__(self) -> None:
        super().__init__(name="RaisesFromAFailureNeverRaised")

    def update(self) -> Status:
        raise PerceptionFailedOnPurpose() from PerceptionFailedOnPurpose()


class RaisesCallingAMethod(Behaviour):
    """
    Raises by calling :attr:`method`.
    """

    def __init__(self, *, method: Any) -> None:
        super().__init__(name="RaisesCallingAMethod")
        self.method = method

    def update(self) -> Status:
        return self.method()


class RaisesWhileCleaningUp(Behaviour):
    """
    Raises while a failure of its update unwinds, as cleaning up after a failure can.
    """

    def __init__(self) -> None:
        super().__init__(name="RaisesWhileCleaningUp")

    def clean_up(self) -> None:
        raise PerceptionFailedOnPurpose()

    def update(self) -> Status:
        with ExitStack() as cleaning_up:
            cleaning_up.callback(self.clean_up)
            raise PerceptionFailedOnPurpose()


class RaisesInDeepRecursion(Behaviour):
    """
    Raises at the bottom of :attr:`depth` nested calls of the same method.
    """

    def __init__(self, *, depth: int = 10) -> None:
        super().__init__(name="RaisesInDeepRecursion")
        self.depth = depth

    def descend(self, *, remaining_depth: int) -> Status:
        if remaining_depth == 0:
            raise PerceptionFailedOnPurpose()
        return self.descend(remaining_depth=remaining_depth - 1)

    def update(self) -> Status:
        return self.descend(remaining_depth=self.depth)


class RaisesManyFailuresAtOnce(Behaviour):
    """
    Raises :attr:`failure_count` failures together, as one exception group.
    """

    def __init__(self, *, failure_count: int = 20) -> None:
        super().__init__(name="RaisesManyFailuresAtOnce")
        self.failure_count = failure_count

    def update(self) -> Status:
        raise ExceptionGroup(
            "Many failures",
            [PerceptionFailedOnPurpose() for _ in range(self.failure_count)],
        )


@dataclass(kw_only=True, eq=False)
class RaisesInItsWorkerThread(ThreadedAnnotator):
    """
    Raises in the thread computing its result, while that thread holds
    :attr:`held_value` in a variable.
    """

    held_value: str = "a value only the frame of the worker holds"
    """
    The value the computing frame holds when it raises.
    """

    def compute(self) -> Status:
        held_value = self.held_value
        raise PerceptionFailedOnPurpose()
