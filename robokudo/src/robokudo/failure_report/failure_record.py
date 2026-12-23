"""
Records of the exceptions a running analysis engine failed with, made while the
variables of every frame of their stack still exist.
"""

from __future__ import annotations

# %% Imports
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from traceback import (
    FrameSummary,
    StackSummary,
    TracebackException,
    walk_stack,
    walk_tb,
)

from py_trees.behaviour import Behaviour

# %% Stacks


@dataclass(eq=False, repr=False, kw_only=True)
class UncutStackSummary(StackSummary):
    """
    A stack summary whose text lists every frame, also each call of a recursion that
    :class:`~traceback.StackSummary` leaves out after the third.
    """

    def format(self) -> list[str]:
        """
        :return: The text of every frame, unlike :meth:`traceback.StackSummary.format`
            never leaving a repeated one out.
        """
        return [self.format_frame_summary(frame_summary) for frame_summary in self]


# %% Origin


@dataclass(frozen=True, kw_only=True)
class FailureOrigin:
    """
    Where an exception was raised; failures with the same origin are the same failure
    happening again.
    """

    exception_type: str
    """
    The qualified name of the type of the exception.
    """

    file_name: str | None
    """
    The source file of the innermost frame of the stack; None for an exception that was
    never raised.
    """

    line_number: int | None
    """
    The line of :attr:`file_name` that raised; None for an exception that was never
    raised.
    """


# %% Record


@dataclass(kw_only=True)
class FailureRecord:
    """
    An exception a running analysis engine failed with, with the variables of every
    frame of its stack written out.
    """

    time_of_failure: datetime
    """
    When the failure was recorded.
    """

    origin: FailureOrigin
    """
    Where the exception was raised.
    """

    exception_message: str
    """
    The text of the exception.
    """

    failing_behaviour: str | None
    """
    The name of the innermost behaviour on the stack, normally the annotator that
    failed; None if no behaviour is on it.
    """

    traceback_with_variables: str
    """
    The formatted traceback, uncut, listing the variables of every frame below it.
    """

    thread_stacks: str
    """
    The stack of every thread of the process when the failure was recorded, each headed
    by the name of its thread.
    """

    @classmethod
    def from_exception(
        cls, *, exception: BaseException, maximum_variable_length: int = 2000
    ) -> FailureRecord:
        """
        Record ``exception`` while the frames of its stack are still alive.

        :param maximum_variable_length: How many characters of the text of one variable
            are kept.
        """
        stack = list(walk_tb(exception.__traceback__))
        behaviours = [
            frame.f_locals["self"]
            for frame, _ in stack
            if isinstance(frame.f_locals.get("self"), Behaviour)
        ]
        innermost_frame, innermost_line = stack[-1] if stack else (None, None)
        traceback_exception = TracebackException.from_exception(
            exception,
            capture_locals=True,
            max_group_width=sys.maxsize,
            max_group_depth=sys.maxsize,
        )
        for related in cls.related_traceback_exceptions(
            traceback_exception=traceback_exception
        ):
            related.stack = cls.uncut_stack(
                frame_summaries=related.stack,
                maximum_variable_length=maximum_variable_length,
            )
        exception_type = type(exception)
        return cls(
            time_of_failure=datetime.now(),
            origin=FailureOrigin(
                exception_type=f"{exception_type.__module__}.{exception_type.__qualname__}",
                file_name=(
                    innermost_frame.f_code.co_filename
                    if innermost_frame is not None
                    else None
                ),
                line_number=innermost_line,
            ),
            exception_message=str(exception),
            failing_behaviour=behaviours[-1].name if behaviours else None,
            traceback_with_variables="".join(traceback_exception.format()),
            thread_stacks=cls.thread_stacks_text(),
        )

    @staticmethod
    def related_traceback_exceptions(
        *, traceback_exception: TracebackException
    ) -> list[TracebackException]:
        """
        :return: ``traceback_exception``, the exceptions it was raised from or while
            handling and the members of its exception groups, and theirs in turn.
        """
        related = []
        pending = [traceback_exception]
        while pending:
            current = pending.pop()
            related.append(current)
            pending.extend(current.exceptions or [])
            pending.extend(
                chained
                for chained in (current.__cause__, current.__context__)
                if chained is not None
            )
        return related

    @staticmethod
    def uncut_stack(
        *, frame_summaries: list[FrameSummary], maximum_variable_length: int
    ) -> UncutStackSummary:
        """
        :return: ``frame_summaries`` with the text of every variable cut to
            ``maximum_variable_length`` characters.
        """
        stack = UncutStackSummary()
        for frame_summary in frame_summaries:
            if frame_summary.locals is not None:
                frame_summary.locals = {
                    name: text[:maximum_variable_length]
                    for name, text in frame_summary.locals.items()
                }
            stack.append(frame_summary)
        return stack

    @staticmethod
    def thread_stacks_text() -> str:
        """
        :return: The stack of every thread of the process, outermost frame first, headed
            by the name of its thread.
        """
        thread_names = {thread.ident: thread.name for thread in threading.enumerate()}
        sections = []
        for thread_identifier, frame in sys._current_frames().items():
            stack = UncutStackSummary()
            stack.extend(StackSummary.extract(walk_stack(frame)))
            stack.reverse()
            thread_name = thread_names.get(thread_identifier, "an unnamed thread")
            sections.append(
                f"Thread {thread_name} ({thread_identifier}), most recent call last:\n"
                + "".join(stack.format())
            )
        return "\n".join(sections)

    def to_text(self) -> str:
        """
        :return: The record as a section of a plain text file.
        """
        return (
            f"=== {self.time_of_failure.isoformat()} "
            f"{self.origin.exception_type} in {self.failing_behaviour}\n"
            f"{self.origin.file_name}:{self.origin.line_number}\n"
            f"{self.exception_message}\n\n"
            f"{self.traceback_with_variables}\n"
            f"--- The stacks of all threads\n"
            f"{self.thread_stacks}\n"
        )
