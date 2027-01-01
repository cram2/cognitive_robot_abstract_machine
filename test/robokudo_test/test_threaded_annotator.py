"""
Threaded annotators run all their computations in one thread they warmed up before.
"""

from __future__ import annotations

# %% imports
import threading
import time
from dataclasses import dataclass, field

from py_trees.common import Status

from robokudo.annotators.core import ThreadedAnnotator

# %% mimics


@dataclass(kw_only=True, eq=False)
class ThreadRecordingAnnotator(ThreadedAnnotator):
    """
    Records the thread its warm-up and each of its computations run in.
    """

    warm_up_threads: list[int] = field(default_factory=list)
    """
    The identifier of the thread of each warm-up.
    """

    compute_threads: list[int] = field(default_factory=list)
    """
    The identifier of the thread of each computation.
    """

    def warm_up(self) -> None:
        self.warm_up_threads.append(threading.get_ident())

    def compute(self) -> Status:
        self.compute_threads.append(threading.get_ident())
        return Status.SUCCESS


def run_computation(*, annotator: ThreadedAnnotator) -> Status:
    """
    :return: The status of the annotator once it finished one computation.
    """
    annotator.initialise()
    while (status := annotator.update()) == Status.RUNNING:
        time.sleep(0.001)
    return status


# %% the thread of the computations


def test_every_computation_runs_in_the_thread_that_was_warmed_up() -> None:
    """
    What the GPU libraries prepared in a thread is there for every later computation.
    """
    annotator = ThreadRecordingAnnotator()
    annotator.setup()

    for _ in range(3):
        run_computation(annotator=annotator)

    [warm_up_thread] = annotator.warm_up_threads
    assert annotator.compute_threads == [warm_up_thread] * 3
    assert warm_up_thread != threading.get_ident()


def test_an_annotator_added_without_setup_still_computes() -> None:
    """
    An annotator that joins the tree while it runs is not warmed up, but works.
    """
    annotator = ThreadRecordingAnnotator()

    assert run_computation(annotator=annotator) == Status.SUCCESS
    assert annotator.warm_up_threads == []
