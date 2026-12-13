"""
Tests that the statechart inspector offers the statecharts other processes announce and
draws one it joined while it runs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta

import pytest
from typing_extensions import Iterator

from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.ros.statechart_fetching import StatechartFetchServer
from cramph.ros.statechart_presence import StatechartPresence
from cramph.ros.statechart_topic import (
    StatechartTopic,
    TickedStatechartSynchronizerOnTopic,
)
from krrood_synchronization.messages import Sender
from semantic_digital_twin.adapters.ros import background_node

from ...krrood_synchronization_test.test_topic_synchronizer import wait_until
from ..test_statechart.test_statechart_changes import structure
from .test_statechart_fetching import RunningAndJoiningProcess
from .test_statechart_topic import running_statechart

QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
statechart_inspector = pytest.importorskip("cramph.plotters.statechart_inspector")

# %% fixtures


@dataclass(kw_only=True)
class RunningProcess:
    """
    A process that runs a statechart, announces it and serves its snapshot.
    """

    executor: StatechartExecutor
    """
    Ticks the statechart.
    """

    synchronizer: TickedStatechartSynchronizerOnTopic
    """
    Keeps the statechart :attr:`executor` compiles in step.
    """


@pytest.fixture
def running_process(
    init_background_node: None, statechart_context: StatechartContext
) -> Iterator[RunningProcess]:
    """
    The running process on the topics every statechart uses, its statechart compiled and
    announced.
    """
    node = background_node.get_node()
    topic = StatechartTopic(node=node)
    synchronizer = TickedStatechartSynchronizerOnTopic(
        sender=Sender(node_name="running_process", process_id=os.getpid() + 1),
        topic=topic,
    )
    server = StatechartFetchServer(node=node, synchronizer=synchronizer)
    presence = StatechartPresence(node=node, peer=synchronizer.sender)
    executor = StatechartExecutor(context=statechart_context, extensions=[synchronizer])
    executor.compile(statechart=running_statechart(context=statechart_context))
    presence.start_announcing(statechart_id=executor.statechart.statechart_id)
    yield RunningProcess(executor=executor, synchronizer=synchronizer)
    presence.stop()
    server.close()
    topic.close()


@pytest.fixture
def inspector(
    running_process: RunningProcess,
    tmp_path: os.PathLike,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[statechart_inspector.DotGraphViewer]:
    """
    An inspector window drawn offscreen, writing its drawings into a temporary
    directory.
    """
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.chdir(tmp_path)
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    viewer = statechart_inspector.DotGraphViewer()
    yield viewer
    viewer.presence.stop()
    viewer.observer.topic.close()
    viewer.close()
    application.processEvents()


# %% inspecting a running statechart


def test_the_inspector_offers_a_statechart_another_process_announces(
    running_process: RunningProcess, inspector: statechart_inspector.DotGraphViewer
) -> None:
    def offers_the_statechart() -> bool:
        inspector.refresh_statecharts()
        return inspector.statechart_selector.count() == 1

    assert wait_until(condition=offers_the_statechart)
    assert (
        inspector.statechart_selector.itemData(0).statechart_id
        == running_process.executor.statechart.statechart_id
    )


def test_the_inspector_draws_a_statechart_it_joined_while_it_runs(
    running_process: RunningProcess, inspector: statechart_inspector.DotGraphViewer
) -> None:
    ticking = RunningAndJoiningProcess(
        executor=running_process.executor,
        running=running_process.synchronizer,
        joining=inspector.observer,
    )
    running_process.executor.tick()
    ticking_thread = ticking.tick_in_background()
    assert wait_until(
        condition=lambda: (
            inspector.refresh_statecharts() or inspector.statechart_selector.count() > 0
        )
    )

    inspector.on_statechart_selected(0)
    assert wait_until(condition=lambda: inspector.observer.statechart is not None)
    assert wait_until(condition=lambda: running_process.executor.tick_count > 6)
    ticking.stop_ticking.set()
    ticking_thread.join()
    assert wait_until(
        condition=lambda: inspector.observer.has_caught_up_with(
            position=running_process.synchronizer.latest_published_position
        ),
        timeout=timedelta(seconds=10),
    )
    inspector.draw_new_updates()

    running = running_process.executor.statechart
    assert structure(statechart=inspector.drawn_statechart) == structure(
        statechart=running
    )
    assert inspector.drawn_statechart.life_cycle_state == running.life_cycle_state
    assert inspector.statecharts == [0]
