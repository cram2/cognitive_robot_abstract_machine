"""
Tests that the snapshots of a statechart's history carry the time their states were
taken at, on the clock of the peer that took them, so that the histories of peers
ticking at different rates share one time axis.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue
from cramph.executor import StatechartExecutor
from cramph.nodes_for_testing import ConstTrueNode
from cramph.plotters.gantt_chart_plotter import HistoryGanttChartPlotter
from cramph.statechart import Statechart
from semantic_digital_twin.world import World

from ..dataset.stepping_clock import SteppingClock
from .test_partitioned_ticking import TwoPeers, two_peers

# %% the snapshots a copy takes


@pytest.fixture
def statechart_on_a_stepping_clock() -> Statechart:
    """
    A statechart of one node, whose context reads a clock the test moves.
    """
    context = StatechartContext(world=World(), clock=SteppingClock(now=12.5))
    statechart = Statechart(context=context)
    statechart.add_node(node=ConstTrueNode(name="node"))
    return statechart


def test_a_compiled_statechart_records_the_time_it_compiled_at(
    statechart_on_a_stepping_clock: Statechart,
) -> None:
    StatechartExecutor(context=statechart_on_a_stepping_clock.context).compile(
        statechart=statechart_on_a_stepping_clock
    )

    assert (
        statechart_on_a_stepping_clock.state_history.latest_item.time
        == statechart_on_a_stepping_clock.context.clock()
    )


def test_a_tick_records_the_time_of_the_clock_of_the_context(
    statechart_on_a_stepping_clock: Statechart,
) -> None:
    executor = StatechartExecutor(context=statechart_on_a_stepping_clock.context)
    executor.compile(statechart=statechart_on_a_stepping_clock)
    statechart_on_a_stepping_clock.context.clock.advance(seconds=0.5)

    executor.tick()

    assert (
        statechart_on_a_stepping_clock.state_history.latest_item.time
        == statechart_on_a_stepping_clock.context.clock()
    )


# %% the snapshots of states another peer took


@pytest.fixture
def two_peers_on_clocks(two_peers: TwoPeers) -> TwoPeers:
    """
    The two peers of :func:`two_peers`, each reading a clock of its own, the motion
    peer's far ahead of the plan peer's.
    """
    two_peers.plan.statechart.context.clock = SteppingClock(now=5.0)
    two_peers.motion.statechart.context.clock = SteppingClock(now=100.0)
    return two_peers


def test_states_applied_from_another_peer_are_recorded_at_the_time_it_took_them(
    two_peers_on_clocks: TwoPeers,
) -> None:
    two_peers_on_clocks.tick_in_turn(rounds=2)

    motion_step = two_peers_on_clocks.plan.node_named(name="motion step")
    started = next(
        item
        for item in two_peers_on_clocks.plan.statechart.state_history.items
        if item.life_cycle_state_of(node=motion_step) == LifeCycleValue.RUNNING
    )
    assert started.time == two_peers_on_clocks.motion.statechart.context.clock()


def test_a_chart_on_the_clock_places_the_states_of_another_peer_at_its_time(
    two_peers_on_clocks: TwoPeers,
) -> None:
    two_peers_on_clocks.tick_in_turn(rounds=2)
    history = two_peers_on_clocks.plan.statechart.state_history
    motion_step = two_peers_on_clocks.plan.node_named(name="motion step")

    spans = HistoryGanttChartPlotter(
        statechart=two_peers_on_clocks.plan.statechart, uses_clock_time=True
    ).life_cycle_spans(node=motion_step)

    running = next(span for span in spans if span.state == LifeCycleValue.RUNNING)
    assert running.start == (
        two_peers_on_clocks.motion.statechart.context.clock() - history.items[0].time
    )


# %% a chart on the clock


@pytest.fixture
def plotter_of_a_history_on_the_clock(
    statechart_on_a_stepping_clock: Statechart,
) -> HistoryGanttChartPlotter:
    """
    A plotter on the clock of a history whose latest snapshot is half a second after the
    compile.
    """
    executor = StatechartExecutor(context=statechart_on_a_stepping_clock.context)
    executor.compile(statechart=statechart_on_a_stepping_clock)
    statechart_on_a_stepping_clock.context.clock.advance(seconds=0.5)
    executor.tick()
    return HistoryGanttChartPlotter(
        statechart=statechart_on_a_stepping_clock, uses_clock_time=True
    )


def test_the_time_axis_of_a_chart_on_the_clock_is_as_long_as_the_history_lasted(
    plotter_of_a_history_on_the_clock: HistoryGanttChartPlotter,
) -> None:
    assert plotter_of_a_history_on_the_clock.axis_length == 0.5


def test_a_chart_on_the_clock_shows_seconds_without_a_context(
    plotter_of_a_history_on_the_clock: HistoryGanttChartPlotter,
) -> None:
    assert plotter_of_a_history_on_the_clock.use_seconds_for_x_axis


def test_a_chart_on_the_clock_is_as_wide_as_its_seconds(
    plotter_of_a_history_on_the_clock: HistoryGanttChartPlotter,
) -> None:
    plotter = plotter_of_a_history_on_the_clock

    assert plotter.figure_width == pytest.approx(
        plotter.second_width_in_cm / 2.54 * plotter.axis_length
    )


def test_a_chart_on_the_clock_is_rendered(
    plotter_of_a_history_on_the_clock: HistoryGanttChartPlotter, tmp_path: Path
) -> None:
    chart = tmp_path / "chart.png"

    plotter_of_a_history_on_the_clock.plot_gantt_chart(file_name=chart)

    assert chart.is_file()
