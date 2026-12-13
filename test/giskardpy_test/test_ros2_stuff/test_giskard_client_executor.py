"""
Tests of executing statecharts on Giskard through
:class:`GiskardClientExecutor`."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from threading import Thread
from time import sleep

import pytest
from json_msgs.action import JsonAction
from typing_extensions import Any, Iterator

from cramph.context import StatechartContext
from cramph.executor import Executor, ExecutorExtension, StatechartExecutor
from cramph.monitors import CountTicks
from cramph.node import EndStatechart
from cramph.ros.statechart_topic import (
    StatechartTopic,
    TickedStatechartSynchronizerOnTopic,
)
from cramph.statechart import Statechart
from krrood.adapters.json_serializer import to_json
from krrood_synchronization.exceptions import DivergedFromPublisherError
from krrood_synchronization.messages import Sender, StreamPosition
from semantic_digital_twin.adapters.ros import background_node
from giskardpy.middleware.ros2.action_server import ActionServerHandler, GoalOutcome
from giskardpy.middleware.ros2.exceptions import (
    ExecutionAbortedException,
    GiskardStatechartUpdateNotReceivedError,
    GoalRejectedError,
    StatechartNotEndedByResultError,
)
from giskardpy.middleware.ros2.feedback_publisher import MotionStatechartPayloadKey
from giskardpy.middleware.ros2.giskard_client_executor import (
    GiskardClientExecutor,
    GiskardClientExecutorNode,
)
from giskardpy.middleware.ros2.motion_goal import DebugOutput, MotionGoal
from semantic_digital_twin.adapters.ros.world_synchronizer import WorldSynchronizer
from semantic_digital_twin.world import World

from .test_action_client import ServerAnsweringOneGoal, giskard_command_server

# %% mimics


@dataclass(kw_only=True)
class ExtensionCountingCompilesAndRuns(ExecutorExtension):
    """
    An executor extension that counts how often it was told that a statechart compiled
    and that a run stopped.
    """

    compile_count: int = 0
    """
    How often the extension was told that the statechart compiled.
    """

    run_count: int = 0
    """
    How often the extension was told that a run stopped.
    """

    def after_compile(self, *, executor: Executor) -> None:
        self.compile_count += 1

    def after_run(self, *, executor: Executor) -> None:
        self.run_count += 1


@dataclass(kw_only=True)
class ServerRunningTheGoalOnTheTopic:
    """
    Stands in for Giskard: runs the statechart of the goal it accepts until it ended,
    publishing its changes on the statechart topic and applying those of the client, and
    answers with the position the stream reached.
    """

    action_server: ActionServerHandler
    """
    The action server the goal arrives at.
    """

    outcome: GoalOutcome = GoalOutcome.SUCCEEDED
    """
    How the goal ends.
    """

    updates_lost: int = 0
    """
    How many updates past the last one published the answer names, as if they were lost
    on the way.
    """

    patience: timedelta = timedelta(seconds=5)
    """
    How long the server waits for the goal to arrive, and then for its statechart to
    end.
    """

    tick_period: timedelta = timedelta(seconds=0.01)
    """
    The time between two ticks of the server.
    """

    adds_a_node_the_client_lacks: bool = False
    """
    Whether the server adds a node to its copy outside a change block, so the states it
    publishes name a node the client cannot apply them to.
    """

    topic: StatechartTopic = field(init=False)
    """
    The connection the changes are published through.
    """

    thread: Thread = field(init=False)
    """
    The thread serving the goal.
    """

    running: Statechart | None = field(init=False, default=None)
    """
    The statechart of the goal this server runs, once the goal arrived.
    """

    def __post_init__(self) -> None:
        self.topic = StatechartTopic(node=background_node.get_node())
        self.thread = Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        """
        Accept the goal, run its statechart and answer.
        """
        deadline = datetime.now() + self.patience
        while not self.action_server.has_goal() and datetime.now() < deadline:
            sleep(0.01)
        self.action_server.accept_goal()
        goal = MotionGoal.from_json(data=json.loads(self.action_server.goal_msg.goal))
        running = goal.parse_motion_statechart(context=StatechartContext(world=World()))
        if self.adds_a_node_the_client_lacks:
            running.add_node(node=CountTicks(name="unknown to the client", ticks=1))
        synchronizer = TickedStatechartSynchronizerOnTopic(
            sender=Sender(node_name="running_giskard", process_id=0), topic=self.topic
        )
        executor = StatechartExecutor(
            context=running.context, extensions=[synchronizer]
        )
        executor.compile(statechart=running)
        self._tick_until_end(executor=executor)
        self.running = running
        final_position = StreamPosition(
            origin=synchronizer.origin,
            sequence_number=synchronizer.published_sequence_number + self.updates_lost,
        )
        self.action_server.outcome = self.outcome
        self.action_server.result_message = JsonAction.Result(
            result=json.dumps(
                {
                    MotionStatechartPayloadKey.STATECHART_POSITION: to_json(
                        final_position
                    )
                }
            )
        )
        self.action_server.send_result()

    def _tick_until_end(self, *, executor: StatechartExecutor) -> None:
        """
        Tick the statechart of `executor` every :attr:`tick_period` until it ended or
        :attr:`patience` ran out.
        """
        deadline = datetime.now() + self.patience
        while not executor.statechart.is_ended() and datetime.now() < deadline:
            executor.tick()
            sleep(self.tick_period.total_seconds())
        executor.finish_run()

    def close(self) -> None:
        """
        Wait until the goal was served, then close the connection.
        """
        self.thread.join()
        self.topic.close()


@dataclass(kw_only=True)
class ServersOnTheTopic:
    """
    The servers of a test, which close even if the test fails.
    """

    servers: list[ServerRunningTheGoalOnTheTopic] = field(default_factory=list)
    """
    The servers started so far.
    """

    def serve(self, **options: Any) -> ServerRunningTheGoalOnTheTopic:
        """
        :param options: The fields of :class:`ServerRunningTheGoalOnTheTopic`.
        :return: A server running the goal that arrives, closed after the test.
        """
        server = ServerRunningTheGoalOnTheTopic(**options)
        self.servers.append(server)
        return server

    def close(self) -> None:
        """
        Close every server once its goal was served.
        """
        for server in self.servers:
            server.close()


# %% fixtures


@pytest.fixture()
def servers_on_the_topic() -> Iterator[ServersOnTheTopic]:
    """
    The servers a test starts, closed when it ends.
    """
    servers = ServersOnTheTopic()
    yield servers
    servers.close()


@pytest.fixture()
def extension() -> ExtensionCountingCompilesAndRuns:
    """
    :return: The extension of :func:`executor_with_a_statechart`.
    """
    return ExtensionCountingCompilesAndRuns()


@pytest.fixture()
def executor_with_a_statechart(
    giskard_command_server: ActionServerHandler,
    extension: ExtensionCountingCompilesAndRuns,
) -> GiskardClientExecutor:
    """
    :return: A client with `extension` that compiled a statechart of one node.
    """
    world = World()
    WorldSynchronizer(node=background_node.get_node(), _world=world)
    executor = GiskardClientExecutor(
        node_handle=background_node.get_node(), world=world, extensions=[extension]
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=CountTicks(ticks=1))
    executor.compile(statechart=statechart)
    yield executor
    executor.close()


@pytest.fixture()
def executor_with_an_ending_statechart(
    giskard_command_server: ActionServerHandler,
) -> Iterator[GiskardClientExecutor]:
    """
    :return: A client that compiled a statechart ending on the tick after it starts.
    """
    world = World()
    WorldSynchronizer(node=background_node.get_node(), _world=world)
    executor = GiskardClientExecutor(
        node_handle=background_node.get_node(),
        world=world,
        statechart_update_timeout=timedelta(seconds=1),
    )
    statechart = Statechart(context=executor.context)
    counter = CountTicks(ticks=1)
    statechart.add_nodes(nodes=[counter, EndStatechart.when_true(node=counter)])
    executor.compile(statechart=statechart)
    yield executor
    executor.close()


# %% extensions


def test_an_extension_is_told_that_the_statechart_compiled(
    executor_with_a_statechart: GiskardClientExecutor,
    extension: ExtensionCountingCompilesAndRuns,
) -> None:
    assert extension.compile_count == 1


def test_an_extension_is_told_that_an_aborted_goal_stopped(
    giskard_command_server: ActionServerHandler,
    executor_with_a_statechart: GiskardClientExecutor,
    extension: ExtensionCountingCompilesAndRuns,
) -> None:
    ServerAnsweringOneGoal(
        action_server=giskard_command_server,
        outcome_unless_canceled=GoalOutcome.ABORTED,
    )

    with pytest.raises(ExecutionAbortedException):
        executor_with_a_statechart.execute()

    assert extension.run_count == 1


def test_an_extension_is_told_that_a_rejected_goal_stopped(
    giskard_command_server: ActionServerHandler,
    executor_with_a_statechart: GiskardClientExecutor,
    extension: ExtensionCountingCompilesAndRuns,
) -> None:
    """
    A goal Giskard rejects, as it does while it runs a statechart its peers offered,
    raises where its result is awaited, and the run still counts as stopped.
    """
    giskard_command_server.rejects_goals.set()
    executor_with_a_statechart.execute_async()

    with pytest.raises(GoalRejectedError):
        asyncio.run(
            asyncio.wait_for(executor_with_a_statechart.get_result(), timeout=5)
        )

    assert extension.run_count == 1


def test_a_goal_that_succeeds_without_ending_the_statechart_raises(
    giskard_command_server: ActionServerHandler,
    executor_with_a_statechart: GiskardClientExecutor,
) -> None:
    ServerAnsweringOneGoal(
        action_server=giskard_command_server,
        outcome_unless_canceled=GoalOutcome.SUCCEEDED,
    )

    with pytest.raises(StatechartNotEndedByResultError):
        executor_with_a_statechart.execute()


# %% debug output


@pytest.mark.parametrize(
    "debug_output",
    [
        DebugOutput(publishes_expression_markers=True),
        DebugOutput(plots_trajectory=True),
    ],
)
def test_executing_sends_what_giskard_produces_to_debug_the_goal(
    giskard_command_server: ActionServerHandler,
    executor_with_a_statechart: GiskardClientExecutor,
    debug_output: DebugOutput,
) -> None:
    """
    The goal sent to Giskard carries the debug output passed to
    :meth:`GiskardClientExecutor.execute`.
    """
    server = ServerAnsweringOneGoal(
        action_server=giskard_command_server,
        outcome_unless_canceled=GoalOutcome.ABORTED,
    )

    with pytest.raises(ExecutionAbortedException):
        executor_with_a_statechart.execute(debug_output=debug_output)

    sent_goal = MotionGoal.from_json(data=json.loads(server.received_goal_message.goal))
    assert sent_goal.debug_output == debug_output


def test_executing_asks_for_no_debug_output_unless_told_to(
    giskard_command_server: ActionServerHandler,
    executor_with_a_statechart: GiskardClientExecutor,
) -> None:
    """
    A goal executed without a debug output asks for the default
    :class:`DebugOutput`."""
    server = ServerAnsweringOneGoal(
        action_server=giskard_command_server,
        outcome_unless_canceled=GoalOutcome.ABORTED,
    )

    with pytest.raises(ExecutionAbortedException):
        executor_with_a_statechart.execute()

    sent_goal = MotionGoal.from_json(data=json.loads(server.received_goal_message.goal))
    assert sent_goal.debug_output == DebugOutput()


# %% following the statechart Giskard runs


def test_the_client_follows_the_statechart_giskard_runs(
    giskard_command_server: ActionServerHandler,
    executor_with_an_ending_statechart: GiskardClientExecutor,
    servers_on_the_topic: ServersOnTheTopic,
) -> None:
    servers_on_the_topic.serve(action_server=giskard_command_server)

    executor_with_an_ending_statechart.execute()

    assert executor_with_an_ending_statechart.statechart.is_ended()


def test_a_client_whose_copy_does_not_catch_up_reports_it(
    giskard_command_server: ActionServerHandler,
    executor_with_an_ending_statechart: GiskardClientExecutor,
    servers_on_the_topic: ServersOnTheTopic,
) -> None:
    servers_on_the_topic.serve(action_server=giskard_command_server, updates_lost=1)

    with pytest.raises(GiskardStatechartUpdateNotReceivedError):
        executor_with_an_ending_statechart.execute()


def test_a_copy_that_diverged_from_giskard_fails_a_succeeded_goal_with_the_divergence(
    giskard_command_server: ActionServerHandler,
    executor_with_an_ending_statechart: GiskardClientExecutor,
    servers_on_the_topic: ServersOnTheTopic,
) -> None:
    """
    An update that arrived but could not be applied is not one that did not arrive.
    """
    servers_on_the_topic.serve(
        action_server=giskard_command_server, adds_a_node_the_client_lacks=True
    )

    with pytest.raises(DivergedFromPublisherError):
        executor_with_an_ending_statechart.execute()


def test_an_aborted_goal_raises_why_it_aborted_although_the_copy_did_not_catch_up(
    giskard_command_server: ActionServerHandler,
    executor_with_an_ending_statechart: GiskardClientExecutor,
    servers_on_the_topic: ServersOnTheTopic,
) -> None:
    """
    Why the goal aborted tells the caller more than that the copy fell behind.
    """
    servers_on_the_topic.serve(
        action_server=giskard_command_server,
        outcome=GoalOutcome.ABORTED,
        updates_lost=1,
    )

    with pytest.raises(ExecutionAbortedException):
        executor_with_an_ending_statechart.execute()


# %% closing


class TestGiskardClientExecutorClose:
    """
    Closing a client has to stop announcing it, or the timer keeps ticking on a node
    nobody is using any more.
    """

    def test_close_stops_the_announcements(self, *, giskard_command_server):
        world = World()
        WorldSynchronizer(node=background_node.get_node(), _world=world)

        executor = GiskardClientExecutor(
            node_handle=background_node.get_node(), world=world, announces_presence=True
        )

        executor.close()

        assert not executor.presence.heartbeat_node.thread.is_alive()


class TestAnnouncingPresence:
    """
    A client is only watched by Giskard once it announces itself, and it only does that
    when asked to: a goal that is stopped because announcements went missing is the
    wrong default for a client on a busy machine.
    """

    def test_a_client_does_not_announce_itself_unless_asked(
        self, *, giskard_command_server
    ):
        world = World()
        WorldSynchronizer(node=background_node.get_node(), _world=world)

        executor = GiskardClientExecutor(
            node_handle=background_node.get_node(), world=world
        )

        assert executor.presence is None

    def test_a_client_that_never_announced_itself_can_be_closed(
        self, *, giskard_command_server
    ):
        world = World()
        WorldSynchronizer(node=background_node.get_node(), _world=world)
        executor = GiskardClientExecutor(
            node_handle=background_node.get_node(), world=world
        )

        executor.close()

        assert executor.presence is None

    def test_a_client_asked_to_on_construction_announces_itself(
        self, *, giskard_command_server
    ):
        world = World()
        WorldSynchronizer(node=background_node.get_node(), _world=world)

        executor = GiskardClientExecutor(
            node_handle=background_node.get_node(), world=world, announces_presence=True
        )

        assert not executor.presence.timer.is_canceled()
        executor.close()

    def test_a_client_can_start_announcing_itself_later(
        self, *, giskard_command_server
    ):
        world = World()
        WorldSynchronizer(node=background_node.get_node(), _world=world)
        executor = GiskardClientExecutor(
            node_handle=background_node.get_node(), world=world
        )

        executor.announce_presence()

        assert not executor.presence.timer.is_canceled()
        executor.close()

    def test_announcing_twice_keeps_the_first_presence(self, *, giskard_command_server):
        world = World()
        WorldSynchronizer(node=background_node.get_node(), _world=world)
        executor = GiskardClientExecutor(
            node_handle=background_node.get_node(), world=world, announces_presence=True
        )
        first_presence = executor.presence

        executor.announce_presence()

        assert executor.presence is first_presence
        executor.close()


class TestGiskardClientExecutorNodeClose:
    """
    A client that created its own node has to remove it from Giskard's shared executor
    and destroy it again, or every client leaves one more node in that executor's list
    forever.
    """

    def test_close_removes_the_node_from_the_shared_executor(
        self, *, giskard_command_server
    ):
        world = World()
        WorldSynchronizer(node=background_node.get_node(), _world=world)

        client = GiskardClientExecutorNode(node_name="test_client", world=world)
        assert client.node_handle in background_node.executor.get_nodes()

        client.close()

        assert client.node_handle not in background_node.executor.get_nodes()
