"""
Tests of executing statecharts on Giskard through :class:`GiskardClientExecutor`.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta
from threading import Thread
from time import monotonic, sleep

import pytest
from json_msgs.action import JsonAction
from typing_extensions import Iterator

from cramph.composites import (
    ChildChooser,
    ChildChooserAccess,
    CompositeNodeChoosingItsChild,
)
from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.executor import Executor, ExecutorExtension, StatechartExecutor
from cramph.monitors import CountTicks
from cramph.node import EndStatechart, StatechartNode
from cramph.reported_statechart import StatechartPayloadKey
from cramph.ros.statechart_topic import StatechartSynchronizerOnTopic, StatechartTopic
from cramph.statechart import Statechart
from krrood.adapters.json_serializer import to_json
from krrood_synchronization.exceptions import DivergedFromPublisherError
from krrood_synchronization.messages import Sender, StreamPosition
from semantic_digital_twin.adapters.ros import background_node
from giskardpy.middleware.ros2.action_server import ActionServerHandler, GoalOutcome
from giskardpy.middleware.ros2.exceptions import (
    ExecutionAbortedException,
    GiskardStatechartUpdateNotReceivedError,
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
from .test_child_choices import ChooserAnsweringInTurn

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
class ServerPublishingOnTheStatechartTopic(ABC):
    """
    Stands in for Giskard: accepts the goal and runs a copy of its statechart in a
    thread of its own, publishing the changes of the copy on the statechart topic.
    """

    action_server: ActionServerHandler
    """
    The action server the goal arrives at.
    """

    statechart: Statechart
    """
    The client's statechart, whose document the goal hands over.
    """

    updates_lost: int = 0
    """
    How many updates past the last one published the server reports, as if they were
    lost on the way.
    """

    adds_a_node_the_client_lacks: bool = False
    """
    Whether a node joins the copy before it compiles, which leaves it to the document,
    so the states published name a node the client's copy does not hold.
    """

    patience: timedelta = timedelta(seconds=5)
    """
    How long the server waits for the goal to arrive.
    """

    topic: StatechartTopic = field(init=False)
    """
    The connection the changes are published through.
    """

    synchronizer: StatechartSynchronizerOnTopic = field(init=False)
    """
    Publishes the changes of the copy on :attr:`topic`.
    """

    thread: Thread = field(init=False)
    """
    The thread serving the goal.
    """

    def __post_init__(self) -> None:
        self.topic = StatechartTopic(node=background_node.get_node())
        self.synchronizer = StatechartSynchronizerOnTopic(
            sender=Sender(node_name="giskard_on_the_topic", process_id=0),
            topic=self.topic,
        )
        self.thread = Thread(target=self._serve, daemon=True)
        self.thread.start()

    @abstractmethod
    def _serve(self) -> None:
        """
        Serve the goal, from waiting for it to sending its result.
        """

    def _accept_goal(
        self,
        *,
        context: StatechartContext,
        poll_interval: timedelta = timedelta(seconds=0.01),
    ) -> Statechart:
        """
        Wait at most :attr:`patience` for the goal and accept it.

        :param context: The context the copy runs in.
        :param poll_interval: The time between two looks for the goal.
        :return: A copy of :attr:`statechart` built from its document, not yet compiled.
        """
        deadline = monotonic() + self.patience.total_seconds()
        while not self.action_server.has_goal() and monotonic() < deadline:
            sleep(poll_interval.total_seconds())
        self.action_server.accept_goal()
        running = Statechart.from_json(
            data=json.loads(json.dumps(self.statechart.to_json())), context=context
        )
        if self.adds_a_node_the_client_lacks:
            running.add_node(node=CountTicks(name="unknown to the client", ticks=1))
        return running

    def _reported_position(
        self, *, changes_still_to_publish: int = 0
    ) -> StreamPosition:
        """
        :param changes_still_to_publish: How many changes the server is yet to publish
            that the position already counts.
        :return: The position the server reports the stream of the copy to have
            reached, :attr:`updates_lost` past the last update it published.
        """
        return StreamPosition(
            origin=self.synchronizer.origin,
            sequence_number=self.synchronizer.published_sequence_number
            + self.updates_lost
            + changes_still_to_publish,
        )

    def close(self) -> None:
        """
        Wait until the goal was served, then close the connection.
        """
        self.thread.join()
        self.topic.close()


@dataclass(kw_only=True)
class ServerRunningTheGoalOnTheTopic(ServerPublishingOnTheStatechartTopic):
    """
    Runs the statechart of the goal until it ended and answers with the position the
    stream reached.
    """

    outcome: GoalOutcome = GoalOutcome.SUCCEEDED
    """
    How the goal ends.
    """

    def _serve(self) -> None:
        running = self._accept_goal(context=StatechartContext(world=World()))
        executor = StatechartExecutor(
            context=running.context, extensions=[self.synchronizer]
        )
        executor.compile(statechart=running)
        executor.tick_until_end()
        self.action_server.outcome = self.outcome
        self.action_server.result_message = JsonAction.Result(
            result=json.dumps(
                {
                    MotionStatechartPayloadKey.STATECHART_POSITION: to_json(
                        self._reported_position()
                    )
                }
            )
        )
        self.action_server.send_result()


@dataclass(kw_only=True)
class ChooserWaitingForTheClient(ChildChooser[CompositeNodeChoosingItsChild]):
    """
    Never has a choice, so a node it chooses for keeps waiting for the client.
    """

    def has_choice_for(self, *, node: CompositeNodeChoosingItsChild) -> bool:
        return False

    def choose_child(
        self, *, node: CompositeNodeChoosingItsChild
    ) -> StatechartNode | None:
        return None


@dataclass(kw_only=True)
class ServerAskingForAChild(ServerPublishingOnTheStatechartTopic):
    """
    Stands in for Giskard while the choosing node of the goal waits for the client to
    choose its child: compiles the statechart of the goal, repeats a feedback naming the
    node as waiting and a position of the stream, then aborts the goal.
    """

    publishes_a_change_after_each_feedback: bool = False
    """
    Whether every feedback names a change that is published only after it, so the copy
    lacks what each feedback reports while it receives every change.
    """

    feedback_period: timedelta = timedelta(seconds=1)
    """
    How long the feedback is repeated before the goal is aborted.
    """

    feedback_interval: timedelta = timedelta(seconds=0.05)
    """
    The time between two feedbacks.
    """

    def _serve(self) -> None:
        context = StatechartContext(world=World())
        context.add_extension(
            extension=ChildChooserAccess(choosers=[ChooserWaitingForTheClient()])
        )
        running = self._accept_goal(context=context)
        StatechartExecutor(
            context=running.context, extensions=[self.synchronizer]
        ).compile(statechart=running)
        [choosing_node] = running.get_nodes_by_type(
            node_type=CompositeNodeChoosingItsChild
        )
        feedback_count = 0
        feedback_deadline = monotonic() + self.feedback_period.total_seconds()
        while monotonic() < feedback_deadline:
            position = self._reported_position(
                changes_still_to_publish=int(
                    self.publishes_a_change_after_each_feedback
                )
            )
            self.action_server.send_feedback(
                message=JsonAction.Feedback(
                    feedback=json.dumps(
                        {
                            StatechartPayloadKey.GOAL_ID: self.action_server.goal_id,
                            MotionStatechartPayloadKey.WAITING_FOR_CHILD: {
                                choosing_node._node_id: len(choosing_node.children)
                            },
                            MotionStatechartPayloadKey.STATECHART_POSITION: to_json(
                                position
                            ),
                        }
                    )
                )
            )
            feedback_count += 1
            sleep(self.feedback_interval.total_seconds())
            if not self.publishes_a_change_after_each_feedback:
                continue
            running.observation_state[choosing_node] = (
                ObservationStateValue.TRUE
                if feedback_count % 2
                else ObservationStateValue.FALSE
            )
            self.synchronizer.publish_changes(tick_count=feedback_count)
            sleep(self.feedback_interval.total_seconds())
        self.action_server.outcome = GoalOutcome.ABORTED
        self.action_server.result_message = JsonAction.Result(result=json.dumps({}))
        self.action_server.send_result()


# %% fixtures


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


@dataclass(kw_only=True)
class ClientWithAChoosingNode:
    """
    A client that compiled a statechart whose node chooses its child on the client.
    """

    executor: GiskardClientExecutor
    """
    Sends the statechart to Giskard.
    """

    chooser: ChooserAnsweringInTurn
    """
    Chooses the child of the node, taking it from its children once asked.
    """


@pytest.fixture()
def client_with_a_choosing_node(
    giskard_command_server: ActionServerHandler,
) -> Iterator[ClientWithAChoosingNode]:
    """
    A client whose chooser holds one child to give.
    """
    world = World()
    WorldSynchronizer(node=background_node.get_node(), _world=world)
    executor = GiskardClientExecutor(
        node_handle=background_node.get_node(), world=world
    )
    chooser = ChooserAnsweringInTurn(children=[CountTicks(name="chosen", ticks=1)])
    executor.context.add_extension(extension=ChildChooserAccess(choosers=[chooser]))
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=CompositeNodeChoosingItsChild(name="choosing"))
    executor.compile(statechart=statechart)
    yield ClientWithAChoosingNode(executor=executor, chooser=chooser)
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
    A goal executed without a debug output asks for the default :class:`DebugOutput`.
    """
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
) -> None:
    server = ServerRunningTheGoalOnTheTopic(
        action_server=giskard_command_server,
        statechart=executor_with_an_ending_statechart.statechart,
    )

    executor_with_an_ending_statechart.execute()
    server.close()

    assert executor_with_an_ending_statechart.statechart.is_ended()


def test_a_client_whose_copy_does_not_catch_up_reports_it(
    giskard_command_server: ActionServerHandler,
    executor_with_an_ending_statechart: GiskardClientExecutor,
) -> None:
    server = ServerRunningTheGoalOnTheTopic(
        action_server=giskard_command_server,
        statechart=executor_with_an_ending_statechart.statechart,
        updates_lost=1,
    )

    with pytest.raises(GiskardStatechartUpdateNotReceivedError):
        executor_with_an_ending_statechart.execute()
    server.close()


def test_a_copy_that_diverged_from_giskard_fails_a_succeeded_goal_with_the_divergence(
    giskard_command_server: ActionServerHandler,
    executor_with_an_ending_statechart: GiskardClientExecutor,
) -> None:
    """
    An update that arrived but could not be applied is not one that did not arrive.
    """
    server = ServerRunningTheGoalOnTheTopic(
        action_server=giskard_command_server,
        statechart=executor_with_an_ending_statechart.statechart,
        adds_a_node_the_client_lacks=True,
    )

    with pytest.raises(DivergedFromPublisherError):
        executor_with_an_ending_statechart.execute()
    server.close()


def test_an_aborted_goal_raises_why_it_aborted_although_the_copy_did_not_catch_up(
    giskard_command_server: ActionServerHandler,
    executor_with_an_ending_statechart: GiskardClientExecutor,
) -> None:
    """
    Why the goal aborted tells the caller more than that the copy fell behind.
    """
    server = ServerRunningTheGoalOnTheTopic(
        action_server=giskard_command_server,
        statechart=executor_with_an_ending_statechart.statechart,
        outcome=GoalOutcome.ABORTED,
        updates_lost=1,
    )

    with pytest.raises(ExecutionAbortedException):
        executor_with_an_ending_statechart.execute()
    server.close()


# %% choosing a child on the statechart Giskard runs


def test_the_client_chooses_a_child_once_its_copy_holds_what_giskard_reports(
    giskard_command_server: ActionServerHandler,
    client_with_a_choosing_node: ClientWithAChoosingNode,
) -> None:
    server = ServerAskingForAChild(
        action_server=giskard_command_server,
        statechart=client_with_a_choosing_node.executor.statechart,
    )

    with pytest.raises(ExecutionAbortedException):
        client_with_a_choosing_node.executor.execute()
    server.close()

    assert client_with_a_choosing_node.chooser.children == []


def test_the_client_chooses_no_child_while_its_copy_lacks_what_giskard_reports(
    giskard_command_server: ActionServerHandler,
    client_with_a_choosing_node: ClientWithAChoosingNode,
) -> None:
    """
    The node may be waiting in a part of the statechart the copy does not hold yet.
    """
    children_before = list(client_with_a_choosing_node.chooser.children)
    server = ServerAskingForAChild(
        action_server=giskard_command_server,
        statechart=client_with_a_choosing_node.executor.statechart,
        updates_lost=1,
    )

    with pytest.raises(ExecutionAbortedException):
        client_with_a_choosing_node.executor.execute()
    server.close()

    assert client_with_a_choosing_node.chooser.children == children_before


def test_a_copy_that_does_not_catch_up_with_what_giskard_reports_fails_the_goal(
    giskard_command_server: ActionServerHandler,
    client_with_a_choosing_node: ClientWithAChoosingNode,
) -> None:
    """
    Otherwise the node would wait for its child for as long as the goal runs.
    """
    client_with_a_choosing_node.executor.statechart_update_timeout = timedelta(
        seconds=0.2
    )
    server = ServerAskingForAChild(
        action_server=giskard_command_server,
        statechart=client_with_a_choosing_node.executor.statechart,
        updates_lost=1,
    )

    with pytest.raises(GiskardStatechartUpdateNotReceivedError):
        client_with_a_choosing_node.executor.execute()
    server.close()


def test_a_copy_that_receives_every_change_after_its_feedback_keeps_the_goal_running(
    giskard_command_server: ActionServerHandler,
    client_with_a_choosing_node: ClientWithAChoosingNode,
) -> None:
    """
    While Giskard keeps changing the statechart, each feedback may name a change that is
    still on its way, so the copy can lack what every feedback reports without lagging.
    """
    client_with_a_choosing_node.executor.statechart_update_timeout = timedelta(
        seconds=0.5
    )
    server = ServerAskingForAChild(
        action_server=giskard_command_server,
        statechart=client_with_a_choosing_node.executor.statechart,
        publishes_a_change_after_each_feedback=True,
        feedback_period=timedelta(seconds=2),
        feedback_interval=timedelta(seconds=0.1),
    )

    with pytest.raises(ExecutionAbortedException):
        client_with_a_choosing_node.executor.execute()
    server.close()


def test_a_copy_that_diverged_from_giskard_fails_the_goal_with_the_divergence(
    giskard_command_server: ActionServerHandler,
    client_with_a_choosing_node: ClientWithAChoosingNode,
) -> None:
    server = ServerAskingForAChild(
        action_server=giskard_command_server,
        statechart=client_with_a_choosing_node.executor.statechart,
        adds_a_node_the_client_lacks=True,
    )

    with pytest.raises(DivergedFromPublisherError):
        client_with_a_choosing_node.executor.execute()
    server.close()


# %% closing


class TestGiskardClientExecutorClose:
    """
    Closing a client has to stop announcing its heartbeat, or the timer keeps ticking on
    a node nobody is using any more.
    """

    def test_close_stops_the_heartbeat(self, *, giskard_command_server):
        world = World()
        WorldSynchronizer(node=background_node.get_node(), _world=world)

        executor = GiskardClientExecutor(
            node_handle=background_node.get_node(), world=world, announces_presence=True
        )

        executor.close()

        assert executor.heartbeat_publisher.timer.is_canceled


class TestAnnouncingPresence:
    """
    A client is only watched by Giskard once it announces itself, and it only does that
    when asked to: a goal that is stopped because heartbeats went missing is the wrong
    default for a client on a busy machine.
    """

    def test_a_client_does_not_announce_itself_unless_asked(
        self, *, giskard_command_server
    ):
        world = World()
        WorldSynchronizer(node=background_node.get_node(), _world=world)

        executor = GiskardClientExecutor(
            node_handle=background_node.get_node(), world=world
        )

        assert executor.heartbeat_publisher is None

    def test_a_client_that_never_announced_itself_can_be_closed(
        self, *, giskard_command_server
    ):
        world = World()
        WorldSynchronizer(node=background_node.get_node(), _world=world)
        executor = GiskardClientExecutor(
            node_handle=background_node.get_node(), world=world
        )

        executor.close()

        assert executor.heartbeat_publisher is None

    def test_a_client_asked_to_on_construction_announces_itself(
        self, *, giskard_command_server
    ):
        world = World()
        WorldSynchronizer(node=background_node.get_node(), _world=world)

        executor = GiskardClientExecutor(
            node_handle=background_node.get_node(), world=world, announces_presence=True
        )

        assert not executor.heartbeat_publisher.timer.is_canceled()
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

        assert not executor.heartbeat_publisher.timer.is_canceled()
        executor.close()

    def test_announcing_twice_keeps_the_first_heartbeat(
        self, *, giskard_command_server
    ):
        world = World()
        WorldSynchronizer(node=background_node.get_node(), _world=world)
        executor = GiskardClientExecutor(
            node_handle=background_node.get_node(), world=world, announces_presence=True
        )
        first_publisher = executor.heartbeat_publisher

        executor.announce_presence()

        assert executor.heartbeat_publisher is first_publisher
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
