"""
Tests of applying the states Giskard publishes to the statechart of the peer that
offered it.
"""

from dataclasses import dataclass, field

from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue
from cramph.monitors import CountSimulationTimeSeconds
from cramph.node import StatechartNode
from cramph.state_history import StateHistory, StateHistoryObserver
from cramph.statechart import Statechart
from cramph.statechart_stream import StatechartSynchronizer
from giskardpy.motion_statechart.graph_node import EndMotion
from semantic_digital_twin.input_synchronization import InputSynchronizer
from semantic_digital_twin.world import World

from ...cramph_test.dataset.statechart_stream_mimics import (
    TickedSynchronizerPublishingIntoList,
)
from ...cramph_test.test_statechart.test_statechart_stream import deliver
from .test_motion_server import MotionServerFixture, motion_server

# %% mimics


@dataclass(kw_only=True)
class ObserverRecordingLifeCycles(StateHistoryObserver):
    """
    Records the life cycle state one node has in every snapshot a history tells it
    about.
    """

    node: StatechartNode
    """
    The node whose life cycle state is recorded.
    """

    life_cycle_states: list[LifeCycleValue] = field(default_factory=list)
    """
    The life cycle state of :attr:`node` in every snapshot, in the order they were
    recorded.
    """

    statechart_ended: list[bool] = field(default_factory=list)
    """
    Whether the statechart of :attr:`node` had ended in every snapshot, in the order
    they were recorded.
    """

    def on_state_change(self, *, history: StateHistory) -> None:
        self.life_cycle_states.append(history.latest_item.life_cycle_state[self.node])
        self.statechart_ended.append(self.node.statechart.is_ended())


@dataclass(kw_only=True)
class InitiatorFollowingTheUpdates(InputSynchronizer):
    """
    Stands in for the initiator of a run, which follows the updates Giskard publishes of
    the running statechart, from inside the control loop.
    """

    publisher: TickedSynchronizerPublishingIntoList
    """
    Publishes the updates of Giskard's copy of the statechart.
    """

    follower: StatechartSynchronizer
    """
    Keeps the initiator's copy of the offered statechart in step.
    """

    def apply(self) -> bool:
        deliver(publisher=self.publisher, receiver=self.follower)
        return False


# %% following a running statechart


def test_the_initiator_sees_a_node_run_before_the_run_ends(
    motion_server: MotionServerFixture,
) -> None:
    """
    The initiator following a run sees a node running while the statechart has not ended
    yet, and ended at last.
    """
    statechart = Statechart(context=StatechartContext(world=World()))
    statechart.add_node(node=(counter := CountSimulationTimeSeconds(seconds=0.1)))
    statechart.add_node(node=EndMotion.when_true(node=counter))
    observer = ObserverRecordingLifeCycles(node=counter)
    statechart.state_history.add_observer(observer=observer)
    follower = StatechartSynchronizer(sender=motion_server.plan_side.sender)
    follower.start_synchronizing(statechart=statechart)
    following = InitiatorFollowingTheUpdates(
        world=motion_server.executor.context.world,
        publisher=motion_server.statechart_synchronizer,
        follower=follower,
    )
    motion_server.control_loop.inputs.synchronizers.append(following)

    motion_server.run_offered(statechart=statechart)
    following.apply()

    assert (LifeCycleValue.RUNNING, False) in zip(
        observer.life_cycle_states, observer.statechart_ended
    )
    assert observer.statechart_ended[-1]
