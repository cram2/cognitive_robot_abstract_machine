"""
Tests for a statechart whose nodes are ticked partly by Giskard and partly by a peer
that offered it, each applying the updates of the other before its tick, see
:class:`~cramph.statechart_stream.TickedStatechartSynchronizer`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from typing_extensions import Callable

from cramph.composites import ChildChooserAccess, CompositeNodeChoosingItsChild
from cramph.context import StatechartContext
from cramph.data_types import Framework, LifeCycleValue, ObservationStateValue
from cramph.exceptions import StatechartRunCancelledError
from cramph.executor import StatechartExecutor
from cramph.monitors import CountSimulationTimeSeconds
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from giskardpy.motion_statechart.graph_node import EndMotion
from cramph.statechart_run import StatechartRunEnd, StatechartRunMailbox
from semantic_digital_twin.input_synchronization import InputSynchronizer
from semantic_digital_twin.world import World

from ...cramph_test.dataset.statechart_stream_mimics import (
    TickedSynchronizerPublishingIntoList,
)
from ...cramph_test.test_statechart.test_composite_node_choosing_its_child import (
    ChooserAnsweringInTurn,
)
from ...cramph_test.test_statechart.test_statechart_stream import deliver
from .test_motion_server import (
    CycleWatchingRunCanceler,
    MotionServerFixture,
    motion_server,
)

# %% mimics


@dataclass(kw_only=True)
class PlanPeerTickingFromTheControlLoop(InputSynchronizer):
    """
    Stands in for the peer that offered a statechart, ticking its own nodes once per
    control cycle of Giskard, taking over Giskard's updates before its tick and handing
    over its own after it.
    """

    executor: StatechartExecutor | None = None
    """
    Ticks the nodes of the plan side.
    """

    synchronizer: TickedSynchronizerPublishingIntoList | None = None
    """
    Keeps the plan side's copy in step with Giskard's.
    """

    server_synchronizer: TickedSynchronizerPublishingIntoList | None = None
    """
    Keeps Giskard's copy in step with the plan side's.
    """

    def apply(self) -> bool:
        deliver(publisher=self.server_synchronizer, receiver=self.synchronizer)
        self.executor.tick()
        deliver(publisher=self.synchronizer, receiver=self.server_synchronizer)
        return False


# %% helpers


@dataclass(kw_only=True)
class PlanSideTicking:
    """
    The plan side of a run it offered to Giskard, ticking its own nodes.
    """

    plan_peer: PlanPeerTickingFromTheControlLoop
    """
    Ticks the nodes of the plan side.
    """

    mailbox: StatechartRunMailbox
    """
    What the plan side receives about the run.
    """

    def ended_without_error(self, *, motion_server: MotionServerFixture) -> bool:
        """
        :return: Whether Giskard ended its run without an error.
        """
        return (
            motion_server.error_of(mailbox=self.mailbox, message_type=StatechartRunEnd)
            is None
        )


@dataclass(kw_only=True)
class PeerStatechart:
    """
    A statechart whose root chooses its child and is ticked by the plan side, as the
    plan side holds it.
    """

    statechart: Statechart
    """
    The plan side's statechart.
    """

    choosing_node: CompositeNodeChoosingItsChild
    """
    The plan side's node choosing its child.
    """

    @classmethod
    def ending_when(
        cls,
        *,
        end_node_factory: Callable[..., StatechartNode],
        children: list[StatechartNode | None],
    ) -> PeerStatechart:
        """
        :param end_node_factory: Builds the node ending the statechart from the
            choosing node.
        :param children: The children the plan side chooses, in turn.
        :return: A statechart running one choosing node, which coraplex ticks, until
            `end_node_factory` ends it.
        """
        context = StatechartContext(world=World(), framework=Framework.CORAPLEX)
        context.add_extension(
            extension=ChildChooserAccess(
                choosers=[ChooserAnsweringInTurn(children=children)]
            )
        )
        statechart = Statechart(context=context)
        choosing_node = CompositeNodeChoosingItsChild(name="choosing")
        statechart.add_node(node=choosing_node)
        statechart.add_node(node=end_node_factory(node=choosing_node))
        statechart.name_ticking_framework(framework=Framework.CORAPLEX)
        return cls(statechart=statechart, choosing_node=choosing_node)

    def offer_and_tick_on_the_plan_side(
        self, *, motion_server: MotionServerFixture
    ) -> PlanSideTicking:
        """
        Compile :attr:`statechart` on the plan side, offer it to `motion_server`, and
        let the plan side tick from inside the control loop of `motion_server`.
        """
        synchronizer = TickedSynchronizerPublishingIntoList(
            sender=motion_server.plan_side.sender
        )
        executor = StatechartExecutor(
            context=self.statechart.context, extensions=[synchronizer]
        )
        executor.compile(statechart=self.statechart)
        mailbox = motion_server.plan_side.offer(
            statechart=self.statechart,
            statechart_position=synchronizer.mark_handed_over(),
        )
        plan_peer = PlanPeerTickingFromTheControlLoop(
            world=motion_server.executor.context.world,
            executor=executor,
            synchronizer=synchronizer,
            server_synchronizer=motion_server.statechart_synchronizer,
        )
        motion_server.control_loop.inputs.synchronizers.append(plan_peer)
        return PlanSideTicking(plan_peer=plan_peer, mailbox=mailbox)

    def node_on(
        self, *, motion_server: MotionServerFixture
    ) -> CompositeNodeChoosingItsChild:
        """
        :return: The node of the motion server that stands for :attr:`choosing_node`.
        """
        return motion_server.executor.statechart.get_node_by_id(
            node_id=self.choosing_node._node_id
        )


def motion_lasting(*, seconds: float) -> CountSimulationTimeSeconds:
    """
    :return: A node that Giskard ticks and that succeeds after `seconds`.
    """
    return CountSimulationTimeSeconds(
        seconds=seconds, ticking_framework=Framework.GISKARDPY
    )


@pytest.fixture()
def giskard_motion_server(motion_server: MotionServerFixture) -> MotionServerFixture:
    """
    :return: A motion server running as giskardpy, as Giskard does.
    """
    motion_server.executor.context.framework = Framework.GISKARDPY
    return motion_server


# %% Giskard runs what the plan side chooses


def test_a_child_the_plan_side_chooses_runs_on_giskard_and_the_run_ends(
    giskard_motion_server: MotionServerFixture,
) -> None:
    server = giskard_motion_server
    child = motion_lasting(seconds=0.1)
    peer_statechart = PeerStatechart.ending_when(
        end_node_factory=EndMotion.when_true, children=[child]
    )
    plan_side = peer_statechart.offer_and_tick_on_the_plan_side(motion_server=server)

    server.motion_server.run_idle_cycle()

    assert plan_side.ended_without_error(motion_server=server)
    server_node = peer_statechart.node_on(motion_server=server)
    assert [type(node) for node in server_node.children] == [type(child)]
    assert (
        server.executor.statechart.last_observation_state[server_node.children[0]]
        == ObservationStateValue.TRUE
    )
    assert server_node.life_cycle_state == LifeCycleValue.SUCCEEDED


def test_both_peers_end_in_the_same_life_cycle_states(
    giskard_motion_server: MotionServerFixture,
) -> None:
    server = giskard_motion_server
    peer_statechart = PeerStatechart.ending_when(
        end_node_factory=EndMotion.when_true, children=[motion_lasting(seconds=0.1)]
    )
    plan_side = peer_statechart.offer_and_tick_on_the_plan_side(motion_server=server)

    server.motion_server.run_idle_cycle()
    plan_side.plan_peer.apply()

    assert np.array_equal(
        peer_statechart.statechart.life_cycle_state.data,
        server.executor.statechart.life_cycle_state.data,
    )


def test_giskard_leaves_a_node_the_plan_side_ticks_to_it(
    giskard_motion_server: MotionServerFixture,
) -> None:
    """
    Giskard has no chooser, and never starts a node another framework ticks.
    """
    server = giskard_motion_server
    peer_statechart = PeerStatechart.ending_when(
        end_node_factory=EndMotion.when_true, children=[]
    )
    server.control_loop.inputs.synchronizers.append(
        CycleWatchingRunCanceler(
            world=server.executor.context.world,
            initiator=server.plan_side,
            statechart_id=peer_statechart.statechart.statechart_id,
            cycles_until_cancel=3,
        )
    )

    mailbox = server.run_offered(statechart=peer_statechart.statechart)

    assert (
        type(server.error_of(mailbox=mailbox, message_type=StatechartRunEnd))
        is StatechartRunCancelledError
    )
    assert (
        peer_statechart.node_on(motion_server=server).life_cycle_state
        == LifeCycleValue.NOT_STARTED
    )


def test_no_child_left_fails_the_node_on_both_peers(
    giskard_motion_server: MotionServerFixture,
) -> None:
    server = giskard_motion_server
    peer_statechart = PeerStatechart.ending_when(
        end_node_factory=EndMotion.when_failed, children=[None]
    )
    plan_side = peer_statechart.offer_and_tick_on_the_plan_side(motion_server=server)

    server.motion_server.run_idle_cycle()

    assert plan_side.ended_without_error(motion_server=server)
    server_node = peer_statechart.node_on(motion_server=server)
    assert server_node.children == []
    assert server_node.life_cycle_state == LifeCycleValue.FAILED
    assert peer_statechart.choosing_node.life_cycle_state == LifeCycleValue.FAILED
