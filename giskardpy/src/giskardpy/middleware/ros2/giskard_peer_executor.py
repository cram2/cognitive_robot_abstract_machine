"""
An executor in a process of its own that runs motion statecharts together with Giskard.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from rclpy.node import Node
from typing_extensions import Self

from cramph.context import StatechartContext
from cramph.data_types import Framework
from cramph.executor import RealTimePacer
from cramph.ros.statechart_runs import StatechartRunInitiatorOnTopics
from cramph.statechart_run import InitiatingStatechartExecutor
from giskardpy.motion_control import MotionControl
from semantic_digital_twin.adapters.ros.world_fetcher import join_shared_world

# %% running motion statecharts with Giskard


@dataclass(kw_only=True)
class GiskardPeerExecutor(InitiatingStatechartExecutor):
    """
    Runs motion statecharts with Giskard as its peer: Giskard ticks their motion nodes,
    this executor ticks the rest as a peer of the coraplex framework.
    """

    @classmethod
    def from_node(
        cls, *, node: Node, world_fetch_timeout: timedelta = timedelta(seconds=300)
    ) -> Self:
        """
        :param node: The node through which the world is fetched and the runs are
            offered on the topics of its namespace.
        :param world_fetch_timeout: How long to wait for Giskard to serve its world.
        :return: An executor on a copy of Giskard's world, kept in step with it.
        """
        world = join_shared_world(
            node, timeout_seconds=world_fetch_timeout.total_seconds()
        )
        context = StatechartContext(world=world, framework=Framework.CORAPLEX)
        MotionControl().extend_context(context=context)
        return cls(
            context=context,
            initiator=StatechartRunInitiatorOnTopics.from_node(node=node, world=world),
            pacer=RealTimePacer(),
        )
