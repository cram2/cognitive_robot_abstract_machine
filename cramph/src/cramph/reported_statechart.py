"""
The states of the nodes of a statechart as the copy that ticks them reports them to the
other copies, see :class:`ReportedNodeStates`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from typing_extensions import TYPE_CHECKING, Self

from cramph.data_types import Observation
from cramph.exceptions import ReportedNodeNotInStatechartError
from cramph.statechart import Statechart
from krrood_synchronization.messages import (
    Message,
    StreamPosition,
)

if TYPE_CHECKING:
    from cramph.data_types import Framework
    from cramph.node import StatechartNode
    from cramph.state import ObservationData

# %% the states of the nodes


@dataclass(kw_only=True)
class ReportedNodeStates(Message):
    """
    The states of the nodes of a statechart at one tick, naming every node by its id, so
    that a copy holding the nodes at other indices takes them over.

    Its position tells a receiver whether it is older than a report it already took
    over.
    """

    tick_count: int
    """
    The tick the states were taken at.
    """

    time: float
    """
    The time the states were taken at, on the clock of the publisher's context, see
    :attr:`~cramph.context.StatechartContext.clock`.
    """

    node_ids: list[str]
    """
    The id of every reported node, in the order of the values.
    """

    life_cycle_values: list[float]
    """
    The life cycle value of every node of :attr:`node_ids`.
    """

    observation_values: list[float]
    """
    The observation value of every node of :attr:`node_ids`.
    """

    last_observation_values: list[float]
    """
    The observation every node of :attr:`node_ids` took most recently.
    """

    written_variable_values: list[list[float]]
    """
    The values of the :attr:`~cramph.node.StatechartNode.written_variables` of every
    node of :attr:`node_ids`.
    """

    observation_data: dict[str, Observation] = field(default_factory=dict)
    """
    The observation data of every node of :attr:`node_ids` that holds any, by node id.
    """

    last_observation_data: dict[str, Observation] = field(default_factory=dict)
    """
    The data of the observation every node of :attr:`node_ids` took most recently, for
    every node that holds any, by node id.
    """

    @classmethod
    def from_statechart(
        cls,
        *,
        statechart: Statechart,
        tick_count: int,
        position: StreamPosition,
        ticking_framework: Framework | None,
    ) -> Self:
        """
        :param statechart: The statechart whose states are reported.
        :param tick_count: The tick the states are taken at.
        :param position: Where the report sits in the stream of its publisher.
        :param ticking_framework: The framework ticking `statechart`, None if it ticks
            every node.
        :return: The states of every node of `statechart` that framework ticks, or of
            no node if `statechart` :attr:`~cramph.statechart.Statechart.is_broken`,
            since it may hold nodes of a change block no receiver was sent.
        """
        nodes = (
            []
            if statechart.is_broken
            else [
                node
                for node in statechart.nodes
                if node.is_ticked_by(framework=ticking_framework)
            ]
        )
        indices = [node.index for node in nodes]
        return cls(
            position=position,
            tick_count=tick_count,
            time=statechart.context.clock(),
            node_ids=[node._node_id for node in nodes],
            life_cycle_values=statechart.life_cycle_state.data[indices].tolist(),
            observation_values=statechart.observation_state.data[indices].tolist(),
            last_observation_values=statechart.last_observation_state.data[
                indices
            ].tolist(),
            written_variable_values=[node.written_variable_values for node in nodes],
            observation_data=cls._data_by_node_id(
                nodes=nodes, observation_data=statechart.observation_data
            ),
            last_observation_data=cls._data_by_node_id(
                nodes=nodes, observation_data=statechart.last_observation_data
            ),
        )

    @staticmethod
    def _data_by_node_id(
        *, nodes: list[StatechartNode], observation_data: ObservationData
    ) -> dict[str, Observation]:
        """
        :param nodes: The reported nodes.
        :param observation_data: The observation data of their statechart.
        :return: The data of every node of `nodes` that holds any, by node id.
        """
        return {
            node._node_id: observation_data[node]
            for node in nodes
            if observation_data[node] is not None
        }

    def reports_same_states_as(self, *, other: ReportedNodeStates) -> bool:
        """
        :return: Whether `other` reports the same states for the same nodes, at whatever
            tick and position.
        """
        return (
            self.node_ids == other.node_ids
            and self.life_cycle_values == other.life_cycle_values
            and self.observation_values == other.observation_values
            and self.last_observation_values == other.last_observation_values
            and self.written_variable_values == other.written_variable_values
            and self.observation_data == other.observation_data
            and self.last_observation_data == other.last_observation_data
        )

    def apply(
        self, *, statechart: Statechart, ticking_framework: Framework | None = None
    ) -> None:
        """
        Write the reported states into the nodes of `statechart` with the same ids, and
        record them in its history, which tells its observers. A node of `statechart`
        that is not reported, or that `ticking_framework` ticks, keeps its state. Only a
        copy naming a `ticking_framework` takes over the written variables.

        :param ticking_framework: The framework ticking `statechart`, None to write the
            state of every reported node.
        :raises ReportedNodeNotInStatechartError: If a reported node is not in
            `statechart`.
        """
        nodes = self._nodes_in(statechart=statechart)
        positions_to_write = [
            position
            for position, node in enumerate(nodes)
            if ticking_framework is None
            or not node.is_ticked_by(framework=ticking_framework)
        ]
        indices = [nodes[position].index for position in positions_to_write]
        for state, values in (
            (statechart.life_cycle_state, self.life_cycle_values),
            (statechart.observation_state, self.observation_values),
            (statechart.last_observation_state, self.last_observation_values),
        ):
            state.data[indices] = np.asarray(values)[positions_to_write]
        for position in positions_to_write:
            node_id = self.node_ids[position]
            statechart.observation_data[nodes[position]] = self.observation_data.get(
                node_id
            )
            statechart.last_observation_data[nodes[position]] = (
                self.last_observation_data.get(node_id)
            )
        if ticking_framework is not None:
            for position in positions_to_write:
                nodes[position].take_over_written_variable_values(
                    values=self.written_variable_values[position]
                )
        statechart.record_state(tick_count=self.tick_count, time=self.time)

    def _nodes_in(self, *, statechart: Statechart) -> list[StatechartNode]:
        """
        :return: The node of `statechart` with every id of :attr:`node_ids`, in order.
        :raises ReportedNodeNotInStatechartError: If a reported node is not in
            `statechart`.
        """
        nodes = [
            statechart.find_node_by_id(node_id=node_id) for node_id in self.node_ids
        ]
        missing = [
            node_id for node_id, node in zip(self.node_ids, nodes) if node is None
        ]
        if missing:
            raise ReportedNodeNotInStatechartError(node_ids=missing)
        return nodes
