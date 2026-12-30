"""
The log probabilities every layer of a circuit computes for one query.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import numpy.typing as npt
from sortedcontainers import SortedSet
from typing_extensions import TYPE_CHECKING

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    NodeIndices,
    NodeMask,
    NodeValues,
    NodeVariableMask,
)
from krrood.probabilistic_models.probabilistic_circuit.disjoint_simple_events import (
    DisjointSimpleEvents,
)

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
        Layer,
    )


@dataclass(kw_only=True)
class LayerWithLogProbabilities:
    """
    A layer that a structural query created, with the log-probability of the query under
    each of its nodes.
    """

    layer: Layer
    """
    The created layer.
    """

    log_probabilities: NodeValues
    """
    The log-probability of every node of the layer.
    """


@dataclass(kw_only=True)
class NodeCopies:
    """
    Where the copies of the nodes of a layer are after truncating it to several events.

    A node the events split has one copy per event, every other node a single one. The
    copies are ordered by :attr:`node_groups`, then event by event, single copies last.
    """

    split_nodes: NodeMask
    """
    Whether every node of the original layer has one copy per event.
    """

    number_of_events: int
    """
    The number of events.
    """

    node_groups: NodeIndices
    """
    The group of every node of the original layer, ascending.
    """

    @property
    def number_of_split_nodes(self) -> int:
        """
        :return: The number of nodes with one copy per event.
        """
        return int(self.split_nodes.sum())

    @property
    def number_of_copies(self) -> int:
        """
        :return: The number of nodes of the created layer.
        """
        number_of_split_copies = self.number_of_split_nodes * self.number_of_events
        return number_of_split_copies + int((~self.split_nodes).sum())

    @cached_property
    def number_of_split_nodes_in_group(self) -> NodeIndices:
        """
        :return: For every node, how many nodes of its group have one copy per event.
        """
        return np.bincount(self.node_groups, weights=self.split_nodes).astype(np.int64)[
            self.node_groups
        ]

    @cached_property
    def first_copies(self) -> NodeIndices:
        """
        :return: The copy of every node that holds for the first event.
        """
        split_nodes = np.flatnonzero(self.split_nodes)
        single_nodes = np.flatnonzero(~self.split_nodes)
        nodes_of_copies = np.concatenate(
            [np.tile(split_nodes, self.number_of_events), single_nodes]
        )
        order = np.argsort(self.node_groups[nodes_of_copies], kind="stable")
        result = np.empty(len(self.split_nodes), dtype=np.int64)
        # reversed, so that the first copy of a node is the one that stays
        result[nodes_of_copies[order][::-1]] = np.arange(len(order))[::-1]
        return result

    def copies_of(
        self, *, nodes: NodeIndices, event_indices: npt.NDArray[np.int64]
    ) -> NodeIndices:
        """
        :param nodes: Nodes of the original layer.
        :param event_indices: The position of an event for each of the nodes.
        :return: The copy of each node that holds for its event.
        """
        steps = self.number_of_split_nodes_in_group[nodes] * self.split_nodes[nodes]
        return self.first_copies[nodes] + event_indices * steps

    @classmethod
    def from_scopes(
        cls,
        *,
        scopes: NodeVariableMask,
        events: DisjointSimpleEvents,
        variables: SortedSet,
        node_groups: NodeIndices,
    ) -> NodeCopies:
        """
        :param scopes: Whether every node has every variable in its scope.
        :param events: The events the nodes are truncated to.
        :param variables: The variables of the circuit.
        :param node_groups: The group of every node, ascending.
        :return: The copies of nodes with these scopes, where the events split a node
            that has some but not all of the variables they differ in.
        """
        varying = scopes[
            :, [variable in events.varying_variables for variable in variables]
        ]
        return cls(
            split_nodes=varying.any(axis=1) & ~varying.all(axis=1),
            number_of_events=len(events),
            node_groups=node_groups,
        )


@dataclass(kw_only=True)
class LayerTruncatedToEvents(LayerWithLogProbabilities):
    """
    The layer that truncating a layer to several simple events creates.
    """

    copies: NodeCopies
    """
    Where the nodes of the truncated layer are in the created one.
    """


@dataclass(kw_only=True)
class LogProbabilitiesOfLayers:
    """
    The log-probabilities that a structural query recorded for the layers it created.

    A structural query keeps the number of nodes of every layer it rewrites, so that the
    edges of the parents stay valid, and marks the nodes that became impossible with a
    log-probability of ``-inf``. The prune pass that follows reads them back from here.
    """

    by_layer_id: dict[int, NodeValues] = field(default_factory=dict)
    """
    The log-probabilities of the nodes of every recorded layer, keyed by the :func:`id`
    of the layer.
    """

    def record(self, *, result: LayerWithLogProbabilities) -> LayerWithLogProbabilities:
        """
        :param result: A layer created by the query and the log-probabilities of its
            nodes.
        :return: The same result.
        """
        self.by_layer_id[id(result.layer)] = result.log_probabilities
        return result

    def alive_nodes_of(self, *, layer: Layer) -> NodeMask:
        """
        :param layer: A layer of the circuit the query created.
        :return: Which nodes of the layer are still possible. A layer that nothing was
            recorded for was not rewritten, so all of its nodes are.
        """
        log_probabilities = self.by_layer_id.get(id(layer))
        if log_probabilities is None:
            return np.ones(layer.number_of_nodes, dtype=bool)
        return log_probabilities > -np.inf


@dataclass(kw_only=True)
class StructuralQuery:
    """
    The arguments that every layer of a structural query, a truncation or a
    conditioning, shares.
    """

    variables: SortedSet
    """
    The variables of the circuit.
    """

    singleton_allowed: bool = False
    """
    Whether a truncation to a singleton creates a Dirac delta rather than an impossible
    node.
    """

    log_probabilities: LogProbabilitiesOfLayers = field(
        default_factory=LogProbabilitiesOfLayers
    )
    """
    The log-probabilities of the nodes of every layer the query created.
    """
