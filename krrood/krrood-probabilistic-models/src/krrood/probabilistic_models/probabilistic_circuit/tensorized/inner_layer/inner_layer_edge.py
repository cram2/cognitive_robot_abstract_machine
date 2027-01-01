"""
Edges between the nodes of an inner layer and the nodes of its children.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from typing_extensions import Iterator, Self

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    EdgeMask,
    EdgeValues,
    NodeIndices,
    NodeValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structural_query import (
    NodeCopies,
)


@dataclass(kw_only=True)
class InnerLayerEdge:
    """
    One edge of an inner layer: a node of that layer, and the node of one of its child
    layers that it points at.
    """

    node: int
    """
    The index of the node inside the layer the edge belongs to.
    """

    child_layer_index: int
    """
    The index of the child layer the edge points into, within
    :attr:`InnerLayer.child_layers`.
    """

    child_node: int
    """
    The index of the node inside that child layer.
    """


@dataclass(kw_only=True)
class InnerLayerEdges:
    """
    Several edges of an inner layer, stored as one array per field of
    :class:`InnerLayerEdge`.

    The ``k``-th entry of every array belongs to the ``k``-th edge.
    """

    nodes: NodeIndices
    """
    The node of every edge, see :attr:`InnerLayerEdge.node`.
    """

    child_layer_indices: npt.NDArray[np.int64]
    """
    The child layer of every edge, see :attr:`InnerLayerEdge.child_layer_index`.
    """

    child_nodes: NodeIndices
    """
    The child node of every edge, see :attr:`InnerLayerEdge.child_node`.
    """

    @classmethod
    def concatenate(cls, *, parts: list[InnerLayerEdges]) -> Self:
        """
        :param parts: The edges to join, in order.
        :return: All edges of the parts.
        """
        return cls(
            nodes=np.concatenate([part.nodes for part in parts]),
            child_layer_indices=np.concatenate(
                [part.child_layer_indices for part in parts]
            ),
            child_nodes=np.concatenate([part.child_nodes for part in parts]),
        )

    def filter_by_mask(self, *, mask: EdgeMask) -> Self:
        """
        :param mask: For every edge, whether it is kept.
        :return: The kept edges, in their order.
        """
        return type(self)(
            nodes=self.nodes[mask],
            child_layer_indices=self.child_layer_indices[mask],
            child_nodes=self.child_nodes[mask],
        )

    def connect_node_copies(
        self, *, copies: NodeCopies, copies_of_child_layers: list[NodeCopies]
    ) -> RepeatedEdges:
        """
        :param copies: The copies of the nodes the edges belong to.
        :param copies_of_child_layers: The copies of the nodes of every child layer.
        :return: The edges from every copy into the copies of its child nodes that hold
            for the same event.
        """
        is_split = copies.split_nodes[self.nodes]
        split_positions, single_positions = (
            np.flatnonzero(is_split),
            np.flatnonzero(~is_split),
        )
        positions = np.concatenate(
            [np.tile(split_positions, copies.number_of_events), single_positions]
        )
        event_indices = np.concatenate(
            [
                np.repeat(np.arange(copies.number_of_events), len(split_positions)),
                np.zeros(len(single_positions), dtype=np.int64),
            ]
        )
        child_layer_indices = self.child_layer_indices[positions]
        child_nodes = np.empty(len(positions), dtype=np.int64)
        for child_layer_index, copies_of_child_layer in enumerate(
            copies_of_child_layers
        ):
            mask = child_layer_indices == child_layer_index
            child_nodes[mask] = copies_of_child_layer.indices_in_truncated_layer(
                nodes=self.child_nodes[positions[mask]],
                event_indices=event_indices[mask],
            )
        return RepeatedEdges(
            edges=InnerLayerEdges(
                nodes=copies.indices_in_truncated_layer(
                    nodes=self.nodes[positions], event_indices=event_indices
                ),
                child_layer_indices=child_layer_indices,
                child_nodes=child_nodes,
            ),
            positions=positions,
        )

    def values_of_child_nodes(self, *, child_values: list[NodeValues]) -> EdgeValues:
        """
        :param child_values: The values of the nodes of every child layer.
        :return: The value of the child node of every edge.
        """
        result = np.empty(len(self))
        for child_layer_index, values in enumerate(child_values):
            mask = self.child_layer_indices == child_layer_index
            result[mask] = values[self.child_nodes[mask]]
        return result

    def __len__(self) -> int:
        return len(self.nodes)

    def __iter__(self) -> Iterator[InnerLayerEdge]:
        """
        :return: The edges, one at a time.
        """
        for node, child_layer_index, child_node in zip(
            self.nodes, self.child_layer_indices, self.child_nodes
        ):
            yield InnerLayerEdge(
                node=int(node),
                child_layer_index=int(child_layer_index),
                child_node=int(child_node),
            )


@dataclass(kw_only=True)
class RepeatedEdges:
    """
    Edges between copies of nodes, with the edge each of them repeats.
    """

    edges: InnerLayerEdges
    """
    The edges between the copies.
    """

    positions: npt.NDArray[np.int64]
    """
    The position of the repeated edge among the original edges, for every edge.
    """
