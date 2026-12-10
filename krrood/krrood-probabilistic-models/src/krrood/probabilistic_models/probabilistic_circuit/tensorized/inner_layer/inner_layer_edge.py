"""
Edges between the nodes of an inner layer and the nodes of its children.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from typing_extensions import Iterator, Self

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    NodeIndices,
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
