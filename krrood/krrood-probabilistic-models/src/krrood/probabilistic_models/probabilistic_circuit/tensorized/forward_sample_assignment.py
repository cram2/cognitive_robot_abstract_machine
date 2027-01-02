"""
Assignment of the sample rows of a forward sampling pass to the nodes of a layered
circuit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from typing_extensions import TYPE_CHECKING, Iterable, Self

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    NodeIndices,
    SampleRows,
)

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
        Layer,
    )


@dataclass(kw_only=True)
class SampleRowsOfNode:
    """
    The rows of the sample array that one node has to fill.

    A node with several parents receives one chunk of rows from each of them.
    """

    chunks: list[SampleRows] = field(default_factory=list)
    """
    The chunks of rows received so far.
    """

    def add(self, *, rows: SampleRows) -> None:
        """
        :param rows: Rows the node has to fill as well.
        """
        self.chunks.append(rows)

    @property
    def is_empty(self) -> bool:
        return not self.chunks

    @property
    def rows(self) -> SampleRows:
        """
        :return: All rows the node has to fill.
        """
        return np.concatenate(self.chunks)


@dataclass(kw_only=True)
class AssignedRows:
    """
    The rows of the sample array that the nodes of one layer have to fill.
    """

    rows: SampleRows
    """
    The rows.
    """

    nodes: NodeIndices
    """
    The node that fills each of the :attr:`rows`.
    """


@dataclass(kw_only=True)
class ForwardSampleAssignment:
    """
    Bookkeeping for a top-down sampling pass over a circuit.

    A layer routes the output rows assigned to each of its nodes to the nodes of its
    child layers; a child layer that is shared by several parents accumulates rows from
    each of them before it is its own turn to route them further.
    """

    rows_by_layer: dict[int, list[SampleRowsOfNode]]
    """
    For every layer, keyed by its id, the rows assigned to each of its nodes so far.
    """

    @classmethod
    def from_layers(cls, *, layers: Iterable[Layer]) -> Self:
        """
        :param layers: Every layer that will be visited during the pass.
        :return: An assignment without any rows for every node of every layer.
        """
        return cls(
            rows_by_layer={
                id(layer): [SampleRowsOfNode() for _ in range(layer.number_of_nodes)]
                for layer in layers
            }
        )

    def assign(self, *, layer: Layer, node: int, rows: SampleRows) -> None:
        """
        Route output rows to one node of a layer.

        :param layer: The layer the node belongs to.
        :param node: The index of the node within that layer.
        :param rows: The output rows drawn from that node.
        """
        self.rows_by_layer[id(layer)][node].add(rows=rows)

    def rows_of(self, *, layer: Layer) -> list[SampleRowsOfNode]:
        """
        :param layer: The layer to read the assignment of.
        :return: The rows assigned to every node of that layer so far.
        """
        return self.rows_by_layer[id(layer)]

    def collect_assigned_rows(self, *, layer: Layer) -> AssignedRows | None:
        """
        :param layer: The layer to read the assignment of.
        :return: Every row assigned to a node of that layer so far, ordered by the node,
            or ``None`` if there is none.
        """
        rows, nodes = [], []
        for node, rows_of_node in enumerate(self.rows_of(layer=layer)):
            if rows_of_node.is_empty:
                continue
            rows.append(rows_of_node.rows)
            nodes.append(np.full(len(rows_of_node.rows), node))
        if not rows:
            return None
        return AssignedRows(rows=np.concatenate(rows), nodes=np.concatenate(nodes))
