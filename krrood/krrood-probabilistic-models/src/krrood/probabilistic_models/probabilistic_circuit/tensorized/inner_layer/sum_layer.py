"""
The layer of sum units of a layered probabilistic circuit.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from krrood.random_events.product_algebra import Event, SimpleEvent
from sortedcontainers import SortedSet
from typing_extensions import TYPE_CHECKING, Iterable, Self

from krrood.probabilistic_models.exceptions import ShapeMismatchError
from krrood.probabilistic_models.probabilistic_model import PartialPointType
from krrood.probabilistic_models.probabilistic_circuit.tensorized.matrix_shape import (
    MatrixShape2D,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
    EdgeMask,
    EdgeValues,
    NodeMask,
    NodeValues,
    NodeVariableValues,
    SampleArray,
    SampleNodeValues,
    SampleRows,
    VariableIndices,
    VariableMask,
)
from krrood.probabilistic_models.exceptions import NumberOfWeightsMismatchError
from krrood.probabilistic_models.probabilistic_circuit.tensorized.forward_sample_assignment import (
    ForwardSampleAssignment,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.has_parameter_arrays import (
    HasParameterArrays,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    InnerLayer,
    Layer,
    LeafLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    EdgeMatrix,
    EdgeWeighting,
    MixtureOfCrossProducts,
    RowReduction,
    SparseEdgeMatrix,
    SparseEntries,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.inner_layer_edge import (
    InnerLayerEdges,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.moment_query import (
    MomentQuery,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.node_component_supports import (
    NodeComponentSupports,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
    QueryCacheKey,
    memoized,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structural_query import (
    LayerWithLogProbabilities,
    LogProbabilitiesOfLayers,
    StructuralQuery,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.utils import (
    remap_indices,
)


@dataclass(eq=False, repr=False, kw_only=True)
class SumLayer(HasParameterArrays, InnerLayer):
    """
    A layer of sum units.

    All nodes of a sum layer have the same scope, which is the scope of its child
    layers.
    """

    log_weights: BackendArray
    """
    The logarithmic weight of every edge, laid out as :attr:`edges` stores values.

    It is the only array an array backend may replace.
    """

    @classmethod
    def from_entries(
        cls,
        *,
        child_layers: list[Layer],
        log_weights: SparseEntries,
        number_of_nodes: int,
        edge_matrix_type: type[EdgeMatrix] = SparseEdgeMatrix,
    ) -> Self:
        """
        :param child_layers: The child layers.
        :param log_weights: The logarithmic weight of every edge, at the node and the
            column of its child node.
        :param number_of_nodes: The number of nodes of the new layer.
        :param edge_matrix_type: The type of matrix to store the edges in.
        :return: The sum layer with these edges and weights.
        """
        number_of_child_nodes = sum(layer.number_of_nodes for layer in child_layers)
        edges = edge_matrix_type.from_edge_positions(
            rows=log_weights.rows,
            columns=log_weights.columns,
            shape=MatrixShape2D(
                number_of_rows=number_of_nodes, number_of_columns=number_of_child_nodes
            ),
        )
        return cls(
            child_layers=child_layers,
            edges=edges,
            log_weights=edges.stored_values(entries=log_weights, padding=-np.inf),
        )

    @classmethod
    def mixture_of(
        cls, *, child_layers: list[Layer], log_weights: Iterable[float]
    ) -> Self:
        """
        :param child_layers: The child layers, each contributing its first node.
        :param log_weights: The logarithmic weight of every child layer.
        :return: A sum layer with a single node that mixes the first node of every
            child layer.
        :raises NumberOfWeightsMismatchError: If there is not one weight per child
            layer.
        """
        weights = np.array(list(log_weights), dtype=float)
        if len(weights) != len(child_layers):
            raise NumberOfWeightsMismatchError(
                number_of_weights=len(weights), number_of_components=len(child_layers)
            )
        offsets = np.cumsum(
            [0] + [child_layer.number_of_nodes for child_layer in child_layers]
        )
        return cls.from_entries(
            child_layers=child_layers,
            log_weights=SparseEntries(
                data=weights,
                rows=np.zeros(len(child_layers), dtype=np.int64),
                columns=offsets[:-1],
            ),
            number_of_nodes=1,
        )

    @classmethod
    def from_edges(
        cls,
        *,
        child_layers: list[Layer],
        edges: InnerLayerEdges,
        log_weights: EdgeValues,
        number_of_nodes: int,
        edge_matrix_type: type[EdgeMatrix] = SparseEdgeMatrix,
    ) -> Self:
        """
        :param child_layers: The child layers.
        :param edges: The edges from the nodes of the new layer into the child layers.
        :param log_weights: The logarithmic weight of every edge.
        :param number_of_nodes: The number of nodes of the new layer.
        :param edge_matrix_type: The type of matrix to store the edges in.
        :return: The sum layer with these edges and weights.
        """
        offsets = np.concatenate(
            [
                [0],
                np.cumsum(
                    [child_layer.number_of_nodes for child_layer in child_layers]
                ),
            ]
        ).astype(np.int64)
        return cls.from_entries(
            child_layers=child_layers,
            log_weights=SparseEntries(
                data=log_weights,
                rows=edges.nodes,
                columns=offsets[edges.child_layer_indices] + edges.child_nodes,
            ),
            number_of_nodes=number_of_nodes,
            edge_matrix_type=edge_matrix_type,
        )

    @classmethod
    def mixture_of_pieces(
        cls, *, pieces: list[LayerWithLogProbabilities]
    ) -> LayerWithLogProbabilities:
        """
        Mix the pieces a structural query splits every node of a layer into.

        Node ``i`` of the result mixes node ``i`` of every piece, weighted by the
        probability of that piece. Pieces of the same type are joined into one child
        layer, so the number of layers does not grow with the number of pieces.

        :param pieces: The pieces, each with as many nodes as the layer that was split,
            and the log-probabilities of their nodes.
        :return: The mixture and the log-probabilities of its nodes.
        """
        number_of_nodes = pieces[0].layer.number_of_nodes
        pieces_by_type: dict[type[Layer], list[LayerWithLogProbabilities]] = {}
        for piece in pieces:
            pieces_by_type.setdefault(type(piece.layer), []).append(piece)

        child_layers = []
        log_probabilities_per_child_layer = []
        for layer_type, typed_pieces in pieces_by_type.items():
            child_layers.append(
                layer_type.concatenate(layers=[piece.layer for piece in typed_pieces])
            )
            log_probabilities_per_child_layer.extend(
                piece.log_probabilities for piece in typed_pieces
            )

        # the pieces are the columns in order, and node i of every piece sits in row i
        number_of_pieces = len(pieces)
        log_weights = SparseEntries(
            data=np.concatenate(log_probabilities_per_child_layer),
            rows=np.tile(np.arange(number_of_nodes), number_of_pieces),
            columns=np.arange(number_of_pieces * number_of_nodes),
        )

        node_log_probabilities = np.logaddexp.reduce(
            [piece.log_probabilities for piece in pieces], axis=0
        )
        return LayerWithLogProbabilities(
            layer=cls.from_entries(
                child_layers=child_layers,
                log_weights=log_weights,
                number_of_nodes=number_of_nodes,
            ),
            log_probabilities=node_log_probabilities,
        )

    @classmethod
    def concatenation_of_pieces(
        cls, *, pieces: list[LayerWithLogProbabilities]
    ) -> LayerWithLogProbabilities:
        """
        Join the pieces a query splits the nodes of a layer into, in their order.

        A single piece stays as it is, leaf pieces of one type become one layer, and
        other pieces a sum layer with one child of weight one per node.

        :param pieces: The pieces, in the order of their nodes, and the log-
            probabilities of their nodes.
        :return: The joined layer and the log-probabilities of its nodes.
        """
        if len(pieces) == 1:
            return pieces[0]
        log_probabilities = np.concatenate(
            [piece.log_probabilities for piece in pieces]
        )
        layer_types = {type(piece.layer) for piece in pieces}
        layer_type = next(iter(layer_types))
        if len(layer_types) == 1 and issubclass(layer_type, LeafLayer):
            return LayerWithLogProbabilities(
                layer=layer_type.concatenate(layers=[piece.layer for piece in pieces]),
                log_probabilities=log_probabilities,
            )
        number_of_nodes = len(log_probabilities)
        log_weights = SparseEntries(
            data=np.zeros(number_of_nodes),
            rows=np.arange(number_of_nodes),
            columns=np.arange(number_of_nodes),
        )
        return LayerWithLogProbabilities(
            layer=cls.from_entries(
                child_layers=[piece.layer for piece in pieces],
                log_weights=log_weights,
                number_of_nodes=number_of_nodes,
            ),
            log_probabilities=log_probabilities,
        )

    @property
    def variables(self) -> VariableIndices:
        if self._variables_cache is None:
            self._variables_cache = np.unique(
                np.concatenate(
                    [child_layer.variables for child_layer in self.child_layers]
                )
            )
        return self._variables_cache

    @property
    def number_of_own_parameters(self) -> int:
        return self.edges.number_of_edges

    @property
    def trains_without_host_copies(self) -> bool:
        """
        :attr:`Layer.trains_without_host_copies` for sum layers, which do.
        """
        return True

    @property
    def parameters(self) -> list[BackendArray]:
        return [self.log_weights]

    def copy_with_parameters(self, *, parameters: list[BackendArray]) -> Self:
        (log_weights,) = parameters
        return dataclasses.replace(self, log_weights=log_weights)

    def validate_own(self):
        """
        Also require one log-weight for every stored edge.

        :raises ShapeMismatchError: If the log-weights do not have the shape of the
            edges.
        """
        super().validate_own()
        if tuple(self.log_weights.shape) != self.edges.stored_shape:
            raise ShapeMismatchError(
                received_shape=self.edges.stored_shape,
                expected_shape=tuple(self.log_weights.shape),
            )

    # %% edges

    def nodes_with_components(self) -> NodeMask:
        result = np.zeros(self.number_of_nodes, dtype=bool)
        result[self.edges.rows] = True
        return result

    def component_supports(
        self, *, variables: SortedSet, cache: QueryCache | None = None
    ) -> list[NodeComponentSupports]:
        """
        See :meth:`Layer.component_supports`.

        The components of a node are the child nodes its edges lead to.
        """
        child_supports = [
            child_layer.support_of_nodes(variables=variables, cache=cache)
            for child_layer in self.child_layers
        ]
        result = [
            NodeComponentSupports(node=node, supports=[])
            for node in range(self.number_of_nodes)
        ]
        for edge in self.iterate_edges():
            result[edge.node].supports.append(
                child_supports[edge.child_layer_index][edge.child_node]
            )
        return result

    def mixture_components(self) -> list[tuple[Layer, int]]:
        if self.number_of_nodes != 1:
            return []
        edges = self.inner_layer_edges
        return [
            (self.child_layers[child_layer_index], int(child_node))
            for child_layer_index, child_node in zip(
                edges.child_layer_indices, edges.child_nodes
            )
        ]

    def values_of_edges(self, *, child_results: list[npt.NDArray]) -> npt.NDArray:
        """
        Take the value of the child node of every edge.

        :param child_results: The result per child layer, child nodes last.
        :return: One value per edge, the edges last.
        """
        return np.concatenate(child_results, axis=-1)[..., self.edges.columns]

    def has_equal_edges(self, *, other: Self) -> bool:
        """
        See :meth:`InnerLayer.has_equal_edges`.

        The log-weights have to be equal too.
        """
        return super().has_equal_edges(other=other) and np.array_equal(
            self.edge_log_weights, other.edge_log_weights
        )

    def join_copies(
        self, *, child_layers: list[Layer], edges: InnerLayerEdges, copies: list[Self]
    ) -> Self:
        return self.from_edges(
            child_layers=child_layers,
            edges=edges,
            log_weights=np.concatenate([copy.edge_log_weights for copy in copies]),
            number_of_nodes=len(copies) * self.number_of_nodes,
            edge_matrix_type=type(self.edges),
        )

    def store_edges_as(self, *, edge_matrix_type: type[EdgeMatrix]) -> None:
        """
        Store the log-weights in the new matrix too, see
        :meth:`InnerLayer.store_edges_as`.
        """
        log_weights = SparseEntries(
            data=self.edge_log_weights, rows=self.edges.rows, columns=self.edges.columns
        )
        super().store_edges_as(edge_matrix_type=edge_matrix_type)
        self.log_weights = self.edges.stored_values(
            entries=log_weights, padding=-np.inf
        )

    # %% weights

    @property
    def edge_log_weights(self) -> EdgeValues:
        """
        :return: The logarithmic weight of every edge, in the order of :attr:`edges`.
        """
        return self.edges.edge_values(stored=self.log_weights)

    @property
    def log_normalization_constants(self) -> NodeValues:
        """
        :return: ``log(sum(exp(w)))`` over the weights of each node, shape (#nodes,).
        """
        return self.edges.reduce_by_row(
            values=self.log_weights, reduction=RowReduction.LOG_SUM_EXP
        )

    @property
    def normalized_log_weights(self) -> BackendArray:
        """
        :return: The logarithmic weights normalized per node, laid out as
            :attr:`log_weights`.
        """
        return self.log_weights - self.edges.values_of_rows(
            values=self.log_normalization_constants
        )

    @property
    def normalized_edge_log_weights(self) -> EdgeValues:
        """
        :return: The logarithmic weight of every edge, normalized per node.
        """
        return self.edges.edge_values(stored=self.normalized_log_weights)

    @property
    def normalized_weights(self) -> BackendArray:
        """
        :return: The weights in linear space normalized per node, laid out as
            :attr:`log_weights`.
        """
        shifted = self.normalized_log_weights
        # a node whose weights are all -inf normalizes to nan; it is impossible, and the
        # prune pass removes it, so its weights are simply zero here
        return self.namespace.where(
            self.namespace.isfinite(shifted), self.namespace.exp(shifted), 0.0
        )

    def normalize_own(self):
        self.log_weights = self.normalized_log_weights

    # %% queries

    def _weighted_forward(
        self, *, child_results: list[SampleNodeValues]
    ) -> SampleNodeValues:
        """
        Combine the results of the child layers of a linear (non-logarithmic) query
        whose results have the nodes in the last axis.

        :param child_results: The result per child layer, shape (..., #child nodes).
        :return: The result for the nodes of this layer, shape (..., #nodes).
        """
        return self.edges.reduce_child_values_by_row(
            values=self.edges.joined_along_last_axis(parts=child_results),
            reduction=RowReduction.SUM,
            weighting=EdgeWeighting(
                stored=self.normalized_weights, combination=RowReduction.PRODUCT
            ),
        )

    def _weighted_forward_over_nodes(
        self, *, child_results: list[NodeVariableValues]
    ) -> NodeVariableValues:
        """
        Combine the results of the child layers of a query whose results have the nodes
        in the first axis, such as the moments.

        :param child_results: The result per child layer, shape (#child nodes, ...).
        :return: The result for the nodes of this layer, shape (#nodes, ...).
        """
        return self._weighted_forward(
            child_results=[result.T for result in child_results]
        ).T

    def mixture_of_cross_products(
        self, *, cache: QueryCache
    ) -> MixtureOfCrossProducts | None:
        """
        :param cache: The results of the pass.
        :return: The nodes of this layer as mixtures of cross products of the factors of
            its only child layer, ``None`` if they are none or the pass changes the
            likelihoods of that layer.
        """
        if len(self.child_layers) != 1:
            return None
        [products] = self.child_layers
        if not isinstance(products, ProductLayer) or cache.changes_result(
            key=QueryCacheKey.from_query(
                query=type(products).log_likelihood_of_nodes, layer=products
            )
        ):
            return None
        return self.edges.mixture_of_cross_products(
            factor_edges=products.child_column_selection.edges
        )

    def log_weighted_sum(
        self, *, child_results: list[SampleNodeValues]
    ) -> SampleNodeValues:
        """
        Reduce the log-results of the child layers with the normalized log-weights.

        :param child_results: The log-results per child layer, with shape (..., #nodes
            of the child layer).
        :return: The log-result of the nodes of this layer with shape (..., #nodes).
        """
        return self.edges.log_weighted_means_by_row(
            values=self.edges.joined_along_last_axis(parts=child_results),
            log_weights=self.log_weights,
        )

    @memoized
    def log_likelihood_of_nodes(
        self, *, events: SampleArray, cache: QueryCache | None = None
    ) -> SampleNodeValues:
        mixture = self.mixture_of_cross_products(cache=cache)
        if mixture is not None:
            [products] = self.child_layers
            return mixture.log_weighted_means(
                log_factors=products.log_factors_of_nodes(events=events, cache=cache),
                log_weights=self.log_weights,
            )
        child_results = [
            child_layer.log_likelihood_of_nodes(events=events, cache=cache)
            for child_layer in self.child_layers
        ]
        return self.log_weighted_sum(child_results=child_results)

    @memoized
    def cumulative_distribution_of_nodes(
        self, *, events: SampleArray, cache: QueryCache | None = None
    ) -> SampleNodeValues:
        child_results = [
            child_layer.cumulative_distribution_of_nodes(events=events, cache=cache)
            for child_layer in self.child_layers
        ]
        return self._weighted_forward(child_results=child_results)

    @memoized
    def probability_of_simple_event_of_nodes(
        self,
        *,
        event: SimpleEvent,
        variables: SortedSet,
        cache: QueryCache | None = None,
    ) -> NodeValues:
        child_results = [
            self.namespace.reshape(
                child_layer.probability_of_simple_event_of_nodes(
                    event=event, variables=variables, cache=cache
                ),
                (1, -1),
            )
            for child_layer in self.child_layers
        ]
        return self.namespace.reshape(
            self._weighted_forward(child_results=child_results), (-1,)
        )

    @memoized
    def support_of_nodes(
        self, *, variables: SortedSet, cache: QueryCache | None = None
    ) -> list[Event]:
        child_supports = [
            child_layer.support_of_nodes(variables=variables, cache=cache)
            for child_layer in self.child_layers
        ]

        result: list[Event | None] = [None] * self.number_of_nodes
        for edge in self.iterate_edges():
            support = child_supports[edge.child_layer_index][edge.child_node]
            if result[edge.node] is None:
                result[edge.node] = support
            else:
                result[edge.node] = result[edge.node] | support

        return [Event() if support is None else support for support in result]

    @memoized
    def log_mode_of_nodes(
        self, *, variables: SortedSet, cache: QueryCache | None = None
    ) -> tuple[list[Event], NodeValues]:
        child_modes = [
            child_layer.log_mode_of_nodes(variables=variables, cache=cache)
            for child_layer in self.child_layers
        ]

        best_value = np.full(self.number_of_nodes, -np.inf)
        candidates: list[list[Event]] = [[] for _ in range(self.number_of_nodes)]

        for edge, log_weight in zip(
            self.iterate_edges(), self.normalized_edge_log_weights
        ):
            child_events, child_values = child_modes[edge.child_layer_index]
            value = log_weight + child_values[edge.child_node]
            mode = child_events[edge.child_node]
            if value > best_value[edge.node]:
                best_value[edge.node] = value
                candidates[edge.node] = [mode]
            elif value == best_value[edge.node]:
                candidates[edge.node].append(mode)

        modes = []
        for events in candidates:
            if not events:
                modes.append(Event())
                continue
            mode = events[0]
            for event in events[1:]:
                mode = mode | event
            modes.append(mode)

        return modes, best_value

    @memoized
    def moment_of_nodes(
        self,
        *,
        query: MomentQuery,
        variables: SortedSet,
        cache: QueryCache | None = None,
    ) -> NodeVariableValues:
        child_results = [
            child_layer.moment_of_nodes(query=query, variables=variables, cache=cache)
            for child_layer in self.child_layers
        ]
        return self._weighted_forward_over_nodes(child_results=child_results)

    def sample_forward(
        self,
        *,
        assignment: ForwardSampleAssignment,
        samples: SampleArray,
        variables: SortedSet,
    ):
        # the padding slot gets a weight of zero, so it is never drawn
        weights = self.edges.pad(
            values=np.asarray(self.edges.edge_values(stored=self.normalized_weights)),
            padding=0.0,
        )
        for node, rows_of_node in enumerate(assignment.rows_of(layer=self)):
            if not rows_of_node.is_empty:
                self.route_rows_of_node(
                    node=node,
                    rows=rows_of_node.rows,
                    weights=weights,
                    assignment=assignment,
                )

    def route_rows_of_node(
        self,
        *,
        node: int,
        rows: SampleRows,
        weights: EdgeValues,
        assignment: ForwardSampleAssignment,
    ):
        """
        Split the sample rows of one node among its children, in proportion to the
        weights of its edges.

        :param node: The index of the node.
        :param rows: The sample rows assigned to the node.
        :param weights: The normalized weight of every edge, followed by the zero weight
            of the padding slot.
        :param assignment: The assignment to route the rows into.
        """
        positions = self.edges.gather[node]
        probabilities = weights[positions]

        # guard against the accumulated floating point error of the normalization
        total = probabilities.sum()
        if total <= 0:
            return
        counts = np.random.multinomial(len(rows), pvals=probabilities / total)

        # shuffle so that the contiguous chunks handed to the children are an unbiased
        # partition of the rows
        np.random.shuffle(rows)
        chunks = np.split(rows, np.cumsum(counts)[:-1])

        edges = self.inner_layer_edges
        for index in np.flatnonzero(counts):
            position = positions[index]
            assignment.assign(
                layer=self.child_layers[edges.child_layer_indices[position]],
                node=edges.child_nodes[position],
                rows=chunks[index],
            )

    def is_deterministic_of_nodes(
        self, *, variables: SortedSet, cache: QueryCache
    ) -> NodeMask:
        """
        A sum node is deterministic if its children have pairwise disjoint supports.
        """
        supports = [
            child_layer.support_of_nodes(variables=variables, cache=cache)
            for child_layer in self.child_layers
        ]

        supports_per_node: list[list[Event]] = [[] for _ in range(self.number_of_nodes)]
        for edge in self.iterate_edges():
            supports_per_node[edge.node].append(
                supports[edge.child_layer_index][edge.child_node]
            )

        return np.array(
            [
                self.are_pairwise_disjoint(events=node_supports)
                for node_supports in supports_per_node
            ],
            dtype=bool,
        )

    @staticmethod
    def are_pairwise_disjoint(*, events: list[Event]) -> bool:
        """
        :param events: The events to compare.
        :return: Whether no two of the events intersect.
        """
        return all(
            event.intersection_with(other=other).is_empty()
            for index, event in enumerate(events)
            for other in events[index + 1 :]
        )

    # %% structural

    def _structural_pass(
        self,
        *,
        child_results: list[LayerWithLogProbabilities],
        query: StructuralQuery,
    ) -> LayerWithLogProbabilities:
        """
        Update the weights of this layer with the log-probabilities of its children.

        The new weight of an edge is its old weight times the probability of the event
        under the child, and the probability of a node is the sum of its new weights.

        :param child_results: The new child layers and the log-probabilities of their
            nodes.
        :param query: The query to record the result in.
        :return: The new layer and the log-probabilities of its nodes.
        """
        child_log_probabilities = self.values_of_edges(
            child_results=[
                child_result.log_probabilities for child_result in child_results
            ]
        )
        log_weights = SparseEntries(
            data=self.edge_log_weights + child_log_probabilities,
            rows=self.edges.rows,
            columns=self.edges.columns,
        )
        result = self.__class__(
            child_layers=[child_result.layer for child_result in child_results],
            edges=self.edges,
            log_weights=self.edges.stored_values(entries=log_weights, padding=-np.inf),
        )
        # the probability of a node is the sum of its updated weights
        return query.log_probabilities.record(
            result=LayerWithLogProbabilities(
                layer=result, log_probabilities=result.log_normalization_constants
            )
        )

    @memoized
    def log_truncated_of_simple_event(
        self,
        *,
        event: SimpleEvent,
        query: StructuralQuery,
        cache: QueryCache | None = None,
    ) -> LayerWithLogProbabilities:
        child_results = [
            child_layer.log_truncated_of_simple_event(
                event=event, query=query, cache=cache
            )
            for child_layer in self.child_layers
        ]
        return self._structural_pass(child_results=child_results, query=query)

    @memoized
    def log_truncated_of_simple_events(
        self,
        *,
        events: list[SimpleEvent],
        query: StructuralQuery,
        cache: QueryCache | None = None,
    ) -> LayerWithLogProbabilities:
        child_results = [
            child_layer.log_truncated_of_simple_events(
                events=events, query=query, cache=cache
            )
            for child_layer in self.child_layers
        ]

        # every child layer grows by the same factor, and the block of event k is the
        # original sparsity pattern shifted into its own rows and into the k-th block
        # of every child layer
        number_of_events = len(events)
        number_of_entries = self.edges.number_of_edges
        edges = self.inner_layer_edges
        child_node_counts = np.diff(self.column_offsets)
        blocks = np.repeat(np.arange(number_of_events), number_of_entries)

        rows = np.tile(self.edges.rows, number_of_events) + (
            blocks * self.number_of_nodes
        )
        # the child layer i now starts at number_of_events * column_offsets[i], and its
        # block of event k starts k * (its original number of nodes) after that
        first_columns = (
            number_of_events * self.column_offsets[:-1][edges.child_layer_indices]
            + edges.child_nodes
        )
        columns = np.tile(first_columns, number_of_events) + blocks * np.tile(
            child_node_counts[edges.child_layer_indices], number_of_events
        )
        # the weight of an edge times the probability of the event under its child
        data = (
            np.tile(self.edge_log_weights, number_of_events)
            + np.concatenate(
                [child_result.log_probabilities for child_result in child_results]
            )[columns]
        )

        result = self.from_entries(
            child_layers=[child_result.layer for child_result in child_results],
            log_weights=SparseEntries(data=data, rows=rows, columns=columns),
            number_of_nodes=number_of_events * self.number_of_nodes,
            edge_matrix_type=type(self.edges),
        )
        return query.log_probabilities.record(
            result=LayerWithLogProbabilities(
                layer=result, log_probabilities=result.log_normalization_constants
            )
        )

    @memoized
    def log_conditional_of_point(
        self,
        *,
        point: PartialPointType,
        query: StructuralQuery,
        cache: QueryCache | None = None,
    ) -> LayerWithLogProbabilities:
        child_results = [
            child_layer.log_conditional_of_point(point=point, query=query, cache=cache)
            for child_layer in self.child_layers
        ]
        return self._structural_pass(child_results=child_results, query=query)

    def live_edges(
        self, *, alive: NodeMask, log_probabilities: LogProbabilitiesOfLayers
    ) -> EdgeMask:
        """
        Determine the edges that survive a prune.

        :param alive: The live nodes of this layer.
        :param log_probabilities: The log-probabilities of the structural query.
        :return: Which edges survive.
        """
        child_alive = [
            log_probabilities.alive_nodes_of(layer=child_layer)
            for child_layer in self.child_layers
        ]
        return (
            alive[self.edges.rows]
            & (self.edge_log_weights > -np.inf)
            & self.values_of_edges(child_results=child_alive)
        )

    def required_child_nodes(
        self, *, alive: NodeMask, log_probabilities: LogProbabilitiesOfLayers
    ) -> list[tuple[Layer, NodeMask]]:
        """
        See :meth:`Layer.required_child_nodes`.

        A child node is required if an edge that survives :meth:`live_edges` reaches it.
        """
        live = self.live_edges(alive=alive, log_probabilities=log_probabilities)
        edges = self.inner_layer_edges
        result = []
        for child_layer_index, child_layer in enumerate(self.child_layers):
            needed = np.zeros(child_layer.number_of_nodes, dtype=bool)
            needed[
                edges.child_nodes[
                    live & (edges.child_layer_indices == child_layer_index)
                ]
            ] = True
            result.append((child_layer, needed))
        return result

    def rebuild(
        self,
        *,
        needed: dict[int, NodeMask],
        rebuilt: dict[int, Layer | None],
    ) -> Layer | None:
        alive = needed[id(self)]
        if not alive.any():
            return None

        edges = self.inner_layer_edges
        edge_log_weights = self.edge_log_weights
        kept = alive[self.edges.rows] & (edge_log_weights > -np.inf)

        new_child_layers = []
        new_columns = np.full(self.edges.number_of_edges, -1)
        for child_layer_index, child_layer in enumerate(self.child_layers):
            pruned_child = rebuilt.get(id(child_layer))
            if pruned_child is None:
                kept &= edges.child_layer_indices != child_layer_index
                continue
            child_needed = needed[id(child_layer)]
            of_child = edges.child_layer_indices == child_layer_index
            kept[of_child] &= child_needed[edges.child_nodes[of_child]]
            if not (kept & of_child).any():
                continue
            child_remap, number_of_child_nodes = remap_indices(child_needed)
            offset = sum(layer.number_of_nodes for layer in new_child_layers)
            new_columns[of_child] = offset + child_remap[edges.child_nodes[of_child]]
            new_child_layers.append(pruned_child)

        if not new_child_layers:
            return None

        node_remap, number_of_nodes = remap_indices(alive)
        return self.from_entries(
            child_layers=new_child_layers,
            log_weights=SparseEntries(
                data=edge_log_weights[kept],
                rows=node_remap[self.edges.rows[kept]],
                columns=new_columns[kept],
            ),
            number_of_nodes=number_of_nodes,
            edge_matrix_type=type(self.edges),
        )

    @memoized
    def marginal(
        self, *, kept: VariableMask, cache: QueryCache | None = None
    ) -> Layer | None:
        edges = self.inner_layer_edges

        new_child_layers = []
        kept_edges = np.zeros(self.edges.number_of_edges, dtype=bool)
        new_columns = np.full(self.edges.number_of_edges, -1)
        for child_layer_index, child_layer in enumerate(self.child_layers):
            marginal_child = child_layer.marginal(kept=kept, cache=cache)
            if marginal_child is None:
                continue
            kept_child_nodes = child_layer.nodes_over(kept=kept, cache=cache)
            of_child = edges.child_layer_indices == child_layer_index
            of_child[of_child] = kept_child_nodes[edges.child_nodes[of_child]]
            offset = sum(layer.number_of_nodes for layer in new_child_layers)
            new_columns[of_child] = (
                offset + (np.cumsum(kept_child_nodes) - 1)[edges.child_nodes[of_child]]
            )
            kept_edges |= of_child
            new_child_layers.append(marginal_child)

        kept_nodes = self.nodes_over(kept=kept, cache=cache)
        if not new_child_layers or not kept_nodes.any():
            return None
        return self.from_entries(
            child_layers=new_child_layers,
            log_weights=SparseEntries(
                data=self.edge_log_weights[kept_edges],
                rows=(np.cumsum(kept_nodes) - 1)[self.edges.rows[kept_edges]],
                columns=new_columns[kept_edges],
            ),
            number_of_nodes=int(kept_nodes.sum()),
            edge_matrix_type=type(self.edges),
        )

    @memoized
    def simplify(self, *, cache: QueryCache | None = None) -> Layer:
        """
        See :meth:`Layer.simplify`.

        An identity layer is replaced by its only child.
        """
        simplified_children = [
            child_layer.simplify(cache=cache) for child_layer in self.child_layers
        ]
        result = self.__class__(
            child_layers=simplified_children,
            edges=self.edges,
            log_weights=self.namespace.asarray(self.log_weights, copy=True),
        )

        if result.is_identity():
            return simplified_children[0]
        return result

    def is_identity(self) -> bool:
        """
        :return: Whether this layer passes its single child layer through unchanged, so
            that it can be removed without changing the distribution.
        """
        if len(self.child_layers) != 1:
            return False
        if self.edges.shape.number_of_rows != self.edges.shape.number_of_columns:
            return False
        if self.edges.number_of_edges != self.number_of_nodes:
            return False
        # every node points at the node with its own index, and at nothing else
        return bool(
            np.array_equal(self.edges.rows, self.edges.columns)
            and len(np.unique(self.edges.rows)) == self.number_of_nodes
        )
