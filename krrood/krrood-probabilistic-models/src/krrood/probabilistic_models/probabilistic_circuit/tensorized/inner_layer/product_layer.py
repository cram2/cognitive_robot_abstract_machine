"""
The layer of product units of a layered probabilistic circuit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_api_compat import array_namespace
from krrood.random_events.product_algebra import Event, SimpleEvent
from sortedcontainers import SortedSet
from typing_extensions import Self

from krrood.probabilistic_models.probabilistic_model import PartialPointType
from krrood.probabilistic_models.probabilistic_circuit.disjoint_simple_events import (
    DisjointSimpleEvents,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.matrix_shape import (
    MatrixShape2D,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
    NodeIndices,
    NodeMask,
    NodeValues,
    NodeVariableValues,
    SampleArray,
    SampleNodeValues,
    VariableIndices,
    VariableMask,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.forward_sample_assignment import (
    ForwardSampleAssignment,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    InnerLayer,
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    ChildColumnSelection,
    EdgeMatrix,
    MixtureOfCrossProducts,
    ReadChildNodes,
    RowReduction,
    SparseEdgeMatrix,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.inner_layer_edge import (
    InnerLayerEdges,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.moment_query import (
    MomentQuery,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
    QueryCacheKey,
    memoized,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structural_query import (
    LayerTruncatedToEvents,
    LayerWithLogProbabilities,
    LogProbabilitiesOfLayers,
    NodeCopies,
    StructuralQuery,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.utils import (
    remap_indices,
)


@dataclass(eq=False, repr=False, kw_only=True)
class ProductLayer(InnerLayer):
    """
    A layer of product units.

    Every node multiplies nodes of its child layers, possibly several of one child
    layer, so its scope is the union of the scopes of its factors. A node of a child
    layer may be a factor of several nodes.
    """

    @classmethod
    def product_of(cls, *, child_layers: list[Layer]) -> Self:
        """
        :param child_layers: The child layers, each contributing its first node.
        :return: A product layer with a single node that multiplies the first node of
            every child layer.
        """
        number_of_child_layers = len(child_layers)
        edges = InnerLayerEdges(
            nodes=np.zeros(number_of_child_layers, dtype=np.int64),
            child_layer_indices=np.arange(number_of_child_layers),
            child_nodes=np.zeros(number_of_child_layers, dtype=np.int64),
        )
        return cls.from_edges(child_layers=child_layers, edges=edges, number_of_nodes=1)

    @classmethod
    def node_wise_product_of(cls, *, child_layers: list[Layer]) -> Self:
        """
        :param child_layers: The child layers, all with the same number of nodes.
        :return: A product layer whose node ``i`` multiplies node ``i`` of every child
            layer.
        """
        number_of_nodes = child_layers[0].number_of_nodes
        number_of_child_layers = len(child_layers)
        nodes = np.tile(np.arange(number_of_nodes), number_of_child_layers)
        edges = InnerLayerEdges(
            nodes=nodes,
            child_layer_indices=np.repeat(
                np.arange(number_of_child_layers), number_of_nodes
            ),
            child_nodes=nodes,
        )
        return cls.from_edges(
            child_layers=child_layers, edges=edges, number_of_nodes=number_of_nodes
        )

    @classmethod
    def node_wise_product_or_only_child(cls, *, child_layers: list[Layer]) -> Layer:
        """
        :param child_layers: The child layers, all with the same number of nodes.
        :return: The only child layer, else the node-wise product of
            :meth:`node_wise_product_of`.
        """
        if len(child_layers) == 1:
            return child_layers[0]
        return cls.node_wise_product_of(child_layers=child_layers)

    @classmethod
    def cross_product(cls, *, child_layers: list[Layer]) -> Self:
        """
        :param child_layers: The child layers.
        :return: A product layer with a node for every combination of one node of each
            child layer, the combinations in row-major order of the child layers.
        """
        combinations = np.indices(
            [child_layer.number_of_nodes for child_layer in child_layers]
        ).reshape(len(child_layers), -1)
        number_of_nodes = combinations.shape[1]
        edges = InnerLayerEdges(
            nodes=np.tile(np.arange(number_of_nodes), len(child_layers)),
            child_layer_indices=np.repeat(
                np.arange(len(child_layers)), number_of_nodes
            ),
            child_nodes=combinations.reshape(-1),
        )
        return cls.from_edges(
            child_layers=child_layers, edges=edges, number_of_nodes=number_of_nodes
        )

    @classmethod
    def from_edges(
        cls,
        *,
        child_layers: list[Layer],
        edges: InnerLayerEdges,
        number_of_nodes: int,
        edge_matrix_type: type[EdgeMatrix] = SparseEdgeMatrix,
    ) -> Self:
        """
        :param child_layers: The child layers.
        :param edges: The edges from the nodes of the new layer into the child layers,
            at most one per node and child node.
        :param number_of_nodes: The number of nodes of the new layer.
        :param edge_matrix_type: The type of matrix to store the edges in.
        :return: The product layer with these edges.
        """
        offsets = np.cumsum(
            [0] + [child_layer.number_of_nodes for child_layer in child_layers]
        ).astype(np.int64)
        return cls(
            child_layers=child_layers,
            edges=edge_matrix_type.from_edge_positions(
                rows=np.asarray(edges.nodes, dtype=np.int64),
                columns=offsets[np.asarray(edges.child_layer_indices, dtype=np.int64)]
                + np.asarray(edges.child_nodes, dtype=np.int64),
                shape=MatrixShape2D(
                    number_of_rows=number_of_nodes, number_of_columns=offsets[-1]
                ),
            ),
        )

    def join_copies(
        self, *, child_layers: list[Layer], edges: InnerLayerEdges, copies: list[Self]
    ) -> Self:
        return self.from_edges(
            child_layers=child_layers,
            edges=edges,
            number_of_nodes=len(copies) * self.number_of_nodes,
            edge_matrix_type=type(self.edges),
        )

    def attach_child_layer(
        self, *, child_layer: Layer, nodes: NodeIndices, child_nodes: NodeIndices
    ):
        """
        Make some nodes of this layer multiply a node of another layer as well, in
        place.

        :param child_layer: The layer to add as a child layer.
        :param nodes: The nodes of this layer that get a new factor.
        :param child_nodes: The node of ``child_layer`` every one of ``nodes``
            multiplies.
        """
        edges = self.inner_layer_edges
        attached = self.from_edges(
            child_layers=self.child_layers + [child_layer],
            edges=InnerLayerEdges(
                nodes=np.concatenate([edges.nodes, np.asarray(nodes, dtype=np.int64)]),
                child_layer_indices=np.concatenate(
                    [
                        edges.child_layer_indices,
                        np.full(len(nodes), len(self.child_layers), dtype=np.int64),
                    ]
                ),
                child_nodes=np.concatenate(
                    [edges.child_nodes, np.asarray(child_nodes, dtype=np.int64)]
                ),
            ),
            number_of_nodes=self.number_of_nodes,
            edge_matrix_type=type(self.edges),
        )
        self.child_layers = attached.child_layers
        self.edges = attached.edges
        self.reset_variables()
        self.__dict__.pop(InnerLayer.inner_layer_edges.attrname, None)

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
        # the edges of a product layer are structure, not parameters
        return 0

    @property
    def trains_without_host_copies(self) -> bool:
        """
        :attr:`Layer.trains_without_host_copies` for product layers, which do.
        """
        return True

    @property
    def scope_width(self) -> int:
        """
        :return: The number of variables up to the largest index in the scope of this
            layer, the width of the scopes it compares.
        """
        return int(self.variables.max()) + 1 if len(self.variables) else 0

    def is_decomposable_of_nodes(self) -> NodeMask:
        """
        A product node is decomposable if no variable is in the scope of more than one
        of its factors.
        """
        # how many factors of every node have every variable in their scope
        occurrences = np.zeros((self.number_of_nodes, self.scope_width), dtype=np.int64)
        np.add.at(
            occurrences,
            self.inner_layer_edges.nodes,
            self.scopes_of_edges(width=self.scope_width),
        )
        return occurrences.max(axis=1, initial=0) <= 1

    def products_over(self, *, variables: VariableIndices) -> NodeMask:
        """
        Find the products over all of the variables, see :meth:`Layer.products_over`.

        :param variables: Indices of variables.
        :return: The nodes whose scope contains every one of the variables.
        """
        variables = np.asarray(variables, dtype=np.int64)
        width = max(self.scope_width, int(variables.max(initial=-1)) + 1)
        return self.node_scopes(width=width)[:, variables].all(axis=1)

    # %% queries

    @property
    def child_column_selection(self) -> ChildColumnSelection:
        """
        :return: The nodes of the child layers the edges read, and the edges over them.
        """
        return self.edges.child_column_selection(
            child_layer_sizes=tuple(
                child_layer.number_of_nodes for child_layer in self.child_layers
            )
        )

    @memoized
    def log_factors_of_nodes(
        self, *, events: SampleArray, cache: QueryCache | None = None
    ) -> SampleNodeValues:
        """
        :param events: The events, as :meth:`log_likelihood_of_nodes` takes them.
        :param cache: The results of the pass.
        :return: The log-likelihoods of the child nodes the edges read, in the order of
            :attr:`child_column_selection`, in the last axis.
        """
        selection = self.child_column_selection
        return selection.edges.joined_along_last_axis(
            parts=[
                child_layer.log_likelihood_of_read_nodes(
                    read_nodes=read_nodes, events=events, cache=cache
                )
                for child_layer, read_nodes in zip(
                    self.child_layers, selection.read_child_nodes
                )
            ]
        )

    def mixture_of_cross_products(
        self, *, sums: EdgeMatrix, cache: QueryCache
    ) -> MixtureOfCrossProducts | None:
        """
        :param sums: The edges from sums into the nodes of this layer, which are the
            columns.
        :param cache: The results of the pass.
        :return: The sums as mixtures of cross products of the factors of this layer,
            ``None`` if they are none or the pass changes the log-likelihoods of this
            layer.
        """
        if cache.changes_result(
            key=QueryCacheKey.from_query(
                query=type(self).log_likelihood_of_nodes, layer=self
            )
        ):
            return None
        return sums.mixture_of_cross_products(
            factor_edges=self.child_column_selection.edges
        )

    def log_likelihood_of_mixtures(
        self,
        *,
        mixtures: EdgeMatrix,
        log_weights: BackendArray,
        events: SampleArray,
        cache: QueryCache,
    ) -> SampleNodeValues | None:
        """
        :meth:`Layer.log_likelihood_of_mixtures` from the factors of the products,
        without computing the products, if the mixtures are
        :meth:`mixture_of_cross_products`.
        """
        mixture = self.mixture_of_cross_products(sums=mixtures, cache=cache)
        if mixture is None:
            return None
        return mixture.log_weighted_means(
            log_factors=self.log_factors_of_nodes(events=events, cache=cache),
            log_weights=log_weights,
        )

    def log_likelihood_of_read_nodes(
        self, *, read_nodes: ReadChildNodes, events: SampleArray, cache: QueryCache
    ) -> SampleNodeValues:
        """
        :meth:`Layer.log_likelihood_of_read_nodes`, which multiplies the factors of only
        the read nodes unless the pass has or changes the likelihoods of all nodes.
        """
        edges = self.child_column_selection.edges
        edges_of_read_nodes = read_nodes.edges_of_read_nodes(edges=edges)
        key = QueryCacheKey.from_query(
            query=type(self).log_likelihood_of_nodes, layer=self
        )
        if (
            edges_of_read_nodes is edges
            or key in cache.results
            or cache.changes_result(key=key)
        ):
            return super().log_likelihood_of_read_nodes(
                read_nodes=read_nodes, events=events, cache=cache
            )
        return self.sums_of_log_factors(
            edges=edges_of_read_nodes, events=events, cache=cache
        )

    def combine_factors(
        self, *, child_results: list[BackendArray], reduction: RowReduction
    ) -> BackendArray:
        """
        Combine, per node, the results of the child nodes it multiplies.

        :param child_results: The result per child layer with the child nodes last,
            arrays of one backend.
        :param reduction: How the results of the factors are combined; a node without
            factors gets its identity.
        :return: The combined result with the nodes of this layer last, an array of that
            backend.
        """
        selection = self.child_column_selection
        return selection.edges.reduce_child_values_by_row(
            values=selection.read_child_values(child_values=child_results),
            reduction=reduction,
        )

    def sums_of_log_factors(
        self, *, edges: EdgeMatrix, events: SampleArray, cache: QueryCache
    ) -> SampleNodeValues:
        """
        :param edges: Edges of :attr:`child_column_selection`, some of its rows or all.
        :param events: The events, as :meth:`log_likelihood_of_nodes` takes them.
        :param cache: The results of the pass.
        :return: The log-likelihood of every row of the edges, from the only child layer
            where it computes them, from :meth:`log_factors_of_nodes` otherwise.
        """
        if (
            len(self.child_layers) == 1
            and edges.shape.number_of_columns == self.child_layers[0].number_of_nodes
        ):
            [child_layer] = self.child_layers
            log_likelihoods = child_layer.log_likelihood_of_products(
                products=edges, events=events, cache=cache
            )
            if log_likelihoods is not None:
                return log_likelihoods
        return edges.reduce_child_values_by_row(
            values=self.log_factors_of_nodes(events=events, cache=cache),
            reduction=RowReduction.SUM,
        )

    @memoized
    def log_likelihood_of_nodes(
        self, *, events: SampleArray, cache: QueryCache | None = None
    ) -> SampleNodeValues:
        return self.sums_of_log_factors(
            edges=self.child_column_selection.edges, events=events, cache=cache
        )

    @memoized
    def cumulative_distribution_of_nodes(
        self, *, events: SampleArray, cache: QueryCache | None = None
    ) -> SampleNodeValues:
        child_results = [
            child_layer.cumulative_distribution_of_nodes(events=events, cache=cache)
            for child_layer in self.child_layers
        ]
        return self.combine_factors(
            child_results=child_results, reduction=RowReduction.PRODUCT
        )

    @memoized
    def probability_of_simple_event_of_nodes(
        self,
        *,
        event: SimpleEvent,
        variables: SortedSet,
        cache: QueryCache | None = None,
    ) -> NodeValues:
        child_results = [
            child_layer.probability_of_simple_event_of_nodes(
                event=event, variables=variables, cache=cache
            )
            for child_layer in self.child_layers
        ]
        namespace = array_namespace(*child_results)
        combined = self.combine_factors(
            child_results=[
                namespace.reshape(result, (1, -1)) for result in child_results
            ],
            reduction=RowReduction.PRODUCT,
        )
        return namespace.reshape(combined, (-1,))

    @memoized
    def support_of_nodes(
        self, *, variables: SortedSet, cache: QueryCache | None = None
    ) -> list[Event]:
        child_supports = [
            child_layer.support_of_nodes(variables=variables, cache=cache)
            for child_layer in self.child_layers
        ]

        own_variables = {variables[index] for index in self.variables}
        result: list[Event | None] = [None] * self.number_of_nodes

        for edge in self.iterate_edges():
            support = child_supports[edge.child_layer_index][edge.child_node]
            if result[edge.node] is None:
                result[edge.node] = support.fill_missing_variables_pure(
                    variables=own_variables
                )
            else:
                result[edge.node] = result[edge.node] & support

        return [Event() if support is None else support for support in result]

    @memoized
    def log_mode_of_nodes(
        self, *, variables: SortedSet, cache: QueryCache | None = None
    ) -> tuple[list[Event], NodeValues]:
        child_modes = [
            child_layer.log_mode_of_nodes(variables=variables, cache=cache)
            for child_layer in self.child_layers
        ]

        own_variables = {variables[index] for index in self.variables}
        events: list[Event | None] = [None] * self.number_of_nodes
        values = np.zeros(self.number_of_nodes)

        for edge in self.iterate_edges():
            child_event = child_modes[edge.child_layer_index][0][edge.child_node]
            values[edge.node] += child_modes[edge.child_layer_index][1][edge.child_node]
            if events[edge.node] is None:
                events[edge.node] = child_event.fill_missing_variables_pure(
                    variables=own_variables
                )
            else:
                events[edge.node] = events[edge.node].intersection_with(
                    other=child_event
                )

        return [Event() if event is None else event for event in events], values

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
        # the moments of a decomposable product are the moments of the factor that owns
        # the variable, so summing the (zero padded) child moments is the right reduction
        return self.combine_factors(
            child_results=[child_result.T for child_result in child_results],
            reduction=RowReduction.SUM,
        ).T

    def sample_forward(
        self,
        *,
        assignment: ForwardSampleAssignment,
        samples: SampleArray,
        variables: SortedSet,
    ):
        rows_per_node = assignment.rows_of(layer=self)
        for edge in self.iterate_edges():
            rows_of_node = rows_per_node[edge.node]
            if rows_of_node.is_empty:
                continue
            assignment.assign(
                layer=self.child_layers[edge.child_layer_index],
                node=edge.child_node,
                rows=rows_of_node.rows,
            )

    # %% structural

    def _structural_pass(
        self,
        *,
        child_results: list[LayerWithLogProbabilities],
        query: StructuralQuery,
    ) -> LayerWithLogProbabilities:
        """
        Accumulate the log-probabilities of the children of every node.

        :param child_results: The new child layers and the log-probabilities of their
            nodes.
        :param query: The query to record the result in.
        :return: The new layer and the log-probabilities of its nodes.
        """
        result = self.__class__(
            child_layers=[child_result.layer for child_result in child_results],
            edges=self.edges,
        )

        return query.log_probabilities.record(
            result=LayerWithLogProbabilities(
                layer=result,
                log_probabilities=result.sum_of_factor_log_probabilities(
                    child_results=child_results
                ),
            )
        )

    def sum_of_factor_log_probabilities(
        self, *, child_results: list[LayerWithLogProbabilities]
    ) -> NodeValues:
        """
        :param child_results: The log-probabilities of the nodes of every child layer.
        :return: The log-probability of every node, the sum over its factors.
        """
        return self.combine_factors(
            child_results=[
                child_result.log_probabilities for child_result in child_results
            ],
            reduction=RowReduction.SUM,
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
        events: DisjointSimpleEvents,
        query: StructuralQuery,
        cache: QueryCache | None = None,
    ) -> LayerTruncatedToEvents:
        child_results = [
            child_layer.log_truncated_of_simple_events(
                events=events, query=query, cache=cache
            )
            for child_layer in self.child_layers
        ]
        copies = self.copies_for(events=events, query=query, cache=cache)
        edges = self.inner_layer_edges
        # the events tie the factors they split together where a node has them all
        is_tied = (
            edges.values_of_child_nodes(
                child_values=[
                    child_result.copies.split_nodes for child_result in child_results
                ]
            ).astype(bool)
            & ~copies.split_nodes[edges.nodes]
        )
        if not is_tied.any():
            result = self.products_of_copies(
                edges=edges, copies=copies, child_results=child_results, query=query
            )
            return LayerTruncatedToEvents(
                layer=result.layer,
                log_probabilities=result.log_probabilities,
                copies=copies,
            )

        tying_nodes, tied_nodes = np.unique(edges.nodes[is_tied], return_inverse=True)
        tied_edges = edges.select(mask=is_tied)
        tied_edges.nodes = tied_nodes
        mixtures = query.log_probabilities.record(
            result=SumLayer.mixture_of_copies(
                copies=self.products_of_copies(
                    edges=tied_edges,
                    copies=NodeCopies(
                        split_nodes=np.ones(len(tying_nodes), dtype=bool),
                        number_of_events=len(events),
                        node_groups=np.zeros(len(tying_nodes), dtype=np.int64),
                    ),
                    child_results=child_results,
                    query=query,
                ),
                number_of_copies=len(events),
            )
        )
        if is_tied.all() and len(tying_nodes) == self.number_of_nodes:
            return LayerTruncatedToEvents(
                layer=mixtures.layer,
                log_probabilities=mixtures.log_probabilities,
                copies=copies,
            )
        result = self.products_of_copies(
            edges=InnerLayerEdges.concatenate(
                parts=[
                    edges.select(mask=~is_tied),
                    InnerLayerEdges(
                        nodes=tying_nodes,
                        child_layer_indices=np.full(
                            len(tying_nodes), len(child_results)
                        ),
                        child_nodes=np.arange(len(tying_nodes)),
                    ),
                ]
            ),
            copies=copies,
            child_results=[
                *child_results,
                LayerTruncatedToEvents(
                    layer=mixtures.layer,
                    log_probabilities=mixtures.log_probabilities,
                    copies=NodeCopies(
                        split_nodes=np.zeros(len(tying_nodes), dtype=bool),
                        number_of_events=len(events),
                        node_groups=np.zeros(len(tying_nodes), dtype=np.int64),
                    ),
                ),
            ],
            query=query,
        )
        return LayerTruncatedToEvents(
            layer=result.layer,
            log_probabilities=result.log_probabilities,
            copies=copies,
        )

    def products_of_copies(
        self,
        *,
        edges: InnerLayerEdges,
        copies: NodeCopies,
        child_results: list[LayerTruncatedToEvents],
        query: StructuralQuery,
    ) -> LayerWithLogProbabilities:
        """
        :param edges: The edges of product nodes into the layers that were truncated.
        :param copies: The copies of these product nodes.
        :param child_results: The truncated child layers.
        :param query: The query to record the result in.
        :return: The layer that multiplies, for every copy, the copies of its factors
            that hold for the same event, and the log-probabilities of its nodes.
        """
        repeated = edges.between_copies(
            copies=copies,
            copies_of_child_layers=[
                child_result.copies for child_result in child_results
            ],
        )
        layer = self.from_edges(
            child_layers=[child_result.layer for child_result in child_results],
            edges=repeated.edges,
            number_of_nodes=copies.number_of_copies,
            edge_matrix_type=type(self.edges),
        )
        return query.log_probabilities.record(
            result=LayerWithLogProbabilities(
                layer=layer,
                log_probabilities=layer.sum_of_factor_log_probabilities(
                    child_results=child_results
                ),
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

    def required_child_nodes(
        self, *, alive: NodeMask, log_probabilities: LogProbabilitiesOfLayers
    ) -> list[tuple[Layer, NodeMask]]:
        """
        See :meth:`Layer.required_child_nodes`.

        A child node is required if an edge from a live node reaches it.
        """
        edges = self.inner_layer_edges
        kept_edges = alive[edges.nodes]
        result = []
        for child_layer_index, child_layer in enumerate(self.child_layers):
            mask = kept_edges & (edges.child_layer_indices == child_layer_index)
            needed = np.zeros(child_layer.number_of_nodes, dtype=bool)
            needed[edges.child_nodes[mask]] = True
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
        node_remap, number_of_nodes = remap_indices(alive)
        kept_edges = alive[edges.nodes]

        new_child_layers = []
        new_edges = []

        for child_layer_index, child_layer in enumerate(self.child_layers):
            mask = kept_edges & (edges.child_layer_indices == child_layer_index)
            if not mask.any():
                continue

            pruned_child = rebuilt.get(id(child_layer))
            if pruned_child is None:
                # a factor of the product became impossible, so every node that
                # references it is impossible as well
                return None

            child_remap, _ = remap_indices(needed[id(child_layer)])
            new_edges.append(
                InnerLayerEdges(
                    nodes=node_remap[edges.nodes[mask]],
                    child_layer_indices=np.full(
                        mask.sum(), len(new_child_layers), dtype=np.int64
                    ),
                    child_nodes=child_remap[edges.child_nodes[mask]],
                )
            )
            new_child_layers.append(pruned_child)

        if not new_child_layers:
            return None

        return self.from_edges(
            child_layers=new_child_layers,
            edges=InnerLayerEdges.concatenate(parts=new_edges),
            number_of_nodes=number_of_nodes,
            edge_matrix_type=type(self.edges),
        )

    @memoized
    def marginal(
        self, *, kept: VariableMask, cache: QueryCache | None = None
    ) -> Layer | None:
        edges = self.inner_layer_edges
        new_child_layers = []
        new_edges = []

        for child_layer_index, child_layer in enumerate(self.child_layers):
            marginal_child = child_layer.marginal(kept=kept, cache=cache)
            if marginal_child is None:
                continue
            kept_child_nodes = child_layer.nodes_over(kept=kept, cache=cache)
            of_child = edges.child_layer_indices == child_layer_index
            of_child[of_child] = kept_child_nodes[edges.child_nodes[of_child]]
            new_edges.append(
                InnerLayerEdges(
                    nodes=edges.nodes[of_child],
                    child_layer_indices=np.full(
                        of_child.sum(), len(new_child_layers), dtype=np.int64
                    ),
                    child_nodes=(np.cumsum(kept_child_nodes) - 1)[
                        edges.child_nodes[of_child]
                    ],
                )
            )
            new_child_layers.append(marginal_child)

        kept_nodes = self.nodes_over(kept=kept, cache=cache)
        if not new_child_layers or not kept_nodes.any():
            return None
        joined = InnerLayerEdges.concatenate(parts=new_edges)
        return self.from_edges(
            child_layers=new_child_layers,
            edges=InnerLayerEdges(
                nodes=(np.cumsum(kept_nodes) - 1)[joined.nodes],
                child_layer_indices=joined.child_layer_indices,
                child_nodes=joined.child_nodes,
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
        result = self.__class__(child_layers=simplified_children, edges=self.edges)

        if result.is_identity():
            return simplified_children[0]
        return result

    def is_identity(self) -> bool:
        """
        :return: Whether this layer forwards its single child layer unchanged.
        """
        if len(self.child_layers) != 1:
            return False
        if self.edges.number_of_edges != self.number_of_nodes:
            return False
        if self.child_layers[0].number_of_nodes != self.number_of_nodes:
            return False
        edges = self.inner_layer_edges
        # every node multiplies only the node of the child layer with its own index
        return bool(
            np.array_equal(edges.child_nodes, edges.nodes)
            and len(np.unique(edges.nodes)) == self.number_of_nodes
        )
