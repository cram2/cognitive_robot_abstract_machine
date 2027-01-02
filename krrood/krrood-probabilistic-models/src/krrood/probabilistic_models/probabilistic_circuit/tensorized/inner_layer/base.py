"""
The layers of a layered probabilistic circuit and their shared behaviour.
"""

from __future__ import annotations

import dataclasses
import functools
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from krrood.patterns.dataclass_deep_copy import DataclassDeepcopyMixin
from krrood.patterns.interface import Interface
from krrood.random_events.product_algebra import Event, SimpleEvent
from sortedcontainers import SortedSet
from typing_extensions import Any, Iterator, Self

from krrood.probabilistic_models.exceptions import ShapeMismatchError
from krrood.probabilistic_models.probabilistic_model import (
    PartialPointType,
    ProbabilisticModel,
)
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
    NodeVariableMask,
    NodeVariableValues,
    SampleArray,
    SampleNodeValues,
    VariableIndices,
    VariableMask,
    VariableValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.forward_sample_assignment import (
    ForwardSampleAssignment,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    EdgeMatrix,
    ReadChildNodes,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.inner_layer_edge import (
    InnerLayerEdge,
    InnerLayerEdges,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layer_with_depth import (
    LayerWithDepth,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.moment_query import (
    MomentQuery,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.node_component_supports import (
    NodeComponentSupports,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.stacked_copies import (
    StackedLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
    memoized,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structural_query import (
    LayerTruncatedToEvents,
    LayerWithLogProbabilities,
    LogProbabilitiesOfLayers,
    NodeCopies,
    StructuralQuery,
)


class Layer(DataclassDeepcopyMixin, Interface):
    """
    Abstract base class for the layers of a layered probabilistic circuit.

    A layer groups nodes that have the same scope and stores their parameters in arrays,
    so that every query is evaluated for all nodes of the layer at once. Variables are
    referred to by their index in the variables of the circuit.
    """

    # %% structure

    child_layers: list[Layer]
    """
    The layers that the nodes of this layer point to.
    """

    @property
    @abstractmethod
    def variables(self) -> VariableIndices:
        """
        :return: The sorted indices of the variables in the scope of this layer.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def number_of_nodes(self) -> int:
        """
        :return: The number of nodes in this layer.
        """
        raise NotImplementedError

    @property
    def number_of_parameters(self) -> int:
        """
        :return: The number of parameters of the circuit rooted at this layer.
        """
        return sum(layer.number_of_own_parameters for layer in self.all_layers())

    @property
    @abstractmethod
    def number_of_own_parameters(self) -> int:
        """
        :return: The number of parameters stored in this layer alone.
        """
        raise NotImplementedError

    @property
    def trains_without_host_copies(self) -> bool:
        """
        :return: Whether a training step through this layer copies nothing from the
            host to the device of its parameters, as recording the step as a CUDA graph
            requires.
        """
        return False

    def validate(self):
        """
        Check that the parameter arrays of this layer and all its descendants have
        consistent shapes.

        :raises ShapeMismatchError: If a shape is inconsistent.
        """
        for layer in self.all_layers():
            layer.validate_own()

    @abstractmethod
    def validate_own(self):
        """
        Check the shapes of the parameters stored in this layer alone.

        :raises ShapeMismatchError: If a shape is inconsistent.
        """
        raise NotImplementedError

    def all_layers(self) -> list[Layer]:
        """
        :return: Every layer of the circuit rooted here, each exactly once, and every
            layer after all of its parents.
        """
        postorder: list[Layer] = []
        self._append_in_postorder(result=postorder, visited=set())
        return postorder[::-1]

    def _append_in_postorder(self, *, result: list[Layer], visited: set) -> None:
        """
        Append the layers of the circuit rooted here to ``result``, every layer after
        all of its descendants and each exactly once.

        Reversed, this order has every layer after all of its parents, which a breadth-
        first or a pre-order traversal does not guarantee for a layer that several
        parents share.

        :param result: The list to append to.
        :param visited: The ids of the layers already visited.
        """
        if id(self) in visited:
            return
        visited.add(id(self))
        for child_layer in self.child_layers:
            child_layer._append_in_postorder(result=result, visited=visited)
        result.append(self)

    def all_layers_with_depth(self, *, depth: int = 0) -> list[LayerWithDepth]:
        """
        :param depth: The depth to report for this layer.
        :return: Every layer of the circuit rooted here with its depth. Layers that are
            reachable along several paths appear once per path.
        """
        result = [LayerWithDepth(depth=depth, layer=self)]
        for child_layer in self.child_layers:
            result.extend(child_layer.all_layers_with_depth(depth=depth + 1))
        return result

    # %% parameters

    @property
    def parameters(self) -> list[BackendArray]:
        """
        :return: The parameter arrays stored in this layer alone, none for a layer
            without parameters.
        """
        return []

    def copy_with_parameters(self, *, parameters: list[BackendArray]) -> Self:
        """
        :param parameters: Arrays in the order and with the shapes of
            :attr:`parameters`.
        :return: This layer, since a layer without parameters has nothing to replace.
        """
        return self

    def projected_parameters(
        self, *, parameters: list[BackendArray]
    ) -> list[BackendArray]:
        """
        :param parameters: Arrays in the order and with the shapes of
            :attr:`parameters`, for instance after a step of gradient descent.
        :return: The closest arrays that are valid parameters of this layer, the
            arrays themselves for a layer whose parameters are not constrained.
        """
        return parameters

    @abstractmethod
    def copy_with_child_layers(self, *, child_layers: list[Layer]) -> Self:
        """
        :param child_layers: Layers in the place of :attr:`child_layers`, with the same
            nodes.
        :return: A copy of this layer that points to these child layers.
        """
        raise NotImplementedError

    @property
    def circuit_parameters(self) -> list[BackendArray]:
        """
        :return: The parameter arrays of every layer of the circuit rooted here, the
            layers in the order of :meth:`all_layers`.
        """
        return [
            parameter for layer in self.all_layers() for parameter in layer.parameters
        ]

    def parameters_by_layer(
        self, *, parameters: list[BackendArray]
    ) -> list[list[BackendArray]]:
        """
        :param parameters: Arrays in the order and with the shapes of
            :attr:`circuit_parameters`.
        :return: The arrays of every layer, the layers in the order of
            :meth:`all_layers`.
        """
        result = []
        position = 0
        for layer in self.all_layers():
            number_of_arrays = len(layer.parameters)
            result.append(parameters[position : position + number_of_arrays])
            position += number_of_arrays
        return result

    def projected_circuit_parameters(
        self, *, parameters: list[BackendArray]
    ) -> list[BackendArray]:
        """
        :param parameters: Arrays in the order and with the shapes of
            :attr:`circuit_parameters`.
        :return: The arrays with those of every layer replaced by its
            :meth:`projected_parameters`.
        """
        return [
            projected
            for layer, own in zip(
                self.all_layers(), self.parameters_by_layer(parameters=parameters)
            )
            for projected in layer.projected_parameters(parameters=own)
        ]

    def copy_with_circuit_parameters(self, *, parameters: list[BackendArray]) -> Layer:
        """
        Copy the circuit rooted here with other parameter arrays, keeping every layer
        that several parents share shared. It runs under :func:`jax.jit`.

        :param parameters: Arrays in the order and with the shapes of
            :attr:`circuit_parameters`.
        :return: The root of the copy.
        """
        order = self.all_layers()
        parameters_of_layer = {
            id(layer): own
            for layer, own in zip(
                order, self.parameters_by_layer(parameters=parameters)
            )
        }
        copies: dict[int, Layer] = {}
        for layer in reversed(order):
            copy_of_layer = layer.copy_with_child_layers(
                child_layers=[
                    copies[id(child_layer)] for child_layer in layer.child_layers
                ]
            )
            copies[id(layer)] = copy_of_layer.copy_with_parameters(
                parameters=parameters_of_layer[id(layer)]
            )
        return copies[id(self)]

    # %% queries

    def log_likelihood_of_read_nodes(
        self, *, read_nodes: ReadChildNodes, events: SampleArray, cache: QueryCache
    ) -> SampleNodeValues:
        """
        :param read_nodes: The nodes of this layer a parent layer reads.
        :param events: The events, as :meth:`log_likelihood_of_nodes` takes them.
        :param cache: The results of the pass.
        :return: :meth:`log_likelihood_of_nodes` of only the read nodes.
        """
        return read_nodes.values_of_read_nodes(
            values=self.log_likelihood_of_nodes(events=events, cache=cache)
        )

    def log_likelihood_of_products(
        self, *, products: EdgeMatrix, events: SampleArray, cache: QueryCache
    ) -> SampleNodeValues | None:
        """
        :param products: The edges from products into their factors, the nodes of this
            layer, which are the columns.
        :param events: The events, as :meth:`log_likelihood_of_nodes` takes them.
        :param cache: The results of the pass.
        :return: The log-likelihood of every product, ``None`` if this layer computes
            it only from :meth:`log_likelihood_of_nodes`.
        """
        return None

    def log_likelihood_of_mixtures(
        self,
        *,
        mixtures: EdgeMatrix,
        log_weights: BackendArray,
        events: SampleArray,
        cache: QueryCache,
    ) -> SampleNodeValues | None:
        """
        :param mixtures: The edges from mixtures into their components, the nodes of
            this layer, which are the columns.
        :param log_weights: The logarithm of the weight of every edge of ``mixtures``.
        :param events: The events, as :meth:`log_likelihood_of_nodes` takes them.
        :param cache: The results of the pass.
        :return: The log-likelihood of every mixture, ``None`` if this layer computes
            it only from :meth:`log_likelihood_of_nodes`.
        """
        return None

    @property
    def log_normalization_constants(self) -> NodeValues:
        """
        :return: Zero for every node, shape (#nodes,), since a layer without weights
            has nothing to normalize. A layer that mixes answers what each node's
            weights sum to.
        """
        return np.zeros(self.number_of_nodes)

    def nodes_with_components(self) -> NodeMask:
        """
        :return: One flag per node of this layer, all unset, since a layer that does
            not mix has no node that mixes. A layer that mixes sets the flag of every
            node that does.
        """
        return np.zeros(self.number_of_nodes, dtype=bool)

    def component_supports(
        self, *, variables: SortedSet, cache: QueryCache | None = None
    ) -> list[NodeComponentSupports]:
        """
        :param variables: The variables of the circuit.
        :param cache: The shared cache of the current pass.
        :return: No components for any node of this layer, since a layer that does not
            mix has none to describe. A layer that mixes answers what every component of
            every node models.
        """
        return [
            NodeComponentSupports(node=node, supports=[])
            for node in range(self.number_of_nodes)
        ]

    @abstractmethod
    def log_likelihood_of_nodes(
        self, *, events: SampleArray, cache: QueryCache | None = None
    ) -> SampleNodeValues:
        """
        Calculate the log-likelihood of every node of this layer.

        :param events: The events with shape (#events, #variables of the circuit).
        :param cache: The shared cache of the current query.
        :return: The log-likelihoods with shape (#events, #nodes).
        """
        raise NotImplementedError

    @abstractmethod
    def cumulative_distribution_of_nodes(
        self, *, events: SampleArray, cache: QueryCache | None = None
    ) -> SampleNodeValues:
        """
        Calculate the cumulative distribution function of every node of this layer.

        :param events: The events with shape (#events, #variables of the circuit).
        :param cache: The shared cache of the current query.
        :return: The values with shape (#events, #nodes).
        """
        raise NotImplementedError

    @abstractmethod
    def probability_of_simple_event_of_nodes(
        self,
        *,
        event: SimpleEvent,
        variables: SortedSet,
        cache: QueryCache | None = None,
    ) -> NodeValues:
        """
        Calculate the probability of a simple event for every node of this layer.

        :param event: The simple event.
        :param variables: The variables of the circuit.
        :param cache: The shared cache of the current query.
        :return: The probabilities with shape (#nodes,).
        """
        raise NotImplementedError

    @abstractmethod
    def support_of_nodes(
        self, *, variables: SortedSet, cache: QueryCache | None = None
    ) -> list[Event]:
        """
        Calculate the support of every node of this layer.

        :param variables: The variables of the circuit.
        :param cache: The shared cache of the current query.
        :return: One event per node.
        """
        raise NotImplementedError

    @abstractmethod
    def log_mode_of_nodes(
        self, *, variables: SortedSet, cache: QueryCache | None = None
    ) -> tuple[list[Event], NodeValues]:
        """
        Calculate the mode of every node of this layer.

        :param variables: The variables of the circuit.
        :param cache: The shared cache of the current query.
        :return: One event per node and the log-likelihoods of the modes.
        """
        raise NotImplementedError

    @abstractmethod
    def moment_of_nodes(
        self,
        *,
        query: MomentQuery,
        variables: SortedSet,
        cache: QueryCache | None = None,
    ) -> NodeVariableValues:
        """
        Calculate the moment of every node of this layer.

        :param query: The order and center of the moment.
        :param variables: The variables of the circuit.
        :param cache: The shared cache of the current query.
        :return: The moments with shape (#nodes, #variables of the circuit).
        """
        raise NotImplementedError

    @abstractmethod
    def sample_forward(
        self,
        *,
        assignment: ForwardSampleAssignment,
        samples: SampleArray,
        variables: SortedSet,
    ):
        """
        Route the sample rows that the parents of this layer assigned to its nodes.

        :param assignment: The rows assigned to every node of every layer so far.
        :param samples: The array the input layers write their samples into.
        :param variables: The variables of the circuit.
        """
        raise NotImplementedError

    def is_decomposable_of_nodes(self) -> NodeMask:
        """
        Only a product node can violate decomposability, so every other layer reports
        all of its nodes as decomposable.

        :return: Whether every node of this layer is decomposable, shape (#nodes,).
        """
        return np.ones(self.number_of_nodes, dtype=bool)

    def is_decomposable(self) -> bool:
        """
        :return: Whether every node of the circuit rooted here is decomposable.
        """
        return all(
            layer.is_decomposable_of_nodes().all() for layer in self.all_layers()
        )

    def is_deterministic_of_nodes(
        self, *, variables: SortedSet, cache: QueryCache
    ) -> NodeMask:
        """
        Only a sum node can violate determinism, so every other layer reports all of its
        nodes as deterministic.

        :param variables: The variables of the circuit.
        :param cache: The shared cache of the supports computed so far.
        :return: Whether every node of this layer is deterministic, shape (#nodes,).
        """
        return np.ones(self.number_of_nodes, dtype=bool)

    def is_deterministic(self, *, variables: SortedSet) -> bool:
        """
        :param variables: The variables of the circuit.
        :return: Whether every node of the circuit rooted here is deterministic.
        """
        cache = QueryCache()
        return all(
            layer.is_deterministic_of_nodes(variables=variables, cache=cache).all()
            for layer in self.all_layers()
        )

    # %% structural

    @abstractmethod
    def log_truncated_of_simple_event(
        self,
        *,
        event: SimpleEvent,
        query: StructuralQuery,
        cache: QueryCache | None = None,
    ) -> LayerWithLogProbabilities:
        """
        Truncate every node of this layer to a simple event.

        The returned layer has exactly as many nodes, in the same order, as this layer,
        so that the edges of the parents stay valid. Nodes that became impossible are
        reported with a log-probability of ``-inf`` and are removed by the following
        :meth:`prune` pass.

        :param event: The simple event to truncate to.
        :param query: The arguments of the truncation, which records the log-
            probabilities of the new layers.
        :param cache: The shared cache of the current query.
        :return: The truncated layer and the log-probabilities of its nodes.
        """
        raise NotImplementedError

    def can_truncate_in_one_batch(
        self, *, events: list[SimpleEvent], query: StructuralQuery
    ) -> bool:
        """
        Only an input layer can change its type when it is truncated, so every other
        layer can be truncated in one batch.

        :param events: The simple events to truncate to.
        :param query: The arguments of the truncation.
        :return: Whether :meth:`log_truncated_of_simple_events` can truncate this layer
            to all the events at once.
        """
        return True

    @abstractmethod
    def log_truncated_of_simple_events(
        self,
        *,
        events: DisjointSimpleEvents,
        query: StructuralQuery,
        cache: QueryCache | None = None,
    ) -> LayerTruncatedToEvents:
        """
        Truncate this layer to several simple events at once.

        A node over some but not all of the variables the events differ in has one copy
        per event in the result, every other node a single one, truncated to the union
        of the events. The number of layers grows by at most two per product layer.

        :param events: The simple events to truncate to, for which
            :meth:`can_truncate_in_one_batch` has to hold for every layer below.
        :param query: The arguments of the truncation, which records the log-
            probabilities of the new layers.
        :param cache: The shared cache of the current query.
        :return: The truncated layer, the log-probabilities of its nodes, and where the
            copies of every node of this layer are in it.
        """
        raise NotImplementedError

    def node_copies(
        self,
        *,
        events: DisjointSimpleEvents,
        query: StructuralQuery,
        cache: QueryCache | None = None,
    ) -> NodeCopies:
        """
        :param events: The simple events to truncate to.
        :param query: The arguments of the truncation.
        :param cache: The shared cache of the current query.
        :return: The copies the nodes of this layer need for the events.
        """
        return NodeCopies.from_scopes(
            scopes=self.node_scopes(width=len(query.variables), cache=cache),
            events=events,
            variables=query.variables,
            node_groups=self.node_groups_of_copies,
        )

    @property
    def node_groups_of_copies(self) -> NodeIndices:
        """
        :return: For every node the group, ascending, whose nodes keep their copies
            together in a truncation to several events.
        """
        return np.zeros(self.number_of_nodes, dtype=np.int64)

    @abstractmethod
    def log_conditional_of_point(
        self,
        *,
        point: PartialPointType,
        query: StructuralQuery,
        cache: QueryCache | None = None,
    ) -> LayerWithLogProbabilities:
        """
        Condition every node of this layer on a partial point.

        See :meth:`log_truncated_of_simple_event` for the contract of the result.

        :param point: The partial point.
        :param query: The arguments of the conditioning, which records the log-
            probabilities of the new layers.
        :param cache: The shared cache of the current query.
        :return: The conditioned layer and the log-probabilities of its nodes.
        """
        raise NotImplementedError

    def required_child_nodes(
        self, *, alive: NodeMask, log_probabilities: LogProbabilitiesOfLayers
    ) -> list[tuple[Layer, NodeMask]]:
        """
        Determine which nodes of the direct children a set of live nodes still needs.

        :param alive: The live nodes of this layer.
        :param log_probabilities: The log-probabilities of the structural query.
        :return: One ``(child layer, mask)`` pair per child layer.
        """
        return []

    @abstractmethod
    def rebuild(
        self,
        *,
        needed: dict[int, NodeMask],
        rebuilt: dict[int, Layer | None],
    ) -> Layer | None:
        """
        Create the pruned version of this layer.

        :param needed: The live node mask of every layer, keyed by layer id.
        :param rebuilt: The already pruned child layers, keyed by the id of the original
            layer. A value of ``None`` marks a layer that lost all of its nodes.
        :return: The pruned layer, or ``None`` if no node survives.
        """
        raise NotImplementedError

    def prune(self, *, log_probabilities: LogProbabilitiesOfLayers) -> Layer | None:
        """
        Remove every impossible and every unreachable node of the circuit rooted here.

        The pass first propagates liveness downwards, parents before children, so that a
        layer shared by several parents is pruned once against the union of what its
        parents need, and then rebuilds the layers bottom-up.

        :param log_probabilities: The log-probabilities of the structural query that
            created this circuit.
        :return: The pruned circuit, or ``None`` if the root became impossible.
        """
        order = self.all_layers()

        needed: dict[int, NodeMask] = {
            id(self): np.ones(self.number_of_nodes, dtype=bool)
        }
        for layer in order:
            alive = needed.get(
                id(layer), np.zeros(layer.number_of_nodes, dtype=bool)
            ) & log_probabilities.alive_nodes_of(layer=layer)
            needed[id(layer)] = alive
            for child_layer, mask in layer.required_child_nodes(
                alive=alive, log_probabilities=log_probabilities
            ):
                if id(child_layer) in needed:
                    needed[id(child_layer)] = needed[id(child_layer)] | mask
                else:
                    needed[id(child_layer)] = mask

        rebuilt: dict[int, Layer | None] = {}
        for layer in reversed(order):
            rebuilt[id(layer)] = layer.rebuild(needed=needed, rebuilt=rebuilt)

        return rebuilt[id(self)]

    @abstractmethod
    def node_scopes(
        self, *, width: int, cache: QueryCache | None = None
    ) -> NodeVariableMask:
        """
        :param width: The number of variables of the circuit.
        :param cache: The shared cache of the current pass.
        :return: Whether every node of this layer has every variable in its scope.
        """
        raise NotImplementedError

    def nodes_over(
        self, *, kept: VariableMask, cache: QueryCache | None = None
    ) -> NodeMask:
        """
        :param kept: The variables of the circuit to keep.
        :param cache: The shared cache of the current pass.
        :return: Whether the scope of every node of this layer meets the kept variables,
            which are the nodes :meth:`marginal` keeps.
        """
        return self.node_scopes(width=len(kept), cache=cache)[:, kept].any(axis=1)

    @abstractmethod
    def marginal(
        self, *, kept: VariableMask, cache: QueryCache | None = None
    ) -> Layer | None:
        """
        Restrict this layer to a subset of the variables.

        A node over none of the kept variables marginalizes to one: it is removed, and
        the edges of the parents to it are dropped.

        :param kept: The variables of the circuit to keep.
        :param cache: The shared cache of the current pass.
        :return: The marginal of the nodes of :meth:`nodes_over`, in their order, or
            ``None`` if no node is over a kept variable.
        """
        raise NotImplementedError

    @abstractmethod
    def remap_variables(
        self, *, remap: VariableIndices, cache: QueryCache | None = None
    ) -> None:
        """
        Rewrite the variable indices of this layer in-place.

        :param remap: An array that maps the old variable index to the new one.
        :param cache: The shared cache of the current pass.
        """
        raise NotImplementedError

    def simplify(self, *, cache: QueryCache | None = None) -> Layer:
        """
        Remove layers that have no effect on the represented distribution.

        This collapses the identity sum and product layers that the structural queries
        introduce. Nested layers of the same type are left alone: merging them would
        have to fuse the parameter blocks of layers with different numbers of nodes.

        :param cache: The shared cache of the current pass.
        :return: The simplified layer.
        """
        return self

    def normalize(self):
        """
        Normalize the weights of every sum layer of the circuit rooted here in-place.
        """
        for layer in self.all_layers():
            layer.normalize_own()

    def normalize_own(self):
        """
        Normalize the parameters stored in this layer alone in-place.
        """

    def apply_translation(self, *, translation: VariableValues) -> None:
        """
        Translate the circuit rooted here in-place.

        :param translation: The translation per variable of the circuit.
        """
        for layer in self.all_layers():
            layer.apply_translation_own(translation=translation)

    def apply_translation_own(self, *, translation: VariableValues) -> None:
        """
        Translate the parameters of this layer alone in-place.
        """

    def apply_scaling(self, *, scaling: VariableValues) -> None:
        """
        Scale the circuit rooted here in-place.

        :param scaling: The scaling per variable of the circuit.
        """
        for layer in self.all_layers():
            layer.apply_scaling_own(scaling=scaling)

    def apply_scaling_own(self, *, scaling: VariableValues) -> None:
        """
        Scale the parameters of this layer alone in-place.
        """

    # %% structure

    @abstractmethod
    def nodes_with_child_in(self, *, nodes_of_layers: dict[int, NodeMask]) -> NodeMask:
        """
        :param nodes_of_layers: Nodes of the layers below this layer, by the id of the
            layer. Every child layer must be a key.
        :return: The nodes of this layer that have one of these nodes as a child.
        """
        raise NotImplementedError

    def products_over(self, *, variables: VariableIndices) -> NodeMask:
        """
        :param variables: Indices of variables.
        :return: The product nodes of this layer that model all of the variables.
        """
        return np.zeros(self.number_of_nodes, dtype=bool)

    def mixture_components(self) -> list[tuple[Layer, int]]:
        """
        :return: The child layer and node of every component this layer mixes, if it
            is a single sum node, otherwise nothing.
        """
        return []

    def reset_variables(self):
        """
        Drop the cached scope of this layer so that it is recomputed on the next access.

        A layer that caches no scope has nothing to drop.
        """

    @classmethod
    @abstractmethod
    def stacked(
        cls, *, copies: list[Self], stacked_child_layers: list[StackedLayer]
    ) -> StackedLayer:
        """
        Join the copies of this layer from aligned copies of a layer graph into one
        layer.

        :param copies: The copies of this layer, one per copy of the graph.
        :param stacked_child_layers: The stacked copies of every child layer.
        :return: The copies as one layer.
        """
        raise NotImplementedError

    def __repr__(self):
        return f"{self.__class__.__name__}({self.number_of_nodes})"


@dataclass(eq=False, repr=False, kw_only=True)
class InnerLayer(Layer, ABC):
    """
    Abstract base class for the layers that have child layers.
    """

    child_layers: list[Layer]
    """
    The child layers of this layer.

    The list is not copied.
    """

    edges: EdgeMatrix
    """
    The edges from the nodes of this layer to the nodes of its child layers.

    The columns are the nodes of the child layers in order: the node ``j`` of the
    ``i``-th child layer is the column ``column_offsets[i] + j``.
    """

    _variables_cache: VariableIndices | None = field(
        default=None, init=False, repr=False
    )
    """
    Cached indices of the variables in the scope of this layer.
    """

    @property
    def number_of_nodes(self) -> int:
        return self.edges.shape.number_of_rows

    def validate_own(self):
        expected_shape = MatrixShape2D(
            number_of_rows=self.number_of_nodes,
            number_of_columns=self.column_offsets[-1],
        )
        if self.edges.shape != expected_shape:
            raise ShapeMismatchError(
                received_shape=expected_shape, expected_shape=self.edges.shape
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

    def reset_variables(self):
        self._variables_cache = None

    @abstractmethod
    def _structural_pass(
        self,
        *,
        child_results: list[LayerWithLogProbabilities],
        query: StructuralQuery,
    ) -> LayerWithLogProbabilities:
        """
        Combine the results of a structural query on the child layers.

        :param child_results: The new child layers and the log-probabilities of their
            nodes.
        :param query: The query to record the result in.
        :return: The new layer and the log-probabilities of its nodes.
        """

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

    def copy_with_child_layers(self, *, child_layers: list[Layer]) -> Self:
        return dataclasses.replace(self, child_layers=child_layers)

    @property
    def column_offsets(self) -> npt.NDArray[np.int64]:
        """
        :return: The first column of every child layer, followed by the number of
            columns, where the columns are the nodes of all child layers in order.
        """
        return np.concatenate(
            [
                [0],
                np.cumsum(
                    [child_layer.number_of_nodes for child_layer in self.child_layers]
                ),
            ]
        ).astype(np.int64)

    @memoized
    def remap_variables(
        self, *, remap: VariableIndices, cache: QueryCache | None = None
    ) -> None:
        for child_layer in self.child_layers:
            child_layer.remap_variables(remap=remap, cache=cache)
        self.reset_variables()

    def scopes_of_edges(
        self, *, width: int, cache: QueryCache | None = None
    ) -> NodeVariableMask:
        """
        :param width: The number of variables of the circuit.
        :param cache: The shared cache of the current pass.
        :return: The scope of the child node of every edge, shape (#edges, width), the
            edges in the order of :attr:`inner_layer_edges`.
        """
        edges = self.inner_layer_edges
        child_scopes = np.concatenate(
            [
                child_layer.node_scopes(width=width, cache=cache)
                for child_layer in self.child_layers
            ],
            axis=0,
        )
        return child_scopes[
            self.column_offsets[edges.child_layer_indices] + edges.child_nodes
        ]

    @memoized
    def node_scopes(
        self, *, width: int, cache: QueryCache | None = None
    ) -> NodeVariableMask:
        result = np.zeros((self.number_of_nodes, width), dtype=bool)
        np.logical_or.at(
            result,
            self.inner_layer_edges.nodes,
            self.scopes_of_edges(width=width, cache=cache),
        )
        return result

    @classmethod
    def stacked(
        cls, *, copies: list[Self], stacked_child_layers: list[StackedLayer]
    ) -> StackedLayer:
        return StackedLayer.from_inner_layer_copies(
            copies=copies, stacked_child_layers=stacked_child_layers
        )

    def has_equal_edges(self, *, other: Self) -> bool:
        """
        :param other: A layer of the same type and shape.
        :return: Whether both layers have the same edges, with the same weights.
        """
        own, others = self.inner_layer_edges, other.inner_layer_edges
        return (
            np.array_equal(own.nodes, others.nodes)
            and np.array_equal(own.child_layer_indices, others.child_layer_indices)
            and np.array_equal(own.child_nodes, others.child_nodes)
        )

    def store_edges_as(self, *, edge_matrix_type: type[EdgeMatrix]) -> None:
        """
        Store the edges of this layer in a matrix of the given type, in place.

        :param edge_matrix_type: The type of edge matrix, for instance
            :class:`~krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix.DenseEdgeMatrix`
            for a layer whose nodes are connected to most child nodes.
        """
        self.edges = edge_matrix_type.from_edge_positions(
            rows=self.edges.rows, columns=self.edges.columns, shape=self.edges.shape
        )
        self.__dict__.pop(InnerLayer.inner_layer_edges.attrname, None)

    @abstractmethod
    def join_copies(
        self, *, child_layers: list[Layer], edges: InnerLayerEdges, copies: list[Self]
    ) -> Self:
        """
        :param child_layers: The child layers of the new layer.
        :param edges: The edges of the new layer, those of every copy as one block in
            the order of ``copies``.
        :param copies: The layers whose edges are joined, this one among them, which
            give the weights of the edges.
        :return: A layer of this type with these edges and one block of nodes per copy.
        """
        raise NotImplementedError

    @functools.cached_property
    def inner_layer_edges(self) -> InnerLayerEdges:
        """
        :return: Every edge from a node of this layer to a node of one of its child
            layers, in the order of :attr:`edges`.
        """
        offsets = self.column_offsets
        columns = self.edges.columns
        child_layer_indices = np.searchsorted(offsets, columns, side="right") - 1
        return InnerLayerEdges(
            nodes=self.edges.rows,
            child_layer_indices=child_layer_indices,
            child_nodes=columns - offsets[child_layer_indices],
        )

    def iterate_edges(self) -> Iterator[InnerLayerEdge]:
        """
        :return: Yields every edge of :attr:`inner_layer_edges` one by one.
        """
        return iter(self.inner_layer_edges)

    def nodes_with_child_in(self, *, nodes_of_layers: dict[int, NodeMask]) -> NodeMask:
        edges = self.inner_layer_edges
        child_in = np.zeros(len(edges.nodes), dtype=bool)
        for child_layer_index, child_layer in enumerate(self.child_layers):
            into_child_layer = edges.child_layer_indices == child_layer_index
            child_in[into_child_layer] = nodes_of_layers[id(child_layer)][
                edges.child_nodes[into_child_layer]
            ]
        result = np.zeros(self.number_of_nodes, dtype=bool)
        result[edges.nodes[child_in]] = True
        return result


@dataclass(eq=False, repr=False, kw_only=True)
class LeafLayer(Layer, ABC):
    """
    Abstract base class for the layers without child layers, which hold the input
    distributions of a layered circuit.
    """

    @property
    def child_layers(self) -> list[Layer]:
        """
        :return: An empty list. A leaf layer has no child layers.
        """
        return []

    def copy_with_child_layers(self, *, child_layers: list[Layer]) -> Self:
        return self

    @classmethod
    def stacked(
        cls, *, copies: list[Self], stacked_child_layers: list[StackedLayer]
    ) -> StackedLayer:
        return StackedLayer.from_leaf_layer_copies(copies=copies)

    def nodes_with_child_in(self, *, nodes_of_layers: dict[int, NodeMask]) -> NodeMask:
        return np.zeros(self.number_of_nodes, dtype=bool)

    @abstractmethod
    def node_distributions(self, *, variables: SortedSet) -> list[ProbabilisticModel]:
        """
        :param variables: The variables of the circuit.
        :return: The distribution of every node.
        """

    @abstractmethod
    def select_nodes(self, *, mask: NodeMask) -> Self:
        """
        :param mask: The nodes to keep.
        :return: A layer of only those nodes, in the same order.
        """

    @memoized
    def support_of_nodes(
        self, *, variables: SortedSet, cache: QueryCache | None = None
    ) -> list[Event]:
        return [
            distribution.support
            for distribution in self.node_distributions(variables=variables)
        ]

    @memoized
    def log_mode_of_nodes(
        self, *, variables: SortedSet, cache: QueryCache | None = None
    ) -> tuple[list[Event], NodeValues]:
        modes = [
            distribution.log_mode()
            for distribution in self.node_distributions(variables=variables)
        ]
        return [mode.event for mode in modes], np.array(
            [mode.log_likelihood for mode in modes], dtype=float
        )

    def rebuild(
        self,
        *,
        needed: dict[int, NodeMask],
        rebuilt: dict[int, Layer | None],
    ) -> Layer | None:
        alive = needed[id(self)]
        if not alive.any():
            return None
        return self.select_nodes(mask=alive)

    @classmethod
    @abstractmethod
    def concatenate(cls, *, layers: list[Self]) -> Self:
        """
        Join layers of this type over the same variables into one layer, the nodes of
        ``layers[k]`` as one contiguous block.

        Only layers that were truncated from the same layer are concatenated, which is
        why the parameters that all nodes share may be taken from the first one.

        :param layers: The layers to join.
        :return: The joined layer.
        """
        raise NotImplementedError

    @abstractmethod
    def has_equal_parameters(self, *, other: Self) -> bool:
        """
        :param other: A layer that :meth:`concatenate` may join with this one.
        :return: Whether every node of both layers has the same parameters.
        """
        raise NotImplementedError
