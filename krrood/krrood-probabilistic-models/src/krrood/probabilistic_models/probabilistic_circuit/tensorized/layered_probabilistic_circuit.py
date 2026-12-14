"""
Probabilistic circuits whose nodes are grouped into layers that store their parameters
as arrays of any Array API backend, and the queries they answer.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from types import ModuleType

import contextlib
import copy
from dataclasses import dataclass

import numpy as np
from array_api_compat import array_namespace, is_numpy_array
from krrood.random_events.product_algebra import Event, SimpleEvent, VariableMap
from krrood.random_events.variable import Symbolic, Variable
from sortedcontainers import SortedSet
from typing_extensions import TYPE_CHECKING, Any, Iterable, Self

from krrood.patterns.dataclass_deep_copy import DataclassDeepcopyMixin
from krrood.probabilistic_models.distributions.distributions import (
    IntegerDistribution,
    SymbolicDistribution,
    UnivariateDistribution,
)
from krrood.probabilistic_models.distributions.helper import make_dirac
from krrood.probabilistic_models.exceptions import IntractableError
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
    DenseEdgeValues,
    NodeMask,
    SampleArray,
    SampleValues,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.gradient_descent import (
    AverageNegativeLogLikelihood,
    Loss,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_storage import (
    ArrayStorage,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.has_parameter_arrays import (
    HasParameterArrays,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.forward_sample_assignment import (
    ForwardSampleAssignment,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.folding import (
    LayerFolding,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    InnerLayer,
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.inner_layer_edge import (
    InnerLayerEdges,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.base import (
    UnivariateInputLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.multivariate_gaussian.base import (
    AbstractMultivariateGaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.dirac_delta_layer import (
    DiracDeltaLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.discrete_layer import (
    DiscreteLayer,
    IntegerLayer,
    SymbolicLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table import (
    ProbabilityTable,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_products import (
    LayeredProducts,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.moment_query import (
    MomentQuery,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    EdgeMatrix,
    SparseEntries,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structural_query import (
    LayerWithLogProbabilities,
    StructuralQuery,
)
from krrood.probabilistic_models.query_results import (
    LogConditioning,
    LogMode,
    LogTruncation,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.symbolic_encoding import (
    SymbolicEncoding,
)
from krrood.probabilistic_models.probabilistic_circuit.groundable_circuit import (
    GroundableCircuit,
    ProductsOfCopies,
)
from krrood.probabilistic_models.probabilistic_circuit.probabilistic_circuit_representation import (
    MixtureOverVariable,
    ProbabilisticCircuitRepresentation,
    UnnormalizedMixture,
)
from krrood.probabilistic_models.probabilistic_model import (
    EventsOverVariables,
    CenterType,
    MomentType,
    OrderType,
    PartialPointType,
)
from krrood.probabilistic_models.utils import logsumexp

if TYPE_CHECKING:
    import optax


@dataclass(kw_only=True)
class LayerNode:
    """
    One node of a layer.
    """

    layer: Layer
    """
    The layer.
    """

    node: int
    """
    The index of the node in the layer.
    """

    def rooted_circuit(
        self, *, variables: SortedSet[Variable]
    ) -> LayeredProbabilisticCircuit:
        """
        :param variables: The variables the layers refer to.
        :return: The circuit rooted at the node, sharing its layers.
        """
        root = SumLayer.from_edges(
            child_layers=[self.layer],
            edges=InnerLayerEdges(
                nodes=np.zeros(1, dtype=np.int64),
                child_layer_indices=np.zeros(1, dtype=np.int64),
                child_nodes=np.array([self.node], dtype=np.int64),
            ),
            log_weights=np.zeros(1),
            number_of_nodes=1,
        )
        return LayeredProbabilisticCircuit(variables=SortedSet(variables), root=root)


@dataclass(eq=False, kw_only=True)
class LayeredProbabilisticCircuit(GroundableCircuit[LayerNode], DataclassDeepcopyMixin):
    """
    A probabilistic circuit whose units are grouped into layers of numpy arrays.

    The circuit is a rooted directed acyclic graph of :class:`Layer` objects. Every
    layer holds the parameters of all of its nodes in contiguous arrays, so that a query
    is evaluated for all nodes of a layer at once instead of node by node.

    The root layer has exactly one node, which is the output of the circuit.
    """

    variables: SortedSet[Variable]
    """
    The variables of the circuit.

    The layers refer to them by their index here.
    """

    root: Layer
    """
    The root layer of the circuit.
    """

    @property
    def variable_to_index_map(self) -> dict[Variable, int]:
        """
        :return: A map from every variable of the circuit to its column index.
        """
        return {variable: index for index, variable in enumerate(self.variables)}

    @property
    def number_of_nodes(self) -> int:
        """
        :return: The number of nodes of the circuit.
        """
        return sum(layer.number_of_nodes for layer in self.root.all_layers())

    @property
    def number_of_parameters(self) -> int:
        """
        :return: The number of parameters of the circuit.
        """
        return self.root.number_of_parameters

    def log_likelihoods_under_marginals(
        self, *, event_groups: Sequence[EventsOverVariables]
    ) -> list[np.ndarray]:
        """
        Like :meth:`ProbabilisticModel.log_likelihoods_under_marginals`, but in one pass
        over this circuit for every group, unless it has multivariate layers.
        """
        if any(
            isinstance(layer, AbstractMultivariateGaussianLayer)
            for layer in self.layers
        ):
            return super().log_likelihoods_under_marginals(event_groups=event_groups)
        rows = []
        for group in event_groups:
            known = np.asarray(group.events, dtype=float)
            group_rows = np.full((len(known), len(self.variables)), np.nan)
            for column, variable in enumerate(group.variables):
                group_rows[:, self.variables.index(variable)] = known[:, column]
            rows.append(group_rows)
        if not rows:
            return []
        log_likelihoods = HasParameterArrays.host_copy(
            array=self.log_likelihood(events=np.concatenate(rows))
        )
        boundaries = np.cumsum([len(group_rows) for group_rows in rows])[:-1]
        return np.split(log_likelihoods, boundaries)

    @property
    def layers(self) -> list[Layer]:
        """
        :return: Every layer of the circuit, parents before children.
        """
        return self.root.all_layers()

    def reset_scopes(self):
        """
        Drop the cached scope of every layer, after layers got new child layers.
        """
        for layer in self.layers:
            layer.reset_variables()

    def validate(self):
        """
        Check that the parameter arrays of every layer have consistent shapes.
        """
        self.root.validate()

    def __repr__(self):
        return (
            f"{self.__class__.__name__} over {list(self.variables)} "
            f"with {len(self.layers)} layers and {self.number_of_nodes} nodes"
        )

    # %% symbolic values

    @property
    def symbolic_encodings(self) -> dict[int, SymbolicEncoding]:
        """
        :return: The encoding of every symbolic variable, keyed by its column.
        """
        return {
            column: SymbolicEncoding(variable=variable)
            for column, variable in enumerate(self.variables)
            if isinstance(variable, Symbolic)
        }

    def encoded(self, *, events: SampleArray) -> SampleArray:
        """
        :param events: Events whose symbolic values are hashes of domain elements.
        :return: The events with every symbolic value replaced by the position of its
            element in the domain, which the symbolic layers read, as a numpy array.
            Without symbolic variables, the events themselves, of their own backend.
        """
        encodings = self.symbolic_encodings
        if not encodings:
            return events
        events = np.array(events, dtype=float)
        for column, encoding in encodings.items():
            events[:, column] = np.where(
                np.isnan(events[:, column]),
                np.nan,
                encoding.indices_of_hashes(values=events[:, column]),
            )
        return events

    def decoded(self, *, samples: SampleArray) -> SampleArray:
        """
        :param samples: Samples whose symbolic values are positions in the domain.
        :return: The samples with every symbolic value replaced by the hash of its
            domain element, in place.
        """
        for column, encoding in self.symbolic_encodings.items():
            sampled = ~np.isnan(samples[:, column])
            samples[sampled, column] = encoding.hashes_of_indices(
                indices=samples[sampled, column]
            )
        return samples

    def encoded_point(self, *, point: PartialPointType) -> PartialPointType:
        """
        :param point: A partial point whose symbolic values are domain elements.
        :return: The point with every symbolic value replaced by its position in the
            domain.
        """
        return {
            variable: (
                SymbolicEncoding(variable=variable).index_of_element(element=value)
                if isinstance(variable, Symbolic)
                else value
            )
            for variable, value in point.items()
        }

    def store_discrete_probabilities_as(
        self, *, table_type: type[ProbabilityTable]
    ) -> Self:
        """
        Store the probabilities of every discrete layer in a table of the given type, in
        place.

        :param table_type: The type of table, for instance
            :class:`~krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table.SparseProbabilityTable`
            for variables with many states of which every node has only a few.
        :return: This circuit.
        """
        for layer in self.layers:
            if isinstance(layer, DiscreteLayer):
                layer.table = table_type.from_table(table=layer.table)
        return self

    # %% parameters

    @property
    def parameters(self) -> list[BackendArray]:
        """
        :return: The parameter arrays of every layer, the layers in the order of
            :meth:`~krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base.Layer.all_layers`.
        """
        return self.root.circuit_parameters

    def copy_with_parameters(self, *, parameters: list[BackendArray]) -> Self:
        """
        :param parameters: Arrays in the order and with the shapes of
            :attr:`parameters`, which may be traced by :func:`jax.jit`.
        :return: A copy of this circuit with these parameter arrays, sharing its
            structure.
        """
        return self.__class__(
            variables=self.variables,
            root=self.root.copy_with_circuit_parameters(parameters=parameters),
        )

    def to_namespace(
        self,
        *,
        namespace: ModuleType,
        device: Any = None,
        floating_point_type: Any = None,
    ) -> Self:
        """
        :param namespace: The Array API namespace to store the parameters in.
        :param device: The device of that namespace to store them on, its default if
            ``None``.
        :param floating_point_type: The floating point type to store them in, which
            the numeric queries then compute in; float64 if ``None``.
        :return: A copy of this circuit whose parameters are arrays of that namespace.
        """
        return self.copy_with_parameters(
            parameters=[
                namespace.asarray(
                    HasParameterArrays.host_copy(array=parameter),
                    dtype=(
                        namespace.float64
                        if floating_point_type is None
                        else floating_point_type
                    ),
                    device=device,
                )
                for parameter in self.parameters
            ]
        )

    @property
    def parameters_are_on_host(self) -> bool:
        """
        :return: Whether every parameter is a numpy array.
        """
        return all(is_numpy_array(parameter) for parameter in self.parameters)

    @property
    def array_storage(self) -> ArrayStorage | None:
        """
        :return: The backend, device and floating point type of the floating point
            parameters, or ``None`` for a circuit without any. Sparse probability tables
            are numpy on every backend, so a numpy parameter decides it only if every
            parameter is one.
        """
        parameters = [
            parameter
            for parameter in self.parameters
            if array_namespace(parameter).isdtype(parameter.dtype, "real floating")
        ]
        for parameter in parameters:
            if not is_numpy_array(parameter):
                return ArrayStorage.from_array(array=parameter)
        if not parameters:
            return None
        return ArrayStorage.from_array(array=parameters[0])

    def copy_on_host(self) -> Self:
        """
        :return: This circuit if every parameter is a numpy array, otherwise a copy of
            it whose parameters are numpy arrays of the same floating point types.
        """
        if self.parameters_are_on_host:
            return self
        return self.copy_with_parameters(
            parameters=[
                HasParameterArrays.host_copy(array=parameter)
                for parameter in self.parameters
            ]
        )

    @contextlib.contextmanager
    def parameters_moved_to_host(self) -> Iterator[None]:
        """
        Store the parameters as numpy arrays while the block runs, which the structural
        queries change the circuit with, and in their former backend, device and
        floating point type after it, the new parameters the block created included,
        also when the block raises.
        """
        array_storage = self.array_storage
        self.root = self.copy_on_host().root
        try:
            yield
        finally:
            if array_storage is not None and not all(
                array_storage.holds(array=parameter) for parameter in self.parameters
            ):
                self.root = self.copy_with_parameters(
                    parameters=[
                        array_storage.stored_copy(array=parameter)
                        for parameter in self.parameters
                    ]
                ).root

    def fit(
        self,
        *,
        data: SampleArray,
        epochs: int = 100,
        optimizer: optax.GradientTransformation | None = None,
        loss: Loss | None = None,
    ) -> Self:
        """
        Minimize a loss of the circuit on the data by gradient descent with jax, in
        place.

        :param data: The data, whose symbolic values are hashes of domain elements.
        :param epochs: The number of full batch steps.
        :param optimizer: The optimizer, Adam with a learning rate of 1e-3 if ``None``.
        :param loss: The loss of the circuit on the encoded data, the average negative
            log-likelihood if ``None``.
        :return: This circuit.
        """
        # jax is optional, see the core boundary in pyproject.toml
        from krrood.probabilistic_models.learning.parameters.gradient_descent.jax_gradient_descent import (
            JaxGradientDescent,
        )

        self.root = JaxGradientDescent(
            layer=self.root,
            loss=AverageNegativeLogLikelihood() if loss is None else loss,
            optimizer=optimizer,
        ).minimize(self.encoded(events=data), epochs=epochs)
        return self

    def store_edges_as(self, *, edge_matrix_type: type[EdgeMatrix]) -> Self:
        """
        Store the edges of every inner layer in a matrix of the given type, in place.

        :param edge_matrix_type: The type of edge matrix, for instance
            :class:`~krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix.DenseEdgeMatrix`
            for layers whose nodes are connected to most child nodes.
        :return: This circuit.
        """
        for layer in self.layers:
            if isinstance(layer, InnerLayer):
                layer.store_edges_as(edge_matrix_type=edge_matrix_type)
        return self

    # %% queries

    def log_likelihood(self, *, events: SampleArray) -> SampleValues:
        return self.root.log_likelihood_of_nodes(events=self.encoded(events=events))[
            :, 0
        ]

    def cumulative_distribution_function(self, *, events: SampleArray) -> SampleValues:
        """
        :return: The cumulative distribution function of the circuit at every event.
        """
        return self.root.cumulative_distribution_of_nodes(
            events=self.encoded(events=events)
        )[:, 0]

    def probability_of_simple_event(self, *, event: SimpleEvent) -> float:
        return float(
            self.root.probability_of_simple_event_of_nodes(
                event=event, variables=self.variables
            )[0]
        )

    @property
    def support(self) -> Event:
        return self.copy_on_host().root.support_of_nodes(variables=self.variables)[0]

    def log_mode(self, *, check_determinism: bool = True) -> LogMode:
        host = self.copy_on_host()
        if check_determinism and not host.is_deterministic():
            raise IntractableError(model=self)
        modes, values = host.root.log_mode_of_nodes(variables=self.variables)
        return LogMode(event=modes[0], log_likelihood=float(values[0]))

    def sample(self, *, amount: int) -> SampleArray:
        """
        :param amount: The number of samples.
        :return: The samples, an array of the backend, device and floating point type of
            the parameters. Samples of a circuit with symbolic variables hold the hashes
            of domain elements and are float64 numpy arrays.
        """
        host = self.copy_on_host()
        order = host.root.all_layers()
        assignment = ForwardSampleAssignment.from_layers(layers=order)

        # the root is responsible for every row of the output array
        assignment.assign(layer=host.root, node=0, rows=np.arange(amount))

        samples = np.full((amount, len(self.variables)), np.nan)
        for layer in order:
            layer.sample_forward(
                assignment=assignment, samples=samples, variables=self.variables
            )
        samples = self.decoded(samples=samples)

        array_storage = self.array_storage
        if array_storage is None or self.symbolic_encodings:
            return samples
        return array_storage.stored_copy(array=samples)

    def moment(self, *, order: OrderType, center: CenterType) -> MomentType:
        """
        See :meth:`ProbabilisticModel.moment`.

        :param order: The order of the moment of every queried variable.
        :param center: The center of the moment of every queried variable.
        :return: The moment of every variable.
        """
        result = self.root.moment_of_nodes(
            query=MomentQuery.from_maps(
                order=order, center=center, variables=self.variables
            ),
            variables=self.variables,
        )
        return MomentType(
            {
                variable: result[0, index]
                for index, variable in enumerate(self.variables)
            }
        )

    def is_deterministic(self) -> bool:
        """
        :return: Whether every sum node of this circuit has children with pairwise
            disjoint supports.
        """
        return self.copy_on_host().root.is_deterministic(variables=self.variables)

    def is_decomposable(self) -> bool:
        """
        :return: Whether every product node of this circuit factorizes over disjoint
            scopes.
        """
        return self.root.is_decomposable()

    # %% structural

    def log_truncated(
        self, *, event: Event, singleton_allowed: bool = False
    ) -> LogTruncation[Self]:
        result = copy.deepcopy(self)
        return result.log_truncated_in_place(
            event=event, singleton_allowed=singleton_allowed
        )

    def log_truncated_in_place(
        self, *, event: Event, singleton_allowed: bool = False
    ) -> LogTruncation[Self]:
        """
        Truncate this circuit to an event in place.

        A composite event is truncated to each of its disjoint simple sets, and the
        results become the children of a new root sum layer weighted by the probability
        of the set they were truncated to.

        :param event: The event to truncate to.
        :param singleton_allowed: Whether singletons are allowed in the event.
        :return: This circuit and the log-probability of the event.
        """
        with self.parameters_moved_to_host():
            if event.is_empty():
                return LogTruncation.impossible()

            event.fill_missing_variables(variables=set(self.variables))

            if len(event.simple_sets) == 1:
                return self.log_truncated_of_simple_event_in_place(
                    event=event.simple_sets[0], singleton_allowed=singleton_allowed
                )

            simple_events = list(event.simple_sets)
            if self.can_truncate_in_one_batch(
                events=simple_events, singleton_allowed=singleton_allowed
            ):
                truncation = self.truncated_root_of_simple_events(
                    events=simple_events, singleton_allowed=singleton_allowed
                )
                if truncation.distribution is None:
                    return LogTruncation.impossible()
                self.root = truncation.distribution
                return LogTruncation(
                    distribution=self, log_probability=truncation.log_probability
                )

            # no copy per simple set: a structural pass never writes into the layers it was
            # given, it builds new ones, so all the truncations can read the same circuit
            truncations = [
                self.truncated_root_of_simple_event(
                    event=simple_event, singleton_allowed=singleton_allowed
                )
                for simple_event in event.simple_sets
            ]
            truncations = [
                truncation
                for truncation in truncations
                if truncation.distribution is not None
            ]

            if not truncations:
                return LogTruncation.impossible()

            log_probabilities = [
                truncation.log_probability for truncation in truncations
            ]

            # the simple sets of an event are disjoint, so P(E) = sum_k P(E_k)
            total_log_probability = float(logsumexp(np.array(log_probabilities)))

            self.root = SumLayer.mixture_of(
                child_layers=[truncation.distribution for truncation in truncations],
                log_weights=log_probabilities,
            )

            self.root.normalize()
            return LogTruncation(
                distribution=self, log_probability=total_log_probability
            )

    def truncated_root_of_simple_event(
        self, *, event: SimpleEvent, singleton_allowed: bool = False
    ) -> LogTruncation[Layer]:
        """
        Build the root of this circuit truncated to a simple event.

        This leaves the circuit itself untouched: the pass creates new layers rather than
        writing into the existing ones, which is what lets a truncation to a composite
        event reuse one circuit for all of its simple sets instead of copying it per set.

        :param event: The simple event to truncate to.
        :param singleton_allowed: Whether singletons are allowed in the event.
        :return: The new root layer and the log-probability of the event.
        """
        query = StructuralQuery(
            variables=self.variables, singleton_allowed=singleton_allowed
        )
        truncated = self.root.log_truncated_of_simple_event(
            event=event, query=query, cache=QueryCache()
        )

        log_probability = float(truncated.log_probabilities[0])
        if log_probability == -np.inf:
            return LogTruncation.impossible()

        pruned = truncated.layer.prune(log_probabilities=query.log_probabilities)
        if pruned is None:
            return LogTruncation.impossible()

        root = pruned.simplify()
        root.normalize()
        return LogTruncation(distribution=root, log_probability=log_probability)

    def can_truncate_in_one_batch(
        self, *, events: list[SimpleEvent], singleton_allowed: bool = False
    ) -> bool:
        """
        :param events: The simple events to truncate to.
        :param singleton_allowed: Whether singletons are allowed in the events.
        :return: Whether :meth:`truncated_root_of_simple_events` can truncate this
            circuit to the events.
        """
        query = StructuralQuery(
            variables=self.variables, singleton_allowed=singleton_allowed
        )
        return all(
            layer.can_truncate_in_one_batch(events=events, query=query)
            for layer in self.layers
        )

    def truncated_root_of_simple_events(
        self, *, events: list[SimpleEvent], singleton_allowed: bool = False
    ) -> LogTruncation[Layer]:
        """
        Build the root of this circuit truncated to several simple events in one pass.

        Every layer is replicated once per event, so the result has the same number of
        *layers* as this circuit and blocks that are as many times taller as there are
        events. Truncating once per event and mixing the results instead would produce
        one set of layers per event, which is what makes the following queries slow:
        with a hundred simple sets, the same circuit ends up spread over hundreds of
        layers of a few nodes each.

        Only valid if :meth:`can_truncate_in_one_batch` holds.

        :param events: The simple events to truncate to.
        :param singleton_allowed: Whether singletons are allowed in the events.
        :return: The new root and the log-probability of the union of the events.
        """
        query = StructuralQuery(
            variables=self.variables, singleton_allowed=singleton_allowed
        )
        replicated = self.root.log_truncated_of_simple_events(
            events=events, query=query, cache=QueryCache()
        )
        node_log_probabilities = replicated.log_probabilities

        # the simple sets of an event are disjoint, so P(E) = sum_k P(E_k)
        total_log_probability = float(logsumexp(node_log_probabilities))
        if total_log_probability == -np.inf:
            return LogTruncation.impossible()

        # mix the copy of the root that belongs to each event by the probability of that
        # event, which turns the replicated root into the single root of the result
        number_of_copies = len(node_log_probabilities)
        mixture = SumLayer.from_entries(
            child_layers=[replicated.layer],
            log_weights=SparseEntries(
                data=node_log_probabilities,
                rows=np.zeros(number_of_copies, dtype=np.int64),
                columns=np.arange(number_of_copies),
            ),
            number_of_nodes=1,
        )
        query.log_probabilities.record(
            result=LayerWithLogProbabilities(
                layer=mixture, log_probabilities=np.array([total_log_probability])
            )
        )

        pruned = mixture.prune(log_probabilities=query.log_probabilities)
        if pruned is None:
            return LogTruncation.impossible()

        root = pruned.simplify()
        root.normalize()
        return LogTruncation(distribution=root, log_probability=total_log_probability)

    def log_truncated_of_simple_event_in_place(
        self, *, event: SimpleEvent, singleton_allowed: bool = False
    ) -> LogTruncation[Self]:
        """
        Truncate this circuit to a simple event in place.

        :param event: The simple event to truncate to.
        :param singleton_allowed: Whether singletons are allowed in the event.
        :return: This circuit and the log-probability of the event.
        """
        truncation = self.truncated_root_of_simple_event(
            event=event, singleton_allowed=singleton_allowed
        )
        if truncation.distribution is None:
            return LogTruncation.impossible()

        self.root = truncation.distribution
        return LogTruncation(
            distribution=self, log_probability=truncation.log_probability
        )

    def log_conditional(self, *, point: PartialPointType) -> LogConditioning[Self]:
        result = copy.deepcopy(self)
        return result.log_conditional_in_place(point=point)

    def log_conditional_in_place(
        self, *, point: PartialPointType
    ) -> LogConditioning[Self]:
        """
        Condition this circuit on a partial point in place.

        The variables of the point are marginalized out of the conditioned circuit and
        reattached as Dirac layers under a new product root.

        :param point: The partial point.
        :return: This circuit and the log-density at the point.
        """
        with self.parameters_moved_to_host():
            query = StructuralQuery(variables=self.variables)
            conditioned = self.root.log_conditional_of_point(
                point=self.encoded_point(point=point), query=query, cache=QueryCache()
            )

            log_probability = float(conditioned.log_probabilities[0])
            if log_probability == -np.inf:
                return LogConditioning.impossible()

            pruned = conditioned.layer.prune(log_probabilities=query.log_probabilities)
            if pruned is None:
                return LogConditioning.impossible()

            self.root = pruned

            original_variables = self.variables
            remaining = [
                variable for variable in self.variables if variable not in point
            ]

            children: list[Layer] = []
            if remaining:
                if self.marginal_in_place(variables=remaining) is None:
                    return LogConditioning.impossible()
                self.restore_variables(variables=original_variables)
                children.append(self.root)

            for variable, value in point.items():
                children.append(
                    self.point_masses_layer(
                        variable_index=original_variables.index(variable),
                        distributions=[make_dirac(variable, value)],
                    )
                )

            self.root = ProductLayer.product_of(child_layers=children).simplify()
            self.root.normalize()
            return LogConditioning(distribution=self, log_likelihood=log_probability)

    @staticmethod
    def point_masses_layer(
        *, variable_index: int, distributions: list[UnivariateDistribution]
    ) -> UnivariateInputLayer:
        """
        The layer of several point masses on one variable, such as the one a conditioned
        variable is reattached with.

        For a discrete variable this is a discrete layer, since a Dirac delta layer can
        neither hold the symbolic or integer distributions that
        :func:`~krrood.probabilistic_models.distributions.helper.make_dirac` creates for it nor
        answer a set of symbols as an event.

        :param variable_index: The index of the variable of the distributions.
        :param distributions: Distributions of one type that each put all of their mass
            on one value, as :func:`~krrood.probabilistic_models.distributions.helper.make_dirac`
            creates them.
        :return: The input layer with one node per distribution.
        """
        first = distributions[0]
        if isinstance(first, SymbolicDistribution):
            return SymbolicLayer.from_distributions(
                variable_index=variable_index, distributions=distributions
            )
        if isinstance(first, IntegerDistribution):
            return IntegerLayer.from_distributions(
                variable_index=variable_index, distributions=distributions
            )
        return DiracDeltaLayer.from_distributions(
            variable_index=variable_index, distributions=distributions
        )

    def restore_variables(self, *, variables: SortedSet) -> None:
        """
        Re-embed the circuit into a larger set of variables.

        :param variables: The variables to embed into. Every variable of this circuit
            must be one of them.
        """
        remap = np.array(
            [variables.index(variable) for variable in self.variables], dtype=np.int64
        )
        self.root.remap_variables(remap=remap)
        self.variables = variables

    def marginal(self, *, variables: Iterable[Variable]) -> Self | None:
        """
        See :meth:`ProbabilisticModel.marginal`.

        This circuit is left unchanged.

        :param variables: The variables to keep.
        :return: The marginal, or ``None`` if the circuit models none of the variables.
        """
        # restricting builds new layers and replaces the root of the copy, so a shallow
        # copy leaves this circuit as it is
        result = copy.copy(self)
        if result.marginal_in_place(variables=variables) is None:
            return None
        return result

    def marginal_in_place(self, *, variables: Iterable[Variable]) -> Self | None:
        """
        Restrict this circuit to a subset of its variables in place.

        :param variables: The variables to keep.
        :return: This circuit, or ``None`` if it models none of the variables.
        """
        if self.restrict_to_variables_in_place(variables=variables) is None:
            return None
        return self.simplify()

    def restrict_to_variables(self, *, variables: Iterable[Variable]) -> Self | None:
        """
        Restrict a copy of this circuit, as :meth:`restrict_to_variables_in_place` does.

        :param variables: The variables to keep.
        :return: The copy, or ``None`` if the circuit models none of the variables.
        """
        result = copy.deepcopy(self)
        return result.restrict_to_variables_in_place(variables=variables)

    def restrict_to_variables_in_place(
        self, *, variables: Iterable[Variable]
    ) -> Self | None:
        """
        Restrict this circuit to a subset of its variables in place, without
        :meth:`simplify`'s removal of the identity layers.

        :param variables: The variables to keep.
        :return: This circuit, or ``None`` if it models none of the variables.
        """
        with self.parameters_moved_to_host():
            requested = set(variables)
            kept_variables = SortedSet(
                variable for variable in self.variables if variable in requested
            )
            if not kept_variables:
                return None

            kept = np.array(
                [variable in kept_variables for variable in self.variables], dtype=bool
            )
            new_root = self.root.marginal(kept=kept)
            if new_root is None:
                return None

            remap = np.full(len(self.variables), -1, dtype=np.int64)
            for new_index, variable in enumerate(kept_variables):
                remap[self.variables.index(variable)] = new_index
            new_root.remap_variables(remap=remap)

            self.root = new_root
            self.variables = kept_variables
            return self

    def folded(self) -> Self:
        """
        :return: A copy of this circuit whose layers of one type at one height are one
            layer each, see :class:`LayerFolding`; it answers every query as this one.
        """
        result = copy.deepcopy(self)
        with result.parameters_moved_to_host():
            result.root = LayerFolding(root=result.root).folded_root()
        return result

    def simplify(self) -> Self:
        """
        Remove the layers that have no effect on the distribution, in place.

        :return: This circuit.
        """
        with self.parameters_moved_to_host():
            self.root = self.root.simplify()
        return self

    def normalize(self) -> Self:
        """
        Normalize the weights of every sum layer in place.

        :return: This circuit.
        """
        self.root.normalize()
        return self

    def update_variables(self, *, new_variables: VariableMap) -> None:
        """
        Replace variables of this circuit by other ones.

        :param new_variables: A map from the variables to replace to their replacement.
        """
        replaced = SortedSet(
            new_variables.get(variable, variable) for variable in self.variables
        )
        remap = np.array(
            [
                replaced.index(new_variables.get(variable, variable))
                for variable in self.variables
            ],
            dtype=np.int64,
        )
        self.root.remap_variables(remap=remap)
        self.variables = replaced

    def rename_variables_with_prefix(
        self, *, prefix: str, excluded_variables: Iterable[Variable] = ()
    ) -> None:
        """
        Prefix the name of every variable of this circuit with a namespace.

        :param prefix: The prefix to prepend.
        :param excluded_variables: The variables to leave unchanged.
        """
        self.update_variables(
            new_variables=VariableMap(
                {
                    variable: type(variable)(
                        name=f"{prefix}.{variable.name}", domain=variable.domain
                    )
                    for variable in self.variables
                    if variable not in excluded_variables
                }
            )
        )

    def apply_translation(self, *, translation: dict[Variable, float]) -> None:
        """
        Translates the layers by the translation of every variable.
        """
        values = np.zeros(len(self.variables))
        for variable, value in translation.items():
            values[self.variables.index(variable)] = value
        self.root.apply_translation(translation=values)

    def apply_scaling(self, *, scaling: dict[Variable, float]) -> None:
        """
        Scales the layers by the scaling of every variable.
        """
        values = np.ones(len(self.variables))
        for variable, value in scaling.items():
            values[self.variables.index(variable)] = value
        self.root.apply_scaling(scaling=values)

    # %% reading the mixtures

    def unnormalized_mixtures(
        self, *, tolerance: float = 1e-6
    ) -> list[UnnormalizedMixture[LayerNode]]:
        return [
            report
            for layer in self.layers
            for report in self._unnormalized_mixtures_of_layer(
                layer=layer, tolerance=tolerance
            )
        ]

    def _unnormalized_mixtures_of_layer(
        self, *, layer: Layer, tolerance: float
    ) -> list[UnnormalizedMixture[LayerNode]]:
        """
        :param layer: The layer to read.
        :param tolerance: How far a mixture's logarithmic weights may sum from zero.
        :return: One report per node of the layer that mixes and is not normalized.
        """
        mixing = layer.nodes_with_components()
        if not mixing.any():
            return []
        log_weight_sums = layer.log_normalization_constants
        return [
            UnnormalizedMixture(
                mixture=LayerNode(layer=layer, node=int(node)),
                log_weight_sum=float(log_weight_sums[node]),
            )
            for node in np.flatnonzero(mixing & (np.abs(log_weight_sums) >= tolerance))
        ]

    def mixtures_over(
        self, *, variables: SortedSet[Variable]
    ) -> list[MixtureOverVariable[LayerNode]]:
        cache = QueryCache()
        return [
            report
            for layer in reversed(self.layers)
            for report in self._mixtures_of_layer_over(
                layer=layer, variables=variables, cache=cache
            )
        ]

    def _mixtures_of_layer_over(
        self, *, layer: Layer, variables: SortedSet[Variable], cache: QueryCache
    ) -> list[MixtureOverVariable[LayerNode]]:
        """
        :param layer: The layer to read.
        :param variables: The variables to read it through.
        :param cache: The shared cache of the current pass.
        :return: One report per mixing node and variable the layer models, or nothing
            if it models none of them.
        """
        modelled = self._variables_of_layer(layer=layer, variables=variables)
        if not modelled:
            return []
        return [
            MixtureOverVariable(
                mixture=LayerNode(layer=layer, node=mixing.node),
                variable=variable,
                component_supports=[
                    support.marginal(variables=[variable])
                    for support in mixing.supports
                ],
            )
            for mixing in layer.component_supports(
                variables=self.variables, cache=cache
            )
            if mixing.mixes()
            for variable in modelled
        ]

    def _variables_of_layer(
        self, *, layer: Layer, variables: SortedSet[Variable]
    ) -> list[Variable]:
        """
        :param layer: The layer to ask about.
        :param variables: The variables of interest.
        :return: Those of them the layer models.
        """
        return [
            variable
            for variable in variables
            if variable in self.variables
            and self.variables.index(variable) in layer.variables
        ]

    # %% composition

    @classmethod
    def mixture_of(
        cls, *, components: list[Self], log_weights: Iterable[float]
    ) -> Self:
        log_weights = list(log_weights)
        ProbabilisticCircuitRepresentation.validate_mixture(
            components=components, log_weights=log_weights
        )
        copies = [copy.deepcopy(component) for component in components]
        root = SumLayer.mixture_of(
            child_layers=[copy.root for copy in copies], log_weights=log_weights
        )
        root.normalize_own()
        return cls(variables=SortedSet(components[0].variables), root=root)

    @classmethod
    def product_of(cls, *, factors: list[Self]) -> Self:
        ProbabilisticCircuitRepresentation.validate_product(factors=factors)
        variables = SortedSet()
        for factor in factors:
            variables |= factor.variables
        copies = []
        for factor in factors:
            factor_copy = copy.deepcopy(factor)
            factor_copy.restore_variables(variables=variables)
            copies.append(factor_copy)
        return cls(
            variables=variables,
            root=ProductLayer.product_of(
                child_layers=[factor_copy.root for factor_copy in copies]
            ),
        )

    # %% operations on nodes

    def condition_on_point_in_place(self, *, point: PartialPointType) -> bool:
        point = {
            variable: value
            for variable, value in point.items()
            if variable in self.variables
        }
        if not point:
            return True
        query = StructuralQuery(variables=self.variables)
        conditioned = self.root.log_conditional_of_point(
            point=self.encoded_point(point=point), query=query, cache=QueryCache()
        )
        if conditioned.log_probabilities[0] == -np.inf:
            return False
        self.root = conditioned.layer.prune(log_probabilities=query.log_probabilities)
        self.normalize()
        return True

    def lowest_product_nodes_over(
        self, *, variables: SortedSet[Variable]
    ) -> list[LayerNode]:
        variable_indices = [self.variables.index(variable) for variable in variables]
        result = []
        found_at_or_below: dict[int, NodeMask] = {}
        # children before parents
        for layer in reversed(self.layers):
            below = layer.nodes_with_child_in(nodes_of_layers=found_at_or_below)
            found = layer.products_over(variables=variable_indices) & ~below
            result.extend(
                LayerNode(layer=layer, node=int(node)) for node in np.flatnonzero(found)
            )
            found_at_or_below[id(layer)] = below | found
        return result

    def subcircuit_at(self, *, node: LayerNode) -> Self:
        return node.rooted_circuit(variables=self.variables)

    def remove_variables_in_place(
        self, *, variables: SortedSet[Variable], nodes: list[LayerNode]
    ) -> list[LayerNode]:
        kept = np.array([variable not in variables for variable in self.variables])
        cache = QueryCache()
        self.root = self.root.marginal(kept=kept, cache=cache)
        return [
            LayerNode(
                layer=cache.result_of(query=ProductLayer.marginal, layer=node.layer),
                node=int(
                    np.cumsum(node.layer.nodes_over(kept=kept, cache=cache))[node.node]
                )
                - 1,
            )
            for node in nodes
        ]

    def root_mixture_components(self) -> list[Self]:
        return [
            LayerNode(layer=layer, node=node).rooted_circuit(variables=self.variables)
            for layer, node in self.root.mixture_components()
        ]

    def multiply_nodes_by_mixtures(
        self,
        *,
        nodes: list[LayerNode],
        products: ProductsOfCopies,
        log_weights: DenseEdgeValues | None,
    ):
        layered_products = LayeredProducts(products=products)
        variables = SortedSet(self.variables) | layered_products.variables
        self.restore_variables(variables=variables)
        product_layer = layered_products.product_layer(variables=variables)
        number_of_nodes = len(nodes)
        if log_weights is None:
            attached = product_layer
            child_nodes = np.zeros(number_of_nodes, dtype=np.int64)
        else:
            used = np.isfinite(log_weights)
            mixing_nodes, product_indices = np.nonzero(used)
            attached = SumLayer.from_edges(
                child_layers=[product_layer],
                edges=InnerLayerEdges(
                    nodes=mixing_nodes,
                    child_layer_indices=np.zeros(len(mixing_nodes), dtype=np.int64),
                    child_nodes=product_indices,
                ),
                log_weights=log_weights[used],
                number_of_nodes=number_of_nodes,
            )
            attached.normalize_own()
            child_nodes = np.arange(number_of_nodes)

        nodes_per_layer: dict[int, tuple[ProductLayer, list[int], list[int]]] = {}
        for index, node in enumerate(nodes):
            layer, layer_nodes, children = nodes_per_layer.setdefault(
                id(node.layer), (node.layer, [], [])
            )
            layer_nodes.append(node.node)
            children.append(child_nodes[index])
        for layer, layer_nodes, children in nodes_per_layer.values():
            layer.attach_child_layer(
                child_layer=attached,
                nodes=np.array(layer_nodes),
                child_nodes=np.array(children),
            )
        self.reset_scopes()
