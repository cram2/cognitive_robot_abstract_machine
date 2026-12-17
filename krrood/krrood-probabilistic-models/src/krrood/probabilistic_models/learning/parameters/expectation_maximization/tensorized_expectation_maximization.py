"""
Expectation maximization of the parameters of a layered circuit on any array library
that differentiates automatically: the expectation step is the gradient of the total
log-likelihood of a batch, the maximization step the update of every layer.
"""

from __future__ import annotations

# %% imports
import functools
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum

import array_api_compat
from array_api_compat import array_namespace
from typing_extensions import Any, Callable

from krrood.probabilistic_models.learning.parameters.circuit_parameter_learning import (
    CircuitParameterLearning,
    CircuitParameterTraining,
    LayerType,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.exceptions import (
    MomentumOutOfRangeError,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.expectation_maximization import (
    MaximizationRegularization,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.layer_maximization import (
    LayerMaximization,
    SufficientStatistics,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.data_softening import (
    DataSoftening,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.entropy_regularization import (
    EntropyRegularization,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
    SampleArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
    LeafLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
    QueryCacheKey,
)

# %% node counts


@dataclass(kw_only=True)
class NodeCountQueryCache(QueryCache):
    """
    A pass that adds an offset to the log-likelihood of every node of some layers, so
    that the derivative by the offset of a node is its node count.
    """

    node_offsets: dict[QueryCacheKey, BackendArray]
    """
    The offset of every node, one array per layer, by the key of the log-likelihood
    query of the layer.
    """

    @property
    def reads_known_rows(self) -> bool:
        """
        :attr:`QueryCache.reads_known_rows` for node counts, which do.
        """
        return True

    def stored_result(self, *, key: QueryCacheKey, result: Any) -> Any:
        """
        The result shifted by the offsets of its layer, if it is the log-likelihood of a
        layer with offsets, see :meth:`QueryCache.stored_result`, in the rows the layer
        knows its values in only, so a node counts no row it integrated out.
        """
        if key not in self.node_offsets:
            return result
        offset = self.node_offsets[key]
        known = self.known_rows.get(key.layer_id)
        if known is None:
            return result + offset
        namespace = array_namespace(result)
        return result + namespace.where(known, offset, namespace.zeros_like(offset))

    def changes_result(self, *, key: QueryCacheKey) -> bool:
        """
        :meth:`QueryCache.changes_result` for the layers with offsets.
        """
        return key in self.node_offsets


@dataclass(kw_only=True)
class LogLikelihoodStatistics:
    """
    What the gradient of a sum of log-likelihoods learns about the rows it sums over.
    """

    total_log_likelihood: BackendArray
    """
    The sum of the log-likelihoods, without a gradient.
    """

    statistics: list[SufficientStatistics]
    """
    The sufficient statistics of every learned layer on the rows.
    """


# %% step sizes


class StepSizeScaling(StrEnum):
    """
    How far an update moves the parameters of every node toward those that maximize the
    expected log-likelihood.
    """

    UNIFORM = "uniform"
    """
    Every node moves :attr:`TensorizedExpectationMaximization.step_size` of the way, the
    mini-batch expectation maximization of :cite:`peharz2020einsum`.
    """

    BY_RELATIVE_FLOW = "by relative flow"
    """
    A node moves farther the more of the rows flow through it, compared to its top-down
    probability, Anemone :cite:`liu2025rethinking`: with step size ``a``, a node with
    flow ``f`` per row and top-down probability ``t`` moves ``a f / (a f + (1 - a) t)``.
    """


# %% momentum


@dataclass(kw_only=True)
class StatisticsAverage:
    """
    The running average of the statistics per row of the updates so far.
    """

    statistics: list[SufficientStatistics]
    """
    The average of every learned layer, zero before the first update.
    """

    updates: BackendArray
    """
    The number of updates averaged, a scalar array.
    """


@dataclass(kw_only=True)
class StatisticsMomentum:
    """
    The exponential moving average of the statistics per row of every update, which an
    update maximizes, bias corrected, in place of the statistics of its own rows
    (:cite:`liu2025rethinking`, section 5.1).
    """

    momentum: float = 0.9
    """
    The weight of the average before an update against the statistics of the update.
    """

    def __post_init__(self) -> None:
        """
        :raises MomentumOutOfRangeError: If the momentum is negative or at least one.
        """
        if not 0.0 <= self.momentum < 1.0:
            raise MomentumOutOfRangeError(momentum=self.momentum)

    def averaged(
        self,
        *,
        average: StatisticsAverage,
        statistics: list[SufficientStatistics],
        rows: BackendArray,
    ) -> StatisticsAverage:
        """
        :param average: The average before an update.
        :param statistics: The statistics of every learned layer since the last update.
        :param rows: The number of rows they were counted on, a scalar array.
        :return: The average that includes the update.
        """
        return StatisticsAverage(
            statistics=[
                averaged.scaled(factor=self.momentum).added(
                    other=added.scaled(factor=(1.0 - self.momentum) / rows)
                )
                for averaged, added in zip(average.statistics, statistics)
            ],
            updates=average.updates + 1,
        )

    def bias_corrected(
        self, *, average: StatisticsAverage
    ) -> list[SufficientStatistics]:
        """
        :param average: An average of at least one update.
        :return: The statistics per row the average estimates, its weights rescaled to
            add up to one.
        """
        correction = 1.0 - self.momentum**average.updates
        return [
            statistics.scaled(factor=1.0 / correction)
            for statistics in average.statistics
        ]


@dataclass(kw_only=True)
class ParameterUpdate:
    """
    The parameters an update maximizes, and the running average it leaves behind.
    """

    parameters: list[BackendArray]
    """
    The updated arrays, in the order of the circuit's parameters.
    """

    statistics_average: StatisticsAverage | None
    """
    The average of the statistics including the update, ``None`` without momentum.
    """


# %% expectation maximization


@dataclass(kw_only=True)
class TensorizedExpectationMaximization(CircuitParameterLearning[LayerType], ABC):
    """
    Expectation maximization of every parameter of a circuit, accumulating the
    sufficient statistics of every batch and updating after :attr:`batches_per_update`
    batches, with the array library of its subclass.
    """

    batches_per_update: int | None = None
    """
    The batches after which the parameters are updated, once at the end of every epoch
    if ``None``, which is full-batch expectation maximization.
    """

    step_size: float = 1.0
    """
    The share of the way from the parameters to the maximizing ones that an update
    moves, one for full updates and less for online expectation maximization, scaled
    for every node as :attr:`step_size_scaling` says.
    """

    step_size_scaling: StepSizeScaling = StepSizeScaling.UNIFORM
    """
    How the step size is scaled for every node.
    """

    statistics_momentum: StatisticsMomentum | None = None
    """
    The running average of the statistics that updates maximize, the statistics since
    the last update alone if ``None``.
    """

    regularization: MaximizationRegularization = field(
        default_factory=MaximizationRegularization
    )
    """
    How the maximization step keeps the learned weights and variances away from zero.
    """

    data_softening: DataSoftening | None = None
    """
    The softening of the rows the statistics are counted on, none if ``None``.
    """

    entropy_regularization: EntropyRegularization | None = None
    """
    The regularization of the maximized weights by the entropy of the circuit, none if
    ``None``.

    It needs a root that is a sum layer with one node.
    """

    layer_maximization_types: list[type[LayerMaximization]] = field(init=False)
    """
    The rule of every learned layer, in the order of :meth:`learned_layers`.
    """

    def __post_init__(self) -> None:
        """
        Find the rule of every learned layer.

        :raises UnsupportedLayerError: If a layer of the circuit has parameters that
            expectation maximization cannot learn.
        """
        super().__post_init__()
        self.layer_maximization_types = [
            type(LayerMaximization.from_layer(layer=layer))
            for layer in self.learned_layers(root=self.layer)
        ]

    @staticmethod
    def learned_layers(*, root: Layer) -> list[Layer]:
        """
        :param root: The root of the circuit or of a copy of it.
        :return: The layers with parameters, in the order of ``all_layers``.
        """
        return [layer for layer in root.all_layers() if layer.parameters]

    def layer_maximizations(self, *, root: Layer) -> list[LayerMaximization]:
        """
        :param root: The root of a copy of the circuit.
        :return: The rule of every learned layer of the copy.
        """
        return [
            layer_maximization_type(layer=layer)
            for layer_maximization_type, layer in zip(
                self.layer_maximization_types, self.learned_layers(root=root)
            )
        ]

    @abstractmethod
    def zero_node_counts(self) -> list[BackendArray]:
        """
        :return: A zero for every node of every learned layer, on the device and in the
            floating point type of the parameters.
        """
        raise NotImplementedError

    def zero_statistics(
        self, *, parameters: list[BackendArray]
    ) -> list[SufficientStatistics]:
        """
        :param parameters: Arrays in the order of the circuit's parameters.
        :return: The statistics of no rows, for every learned layer.
        """
        namespace = array_namespace(*parameters)
        return self.statistics_from_gradients(
            parameters=parameters,
            parameter_gradients=[
                namespace.zeros_like(parameter) for parameter in parameters
            ],
            node_counts=self.zero_node_counts(),
        )

    def total_log_likelihood(
        self,
        *,
        parameters: list[BackendArray],
        node_offsets: list[BackendArray],
        data: SampleArray,
    ) -> BackendArray:
        """
        :param parameters: Arrays in the order of the circuit's parameters.
        :param node_offsets: An offset for every node of every learned layer, zero to
            compute node counts.
        :param data: The rows of a batch.
        :return: The sum of the log-likelihoods of the rows, softened if
            :attr:`data_softening` is set, under the circuit with these parameters, each
            learned node's log-likelihood shifted by its offset.
        """
        root = self.layer.copy_with_circuit_parameters(parameters=parameters)
        if self.data_softening is not None:
            root = self.data_softening.softened_root(root=root)
        cache = self.node_count_query_cache(root=root, node_offsets=node_offsets)
        log_likelihoods = root.log_likelihood_of_nodes(events=data, cache=cache)[:, 0]
        return log_likelihoods.sum()

    def log_partition_function(
        self, *, parameters: list[BackendArray], node_offsets: list[BackendArray]
    ) -> BackendArray:
        """
        :param parameters: Arrays in the order of the circuit's parameters.
        :param node_offsets: An offset for every node of every learned layer, zero to
            compute node counts.
        :return: The logarithm of the integral of the unnormalized circuit with these
            parameters, every learned node's log-value shifted by its offset; its node
            counts are the top-down probabilities of the nodes.
        """
        root = self.layer.copy_with_circuit_parameters(parameters=parameters)
        cache = self.node_count_query_cache(root=root, node_offsets=node_offsets)
        namespace = array_namespace(*parameters)
        device = array_api_compat.device(parameters[0])
        floating_point_type = parameters[0].dtype
        # an input distribution integrates to one, so its layer is never evaluated
        for layer in root.all_layers():
            if not isinstance(layer, LeafLayer):
                continue
            key = QueryCacheKey.from_query(
                query=type(layer).log_likelihood_of_nodes, layer=layer
            )
            cache.results[key] = cache.stored_result(
                key=key,
                result=namespace.zeros(
                    (1, layer.number_of_nodes),
                    dtype=floating_point_type,
                    device=device,
                ),
            )
        no_rows_read = namespace.zeros((1, 0), dtype=floating_point_type, device=device)
        return root.log_likelihood_of_nodes(events=no_rows_read, cache=cache)[
            :, 0
        ].sum()

    def node_count_query_cache(
        self, *, root: Layer, node_offsets: list[BackendArray]
    ) -> NodeCountQueryCache:
        """
        :param root: The root of a copy of the circuit.
        :param node_offsets: An offset for every node of every learned layer.
        :return: A pass that shifts the log-likelihood of every learned layer of the copy
            by its offsets.
        """
        return NodeCountQueryCache(
            node_offsets={
                QueryCacheKey.from_query(
                    query=type(layer).log_likelihood_of_nodes, layer=layer
                ): offset
                for layer, offset in zip(self.learned_layers(root=root), node_offsets)
            }
        )

    @abstractmethod
    def statistics_of_log_likelihood(
        self,
        *,
        parameters: list[BackendArray],
        log_likelihood: Callable[..., BackendArray],
    ) -> LogLikelihoodStatistics:
        """
        :param parameters: Arrays in the order of the circuit's parameters.
        :param log_likelihood: A sum of log-likelihoods, such as
            :meth:`total_log_likelihood` of a batch, called with ``parameters`` and
            ``node_offsets``.
        :return: The sum at the parameters and the statistics its gradient gives.
        """
        raise NotImplementedError

    def batch_statistics(
        self, *, parameters: list[BackendArray], data: SampleArray
    ) -> LogLikelihoodStatistics:
        """
        :param parameters: Arrays in the order of the circuit's parameters.
        :param data: The rows of a batch.
        :return: What the circuit with these parameters learns about the rows.
        """
        return self.statistics_of_log_likelihood(
            parameters=parameters,
            log_likelihood=functools.partial(self.total_log_likelihood, data=data),
        )

    def statistics_from_gradients(
        self,
        *,
        parameters: list[BackendArray],
        parameter_gradients: list[BackendArray],
        node_counts: list[BackendArray],
    ) -> list[SufficientStatistics]:
        """
        :param parameters: Arrays in the order of the circuit's parameters.
        :param parameter_gradients: The derivative of :meth:`total_log_likelihood` by
            every parameter array.
        :param node_counts: Its derivative by the offsets of every learned layer.
        :return: The sufficient statistics of every learned layer.
        """
        root = self.layer.copy_with_circuit_parameters(parameters=parameters)
        gradients_by_layer = [
            gradients
            for gradients in root.parameters_by_layer(parameters=parameter_gradients)
            if gradients
        ]
        return [
            layer_maximization.expected_statistics(
                parameter_gradients=gradients, node_counts=counts
            )
            for layer_maximization, gradients, counts in zip(
                self.layer_maximizations(root=root), gradients_by_layer, node_counts
            )
        ]

    def zero_statistics_average(
        self, *, parameters: list[BackendArray]
    ) -> StatisticsAverage | None:
        """
        :param parameters: Arrays in the order of the circuit's parameters.
        :return: The average before the first update, ``None`` without
            :attr:`statistics_momentum`.
        """
        if self.statistics_momentum is None:
            return None
        return StatisticsAverage(
            statistics=self.zero_statistics(parameters=parameters),
            updates=array_namespace(*parameters).zeros(
                (),
                dtype=parameters[0].dtype,
                device=array_api_compat.device(parameters[0]),
            ),
        )

    def parameter_update(
        self,
        *,
        parameters: list[BackendArray],
        statistics: list[SufficientStatistics],
        rows: BackendArray,
        statistics_average: StatisticsAverage | None,
    ) -> ParameterUpdate:
        """
        :param parameters: Arrays in the order of the circuit's parameters, those the
            statistics were computed with.
        :param statistics: The sufficient statistics of every learned layer since the
            last update.
        :param rows: The number of rows the statistics were counted on, a scalar array.
        :param statistics_average: The running average before the update, ``None``
            without :attr:`statistics_momentum`.
        :return: The updated parameter arrays, the weights regularized if
            :attr:`entropy_regularization` is set, and the running average, stated
            with the updated parameters.
        """
        if self.statistics_momentum is None:
            return ParameterUpdate(
                parameters=self.maximized_circuit_parameters(
                    parameters=parameters, statistics=statistics, rows=rows
                ),
                statistics_average=None,
            )
        statistics_average = self.statistics_momentum.averaged(
            average=statistics_average, statistics=statistics, rows=rows
        )
        updated_parameters = self.maximized_circuit_parameters(
            parameters=parameters,
            statistics=[
                per_row.scaled(factor=rows)
                for per_row in self.statistics_momentum.bias_corrected(
                    average=statistics_average
                )
            ],
            rows=rows,
        )
        updated_root = self.layer.copy_with_circuit_parameters(
            parameters=updated_parameters
        )
        return ParameterUpdate(
            parameters=updated_parameters,
            statistics_average=StatisticsAverage(
                statistics=[
                    layer_maximization.recentered_statistics(
                        statistics=layer_statistics, updated_layer=updated_layer
                    )
                    for layer_maximization, layer_statistics, updated_layer in zip(
                        self.layer_maximizations(
                            root=self.layer.copy_with_circuit_parameters(
                                parameters=parameters
                            )
                        ),
                        statistics_average.statistics,
                        self.learned_layers(root=updated_root),
                    )
                ],
                updates=statistics_average.updates,
            ),
        )

    def maximized_circuit_parameters(
        self,
        *,
        parameters: list[BackendArray],
        statistics: list[SufficientStatistics],
        rows: BackendArray,
    ) -> list[BackendArray]:
        """
        :param parameters: Arrays in the order of the circuit's parameters, those the
            statistics were computed with.
        :param statistics: The sufficient statistics of every learned layer to maximize.
        :param rows: The number of rows the statistics were counted on, a scalar array.
        :return: The updated parameter arrays, the weights regularized if
            :attr:`entropy_regularization` is set.
        """
        root = self.layer.copy_with_circuit_parameters(parameters=parameters)
        step_size = self.step_size
        if self.step_size_scaling is StepSizeScaling.BY_RELATIVE_FLOW:
            statistics = self.statistics_blended_with_top_down_probabilities(
                parameters=parameters, statistics=statistics, rows=rows
            )
            step_size = 1.0
        if self.entropy_regularization is not None:
            statistics = self.entropy_regularization.regularized_statistics(
                root=root, layers=self.learned_layers(root=root), statistics=statistics
            )
        return [
            parameter
            for layer_maximization, layer_statistics in zip(
                self.layer_maximizations(root=root), statistics
            )
            for parameter in layer_maximization.maximized_parameters(
                statistics=layer_statistics,
                regularization=self.regularization,
                step_size=step_size,
            )
        ]

    def statistics_blended_with_top_down_probabilities(
        self,
        *,
        parameters: list[BackendArray],
        statistics: list[SufficientStatistics],
        rows: BackendArray,
    ) -> list[SufficientStatistics]:
        """
        :param parameters: Arrays in the order of the circuit's parameters.
        :param statistics: The sufficient statistics of every learned layer.
        :param rows: The number of rows they were counted on, a scalar array.
        :return: :attr:`step_size` times the statistics plus one minus it times the
            statistics the circuit's own distribution gives as many rows, weighted by the
            top-down probability of every node (:cite:`liu2025rethinking`, equation 10).
        """
        top_down_statistics = self.statistics_of_log_likelihood(
            parameters=parameters, log_likelihood=self.log_partition_function
        ).statistics
        return [
            counted.scaled(factor=self.step_size).added(
                other=own.scaled(factor=(1.0 - self.step_size) * rows)
            )
            for counted, own in zip(statistics, top_down_statistics)
        ]


# %% training on mini-batches


@dataclass(kw_only=True)
class TensorizedExpectationMaximizationTraining(
    CircuitParameterTraining[LayerType], ABC
):
    """
    Mini-batch training by a :class:`TensorizedExpectationMaximization`: every step
    accumulates the statistics of its batch, and the parameters are updated after
    :attr:`TensorizedExpectationMaximization.batches_per_update` batches.
    """

    batches_per_update: int | None
    """
    The batches after which the parameters are updated, at the end of every epoch if
    ``None``.
    """

    batches_since_update: int = field(default=0, init=False)
    """
    The batches whose statistics were accumulated since the last update.
    """

    @abstractmethod
    def accumulate_statistics(self, *, batch: tuple[BackendArray, ...]) -> BackendArray:
        """
        Add the sufficient statistics of a batch to those since the last update.

        :param batch: The same rows of every training array.
        :return: The negative average log-likelihood of the rows of the batch, a scalar
            array of the backend.
        """
        raise NotImplementedError

    @abstractmethod
    def accumulate_statistics_and_update(
        self, *, batch: tuple[BackendArray, ...]
    ) -> BackendArray:
        """
        Add the sufficient statistics of a batch and update the parameters from all
        statistics since the last update, starting to accumulate anew.

        :param batch: The same rows of every training array.
        :return: The negative average log-likelihood of the rows of the batch before the
            update, a scalar array of the backend.
        """
        raise NotImplementedError

    @abstractmethod
    def update_parameters(self) -> None:
        """
        Update the parameters from the statistics since the last update and start
        accumulating anew.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def accumulated_statistics(self) -> list[SufficientStatistics]:
        """
        :return: The sufficient statistics of every learned layer since the last update.
        """
        raise NotImplementedError

    def statistics_of_every_row(self) -> list[SufficientStatistics]:
        """
        Accumulate the statistics of every batch of one epoch without updating the
        parameters.

        :return: The sufficient statistics of every learned layer on every row.
        """
        for batch in self.mini_batches.batches_of_epoch(
            arguments=self.arguments, random_number_generator=self.row_order_generator
        ):
            self.accumulate_statistics(batch=batch)
        return self.accumulated_statistics

    def count_batch_toward_update(self) -> bool:
        """
        Count one more batch since the last update.

        :return: Whether the parameters are updated after this batch, from which the
            count starts anew.
        """
        self.batches_since_update += 1
        if self.batches_since_update != self.batches_per_update:
            return False
        self.batches_since_update = 0
        return True

    def step_on_batch(self, *, batch: tuple[BackendArray, ...]) -> BackendArray:
        if self.count_batch_toward_update():
            return self.accumulate_statistics_and_update(batch=batch)
        return self.accumulate_statistics(batch=batch)

    def finish_epoch(self, *, average_loss: float) -> None:
        """
        Update the parameters at the end of the epoch for full-batch expectation
        maximization, see :meth:`MiniBatchTraining.finish_epoch`.
        """
        if self.batches_per_update is None:
            self.update_parameters()
            self.batches_since_update = 0
