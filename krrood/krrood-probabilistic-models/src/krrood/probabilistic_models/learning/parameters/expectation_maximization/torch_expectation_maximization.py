"""
Expectation maximization of the parameters of a layered circuit with torch: autograd
gives the statistics of a batch, which accumulate in place so that a step can be
recorded as a CUDA graph.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import torch
from typing_extensions import Callable

from krrood.probabilistic_models.learning.parameters.circuit_parameter_learning import (
    LayerType,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.tensorized_expectation_maximization import (
    LogLikelihoodStatistics,
    StatisticsAverage,
    TensorizedExpectationMaximization,
    TensorizedExpectationMaximizationTraining,
)
from krrood.probabilistic_models.learning.parameters.torch_circuit_parameter_learning import (
    TorchCircuitParameterLearning,
    TorchCircuitParameterTraining,
)
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    MiniBatches,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.layer_maximization import (
    SufficientStatistics,
)

# %% expectation maximization


@dataclass(kw_only=True)
class TorchExpectationMaximization(
    TensorizedExpectationMaximization[LayerType],
    TorchCircuitParameterLearning[LayerType],
):
    """
    Expectation maximization with torch, one autograd pass per batch.
    """

    def zero_node_counts(self) -> list[torch.Tensor]:
        return [
            torch.zeros(
                layer.number_of_nodes,
                dtype=self.parameters[0].dtype,
                device=self.parameters[0].device,
            )
            for layer in self.learned_layers(root=self.layer)
        ]

    def statistics_of_log_likelihood(
        self,
        *,
        parameters: list[torch.Tensor],
        log_likelihood: Callable[..., torch.Tensor],
    ) -> LogLikelihoodStatistics:
        """
        One autograd pass, also inside :func:`torch.no_grad`, see
        :meth:`TensorizedExpectationMaximization.statistics_of_log_likelihood`.
        """
        with torch.enable_grad():
            differentiated = [
                parameter.detach().requires_grad_() for parameter in parameters
            ]
            node_offsets = [
                counts.requires_grad_() for counts in self.zero_node_counts()
            ]
            total = log_likelihood(parameters=differentiated, node_offsets=node_offsets)
            # a pass that never reads a parameter, such as that of the partition
            # function for the parameters of input layers, has a zero gradient by it
            gradients = torch.autograd.grad(
                total,
                differentiated + node_offsets,
                allow_unused=True,
                materialize_grads=True,
            )
        with torch.no_grad():
            return LogLikelihoodStatistics(
                total_log_likelihood=total.detach(),
                statistics=self.statistics_from_gradients(
                    parameters=[parameter.detach() for parameter in parameters],
                    parameter_gradients=list(gradients[: len(parameters)]),
                    node_counts=list(gradients[len(parameters) :]),
                ),
            )

    def compute_step_without_update(self, *, batch: tuple[torch.Tensor, ...]) -> None:
        [data] = batch
        self.batch_statistics(parameters=self.parameters, data=data)

    def start_training(
        self,
        *,
        arguments: tuple[torch.Tensor, ...],
        mini_batches: MiniBatches,
    ) -> TorchExpectationMaximizationTraining[LayerType]:
        return TorchExpectationMaximizationTraining(
            arguments=arguments,
            mini_batches=mini_batches,
            batches_per_update=self.batches_per_update,
            replays_recorded_steps=self.replays_recorded_steps,
            learning=self,
        )


# %% training on mini-batches


@dataclass(kw_only=True)
class TorchExpectationMaximizationTraining(
    TensorizedExpectationMaximizationTraining[LayerType],
    TorchCircuitParameterTraining[LayerType],
):
    """
    Mini-batch training by :class:`TorchExpectationMaximization`, its statistics and
    parameters updated in place.
    """

    learning: TorchExpectationMaximization[LayerType]
    """
    The expectation maximization whose parameters are updated.
    """

    statistics: list[SufficientStatistics] = field(init=False)
    """
    The sufficient statistics of every learned layer since the last update.
    """

    rows_since_update: torch.Tensor = field(init=False)
    """
    The number of rows the statistics were counted on, a scalar tensor.
    """

    statistics_average: StatisticsAverage | None = field(init=False)
    """
    The running average of the statistics of the updates so far, ``None`` without
    momentum.
    """

    def __post_init__(self) -> None:
        """
        Start without statistics.
        """
        parameters = [parameter.detach() for parameter in self.learning.parameters]
        with torch.no_grad():
            self.statistics = self.learning.zero_statistics(parameters=parameters)
            self.statistics_average = self.learning.zero_statistics_average(
                parameters=parameters
            )
        self.rows_since_update = torch.zeros(
            (), dtype=parameters[0].dtype, device=parameters[0].device
        )

    @property
    def accumulated_statistics(self) -> list[SufficientStatistics]:
        return self.statistics

    def take_step(self, *, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """
        :param batch: The same rows of every training array.
        :return: The loss of the batch, whose statistics are added to
            :attr:`statistics`.
        """
        [data] = batch
        batch_statistics = self.learning.batch_statistics(
            parameters=self.learning.parameters, data=data
        )
        with torch.no_grad():
            for accumulated, added in zip(self.statistics, batch_statistics.statistics):
                for accumulated_array, added_array in zip(
                    accumulated.arrays, added.arrays
                ):
                    accumulated_array.add_(added_array)
            self.rows_since_update.add_(data.shape[0])
        return -batch_statistics.total_log_likelihood / data.shape[0]

    def take_step_and_update(self, *, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """
        :param batch: The same rows of every training array.
        :return: The loss of :meth:`take_step` on the batch, after which the parameters
            are updated.
        """
        loss = self.take_step(batch=batch)
        self.update_parameters()
        return loss

    def accumulate_statistics(self, *, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return self.take_step_or_replay(step=self.take_step, batch=batch)

    def accumulate_statistics_and_update(
        self, *, batch: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        return self.take_step_or_replay(step=self.take_step_and_update, batch=batch)

    def update_parameters(self) -> None:
        parameters = self.learning.parameters
        with torch.no_grad():
            update = self.learning.parameter_update(
                parameters=[parameter.detach() for parameter in parameters],
                statistics=self.statistics,
                rows=self.rows_since_update,
                statistics_average=self.statistics_average,
            )
            for parameter, updated in zip(parameters, update.parameters):
                parameter.copy_(updated)
            if self.statistics_average is not None:
                self.copy_statistics_average(source=update.statistics_average)
            for statistics in self.statistics:
                for array in statistics.arrays:
                    array.zero_()
            self.rows_since_update.zero_()

    def copy_statistics_average(self, *, source: StatisticsAverage) -> None:
        """
        Overwrite :attr:`statistics_average` in place, so that a recorded step keeps
        reading and writing the same memory.

        :param source: The average after an update.
        """
        for own, new in zip(self.statistics_average.statistics, source.statistics):
            for own_array, new_array in zip(own.arrays, new.arrays):
                own_array.copy_(new_array)
        self.statistics_average.updates.copy_(source.updates)
