"""
The log-likelihood of a layered circuit with torch parameters on a CUDA device, recorded
as a CUDA graph for every shape of events and replayed.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field
from functools import cached_property

import torch

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    SampleArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.torch_recorded_computation import (
    RecordedComputation,
)

# %% recorded log-likelihood


@dataclass(kw_only=True)
class RecordedLogLikelihood:
    """
    :meth:`LayeredProbabilisticCircuit.log_likelihood` of a circuit with torch
    parameters, without gradients, replayed from a CUDA graph for every shape of events
    where :attr:`replays_recorded_computations`.

    .. warning::
        A recording reads the parameter tensors the circuit had when it was recorded: it
        sees them updated in place, but not replaced by other tensors.
    """

    circuit: LayeredProbabilisticCircuit
    """
    The circuit, with torch parameters.
    """

    recorded_computations: dict[torch.Size, RecordedComputation] = field(
        default_factory=dict, init=False
    )
    """
    The log-likelihood of events of every shape.
    """

    @cached_property
    def replays_recorded_computations(self) -> bool:
        """
        Whether the log-likelihood is recorded and replayed, which needs parameters on a
        CUDA device and a circuit whose every layer computes without host copies.
        """
        return self.circuit.parameters[0].is_cuda and all(
            layer.trains_without_host_copies for layer in self.circuit.root.all_layers()
        )

    def log_likelihood(self, *, events: SampleArray) -> torch.Tensor:
        """
        :param events: Events as the circuit reads them, on the device of its
            parameters.
        :return: The log-likelihood of every event under the circuit.
        """
        if not self.replays_recorded_computations:
            return self.log_likelihood_of_arguments(arguments=(events,))
        if events.shape not in self.recorded_computations:
            self.recorded_computations[events.shape] = RecordedComputation()
        return self.recorded_computations[events.shape].compute(
            computation=self.log_likelihood_of_arguments, arguments=(events,)
        )

    def log_likelihood_of_arguments(
        self, *, arguments: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """
        :param arguments: The events alone.
        :return: The log-likelihood of every event, computed operation by operation.
        """
        [events] = arguments
        with torch.no_grad():
            return self.circuit.log_likelihood(events=events)
