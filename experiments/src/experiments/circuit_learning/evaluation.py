"""
The log-likelihood of many rows, computed in chunks so that its memory stays bounded.
"""

from __future__ import annotations

# %% imports
import math
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property

import jax
import numpy as np
from array_api_compat import array_namespace, device, is_jax_array, is_torch_array
from krrood_compute_resources.memory import (
    DeviceMemory,
    HostMemory,
    PeakTrackingMemory,
)
from krrood_compute_resources.torch_memory import TorchDeviceMemory
from typing_extensions import TYPE_CHECKING, Self

from experiments.circuit_learning.exceptions import ChunkTooLargeForMemoryError

from krrood.probabilistic_models.jax_log_likelihood import CompiledLogLikelihood
from krrood.probabilistic_models.torch_log_likelihood import RecordedLogLikelihood
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    HostSampleArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.has_parameter_arrays import (
    HasParameterArrays,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)

if TYPE_CHECKING:
    import torch


# %% padding


class PaddingMode(StrEnum):
    """
    How :func:`numpy.pad` fills the rows it adds, named as numpy names its modes.
    """

    EDGE = "edge"
    """
    Every added row repeats the last row.
    """


# %% evaluation


@dataclass(kw_only=True)
class ChunkedLogLikelihoodEvaluation:
    """
    Computes the log-likelihood of many rows in chunks, in the setting of the circuit.
    """

    circuit: LayeredProbabilisticCircuit
    """
    The circuit, of any backend.
    """

    chunk_rows: int = 4096
    """
    The number of rows evaluated at once.
    """

    @classmethod
    def fitting_in_memory(
        cls,
        *,
        circuit: LayeredProbabilisticCircuit,
        memory: DeviceMemory,
        rows: HostSampleArray,
        probe_rows: int = 256,
    ) -> Self:
        """
        :param circuit: The circuit, of any backend.
        :param memory: The memory of the device the circuit computes on.
        :param rows: Rows like those that will be evaluated, of which the first are
            evaluated once to measure the memory a chunk needs.
        :param probe_rows: The rows of the chunk the memory is measured on.
        :return: The evaluation whose chunks fit in the free memory, counting all the
            memory of the measured chunk as growing with its rows, and have at most the
            default :attr:`chunk_rows`.
        :raises ChunkTooLargeForMemoryError: If not even one row fits.
        """
        probe = cls(circuit=circuit, chunk_rows=min(probe_rows, len(rows)))
        if probe.chunk_rows == 0:
            return cls(circuit=circuit)
        bytes_per_row = (
            probe.chunk_bytes(chunk=rows[: probe.chunk_rows]) / probe.chunk_rows
        )
        if bytes_per_row <= 0:
            return cls(circuit=circuit)
        free_bytes = memory.free_bytes()
        rows_fitting = math.floor(free_bytes / bytes_per_row)
        if rows_fitting < 1:
            raise ChunkTooLargeForMemoryError(
                free_bytes=free_bytes, bytes_per_row=bytes_per_row
            )
        return cls(circuit=circuit, chunk_rows=min(rows_fitting, cls.chunk_rows))

    def chunk_bytes(self, *, chunk: HostSampleArray) -> int:
        """
        :param chunk: At most :attr:`chunk_rows` rows.
        :return: The memory the log-likelihood of the chunk allocates beyond what is in
            use: as XLA reports it for a circuit with jax parameters, else the peak
            memory of the device while it is computed.
        """
        if self.compiled_log_likelihood is not None:
            padded = self.padded_jax_chunk(chunk=chunk)
            analysis = (
                self.compiled_log_likelihood.compiled.lower(
                    parameters=self.circuit.root.circuit_parameters, events=padded
                )
                .compile()
                .memory_analysis()
            )
            return (
                padded.nbytes
                + analysis.temp_size_in_bytes
                + analysis.output_size_in_bytes
                - analysis.alias_size_in_bytes
            )
        memory = self.peak_tracking_memory()
        in_use = memory.in_use_bytes()
        memory.reset_peak()
        self.compute_chunk_log_likelihoods(chunk=chunk)
        return memory.peak_bytes() - in_use

    def peak_tracking_memory(self) -> PeakTrackingMemory:
        """
        :return: The memory of the device the circuit's parameters are on.
        """
        parameter = self.circuit.parameters[0]
        if is_torch_array(parameter) and parameter.is_cuda:
            return TorchDeviceMemory(device=parameter.device)
        return HostMemory()

    @cached_property
    def compiled_log_likelihood(self) -> CompiledLogLikelihood | None:
        """
        The compiled log-likelihood of a circuit with jax parameters, ``None`` for any
        other backend.
        """
        if not is_jax_array(self.circuit.parameters[0]):
            return None
        return CompiledLogLikelihood(circuit=self.circuit)

    @cached_property
    def recorded_log_likelihood(self) -> RecordedLogLikelihood | None:
        """
        The log-likelihood of a circuit with torch parameters, replayed from a CUDA
        graph where it can be, ``None`` for any other backend.
        """
        if not is_torch_array(self.circuit.parameters[0]):
            return None
        return RecordedLogLikelihood(circuit=self.circuit)

    def compute_log_likelihoods(self, *, rows: np.ndarray) -> np.ndarray:
        """
        :param rows: Rows whose symbolic values are positions in the domain.
        :return: The log-likelihood of every row, on the host.
        """
        return np.concatenate(
            [
                self.compute_chunk_log_likelihoods(
                    chunk=rows[start : start + self.chunk_rows]
                )
                for start in range(0, len(rows), self.chunk_rows)
            ]
        )

    def compute_chunk_log_likelihoods(self, *, chunk: np.ndarray) -> np.ndarray:
        """
        :param chunk: At most :attr:`chunk_rows` rows.
        :return: Their log-likelihoods, on the host. A circuit with jax parameters
            computes them with :attr:`compiled_log_likelihood` and one with torch
            parameters with :attr:`recorded_log_likelihood`, on the chunk padded to
            :attr:`chunk_rows` rows so that every chunk reuses one program.
        """
        if self.compiled_log_likelihood is not None:
            log_likelihoods = self.compiled_log_likelihood.log_likelihood(
                events=self.padded_jax_chunk(chunk=chunk)
            )
        elif self.recorded_log_likelihood is not None:
            log_likelihoods = self.recorded_log_likelihood.log_likelihood(
                events=self.padded_torch_chunk(chunk=chunk)
            )
        else:
            parameter = self.circuit.parameters[0]
            return np.asarray(
                self.circuit.log_likelihood(
                    events=np.asarray(chunk, dtype=parameter.dtype)
                )
            )
        return np.asarray(HasParameterArrays.host_copy(array=log_likelihoods))[
            : len(chunk)
        ]

    def padded_rows(self, *, chunk: HostSampleArray) -> HostSampleArray:
        """
        :param chunk: At most :attr:`chunk_rows` rows.
        :return: The chunk with its last row repeated up to :attr:`chunk_rows` rows.
        """
        return np.pad(
            chunk,
            pad_width=((0, self.chunk_rows - len(chunk)), (0, 0)),
            mode=PaddingMode.EDGE,
        )

    def padded_torch_chunk(self, *, chunk: HostSampleArray) -> torch.Tensor:
        """
        :param chunk: At most :attr:`chunk_rows` rows.
        :return: The chunk on the device of the circuit's torch parameters, as
            :meth:`padded_rows` if the log-likelihood is replayed from a recording.
        """
        parameter = self.circuit.parameters[0]
        if self.recorded_log_likelihood.replays_recorded_computations:
            chunk = self.padded_rows(chunk=chunk)
        return array_namespace(parameter).asarray(
            chunk, dtype=parameter.dtype, device=device(parameter)
        )

    def padded_jax_chunk(self, *, chunk: HostSampleArray) -> jax.Array:
        """
        :param chunk: At most :attr:`chunk_rows` rows.
        :return: :meth:`padded_rows` on the device of the circuit's jax parameters.
        """
        parameter = self.circuit.parameters[0]
        return jax.device_put(
            self.padded_rows(chunk=chunk).astype(parameter.dtype), device(parameter)
        )
