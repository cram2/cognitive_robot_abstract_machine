"""
The log-likelihood of many rows, computed in chunks so that its memory stays bounded.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass
from functools import cached_property

import jax
import numpy as np
from array_api_compat import array_namespace, device, is_jax_array

from krrood.probabilistic_models.jax_log_likelihood import CompiledLogLikelihood
from krrood.probabilistic_models.probabilistic_circuit.tensorized.has_parameter_arrays import (
    HasParameterArrays,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)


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

    @cached_property
    def compiled_log_likelihood(self) -> CompiledLogLikelihood | None:
        """
        The compiled log-likelihood of a circuit with jax parameters, ``None`` for any
        other backend.
        """
        if not is_jax_array(self.circuit.parameters[0]):
            return None
        return CompiledLogLikelihood(circuit=self.circuit)

    def compute_log_likelihoods(self, *, rows: np.ndarray) -> np.ndarray:
        """
        :param rows: Rows whose symbolic values are hashes of domain elements.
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
            computes them with :attr:`compiled_log_likelihood`, on the chunk padded to
            :attr:`chunk_rows` rows so that every chunk reuses one compiled program.
        """
        parameter = self.circuit.parameters[0]
        encoded = self.circuit.encoded(events=chunk)
        if self.compiled_log_likelihood is None:
            data = array_namespace(parameter).asarray(
                encoded, dtype=parameter.dtype, device=device(parameter)
            )
            return np.asarray(
                HasParameterArrays.host_copy(
                    array=self.circuit.root.log_likelihood_of_nodes(events=data)[:, 0]
                )
            )
        padded = np.pad(encoded, ((0, self.chunk_rows - len(chunk)), (0, 0)), "edge")
        data = jax.device_put(padded.astype(parameter.dtype), device(parameter))
        log_likelihoods = self.compiled_log_likelihood.log_likelihood(
            encoded_events=data
        )
        return np.asarray(log_likelihoods)[: len(chunk)]
