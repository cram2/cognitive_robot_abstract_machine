"""
Tests of the chunked log-likelihood evaluation of the circuit learning benchmark.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
import pytest
from krrood_compute_resources.memory import DeviceMemory
from krrood.random_events.variable import Continuous
from sortedcontainers import SortedSet

from experiments.circuit_learning.evaluation import ChunkedLogLikelihoodEvaluation
from experiments.circuit_learning.exceptions import ChunkTooLargeForMemoryError
from krrood.probabilistic_models.learning.structure.region_graph.region_graph import (
    RegionGraph,
)

# %% mimics


@dataclass(kw_only=True)
class FixedFreeMemory(DeviceMemory):
    """
    Device memory with a fixed number of free bytes.
    """

    free: int
    """
    The bytes reported free.
    """

    def free_bytes(self) -> int:
        return self.free


@pytest.fixture
def jax_circuit():
    """
    :return: A random circuit over four continuous variables, with jax parameters.
    """
    variables = SortedSet([Continuous(name=f"x{index}") for index in range(4)])
    return (
        RegionGraph(variables=variables, depth=1, repetitions=2)
        .create_random_region_graph()
        .to_probabilistic_circuit(input_units=2, sum_units=2)
        .to_namespace(namespace=jnp)
    )


# %% jax circuits


def test_chunked_log_likelihoods_of_a_jax_circuit_are_those_of_its_host_circuit():
    """
    A jax circuit evaluated in chunks, the last one shorter, gives every row the log-
    likelihood its numpy circuit gives it.
    """
    variables = SortedSet([Continuous(name=f"x{index}") for index in range(4)])
    host = (
        RegionGraph(variables=variables, depth=1, repetitions=2)
        .create_random_region_graph()
        .to_probabilistic_circuit(input_units=2, sum_units=2)
    )
    rows = np.random.default_rng(0).normal(size=(10, 4))
    evaluation = ChunkedLogLikelihoodEvaluation(
        circuit=host.to_namespace(namespace=jnp), chunk_rows=4
    )
    np.testing.assert_allclose(
        evaluation.compute_log_likelihoods(rows=rows),
        host.log_likelihood(events=rows),
        rtol=1e-5,
    )


# %% chunks fitting in memory


def test_chunks_have_the_rows_whose_measured_memory_fits(jax_circuit):
    """
    The chunks have as many rows as the free memory holds at the bytes per row that a
    chunk of the probe rows needs.
    """
    rows = np.random.default_rng(0).normal(size=(64, 4))
    probe = ChunkedLogLikelihoodEvaluation(circuit=jax_circuit, chunk_rows=8)
    bytes_per_row = probe.chunk_bytes(chunk=rows[:8]) / 8

    evaluation = ChunkedLogLikelihoodEvaluation.fitting_in_memory(
        circuit=jax_circuit,
        memory=FixedFreeMemory(free=int(10.5 * bytes_per_row)),
        rows=rows,
        probe_rows=8,
    )

    assert evaluation.chunk_rows == 10


def test_chunks_have_at_most_the_default_rows(jax_circuit):
    """
    However much memory is free, a chunk has at most the default number of rows.
    """
    evaluation = ChunkedLogLikelihoodEvaluation.fitting_in_memory(
        circuit=jax_circuit,
        memory=FixedFreeMemory(free=2**62),
        rows=np.random.default_rng(0).normal(size=(64, 4)),
        probe_rows=8,
    )

    assert evaluation.chunk_rows == ChunkedLogLikelihoodEvaluation.chunk_rows


def test_a_memory_without_room_for_one_row_is_refused(jax_circuit):
    """
    If not even one row fits in the free memory, no evaluation is made.
    """
    with pytest.raises(ChunkTooLargeForMemoryError):
        ChunkedLogLikelihoodEvaluation.fitting_in_memory(
            circuit=jax_circuit,
            memory=FixedFreeMemory(free=1),
            rows=np.random.default_rng(0).normal(size=(64, 4)),
            probe_rows=8,
        )
