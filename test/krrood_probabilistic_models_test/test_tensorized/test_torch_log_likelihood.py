"""
Tests for the log-likelihood of a layered circuit with torch parameters, recorded as a
CUDA graph and replayed.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest
from array_api_compat import array_namespace

from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    BlockEdgeMatrix,
)

torch = pytest.importorskip("torch")
torch_log_likelihood = pytest.importorskip(
    "krrood.probabilistic_models.torch_log_likelihood"
)

# %% fixtures


@pytest.fixture
def cuda_device() -> str:
    """
    :return: The CUDA device the test records on; the test is skipped without one.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    return "cuda"


# %% recorded log-likelihood


def test_log_likelihood_on_the_central_processor_is_computed_operation_by_operation(
    mixture_of_products_case,
):
    """
    Without a CUDA device nothing is recorded, and the log-likelihood is that of the
    circuit.
    """
    case = mixture_of_products_case
    namespace = array_namespace(torch.zeros(0))
    circuit = case.circuit(namespace=namespace)
    events = case.events(namespace=namespace)
    log_likelihood = torch_log_likelihood.RecordedLogLikelihood(circuit=circuit)

    result = log_likelihood.log_likelihood(events=events)

    assert not log_likelihood.replays_recorded_computations
    np.testing.assert_allclose(
        result.numpy(), circuit.log_likelihood(events=events).numpy(), rtol=1e-12
    )


def test_replayed_log_likelihood_is_the_log_likelihood_of_the_circuit(
    mixture_of_products_case, cuda_device
):
    """
    After its warm-up calls the log-likelihood is replayed from one recording per shape
    of events, giving the log-likelihood of the circuit for new events of that shape.
    """
    np.random.seed(0)
    case = mixture_of_products_case
    host = case.circuit(namespace=np, edge_matrix_type=BlockEdgeMatrix)
    namespace = array_namespace(torch.zeros(0))
    circuit = host.to_namespace(namespace=namespace, device=cuda_device)
    log_likelihood = torch_log_likelihood.RecordedLogLikelihood(circuit=circuit)
    batches = [
        namespace.asarray(host.sample(number_of_samples=64), device=cuda_device)
        for _ in range(6)
    ]

    results = [log_likelihood.log_likelihood(events=events) for events in batches]

    assert log_likelihood.replays_recorded_computations
    assert list(log_likelihood.recorded_computations) == [batches[0].shape]
    for events, result in zip(batches, results):
        np.testing.assert_allclose(
            result.cpu().numpy(),
            circuit.log_likelihood(events=events).cpu().numpy(),
            rtol=1e-12,
        )
