"""
Tests for the parameter arrays of a layered circuit as one flat list: copying a circuit
with other arrays, converting it to another array backend, the queries that need numpy
parameters, and training it by gradient descent.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import typing_extensions
from array_api_compat import array_namespace
from scipy.special import logsumexp
from typing_extensions import Any

from krrood.probabilistic_models.learning.parameters.gradient_descent.gradient_descent import (
    AverageNegativeLogLikelihood,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.jax_gradient_descent import (
    JaxGradientDescent,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.exceptions import (
    HostOnlyQueryError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.has_parameter_arrays import (
    HasParameterArrays,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.discrete_layer import (
    SymbolicLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.gaussian_layer import (
    GaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table import (
    DenseProbabilityTable,
)

from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)


# %% the parameters as one list


def parameters_shifted(
    circuit: LayeredProbabilisticCircuit, layer_type: type, shift: float
) -> list[np.ndarray]:
    """
    :param circuit: A circuit with numpy parameters.
    :param layer_type: The type of layer whose first parameter array is shifted.
    :param shift: The amount to add to that array.
    :return: The parameters of the circuit, the first array of every layer of that type
        shifted.
    """
    return [
        parameter + shift if isinstance(layer, layer_type) and index == 0 else parameter
        for layer in circuit.root.all_layers()
        for index, parameter in enumerate(layer.parameters)
    ]


def test_circuit_parameters_hold_the_parameters_of_every_layer_once(
    mixture_of_products_case,
):
    """
    The parameters of a circuit are those of its layers, a layer that several parents
    share counted once.
    """
    circuit = mixture_of_products_case.circuit(np)
    assert len(circuit.parameters) == sum(
        len(layer.parameters) for layer in circuit.layers
    )


def test_a_copy_with_other_parameters_keeps_shared_layers_shared(
    mixture_of_products_case,
):
    """
    Copying a circuit with other parameters copies every layer once, so the product
    layer both sum layers point to stays one layer.
    """
    circuit = mixture_of_products_case.circuit(np)
    copy = circuit.copy_with_parameters(parameters=circuit.parameters)
    mixtures, products = copy.root.child_layers
    assert mixtures.child_layers[0] is products
    assert products is not circuit.root.child_layers[1]


def test_a_copy_with_scaled_weights_answers_with_the_new_weights(
    mixture_of_products_case,
):
    """
    A copy whose log weights are all shifted by one constant has the same log-
    likelihood, since the weights are normalized per node, while a copy with moved
    locations does not.
    """
    case = mixture_of_products_case
    circuit = case.circuit(np)
    np.testing.assert_allclose(
        circuit.copy_with_parameters(
            parameters=parameters_shifted(circuit, SumLayer, 2.0)
        ).log_likelihood(events=case.events(np)),
        circuit.log_likelihood(events=case.events(np)),
        rtol=1e-12,
    )
    assert not np.allclose(
        circuit.copy_with_parameters(
            parameters=parameters_shifted(circuit, GaussianLayer, 1.0)
        ).log_likelihood(events=case.events(np)),
        circuit.log_likelihood(events=case.events(np)),
    )


# %% conversion between backends


def test_converting_to_jax_and_back_keeps_the_log_likelihood(mixture_of_products_case):
    """
    A circuit converted to jax answers like the numpy circuit, and converted back it has
    numpy parameters again.
    """
    case = mixture_of_products_case
    circuit = case.circuit(np)
    with jax.enable_x64(True):
        on_jax = circuit.to_namespace(jnp)
        assert all(isinstance(parameter, jax.Array) for parameter in on_jax.parameters)
        np.testing.assert_allclose(
            np.asarray(on_jax.log_likelihood(events=case.events(jnp))),
            circuit.log_likelihood(events=case.events(np)),
            rtol=1e-12,
        )
        back = on_jax.to_namespace(np)
    assert all(isinstance(parameter, np.ndarray) for parameter in back.parameters)
    np.testing.assert_allclose(
        back.log_likelihood(events=case.events(np)),
        circuit.log_likelihood(events=case.events(np)),
        rtol=1e-12,
    )


def test_a_circuit_in_single_precision_computes_in_single_precision(
    mixture_of_products_case,
):
    """
    The numeric queries of a circuit compute in the floating point type of its
    parameters.
    """
    case = mixture_of_products_case
    circuit = case.circuit(np)
    single = circuit.to_namespace(np, floating_point_type=np.float32)
    result = single.log_likelihood(events=case.events(np))
    assert result.dtype == np.float32
    np.testing.assert_allclose(
        result, circuit.log_likelihood(events=case.events(np)), rtol=1e-5
    )


# %% host only queries


@pytest.mark.parametrize(
    "query",
    [
        lambda circuit: circuit.sample(3),
        lambda circuit: circuit.support,
        lambda circuit: circuit.simplify(),
    ],
    ids=["sample", "support", "simplify"],
)
def test_a_structural_query_of_a_jax_circuit_raises(mixture_of_products_case, query):
    """
    Structural queries and sampling need numpy parameters.
    """
    with jax.enable_x64(True):
        circuit = mixture_of_products_case.circuit(jnp)
        with pytest.raises(HostOnlyQueryError):
            query(circuit)


# %% projection onto valid parameters


def test_projected_gaussian_scales_are_at_least_the_minimum_scale():
    """
    Projecting the parameters of a Gaussian layer raises every scale below the minimum
    to the minimum and leaves the locations alone.
    """
    layer = GaussianLayer(
        np.zeros(2, dtype=np.int64), np.array([0.0, 1.0]), np.log([1.0, 2.0])
    )
    location, log_scale = layer.projected_parameters(
        parameters=[np.array([0.5, -0.5]), np.log([1e-6, 0.5])]
    )
    np.testing.assert_array_equal(location, [0.5, -0.5])
    np.testing.assert_allclose(np.exp(log_scale), [GaussianLayer.minimum_scale, 0.5])


def test_projected_log_probabilities_are_normalized_per_node():
    """
    Projecting the log-probabilities of a dense table normalizes them per node.
    """
    table = DenseProbabilityTable(np.log(np.array([[0.2, 0.8], [0.5, 0.5]])))
    (log_probabilities,) = table.projected_parameters(
        parameters=[np.log(np.array([[1.0, 3.0], [2.0, 2.0]]))]
    )
    np.testing.assert_allclose(
        logsumexp(log_probabilities, axis=1), [0.0, 0.0], atol=1e-12
    )
    np.testing.assert_allclose(np.exp(log_probabilities), [[0.25, 0.75], [0.5, 0.5]])


def test_projection_keeps_a_node_without_probability_mass_impossible():
    """
    A node whose log-probabilities are all ``-inf`` stays impossible under projection
    instead of becoming nan, and the other nodes are still normalized.
    """
    table = DenseProbabilityTable(np.log(np.array([[0.2, 0.8], [0.5, 0.5]])))
    with np.errstate(divide="ignore"):
        log_probabilities = np.log(np.array([[1.0, 3.0], [0.0, 0.0]]))
    (projected,) = table.projected_parameters(parameters=[log_probabilities])
    np.testing.assert_array_equal(projected[1], [-np.inf, -np.inf])
    np.testing.assert_allclose(np.exp(projected[0]), [0.25, 0.75])


# %% training


@pytest.fixture
def minimum_improvement() -> float:
    """
    How much the average log-likelihood of the data must rise through training for the
    trained circuit to count as sufficiently more likely than the one it started from.
    """
    return 0.1


def test_training_a_jax_circuit_raises_the_log_likelihood_of_its_data(
    mixture_of_products_case, minimum_improvement
):
    """
    Maximizing the likelihood of data sampled from a circuit, starting from a circuit
    with moved locations, raises the average log-likelihood of the data.
    """
    case = mixture_of_products_case
    np.random.seed(0)
    data = case.circuit(np).sample(500)
    start = case.circuit(np)
    moved = parameters_shifted(start, GaussianLayer, 1.5)
    with jax.enable_x64(True):
        circuit = start.copy_with_parameters(parameters=moved).to_namespace(jnp)
        before = float(jnp.mean(circuit.log_likelihood(events=jnp.asarray(data))))
        trained_root = JaxGradientDescent(
            layer=circuit.root,
            loss=AverageNegativeLogLikelihood(),
            optimizer=optax.adam(5e-2),
        ).minimize(jnp.asarray(data), epochs=200)
        after = float(
            jnp.mean(
                trained_root.log_likelihood_of_nodes(events=jnp.asarray(data))[:, 0]
            )
        )
    assert after > before + minimum_improvement


def test_training_a_torch_circuit_raises_the_log_likelihood_of_its_data(
    mixture_of_products_case, minimum_improvement
):
    """
    Maximizing the likelihood of data sampled from a circuit with torch, starting from a
    circuit with moved locations, raises the average log-likelihood of the data and
    keeps every Gaussian scale at least the minimum scale.
    """
    torch = pytest.importorskip("torch")
    torch_gradient_descent = pytest.importorskip(
        "krrood.probabilistic_models.learning.parameters.gradient_descent.torch_gradient_descent"
    )

    case = mixture_of_products_case
    np.random.seed(0)
    data = case.circuit(np).sample(500)
    start = case.circuit(np)
    namespace = array_namespace(torch.zeros(0))
    circuit = start.copy_with_parameters(
        parameters=parameters_shifted(start, GaussianLayer, 1.5)
    ).to_namespace(namespace)
    events = namespace.asarray(data)
    before = float(circuit.log_likelihood(events=events).mean())
    trained_root = torch_gradient_descent.TorchGradientDescent(
        layer=circuit.root, loss=AverageNegativeLogLikelihood(), learning_rate=5e-2
    ).minimize(events, epochs=200)
    after = float(trained_root.log_likelihood_of_nodes(events=events)[:, 0].mean())
    assert after > before + minimum_improvement
    assert all(
        float(layer.scale.min()) >= GaussianLayer.minimum_scale
        for layer in trained_root.all_layers()
        if isinstance(layer, GaussianLayer)
    )


def test_training_a_categorical_layer_learns_the_frequencies_of_its_data():
    """
    Gradient descent with Adam moves a uniform categorical layer to the frequencies of
    the states in its data.
    """
    frequencies = np.array([0.2, 0.8])
    data = np.repeat([[0.0], [1.0]], (frequencies * 100).astype(int), axis=0)
    with jax.enable_x64(True):
        layer = SymbolicLayer(
            np.zeros(1, dtype=np.int64),
            np.arange(2),
            DenseProbabilityTable(jnp.log(jnp.full((1, 2), 0.5))),
        )
        trained = JaxGradientDescent(
            layer=layer, loss=AverageNegativeLogLikelihood(), optimizer=optax.adam(5e-2)
        ).minimize(jnp.asarray(data), epochs=300)
        probabilities = np.exp(np.asarray(trained.table.log_probabilities))
    np.testing.assert_allclose(probabilities, [frequencies], atol=1e-2)


def test_training_a_gaussian_layer_learns_the_spread_of_its_data():
    """
    Gradient descent with Adam moves a Gaussian layer to the standard deviation of data
    ten times wider than its initial scale.
    """
    data = np.random.default_rng(0).normal(loc=0.0, scale=10.0, size=(1000, 1))
    with jax.enable_x64(True):
        layer = GaussianLayer(np.zeros(1, dtype=np.int64), jnp.zeros(1), jnp.zeros(1))
        trained = JaxGradientDescent(
            layer=layer, loss=AverageNegativeLogLikelihood(), optimizer=optax.adam(5e-2)
        ).minimize(jnp.asarray(data), epochs=500)
        scale = np.asarray(trained.scale)
    np.testing.assert_allclose(scale, [data.std()], rtol=2e-2)


def test_training_with_weight_decay_keeps_zero_probability_weights(
    mixture_of_products_case,
):
    """
    A log weight of ``-inf`` stays ``-inf`` through gradient descent with weight decay,
    which would otherwise turn it into nan, and every other parameter stays finite.
    """
    case = mixture_of_products_case
    np.random.seed(0)
    data = case.circuit(np).sample(200)
    start = case.circuit(np)
    parameters = [
        np.where(np.arange(len(parameter)) == 0, -np.inf, parameter)
        if isinstance(layer, SumLayer) and layer is start.root
        else parameter
        for layer in start.root.all_layers()
        for parameter in layer.parameters
    ]
    with jax.enable_x64(True):
        circuit = start.copy_with_parameters(parameters=parameters).to_namespace(jnp)
        trained = JaxGradientDescent(
            layer=circuit.root,
            loss=AverageNegativeLogLikelihood(),
            optimizer=optax.adamw(1e-2),
        ).minimize(jnp.asarray(data), epochs=20)
        root_log_weights, *others = trained.circuit_parameters
    assert float(root_log_weights[0]) == -np.inf
    assert bool(jnp.all(jnp.isfinite(root_log_weights[1:])))
    assert all(bool(jnp.all(jnp.isfinite(parameter))) for parameter in others)


# %% typing


def test_parameter_arrays_and_gradient_descent_name_their_types():
    """
    The parameter arrays of a part are typed by their array type and the trained root by
    its layer type.
    """
    assert typing_extensions.get_args(HasParameterArrays[jax.Array]) == (jax.Array, Any)
    assert typing_extensions.get_args(HasParameterArrays[np.ndarray, np.dtype]) == (
        np.ndarray,
        np.dtype,
    )
    assert typing_extensions.get_args(JaxGradientDescent[Layer]) == (Layer,)
