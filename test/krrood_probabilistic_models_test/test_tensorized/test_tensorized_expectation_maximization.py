"""
Tests for expectation maximization of layered circuits with jax and torch: it learns the
parameters the host expectation maximization learns, on every type of edge matrix, and
blends its updates on mini-batches with a step size, uniform or scaled by the flow of
every node relative to its top-down probability, of statistics averaged with momentum.
"""

from __future__ import annotations

# %% imports
import copy
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence
import pytest
from array_api_compat import array_namespace
from krrood.random_events.set import Set
from krrood.random_events.variable import Continuous, Symbolic
from krrood.probabilistic_models.distributions.gaussian import GaussianDistribution
from sortedcontainers import SortedSet
from typing_extensions import Any

from krrood.probabilistic_models.adapters.circuit_representations import (
    CircuitRepresentations,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.exceptions import (
    MomentumOutOfRangeError,
    UnsupportedLayerError,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.expectation_maximization import (
    ExpectationMaximization,
    LearnableUnits,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.jax_expectation_maximization import (
    JaxExpectationMaximization,
)
from krrood.probabilistic_models.learning.structure.region_graph.region_graph import (
    RegionGraph,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.layer_maximization import (
    EdgeCounts,
    GaussianStatistics,
    StateCounts,
    SufficientStatistics,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.tensorized_expectation_maximization import (
    StatisticsAverage,
    StatisticsMomentum,
    StepSizeScaling,
    TensorizedExpectationMaximization,
)
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
    MiniBatches,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    LeafUnit,
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    leaf,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.has_parameter_arrays import (
    HasParameterArrays,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    BlockEdgeMatrix,
    EdgeMatrix,
    RowReduction,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.discrete_layer import (
    DiscreteLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.gaussian_layer import (
    GaussianLayer,
    TruncatedGaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)

from ..test_region_graphs.test_region_graph import continuous_variables
from .test_inner_layers_on_array_backends import MixtureOfProductsCase

# %% circuits and rows


@dataclass(kw_only=True)
class RandomSumProductNetworkCase:
    """
    A small RAT-SPN on the host and its training rows.
    """

    host: ProbabilisticCircuit
    """
    The circuit as rustworkx units, which the host expectation maximization learns.
    """

    rows: np.ndarray
    """
    The training rows, columns ordered like the variables of the circuit.
    """

    def layered(
        self,
        *,
        host: ProbabilisticCircuit,
        namespace: ModuleType,
        edge_matrix_type: type[EdgeMatrix],
    ) -> LayeredProbabilisticCircuit:
        """
        :param host: The circuit as rustworkx units, :attr:`host` or a learned copy.
        :param namespace: The array namespace of the parameters.
        :param edge_matrix_type: The type of edge matrix of every inner layer.
        :return: The layered circuit of ``host``.
        """
        return (
            CircuitRepresentations()
            .convert(circuit=host, representation=LayeredProbabilisticCircuit)
            .store_edges_as(edge_matrix_type=edge_matrix_type)
            .to_namespace(namespace=namespace)
        )

    def host_after(self, *, iterations: int) -> ProbabilisticCircuit:
        """
        :param iterations: The number of iterations.
        :return: A copy of :attr:`host` after iterations of the host expectation
            maximization on all rows.
        """
        learned = copy.deepcopy(self.host)
        ExpectationMaximization().learn(
            circuit=learned,
            data=self.rows,
            learnable_units=LearnableUnits.from_units(units=learned.nodes()),
            iterations=iterations,
        )
        return learned


class VariableKinds(StrEnum):
    """
    The kinds of variables of the RAT-SPN of a test.
    """

    CONTINUOUS = "continuous"
    """
    Four continuous variables, learned by Gaussian leaves.
    """

    MIXED = "mixed"
    """
    Two continuous and two symbolic variables, the symbolic ones learned by dense
    probability tables.
    """


@pytest.fixture(params=list(VariableKinds))
def random_sum_product_network(request) -> RandomSumProductNetworkCase:
    """
    A RAT-SPN over four variables with three input distributions per leaf region and
    two sums per region, and 40 rows, the continuous values drawn from two clusters.
    """
    generator = np.random.default_rng(5)
    continuous_rows = np.concatenate(
        [
            generator.normal(loc=-1.0, scale=0.5, size=(25, 4)),
            generator.normal(loc=2.0, scale=1.0, size=(15, 4)),
        ]
    )
    variables = continuous_variables(4)
    rows = continuous_rows
    if request.param is VariableKinds.MIXED:
        variables = SortedSet(
            [
                Symbolic(name="s", domain=Set.from_iterable(iterable=[0, 1, 2])),
                Symbolic(name="t", domain=Set.from_iterable(iterable=[0, 1])),
                *continuous_variables(2, prefix="x"),
            ]
        )
        # the columns follow the variables sorted by name: s, t, x0, x1
        rows = np.column_stack(
            [
                generator.integers(0, 3, len(continuous_rows)),
                continuous_rows[:, 0] > 0,
                continuous_rows[:, :2],
            ]
        ).astype(float)
    layered = (
        RegionGraph(
            variables=variables,
            partitions=2,
            depth=2,
            repetitions=2,
            seed_sequence=ComparableSeedSequence(entropy=(3,)),
        )
        .create_random_region_graph()
        .to_probabilistic_circuit(input_units=3, sum_units=2)
    )
    return RandomSumProductNetworkCase(
        host=CircuitRepresentations().convert(
            circuit=layered, representation=ProbabilisticCircuit
        ),
        rows=rows,
    )


def comparable_parameters(root: Layer) -> list[np.ndarray]:
    """
    :param root: The root of a circuit.
    :return: The normalized log-weights of every sum layer and the parameters of every
        other layer, on the host.
    """
    return [
        HasParameterArrays.host_copy(array=parameter)
        for layer in root.all_layers()
        for parameter in (
            [layer.normalized_log_weights]
            if isinstance(layer, SumLayer)
            else layer.parameters
        )
    ]


def learner_of(
    *, layer: Layer, namespace: ModuleType, **settings: object
) -> TensorizedExpectationMaximization:
    """
    :param layer: The root of the circuit to learn.
    :param namespace: The array namespace of its parameters.
    :param settings: Further fields of the learner.
    :return: The expectation maximization of that backend.
    """
    if namespace is jnp:
        return JaxExpectationMaximization(layer=layer, **settings)
    torch_expectation_maximization = pytest.importorskip(
        "krrood.probabilistic_models.learning.parameters.expectation_maximization.torch_expectation_maximization"
    )
    return torch_expectation_maximization.TorchExpectationMaximization(
        layer=layer, **settings
    )


def epochs_of(epochs: int) -> Convergence:
    """
    :param epochs: The number of epochs.
    :return: A criterion that stops after exactly that many epochs.
    """
    return Convergence(maximum_epochs=epochs, patience=epochs)


# %% agreement with the host expectation maximization


@pytest.mark.parametrize("iterations", [1, 3])
@pytest.mark.parametrize("batch_size", [None, 16], ids=["one-batch", "batches-of-16"])
def test_full_batch_iterations_learn_the_parameters_of_host_expectation_maximization(
    random_sum_product_network,
    differentiable_backend,
    edge_matrix_type,
    iterations,
    batch_size,
):
    """
    Every epoch that updates once after all batches is one iteration of the host
    expectation maximization on all rows.
    """
    case = random_sum_product_network
    circuit = case.layered(
        host=case.host,
        namespace=differentiable_backend,
        edge_matrix_type=edge_matrix_type,
    )
    run = learner_of(
        layer=circuit.root, namespace=differentiable_backend
    ).minimize_until_converged(
        differentiable_backend.asarray(circuit.encoded(events=case.rows)),
        convergence=epochs_of(iterations),
        mini_batches=MiniBatches(batch_size=batch_size),
    )
    expected = case.layered(
        host=case.host_after(iterations=iterations),
        namespace=np,
        edge_matrix_type=edge_matrix_type,
    )

    for learned, reference in zip(
        comparable_parameters(run.trained_root),
        comparable_parameters(expected.root),
        strict=True,
    ):
        np.testing.assert_allclose(learned, reference, rtol=1e-9, atol=1e-12)


# %% missing values


def test_a_leaf_learns_from_the_rows_its_value_is_known_in(differentiable_backend):
    x, y = Continuous(name="x"), Continuous(name="y")
    host = ProbabilisticCircuit()
    product = ProductUnit(probabilistic_circuit=host)
    for variable_ in (x, y):
        product.add_subcircuit(
            subcircuit=leaf(
                GaussianDistribution(variable=variable_, location=0.0, scale=1.0), host
            )
        )
    circuit = (
        CircuitRepresentations()
        .convert(circuit=host, representation=LayeredProbabilisticCircuit)
        .to_namespace(namespace=differentiable_backend)
    )
    generator = np.random.default_rng(0)
    rows = np.column_stack(
        [generator.normal(2.0, 1.0, 200), generator.normal(5.0, 0.5, 200)]
    )
    rows[:100, 1] = np.nan
    rows[150:180, 0] = np.nan
    run = learner_of(
        layer=circuit.root, namespace=differentiable_backend
    ).minimize_until_converged(
        differentiable_backend.asarray(circuit.encoded(events=rows)),
        convergence=epochs_of(1),
        mini_batches=MiniBatches(batch_size=None),
    )
    locations_and_scales = sorted(
        (float(np.asarray(layer.location)[0]), float(np.asarray(layer.scale)[0]))
        for layer in run.trained_root.all_layers()
        if isinstance(layer, GaussianLayer)
    )
    np.testing.assert_allclose(
        locations_and_scales,
        sorted(
            [
                (np.nanmean(rows[:, 0]), np.nanstd(rows[:, 0])),
                (np.nanmean(rows[:, 1]), np.nanstd(rows[:, 1])),
            ]
        ),
    )


def test_the_loss_of_an_epoch_is_the_negative_average_log_likelihood_before_it(
    random_sum_product_network, differentiable_backend
):
    """
    Like the host expectation maximization, an epoch reports the negative average log-
    likelihood of the rows before its update.
    """
    case = random_sum_product_network
    iterations = 3
    circuit = case.layered(
        host=case.host,
        namespace=differentiable_backend,
        edge_matrix_type=BlockEdgeMatrix,
    )
    learned = copy.deepcopy(case.host)
    expected = ExpectationMaximization().learn(
        circuit=learned,
        data=case.rows,
        learnable_units=LearnableUnits.from_units(units=learned.nodes()),
        iterations=iterations,
    )
    run = learner_of(
        layer=circuit.root, namespace=differentiable_backend
    ).minimize_until_converged(
        differentiable_backend.asarray(circuit.encoded(events=case.rows)),
        convergence=epochs_of(iterations),
    )

    assert run.history.epoch_losses == pytest.approx(
        [-log_likelihood for log_likelihood in expected], rel=1e-10
    )


@pytest.mark.parametrize(
    "random_sum_product_network", [VariableKinds.MIXED], indirect=True
)
def test_rows_impossible_under_the_circuit_are_left_out_as_by_the_host(
    random_sum_product_network, differentiable_backend
):
    """
    A row with a symbolic value outside the domain of its variable has probability zero;
    like the host expectation maximization, the update leaves it out of every count.
    """
    case = random_sum_product_network
    impossible = case.rows[:3].copy()
    impossible[:, 0] = 7
    rows = np.concatenate([case.rows, impossible])
    circuit = case.layered(
        host=case.host,
        namespace=differentiable_backend,
        edge_matrix_type=BlockEdgeMatrix,
    )
    run = learner_of(
        layer=circuit.root, namespace=differentiable_backend
    ).minimize_until_converged(
        differentiable_backend.asarray(circuit.encoded(events=rows)),
        convergence=epochs_of(1),
    )
    learned = copy.deepcopy(case.host)
    ExpectationMaximization().learn(
        circuit=learned,
        data=rows,
        learnable_units=LearnableUnits.from_units(units=learned.nodes()),
        iterations=1,
    )
    expected = case.layered(
        host=learned, namespace=np, edge_matrix_type=BlockEdgeMatrix
    )

    for learned_parameter, reference in zip(
        comparable_parameters(run.trained_root),
        comparable_parameters(expected.root),
        strict=True,
    ):
        np.testing.assert_allclose(learned_parameter, reference, rtol=1e-9, atol=1e-12)


# %% online updates


def test_an_update_after_as_many_batches_as_an_epoch_has_is_a_full_batch_update(
    random_sum_product_network, differentiable_backend
):
    """
    Updating after every three batches of an epoch of three batches learns what one
    update at the end of every epoch learns.
    """
    case = random_sum_product_network
    batch_size = 16
    batches_per_epoch = math.ceil(len(case.rows) / batch_size)

    def parameters_after_two_epochs(
        batches_per_update: int | None,
    ) -> list[np.ndarray]:
        """
        :param batches_per_update: The batches after which the parameters are updated.
        :return: The parameters after two epochs.
        """
        circuit = case.layered(
            host=case.host,
            namespace=differentiable_backend,
            edge_matrix_type=BlockEdgeMatrix,
        )
        run = learner_of(
            layer=circuit.root,
            namespace=differentiable_backend,
            batches_per_update=batches_per_update,
        ).minimize_until_converged(
            differentiable_backend.asarray(circuit.encoded(events=case.rows)),
            convergence=epochs_of(2),
            mini_batches=MiniBatches(batch_size=batch_size),
        )
        return comparable_parameters(run.trained_root)

    for every_epoch, full_batch in zip(
        parameters_after_two_epochs(batches_per_epoch),
        parameters_after_two_epochs(None),
        strict=True,
    ):
        np.testing.assert_allclose(every_epoch, full_batch, rtol=1e-10, atol=1e-13)


def test_a_step_size_blends_the_weights_and_moments_toward_the_full_update(
    random_sum_product_network, differentiable_backend
):
    """
    With a step size, an update moves the weights of every sum, the probabilities of
    every table, and the mean and second moment of every Gaussian that share of the way
    from their values before it to those of an update with step size one.
    """
    case = random_sum_product_network
    step_size = 0.3

    def root_after_one_update(step: float) -> Layer:
        """
        :param step: The step size.
        :return: The root after one update on all rows.
        """
        circuit = case.layered(
            host=case.host,
            namespace=differentiable_backend,
            edge_matrix_type=BlockEdgeMatrix,
        )
        return (
            learner_of(
                layer=circuit.root,
                namespace=differentiable_backend,
                batches_per_update=1,
                step_size=step,
            )
            .minimize_until_converged(
                differentiable_backend.asarray(circuit.encoded(events=case.rows)),
                convergence=epochs_of(1),
            )
            .trained_root
        )

    before = case.layered(
        host=case.host, namespace=np, edge_matrix_type=BlockEdgeMatrix
    ).root
    blended, full = root_after_one_update(step_size), root_after_one_update(1.0)

    for layer_before, layer_blended, layer_full in zip(
        before.all_layers(), blended.all_layers(), full.all_layers(), strict=True
    ):
        if isinstance(layer_before, SumLayer):
            np.testing.assert_allclose(
                HasParameterArrays.host_copy(array=layer_blended.normalized_weights),
                (1 - step_size) * layer_before.normalized_weights
                + step_size
                * HasParameterArrays.host_copy(array=layer_full.normalized_weights),
                rtol=1e-10,
                atol=1e-13,
            )
        if isinstance(layer_before, DiscreteLayer):
            np.testing.assert_allclose(
                HasParameterArrays.host_copy(
                    array=layer_blended.table.normalized_probabilities
                ),
                (1 - step_size) * layer_before.table.normalized_probabilities
                + step_size
                * HasParameterArrays.host_copy(
                    array=layer_full.table.normalized_probabilities
                ),
                rtol=1e-10,
                atol=1e-13,
            )
        if isinstance(layer_before, GaussianLayer):
            mean_full = HasParameterArrays.host_copy(array=layer_full.location)
            mean = (1 - step_size) * layer_before.location + step_size * mean_full
            second_moment = (1 - step_size) * (
                layer_before.location**2 + layer_before.scale**2
            ) + step_size * (
                mean_full**2 + HasParameterArrays.host_copy(array=layer_full.scale) ** 2
            )
            np.testing.assert_allclose(
                HasParameterArrays.host_copy(array=layer_blended.location),
                mean,
                rtol=1e-10,
            )
            np.testing.assert_allclose(
                HasParameterArrays.host_copy(array=layer_blended.scale),
                np.sqrt(second_moment - mean**2),
                rtol=1e-10,
            )


def test_steps_on_rows_learn_what_steps_on_the_batches_of_those_rows_learn(
    random_sum_product_network, differentiable_backend
):
    """
    Stepping on rows of the training array, updating after every second step, learns
    the parameters of stepping on the batches of those rows.
    """
    case = random_sum_product_network
    circuit = case.layered(
        host=case.host,
        namespace=differentiable_backend,
        edge_matrix_type=BlockEdgeMatrix,
    )
    data = differentiable_backend.asarray(circuit.encoded(events=case.rows))
    row_indices = list(
        MiniBatches(batch_size=16).row_indices_of_epoch(
            number_of_rows=data.shape[0],
            random_number_generator=np.random.default_rng(0),
        )
    )

    def trained_parameters(steps_on_rows: bool) -> list[np.ndarray]:
        """
        :param steps_on_rows: Whether every step is given rows instead of their batch.
        :return: The parameters after one step on each of the row indices.
        """
        training = learner_of(
            layer=circuit.root, namespace=differentiable_backend, batches_per_update=2
        ).start_training(arguments=(data,), mini_batches=MiniBatches())
        for rows in row_indices:
            if steps_on_rows:
                training.step_on_rows(rows=rows)
            else:
                training.step_on_batch(
                    batch=(data[differentiable_backend.asarray(rows)],)
                )
        return comparable_parameters(training.trained_root())

    for on_rows, on_batches in zip(
        trained_parameters(True), trained_parameters(False), strict=True
    ):
        np.testing.assert_allclose(on_rows, on_batches, rtol=1e-10, atol=1e-13)


# %% steps scaled by the relative flow of every node


def host_top_down_probabilities(*, circuit: ProbabilisticCircuit) -> list[float]:
    """
    :param circuit: A circuit as rustworkx units with normalized weights.
    :return: The top-down probability of every sum and leaf unit, sorted, by the
        recursion that defines it from the root down :cite:`liu2025rethinking`.
    """
    probabilities = {circuit.root: 1.0}
    for unit in (unit for layer in circuit.layers for unit in layer):
        if isinstance(unit, LeafUnit):
            continue
        children = (
            unit.log_weighted_subcircuits
            if isinstance(unit, SumUnit)
            else [(0.0, child) for child in unit.subcircuits]
        )
        for log_weight, child in children:
            probabilities[child] = probabilities.get(child, 0.0) + probabilities[
                unit
            ] * math.exp(log_weight)
    return sorted(
        probability
        for unit, probability in probabilities.items()
        if isinstance(unit, (SumUnit, LeafUnit))
    )


def test_the_partition_function_counts_every_node_by_its_top_down_probability(
    random_sum_product_network,
):
    """
    The circuit integrates to one, and the derivative of its log-integral by the
    log-value of every sum and input node is the top-down probability of the node.
    """
    case = random_sum_product_network
    with jax.enable_x64(True):
        circuit = case.layered(
            host=case.host, namespace=jnp, edge_matrix_type=BlockEdgeMatrix
        )
        learner = JaxExpectationMaximization(layer=circuit.root)
        log_partition_function, node_counts = jax.value_and_grad(
            lambda offsets: learner.log_partition_function(
                parameters=circuit.root.circuit_parameters, node_offsets=offsets
            )
        )(learner.zero_node_counts())

    assert float(log_partition_function) == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(
        np.sort(np.concatenate([np.asarray(counts) for counts in node_counts])),
        host_top_down_probabilities(circuit=case.host),
        rtol=1e-12,
    )


def node_flows(*, layer: Layer, statistics: SufficientStatistics) -> np.ndarray:
    """
    :param layer: A learned layer, with numpy arrays.
    :param statistics: Its sufficient statistics.
    :return: The expected number of rows of every node of the layer.
    """
    if isinstance(statistics, EdgeCounts):
        return layer.edges.reduce_by_row(
            values=HasParameterArrays.host_copy(array=statistics.counts),
            reduction=RowReduction.SUM,
        )
    if isinstance(statistics, StateCounts):
        return HasParameterArrays.host_copy(array=statistics.counts).sum(axis=1)
    return HasParameterArrays.host_copy(array=statistics.counts)


def test_steps_scaled_by_relative_flow_blend_the_statistics_with_the_top_down_ones(
    random_sum_product_network, differentiable_backend
):
    """
    One update by relative flow gives every sum and table the normalized blend of
    ``1 - a`` times its top-down statistics and ``a`` times its flows per row (equation
    10 of :cite:`liu2025rethinking`), and moves every Gaussian ``a f / (a f + (1 - a) t)``
    of the way to a full update, for flow ``f``, top-down probability ``t``, step ``a``.
    """
    case = random_sum_product_network
    step_size = 0.4
    rows = len(case.rows)
    circuit = case.layered(
        host=case.host,
        namespace=differentiable_backend,
        edge_matrix_type=BlockEdgeMatrix,
    )
    data = differentiable_backend.asarray(circuit.encoded(events=case.rows))
    learner = learner_of(
        layer=circuit.root,
        namespace=differentiable_backend,
        batches_per_update=1,
        step_size=step_size,
        step_size_scaling=StepSizeScaling.BY_RELATIVE_FLOW,
    )
    counted = learner.start_training(
        arguments=(data,), mini_batches=MiniBatches()
    ).statistics_of_every_row()
    top_down = learner.statistics_of_log_likelihood(
        parameters=circuit.root.circuit_parameters,
        log_likelihood=learner.log_partition_function,
    ).statistics
    learned = learner.minimize_until_converged(
        data, convergence=epochs_of(1)
    ).trained_root
    before = case.layered(
        host=case.host, namespace=np, edge_matrix_type=BlockEdgeMatrix
    ).root

    for layer_before, layer_learned, layer_counted, layer_top_down in zip(
        TensorizedExpectationMaximization.learned_layers(root=before),
        TensorizedExpectationMaximization.learned_layers(root=learned),
        counted,
        top_down,
        strict=True,
    ):
        if isinstance(layer_before, GaussianLayer):
            flows = node_flows(layer=layer_before, statistics=layer_counted)
            share = (step_size * flows / rows) / (
                step_size * flows / rows
                + (1 - step_size)
                * node_flows(layer=layer_before, statistics=layer_top_down)
            )
            shift = (
                HasParameterArrays.host_copy(array=layer_counted.centered_sums) / flows
            )
            full_variance = (
                HasParameterArrays.host_copy(array=layer_counted.centered_squared_sums)
                / flows
                - shift**2
            )
            centered_second_moment = (1 - share) * layer_before.scale**2 + share * (
                shift**2 + full_variance
            )
            np.testing.assert_allclose(
                HasParameterArrays.host_copy(array=layer_learned.location),
                layer_before.location + share * shift,
                rtol=1e-10,
            )
            np.testing.assert_allclose(
                HasParameterArrays.host_copy(array=layer_learned.scale),
                np.sqrt(centered_second_moment - (share * shift) ** 2),
                rtol=1e-10,
            )
            continue
        blended = (1 - step_size) * HasParameterArrays.host_copy(
            array=layer_top_down.counts
        ) + step_size * HasParameterArrays.host_copy(array=layer_counted.counts) / rows
        if isinstance(layer_before, SumLayer):
            totals = layer_before.edges.values_of_rows(
                values=layer_before.edges.reduce_by_row(
                    values=blended, reduction=RowReduction.SUM
                )
            )
            learned_values = layer_learned.normalized_weights
        else:
            totals = blended.sum(axis=1, keepdims=True)
            learned_values = layer_learned.table.normalized_probabilities
        np.testing.assert_allclose(
            HasParameterArrays.host_copy(array=learned_values),
            blended / totals,
            rtol=1e-6,
            atol=1e-12,
        )


# %% momentum


def edge_counts(*values: float) -> EdgeCounts:
    """
    :param values: Counts of edges.
    :return: Edge counts with these values.
    """
    return EdgeCounts(counts=np.array(values))


def test_the_momentum_of_the_statistics_is_a_bias_corrected_average_per_row():
    """
    After two updates, the average is the exponential moving average of the statistics
    per row of each, divided by one minus the momentum to the power of the updates; after
    one update, it is the statistics per row of that update alone.
    """
    momentum = StatisticsMomentum(momentum=0.8)
    first, second = edge_counts(2.0, 6.0), edge_counts(9.0, 3.0)
    first_rows, second_rows = 8.0, 12.0
    average = StatisticsAverage(
        statistics=[edge_counts(0.0, 0.0)], updates=np.zeros(())
    )

    after_first = momentum.averaged(
        average=average, statistics=[first], rows=first_rows
    )
    after_second = momentum.averaged(
        average=after_first, statistics=[second], rows=second_rows
    )

    [first_estimate] = momentum.bias_corrected(average=after_first)
    [second_estimate] = momentum.bias_corrected(average=after_second)
    np.testing.assert_allclose(first_estimate.counts, first.counts / first_rows)
    np.testing.assert_allclose(
        second_estimate.counts,
        (
            momentum.momentum * (1 - momentum.momentum) * first.counts / first_rows
            + (1 - momentum.momentum) * second.counts / second_rows
        )
        / (1 - momentum.momentum**2),
    )
    assert float(after_second.updates) == 2.0


@pytest.mark.parametrize("momentum", [-0.1, 1.0])
def test_a_momentum_outside_of_zero_to_one_raises(momentum):
    """
    A momentum below zero, or of one, which would never let new statistics in, is
    refused.
    """
    with pytest.raises(MomentumOutOfRangeError):
        StatisticsMomentum(momentum=momentum)


def kept_statistics_average(training: Any) -> StatisticsAverage:
    """
    :param training: A training by tensorized expectation maximization with momentum.
    :return: Its running average of the statistics.
    """
    if isinstance(training.learning, JaxExpectationMaximization):
        return training.state.statistics_average
    return training.statistics_average


def moments_about_zero(
    *, statistics: SufficientStatistics, layer: Layer
) -> list[np.ndarray]:
    """
    :param statistics: The statistics of a learned layer.
    :param layer: The layer at the parameters the statistics are centered on.
    :return: The arrays of the statistics, those of a Gaussian layer as the node counts
        and the weighted sums of the values and of their squares, which no location
        changes.
    """
    arrays = [HasParameterArrays.host_copy(array=array) for array in statistics.arrays]
    if not isinstance(statistics, GaussianStatistics):
        return arrays
    counts, centered_sums, centered_squared_sums = arrays
    location = HasParameterArrays.host_copy(array=layer.location)
    return [
        counts,
        centered_sums + counts * location,
        centered_squared_sums + 2 * location * centered_sums + counts * location**2,
    ]


def moments_about_zero_of_every_layer(
    *, statistics: list[SufficientStatistics], training: Any
) -> list[list[np.ndarray]]:
    """
    :param statistics: The statistics of every learned layer.
    :param training: The training at the parameters they are centered on.
    :return: :func:`moments_about_zero` of every learned layer.
    """
    return [
        moments_about_zero(statistics=layer_statistics, layer=layer)
        for layer_statistics, layer in zip(
            statistics,
            TensorizedExpectationMaximization.learned_layers(
                root=training.trained_root()
            ),
            strict=True,
        )
    ]


@pytest.mark.parametrize(
    "random_sum_product_network", [VariableKinds.MIXED], indirect=True
)
def test_every_update_adds_its_statistics_per_row_to_the_running_average(
    random_sum_product_network, differentiable_backend
):
    """
    Over two updates on batches of different sizes, the training keeps the exponential
    moving average of the statistics per row of each update, the moments of every
    Gaussian about zero, so that no move of its location shifts them.
    """
    case = random_sum_product_network
    momentum = StatisticsMomentum(momentum=0.7)
    circuit = case.layered(
        host=case.host,
        namespace=differentiable_backend,
        edge_matrix_type=BlockEdgeMatrix,
    )
    data = differentiable_backend.asarray(circuit.encoded(events=case.rows))
    training = learner_of(
        layer=circuit.root,
        namespace=differentiable_backend,
        statistics_momentum=momentum,
    ).start_training(arguments=(data,), mini_batches=MiniBatches())
    expected = [
        [np.zeros_like(array) for array in layer_arrays]
        for layer_arrays in moments_about_zero_of_every_layer(
            statistics=training.accumulated_statistics, training=training
        )
    ]

    for batch in (data[:16], data[16:]):
        training.accumulate_statistics(batch=(batch,))
        counted = moments_about_zero_of_every_layer(
            statistics=training.accumulated_statistics, training=training
        )
        expected = [
            [
                momentum.momentum * averaged
                + (1 - momentum.momentum) * added / batch.shape[0]
                for averaged, added in zip(averaged_arrays, added_arrays)
            ]
            for averaged_arrays, added_arrays in zip(expected, counted)
        ]
        training.update_parameters()

    kept = kept_statistics_average(training)
    assert float(kept.updates) == 2.0
    for kept_arrays, expected_arrays in zip(
        moments_about_zero_of_every_layer(
            statistics=kept.statistics, training=training
        ),
        expected,
        strict=True,
    ):
        for kept_array, expected_array in zip(
            kept_arrays, expected_arrays, strict=True
        ):
            np.testing.assert_allclose(
                kept_array, expected_array, rtol=1e-10, atol=1e-12
            )


def test_a_first_update_with_momentum_is_an_update_without_it(
    random_sum_product_network, differentiable_backend
):
    """
    The bias correction makes the average of one update its statistics per row, so a
    first update with momentum learns what an update without it learns.
    """
    case = random_sum_product_network

    def parameters_after_one_update(
        statistics_momentum: StatisticsMomentum | None,
    ) -> list[np.ndarray]:
        """
        :param statistics_momentum: The momentum of the statistics, if any.
        :return: The parameters after one update on all rows.
        """
        circuit = case.layered(
            host=case.host,
            namespace=differentiable_backend,
            edge_matrix_type=BlockEdgeMatrix,
        )
        run = learner_of(
            layer=circuit.root,
            namespace=differentiable_backend,
            step_size=0.3,
            statistics_momentum=statistics_momentum,
        ).minimize_until_converged(
            differentiable_backend.asarray(circuit.encoded(events=case.rows)),
            convergence=epochs_of(1),
        )
        return comparable_parameters(run.trained_root)

    for with_momentum, without in zip(
        parameters_after_one_update(StatisticsMomentum()),
        parameters_after_one_update(None),
        strict=True,
    ):
        np.testing.assert_allclose(with_momentum, without, rtol=1e-10, atol=1e-13)


# %% steps recorded as CUDA graphs


def torch_parameters_after_learning(
    *,
    case: MixtureOfProductsCase,
    edge_matrix_type: type[EdgeMatrix],
    records_cuda_graphs: bool,
) -> list[np.ndarray]:
    """
    :param case: The circuit to learn and to sample the data from.
    :param edge_matrix_type: The type of matrix every inner layer stores its edges in.
    :param records_cuda_graphs: Whether the steps may be recorded as CUDA graphs.
    :return: The parameters after four epochs of online updates with step size one half
        on mini-batches of 100 of 450 rows the circuit samples, on the GPU.
    """
    torch = pytest.importorskip("torch")
    torch_expectation_maximization = pytest.importorskip(
        "krrood.probabilistic_models.learning.parameters.expectation_maximization.torch_expectation_maximization"
    )
    np.random.seed(0)
    host = case.circuit(namespace=np, edge_matrix_type=edge_matrix_type)
    namespace = array_namespace(torch.zeros(0))
    circuit = host.to_namespace(namespace=namespace, device="cuda")
    run = torch_expectation_maximization.TorchExpectationMaximization(
        layer=circuit.root,
        batches_per_update=1,
        step_size=0.5,
        records_cuda_graphs=records_cuda_graphs,
    ).minimize_until_converged(
        namespace.asarray(host.sample(amount=450), device="cuda"),
        convergence=epochs_of(4),
        mini_batches=MiniBatches(
            batch_size=100, seed_sequence=ComparableSeedSequence(entropy=(0,))
        ),
    )
    return [
        HasParameterArrays.host_copy(array=parameter)
        for parameter in run.trained_root.circuit_parameters
    ]


def test_steps_recorded_as_cuda_graphs_learn_as_steps_taken_one_by_one(
    mixture_of_products_case, edge_matrix_type
):
    """
    Recording the steps as CUDA graphs and replaying them learns the parameters that
    taking every step operation by operation learns.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    recorded, taken = (
        torch_parameters_after_learning(
            case=mixture_of_products_case,
            edge_matrix_type=edge_matrix_type,
            records_cuda_graphs=records_cuda_graphs,
        )
        for records_cuda_graphs in (True, False)
    )
    for replayed, one_by_one in zip(recorded, taken, strict=True):
        np.testing.assert_allclose(replayed, one_by_one, rtol=1e-12, atol=1e-14)


# %% batches split across devices


def split_batch_expectation_maximization(*, devices: int) -> dict:
    """
    :param devices: The number of CPU devices jax starts with.
    :return: What :mod:`split_batch_expectation_maximization` prints, run in a process
        of its own.
    """
    finished = subprocess.run(
        [
            sys.executable,
            "-m",
            "test.krrood_probabilistic_models_test.test_tensorized."
            "split_batch_expectation_maximization",
        ],
        cwd=Path(__file__).resolve().parents[3],
        env=dict(
            os.environ,
            XLA_FLAGS=f"--xla_force_host_platform_device_count={devices}",
            JAX_PLATFORMS="cpu",
            JAX_ENABLE_X64="1",
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(finished.stdout.splitlines()[-1])


def test_batches_split_across_devices_learn_as_on_one_device():
    """
    With four CPU devices, every batch whose rows four divides is split across them and
    the others run whole on every device; learning gives the parameters and losses of
    learning on one device, and the learned parameters are back on one device.
    """
    one, four = (
        split_batch_expectation_maximization(devices=devices) for devices in (1, 4)
    )

    assert (four["devices"], four["devices_of_state"]) == (4, 4)
    assert four["devices_of_trained_parameters"] == 1
    np.testing.assert_allclose(four["epoch_losses"], one["epoch_losses"], rtol=1e-12)
    for split, whole in zip(four["parameters"], one["parameters"], strict=True):
        np.testing.assert_allclose(split, whole, rtol=1e-10, atol=1e-12)


# %% unsupported layers


def test_a_circuit_with_a_layer_that_cannot_be_learned_raises():
    """
    A truncated Gaussian is not learned; a circuit with one is refused before training
    starts.
    """
    with jax.enable_x64(True):
        layer = TruncatedGaussianLayer(
            node_variables=np.zeros(1, dtype=np.int64),
            interval=jnp.array([[0.0, 1.0]]),
            bounds=np.array([[1, 1]], dtype=np.int64),
            location=jnp.zeros(1),
            log_scale=jnp.zeros(1),
        )
        with pytest.raises(UnsupportedLayerError):
            JaxExpectationMaximization(layer=layer)
