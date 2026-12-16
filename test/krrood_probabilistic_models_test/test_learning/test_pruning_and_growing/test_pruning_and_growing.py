"""
Tests of sparse circuits learned by pruning and growing :cite:`dang2022sparse`.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

from typing_extensions import Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from array_api_compat import array_namespace
from scipy.special import logsumexp

from krrood.probabilistic_models.learning.parameters.expectation_maximization.jax_expectation_maximization import (
    JaxExpectationMaximization,
)
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    MiniBatches,
)
from krrood.probabilistic_models.learning.structure.hidden_chow_liu_tree.hidden_chow_liu_tree import (
    HiddenChowLiuTree,
)
from krrood.probabilistic_models.learning.structure.pruning_and_growing.exceptions import (
    PrunedFractionOutOfRangeError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.exceptions import (
    RootIsNotOneSumUnitError,
)
from krrood.probabilistic_models.learning.structure.pruning_and_growing.pruning_and_growing import (
    CircuitRelearning,
    LeastUsedEdgePruning,
    ExpectedEdgeCounts,
    UnitDuplication,
    PruningAndGrowing,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from ..test_hidden_chow_liu_tree.dependent_bits import DependentBits
from .relearning import ExpectationMaximizationForEpochs


# %% fixtures


@pytest.fixture
def bits() -> DependentBits:
    """
    Six binary variables in three pairs that copy each other.
    """
    return DependentBits()


@pytest.fixture
def double_precision() -> Iterator[None]:
    """
    Let jax compute in double precision during the test.
    """
    with jax.enable_x64(True):
        yield


@pytest.fixture
def hidden_chow_liu_tree(bits: DependentBits) -> LayeredProbabilisticCircuit:
    """
    A hidden Chow-Liu tree circuit over the bits with three hidden states and random
    numpy parameters.
    """
    return HiddenChowLiuTree(variables=bits.variables, hidden_states=3).build_circuit(
        data=bits.rows()
    )


def total_probability(
    *, circuit: LayeredProbabilisticCircuit, bits: DependentBits
) -> float:
    """
    :param circuit: A circuit over the bits.
    :param bits: The bits.
    :return: The probability of every assignment of the bits, summed.
    """
    return float(
        np.exp(logsumexp(circuit.log_likelihood(events=bits.every_assignment())))
    )


def sum_layers(*, circuit: LayeredProbabilisticCircuit) -> list[SumLayer]:
    """
    :param circuit: A circuit.
    :return: Its sum layers, in the order of :meth:`Layer.all_layers`.
    """
    return [layer for layer in circuit.root.all_layers() if isinstance(layer, SumLayer)]


def number_of_sum_edges(*, circuit: LayeredProbabilisticCircuit) -> int:
    """
    :param circuit: A circuit.
    :return: The number of edges of all of its sum layers.
    """
    return sum(len(layer.inner_layer_edges) for layer in sum_layers(circuit=circuit))


def circuit_with_root(
    *, circuit: LayeredProbabilisticCircuit, root: Layer
) -> LayeredProbabilisticCircuit:
    """
    :param circuit: A circuit.
    :param root: Another root over its variables.
    :return: The circuit of that root.
    """
    return LayeredProbabilisticCircuit(variables=circuit.variables, root=root)


# %% expected edge counts


def test_expected_edge_counts_of_the_root_add_up_to_the_number_of_rows(
    bits, hidden_chow_liu_tree, double_precision
):
    """
    Every row passes through the root once, so the expected counts of the root's edges
    add up to the number of rows, and no count is negative.
    """
    rows = bits.rows()
    placed = hidden_chow_liu_tree.to_namespace(namespace=jnp)

    counts = ExpectedEdgeCounts.from_rows(
        learning=JaxExpectationMaximization(layer=placed.root),
        data=jnp.asarray(rows),
        mini_batches=MiniBatches(batch_size=128),
    )

    [root_counts, *_] = counts.counts_of_sum_layers
    assert len(counts.counts_of_sum_layers) == len(
        sum_layers(circuit=hidden_chow_liu_tree)
    )
    assert root_counts.sum() == pytest.approx(len(rows))
    assert all(
        (layer_counts >= 0).all() for layer_counts in counts.counts_of_sum_layers
    )


def test_expected_edge_counts_are_the_same_with_torch_as_with_jax(
    bits, hidden_chow_liu_tree, double_precision
):
    """
    Torch accumulates the same expected edge counts as jax.
    """
    torch = pytest.importorskip("torch")
    torch_expectation_maximization = pytest.importorskip(
        "krrood.probabilistic_models.learning.parameters.expectation_maximization.torch_expectation_maximization"
    )
    rows = bits.rows()
    on_jax = hidden_chow_liu_tree.to_namespace(namespace=jnp)
    on_torch = hidden_chow_liu_tree.to_namespace(
        namespace=array_namespace(torch.zeros(0)), floating_point_type=torch.float64
    )

    jax_counts = ExpectedEdgeCounts.from_rows(
        learning=JaxExpectationMaximization(layer=on_jax.root),
        data=jnp.asarray(rows),
        mini_batches=MiniBatches(batch_size=128),
    )
    torch_counts = ExpectedEdgeCounts.from_rows(
        learning=torch_expectation_maximization.TorchExpectationMaximization(
            layer=on_torch.root
        ),
        data=torch.asarray(rows, dtype=torch.float64),
        mini_batches=MiniBatches(batch_size=128),
    )

    for jax_layer_counts, torch_layer_counts in zip(
        jax_counts.counts_of_sum_layers, torch_counts.counts_of_sum_layers
    ):
        np.testing.assert_allclose(torch_layer_counts, jax_layer_counts)


def test_expected_edge_counts_into_a_sum_unit_add_up_to_the_count_out_of_its_edges(
    bits, hidden_chow_liu_tree, double_precision
):
    """
    The rows into the units of a mixture are the rows out of their edges: the expected
    counts of the edges of the mixtures of each variable, the sum nodes over its units,
    add up to the number of rows.
    """
    placed = hidden_chow_liu_tree.to_namespace(namespace=jnp)

    counts = ExpectedEdgeCounts.from_rows(
        learning=JaxExpectationMaximization(layer=placed.root),
        data=jnp.asarray(bits.rows()),
        mini_batches=MiniBatches(),
    )

    counts_of_variables = []
    for layer, layer_counts in zip(
        sum_layers(circuit=placed), counts.counts_of_sum_layers
    ):
        edges = layer.inner_layer_edges
        edge_counts = np.asarray(layer_counts)
        counts_of_units: dict[tuple[int, ...], float] = {}
        for node in np.unique(edges.nodes).tolist():
            of_node = edges.nodes == node
            units = tuple(sorted(edges.child_nodes[of_node].tolist()))
            counts_of_units[units] = counts_of_units.get(units, 0.0) + float(
                edge_counts[of_node].sum()
            )
        counts_of_variables.extend(counts_of_units.values())
    assert counts_of_variables == pytest.approx(
        [len(bits.rows())] * bits.number_of_variables
    )


# %% pruning


def random_expected_edge_counts(
    *, circuit: LayeredProbabilisticCircuit, seed: int
) -> ExpectedEdgeCounts:
    """
    :param circuit: A circuit.
    :param seed: The seed of the counts.
    :return: A distinct random count for every sum edge of the circuit.
    """
    generator = np.random.default_rng(seed)
    return ExpectedEdgeCounts(
        counts_of_sum_layers=[
            generator.random(len(layer.inner_layer_edges))
            for layer in sum_layers(circuit=circuit)
        ]
    )


def best_edges_of_units(*, layer: SumLayer, layer_counts: np.ndarray) -> np.ndarray:
    """
    :param layer: A sum layer.
    :param layer_counts: The expected count of every edge of the layer.
    :return: Whether every edge has the largest count among the edges of its unit.
    """
    nodes = layer.inner_layer_edges.nodes
    best = np.full(layer.number_of_nodes, -np.inf)
    np.maximum.at(best, nodes, layer_counts)
    return layer_counts == best[nodes]


def test_pruning_removes_the_edges_of_least_expected_count_and_keeps_every_units_best_edge(
    hidden_chow_liu_tree,
):
    """
    Pruning removes the given share of all sum edges, those of least expected count
    ranked over the whole circuit, except that every sum unit keeps its edge of largest
    count.
    """
    pruning = LeastUsedEdgePruning(pruned_fraction=0.5)
    counts = random_expected_edge_counts(circuit=hidden_chow_liu_tree, seed=1)
    all_counts = np.concatenate(counts.counts_of_sum_layers)
    least_counts = np.argsort(all_counts)[: int(0.5 * len(all_counts))]
    removed = np.zeros(len(all_counts), dtype=bool)
    removed[least_counts] = True
    best = np.concatenate(
        [
            best_edges_of_units(layer=layer, layer_counts=layer_counts)
            for layer, layer_counts in zip(
                sum_layers(circuit=hidden_chow_liu_tree), counts.counts_of_sum_layers
            )
        ]
    )

    kept = pruning.kept_edges(
        root=hidden_chow_liu_tree.root, expected_edge_counts=counts
    )

    np.testing.assert_array_equal(np.concatenate(kept), ~removed | best)


def test_a_unit_whose_edges_tie_keeps_one_of_them(hidden_chow_liu_tree):
    """
    A unit whose edges all have the same expected count, such as one no row reaches,
    keeps a single edge.
    """
    counts = ExpectedEdgeCounts(
        counts_of_sum_layers=[
            np.zeros(len(layer.inner_layer_edges))
            for layer in sum_layers(circuit=hidden_chow_liu_tree)
        ]
    )

    kept = LeastUsedEdgePruning(pruned_fraction=1.0).kept_edges(
        root=hidden_chow_liu_tree.root, expected_edge_counts=counts
    )

    assert [int(layer_kept.sum()) for layer_kept in kept] == [
        layer.number_of_nodes for layer in sum_layers(circuit=hidden_chow_liu_tree)
    ]


def test_pruned_circuit_is_normalized(bits, hidden_chow_liu_tree):
    """
    Pruning leaves a circuit whose probabilities over every assignment add up to one.
    """
    pruned = circuit_with_root(
        circuit=hidden_chow_liu_tree,
        root=LeastUsedEdgePruning(pruned_fraction=0.75).pruned_root(
            root=hidden_chow_liu_tree.root,
            expected_edge_counts=random_expected_edge_counts(
                circuit=hidden_chow_liu_tree, seed=2
            ),
        ),
    )

    assert total_probability(circuit=pruned, bits=bits) == pytest.approx(1.0)


def test_pruning_removes_the_units_that_lose_every_parent(hidden_chow_liu_tree):
    """
    A unit whose every incoming edge was pruned is removed with them.
    """
    counts = random_expected_edge_counts(circuit=hidden_chow_liu_tree, seed=3)
    [root_counts, *_] = counts.counts_of_sum_layers
    root_counts[:] = [1.0, 0.0, 0.0]

    pruned = LeastUsedEdgePruning(pruned_fraction=0.99).pruned_root(
        root=hidden_chow_liu_tree.root, expected_edge_counts=counts
    )

    [child_of_root] = pruned.child_layers
    assert child_of_root.number_of_nodes == 1


@pytest.mark.parametrize("pruned_fraction", [-0.1, 1.5])
def test_pruning_refuses_a_share_outside_zero_and_one(pruned_fraction: float) -> None:
    """
    A share of the edges below zero or above one is no share at all.
    """
    with pytest.raises(PrunedFractionOutOfRangeError):
        LeastUsedEdgePruning(pruned_fraction=pruned_fraction)


# %% growing


def test_growing_without_noise_keeps_the_distribution(bits, hidden_chow_liu_tree):
    """
    Every copy of a unit computes the same function as the original, so growing without
    noise leaves the distribution unchanged.
    """
    grown = circuit_with_root(
        circuit=hidden_chow_liu_tree,
        root=UnitDuplication(noise_variance=0.0).grown_root(
            root=hidden_chow_liu_tree.root,
            random_number_generator=np.random.default_rng(0),
        ),
    )

    np.testing.assert_allclose(
        grown.log_likelihood(events=bits.every_assignment()),
        hidden_chow_liu_tree.log_likelihood(events=bits.every_assignment()),
    )


def test_growing_doubles_every_unit_below_the_root_and_quadruples_their_sum_edges(
    hidden_chow_liu_tree,
):
    """
    Growing copies every unit below the root once; every sum edge between them is copied
    into the four edges between the originals and the copies, and every edge of the root
    into one to the original child and one to its copy.
    """
    original_layers = hidden_chow_liu_tree.root.all_layers()

    grown_layers = (
        UnitDuplication(noise_variance=0.1)
        .grown_root(
            root=hidden_chow_liu_tree.root,
            random_number_generator=np.random.default_rng(0),
        )
        .all_layers()
    )

    [original_root, *original_below_root] = original_layers
    [grown_root, *grown_below_root] = grown_layers
    assert grown_root.number_of_nodes == 1
    assert len(grown_root.inner_layer_edges) == 2 * len(original_root.inner_layer_edges)
    assert [layer.number_of_nodes for layer in grown_below_root] == [
        2 * layer.number_of_nodes for layer in original_below_root
    ]
    assert [
        len(layer.inner_layer_edges)
        for layer in grown_below_root
        if isinstance(layer, SumLayer)
    ] == [
        4 * len(layer.inner_layer_edges)
        for layer in original_below_root
        if isinstance(layer, SumLayer)
    ]


def test_grown_circuit_with_noise_is_normalized(bits, hidden_chow_liu_tree):
    """
    The noisy weights of a grown circuit are normalized, so its probabilities over every
    assignment add up to one.
    """
    grown = circuit_with_root(
        circuit=hidden_chow_liu_tree,
        root=UnitDuplication(noise_variance=0.5).grown_root(
            root=hidden_chow_liu_tree.root,
            random_number_generator=np.random.default_rng(0),
        ),
    )

    assert total_probability(circuit=grown, bits=bits) == pytest.approx(1.0)


def test_growing_twice_from_one_generator_draws_new_noise(hidden_chow_liu_tree):
    """
    A second growing continues the generator of the first, so it gets other noisy
    weights; a new generator from the same seed repeats the first.
    """
    unit_duplication = UnitDuplication(noise_variance=0.1)
    random_number_generator = np.random.default_rng(0)

    [first, second] = [
        unit_duplication.grown_root(
            root=hidden_chow_liu_tree.root,
            random_number_generator=random_number_generator,
        )
        for _ in range(2)
    ]
    repeated = unit_duplication.grown_root(
        root=hidden_chow_liu_tree.root, random_number_generator=np.random.default_rng(0)
    )

    assert not np.allclose(first.edge_log_weights, second.edge_log_weights)
    np.testing.assert_array_equal(first.edge_log_weights, repeated.edge_log_weights)


def test_growing_refuses_a_root_that_is_not_one_sum_unit(hidden_chow_liu_tree):
    """
    Growing keeps the root a single unit, which only a sum unit can be.
    """
    [units_of_root_variable] = hidden_chow_liu_tree.root.child_layers
    assert isinstance(units_of_root_variable, ProductLayer)

    with pytest.raises(RootIsNotOneSumUnitError):
        UnitDuplication(noise_variance=0.1).grown_root(
            root=units_of_root_variable,
            random_number_generator=np.random.default_rng(0),
        )


# %% pruning and growing


@dataclass(kw_only=True)
class ScriptedValidationRelearning(CircuitRelearning):
    """
    Relearning that leaves the parameters unchanged and scores the circuits it is asked
    about with a fixed sequence of validation log-likelihoods.
    """

    validation_log_likelihoods: list[float]
    """
    The score of every circuit asked about, in order, the starting circuit first.
    """

    scored_circuits: list[LayeredProbabilisticCircuit] = field(default_factory=list)
    """
    The circuits scored so far, in order.
    """

    def relearned_circuit(
        self, *, circuit: LayeredProbabilisticCircuit
    ) -> LayeredProbabilisticCircuit:
        return circuit

    def expected_edge_counts(
        self, *, circuit: LayeredProbabilisticCircuit
    ) -> ExpectedEdgeCounts:
        return random_expected_edge_counts(
            circuit=circuit, seed=len(self.scored_circuits)
        )

    def validation_log_likelihood(
        self, *, circuit: LayeredProbabilisticCircuit
    ) -> float:
        self.scored_circuits.append(circuit)
        return self.validation_log_likelihoods[len(self.scored_circuits) - 1]


def test_pruning_and_growing_keeps_the_circuit_before_the_first_worse_iteration(
    hidden_chow_liu_tree,
):
    """
    The iterations stop at the first one that does not raise the validation log-
    likelihood, and the circuit before it is kept.
    """
    relearning = ScriptedValidationRelearning(
        validation_log_likelihoods=[-5.0, -4.0, -4.5, -3.0]
    )

    run = PruningAndGrowing(most_iterations=5).fit(
        circuit=hidden_chow_liu_tree, relearning=relearning
    )

    assert run.validation_log_likelihoods == [-5.0, -4.0, -4.5]
    assert run.circuit is relearning.scored_circuits[1]


def test_pruning_and_growing_rejects_an_iteration_of_undefined_validation_log_likelihood(
    hidden_chow_liu_tree: LayeredProbabilisticCircuit,
) -> None:
    """
    An iteration whose validation log-likelihood is not a number does not raise it, so
    the circuit before it is kept.
    """
    relearning = ScriptedValidationRelearning(
        validation_log_likelihoods=[-5.0, float("nan"), -3.0]
    )

    run = PruningAndGrowing(most_iterations=2).fit(
        circuit=hidden_chow_liu_tree, relearning=relearning
    )

    assert run.circuit is relearning.scored_circuits[0]


def test_pruning_and_growing_stops_after_the_most_iterations(hidden_chow_liu_tree):
    """
    Without a worse iteration, pruning and growing stops after its most iterations and
    keeps the last circuit.
    """
    relearning = ScriptedValidationRelearning(
        validation_log_likelihoods=[-5.0, -4.0, -3.0, -2.0]
    )

    run = PruningAndGrowing(most_iterations=2).fit(
        circuit=hidden_chow_liu_tree, relearning=relearning
    )

    assert run.validation_log_likelihoods == [-5.0, -4.0, -3.0]
    assert run.circuit is relearning.scored_circuits[-1]


def test_a_repeated_fit_repeats_the_grown_circuits(hidden_chow_liu_tree):
    """
    Every fit starts a new generator from the seed sequence, so fitting twice grows the
    same circuits.
    """
    pruning_and_growing = PruningAndGrowing(most_iterations=2)

    [first, second] = [
        pruning_and_growing.fit(
            circuit=hidden_chow_liu_tree,
            relearning=ScriptedValidationRelearning(
                validation_log_likelihoods=[-5.0, -4.0, -3.0]
            ),
        ).circuit
        for _ in range(2)
    ]

    np.testing.assert_array_equal(
        first.root.edge_log_weights, second.root.edge_log_weights
    )


def test_pruning_and_growing_a_trained_hidden_chow_liu_tree_gives_a_normalized_circuit(
    bits, hidden_chow_liu_tree, double_precision
):
    """
    Pruning and growing a trained hidden Chow-Liu tree with expectation maximization
    gives a normalized circuit at least as good on the validation rows.
    """
    rows = bits.rows()
    relearning = ExpectationMaximizationForEpochs(
        rows=rows[:500], validation_rows=rows[500:]
    )
    trained = relearning.relearned_circuit(circuit=hidden_chow_liu_tree)

    run = PruningAndGrowing(most_iterations=2).fit(
        circuit=trained, relearning=relearning
    )

    host = run.circuit.to_namespace(namespace=np)
    assert run.validation_log_likelihoods[0] == relearning.validation_log_likelihood(
        circuit=trained
    )
    assert relearning.validation_log_likelihood(circuit=run.circuit) == max(
        run.validation_log_likelihoods
    )
    assert total_probability(circuit=host, bits=bits) == pytest.approx(1.0)
