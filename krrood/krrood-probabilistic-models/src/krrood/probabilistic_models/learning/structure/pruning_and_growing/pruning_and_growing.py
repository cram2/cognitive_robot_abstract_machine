"""
Structure learning of sparse circuits by pruning and growing :cite:`dang2022sparse`:

remove the sum edges that the fewest rows pass through, copy every unit with noisy
weights, and relearn the parameters, for as long as the validation log-likelihood rises.
"""

from __future__ import annotations

# %% imports
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from typing_extensions import Self

from krrood.probabilistic_models.seed_sequence import DependsOnSeedSequence
from krrood.probabilistic_models.learning.parameters.expectation_maximization.layer_maximization import (
    EdgeCounts,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.tensorized_expectation_maximization import (
    TensorizedExpectationMaximization,
)
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    MiniBatches,
)
from krrood.probabilistic_models.learning.structure.pruning_and_growing.exceptions import (
    PrunedFractionOutOfRangeError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
    EdgeMask,
    EdgeValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.exceptions import (
    RootIsNotOneSumUnitError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.has_parameter_arrays import (
    HasParameterArrays,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    InnerLayer,
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    SparseEdgeMatrix,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.inner_layer_edge import (
    InnerLayerEdges,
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
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structural_query import (
    LogProbabilitiesOfLayers,
)


# %% expected edge counts


@dataclass(kw_only=True)
class ExpectedEdgeCounts:
    """
    The expected number of rows that pass through every sum edge of a circuit, called
    the flow of the edge in :cite:`dang2022sparse`.
    """

    counts_of_sum_layers: list[EdgeValues]
    """
    The expected counts of every sum layer, in the order of :meth:`Layer.all_layers`,
    each in the order of the layer's :attr:`InnerLayer.inner_layer_edges`.
    """

    @classmethod
    def from_rows(
        cls,
        *,
        learning: TensorizedExpectationMaximization,
        data: BackendArray,
        mini_batches: MiniBatches,
    ) -> Self:
        """
        :param learning: Expectation maximization of the circuit whose expected edge
            counts are computed.
        :param data: The encoded rows, on the backend of the circuit's parameters.
        :param mini_batches: How the rows are split into batches.
        :return: The expected edge counts of the circuit over the rows.
        """
        statistics = learning.start_training(
            arguments=(data,), mini_batches=mini_batches
        ).statistics_of_every_row()
        return cls(
            counts_of_sum_layers=[
                # rounding can leave a vanishing count slightly negative
                np.maximum(
                    HasParameterArrays.host_copy(
                        array=layer.edges.edge_values(stored=layer_statistics.counts)
                    ),
                    0.0,
                )
                for layer, layer_statistics in zip(
                    learning.learned_layers(root=learning.layer), statistics
                )
                if isinstance(layer_statistics, EdgeCounts)
            ]
        )


# %% pruning


@dataclass(kw_only=True)
class LeastUsedEdgePruning:
    """
    Removes a share of all sum edges, those of least expected count ranked over the
    whole circuit, the eFlow heuristic of :cite:`dang2022sparse`; every sum unit keeps
    its edge of largest count, and the units that lose every parent are removed too.
    """

    pruned_fraction: float = 0.75
    """
    The share of the sum edges to remove.
    """

    def __post_init__(self) -> None:
        """
        :raises PrunedFractionOutOfRangeError: If the share is not between zero and one.
        """
        if not 0.0 <= self.pruned_fraction <= 1.0:
            raise PrunedFractionOutOfRangeError(pruned_fraction=self.pruned_fraction)

    def kept_edges(
        self, *, root: Layer, expected_edge_counts: ExpectedEdgeCounts
    ) -> list[EdgeMask]:
        """
        :param root: The root of the circuit.
        :param expected_edge_counts: The expected counts of the circuit's sum edges.
        :return: Whether every edge of every sum layer is kept, laid out as
            :attr:`ExpectedEdgeCounts.counts_of_sum_layers`.
        """
        counts = expected_edge_counts.counts_of_sum_layers
        all_counts = np.concatenate(counts)
        is_kept = np.ones(len(all_counts), dtype=bool)
        is_kept[
            np.argsort(all_counts, kind="stable")[
                : int(self.pruned_fraction * len(all_counts))
            ]
        ] = False
        is_kept_by_layer = np.split(
            is_kept, np.cumsum([len(layer_counts) for layer_counts in counts])[:-1]
        )
        sum_layers = [
            layer for layer in root.all_layers() if isinstance(layer, SumLayer)
        ]
        for layer, layer_counts, layer_is_kept in zip(
            sum_layers, counts, is_kept_by_layer
        ):
            nodes = layer.inner_layer_edges.nodes
            # edges by unit, largest count first; the first edge of every unit is its best
            by_unit = np.lexsort((-layer_counts, nodes))
            is_first_of_unit = np.ones(len(by_unit), dtype=bool)
            is_first_of_unit[1:] = nodes[by_unit][1:] != nodes[by_unit][:-1]
            layer_is_kept[by_unit[is_first_of_unit]] = True
        return is_kept_by_layer

    def pruned_root(
        self, *, root: Layer, expected_edge_counts: ExpectedEdgeCounts
    ) -> Layer:
        """
        :param root: The root of the circuit, with numpy parameters.
        :param expected_edge_counts: The expected counts of the circuit's sum edges.
        :return: The root of the pruned circuit.
        """
        kept_by_layer = dict(
            zip(
                [layer for layer in root.all_layers() if isinstance(layer, SumLayer)],
                self.kept_edges(root=root, expected_edge_counts=expected_edge_counts),
            )
        )
        rebuilt: dict[Layer, Layer] = {}
        for layer in reversed(root.all_layers()):
            if not isinstance(layer, InnerLayer):
                rebuilt[layer] = layer
                continue
            child_layers = [rebuilt[child_layer] for child_layer in layer.child_layers]
            if not isinstance(layer, SumLayer):
                rebuilt[layer] = layer.copy_with_child_layers(child_layers=child_layers)
                continue
            rebuilt[layer] = self.pruned_sum_layer(
                layer=layer, child_layers=child_layers, kept=kept_by_layer[layer]
            )
        return rebuilt[root].prune(log_probabilities=LogProbabilitiesOfLayers())

    @staticmethod
    def pruned_sum_layer(
        *, layer: SumLayer, child_layers: list[Layer], kept: EdgeMask
    ) -> SumLayer:
        """
        :param layer: A sum layer of the circuit.
        :param child_layers: Its rebuilt child layers.
        :param kept: Whether every edge of the layer is kept.
        :return: The sum layer of the kept edges, their weights renormalized.
        """
        edges = layer.inner_layer_edges
        pruned = SumLayer.from_edges(
            child_layers=child_layers,
            edges=InnerLayerEdges(
                nodes=edges.nodes[kept],
                child_layer_indices=edges.child_layer_indices[kept],
                child_nodes=edges.child_nodes[kept],
            ),
            log_weights=HasParameterArrays.host_copy(array=layer.edge_log_weights)[
                kept
            ],
            number_of_nodes=layer.number_of_nodes,
            edge_matrix_type=SparseEdgeMatrix,
        )
        pruned.normalize_own()
        return pruned


# %% growing


@dataclass(kw_only=True)
class UnitDuplication:
    """
    Copies every unit below the root of a circuit, the growing of algorithm 3 of
    :cite:`dang2022sparse`: a sum edge from unit n to unit c becomes the edges from n
    and its copy to c and its copy, each weight multiplied by noise around one; the copy
    of a product unit multiplies the copies of its children.
    """

    noise_variance: float = 0.1
    """
    The variance of the normal noise around one that every copied weight is multiplied
    with.
    """

    def grown_root(
        self, *, root: Layer, random_number_generator: np.random.Generator
    ) -> Layer:
        """
        :param root: The root of the circuit, a single sum unit with numpy parameters.
        :param random_number_generator: The generator that draws the noise.
        :return: The root of the grown circuit, one sum unit that mixes the original
            and the copied children of the root.
        :raises RootIsNotOneSumUnitError: If the root is not a single sum unit.
        """
        if not isinstance(root, SumLayer) or root.number_of_nodes != 1:
            raise RootIsNotOneSumUnitError(root=root)
        grown: dict[Layer, Layer] = {}
        for layer in reversed(root.all_layers()):
            if not isinstance(layer, InnerLayer):
                grown[layer] = type(layer).concatenate(layers=[layer, layer])
                continue
            child_layers = [grown[child_layer] for child_layer in layer.child_layers]
            if isinstance(layer, SumLayer):
                grown[layer] = self.grown_sum_layer(
                    layer=layer,
                    child_layers=child_layers,
                    copies_of_units=1 if layer is root else 2,
                    random_number_generator=random_number_generator,
                )
            else:
                grown[layer] = self.grown_product_layer(
                    layer=layer, child_layers=child_layers
                )
        return grown[root]

    @staticmethod
    def grown_product_layer(
        *, layer: ProductLayer, child_layers: list[Layer]
    ) -> ProductLayer:
        """
        :param layer: A product layer of the circuit.
        :param child_layers: Its grown child layers, each the original units followed
            by their copies.
        :return: The product layer of the original units followed by their copies.
        """
        edges = layer.inner_layer_edges
        child_sizes = np.array([child.number_of_nodes for child in layer.child_layers])
        copied = InnerLayerEdges(
            nodes=edges.nodes + layer.number_of_nodes,
            child_layer_indices=edges.child_layer_indices,
            child_nodes=edges.child_nodes + child_sizes[edges.child_layer_indices],
        )
        return ProductLayer.from_edges(
            child_layers=child_layers,
            edges=InnerLayerEdges.concatenate(parts=[edges, copied]),
            number_of_nodes=2 * layer.number_of_nodes,
            edge_matrix_type=type(layer.edges),
        )

    def grown_sum_layer(
        self,
        *,
        layer: SumLayer,
        child_layers: list[Layer],
        copies_of_units: int,
        random_number_generator: np.random.Generator,
    ) -> SumLayer:
        """
        :param layer: A sum layer of the circuit.
        :param child_layers: Its grown child layers, each the original units followed
            by their copies.
        :param copies_of_units: How many units the grown layer holds per unit of the
            layer, the original among them.
        :param random_number_generator: The generator that draws the noise.
        :return: The sum layer whose every unit mixes the original and the copied
            children with noisy copies of the original weights, normalized.
        """
        edges = layer.inner_layer_edges
        log_weights = HasParameterArrays.host_copy(
            array=layer.normalized_edge_log_weights
        )
        child_sizes = np.array([child.number_of_nodes for child in layer.child_layers])
        shift = child_sizes[edges.child_layer_indices]
        parts = [
            InnerLayerEdges(
                nodes=edges.nodes + unit_copy * layer.number_of_nodes,
                child_layer_indices=edges.child_layer_indices,
                child_nodes=edges.child_nodes + child_copy * shift,
            )
            for unit_copy in range(copies_of_units)
            for child_copy in range(2)
        ]
        noise = random_number_generator.normal(
            1.0, np.sqrt(self.noise_variance), size=len(parts) * len(log_weights)
        )
        # a weight that the noise makes non-positive becomes the smallest positive one
        noise = np.clip(noise, np.finfo(float).tiny, None)
        grown = SumLayer.from_edges(
            child_layers=child_layers,
            edges=InnerLayerEdges.concatenate(parts=parts),
            log_weights=np.tile(log_weights, len(parts)) + np.log(noise),
            number_of_nodes=copies_of_units * layer.number_of_nodes,
            edge_matrix_type=SparseEdgeMatrix,
        )
        grown.normalize_own()
        return grown


# %% relearning


@dataclass(kw_only=True)
class CircuitRelearning(ABC):
    """
    Learns the parameters of a circuit after every change of its structure, and scores
    it on validation rows.
    """

    @abstractmethod
    def relearned_circuit(
        self, *, circuit: LayeredProbabilisticCircuit
    ) -> LayeredProbabilisticCircuit:
        """
        :param circuit: A circuit with numpy parameters.
        :return: The circuit with learned parameters, on the backend it was learned on.
        """
        raise NotImplementedError

    @abstractmethod
    def expected_edge_counts(
        self, *, circuit: LayeredProbabilisticCircuit
    ) -> ExpectedEdgeCounts:
        """
        :param circuit: A circuit as :meth:`relearned_circuit` returns it.
        :return: The expected counts of its sum edges over the training rows.
        """
        raise NotImplementedError

    @abstractmethod
    def validation_log_likelihood(
        self, *, circuit: LayeredProbabilisticCircuit
    ) -> float:
        """
        :param circuit: A circuit as :meth:`relearned_circuit` returns it.
        :return: The mean log-likelihood of the validation rows under the circuit.
        """
        raise NotImplementedError


# %% pruning and growing


@dataclass(kw_only=True)
class PruningAndGrowingRun:
    """
    The circuit pruning and growing kept, and the validation log-likelihood of every
    circuit it learned.
    """

    circuit: LayeredProbabilisticCircuit
    """
    The circuit of highest validation log-likelihood.
    """

    validation_log_likelihoods: list[float]
    """
    The mean validation log-likelihood of the starting circuit and of the circuit after
    every iteration.
    """


@dataclass(kw_only=True)
class PruningAndGrowing(DependsOnSeedSequence):
    """
    Alternates pruning, growing and relearning the parameters of a trained circuit
    :cite:`dang2022sparse`, until an iteration does not raise the validation log-
    likelihood or the most iterations are done.

    Every fit draws the noise of its growing from a new generator of its seed sequence,
    so a repeated fit repeats the circuits.
    """

    pruning: LeastUsedEdgePruning = field(default_factory=LeastUsedEdgePruning)
    """
    The pruning of every iteration.
    """

    unit_duplication: UnitDuplication = field(default_factory=UnitDuplication)
    """
    The growing of every iteration.
    """

    most_iterations: int = 3
    """
    The most prune, grow and relearn iterations.
    """

    def fit(
        self, *, circuit: LayeredProbabilisticCircuit, relearning: CircuitRelearning
    ) -> PruningAndGrowingRun:
        """
        :param circuit: The trained starting circuit, as
            :meth:`CircuitRelearning.relearned_circuit` returns it; its root is a single
            sum unit.
        :param relearning: The relearning of the parameters after every iteration.
        :return: The circuit before the first iteration that did not raise the
            validation log-likelihood.
        """
        random_number_generator = self.seed_sequence.random_number_generator()
        best = circuit
        validation_log_likelihoods = [
            relearning.validation_log_likelihood(circuit=circuit)
        ]
        for _ in range(self.most_iterations):
            pruned = self.pruning.pruned_root(
                root=best.to_namespace(namespace=np).root,
                expected_edge_counts=relearning.expected_edge_counts(circuit=best),
            )
            grown = self.unit_duplication.grown_root(
                root=pruned, random_number_generator=random_number_generator
            )
            candidate = relearning.relearned_circuit(
                circuit=LayeredProbabilisticCircuit(
                    variables=best.variables, root=grown
                )
            )
            validation_log_likelihoods.append(
                relearning.validation_log_likelihood(circuit=candidate)
            )
            if not validation_log_likelihoods[-1] > max(
                validation_log_likelihoods[:-1]
            ):
                break
            best = candidate
        return PruningAndGrowingRun(
            circuit=best, validation_log_likelihoods=validation_log_likelihoods
        )
