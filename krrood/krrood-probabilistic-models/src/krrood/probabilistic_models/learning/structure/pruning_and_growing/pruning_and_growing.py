"""
Structure learning of sparse circuits by pruning and growing :cite:`dang2022sparse`:

remove the sum edges of least flow on the data, copy every unit with noisy weights, and
relearn the parameters, for as long as the validation log-likelihood rises.
"""

from __future__ import annotations

# %% imports
from abc import ABC, abstractmethod
import dataclasses
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from typing_extensions import Self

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
    RootIsNotOneSumUnitError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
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


# %% edge flows


@dataclass(kw_only=True)
class EdgeFlows:
    """
    The flow of every sum edge of a circuit summed over rows, the expected number of
    rows that pass through the edge.
    """

    flows_of_sum_layers: list[npt.NDArray[np.float64]]
    """
    The flows of every sum layer, in the order of :meth:`Layer.all_layers`, each in the
    order of the layer's :attr:`InnerLayer.inner_layer_edges`.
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
        :param learning: Expectation maximization of the circuit whose flows are
            computed.
        :param data: The encoded rows, on the backend of the circuit's parameters.
        :param mini_batches: How the rows are split into batches.
        :return: The flows of the circuit over the rows.
        """
        statistics = learning.start_training(
            arguments=(data,), mini_batches=mini_batches
        ).statistics_of_every_row()
        return cls(
            flows_of_sum_layers=[
                # rounding can leave a vanishing flow slightly negative
                np.maximum(
                    HasParameterArrays.host_copy(
                        layer.edges.edge_values(stored=layer_statistics.counts)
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
class EdgeFlowPruning:
    """
    Removes a share of all sum edges, those of least flow ranked over the whole circuit,
    the eFlow heuristic of :cite:`dang2022sparse`; every sum unit keeps its edge of
    largest flow, and the units that lose every parent are removed with their edges.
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
        self, *, root: Layer, edge_flows: EdgeFlows
    ) -> list[npt.NDArray[np.bool_]]:
        """
        :param root: The root of the circuit.
        :param edge_flows: The flows of the circuit's sum edges.
        :return: Whether every edge of every sum layer is kept, laid out as
            :attr:`EdgeFlows.flows_of_sum_layers`.
        """
        flows = edge_flows.flows_of_sum_layers
        all_flows = np.concatenate(flows)
        is_kept = np.ones(len(all_flows), dtype=bool)
        is_kept[
            np.argsort(all_flows, kind="stable")[
                : int(self.pruned_fraction * len(all_flows))
            ]
        ] = False
        is_kept_by_layer = np.split(
            is_kept, np.cumsum([len(layer_flows) for layer_flows in flows])[:-1]
        )
        sum_layers = [
            layer for layer in root.all_layers() if isinstance(layer, SumLayer)
        ]
        for layer, layer_flows, layer_is_kept in zip(
            sum_layers, flows, is_kept_by_layer
        ):
            nodes = layer.inner_layer_edges.nodes
            # edges by unit, largest flow first; the first edge of every unit is its best
            by_unit = np.lexsort((-layer_flows, nodes))
            is_first_of_unit = np.ones(len(by_unit), dtype=bool)
            is_first_of_unit[1:] = nodes[by_unit][1:] != nodes[by_unit][:-1]
            layer_is_kept[by_unit[is_first_of_unit]] = True
        return is_kept_by_layer

    def pruned_root(self, *, root: Layer, edge_flows: EdgeFlows) -> Layer:
        """
        :param root: The root of the circuit, with numpy parameters.
        :param edge_flows: The flows of the circuit's sum edges.
        :return: The root of the pruned circuit.
        """
        kept_by_layer = dict(
            zip(
                [layer for layer in root.all_layers() if isinstance(layer, SumLayer)],
                self.kept_edges(root=root, edge_flows=edge_flows),
            )
        )
        rebuilt: dict[Layer, Layer] = {}
        for layer in reversed(root.all_layers()):
            if not isinstance(layer, InnerLayer):
                rebuilt[layer] = layer
                continue
            child_layers = [rebuilt[child_layer] for child_layer in layer.child_layers]
            if not isinstance(layer, SumLayer):
                rebuilt[layer] = layer.copy_with_child_layers(child_layers)
                continue
            rebuilt[layer] = self.pruned_sum_layer(
                layer=layer, child_layers=child_layers, kept=kept_by_layer[layer]
            )
        return rebuilt[root].prune(LogProbabilitiesOfLayers())

    @staticmethod
    def pruned_sum_layer(
        *, layer: SumLayer, child_layers: list[Layer], kept: npt.NDArray[np.bool_]
    ) -> SumLayer:
        """
        :param layer: A sum layer of the circuit.
        :param child_layers: Its rebuilt child layers.
        :param kept: Whether every edge of the layer is kept.
        :return: The sum layer of the kept edges, their weights renormalized.
        """
        edges = layer.inner_layer_edges
        pruned = SumLayer.from_edges(
            child_layers,
            InnerLayerEdges(
                edges.nodes[kept],
                edges.child_layer_indices[kept],
                edges.child_nodes[kept],
            ),
            HasParameterArrays.host_copy(layer.edge_log_weights)[kept],
            layer.number_of_nodes,
            SparseEdgeMatrix,
        )
        pruned.normalize_own()
        return pruned


# %% growing


@dataclass(kw_only=True)
class Growing:
    """
    Copies every unit below the root of a circuit, algorithm 3 of
    :cite:`dang2022sparse`: a sum edge from unit n to unit c becomes the edges from n
    and its copy to c and its copy, each weight multiplied by noise around one; the copy
    of a product unit multiplies the copies of its children.
    """

    noise_variance: float = 0.1
    """
    The variance of the normal noise around one that every copied weight is multiplied
    with.
    """

    seed: int = 0
    """
    The seed of the noise.
    """

    def grown_root(self, *, root: Layer) -> Layer:
        """
        :param root: The root of the circuit, a single sum unit with numpy parameters.
        :return: The root of the grown circuit, one sum unit that mixes the original
            and the copied children of the root.
        :raises RootIsNotOneSumUnitError: If the root is not a single sum unit.
        """
        if not isinstance(root, SumLayer) or root.number_of_nodes != 1:
            raise RootIsNotOneSumUnitError(root=root)
        random_number_generator = np.random.default_rng(self.seed)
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
            edges.nodes + layer.number_of_nodes,
            edges.child_layer_indices,
            edges.child_nodes + child_sizes[edges.child_layer_indices],
        )
        return ProductLayer.from_edges(
            child_layers,
            InnerLayerEdges.concatenate([edges, copied]),
            2 * layer.number_of_nodes,
            type(layer.edges),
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
        :param random_number_generator: The source of the noise.
        :return: The sum layer whose every unit mixes the original and the copied
            children with noisy copies of the original weights, normalized.
        """
        edges = layer.inner_layer_edges
        log_weights = HasParameterArrays.host_copy(layer.normalized_edge_log_weights)
        child_sizes = np.array([child.number_of_nodes for child in layer.child_layers])
        shift = child_sizes[edges.child_layer_indices]
        parts = [
            InnerLayerEdges(
                edges.nodes + unit_copy * layer.number_of_nodes,
                edges.child_layer_indices,
                edges.child_nodes + child_copy * shift,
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
            child_layers,
            InnerLayerEdges.concatenate(parts),
            np.tile(log_weights, len(parts)) + np.log(noise),
            copies_of_units * layer.number_of_nodes,
            SparseEdgeMatrix,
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
    def edge_flows(self, *, circuit: LayeredProbabilisticCircuit) -> EdgeFlows:
        """
        :param circuit: A circuit as :meth:`relearned_circuit` returns it.
        :return: The flows of its sum edges over the training rows.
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
class PruningAndGrowing:
    """
    Alternates pruning, growing and relearning the parameters of a trained circuit
    :cite:`dang2022sparse`, until an iteration does not raise the validation log-
    likelihood or the most iterations are done.
    """

    pruning: EdgeFlowPruning = field(default_factory=EdgeFlowPruning)
    """
    The pruning of every iteration.
    """

    growing: Growing = field(default_factory=Growing)
    """
    The growing of the first iteration; every later one adds the iteration's number to
    its seed.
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
        best = circuit
        validation_log_likelihoods = [
            relearning.validation_log_likelihood(circuit=circuit)
        ]
        for iteration in range(self.most_iterations):
            pruned = self.pruning.pruned_root(
                root=best.to_namespace(np).root,
                edge_flows=relearning.edge_flows(circuit=best),
            )
            grown = dataclasses.replace(
                self.growing, seed=self.growing.seed + iteration
            ).grown_root(root=pruned)
            candidate = relearning.relearned_circuit(
                circuit=LayeredProbabilisticCircuit(best.variables, grown)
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
