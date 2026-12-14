"""
Small discrete circuits with known parameters for the tests of the tractable
regularization, and the learners of each differentiable array backend.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass
from types import ModuleType

import numpy as np
from array_api_compat import is_jax_namespace
from krrood.random_events.set import Set
from krrood.random_events.variable import Symbolic
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.parameters.expectation_maximization.jax_expectation_maximization import (
    JaxExpectationMaximization,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.tensorized_expectation_maximization import (
    TensorizedExpectationMaximization,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.torch_expectation_maximization import (
    TorchExpectationMaximization,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    EdgeMatrix,
    SparseEdgeMatrix,
    SparseEntries,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.discrete_layer import (
    SymbolicLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table import (
    DenseProbabilityTable,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)


# %% shared mixture of products


@dataclass(kw_only=True)
class SharedProductsCase:
    """
    A circuit over a letter of three states and a flag of two: two products of one
    letter and one flag node each, mixed by two mixtures, and a root that mixes both
    mixtures and the second product directly, so the products have two parent layers.
    """

    letter_probabilities: tuple[tuple[float, ...], ...] = (
        (0.2, 0.3, 0.5),
        (0.6, 0.3, 0.1),
    )
    """
    The probabilities of the letter under each product.
    """

    flag_probabilities: tuple[tuple[float, ...], ...] = ((0.9, 0.1), (0.4, 0.6))
    """
    The probabilities of the flag under each product.
    """

    mixture_weights: tuple[tuple[float, ...], ...] = ((0.3, 0.7), (0.6, 0.4))
    """
    The weights of both products under each mixture.
    """

    root_weights: tuple[float, ...] = (0.5, 0.3, 0.2)
    """
    The weights of the first mixture, the second mixture and the second product.
    """

    @property
    def variables(self) -> SortedSet:
        """
        :return: The letter and the flag.
        """
        return SortedSet(
            [
                Symbolic(name="letter", domain=Set.from_iterable(iterable="abc")),
                Symbolic(name="flag", domain=Set.from_iterable(iterable="01")),
            ]
        )

    def products(self, *, namespace: ModuleType) -> ProductLayer:
        """
        :param namespace: The array namespace of the parameters.
        :return: The two products of a letter and a flag node.
        """
        letter = SymbolicLayer(
            node_variables=np.full(2, 1, dtype=np.int64),
            states=np.arange(3),
            table=DenseProbabilityTable(
                log_probabilities=namespace.asarray(np.log(self.letter_probabilities))
            ),
        )
        flag = SymbolicLayer(
            node_variables=np.full(2, 0, dtype=np.int64),
            states=np.arange(2),
            table=DenseProbabilityTable(
                log_probabilities=namespace.asarray(np.log(self.flag_probabilities))
            ),
        )
        return ProductLayer.node_wise_product_of(child_layers=[letter, flag])

    def circuit(
        self,
        *,
        namespace: ModuleType,
        edge_matrix_type: type[EdgeMatrix] = SparseEdgeMatrix,
    ) -> LayeredProbabilisticCircuit:
        """
        :param namespace: The array namespace of the parameters.
        :param edge_matrix_type: The type of matrix every inner layer stores its edges
            in.
        :return: The circuit.
        """
        products = self.products(namespace=namespace)
        products.store_edges_as(edge_matrix_type=edge_matrix_type)
        mixtures = SumLayer.from_entries(
            child_layers=[products],
            log_weights=SparseEntries(
                data=namespace.asarray(np.log(np.ravel(self.mixture_weights))),
                rows=np.array([0, 0, 1, 1]),
                columns=np.array([0, 1, 0, 1]),
            ),
            number_of_nodes=2,
            edge_matrix_type=edge_matrix_type,
        )
        root = SumLayer.from_entries(
            child_layers=[mixtures, products],
            log_weights=SparseEntries(
                data=namespace.asarray(np.log(self.root_weights)),
                rows=np.zeros(3, dtype=np.int64),
                columns=np.array([0, 1, 3]),
            ),
            number_of_nodes=1,
            edge_matrix_type=edge_matrix_type,
        )
        return LayeredProbabilisticCircuit(variables=self.variables, root=root)

    def rows(self) -> np.ndarray:
        """
        :return: Rows of the flag and the letter, as the layers read them.
        """
        return np.array(
            [[0, 0], [0, 1], [1, 2], [1, 2], [0, 0], [1, 1], [0, 2], [1, 0]],
            dtype=float,
        )

    def product_entropies(self) -> np.ndarray:
        """
        :return: The entropy of both products, the sums of their leaf entropies.
        """
        return entropy_of_rows(np.array(self.letter_probabilities)) + entropy_of_rows(
            np.array(self.flag_probabilities)
        )

    def mixture_entropies(self) -> np.ndarray:
        """
        :return: The entropy of both mixtures over the leaves and their own latent
            variable.
        """
        weights = np.array(self.mixture_weights)
        return entropy_of_rows(weights) + weights @ self.product_entropies()

    def root_entropy(self) -> float:
        """
        :return: The entropy of the root over the leaves and every latent variable.
        """
        weights = np.array(self.root_weights)
        children = np.concatenate(
            [self.mixture_entropies(), self.product_entropies()[1:]]
        )
        return float(entropy_of_rows(weights[np.newaxis])[0] + weights @ children)


def entropy_of_rows(probabilities: np.ndarray) -> np.ndarray:
    """
    :param probabilities: One distribution per row.
    :return: The entropy of every row.
    """
    return -np.sum(probabilities * np.log(probabilities), axis=1)


# %% learners


def expectation_maximization_of(
    *, namespace: ModuleType, root: Layer, **settings
) -> TensorizedExpectationMaximization:
    """
    :param namespace: The array namespace of the circuit's parameters, jax or torch.
    :param root: The root layer of the circuit.
    :param settings: The other fields of the expectation maximization.
    :return: The expectation maximization of the circuit with that backend.
    """
    if is_jax_namespace(namespace):
        return JaxExpectationMaximization(layer=root, **settings)
    return TorchExpectationMaximization(layer=root, **settings)
