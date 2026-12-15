"""
Hidden Chow-Liu tree circuits of :cite:`liu2021tractable`: a Chow-Liu tree
:cite:`chow1968approximating` over the variables whose every variable is replaced by a
latent variable with a fixed number of states that the observed variable hangs below.
"""

from __future__ import annotations

# %% imports
import functools
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from krrood.random_events.variable import Continuous, Symbolic, Variable
from scipy.sparse import csr_array, sparray
from scipy.sparse.csgraph import (
    breadth_first_order,
    minimum_spanning_tree,
    shortest_path,
)
from sortedcontainers import SortedSet

from krrood.probabilistic_models.seed_sequence import (
    ComparableSeedSequence,
    DependsOnSeedSequence,
)
from krrood.probabilistic_models.learning.structure.exceptions import (
    LatentStatesMismatchError,
    UnsupportedStructureVariableError,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
    MutualInformationEstimator,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    DenseEdgeValues,
    VariableIndices,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    DenseEdgeMatrix,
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
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.gaussian_layer import (
    GaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table import (
    DenseProbabilityTable,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.symbolic_encoding import (
    SymbolicEncoding,
)


# %% parameters of a tree circuit


@dataclass(kw_only=True)
class ChowLiuTreeParameters(ABC):
    """
    The parameters of the circuit of a tree over variables: the units every variable
    contributes and the weights of the transitions from every unit of a parent to every
    unit of its child.
    """

    @abstractmethod
    def input_layer(self, *, variable_index: int) -> Layer:
        """
        :param variable_index: The index of a variable of the tree.
        :return: The units of the variable.
        """

    @abstractmethod
    def transition_weights(self, *, parent: int | None, child: int) -> DenseEdgeValues:
        """
        :param parent: The index of the parent variable, ``None`` for the root.
        :param child: The index of the child variable.
        :return: The unnormalized weight of every unit of the child given every unit of
            the parent, shape (#units of the parent or 1 for the root, #units of the
            child).
        """


# %% Chow-Liu tree


@dataclass(kw_only=True)
class ChowLiuTree:
    """
    The spanning tree over the variables that maximizes the summed pairwise mutual
    information, rooted at the first variable.
    """

    parents: VariableIndices
    """
    The parent of every variable, ``-1`` for the root.
    """

    order: VariableIndices
    """
    The variables in breadth-first order from the root, parents before children.
    """

    @classmethod
    def from_mutual_information(
        cls, *, mutual_information: npt.NDArray[np.float64]
    ) -> ChowLiuTree:
        """
        :param mutual_information: The symmetric matrix of pairwise mutual information.
        :return: The maximum spanning tree of the complete graph weighted by it.
        """
        # shift the weights to be positive, since the spanning tree reads zero as no edge
        costs = mutual_information.max() + 1.0 - mutual_information
        np.fill_diagonal(costs, 0.0)
        return cls.from_spanning_tree(
            spanning_tree=minimum_spanning_tree(costs), root=0
        )

    @classmethod
    def from_spanning_tree(cls, *, spanning_tree: sparray, root: int) -> ChowLiuTree:
        """
        :param spanning_tree: A spanning tree over the variables, read as undirected.
        :param root: The index of the variable to root the tree at.
        :return: The tree rooted at that variable.
        """
        order, predecessors = breadth_first_order(
            spanning_tree, i_start=root, directed=False, return_predecessors=True
        )
        parents = np.where(predecessors < 0, -1, predecessors)
        return cls(parents=parents.astype(np.int64), order=order.astype(np.int64))

    @property
    def edges(self) -> csr_array:
        """
        :return: The edges of the tree as an adjacency matrix, an entry from every
            child to its parent.
        """
        children = np.flatnonzero(self.parents >= 0)
        return csr_array(
            (np.ones(len(children)), (children, self.parents[children])),
            shape=(len(self.parents), len(self.parents)),
        )

    def rooted_at_centre(self) -> ChowLiuTree:
        """
        :return: The same tree rooted at its centre, the variable whose longest path to
            another variable is shortest; the lowest index among several.
        """
        distances = shortest_path(self.edges, directed=False, unweighted=True)
        return self.from_spanning_tree(
            spanning_tree=self.edges, root=int(np.argmin(distances.max(axis=1)))
        )

    def build_layers(self, *, parameters: ChowLiuTreeParameters) -> SumLayer:
        """
        :param parameters: The parameters of the circuit of the tree.
        :return: The root of the circuit of the tree: per variable and unit of its
            parent, a mixture over the variable's units, each multiplied by the mixtures
            of the variable's children given that unit.
        """
        mixtures: dict[int, SumLayer] = {}
        for variable_index in self.order[::-1].tolist():
            factors = [parameters.input_layer(variable_index=variable_index)]
            factors.extend(
                mixtures.pop(child)
                for child in np.flatnonzero(self.parents == variable_index).tolist()
            )
            units = (
                factors[0]
                if len(factors) == 1
                else ProductLayer.node_wise_product_of(child_layers=factors)
            )
            parent = int(self.parents[variable_index])
            weights = parameters.transition_weights(
                parent=None if parent < 0 else parent, child=variable_index
            )
            rows, columns = np.nonzero(np.ones_like(weights))
            mixtures[variable_index] = SumLayer.from_entries(
                child_layers=[units],
                log_weights=SparseEntries(
                    data=np.log(weights[rows, columns]), rows=rows, columns=columns
                ),
                number_of_nodes=weights.shape[0],
                edge_matrix_type=DenseEdgeMatrix,
            )
        return mixtures[int(self.order[0])]


# %% initial parameters


@dataclass(kw_only=True)
class UniformWeightRange:
    """
    The interval unnormalized initial weights are drawn uniformly from.
    """

    lowest: float = 0.1
    """
    The lowest weight, above zero so that no state or transition starts impossible.
    """

    highest: float = 1.0
    """
    The highest weight.
    """

    def sample(
        self, *, random_number_generator: np.random.Generator, shape: tuple[int, ...]
    ) -> npt.NDArray[np.float64]:
        """
        :param random_number_generator: The source of the weights.
        :param shape: The shape of the weights.
        :return: Weights drawn uniformly from the interval.
        """
        return random_number_generator.uniform(self.lowest, self.highest, size=shape)


@dataclass(kw_only=True)
class GaussianParameters:
    """
    The location and scale of the Gaussian of a variable under every latent state.
    """

    location: npt.NDArray[np.float64]
    """
    The mean under every latent state.
    """

    scale: npt.NDArray[np.float64]
    """
    The standard deviation under every latent state.
    """


@dataclass(kw_only=True)
class InitialParameters(ChowLiuTreeParameters, ABC):
    """
    The parameters a hidden Chow-Liu tree circuit starts from: one input distribution of
    every variable and one transition from every parent's latent state to every child's.
    """

    variables: SortedSet
    """
    The variables of the circuit, one per column of the data.
    """

    data: npt.NDArray[np.float64]
    """
    The rows, encoded as the circuits read them.
    """

    hidden_states: int
    """
    The number of states of every latent variable.
    """

    def input_layer(self, *, variable_index: int) -> Layer:
        """
        :param variable_index: The index of the variable.
        :return: One input distribution of the variable per state of its latent
            variable.
        :raises UnsupportedStructureVariableError: If the variable is neither symbolic
            nor continuous.
        """
        variable: Variable = self.variables[variable_index]
        node_variables = np.full(self.hidden_states, variable_index)
        if isinstance(variable, Symbolic):
            return SymbolicLayer(
                node_variables=node_variables,
                states=np.arange(len(variable.domain.simple_sets)),
                table=DenseProbabilityTable(
                    log_probabilities=np.log(
                        self.symbolic_probabilities(variable_index=variable_index)
                    )
                ),
            )
        if isinstance(variable, Continuous):
            gaussians = self.gaussian_parameters(variable_index=variable_index)
            return GaussianLayer(
                node_variables=node_variables,
                location=gaussians.location,
                log_scale=np.log(gaussians.scale),
            )
        raise UnsupportedStructureVariableError(variable=variable)

    @abstractmethod
    def symbolic_probabilities(self, *, variable_index: int) -> npt.NDArray[np.float64]:
        """
        :param variable_index: The index of a symbolic variable.
        :return: The probability of every state of the variable under every latent
            state, shape (#hidden states, #states).
        """

    @abstractmethod
    def gaussian_parameters(self, *, variable_index: int) -> GaussianParameters:
        """
        :param variable_index: The index of a continuous variable.
        :return: The Gaussian of the variable under every latent state.
        """


@dataclass(kw_only=True)
class RandomInitialParameters(InitialParameters, DependsOnSeedSequence):
    """
    Random initial parameters: categorical probabilities and transition weights drawn
    from :attr:`weight_range` and normalized, Gaussians centered at random values of
    their column with the column's standard deviation.
    """

    seed_sequence: ComparableSeedSequence
    """
    The seed sequence of the parameters.
    """

    weight_range: UniformWeightRange = field(default_factory=UniformWeightRange)
    """
    The interval the categorical probabilities and transition weights are drawn from.
    """

    @functools.cached_property
    def parameter_generator(self) -> np.random.Generator:
        """
        :return: The generator that every parameter of these initial parameters is
            drawn from, in the order they are asked for.
        """
        return self.seed_sequence.random_number_generator()

    def symbolic_probabilities(self, *, variable_index: int) -> npt.NDArray[np.float64]:
        probabilities = self.weight_range.sample(
            random_number_generator=self.parameter_generator,
            shape=(
                self.hidden_states,
                len(self.variables[variable_index].domain.simple_sets),
            ),
        )
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def gaussian_parameters(self, *, variable_index: int) -> GaussianParameters:
        column = self.data[:, variable_index]
        return GaussianParameters(
            location=self.parameter_generator.choice(column, size=self.hidden_states),
            scale=np.full(
                self.hidden_states,
                max(float(column.std()), GaussianLayer.minimum_scale),
            ),
        )

    def transition_weights(self, *, parent: int | None, child: int) -> DenseEdgeValues:
        rows = 1 if parent is None else self.hidden_states
        return self.weight_range.sample(
            random_number_generator=self.parameter_generator,
            shape=(rows, self.hidden_states),
        )


@dataclass(kw_only=True)
class CountedParameters(InitialParameters):
    """
    The maximum likelihood parameters of the rows completed with the state of every
    latent variable, smoothed by :attr:`pseudocount`; step 3 of latent variable
    distillation :cite:`liu2023scaling`.
    """

    latent_states: npt.NDArray[np.int64]
    """
    The state of every latent variable in every row, shape (#rows, #variables).
    """

    pseudocount: float = 0.1
    """
    The count added to every value under every latent state and to every transition.
    """

    def __post_init__(self) -> None:
        """
        :raises LatentStatesMismatchError: If the latent states do not hold one state
            below :attr:`hidden_states` per row and variable.
        """
        if self.latent_states.shape != (len(self.data), len(self.variables)) or (
            self.latent_states.size
            and not 0
            <= self.latent_states.min()
            <= self.latent_states.max()
            < self.hidden_states
        ):
            raise LatentStatesMismatchError(
                shape=self.latent_states.shape,
                expected_shape=(len(self.data), len(self.variables)),
                hidden_states=self.hidden_states,
            )

    def symbolic_probabilities(self, *, variable_index: int) -> npt.NDArray[np.float64]:
        variable = self.variables[variable_index]
        states = SymbolicEncoding(variable=variable).indices_of_hashes(
            values=self.data[:, variable_index]
        )
        counts = np.full(
            (self.hidden_states, len(variable.domain.simple_sets)), self.pseudocount
        )
        np.add.at(counts, (self.latent_states[:, variable_index], states), 1.0)
        return counts / counts.sum(axis=1, keepdims=True)

    def gaussian_parameters(self, *, variable_index: int) -> GaussianParameters:
        column = self.data[:, variable_index]
        latent = self.latent_states[:, variable_index]
        counts = np.bincount(latent, minlength=self.hidden_states)
        rows_per_state = np.maximum(counts, 1)
        location = np.where(
            counts > 0,
            np.bincount(latent, weights=column, minlength=self.hidden_states)
            / rows_per_state,
            column.mean(),
        )
        variance = np.where(
            counts > 1,
            np.bincount(
                latent,
                weights=(column - location[latent]) ** 2,
                minlength=self.hidden_states,
            )
            / rows_per_state,
            column.var(),
        )
        return GaussianParameters(
            location=location,
            scale=np.sqrt(np.maximum(variance, GaussianLayer.minimum_scale**2)),
        )

    def transition_weights(self, *, parent: int | None, child: int) -> DenseEdgeValues:
        child_states = self.latent_states[:, child]
        if parent is None:
            counts = np.full((1, self.hidden_states), self.pseudocount)
            np.add.at(counts, (0, child_states), 1.0)
            return counts
        counts = np.full((self.hidden_states, self.hidden_states), self.pseudocount)
        np.add.at(counts, (self.latent_states[:, parent], child_states), 1.0)
        return counts


# %% hidden Chow-Liu tree


@dataclass(kw_only=True)
class HiddenChowLiuTree(DependsOnSeedSequence):
    """
    Builds a hidden Chow-Liu tree circuit from data.

    Every latent variable is a layer of :attr:`hidden_states` product units, each an
    input distribution of its variable times one mixture over the units of every child.
    """

    variables: SortedSet
    """
    The variables of the circuit, one per column of the data.
    """

    hidden_states: int = 12
    """
    The number of states of every latent variable.
    """

    mutual_information: MutualInformationEstimator = field(
        default_factory=BinnedMutualInformation
    )
    """
    The estimator of the mutual information the tree is spanned over.
    """

    initial_weight_range: UniformWeightRange = field(default_factory=UniformWeightRange)
    """
    The interval the random initial categorical probabilities and transition weights are
    drawn from.
    """

    pseudocount: float = 0.1
    """
    The count added to every value and every transition when the initial parameters are
    counted from latent states.
    """

    def build_circuit(
        self,
        *,
        data: npt.NDArray[np.float64],
        latent_states: npt.NDArray[np.int64] | None = None,
    ) -> LayeredProbabilisticCircuit:
        """
        :param data: The rows, encoded as the circuits read them.
        :param latent_states: The state of every latent variable in every row, shape
            (#rows, #variables); the initial parameters are counted from them, see
            :class:`CountedParameters`, and random if ``None``.
        :return: The hidden Chow-Liu tree circuit with initial numpy parameters.
        """
        tree = ChowLiuTree.from_mutual_information(
            mutual_information=self.mutual_information.estimate(
                variables=self.variables, data=data
            )
        )
        parameters: InitialParameters = (
            RandomInitialParameters(
                variables=self.variables,
                data=data,
                hidden_states=self.hidden_states,
                seed_sequence=self.seed_sequence,
                weight_range=self.initial_weight_range,
            )
            if latent_states is None
            else CountedParameters(
                variables=self.variables,
                data=data,
                hidden_states=self.hidden_states,
                latent_states=latent_states,
                pseudocount=self.pseudocount,
            )
        )
        return LayeredProbabilisticCircuit(
            variables=SortedSet(self.variables),
            root=tree.build_layers(parameters=parameters),
        )
