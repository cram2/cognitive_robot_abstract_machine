"""
The datasets of the causal structure learning benchmark: random directed acyclic graphs
with hidden nodes, the mechanism each child follows given its parents, the rows sampled
from them, and how strongly their columns' scale reveals the causal order.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum

import networkx
import numpy as np
import numpy.typing as npt
import pandas as pd

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
)
from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)

from experiments.causal_structure_learning.exceptions import (
    NoGraphWithEnoughHiddenCauses,
)

# %% mechanisms


class Mechanism(StrEnum):
    """
    How every child depends on its parents in a dataset.
    """

    NOISY_OR = "noisy-or"
    """
    Binary columns; each active parent causes the child with its own strength, besides a
    leak :cite:p:`pearl1988probabilistic`.
    """

    CATEGORICAL = "categorical"
    """
    Columns of three levels; each row of a child's conditional table is drawn from a
    uniform Dirichlet distribution.
    """

    LINEAR_GAUSSIAN = "linear gaussian"
    """
    A weighted sum of the parents plus Gaussian noise.
    """

    LINEAR_NON_GAUSSIAN = "linear non-gaussian"
    """
    A weighted sum of the parents plus uniform or Laplace noise
    :cite:p:`shimizu2011directlingam`.
    """

    NONLINEAR_ADDITIVE = "nonlinear additive"
    """
    A sum of one nonlinear function per parent plus Gaussian noise
    :cite:p:`buhlmann2014cam`.
    """

    @property
    def is_discrete(self) -> bool:
        """
        :return: Whether the columns take a few levels rather than real values.
        """
        return self in (Mechanism.NOISY_OR, Mechanism.CATEGORICAL)


@dataclass(kw_only=True)
class NodeMechanism(ABC):
    """
    How one node's values follow from its parents' values.
    """

    parents: list[str]
    """
    The names of the node's parents, in the order the mechanism reads them.
    """

    @abstractmethod
    def sample(
        self,
        *,
        parent_values: list[npt.NDArray],
        generator: np.random.Generator,
        count: int,
    ) -> npt.NDArray:
        """
        :param parent_values: One array of values per parent, in the order of
            :attr:`parents`, each of length ``count``.
        :param generator: The source of randomness.
        :param count: How many values to draw.
        :return: The node's values.
        """


@dataclass(kw_only=True)
class DiscreteNodeMechanism(NodeMechanism, ABC):
    """
    A mechanism over the levels ``0, ..., level_count - 1``, whose conditional
    probabilities are known exactly.
    """

    @property
    @abstractmethod
    def level_count(self) -> int:
        """
        :return: How many levels the node takes.
        """

    @abstractmethod
    def probabilities(self, *, parent_values: list[npt.NDArray]) -> npt.NDArray:
        """
        :param parent_values: One array of levels per parent, all of one length.
        :return: One row per entry of the arrays: the probability of each level.
        """

    def sample(
        self,
        *,
        parent_values: list[npt.NDArray],
        generator: np.random.Generator,
        count: int,
    ) -> npt.NDArray:
        probabilities = np.broadcast_to(
            self.probabilities(parent_values=parent_values),
            (count, self.level_count),
        )
        draws = generator.random(count)[:, None]
        return np.minimum(
            (draws > probabilities.cumsum(axis=1)).sum(axis=1), self.level_count - 1
        )


@dataclass(kw_only=True)
class NoisyOrMechanism(DiscreteNodeMechanism):
    """
    Pearl's noisy-or: the node is off only if the leak and every active parent fail to
    turn it on, each independently.
    """

    strengths: list[float]
    """
    The probability that each parent, when on, turns the node on.
    """

    leak: float
    """
    The probability that the node turns on with every parent off.
    """

    @property
    def level_count(self) -> int:
        return 2

    def probabilities(self, *, parent_values: list[npt.NDArray]) -> npt.NDArray:
        off = np.full(len(parent_values[0]) if parent_values else 1, 1.0 - self.leak)
        for values, strength in zip(parent_values, self.strengths):
            off = off * np.where(values == 1, 1.0 - strength, 1.0)
        return np.stack([off, 1.0 - off], axis=1)


@dataclass(kw_only=True)
class CategoricalMechanism(DiscreteNodeMechanism):
    """
    A conditional probability table.
    """

    table: npt.NDArray
    """
    The probabilities of the node's levels, indexed by the parents' levels first.
    """

    @property
    def level_count(self) -> int:
        return self.table.shape[-1]

    def probabilities(self, *, parent_values: list[npt.NDArray]) -> npt.NDArray:
        if not parent_values:
            return self.table[None, :]
        return self.table[tuple(parent_values)]


class NoiseDistribution(StrEnum):
    """
    The distribution of a continuous node's noise, each of unit variance.
    """

    GAUSSIAN = "gaussian"
    UNIFORM = "uniform"
    LAPLACE = "laplace"

    def sample(self, *, generator: np.random.Generator, count: int) -> npt.NDArray:
        """
        :param generator: The source of randomness.
        :param count: How many values to draw.
        :return: Draws of zero mean and unit variance.
        """
        match self:
            case NoiseDistribution.GAUSSIAN:
                return generator.standard_normal(count)
            case NoiseDistribution.UNIFORM:
                return generator.uniform(-np.sqrt(3.0), np.sqrt(3.0), count)
            case NoiseDistribution.LAPLACE:
                return generator.laplace(0.0, 1.0 / np.sqrt(2.0), count)


@dataclass(kw_only=True)
class LinearMechanism(NodeMechanism):
    """
    A weighted sum of the parents plus noise.
    """

    weights: list[float]
    """
    The weight of each parent.
    """

    noise: NoiseDistribution
    """
    The distribution of the noise.
    """

    def sample(
        self,
        *,
        parent_values: list[npt.NDArray],
        generator: np.random.Generator,
        count: int,
    ) -> npt.NDArray:
        return sum(
            (weight * values for weight, values in zip(self.weights, parent_values)),
            self.noise.sample(generator=generator, count=count),
        )


class ParentFunction(StrEnum):
    """
    A nonlinear function of one parent in an additive mechanism.
    """

    HYPERBOLIC_TANGENT = "tanh"
    SINE = "sin"
    SQUARE = "square"

    def apply(self, *, values: npt.NDArray) -> npt.NDArray:
        """
        :param values: A parent's values.
        :return: The function of them.
        """
        match self:
            case ParentFunction.HYPERBOLIC_TANGENT:
                return np.tanh(values)
            case ParentFunction.SINE:
                return np.sin(values)
            case ParentFunction.SQUARE:
                return values**2


@dataclass(kw_only=True)
class AdditiveMechanism(NodeMechanism):
    """
    A sum of one weighted nonlinear function per parent plus Gaussian noise.
    """

    weights: list[float]
    """
    The weight of each parent's function.
    """

    functions: list[ParentFunction]
    """
    The function of each parent.
    """

    def sample(
        self,
        *,
        parent_values: list[npt.NDArray],
        generator: np.random.Generator,
        count: int,
    ) -> npt.NDArray:
        return sum(
            (
                weight * function.apply(values=values)
                for weight, function, values in zip(
                    self.weights, self.functions, parent_values
                )
            ),
            NoiseDistribution.GAUSSIAN.sample(generator=generator, count=count),
        )


# %% what a dataset is drawn from


@dataclass(kw_only=True, frozen=True)
class DatasetSpecification:
    """
    What one dataset of the benchmark is drawn from: its graph's size and hidden nodes,
    its mechanism, how many rows it has, and its seed.
    """

    mechanism: Mechanism
    """
    How every child depends on its parents.
    """

    node_count: int
    """
    How many nodes the graph has, hidden ones included.
    """

    hidden_count: int
    """
    How many of them the rows leave out.
    """

    sample_count: int
    """
    How many rows are drawn.
    """

    seed: int
    """
    The seed of the graph, its mechanisms and its rows.
    """

    expected_parent_count: float = 1.5
    """
    How many parents a node has on average.
    """

    @property
    def key(self) -> str:
        """
        :return: A name of the dataset unique within a benchmark, usable as a file name.
        """
        return (
            f"{self.mechanism.name.lower()}.nodes{self.node_count}"
            f".hidden{self.hidden_count}.parents{self.expected_parent_count}"
            f".rows{self.sample_count}.seed{self.seed}"
        )

    def generator(self) -> np.random.Generator:
        """
        :return: The source of randomness of the graph and its mechanisms, the same for
            every sample count, so datasets of more rows share their model.
        """
        return np.random.default_rng(
            [
                self.seed,
                self.node_count,
                self.hidden_count,
                list(Mechanism).index(self.mechanism),
                int(self.expected_parent_count * 1000),
            ]
        )


# %% the model a dataset is drawn from


@dataclass(kw_only=True)
class StructuralCausalModel:
    """
    A directed acyclic graph with hidden nodes and one mechanism per node.
    """

    graph: DirectedGraphWithHiddenNodes
    """
    The graph.
    """

    mechanisms: dict[str, NodeMechanism]
    """
    The mechanism of each node, by its name.
    """

    order: list[str] = field(init=False)
    """
    The nodes in a topological order of the graph.
    """

    def __post_init__(self) -> None:
        """
        Order the nodes topologically, ties broken by name.
        """
        directed = networkx.DiGraph()
        directed.add_nodes_from(self.graph.names)
        directed.add_edges_from(self.graph.directed)
        self.order = list(networkx.lexicographical_topological_sort(directed))

    def sample(
        self,
        *,
        count: int,
        generator: np.random.Generator,
        intervention: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        """
        :param count: How many rows to draw.
        :param generator: The source of randomness.
        :param intervention: Values the nodes it names are set to, cutting them off
            from their parents.
        :return: One column per node, hidden ones included.
        """
        intervention = intervention or {}
        values: dict[str, npt.NDArray] = {}
        for name in self.order:
            if name in intervention:
                values[name] = np.full(count, intervention[name])
                continue
            mechanism = self.mechanisms[name]
            values[name] = mechanism.sample(
                parent_values=[values[parent] for parent in mechanism.parents],
                generator=generator,
                count=count,
            )
        return pd.DataFrame({name: values[name] for name in self.graph.names})

    def ancestors_of(self, *, name: str) -> set[str]:
        """
        :param name: A node's name.
        :return: The names of its ancestors.
        """
        ancestors, frontier = set(), [name]
        while frontier:
            parents = self.mechanisms[frontier.pop()].parents
            frontier.extend(set(parents) - ancestors)
            ancestors |= set(parents)
        return ancestors

    def interventional_distribution(
        self, *, cause: str, level: int, effect: str
    ) -> npt.NDArray:
        """
        :param cause: The node intervened on.
        :param level: The level it is set to.
        :param effect: The node whose distribution is asked for.
        :return: P(effect | do(cause = level)), exactly, by the truncated factorization
            :cite:p:`pearl2009causality` over the effect's ancestors.
        """
        names = [
            name
            for name in self.order
            if name in self.ancestors_of(name=effect) | {effect} and name != cause
        ]
        mechanisms = {name: self.mechanisms[name] for name in names}
        assignments = np.indices(
            [mechanisms[name].level_count for name in names]
        ).reshape(len(names), -1)
        value_of = {name: assignments[index] for index, name in enumerate(names)}
        value_of[cause] = np.full(assignments.shape[1], level)
        weight = np.ones(assignments.shape[1])
        for name in names:
            mechanism = mechanisms[name]
            probabilities = mechanism.probabilities(
                parent_values=[value_of[parent] for parent in mechanism.parents]
            )
            weight = (
                weight
                * np.broadcast_to(
                    probabilities, (assignments.shape[1], mechanism.level_count)
                )[np.arange(assignments.shape[1]), value_of[name]]
            )
        return np.bincount(
            value_of[effect],
            weights=weight,
            minlength=mechanisms[effect].level_count,
        )

    def joint_state_count(self, *, effect: str, cause: str) -> int:
        """
        :param effect: The node whose interventional distribution is asked for.
        :param cause: The node intervened on.
        :return: How many joint states :meth:`interventional_distribution` enumerates.
        """
        return int(
            np.prod(
                [
                    self.mechanisms[name].level_count
                    for name in self.ancestors_of(name=effect) | {effect}
                    if name != cause
                ]
            )
        )


# %% drawing a dataset


@dataclass(kw_only=True)
class DatasetGenerator:
    """
    Draws the model and the rows of a dataset from its specification.
    """

    weight_range: tuple[float, float] = (0.5, 2.0)
    """
    The range of a weight's magnitude, its sign drawn at random :cite:p:`zheng2018dags`.
    """

    strength_range: tuple[float, float] = (0.6, 0.9)
    """
    The range a noisy-or parent's strength is drawn from.
    """

    leak: float = 0.05
    """
    The probability that a noisy-or node turns on with every parent off.
    """

    categorical_level_count: int = 3
    """
    How many levels a categorical node takes.
    """

    maximum_graph_attempts: int = 1000
    """
    How many graphs are drawn at most to find one with enough nodes that can be hidden.
    """

    maximum_hidden_draws: int = 100
    """
    How many sets of hidden nodes are drawn at most from one graph.
    """

    def graph(
        self, *, specification: DatasetSpecification, generator: np.random.Generator
    ) -> DirectedGraphWithHiddenNodes:
        """
        :return: An Erdős–Rényi graph over nodes in a random order, of
            :attr:`DatasetSpecification.expected_parent_count` parents per node on
            average, whose hidden nodes each have at least two observed children.
        :raises NoGraphWithEnoughHiddenCauses: If no graph drawn has enough such nodes.
        """
        names = [f"V{index}" for index in range(specification.node_count)]
        edge_probability = min(
            1.0,
            2 * specification.expected_parent_count / (specification.node_count - 1),
        )
        for _ in range(self.maximum_graph_attempts):
            order = [str(name) for name in generator.permutation(names)]
            directed = [
                (first, second)
                for first, second in itertools.combinations(order, 2)
                if generator.random() < edge_probability
            ]
            hidden = self.hidden_nodes(
                directed=directed,
                names=order,
                count=specification.hidden_count,
                generator=generator,
            )
            if hidden is not None:
                return DirectedGraphWithHiddenNodes(
                    directed=directed, hidden=hidden, isolated=names
                )
        raise NoGraphWithEnoughHiddenCauses(
            hidden_count=specification.hidden_count,
            node_count=specification.node_count,
            attempts=self.maximum_graph_attempts,
        )

    def hidden_nodes(
        self,
        *,
        directed: list[tuple[str, str]],
        names: list[str],
        count: int,
        generator: np.random.Generator,
    ) -> list[str] | None:
        """
        :return: ``count`` nodes drawn at random such that each has at least two children
            outside them, or ``None`` if :attr:`maximum_hidden_draws` draws find none.
        """
        children = {
            name: {child for parent, child in directed if parent == name}
            for name in names
        }
        candidates = [name for name in names if len(children[name]) >= 2]
        if len(candidates) < count:
            return None
        for _ in range(self.maximum_hidden_draws):
            hidden = sorted(
                str(name) for name in generator.permutation(candidates)[:count]
            )
            if all(len(children[name] - set(hidden)) >= 2 for name in hidden):
                return hidden
        return None

    def mechanism(
        self,
        *,
        kind: Mechanism,
        parents: list[str],
        generator: np.random.Generator,
    ) -> NodeMechanism:
        """
        :return: A node's mechanism of the kind, its parameters drawn at random.
        """
        weights = [
            float(generator.uniform(*self.weight_range) * generator.choice([-1, 1]))
            for _ in parents
        ]
        match kind:
            case Mechanism.NOISY_OR:
                return NoisyOrMechanism(
                    parents=parents,
                    strengths=[
                        float(generator.uniform(*self.strength_range)) for _ in parents
                    ],
                    leak=self.leak,
                )
            case Mechanism.CATEGORICAL:
                levels = self.categorical_level_count
                return CategoricalMechanism(
                    parents=parents,
                    table=generator.dirichlet(
                        np.ones(levels), size=[levels] * len(parents)
                    ),
                )
            case Mechanism.LINEAR_GAUSSIAN:
                return LinearMechanism(
                    parents=parents, weights=weights, noise=NoiseDistribution.GAUSSIAN
                )
            case Mechanism.LINEAR_NON_GAUSSIAN:
                return LinearMechanism(
                    parents=parents,
                    weights=weights,
                    noise=[NoiseDistribution.UNIFORM, NoiseDistribution.LAPLACE][
                        int(generator.integers(2))
                    ],
                )
            case Mechanism.NONLINEAR_ADDITIVE:
                return AdditiveMechanism(
                    parents=parents,
                    weights=weights,
                    functions=[
                        list(ParentFunction)[
                            int(generator.integers(len(ParentFunction)))
                        ]
                        for _ in parents
                    ],
                )

    def model(self, *, specification: DatasetSpecification) -> StructuralCausalModel:
        """
        :return: The model the specification's dataset is drawn from.
        """
        generator = specification.generator()
        graph = self.graph(specification=specification, generator=generator)
        return StructuralCausalModel(
            graph=graph,
            mechanisms={
                name: self.mechanism(
                    kind=specification.mechanism,
                    parents=sorted(
                        parent for parent, child in graph.directed if child == name
                    ),
                    generator=generator,
                )
                for name in graph.names
            },
        )

    def dataset(self, *, specification: DatasetSpecification) -> Dataset:
        """
        :return: The specification's dataset.
        """
        model = self.model(specification=specification)
        rows = model.sample(
            count=specification.sample_count,
            generator=np.random.default_rng(
                [specification.seed, specification.sample_count]
            ),
        )
        return Dataset(specification=specification, model=model, all_rows=rows)


# %% a dataset


@dataclass(kw_only=True)
class Dataset:
    """
    The rows of one dataset and the model they were drawn from.
    """

    specification: DatasetSpecification
    """
    What the dataset was drawn from.
    """

    model: StructuralCausalModel
    """
    The model the rows were drawn from.
    """

    all_rows: pd.DataFrame
    """
    The rows, with a column for every node, hidden ones included.
    """

    @property
    def rows(self) -> pd.DataFrame:
        """
        :return: The rows a learner sees: the observed columns, continuous ones scaled to
            unit variance, since the variance of simulated additive noise tends to grow
            along the causal order :cite:p:`reisach2021beware`.
        """
        observed = self.all_rows[self.model.graph.observed_names]
        if self.specification.mechanism.is_discrete:
            return observed.astype(np.int64)
        return (observed - observed.mean()) / observed.std()

    def tiers(self, *, tier_count: int = 3) -> DomainCausalKnowledge:
        """
        :param tier_count: How many tiers to cut the observed nodes into.
        :return: Tiers cut along the true causal order of the observed nodes.
        """
        observed = [
            name for name in self.model.order if name not in self.model.graph.hidden
        ]
        return DomainCausalKnowledge(
            tiers=[
                [str(name) for name in tier]
                for tier in np.array_split(observed, tier_count)
                if len(tier)
            ]
        )

    def adjacency_matrix(self) -> npt.NDArray[np.bool_]:
        """
        :return: Entry ``[i, j]`` holds whether node ``i`` is a parent of node ``j``, in
            the order of the names of the nodes.
        """
        names = self.model.graph.names
        index_of = {name: index for index, name in enumerate(names)}
        adjacency = np.zeros((len(names), len(names)), dtype=bool)
        for parent, child in self.model.graph.directed:
            adjacency[index_of[parent], index_of[child]] = True
        return adjacency

    def variance_sortability(self) -> float | None:
        """
        :return: The share of directed paths along which the unscaled variance grows
            :cite:p:`reisach2021beware`, over every node, hidden ones included.
        """
        return self.sortability(
            scores=self.all_rows[self.model.graph.names].var().to_numpy()
        )

    def coefficient_of_determination_sortability(self) -> float | None:
        """
        :return: The share of directed paths along which the coefficient of
            determination of a node from all others grows :cite:p:`reisach2023scale`,
            over every node, hidden ones included.
        """
        precision = np.linalg.inv(
            np.corrcoef(self.all_rows[self.model.graph.names].to_numpy().T)
        )
        return self.sortability(scores=1.0 - 1.0 / np.diag(precision))

    def sortability(
        self, *, scores: npt.NDArray, tolerance: float = 1e-9
    ) -> float | None:
        """
        :param scores: One score per node, in the order of the names of the nodes.
        :param tolerance: How close two scores count as tied, which counts half.
        :return: The share of directed paths, each counted once per length, from a node
            of a lower score to one of a higher score; ``None`` for a graph without
            edges.
        """
        adjacency = self.adjacency_matrix().astype(np.int64)
        ratio = scores[None, :] / scores[:, None]
        increasing = ratio > 1 + tolerance
        tied = np.abs(ratio - 1) <= tolerance
        paths = adjacency.copy()
        path_count, sorted_count = 0, 0.0
        for _ in range(len(scores) - 1):
            path_count += paths.sum()
            sorted_count += paths[increasing].sum() + 0.5 * paths[tied].sum()
            paths = paths @ adjacency
        if path_count == 0:
            return None
        return float(sorted_count / path_count)
