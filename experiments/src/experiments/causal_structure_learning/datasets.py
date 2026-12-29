"""
The datasets of the causal structure learning benchmark: random directed acyclic graphs
with hidden nodes, the mechanism each child follows given its parents, the rows sampled
from them, and how strongly their columns' scale reveals the causal order.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from pathlib import Path
from enum import StrEnum

import numpy as np
import numpy.typing as npt
import pandas as pd
from krrood.bounds import Bounds

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
)
from krrood.probabilistic_models.causal_structure.graph import GraphNode
from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)

from krrood.patterns.classproperty import classproperty
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence

from experiments.causal_structure_learning.networks import (
    BayesianNetworkFile,
    BayesianNetworkName,
)
from experiments.causal_structure_learning.exceptions import (
    DeterministicNodesNeedRandomContinuousGraphs,
    NoGraphWithEnoughHiddenCauses,
    RegimesNeedRandomDiscreteGraphs,
    TooFewNodesWithParents,
)
from experiments.causal_structure_learning.structural_causal_models import (
    AdditiveMechanism,
    CategoricalMechanism,
    LinearMechanism,
    NodeMechanism,
    NoiseDistribution,
    NoisyOrMechanism,
    ParentFunction,
    RegimeMechanism,
    StructuralCausalModel,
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

    node_count: int | None
    """
    How many nodes a random graph has, hidden ones included; ``None`` for a network,
    which has its own.
    """

    hidden_count: int
    """
    How many of them the rows leave out.
    """

    sample_count: int
    """
    How many rows are drawn.
    """

    seed_sequence: ComparableSeedSequence
    """
    The seed sequence the graph, its mechanisms and its rows are drawn from.
    """

    expected_parent_count: float = 1.5
    """
    How many parents a node has on average.
    """

    network: BayesianNetworkName | None = None
    """
    The network whose graph and tables the dataset is drawn from, with :attr:`mechanism`
    categorical; ``None`` for a random graph.
    """

    regime_count: int = 1
    """
    How many regimes the rows are drawn from; past one, the mechanisms of one or two
    nodes differ between regimes, and the regime is a column named :attr:`context_name`.
    """

    deterministic_count: int = 0
    """
    How many observed nodes with parents are functions of them without noise, chosen at
    random once the graph and its mechanisms are drawn.

    .. note::
        A graph with too few nodes with parents is drawn again, and such a node draws no
        noise, so datasets that differ only in this count need not share their graph or
        the other nodes' noise.
    """

    column_order_seed_sequence: ComparableSeedSequence | None = None
    """
    The seed sequence that, with the dataset's own, shuffles the order the columns are
    handed to a learner in; ``None`` hands them in the order of their names. The graph,
    its mechanisms and its rows stay the same.
    """

    @classproperty
    def context_name(cls) -> str:
        """
        :return: The name of the column holding a row's regime.
        """
        return "regime"

    @property
    def key(self) -> str:
        """
        :return: A name of the dataset unique within a benchmark, usable as a file name.
        """
        seed = "-".join(str(word) for word in self.seed_sequence.entropy)
        if self.regime_count > 1:
            seed = f"{seed}.regimes{self.regime_count}"
        if self.deterministic_count > 0:
            seed = f"{seed}.deterministic{self.deterministic_count}"
        if self.column_order_seed_sequence is not None:
            order = "-".join(
                str(word) for word in self.column_order_seed_sequence.entropy
            )
            seed = f"{seed}.order{order}"
        if self.network is not None:
            return (
                f"{self.network.value}.hidden{self.hidden_count}"
                f".rows{self.sample_count}.seed{seed}"
            )
        return (
            f"{self.mechanism.name.lower()}.nodes{self.node_count}"
            f".hidden{self.hidden_count}.parents{self.expected_parent_count}"
            f".rows{self.sample_count}.seed{seed}"
        )

    def model_seed_sequence(self) -> ComparableSeedSequence:
        """
        :return: The seed sequence of the graph and its mechanisms, the same for every
            sample count, so datasets of more rows share their model.
        """
        entropy = [
            *self.seed_sequence.entropy,
            self.node_count or 0,
            self.hidden_count,
            list(Mechanism).index(self.mechanism),
            int(self.expected_parent_count * 1000),
        ]
        if self.network is not None:
            entropy.append(list(BayesianNetworkName).index(self.network))
        if self.regime_count > 1:
            entropy.append(self.regime_count)
        return ComparableSeedSequence(entropy=tuple(entropy))

    def learning_order(self, *, nodes: list[GraphNode]) -> list[GraphNode]:
        """
        :param nodes: The nodes of the columns, in the order of their names.
        :return: The nodes in the order a learner is handed their columns: unchanged
            without a column order seed sequence, else shuffled by it and the dataset's
            own.
        """
        if self.column_order_seed_sequence is None:
            return nodes
        order = (
            ComparableSeedSequence(
                entropy=(
                    *self.seed_sequence.entropy,
                    *self.column_order_seed_sequence.entropy,
                )
            )
            .random_number_generator()
            .permutation(len(nodes))
        )
        return [nodes[index] for index in order]

    def rows_seed_sequence(self) -> ComparableSeedSequence:
        """
        :return: The seed sequence of the rows.
        """
        return ComparableSeedSequence(
            entropy=(*self.seed_sequence.entropy, self.sample_count)
        )


# %% drawing a dataset


@dataclass(kw_only=True)
class DatasetGenerator:
    """
    Draws the model and the rows of a dataset from its specification.
    """

    weight_range: Bounds[float] = field(
        default_factory=lambda: Bounds(lower=0.5, upper=2.0)
    )
    """
    The range of a weight's magnitude, its sign drawn at random :cite:p:`zheng2018dags`.
    """

    strength_range: Bounds[float] = field(
        default_factory=lambda: Bounds(lower=0.6, upper=0.9)
    )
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
    How many graphs are drawn at most to find one with enough nodes that can be hidden,
    and enough observed nodes with parents to be made deterministic.
    """

    network_cache_directory: Path = field(
        default_factory=lambda: (
            Path.home() / ".cache" / "experiments" / "causal_structure_learning"
        )
    )
    """
    The directory the downloaded networks are kept in.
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
            average, whose hidden nodes each have at least two observed children and
            which has at least :attr:`DatasetSpecification.deterministic_count`
            observed nodes with parents.
        :raises NoGraphWithEnoughHiddenCauses: If no graph drawn has enough nodes to
            hide.
        :raises TooFewNodesWithParents: If every graph drawn with enough nodes to hide
            has too few observed nodes with parents.
        """
        names = [f"V{index}" for index in range(specification.node_count)]
        edge_probability = min(
            1.0,
            2 * specification.expected_parent_count / (specification.node_count - 1),
        )
        found_hidden = False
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
            if hidden is None:
                continue
            found_hidden = True
            with_parents = {child for _, child in directed} - set(hidden)
            if len(with_parents) >= specification.deterministic_count:
                return DirectedGraphWithHiddenNodes(
                    directed=directed, hidden=hidden, isolated=names
                )
        if found_hidden:
            raise TooFewNodesWithParents(
                specification=specification, attempts=self.maximum_graph_attempts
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
            float(
                generator.uniform(self.weight_range.lower, self.weight_range.upper)
                * generator.choice([-1, 1])
            )
            for _ in parents
        ]
        match kind:
            case Mechanism.NOISY_OR:
                return NoisyOrMechanism(
                    parents=parents,
                    strengths=[
                        float(
                            generator.uniform(
                                self.strength_range.lower, self.strength_range.upper
                            )
                        )
                        for _ in parents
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
        :raises NoGraphWithEnoughHiddenCauses: If a network has too few nodes to hide.
        :raises RegimesNeedRandomDiscreteGraphs: If several regimes are asked for from a
            network or with a continuous mechanism.
        :raises DeterministicNodesNeedRandomContinuousGraphs: If deterministic nodes are
            asked for from a network or with a discrete mechanism.
        :raises TooFewNodesWithParents: If no random graph drawn has enough observed
            nodes with parents to make deterministic.
        """
        if specification.regime_count > 1 and (
            specification.network is not None or not specification.mechanism.is_discrete
        ):
            raise RegimesNeedRandomDiscreteGraphs(specification=specification)
        if specification.deterministic_count > 0 and (
            specification.network is not None or specification.mechanism.is_discrete
        ):
            raise DeterministicNodesNeedRandomContinuousGraphs(
                specification=specification
            )
        generator = specification.model_seed_sequence().random_number_generator()
        if specification.network is not None:
            return self.network_model(specification=specification, generator=generator)
        graph = self.graph(specification=specification, generator=generator)
        model = StructuralCausalModel(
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
        if specification.deterministic_count > 0:
            model = self.make_deterministic(
                model=model, specification=specification, generator=generator
            )
        if specification.regime_count == 1:
            return model
        return self.add_regimes(
            model=model, specification=specification, generator=generator
        )

    @staticmethod
    def make_deterministic(
        *,
        model: StructuralCausalModel,
        specification: DatasetSpecification,
        generator: np.random.Generator,
    ) -> StructuralCausalModel:
        """
        :return: The model with :attr:`DatasetSpecification.deterministic_count` of its
            observed nodes with parents, drawn at random, left without noise; its graph
            has at least that many, as :meth:`graph` draws it.
        """
        candidates = sorted(
            name
            for name in model.graph.observed_names
            if model.mechanisms[name].parents
        )
        chosen = generator.choice(
            candidates, size=specification.deterministic_count, replace=False
        )
        mechanisms = dict(model.mechanisms)
        for name in chosen:
            mechanisms[str(name)] = replace(
                model.mechanisms[str(name)], noise=NoiseDistribution.ABSENT
            )
        return StructuralCausalModel(graph=model.graph, mechanisms=mechanisms)

    def add_regimes(
        self,
        *,
        model: StructuralCausalModel,
        specification: DatasetSpecification,
        generator: np.random.Generator,
    ) -> StructuralCausalModel:
        """
        :return: The model with a uniformly drawn regime node, observed, whose regimes
            give one or two of the observed nodes, drawn at random, a mechanism of their
            own each.
        """
        changed = [
            str(name)
            for name in generator.choice(
                model.graph.observed_names,
                size=int(generator.integers(1, 3)),
                replace=False,
            )
        ]
        regime = specification.context_name
        mechanisms = dict(model.mechanisms)
        for name in changed:
            parents = model.mechanisms[name].parents
            mechanisms[name] = RegimeMechanism(
                parents=[*parents, regime],
                mechanisms=[
                    model.mechanisms[name],
                    *(
                        self.mechanism(
                            kind=specification.mechanism,
                            parents=parents,
                            generator=generator,
                        )
                        for _ in range(specification.regime_count - 1)
                    ),
                ],
            )
        mechanisms[regime] = CategoricalMechanism(
            parents=[],
            table=np.full(specification.regime_count, 1 / specification.regime_count),
        )
        return StructuralCausalModel(
            graph=DirectedGraphWithHiddenNodes(
                directed=[*model.graph.directed, *((regime, name) for name in changed)],
                hidden=model.graph.hidden,
                isolated=model.graph.isolated,
            ),
            mechanisms=mechanisms,
        )

    def network_model(
        self, *, specification: DatasetSpecification, generator: np.random.Generator
    ) -> StructuralCausalModel:
        """
        :return: The specification's network, with nodes hidden that each keep at least
            two observed children.
        :raises NoGraphWithEnoughHiddenCauses: If the network has too few such nodes.
        """
        network = BayesianNetworkFile(
            name=specification.network, cache_directory=self.network_cache_directory
        ).model()
        hidden = self.hidden_nodes(
            directed=network.graph.directed,
            names=network.graph.names,
            count=specification.hidden_count,
            generator=generator,
        )
        if hidden is None:
            raise NoGraphWithEnoughHiddenCauses(
                hidden_count=specification.hidden_count,
                node_count=len(network.graph.names),
                attempts=1,
            )
        return StructuralCausalModel(
            graph=replace(network.graph, hidden=hidden),
            mechanisms=network.mechanisms,
        )

    def dataset(self, *, specification: DatasetSpecification) -> Dataset:
        """
        :return: The specification's dataset.
        """
        model = self.model(specification=specification)
        rows = model.sample(
            count=specification.sample_count,
            generator=specification.rows_seed_sequence().random_number_generator(),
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

    def hiding_context(self) -> Dataset:
        """
        :return: The dataset with its regime column hidden, as rows pooled over the
            regimes look to a learner that takes no context.
        """
        graph = self.model.graph
        return Dataset(
            specification=self.specification,
            model=StructuralCausalModel(
                graph=replace(
                    graph, hidden=[*graph.hidden, self.specification.context_name]
                ),
                mechanisms=self.model.mechanisms,
            ),
            all_rows=self.all_rows,
        )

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
        return self.sortability(scores=self.coefficients_of_determination())

    def coefficients_of_determination(self) -> npt.NDArray[np.floating]:
        """
        :return: For every node, hidden ones included, in the order of their names, the
            share of its variance a linear regression on all other nodes explains; one
            for a node the others determine without noise.
        """
        columns = self.all_rows[self.model.graph.names].to_numpy()
        columns = (columns - columns.mean(axis=0)) / columns.std(axis=0)
        coefficients = []
        for index in range(columns.shape[1]):
            others = np.delete(columns, index, axis=1)
            weights, *_ = np.linalg.lstsq(others, columns[:, index], rcond=None)
            residual = columns[:, index] - others @ weights
            coefficients.append(1.0 - residual.var() / columns[:, index].var())
        return np.array(coefficients)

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
