"""
Structural causal models: a directed acyclic graph with hidden nodes and one mechanism
per node, from which rows and exact interventional distributions are drawn.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum

import networkx
import numpy as np
import numpy.typing as npt
import pandas as pd

from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)

# %% mechanisms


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


@dataclass(kw_only=True)
class RegimeMechanism(DiscreteNodeMechanism):
    """
    A mechanism that differs between regimes: the regime, its last parent, chooses which
    of :attr:`mechanisms` the node follows given its other parents.
    """

    mechanisms: list[DiscreteNodeMechanism]
    """
    The mechanism in each regime, all over the same other parents and levels.
    """

    @property
    def level_count(self) -> int:
        return self.mechanisms[0].level_count

    def probabilities(self, *, parent_values: list[npt.NDArray]) -> npt.NDArray:
        *other_values, regimes = parent_values
        probabilities = np.zeros((len(regimes), self.level_count))
        for regime, mechanism in enumerate(self.mechanisms):
            chosen = regimes == regime
            probabilities[chosen] = np.broadcast_to(
                mechanism.probabilities(
                    parent_values=[values[chosen] for values in other_values]
                ),
                (int(chosen.sum()), self.level_count),
            )
        return probabilities


class NoiseDistribution(StrEnum):
    """
    The distribution of a continuous node's noise, each of unit variance but
    :attr:`ABSENT`.
    """

    GAUSSIAN = "gaussian"
    """
    Normal noise.
    """

    UNIFORM = "uniform"
    """
    Uniform noise on an interval around zero.
    """

    LAPLACE = "laplace"
    """
    Laplace noise, heavier in its tails than normal noise.
    """

    ABSENT = "absent"
    """
    No noise, so that the node is a function of its parents.
    """

    def sample(self, *, generator: np.random.Generator, count: int) -> npt.NDArray:
        """
        :param generator: The source of randomness.
        :param count: How many values to draw.
        :return: Draws of zero mean and unit variance; zeros for :attr:`ABSENT`.
        """
        match self:
            case NoiseDistribution.GAUSSIAN:
                return generator.standard_normal(count)
            case NoiseDistribution.UNIFORM:
                return generator.uniform(-np.sqrt(3.0), np.sqrt(3.0), count)
            case NoiseDistribution.LAPLACE:
                return generator.laplace(0.0, 1.0 / np.sqrt(2.0), count)
            case NoiseDistribution.ABSENT:
                return np.zeros(count)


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
    A sum of one weighted nonlinear function per parent plus noise.
    """

    weights: list[float]
    """
    The weight of each parent's function.
    """

    functions: list[ParentFunction]
    """
    The function of each parent.
    """

    noise: NoiseDistribution = NoiseDistribution.GAUSSIAN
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
            (
                weight * function.apply(values=values)
                for weight, function, values in zip(
                    self.weights, self.functions, parent_values
                )
            ),
            self.noise.sample(generator=generator, count=count),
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
        return math.prod(
            self.mechanisms[name].level_count
            for name in self.ancestors_of(name=effect) | {effect}
            if name != cause
        )

    def interventional_truth(
        self,
        *,
        cause: str,
        effect: str,
        generator: np.random.Generator,
        maximum_exact_states: int = 10**6,
        draws: int = 400_000,
    ) -> InterventionalTruth:
        """
        :param cause: The node intervened on.
        :param effect: The node whose distribution is asked for.
        :param generator: The source of randomness of a sampled truth.
        :param maximum_exact_states: The most joint states the exact truth enumerates.
        :param draws: How many rows per level of the cause a sampled truth draws.
        :return: P(effect | do(cause)) for every level of the cause: exact where at most
            ``maximum_exact_states`` joint states are enumerated, else by forward sampling
            with the cause set.
        """
        cause_levels = range(self.mechanisms[cause].level_count)
        if self.joint_state_count(effect=effect, cause=cause) <= maximum_exact_states:
            return InterventionalTruth(
                table=np.stack(
                    [
                        self.interventional_distribution(
                            cause=cause, level=level, effect=effect
                        )
                        for level in cause_levels
                    ]
                ),
                standard_error=0.0,
            )
        table = np.stack(
            [
                np.bincount(
                    self.sample(
                        count=draws, generator=generator, intervention={cause: level}
                    )[effect].astype(np.int64),
                    minlength=self.mechanisms[effect].level_count,
                )
                / draws
                for level in cause_levels
            ]
        )
        return InterventionalTruth(
            table=table,
            standard_error=float(np.sqrt(table * (1 - table) / draws).max()),
        )


@dataclass(kw_only=True)
class InterventionalTruth:
    """
    The true interventional distribution of an effect at every level of a cause.
    """

    table: npt.NDArray
    """
    P(effect = y | do(cause = x)), indexed by ``[x, y]``.
    """

    standard_error: float
    """
    The largest Monte Carlo standard error of an entry; zero where it is exact.
    """
