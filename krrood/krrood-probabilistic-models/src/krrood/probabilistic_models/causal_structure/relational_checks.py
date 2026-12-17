"""
Checking, on the training data, the assumption a relational circuit makes about its
causal structure: an instance's attributes reach its parts' attributes only through the
aggregation statistics.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt
import pandas as pd
from typing_extensions import TYPE_CHECKING, Self

from krrood.probabilistic_models.causal_structure.discretization import Discretizer
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    PartTrainingTable,
    RelationalTrainingTables,
)

if TYPE_CHECKING:
    from krrood.probabilistic_models.causal_structure.graph import GraphEdge, GraphNode

# %% one dependence the assumption does not allow


@dataclass(frozen=True, kw_only=True)
class ExampleToPartDependence:
    """
    An instance attribute that the data says depends on a part attribute even given the
    aggregation statistics. A part is one of the objects an instance holds in a
    one-to-many attribute, such as one of the objects of a room.
    """

    example_attribute: str
    """
    The name of the instance attribute.
    """

    part_attribute: str
    """
    The name of the part attribute, as its part's table names it.
    """

    part_collection: str
    """
    The name of the instance's one-to-many attribute that holds the parts, such as
    ``objects``.
    """

    probability: float
    """
    The probability, were the attributes independent given the statistics, of a
    dependence at least as strong as the one observed, estimated by permutation.
    """


# %% the tables the check reads


@dataclass(kw_only=True)
class DiscretizedPartTables:
    """
    The instance table and one part's table of a relational circuit, cut into levels.
    """

    example_levels: pd.DataFrame
    """
    One row of levels per instance, over its attributes and the part's aggregation
    statistics.
    """

    part_levels: pd.DataFrame
    """
    One row of levels per part, over the part's own attributes.
    """

    example_positions: npt.NDArray[np.integer]
    """
    Per part row, the position of its instance among the instances.
    """

    aggregation_names: list[str]
    """
    The names of the part's aggregation statistics.
    """

    @property
    def varying_example_attributes(self) -> list[str]:
        """
        :return: The instance attributes, other than the aggregation statistics, that
            take more than one level.
        """
        return [
            column
            for column in self.example_levels.columns
            if column not in self.aggregation_names
            and self.example_levels[column].nunique() > 1
        ]

    @property
    def varying_part_attributes(self) -> list[str]:
        """
        :return: The part attributes that take more than one level.
        """
        return [
            column
            for column in self.part_levels.columns
            if self.part_levels[column].nunique() > 1
        ]

    def group_of_each_instance(
        self, *, example_attributes: list[str]
    ) -> npt.NDArray[np.integer]:
        """
        :param example_attributes: Names of instance columns.
        :return: One integer per instance, the same for instances whose levels agree on
            those columns.
        """
        if not example_attributes:
            return np.zeros(len(self.example_levels), dtype=int)
        return pd.factorize(
            pd.MultiIndex.from_frame(self.example_levels[example_attributes])
        )[0]

    def group_of_each_part(
        self, *, instance_groups: npt.NDArray[np.integer], part_attributes: list[str]
    ) -> npt.NDArray[np.integer]:
        """
        :param instance_groups: One group per instance.
        :param part_attributes: Names of part columns.
        :return: One integer per part, the same for parts whose instances share a group
            and whose levels agree on those columns.
        """
        return pd.factorize(
            pd.MultiIndex.from_arrays(
                [instance_groups[self.example_positions]]
                + [self.part_levels[column].to_numpy() for column in part_attributes]
            )
        )[0]


@dataclass(kw_only=True)
class ConditioningAttributes:
    """
    The attributes a test conditions on besides the aggregation statistics.
    """

    example_attributes: list[str] = field(default_factory=list)
    """
    The names of the instance attributes.
    """

    part_attributes: list[str] = field(default_factory=list)
    """
    The names of the part attributes.
    """


@dataclass(kw_only=True)
class PartAttributeAdjacency:
    """
    Which attributes of a part the part's own causal graph joins to each other.
    """

    adjacent_attributes: dict[str, set[str]] = field(default_factory=dict)
    """
    Per part attribute, the part attributes an edge joins it to, by the names the
    part's training table gives them.
    """

    @classmethod
    def from_part_edges(
        cls,
        *,
        part_edges: list[GraphEdge],
        part_node_of_column: dict[str, GraphNode],
    ) -> Self:
        """
        :param part_edges: The edges learned from a part's table.
        :param part_node_of_column: The template nodes of the part's attributes, by
            column.
        :return: The adjacency of the part attributes those edges join.
        """
        column_of = {node: column for column, node in part_node_of_column.items()}
        adjacent_attributes = defaultdict(set)
        for edge in part_edges:
            if edge.first in column_of and edge.second in column_of:
                adjacent_attributes[column_of[edge.first]].add(column_of[edge.second])
                adjacent_attributes[column_of[edge.second]].add(column_of[edge.first])
        return cls(adjacent_attributes=dict(adjacent_attributes))

    def adjacent_to(self, *, part_attribute: str) -> set[str]:
        """
        :param part_attribute: The name of a part attribute.
        :return: The part attributes an edge joins it to.
        """
        return self.adjacent_attributes.get(part_attribute, set())


# %% the check


@dataclass(kw_only=True)
class ExampleToPartCheck:
    """
    Tests every instance attribute against every part attribute given the aggregation
    statistics, with a likelihood-ratio statistic (G²) whose null distribution comes from
    permuting the instance attribute among the instances with the same aggregation
    statistics.
    """

    significance_level: float = 0.05
    """
    The level below which a :attr:`ExampleToPartDependence.probability` rejects
    independence.
    """

    permutation_count: int = 199
    """
    How many permutations the null distribution is drawn from.
    """

    discretizer: Discretizer = field(default_factory=Discretizer)
    """
    How the columns are cut into levels.
    """

    random_seed: int = 0
    """
    Seed of the permutations.
    """

    def dependences(
        self, *, tables: RelationalTrainingTables
    ) -> list[ExampleToPartDependence]:
        """
        :param tables: The tables a relational circuit is fitted on.
        :return: The dependences between an instance attribute and a part attribute,
            given the aggregation statistics, in every part's table.
        """
        return [
            dependence
            for part_collection, table in tables.part_tables.items()
            for dependence in self.dependences_of_part(
                example_rows=tables.example_rows,
                part_collection=part_collection,
                table=table,
            )
        ]

    def dependences_of_part(
        self,
        *,
        example_rows: pd.DataFrame,
        part_collection: str,
        table: PartTrainingTable,
    ) -> list[ExampleToPartDependence]:
        """
        :param example_rows: One row per instance.
        :param part_collection: The name of the instance's attribute that holds the parts.
        :param table: The part's training table.
        :return: The dependences between an instance attribute and one of the part's
            attributes, given the part's aggregation statistics.
        """
        tables = self.discretized(example_rows=example_rows, table=table)
        random_state = np.random.default_rng(self.random_seed)
        return [
            ExampleToPartDependence(
                example_attribute=example_attribute,
                part_attribute=part_attribute,
                part_collection=part_collection,
                probability=probability,
            )
            for example_attribute in tables.varying_example_attributes
            for part_attribute in tables.varying_part_attributes
            if (
                probability := self.permutation_probability(
                    tables=tables,
                    example_attribute=example_attribute,
                    part_attribute=part_attribute,
                    conditioning=ConditioningAttributes(),
                    random_state=random_state,
                )
            )
            < self.significance_level
        ]

    def dependences_given_another_attribute(
        self,
        *,
        example_rows: pd.DataFrame,
        part_collection: str,
        table: PartTrainingTable,
        adjacency: PartAttributeAdjacency,
    ) -> list[ExampleToPartDependence]:
        """
        :param example_rows: One row per instance.
        :param part_collection: The name of the instance's attribute that holds the parts.
        :param table: The part's training table.
        :param adjacency: Which part attributes the part's own graph joins.
        :return: The dependences of :meth:`dependences_of_part` that remain given any one
            other attribute the instance attribute could reach the part attribute
            through, each with the largest probability it was tested with.
        """
        dependences = self.dependences_of_part(
            example_rows=example_rows, part_collection=part_collection, table=table
        )
        tables = self.discretized(example_rows=example_rows, table=table)
        random_state = np.random.default_rng(self.random_seed)
        remaining = []
        for dependence in dependences:
            probability = max(
                [dependence.probability]
                + [
                    self.permutation_probability(
                        tables=tables,
                        example_attribute=dependence.example_attribute,
                        part_attribute=dependence.part_attribute,
                        conditioning=conditioning,
                        random_state=random_state,
                    )
                    for conditioning in self.other_paths(
                        dependence=dependence,
                        dependences=dependences,
                        adjacent_part_attributes=adjacency.adjacent_to(
                            part_attribute=dependence.part_attribute
                        ),
                    )
                ]
            )
            if probability < self.significance_level:
                remaining.append(replace(dependence, probability=probability))
        return remaining

    @staticmethod
    def other_paths(
        *,
        dependence: ExampleToPartDependence,
        dependences: list[ExampleToPartDependence],
        adjacent_part_attributes: set[str],
    ) -> list[ConditioningAttributes]:
        """
        :param dependence: A dependence between an instance and a part attribute.
        :param dependences: Every dependence found in the part's table.
        :param adjacent_part_attributes: The part attributes the part's own graph joins
            the dependence's part attribute to.
        :return: One conditioning per attribute the dependence could run through: another
            instance attribute that also depends on the part attribute, or an adjacent
            part attribute the instance attribute also depends on.
        """
        return [
            ConditioningAttributes(example_attributes=[other.example_attribute])
            for other in dependences
            if other.part_attribute == dependence.part_attribute
            and other.example_attribute != dependence.example_attribute
        ] + [
            ConditioningAttributes(part_attributes=[other.part_attribute])
            for other in dependences
            if other.example_attribute == dependence.example_attribute
            and other.part_attribute in adjacent_part_attributes
        ]

    def discretized(
        self, *, example_rows: pd.DataFrame, table: PartTrainingTable
    ) -> DiscretizedPartTables:
        """
        :param example_rows: One row per instance.
        :param table: One part's training table.
        :return: Both tables cut into levels by :attr:`discretizer`.
        """
        statistics = table.aggregation_names
        example_attributes = [
            column for column in example_rows.columns if column not in statistics
        ]
        part_attributes = [
            column for column in table.rows.columns if column not in statistics
        ]
        return DiscretizedPartTables(
            example_levels=self.discretizer.fit_transform(
                example_rows[example_attributes + statistics]
            ),
            part_levels=self.discretizer.fit_transform(table.rows[part_attributes]),
            example_positions=np.asarray(table.example_positions),
            aggregation_names=statistics,
        )

    def permutation_probability(
        self,
        *,
        tables: DiscretizedPartTables,
        example_attribute: str,
        part_attribute: str,
        conditioning: ConditioningAttributes,
        random_state: np.random.Generator,
    ) -> float:
        """
        :param tables: The discretized tables.
        :param example_attribute: The name of the instance attribute.
        :param part_attribute: The name of the part attribute.
        :param conditioning: The attributes conditioned on besides the aggregation
            statistics.
        :param random_state: Source of the permutations.
        :return: The share of permutations of the instance attribute, counting the
            observed levels as one, whose G² statistic is at least the observed one.
        """
        instance_groups = tables.group_of_each_instance(
            example_attributes=tables.aggregation_names
            + conditioning.example_attributes
        )
        part_groups = tables.group_of_each_part(
            instance_groups=instance_groups,
            part_attributes=conditioning.part_attributes,
        )
        values = tables.example_levels[example_attribute].to_numpy()
        part_values = tables.part_levels[part_attribute].to_numpy()
        positions = tables.example_positions
        observed = self.likelihood_ratio_statistic(
            first=values[positions], second=part_values, groups=part_groups
        )
        exceeding = sum(
            self.likelihood_ratio_statistic(
                first=self.permuted_within_groups(
                    values=values, groups=instance_groups, random_state=random_state
                )[positions],
                second=part_values,
                groups=part_groups,
            )
            >= observed
            for _ in range(self.permutation_count)
        )
        return (1 + exceeding) / (1 + self.permutation_count)

    @staticmethod
    def permuted_within_groups(
        *,
        values: npt.NDArray[np.integer],
        groups: npt.NDArray[np.integer],
        random_state: np.random.Generator,
    ) -> npt.NDArray[np.integer]:
        """
        :param values: One value per instance.
        :param groups: Per instance, the group of instances it is permuted among.
        :param random_state: Source of randomness.
        :return: The values shuffled among the instances of each group.
        """
        permuted = values.copy()
        for group in np.unique(groups):
            members = np.flatnonzero(groups == group)
            permuted[members] = values[random_state.permutation(members)]
        return permuted

    @staticmethod
    def likelihood_ratio_statistic(
        *,
        first: npt.NDArray[np.integer],
        second: npt.NDArray[np.integer],
        groups: npt.NDArray[np.integer],
    ) -> float:
        """
        :param first: Integer levels.
        :param second: Integer levels.
        :param groups: Integer groups the rows fall into.
        :return: The likelihood-ratio statistic (G²) of the two within each group, summed
            over the groups.
        """
        shape = (groups.max() + 1, first.max() + 1, second.max() + 1)
        observed = np.bincount(
            np.ravel_multi_index((groups, first, second), shape),
            minlength=int(np.prod(shape)),
        ).reshape(shape)
        expected = (
            observed.sum(axis=2, keepdims=True)
            * observed.sum(axis=1, keepdims=True)
            / np.maximum(observed.sum(axis=(1, 2), keepdims=True), 1)
        )
        nonzero = observed > 0
        return 2 * float(
            (observed[nonzero] * np.log(observed[nonzero] / expected[nonzero])).sum()
        )
