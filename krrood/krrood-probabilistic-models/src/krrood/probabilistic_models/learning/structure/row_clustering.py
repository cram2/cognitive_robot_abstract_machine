"""
Clusterings of the rows below a sum of a sum product network.
"""

from __future__ import annotations

# %% imports
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from krrood.probabilistic_models.learning.structure.training_rows import TrainingRows
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    HostSampleValues,
    SampleClusterValues,
    SampleLevels,
    SampleRows,
    VariableIndices,
)

# %% clustering of rows


@dataclass(kw_only=True)
class RowClustering(ABC):
    """
    Shares every weighted row among clusters, each the rows of a child of a sum.
    """

    @abstractmethod
    def memberships(
        self,
        *,
        training_rows: TrainingRows,
        rows: SampleRows,
        columns: VariableIndices,
        weights: HostSampleValues,
        random_number_generator: np.random.Generator,
    ) -> SampleClusterValues:
        """
        :param training_rows: All training rows.
        :param rows: The indices of the rows to cluster.
        :param columns: The indices of the variables the rows are clustered by.
        :param weights: The positive weight of each of the rows.
        :param random_number_generator: The source of the randomness of the clustering.
        :return: The share of every row in every cluster, one row per row and one
            column per cluster, every row summing to one.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class LevelClustering(RowClustering, ABC):
    """
    A clustering of the rows by their discretized levels.
    """

    def memberships(
        self,
        *,
        training_rows: TrainingRows,
        rows: SampleRows,
        columns: VariableIndices,
        weights: HostSampleValues,
        random_number_generator: np.random.Generator,
    ) -> SampleClusterValues:
        return self.level_memberships(
            levels=training_rows.levels[np.ix_(rows, columns)],
            weights=weights,
            random_number_generator=random_number_generator,
        )

    @abstractmethod
    def level_memberships(
        self,
        *,
        levels: SampleLevels,
        weights: HostSampleValues,
        random_number_generator: np.random.Generator,
    ) -> SampleClusterValues:
        """
        :param levels: The level of every value, counted from zero per column.
        :param weights: The positive weight of every row.
        :param random_number_generator: The source of the randomness of the clustering.
        :return: The share of every row in every cluster, one row per row and one
            column per cluster, every row summing to one.
        """
        raise NotImplementedError
