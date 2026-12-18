"""
The randomized dependence coefficient of :cite:`lopezpaz2013randomized` between
variables of mixed types, as :cite:`molina2018mixed` applies it to symbolic variables.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from krrood.random_events.variable import Symbolic, Variable

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    HostSampleArray,
    HostSampleValues,
    SampleFeatureValues,
    SampleRows,
    VariableIndices,
    VariablePairValues,
)
from krrood.probabilistic_models.learning.structure.training_rows import TrainingRows

# %% random features of one variable


@dataclass(kw_only=True)
class RandomFeatureMap:
    """
    The random sine features of the empirical copula of one variable, with the copula
    taken from reference values: :math:`\\sin(s / (d + 1) \\cdot [c, 1] W)` for the
    :math:`d` columns :math:`c` of the copula and a standard normal matrix :math:`W`.
    """

    sorted_references: list[HostSampleValues]
    """
    The sorted reference values of every column of the copula.
    """

    states: HostSampleValues | None
    """
    The states of a symbolic variable, each the indicator of a column of the copula,
    ``None`` for a variable whose values are the one column of the copula.
    """

    projection: npt.NDArray[np.float64]
    """
    The scaled random projection of the copula and a constant column, one row per column
    and one column per feature.
    """

    def copula(self, *, values: HostSampleValues) -> SampleFeatureValues:
        """
        :param values: Values of the variable.
        :return: The share of the reference values at most as large as every value,
            one column per column of the copula.
        """
        columns = (
            [values]
            if self.states is None
            else [(values == state).astype(float) for state in self.states]
        )
        return np.column_stack(
            [
                np.searchsorted(reference, column, side="right") / len(reference)
                for reference, column in zip(self.sorted_references, columns)
            ]
        )

    def features(self, *, values: HostSampleValues) -> SampleFeatureValues:
        """
        :param values: Values of the variable.
        :return: The random sine features of every value.
        """
        copula = self.copula(values=values)
        return np.sin(np.column_stack([copula, np.ones(len(copula))]) @ self.projection)


@dataclass(kw_only=True)
class RandomFeatureMaps:
    """
    The random features of several variables of the training rows.
    """

    maps: list[RandomFeatureMap]
    """
    The random features of every variable.
    """

    columns: VariableIndices
    """
    The index of every variable among the columns of the training rows.
    """

    def features(
        self, *, training_rows: TrainingRows, rows: SampleRows
    ) -> list[SampleFeatureValues]:
        """
        :param training_rows: All training rows.
        :param rows: The indices of the rows.
        :return: The features of every variable of the rows.
        """
        return [
            feature_map.features(values=training_rows.data[rows, column])
            for feature_map, column in zip(self.maps, self.columns)
        ]


# %% randomized dependence coefficient


@dataclass(kw_only=True)
class RandomizedDependenceCoefficient:
    """
    The largest canonical correlation between random sine features of the empirical
    copulas of two variables, zero for independent variables and one for variables of
    which each is a function of the other.

    A symbolic variable is the indicators of its values, each a column of its copula.
    """

    number_of_features: int = 20
    """
    The number of random sine features per variable, :math:`k`; 20 in
    :cite:`molina2018mixed`.
    """

    scale: float = 1 / 6
    """
    The standard deviation of the random projections, :math:`s`, divided by the number
    of columns of the copula they project; 1/6 in :cite:`lopezpaz2013randomized`.
    """

    rank_tolerance: float = 1e-8
    """
    The singular value of a variable's centered features, per square root of the number
    of rows, below which a direction counts as without variance; the features are at
    most one in magnitude.
    """

    def feature_maps(
        self,
        *,
        data: HostSampleArray,
        variables: list[Variable],
        random_number_generator: np.random.Generator,
    ) -> list[RandomFeatureMap]:
        """
        :param data: The reference rows, encoded as the circuits read them.
        :param variables: The variable of every column of the rows.
        :param random_number_generator: The source of the random projections.
        :return: The random features of every variable, with the copula of the rows.
        """
        result = []
        for column, variable in enumerate(variables):
            values = data[:, column]
            states = np.unique(values) if isinstance(variable, Symbolic) else None
            references = (
                [values]
                if states is None
                else [(values == state).astype(float) for state in states]
            )
            projection = random_number_generator.normal(
                size=(len(references) + 1, self.number_of_features)
            )
            result.append(
                RandomFeatureMap(
                    sorted_references=[np.sort(reference) for reference in references],
                    states=states,
                    projection=self.scale / (len(references) + 1) * projection,
                )
            )
        return result

    def column_feature_maps(
        self,
        *,
        training_rows: TrainingRows,
        rows: SampleRows,
        columns: VariableIndices,
        random_number_generator: np.random.Generator,
    ) -> RandomFeatureMaps:
        """
        :param training_rows: All training rows.
        :param rows: The indices of the rows the copulas are taken from.
        :param columns: The indices of the variables.
        :param random_number_generator: The source of the random projections.
        :return: The random features of the variables.
        """
        return RandomFeatureMaps(
            maps=self.feature_maps(
                data=training_rows.data[np.ix_(rows, columns)],
                variables=[training_rows.variables[int(column)] for column in columns],
                random_number_generator=random_number_generator,
            ),
            columns=columns,
        )

    def features(
        self,
        *,
        data: HostSampleArray,
        variables: list[Variable],
        random_number_generator: np.random.Generator,
    ) -> list[SampleFeatureValues]:
        """
        :param data: The rows, encoded as the circuits read them.
        :param variables: The variable of every column of the rows.
        :param random_number_generator: The source of the random projections.
        :return: The random sine features of every variable, with the copula of the
            rows themselves.
        """
        maps = self.feature_maps(
            data=data,
            variables=variables,
            random_number_generator=random_number_generator,
        )
        return [
            feature_map.features(values=data[:, column])
            for column, feature_map in enumerate(maps)
        ]

    def coefficients(
        self, *, features: list[SampleFeatureValues]
    ) -> VariablePairValues:
        """
        :param features: The random sine features of every variable, of the same rows.
        :return: The symmetric matrix of the coefficient of every pair of the variables,
            one on the diagonal.
        """
        bases = [self.orthonormal_basis(features=own) for own in features]
        stacked = np.column_stack(bases)
        products = stacked.T @ stacked
        offsets = np.cumsum([0] + [basis.shape[1] for basis in bases])
        result = np.eye(len(bases))
        for first in range(len(bases)):
            for second in range(first + 1, len(bases)):
                block = products[
                    offsets[first] : offsets[first + 1],
                    offsets[second] : offsets[second + 1],
                ]
                if block.size == 0:
                    continue
                # the canonical correlations are the singular values of the block
                largest = min(float(np.linalg.norm(block, ord=2)), 1.0)
                result[first, second] = result[second, first] = largest
        return result

    def orthonormal_basis(
        self, *, features: SampleFeatureValues
    ) -> SampleFeatureValues:
        """
        :param features: The features of one variable.
        :return: An orthonormal basis of the span of the centered features, without the
            directions in which they do not vary.
        """
        centered = features - features.mean(axis=0)
        left, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
        return left[:, singular_values > self.rank_tolerance * np.sqrt(len(features))]
