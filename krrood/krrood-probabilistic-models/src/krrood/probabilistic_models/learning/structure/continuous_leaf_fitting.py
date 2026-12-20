"""
Leaves of continuous variables fitted to weighted values: Gaussians, whose scale is
estimated in one of several ways.
"""

from __future__ import annotations

# %% imports
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from krrood.probabilistic_models.distributions.gaussian import GaussianDistribution
from krrood.probabilistic_models.learning.structure.training_rows import TrainingRows
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    Unit,
    leaf,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    HostSampleValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.gaussian_layer import (
    GaussianLayer,
)

# %% continuous leaves


@dataclass(kw_only=True)
class ContinuousLeafFitting(ABC):
    """
    Fits the subcircuit of a continuous variable to its weighted values.
    """

    @abstractmethod
    def leaf(
        self,
        *,
        circuit: ProbabilisticCircuit,
        training_rows: TrainingRows,
        column: int,
        values: HostSampleValues,
        weights: HostSampleValues,
    ) -> Unit:
        """
        :param circuit: The circuit to add the subcircuit to.
        :param training_rows: All training rows.
        :param column: The index of the variable.
        :param values: The values of the variable the subcircuit is fitted to.
        :param weights: The weight of every value.
        :return: The fitted subcircuit.
        """
        raise NotImplementedError


# %% Gaussian leaves


@dataclass(kw_only=True)
class GaussianLeafFitting(ContinuousLeafFitting, ABC):
    """
    Fits a Gaussian leaf of the weighted mean and the estimated :meth:`scale` of the
    values, at least :attr:`GaussianLayer.minimum_scale`.
    """

    def leaf(
        self,
        *,
        circuit: ProbabilisticCircuit,
        training_rows: TrainingRows,
        column: int,
        values: HostSampleValues,
        weights: HostSampleValues,
    ) -> Unit:
        location = float(np.average(values, weights=weights))
        return leaf(
            GaussianDistribution(
                variable=training_rows.variables[column],
                location=location,
                scale=max(
                    self.scale(values=values, weights=weights, location=location),
                    GaussianLayer.minimum_scale,
                ),
            ),
            circuit,
        )

    @abstractmethod
    def scale(
        self,
        *,
        values: HostSampleValues,
        weights: HostSampleValues,
        location: float,
    ) -> float:
        """
        :param values: The values of a continuous variable.
        :param weights: The weight of every value.
        :param location: The weighted mean of the values.
        :return: The estimated standard deviation of the values.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class MaximumLikelihoodGaussianLeafFitting(GaussianLeafFitting):
    """
    Estimates the scale as the square root of the weighted mean squared deviation.
    """

    def scale(
        self,
        *,
        values: HostSampleValues,
        weights: HostSampleValues,
        location: float,
    ) -> float:
        return float(np.sqrt(np.average((values - location) ** 2, weights=weights)))


@dataclass(kw_only=True)
class UnbiasedGaussianLeafFitting(GaussianLeafFitting):
    """
    Estimates the scale by the unbiased weighted variance of :cite:`ghandi2024soft` (eq.

    2), zero for a single row.
    """

    def scale(
        self,
        *,
        values: HostSampleValues,
        weights: HostSampleValues,
        location: float,
    ) -> float:
        total = weights.sum()
        correction = total**2 - (weights**2).sum()
        if correction <= 0:
            return 0.0
        return float(
            np.sqrt(total / correction * (weights * (values - location) ** 2).sum())
        )
