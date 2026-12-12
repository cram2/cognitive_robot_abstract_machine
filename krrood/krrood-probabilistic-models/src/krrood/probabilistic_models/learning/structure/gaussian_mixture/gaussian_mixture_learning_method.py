"""
The circuit shared by the Gaussian mixture learning methods.
"""

from __future__ import annotations

import math
from abc import ABC
from dataclasses import dataclass

import numpy.typing as npt
import pandas as pd
from krrood.random_events.variable import Continuous, Variable
from typing_extensions import Iterable, Sequence

from krrood.probabilistic_models.distributions.distributions import DiscreteDistribution
from krrood.probabilistic_models.distributions.multivariate_gaussian import (
    Covariance,
    MultivariateGaussianDistribution,
)
from krrood.probabilistic_models.learning.structure.gaussian_mixture.covariance_type import (
    CovarianceType,
)
from krrood.probabilistic_models.learning.structure.jpt.variables import (
    AnnotatedVariable,
    infer_variables_from_dataframe,
)
from krrood.probabilistic_models.learning.learning_method import LearningMethod
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    leaf,
)


@dataclass(kw_only=True)
class GaussianMixtureLearningMethod(LearningMethod, ABC):
    """
    A learning method whose circuit is a sum unit over one product per component: a
    multivariate Gaussian leaf times one leaf per discrete variable.
    """

    @staticmethod
    def _variables(
        *, data: pd.DataFrame, variables: Iterable[AnnotatedVariable] | None
    ) -> list[Variable]:
        """
        :return: The given variables, or those inferred from the data.
        """
        if variables is None:
            variables = infer_variables_from_dataframe(data)
        return [annotated_variable.variable for annotated_variable in variables]

    @staticmethod
    def _continuous_values(
        *, data: pd.DataFrame, continuous: Sequence[Continuous]
    ) -> npt.NDArray:
        """
        :return: The columns of the continuous variables, in their order, as floats.
        """
        return data[[variable.name for variable in continuous]].to_numpy(dtype=float)

    @staticmethod
    def _circuit(
        *,
        covariance_type: CovarianceType,
        continuous: Sequence[Continuous],
        weights: npt.NDArray,
        means: npt.NDArray | None,
        covariances: npt.NDArray | None,
        discrete_distributions: Sequence[Sequence[DiscreteDistribution]],
    ) -> ProbabilisticCircuit:
        """
        :param covariance_type: The layout of the covariances.
        :param continuous: The continuous variables, in the order of the means.
        :param weights: The weight of each component.
        :param means: The mean of each component, or ``None`` without continuous
            variables.
        :param covariances: The covariances, or ``None`` without continuous variables.
        :param discrete_distributions: For each component, the distributions of the
            discrete variables.
        :return: The mixture as a simplified circuit.
        """
        continuous = tuple(continuous)
        if continuous:
            covariances = covariance_type.full_covariances(
                covariances=covariances,
                number_of_components=len(weights),
                number_of_features=len(continuous),
            )
        circuit = ProbabilisticCircuit()
        root = SumUnit(probabilistic_circuit=circuit)
        for component, (weight, discrete) in enumerate(
            zip(weights, discrete_distributions)
        ):
            product = ProductUnit(probabilistic_circuit=circuit)
            if continuous:
                product.add_subcircuit(
                    subcircuit=leaf(
                        MultivariateGaussianDistribution(
                            variables=continuous,
                            mean=means[component],
                            covariance=Covariance.from_matrix(
                                matrix=covariances[component]
                            ),
                        ),
                        circuit,
                    )
                )
            for distribution in discrete:
                product.add_subcircuit(subcircuit=leaf(distribution, circuit))
            root.add_subcircuit(subcircuit=product, log_weight=math.log(weight))
        circuit.simplify()
        return circuit
