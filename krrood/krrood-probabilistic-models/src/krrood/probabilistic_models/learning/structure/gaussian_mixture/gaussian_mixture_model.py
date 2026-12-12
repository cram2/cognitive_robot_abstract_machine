"""
Fitting continuous variables with scikit-learn's Gaussian mixture.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from krrood.random_events.variable import Continuous
from sklearn.mixture import GaussianMixture
from typing_extensions import Iterable, Sequence

from krrood.probabilistic_models.exceptions import NonContinuousVariableError
from krrood.probabilistic_models.learning.structure.gaussian_mixture.covariance_type import (
    CovarianceType,
)
from krrood.probabilistic_models.learning.structure.gaussian_mixture.gaussian_mixture_learning_method import (
    GaussianMixtureLearningMethod,
)
from krrood.probabilistic_models.learning.structure.jpt.variables import (
    AnnotatedVariable,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
)


@dataclass(kw_only=True)
class GaussianMixtureModel(GaussianMixtureLearningMethod):
    """
    Fits continuous variables with a scikit-learn :class:`GaussianMixture`.
    """

    model: GaussianMixture = field(default_factory=GaussianMixture)
    """
    The mixture to fit.
    """

    def fit(
        self,
        *,
        data: pd.DataFrame,
        variables: Iterable[AnnotatedVariable] | None = None,
    ) -> ProbabilisticCircuit:
        """
        :raises NonContinuousVariableError: If a variable is not continuous.
        """
        variables = self._variables(data=data, variables=variables)
        non_continuous = [
            variable for variable in variables if not isinstance(variable, Continuous)
        ]
        if non_continuous:
            raise NonContinuousVariableError(variables=non_continuous)
        self.model.fit(self._continuous_values(data=data, continuous=variables))
        return self.to_probabilistic_circuit(variables=variables)

    def to_probabilistic_circuit(
        self, *, variables: Sequence[Continuous]
    ) -> ProbabilisticCircuit:
        """
        Convert the fitted mixture, also one fitted outside of :meth:`fit`.

        :param variables: The variables, in the order of the columns it was fitted on.
        :return: The mixture as a circuit.
        """
        return self._circuit(
            covariance_type=CovarianceType(self.model.covariance_type),
            continuous=variables,
            weights=self.model.weights_,
            means=self.model.means_,
            covariances=self.model.covariances_,
            discrete_distributions=[[] for _ in self.model.weights_],
        )
