"""
The loss of gradient descent with the data softening and the entropy regularization of
:cite:`liu2021tractable`.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood.patterns.called_positionally import called_positionally

from krrood.probabilistic_models.learning.parameters.circuit_parameter_learning import (
    LayerType,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.gradient_descent import (
    AverageNegativeLogLikelihood,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.data_softening import (
    DataSoftening,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.entropy import (
    LatentVariableEntropies,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
)


# %% regularized negative log-likelihood


@dataclass(kw_only=True)
class RegularizedNegativeLogLikelihood(AverageNegativeLogLikelihood[LayerType]):
    """
    The negative average log-likelihood of the softened data minus
    :attr:`entropy_strength` times the entropy of the root node over the observed and
    the latent variables.
    """

    data_softening: DataSoftening | None = None
    """
    The softening of the data, none if ``None``.
    """

    entropy_strength: float = 0.0
    """
    The weight of the entropy, called tau in the paper.
    """

    @called_positionally
    def evaluate(self, layer: LayerType, data: BackendArray) -> BackendArray:
        """
        :meth:`AverageNegativeLogLikelihood.evaluate` of the softened data, minus the
        weighted entropy of the first node of ``layer``.
        """
        softened = (
            layer
            if self.data_softening is None
            else self.data_softening.softened_root(root=layer)
        )
        loss = super().evaluate(softened, data)
        if self.entropy_strength == 0:
            return loss
        entropies = LatentVariableEntropies(root=layer).node_entropies()
        return loss - self.entropy_strength * entropies[layer][0]
