"""
The loss of gradient descent with the data softening and the entropy regularization of
:cite:`liu2021tractable`.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from array_api_compat import array_namespace

from krrood.patterns.called_positionally import called_positionally

from krrood.probabilistic_models.learning.parameters.circuit_parameter_learning import (
    LayerType,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.gradient_descent import (
    AverageNegativeLogLikelihood,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.probabilistic_dropout import (
    DroppedNodes,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.data_softening import (
    DataSoftening,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.entropy import (
    NodeEntropies,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.exceptions import (
    NegativeEntropyStrengthError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
)


# %% regularized negative log-likelihood


@dataclass(kw_only=True)
class RegularizedNegativeLogLikelihood(AverageNegativeLogLikelihood[LayerType]):
    """
    The negative average log-likelihood of the softened data minus
    :attr:`entropy_strength` times the average entropy of the root nodes over the
    observed and the latent variables.
    """

    data_softening: DataSoftening | None = None
    """
    The softening of the data, none if ``None``.
    """

    entropy_strength: float = 0.0
    """
    The weight of the entropy, called tau in the paper.
    """

    def __post_init__(self) -> None:
        """
        :raises NegativeEntropyStrengthError: If the weight of the entropy is negative.
        """
        if self.entropy_strength < 0:
            raise NegativeEntropyStrengthError(strength=self.entropy_strength)

    @called_positionally
    def evaluate(
        self,
        layer: LayerType,
        data: BackendArray,
        *,
        dropped_nodes: DroppedNodes | None = None,
    ) -> BackendArray:
        """
        :meth:`AverageNegativeLogLikelihood.evaluate` of the softened data, minus the
        weighted average entropy of the nodes of ``layer``, which drops no nodes.
        """
        softened = (
            layer
            if self.data_softening is None
            else self.data_softening.softened_root(root=layer)
        )
        loss = super().evaluate(softened, data, dropped_nodes=dropped_nodes)
        if self.entropy_strength == 0:
            return loss
        root_entropies = NodeEntropies.from_root(root=layer).by_layer[layer]
        return loss - self.entropy_strength * array_namespace(root_entropies).mean(
            root_entropies
        )
