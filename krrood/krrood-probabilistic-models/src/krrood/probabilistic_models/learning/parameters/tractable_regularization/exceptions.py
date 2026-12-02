"""
Exceptions of the tractable regularization of probabilistic circuits.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood.probabilistic_models.exceptions import ProbabilisticModelException


# %% exceptions


@dataclass(kw_only=True)
class UnsupportedEntropyLayerError(ProbabilisticModelException, TypeError):
    """
    Exception raised when the entropy of a circuit is asked for and one of its layers
    has no closed form entropy.
    """

    layer_type: type
    """
    The type of the layer without a closed form entropy.
    """

    def error_message(self) -> str:
        return f"The entropy of a {self.layer_type.__name__} has no closed form here."

    def suggest_correction(self) -> str:
        return (
            "Regularize the entropy of circuits made of sum and product layers over "
            "discrete layers with dense tables and Gaussian layers."
        )
