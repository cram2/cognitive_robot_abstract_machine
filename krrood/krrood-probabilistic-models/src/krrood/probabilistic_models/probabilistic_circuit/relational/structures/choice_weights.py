"""
Weighing structures by how probable they make what there is to choose from.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

from krrood.parametrization.pattern_variable_domains import ModelledChoices

# %% weights of structures


@dataclass(kw_only=True)
class WeightedChoices:
    """
    What a structure chooses, with how probable the structure and its options are.
    """

    choices: ModelledChoices
    """
    What the structure chooses.
    """

    log_prior: float
    """
    The log of the probability of the structure before the options are known.
    """

    log_likelihood: float
    """
    The log of the likelihood that the structure chooses any of the options, summed over
    every combination of them; ``-inf`` if none is possible.
    """


@dataclass(kw_only=True)
class ChoiceWeights:
    """
    The weights of structures given the objects to choose from: where all cups are
    green, structures that mostly take green cups gain weight.

    Structures with the same choices share their prior probability by Bayes' rule, so
    having something to choose from never favours them over the rest.
    """

    structures: Sequence[WeightedChoices]
    """
    The structures.
    """

    @property
    def log_weights(self) -> npt.NDArray[np.float64]:
        """
        The log of the weight of every structure, not normalized.
        """
        indices_by_choices: dict[ModelledChoices, list[int]] = {}
        for index, structure in enumerate(self.structures):
            indices_by_choices.setdefault(structure.choices, []).append(index)
        log_weights = np.full(len(self.structures), -np.inf)
        for indices in indices_by_choices.values():
            log_priors = np.array(
                [self.structures[index].log_prior for index in indices]
            )
            log_posteriors = log_priors + [
                self.structures[index].log_likelihood for index in indices
            ]
            log_evidence = logsumexp(log_posteriors)
            if log_evidence > -np.inf:
                log_weights[indices] = (
                    log_posteriors - log_evidence + logsumexp(log_priors)
                )
        return log_weights
