"""
Weighing structures by how well the objects their parts choose among fit them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

from krrood.parametrization.pattern_variable_domains import (
    ObjectFit,
    ObjectsWithModelledFeatures,
)

# %% weights of structures


@dataclass(kw_only=True)
class ObjectFitWeights:
    """
    The weights of structures given the objects there are to choose among: every
    reference of a structure multiplies its weight by how well the objects fit there,
    relative to how well they fit the references to them on average.
    """

    log_priors: Sequence[float]
    """
    The log of the probability of every structure before the objects are known.
    """

    object_fits: Sequence[list[ObjectFit] | None]
    """
    How well the objects fit every reference of every structure; ``None`` for a
    structure no choice of objects is possible for.
    """

    @cached_property
    def average_log_likelihoods(self) -> dict[ObjectsWithModelledFeatures, float]:
        """
        The log of the average likelihood of the references to the same objects, each
        weighed by the probability of its structure.
        """
        fits_of_objects: dict[
            ObjectsWithModelledFeatures, list[tuple[float, float]]
        ] = {}
        for log_prior, fits in zip(self.log_priors, self.object_fits):
            for fit in fits or []:
                fits_of_objects.setdefault(fit.objects, []).append(
                    (log_prior, log_prior + fit.log_likelihood)
                )
        averages = {}
        for objects, summands in fits_of_objects.items():
            log_weights, log_weighted_likelihoods = zip(*summands)
            averages[objects] = float(
                logsumexp(log_weighted_likelihoods) - logsumexp(log_weights)
            )
        return averages

    @property
    def log_weights(self) -> npt.NDArray[np.float64]:
        """
        The log of the weight of every structure, not normalized.
        """
        return np.array(
            [
                (
                    -np.inf
                    if fits is None
                    else log_prior
                    + sum(
                        fit.log_likelihood - self.average_log_likelihoods[fit.objects]
                        for fit in fits
                    )
                )
                for log_prior, fits in zip(self.log_priors, self.object_fits)
            ]
        )
