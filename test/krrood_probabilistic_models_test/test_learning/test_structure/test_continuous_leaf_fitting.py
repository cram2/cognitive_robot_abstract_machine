"""
Tests of fitting Gaussian leaves of continuous variables to weighted values.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest

from krrood.probabilistic_models.learning.structure.continuous_leaf_fitting import (
    MaximumLikelihoodGaussianLeafFitting,
    UnbiasedGaussianLeafFitting,
)

# %% maximum likelihood scale


def test_maximum_likelihood_scale_is_the_weighted_root_mean_squared_deviation():
    """
    The scale is the square root of the weighted mean of the squared deviations.
    """
    values = np.array([1.0, 2.0, 4.0, 7.0])
    weights = np.array([0.5, 1.0, 0.25, 2.0])
    location = float(np.average(values, weights=weights))

    scale = MaximumLikelihoodGaussianLeafFitting().scale(
        values=values, weights=weights, location=location
    )

    assert scale == pytest.approx(
        np.sqrt((weights * (values - location) ** 2).sum() / weights.sum())
    )


# %% unbiased scale


def test_unbiased_scale_is_the_unbiased_weighted_standard_deviation():
    """
    The scale is the square root of the weighted sum of squared deviations times the sum
    of the weights over its square less the summed squared weights.
    """
    values = np.array([1.0, 2.0, 4.0, 7.0])
    weights = np.array([0.5, 1.0, 0.25, 2.0])
    location = float(np.average(values, weights=weights))

    scale = UnbiasedGaussianLeafFitting().scale(
        values=values, weights=weights, location=location
    )

    total = weights.sum()
    assert scale == pytest.approx(
        np.sqrt(
            total
            / (total**2 - (weights**2).sum())
            * (weights * (values - location) ** 2).sum()
        )
    )


def test_unbiased_scale_of_unit_weights_is_the_sample_standard_deviation():
    """
    With rows of weight one the scale is the standard deviation with Bessel's
    correction.
    """
    values = np.array([1.0, 2.0, 4.0, 7.0])

    scale = UnbiasedGaussianLeafFitting().scale(
        values=values, weights=np.ones(len(values)), location=float(values.mean())
    )

    assert scale == pytest.approx(values.std(ddof=1))


def test_unbiased_scale_of_a_single_row_is_zero():
    """
    A single row has no spread to estimate.
    """
    scale = UnbiasedGaussianLeafFitting().scale(
        values=np.array([3.0]), weights=np.array([0.4]), location=3.0
    )

    assert scale == 0.0
