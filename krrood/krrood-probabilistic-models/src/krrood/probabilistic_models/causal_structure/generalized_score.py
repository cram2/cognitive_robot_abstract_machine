"""
The generalized score of a column given its parents :cite:p:`huang2018generalized`,
which assumes no form of the relations between them.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt

from krrood.patterns.called_positionally import called_positionally

# %% the score


@dataclass(frozen=True, kw_only=True)
class GeneralizedScore:
    """
    The generalized score :cite:p:`huang2018generalized`: the log-likelihood of a
    regression of a column's kernel features on its parents' kernel features,
    cross-validated over folds of the rows. A higher score is better; its cost grows
    cubically with the rows.
    """

    fold_count: int = 10
    """
    How many folds of the rows the likelihood is cross-validated over.
    """

    regression_regularization: float = 0.01
    """
    The ridge regularization of the regression on the parents' features.
    """

    noise_variance: float = 0.01
    """
    The variance of the noise of the column's features.
    """

    @called_positionally
    def local_score(
        self,
        columns: npt.NDArray[np.floating],
        node: int,
        parents: list[int],
        parameters: None = None,
    ) -> float:
        """
        :param columns: The columns, scaled to zero mean and unit variance.
        :param node: The position of the scored column.
        :param parents: The positions of its parents.
        :param parameters: What causal-learn passes as a score's parameters; this score
            holds them as fields.
        :return: The score of the column given its parents.
        """
        column_kernel = self.centred_kernel(columns=columns[:, [node]])
        parent_kernel = self.centred_kernel(columns=columns[:, parents])
        return -float(
            np.mean(
                [
                    CrossValidationFold(
                        score=self,
                        column_kernel=column_kernel,
                        parent_kernel=parent_kernel,
                        held_out_rows=rows,
                    ).negative_log_likelihood()
                    for rows in self.folds(row_count=columns.shape[0])
                ]
            )
        )

    @staticmethod
    def centred_kernel(*, columns: npt.NDArray[np.floating]) -> npt.NDArray:
        """
        :param columns: Some of the columns, possibly none.
        :return: The product of a Gaussian kernel of each column, twice as wide as the
            median heuristic's, centred in feature space; zero for no columns.
        """
        row_count = columns.shape[0]
        kernel = np.ones((row_count, row_count))
        for column in columns.T:
            squared_distances = np.subtract.outer(column, column) ** 2
            pairs = squared_distances[np.triu_indices(row_count, k=1)]
            width = 2 * np.sqrt(np.median(pairs[pairs > 0]) / 2)
            kernel *= np.exp(-squared_distances / (2 * width**2))
        centring = np.eye(row_count) - 1 / row_count
        return centring @ kernel @ centring

    def folds(self, *, row_count: int) -> list[npt.NDArray[np.integer]]:
        """
        :param row_count: How many rows there are.
        :return: The positions of the rows of each fold: consecutive blocks of one size,
            the last also holding the rows left over.
        """
        size = row_count // self.fold_count
        starts = [index * size for index in range(self.fold_count)] + [row_count]
        return [np.arange(start, end) for start, end in itertools.pairwise(starts)]


# %% one fold of the cross-validation


@dataclass(frozen=True, kw_only=True)
class CrossValidationFold:
    """
    One fold of the generalized score's cross-validation: a kernel ridge regression of a
    column's features on its parents' features, fitted on the rows outside the fold and
    scored on the fold's rows.
    """

    score: GeneralizedScore
    """
    The score whose regularization and noise variance the regression takes.
    """

    column_kernel: npt.NDArray[np.floating]
    """
    The centred kernel of the column over every row.
    """

    parent_kernel: npt.NDArray[np.floating]
    """
    The centred kernel of the column's parents over every row.
    """

    held_out_rows: npt.NDArray[np.integer]
    """
    The positions of the fold's rows.
    """

    @cached_property
    def training_rows(self) -> npt.NDArray[np.integer]:
        """
        :return: The positions of the rows outside the fold, which the regression is
            fitted on.
        """
        return np.setdiff1d(np.arange(len(self.column_kernel)), self.held_out_rows)

    @cached_property
    def inverse_regularized_parent_kernel(self) -> npt.NDArray[np.floating]:
        """
        :return: :math:`R = (K_{pa} + n \\lambda I)^{-1}`, with :math:`K_{pa}` the
            parents' kernel over the :math:`n` training rows and :math:`\\lambda` the
            regression's regularization.
        """
        training_count = len(self.training_rows)
        return np.linalg.inv(
            self.parent_kernel[np.ix_(self.training_rows, self.training_rows)]
            + training_count
            * self.score.regression_regularization
            * np.eye(training_count)
        )

    @cached_property
    def residual_weights(self) -> npt.NDArray[np.floating]:
        """
        :return: One column per held-out row, holding the weight of every row's features
            in that row's residual: one for its own features, and minus the regression's
            weights for the training rows' features.
        """
        weights = np.zeros((len(self.column_kernel), len(self.held_out_rows)))
        weights[self.held_out_rows] = np.eye(len(self.held_out_rows))
        weights[self.training_rows] = (
            -self.inverse_regularized_parent_kernel
            @ self.parent_kernel[np.ix_(self.training_rows, self.held_out_rows)]
        )
        return weights

    @cached_property
    def coefficient_covariance_weight(self) -> float:
        """
        :return: :math:`w = n \\lambda^2 / \\sigma^2`, the weight of the outer products of
            the regression's coefficients :math:`C C^T` in the residuals' covariance over
            the noise variance :math:`\\sigma^2`, :math:`I + w C C^T`.
        """
        return (
            len(self.training_rows)
            * self.score.regression_regularization**2
            / self.score.noise_variance
        )

    @cached_property
    def regularized_coefficient_gram(self) -> npt.NDArray[np.floating]:
        """
        :return: :math:`I + w C^T C = I + w R K_x R`, with :math:`C = \\Phi R` the
            regression's coefficients, one feature-space vector per training row,
            :math:`\\Phi` the training rows' features and :math:`K_x` their kernel. It has
            the determinant of the residuals' covariance over the noise variance,
            :math:`I + w C C^T`.
        """
        column_training = self.column_kernel[
            np.ix_(self.training_rows, self.training_rows)
        ]
        inverse = self.inverse_regularized_parent_kernel
        return (
            np.eye(len(self.training_rows))
            + self.coefficient_covariance_weight * inverse @ column_training @ inverse
        )

    def squared_residual_distance(self) -> float:
        """
        :return: The sum of the held-out rows' squared Mahalanobis distances of their
            residuals under the residuals' covariance :math:`\\sigma^2 (I + w C C^T)`.
        """
        residual_gram = (
            self.residual_weights.T @ self.column_kernel @ self.residual_weights
        )
        coefficient_residual_products = (
            self.inverse_regularized_parent_kernel
            @ self.column_kernel[self.training_rows]
            @ self.residual_weights
        )
        explained_by_coefficients = coefficient_residual_products.T @ np.linalg.solve(
            self.regularized_coefficient_gram, coefficient_residual_products
        )
        return (
            np.trace(residual_gram)
            - self.coefficient_covariance_weight * np.trace(explained_by_coefficients)
        ) / self.score.noise_variance

    def negative_log_likelihood(self) -> float:
        """
        :return: The negative log-likelihood of the held-out rows' residuals in feature
            space, as :cite:t:`huang2018generalized` define it from
            :meth:`squared_residual_distance` and the log-determinant of
            :attr:`regularized_coefficient_gram`.
        """
        held_out_count = len(self.held_out_rows)
        _, log_determinant = np.linalg.slogdet(self.regularized_coefficient_gram)
        return (
            held_out_count**2 * np.log(2 * np.pi)
            + held_out_count * log_determinant / 2
            + self.squared_residual_distance()
        ) / 2
