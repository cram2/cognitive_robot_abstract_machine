"""
The generalized score of a column given its parents :cite:p:`huang2018generalized`,
which assumes no form of the relations between them.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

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
                    self.held_out_cost(
                        column_kernel=column_kernel,
                        parent_kernel=parent_kernel,
                        held_out=fold,
                    )
                    for fold in self.folds(row_count=columns.shape[0])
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

    def held_out_cost(
        self,
        *,
        column_kernel: npt.NDArray,
        parent_kernel: npt.NDArray,
        held_out: npt.NDArray[np.integer],
    ) -> float:
        """
        :param column_kernel: The centred kernel of the scored column.
        :param parent_kernel: The centred kernel of its parents.
        :param held_out: The positions of the rows of one fold.
        :return: The negative log-likelihood of the fold's features under the
            regression fitted on the other rows.
        """
        kept = np.setdiff1d(np.arange(column_kernel.shape[0]), held_out)
        kept_count, held_out_count = len(kept), len(held_out)
        column_kept = column_kernel[np.ix_(kept, kept)]
        column_across = column_kernel[np.ix_(kept, held_out)]
        parent_across = parent_kernel[np.ix_(kept, held_out)]
        identity = np.eye(kept_count)
        weight = kept_count * self.regression_regularization**2 / self.noise_variance
        ridge = np.linalg.inv(
            parent_kernel[np.ix_(kept, kept)]
            + kept_count * self.regression_regularization * identity
        )
        fitted = ridge @ column_kept @ ridge
        posterior = ridge @ np.linalg.inv(identity + weight * fitted) @ ridge
        residual = (
            column_kernel[np.ix_(held_out, held_out)]
            + parent_across.T @ fitted @ parent_across
            - 2 * column_across.T @ ridge @ parent_across
            - weight * column_across.T @ posterior @ column_across
            - weight
            * parent_across.T
            @ ridge
            @ column_kept
            @ posterior
            @ column_kept
            @ ridge
            @ parent_across
            + 2
            * weight
            * column_across.T
            @ posterior
            @ column_kept
            @ ridge
            @ parent_across
        ) / self.noise_variance
        _, log_determinant = np.linalg.slogdet(identity + weight * fitted)
        return (
            held_out_count**2 * np.log(2 * np.pi)
            + held_out_count * log_determinant / 2
            + np.trace(residual)
        ) / 2
