"""
Tests of the search for the split of a joint probability tree that most reduces the
impurity of its targets.
"""

from __future__ import annotations

from enum import Enum

import numpy as np
import pandas as pd
import pytest

from krrood.probabilistic_models.learning.structure.jpt.impurity import Impurity
from krrood.probabilistic_models.learning.structure.jpt.jpt import JointProbabilityTree
from krrood.probabilistic_models.learning.structure.jpt.variables import (
    infer_variables_from_dataframe,
)


class Letter(Enum):
    """
    The categories of a symbolic column.
    """

    A = 0
    B = 1
    C = 2

    def __hash__(self) -> int:
        return hash(self.value)


# %% data and the impurity set up on it


def set_up_impurity(
    *, data: pd.DataFrame, minimum_samples_per_leaf: int = 1
) -> Impurity:
    """
    The impurity of a tree over every column of ``data``, set up on it.
    """
    tree = JointProbabilityTree(
        annotated_variables=infer_variables_from_dataframe(data),
        minimum_samples_per_leaf=minimum_samples_per_leaf,
    )
    impurity = tree.construct_impurity()
    impurity.setup(
        np.ascontiguousarray(tree.preprocess_data(data=data)),
        np.arange(len(data), dtype=np.int64),
    )
    return impurity


@pytest.fixture
def two_clusters() -> pd.DataFrame:
    """
    Two clusters of ``x`` in shuffled rows, each with a constant ``y`` of its own.
    """
    x = np.array([12.0, 3.0, 0.0, 14.0, 1.0, 10.0, 4.0, 13.0, 2.0, 11.0])
    return pd.DataFrame({"x": x, "y": (x >= 10).astype(float)})


@pytest.fixture
def letters_determining_y() -> pd.DataFrame:
    """
    A symbolic column ``s`` whose value ``A`` alone has ``y`` zero.
    """
    s = [Letter.B, Letter.A, Letter.C, Letter.A, Letter.B, Letter.C, Letter.A]
    return pd.DataFrame(
        {"s": s, "y": [0.0 if letter == Letter.A else 1.0 for letter in s]}
    )


# %% numeric features


def test_a_numeric_split_between_two_clusters_removes_all_variance(two_clusters):
    impurity = set_up_impurity(data=two_clusters)

    assert impurity.compute_best_split(0, len(two_clusters)) == 1.0


def test_a_numeric_split_puts_one_cluster_left_of_it(two_clusters):
    impurity = set_up_impurity(data=two_clusters)
    impurity.compute_best_split(0, len(two_clusters))

    left = np.asarray(impurity.indices[: impurity.best_split_pos + 1])
    assert set(left) == set(np.flatnonzero(two_clusters["x"] < 10))


# %% symbolic features


def test_a_symbolic_split_moves_the_separated_value_to_the_front(
    letters_determining_y,
):
    impurity = set_up_impurity(data=letters_determining_y)

    assert impurity.compute_best_split(0, len(letters_determining_y)) == 1.0
    left = np.asarray(impurity.indices[: impurity.best_split_pos + 1])
    assert set(left) == set(np.flatnonzero(letters_determining_y["s"] == Letter.A))


# %% admissibility


def test_no_split_is_admissible_with_too_few_samples_per_side(two_clusters):
    impurity = set_up_impurity(
        data=two_clusters, minimum_samples_per_leaf=len(two_clusters)
    )

    assert impurity.compute_best_split(0, len(two_clusters)) == -np.inf
