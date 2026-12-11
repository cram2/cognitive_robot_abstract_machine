"""
Tests of the learning method of the circuit learning benchmark that learns a
deterministic circuit by Strudel :cite:`dang2020strudel`.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pandas as pd
import pytest

from experiments.circuit_learning.datasets import BenchmarkDataset, DatasetName
from experiments.circuit_learning.methods import (
    BenchmarkMethods,
    LearningMethod,
    StrudelByValidation,
    TrainingContext,
)
from experiments.circuit_learning.settings import ComputationSetting
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
)
from krrood.probabilistic_models.learning.structure.strudel.strudel import Strudel


@pytest.fixture
def symbolic_dataset() -> BenchmarkDataset:
    """
    :return: Four binary columns, the second copying the first and the fourth the third
        with a little noise.
    """
    generator = np.random.default_rng(0)

    def frame(number_of_rows: int) -> pd.DataFrame:
        """
        :param number_of_rows: The number of rows.
        :return: The rows.
        """
        first = generator.integers(0, 2, number_of_rows)
        third = generator.integers(0, 2, number_of_rows)
        noise = generator.random((number_of_rows, 2)) < 0.1
        bits = np.stack(
            [first, first ^ noise[:, 0], third, third ^ noise[:, 1]], axis=1
        )
        return pd.DataFrame(bits.astype(str), columns=["a", "b", "c", "d"])

    return BenchmarkDataset(
        name=DatasetName.NLTCS, train=frame(300), validation=frame(100), test=frame(100)
    )


@pytest.fixture
def short_search() -> StrudelByValidation:
    """
    Strudel stopped early.
    """
    return StrudelByValidation(maximum_splits=20, patience=5)


# %% registration


def test_the_benchmark_lists_strudel():
    """
    The benchmark finds the method by its name.
    """
    method = BenchmarkMethods().find(name=LearningMethod.STRUDEL)

    assert isinstance(method, StrudelByValidation)


def test_strudel_supports_symbolic_datasets_only(dataset, symbolic_dataset):
    """
    Strudel learns from datasets whose every variable is symbolic.
    """
    method = StrudelByValidation()

    assert method.supports(dataset=symbolic_dataset)
    assert not method.supports(dataset=dataset)


# %% learning


def test_learned_circuit_is_deterministic_with_the_best_validation_likelihood(
    symbolic_dataset, short_search
):
    """
    The learned circuit is deterministic, so its most likely assignment is exact, and
    gives the validation rows the best mean log-likelihood of the search.
    """
    setting = ComputationSetting.host()
    validation_rows = symbolic_dataset.encoded(frame=symbolic_dataset.validation)

    learned = short_search.learn(
        dataset=symbolic_dataset,
        setting=setting,
        context=TrainingContext(
            convergence=Convergence(maximum_epochs=1), memory_budget_bytes=2**30
        ),
    )

    scores = (
        Strudel(
            variables=symbolic_dataset.variables,
            maximum_splits=short_search.maximum_splits,
            patience=short_search.patience,
        )
        .learn(
            data=symbolic_dataset.encoded(frame=symbolic_dataset.train),
            validation_data=validation_rows,
        )
        .mean_validation_log_likelihoods
    )
    assert learned.circuit.is_deterministic()
    assert learned.history is None
    assert np.asarray(
        learned.circuit.log_likelihood(events=setting.asarray(rows=validation_rows))
    ).mean() == pytest.approx(max(scores))
