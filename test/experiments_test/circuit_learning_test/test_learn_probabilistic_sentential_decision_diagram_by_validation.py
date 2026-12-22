"""
Tests of the learning method of the circuit learning benchmark that learns a
probabilistic sentential decision diagram by LearnPSDD :cite:`liang2017learning`.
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
    LearnProbabilisticSententialDecisionDiagramByValidation,
    TrainingContext,
)
from experiments.circuit_learning.settings import ComputationSetting
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
)
from krrood.probabilistic_models.learning.structure.learn_probabilistic_sentential_decision_diagram.learn_probabilistic_sentential_decision_diagram import (
    LearnProbabilisticSententialDecisionDiagram,
)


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
def short_search() -> LearnProbabilisticSententialDecisionDiagramByValidation:
    """
    LearnPSDD stopped early.
    """
    return LearnProbabilisticSententialDecisionDiagramByValidation(
        search=LearnProbabilisticSententialDecisionDiagram(maximum_operations=10)
    )


# %% registration


def test_the_benchmark_lists_learn_psdd():
    """
    The benchmark finds the method by its name.
    """
    method = BenchmarkMethods().find(
        name=LearningMethod.LEARN_PROBABILISTIC_SENTENTIAL_DECISION_DIAGRAM
    )

    assert isinstance(method, LearnProbabilisticSententialDecisionDiagramByValidation)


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

    scores = short_search.search.learn(
        variables=symbolic_dataset.variables,
        data=symbolic_dataset.encoded(frame=symbolic_dataset.train),
        validation_data=validation_rows,
    ).mean_validation_log_likelihoods
    assert learned.circuit.is_deterministic()
    assert learned.history is None
    assert np.asarray(
        learned.circuit.log_likelihood(events=setting.asarray(rows=validation_rows))
    ).mean() == pytest.approx(max(scores))


def test_learns_a_deterministic_circuit_from_mixed_variables(dataset, short_search):
    """
    Over continuous and symbolic variables the learned circuit is deterministic and
    gives every test row a positive likelihood.
    """
    setting = ComputationSetting.host()

    learned = short_search.learn(
        dataset=dataset,
        setting=setting,
        context=TrainingContext(
            convergence=Convergence(maximum_epochs=1), memory_budget_bytes=2**30
        ),
    )

    log_likelihoods = learned.circuit.log_likelihood(
        events=setting.asarray(rows=dataset.encoded(frame=dataset.test))
    )
    assert short_search.supports(dataset=dataset)
    assert learned.circuit.is_deterministic()
    assert np.isfinite(np.asarray(log_likelihoods)).all()
