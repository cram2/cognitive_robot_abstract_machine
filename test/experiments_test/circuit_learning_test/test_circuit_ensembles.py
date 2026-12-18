"""
Tests of the bagged and boosted ensembles of the circuit learning benchmark, which mix
the circuits another method learned under one sum unit.
"""

from __future__ import annotations

# %% imports
import time
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pytest
from scipy.special import logsumexp

from experiments.circuit_learning.datasets import BenchmarkDataset
from experiments.circuit_learning.methods import (
    BaggedEnsemble,
    BenchmarkMethods,
    BoostedEnsemble,
    EnsembleKind,
    EnsembleOfLearnedCircuits,
    JointProbabilityTreeBaseline,
    LearnedCircuit,
    LearningMethod,
    RegularizedHiddenChowLiuTree,
    TrainingContext,
)
from experiments.circuit_learning.exceptions import UnnamedEnsembleError
from experiments.circuit_learning.settings import ComputationSetting
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
)


@pytest.fixture
def context() -> TrainingContext:
    """
    :return: Limits that every method of these tests trains within.
    """
    return TrainingContext(
        convergence=Convergence(maximum_epochs=1), memory_budget_bytes=2**30
    )


@pytest.fixture
def tree_method() -> JointProbabilityTreeBaseline:
    """
    :return: Joint probability trees with few leaves, fast to learn.
    """
    return JointProbabilityTreeBaseline(minimum_samples_per_leaf=0.2)


# %% registration


@pytest.mark.parametrize("ensemble_type", [BaggedEnsemble, BoostedEnsemble])
def test_every_registered_ensemble_is_found_by_its_name(ensemble_type):
    """
    Every ensemble the benchmark lists is named after its kind and the method it wraps,
    and is found by that name.
    """
    methods = BenchmarkMethods()
    ensembles = [
        method for method in methods.methods if isinstance(method, ensemble_type)
    ]

    for ensemble in ensembles:
        assert methods.find(name=ensemble.name) is ensemble
        assert ensemble.name.startswith(ensemble.method.name)
    assert {ensemble.method.name for ensemble in ensembles} == {
        LearningMethod.JOINT_PROBABILITY_TREE,
        LearningMethod.HIDDEN_CHOW_LIU_TREE,
        LearningMethod.LEARN_SUM_PRODUCT_NETWORK,
        LearningMethod.STRUDEL,
        LearningMethod.CUTSET_NETWORK,
    }


def test_an_ensemble_of_a_method_without_ensemble_names_is_refused():
    """
    An ensemble whose name the benchmark does not list cannot be made.
    """
    with pytest.raises(UnnamedEnsembleError):
        BaggedEnsemble(method=RegularizedHiddenChowLiuTree())


def test_an_ensemble_learns_in_the_settings_of_its_method(tree_method):
    """
    An ensemble learns in the settings, and from the datasets, its method does.
    """
    ensemble = BaggedEnsemble(method=tree_method)

    assert ensemble.settings() == tree_method.settings()
    assert ensemble.kind is EnsembleKind.BAGGING


# %% training rows


def test_selected_training_rows_keep_the_variables(dataset):
    """
    Selecting training rows repeats them as often as their positions and keeps the
    variables of every split.
    """
    positions = np.array([0, 0, 3])

    selected = dataset.select_training_rows(positions=positions)

    assert selected.variables is dataset.variables
    assert selected.train.equals(dataset.train.iloc[positions].reset_index(drop=True))
    assert selected.validation is dataset.validation


# %% bagging


def learned_log_likelihoods(
    *,
    ensemble: EnsembleOfLearnedCircuits,
    dataset: BenchmarkDataset,
    context: TrainingContext,
) -> tuple[np.ndarray, np.ndarray]:
    """
    :return: The log-likelihood of every test row under the learned ensemble, and under
        every component of its root.
    """
    setting = ComputationSetting.host()
    circuit = ensemble.learn(dataset=dataset, setting=setting, context=context).circuit
    rows = setting.asarray(rows=dataset.encoded(frame=dataset.test))
    return np.asarray(circuit.log_likelihood(events=rows)), np.stack(
        [
            np.asarray(component.log_likelihood(events=rows))
            for component in circuit.root_mixture_components()
        ]
    )


def test_bagging_weights_its_components_equally(dataset, tree_method, context):
    """
    A bagged ensemble is the uniform mixture of as many components as it learns.
    """
    ensemble = BaggedEnsemble(method=tree_method, number_of_components=3)

    log_likelihoods, component_log_likelihoods = learned_log_likelihoods(
        ensemble=ensemble, dataset=dataset, context=context
    )

    assert len(component_log_likelihoods) == ensemble.number_of_components
    assert log_likelihoods == pytest.approx(
        logsumexp(component_log_likelihoods, axis=0) - np.log(3)
    )


def test_bagging_is_reproducible_from_its_seed(dataset, tree_method, context):
    """
    The same seed sequence learns the same ensemble.
    """
    first, _ = learned_log_likelihoods(
        ensemble=BaggedEnsemble(method=tree_method, number_of_components=2),
        dataset=dataset,
        context=context,
    )
    second, _ = learned_log_likelihoods(
        ensemble=BaggedEnsemble(method=tree_method, number_of_components=2),
        dataset=dataset,
        context=context,
    )

    assert first == pytest.approx(second)


# %% boosting


def test_inverse_likelihoods_weigh_the_rows(tree_method):
    """
    A row half as likely is drawn twice as often.
    """
    weights = BoostedEnsemble(method=tree_method).row_weights(
        log_likelihoods=np.log(np.array([0.5, 0.25]))
    )

    assert weights == pytest.approx([1 / 3, 2 / 3])


def test_no_row_weighs_more_than_the_limit_allows(tree_method):
    """
    An outlier, an impossible row included, weighs at most the limit times the most
    likely row.
    """
    ensemble = BoostedEnsemble(method=tree_method, row_weight_ratio_limit=10.0)

    weights = ensemble.row_weights(
        log_likelihoods=np.array([0.0, -1.0, -100.0, -np.inf])
    )

    assert weights[2] / weights[0] == pytest.approx(ensemble.row_weight_ratio_limit)
    assert weights[3] == pytest.approx(weights[2])


@pytest.mark.parametrize(
    ("component_likelihoods", "expected_weight"),
    [([0.8, 0.2], 0.5), ([0.1, 0.4], 0.0), ([0.4, 0.9], 1.0)],
)
def test_component_weight_maximizes_the_training_likelihood(
    tree_method, component_likelihoods, expected_weight
):
    """
    A component as good as the ensemble on mirrored rows gets half the weight, one worse
    everywhere none, and one better everywhere all of it.
    """
    weight = BoostedEnsemble(method=tree_method).component_weight(
        ensemble_log_likelihoods=np.log([0.2, 0.8]),
        component_log_likelihoods=np.log(component_likelihoods),
    )

    assert weight == pytest.approx(expected_weight)


def test_boosting_does_not_lower_the_training_likelihood(dataset, tree_method, context):
    """
    Every boosting round mixes its component in with the weight that maximizes the
    training log-likelihood, so more rounds fit the training rows at least as well.
    """
    setting = ComputationSetting.host()
    rows = setting.asarray(rows=dataset.encoded(frame=dataset.train))

    def mean_training_log_likelihood(number_of_components: int) -> float:
        """
        :param number_of_components: The number of boosting rounds.
        :return: The mean training log-likelihood of the boosted ensemble.
        """
        circuit = (
            BoostedEnsemble(
                method=tree_method, number_of_components=number_of_components
            )
            .learn(dataset=dataset, setting=setting, context=context)
            .circuit
        )
        return float(np.mean(np.asarray(circuit.log_likelihood(events=rows))))

    assert mean_training_log_likelihood(3) >= mean_training_log_likelihood(1) - 1e-9


# %% training time


@dataclass(kw_only=True, frozen=True)
class GivenTrainingTime:
    """
    The training time one learning was given, and when it began.
    """

    began: float
    """
    When the learning began, in seconds of :func:`time.monotonic`.
    """

    maximum_duration: timedelta | None
    """
    The longest the learning may train.
    """


@dataclass(kw_only=True)
class TrainingTimeRecordingMethod(JointProbabilityTreeBaseline):
    """
    A joint probability tree that records the training time every learning is given.
    """

    given_training_times: list[GivenTrainingTime] = field(default_factory=list)
    """
    The training time of every call of :meth:`learn`, in order.
    """

    def learn(
        self,
        *,
        dataset: BenchmarkDataset,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        self.given_training_times.append(
            GivenTrainingTime(
                began=time.monotonic(),
                maximum_duration=context.convergence.maximum_duration,
            )
        )
        return super().learn(dataset=dataset, setting=setting, context=context)


@pytest.mark.parametrize("ensemble_type", [BaggedEnsemble, BoostedEnsemble])
def test_components_share_the_training_time_of_the_ensemble(dataset, ensemble_type):
    """
    Each component gets the training time left, shared equally by the components still
    to learn, so the ensemble trains no longer than its context allows one method to.
    """
    method = TrainingTimeRecordingMethod(minimum_samples_per_leaf=0.2)
    training_time = timedelta(hours=1)
    ensemble = ensemble_type(method=method, number_of_components=4)
    began = time.monotonic()

    ensemble.learn(
        dataset=dataset,
        setting=ComputationSetting.host(),
        context=TrainingContext(
            convergence=Convergence(maximum_duration=training_time),
            memory_budget_bytes=2**30,
        ),
    )

    given = method.given_training_times
    clock_tolerance = timedelta(seconds=1)
    assert len(given) == ensemble.number_of_components
    for index, component in enumerate(given):
        spent = timedelta(seconds=component.began - began)
        components_left = ensemble.number_of_components - index
        assert (
            spent + component.maximum_duration * components_left
            <= training_time + clock_tolerance
        )
    last_spent = timedelta(seconds=given[-1].began - began)
    assert given[-1].maximum_duration >= training_time - last_spent - clock_tolerance
