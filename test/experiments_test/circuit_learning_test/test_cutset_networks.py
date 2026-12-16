"""
Tests of the learning methods of the circuit learning benchmark that learn cutset
networks :cite:`rahman2014cutset`, pruned or not, and their mixtures.
"""

from __future__ import annotations

# %% imports
import dataclasses
import time
from dataclasses import dataclass, field
from datetime import timedelta

import jax
import numpy as np
import pandas as pd
import pytest

from experiments.circuit_learning.datasets import BenchmarkDataset, DatasetName
from experiments.circuit_learning.evaluation import ChunkedLogLikelihoodEvaluation
from experiments.circuit_learning.methods import (
    BenchmarkMethods,
    CutsetNetworkByReducedErrorPruning,
    CutsetNetworkByStoppedSplitting,
    LearnedCircuit,
    LearningMethod,
    MixtureOfCutsetNetworksByExpectationMaximization,
    TrainingContext,
)
from experiments.circuit_learning.settings import (
    ComputationSetting,
    EdgeRepresentation,
)
from krrood_compute_resources.devices import Device
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
)
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_storage import (
    ArrayLibrary,
    FloatingPointType,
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
def context() -> TrainingContext:
    """
    :return: Limits of at most ten epochs of every phase.
    """
    return TrainingContext(
        convergence=Convergence(maximum_epochs=10, patience=10),
        memory_budget_bytes=2**30,
    )


@pytest.fixture
def jax_on_central_processor() -> ComputationSetting:
    """
    :return: Jax on the central processor in double precision.
    """
    return ComputationSetting(
        array_library=ArrayLibrary.JAX,
        device=Device.CENTRAL_PROCESSOR,
        floating_point_type=FloatingPointType.FLOAT64,
        edge_representation=EdgeRepresentation.BLOCK,
    )


def mean_log_likelihood(
    *, circuit: LayeredProbabilisticCircuit, rows: np.ndarray
) -> float:
    """
    :param circuit: A learned circuit of any backend.
    :param rows: Encoded rows.
    :return: The mean log-likelihood of the rows.
    """
    return float(
        ChunkedLogLikelihoodEvaluation(circuit=circuit)
        .compute_log_likelihoods(rows=rows)
        .mean()
    )


# %% registration


@pytest.mark.parametrize(
    "name, method_type",
    [
        (LearningMethod.CUTSET_NETWORK, CutsetNetworkByStoppedSplitting),
        (LearningMethod.PRUNED_CUTSET_NETWORK, CutsetNetworkByReducedErrorPruning),
        (
            LearningMethod.MIXTURE_OF_CUTSET_NETWORKS,
            MixtureOfCutsetNetworksByExpectationMaximization,
        ),
    ],
)
def test_the_benchmark_lists_the_cutset_network_methods(name, method_type):
    """
    The benchmark finds every cutset network method by its name.
    """
    assert isinstance(BenchmarkMethods().find(name=name), method_type)


def test_the_mixture_trains_with_jax_and_torch():
    """
    The expectation maximization of the mixture trains in every jax and torch setting.
    """
    assert MixtureOfCutsetNetworksByExpectationMaximization().settings() == (
        ComputationSetting.grid(array_libraries=(ArrayLibrary.JAX, ArrayLibrary.TORCH))
    )


# %% single networks


def test_cutset_network_is_deterministic(symbolic_dataset, context):
    """
    The learned cutset network is a deterministic circuit without a training history.
    """
    learned = CutsetNetworkByStoppedSplitting().learn(
        dataset=symbolic_dataset, setting=ComputationSetting.host(), context=context
    )

    assert learned.circuit.is_deterministic()
    assert learned.history is None


def test_pruning_never_lowers_the_validation_likelihood(symbolic_dataset, context):
    """
    Pruning replaces a node only where that raises the validation log-likelihood, so the
    pruned network fits the validation rows at least as well as the grown one.
    """
    method = CutsetNetworkByReducedErrorPruning()
    setting = ComputationSetting.host()
    validation_rows = symbolic_dataset.encoded(frame=symbolic_dataset.validation)
    grown = CutsetNetworkByStoppedSplitting(learning=method.learning).learn(
        dataset=symbolic_dataset, setting=setting, context=context
    )

    pruned = method.learn(dataset=symbolic_dataset, setting=setting, context=context)

    assert mean_log_likelihood(
        circuit=pruned.circuit, rows=validation_rows
    ) >= mean_log_likelihood(circuit=grown.circuit, rows=validation_rows)


def test_cutset_network_learns_from_mixed_variables(dataset, context):
    """
    Over continuous and symbolic variables every test row gets a positive likelihood.
    """
    learned = CutsetNetworkByStoppedSplitting().learn(
        dataset=dataset, setting=ComputationSetting.host(), context=context
    )

    log_likelihoods = ChunkedLogLikelihoodEvaluation(
        circuit=learned.circuit
    ).compute_log_likelihoods(rows=dataset.encoded(frame=dataset.test))
    assert np.isfinite(log_likelihoods).all()


# %% mixtures


def test_mixture_trains_at_most_its_epochs(
    symbolic_dataset, context, jax_on_central_processor
):
    """
    The expectation maximization of every number of components stops after the most
    epochs of the method, below those of the context.
    """
    method = MixtureOfCutsetNetworksByExpectationMaximization(
        numbers_of_components=(2,), most_epochs=3
    )

    with jax.enable_x64(True):
        learned = method.learn(
            dataset=symbolic_dataset,
            setting=jax_on_central_processor,
            context=context,
        )

    assert learned.history.epochs == method.most_epochs * len(method.phases)


def test_mixture_keeps_the_number_of_components_of_the_best_validation_score(
    symbolic_dataset, context, jax_on_central_processor
):
    """
    The kept mixture fits the validation rows as well as the better of the mixtures
    learned with each number of components alone.
    """
    method = MixtureOfCutsetNetworksByExpectationMaximization(
        numbers_of_components=(1, 3), most_epochs=2
    )
    setting = jax_on_central_processor
    capped = dataclasses.replace(
        context,
        convergence=dataclasses.replace(
            context.convergence, maximum_epochs=method.most_epochs
        ),
    )
    validation_rows = symbolic_dataset.encoded(frame=symbolic_dataset.validation)
    rows = symbolic_dataset.encoded(frame=symbolic_dataset.train)
    seed_sequences = method.structure_seed_sequence.children(number=2)

    with jax.enable_x64(True):
        learned = method.learn(
            dataset=symbolic_dataset, setting=setting, context=context
        )
        candidates = [
            method.learned_by_phases(
                host=method.initial_circuit(
                    dataset=symbolic_dataset,
                    number_of_components=number_of_components,
                    seed_sequence=seed_sequence,
                ),
                rows=rows,
                setting=setting,
                context=capped,
            )
            for number_of_components, seed_sequence in zip(
                method.numbers_of_components, seed_sequences
            )
        ]
        kept = mean_log_likelihood(circuit=learned.circuit, rows=validation_rows)
        best = max(
            mean_log_likelihood(circuit=candidate.circuit, rows=validation_rows)
            for candidate in candidates
        )

    assert kept == pytest.approx(best)


def test_mixture_tries_no_further_number_of_components_once_out_of_time(
    symbolic_dataset, context, jax_on_central_processor
):
    """
    Without training time, only the first number of components is learned and kept.
    """
    method = MixtureOfCutsetNetworksByExpectationMaximization(
        numbers_of_components=(1, 3), most_epochs=2
    )
    out_of_time = dataclasses.replace(
        context,
        convergence=dataclasses.replace(
            context.convergence,
            maximum_epochs=method.most_epochs,
            maximum_duration=timedelta(),
        ),
    )
    validation_rows = symbolic_dataset.encoded(frame=symbolic_dataset.validation)
    [first_seed_sequence, _] = method.structure_seed_sequence.children(number=2)

    with jax.enable_x64(True):
        learned = method.learn(
            dataset=symbolic_dataset,
            setting=jax_on_central_processor,
            context=out_of_time,
        )
        first = method.learned_by_phases(
            host=method.initial_circuit(
                dataset=symbolic_dataset,
                number_of_components=method.numbers_of_components[0],
                seed_sequence=first_seed_sequence,
            ),
            rows=symbolic_dataset.encoded(frame=symbolic_dataset.train),
            setting=jax_on_central_processor,
            context=out_of_time,
        )
        kept = mean_log_likelihood(circuit=learned.circuit, rows=validation_rows)
        expected = mean_log_likelihood(circuit=first.circuit, rows=validation_rows)

    assert kept == pytest.approx(expected)


@dataclass(kw_only=True)
class MixtureWhoseStructureOutlastsItsTime(
    MixtureOfCutsetNetworksByExpectationMaximization
):
    """
    A mixture of cutset networks whose structure takes longer to learn than its whole
    training time, and which records the limits its parameters are trained within.
    """

    structure_duration: timedelta = timedelta(milliseconds=300)
    """
    How long learning the structure of a mixture takes.
    """

    training_contexts: list[TrainingContext] = field(default_factory=list)
    """
    The limits of every training of parameters, in order.
    """

    def initial_circuit(
        self,
        *,
        dataset: BenchmarkDataset,
        number_of_components: int,
        seed_sequence: ComparableSeedSequence,
    ) -> LayeredProbabilisticCircuit:
        """
        :meth:`MixtureOfCutsetNetworksByExpectationMaximization.initial_circuit`, after
        :attr:`structure_duration` has passed.
        """
        time.sleep(self.structure_duration.total_seconds())
        return super().initial_circuit(
            dataset=dataset,
            number_of_components=number_of_components,
            seed_sequence=seed_sequence,
        )

    def learned_by_phases(
        self,
        *,
        host: LayeredProbabilisticCircuit,
        rows: np.ndarray,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        """
        :meth:`MixtureOfCutsetNetworksByExpectationMaximization.learned_by_phases`,
        recording the context in :attr:`training_contexts`.
        """
        self.training_contexts.append(context)
        return super().learned_by_phases(
            host=host, rows=rows, setting=setting, context=context
        )


def test_learning_the_structure_of_the_mixture_takes_from_its_training_time(
    symbolic_dataset, context, jax_on_central_processor
):
    """
    The time the structure of a mixture takes is no longer left to train its parameters.
    """
    method = MixtureWhoseStructureOutlastsItsTime(
        numbers_of_components=(1,), most_epochs=1
    )
    short = dataclasses.replace(
        context,
        convergence=dataclasses.replace(
            context.convergence, maximum_duration=method.structure_duration / 3
        ),
    )

    with jax.enable_x64(True):
        method.learn(
            dataset=symbolic_dataset, setting=jax_on_central_processor, context=short
        )

    [training_context] = method.training_contexts
    assert training_context.is_out_of_time()
