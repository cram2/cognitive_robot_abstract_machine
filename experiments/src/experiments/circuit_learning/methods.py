"""
The learning methods of the circuit learning benchmark, each producing a layered circuit
from the training rows of a dataset in a computation setting, iterative methods training
until their loss converges.
"""

from __future__ import annotations

# %% imports
import dataclasses
import time
from datetime import timedelta
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum

import jax
import numpy as np
import numpy.typing as npt
import optax
import pandas as pd
from typing_extensions import Generic, Self, TypeVar

from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood_compute_resources.devices import Device
from krrood_compute_resources.jax_memory import JaxDeviceMemory
from krrood_compute_resources.memory import BudgetedMemory, DeviceMemory, HostMemory

from experiments.circuit_learning.datasets import BenchmarkDataset
from experiments.circuit_learning.evaluation import ChunkedLogLikelihoodEvaluation
from experiments.circuit_learning.exceptions import UnnamedEnsembleError
from krrood.entity_query_language.backends import EntityQueryLanguageGenerativeBackend
from krrood.entity_query_language.factories import a, variable_from
from experiments.circuit_learning.settings import (
    ComputationSetting,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_storage import (
    ArrayLibrary,
)
from krrood.probabilistic_models.seed_sequence import (
    ComparableSeedSequence,
    DependsOnSeedSequence,
)
from krrood.probabilistic_models.adapters.circuit_representations import (
    CircuitRepresentations,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.expectation_maximization import (
    ExpectationMaximization,
    ExpectationMaximizationTraining,
    LearnableUnits,
    MaximizationRegularization,
)
from krrood.probabilistic_models.learning.parameters.circuit_parameter_learning import (
    CircuitParameterLearning,
    TrainingRun,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.gradient_descent import (
    AverageNegativeLogLikelihood,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.tensorized_expectation_maximization import (
    StatisticsMomentum,
    StepSizeScaling,
    TensorizedExpectationMaximization,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.jax_expectation_maximization import (
    JaxExpectationMaximization,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.probabilistic_dropout import (
    ProbabilisticDropout,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.jax_gradient_descent import (
    JaxGradientDescent,
)
from krrood.probabilistic_models.learning.structure.hidden_chow_liu_tree.hidden_chow_liu_tree import (
    HiddenChowLiuTree,
)
from krrood.probabilistic_models.learning.structure.jpt.jpt import JointProbabilityTree
from krrood.probabilistic_models.learning.structure.learn_sum_product_network.learn_sum_product_network import (
    HardIncrementalExpectationMaximization,
    LearnSumProductNetwork,
    SumProductNetworkLearning,
)
from krrood.probabilistic_models.learning.structure.dependence_tests import (
    GTest,
    PearsonChiSquareTest,
    RandomizedDependenceTest,
)
from krrood.probabilistic_models.learning.structure.training_rows import RowSample
from krrood.probabilistic_models.learning.structure.mixed_sum_product_network.mixed_sum_product_network import (
    MixedSumProductNetwork,
    RandomFeatureKMeans,
)
from krrood.probabilistic_models.learning.structure.soft_learn_sum_product_network.soft_learn_sum_product_network import (
    SoftLearnSumProductNetwork,
    SoftRowClustering,
    WeightedExpectationMaximization,
    WeightedKMeans,
)
from krrood.probabilistic_models.learning.structure.discrete_leaf_fitting import (
    DiscreteLeafFitting,
)
from krrood.probabilistic_models.learning.structure.latent_variable_distillation.latent_variable_distillation import (
    LatentVariableDistillation,
    MaskedAutoencoderTraining,
)
from krrood.probabilistic_models.learning.structure.pruning_and_growing.pruning_and_growing import (
    CircuitRelearning,
    ExpectedEdgeCounts,
    PruningAndGrowing,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
    MutualInformationEstimator,
)
from krrood.probabilistic_models.learning.structure.greedy_structure_search import (
    GreedyStructureSearch,
)
from krrood.probabilistic_models.learning.structure.strudel.strudel import Strudel
from krrood.probabilistic_models.learning.structure.learn_probabilistic_sentential_decision_diagram.learn_probabilistic_sentential_decision_diagram import (
    LearnProbabilisticSententialDecisionDiagram,
)
from krrood.probabilistic_models.learning.structure.cutset_network.cutset_network import (
    CutsetNetworkLearning,
    MixtureOfCutsetNetworks,
    ReducedErrorPruning,
)
from krrood.probabilistic_models.learning.structure.jpt.variables import (
    infer_variables_from_dataframe,
)
from krrood.probabilistic_models.learning.structure.region_graph.region_graph import (
    RegionGraph,
)
from krrood.probabilistic_models.learning.parameters.expectation_maximization.torch_expectation_maximization import (
    TorchExpectationMaximization,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.torch_gradient_descent import (
    TorchGradientDescent,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.data_softening import (
    DataSoftening,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.entropy_regularization import (
    EntropyRegularization,
)
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
    ConvergenceHistory,
    LearningRatePlateau,
    MiniBatches,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)

# %% names


class EnsembleKind(StrEnum):
    """
    How the components of an ensemble of learned circuits are learned and weighted.
    """

    BAGGING = "bagging"
    """
    Each component on a bootstrap sample of the training rows, all weighted equally.
    """

    BOOSTING = "boosting"
    """
    Each component on the rows the components before it explain worst.
    """


class LearningMethod(StrEnum):
    """
    A learning method of the benchmark, baselines included.
    """

    RANDOM_TENSORIZED_SUM_PRODUCT_NETWORK_GRADIENT_DESCENT = "RAT-SPN, gradient descent"
    RANDOM_TENSORIZED_SUM_PRODUCT_NETWORK_EXPECTATION_MAXIMIZATION = (
        "RAT-SPN, expectation maximization"
    )
    RANDOM_TENSORIZED_SUM_PRODUCT_NETWORK_ONLINE_EXPECTATION_MAXIMIZATION = (
        "RAT-SPN, online expectation maximization"
    )
    RANDOM_TENSORIZED_SUM_PRODUCT_NETWORK_ANEMONE = "RAT-SPN, Anemone"
    JOINT_PROBABILITY_TREE = "joint probability tree"
    HIDDEN_CHOW_LIU_TREE = "hidden Chow-Liu tree"
    LATENT_VARIABLE_DISTILLATION = "latent variable distillation"
    LEARN_SUM_PRODUCT_NETWORK = "LearnSPN"
    SOFT_LEARN_SUM_PRODUCT_NETWORK = "SoftLearn"
    MIXED_SUM_PRODUCT_NETWORK = "MSPN"
    PRUNING_AND_GROWING = "pruning and growing"
    REGULARIZED_HIDDEN_CHOW_LIU_TREE = "regularized hidden Chow-Liu tree"
    RANDOM_TENSORIZED_SUM_PRODUCT_NETWORK_PROBABILISTIC_DROPOUT = (
        "RAT-SPN, gradient descent with probabilistic dropout"
    )
    STRUDEL = "Strudel"
    LEARN_PROBABILISTIC_SENTENTIAL_DECISION_DIAGRAM = "LearnPSDD"
    JOINT_PROBABILITY_TREE_BAGGING = f"{JOINT_PROBABILITY_TREE}, {EnsembleKind.BAGGING}"
    JOINT_PROBABILITY_TREE_BOOSTING = (
        f"{JOINT_PROBABILITY_TREE}, {EnsembleKind.BOOSTING}"
    )
    HIDDEN_CHOW_LIU_TREE_BAGGING = f"{HIDDEN_CHOW_LIU_TREE}, {EnsembleKind.BAGGING}"
    HIDDEN_CHOW_LIU_TREE_BOOSTING = f"{HIDDEN_CHOW_LIU_TREE}, {EnsembleKind.BOOSTING}"
    LEARN_SUM_PRODUCT_NETWORK_BAGGING = (
        f"{LEARN_SUM_PRODUCT_NETWORK}, {EnsembleKind.BAGGING}"
    )
    LEARN_SUM_PRODUCT_NETWORK_BOOSTING = (
        f"{LEARN_SUM_PRODUCT_NETWORK}, {EnsembleKind.BOOSTING}"
    )
    STRUDEL_BAGGING = f"{STRUDEL}, {EnsembleKind.BAGGING}"
    STRUDEL_BOOSTING = f"{STRUDEL}, {EnsembleKind.BOOSTING}"
    CUTSET_NETWORK = "cutset network"
    PRUNED_CUTSET_NETWORK = "pruned cutset network"
    MIXTURE_OF_CUTSET_NETWORKS = "mixture of cutset networks"
    CUTSET_NETWORK_BAGGING = f"{CUTSET_NETWORK}, {EnsembleKind.BAGGING}"
    CUTSET_NETWORK_BOOSTING = f"{CUTSET_NETWORK}, {EnsembleKind.BOOSTING}"


# %% learners


@dataclass(kw_only=True)
class ParameterLearnerBuilder(ABC):
    """
    A builder of the learner that trains the parameters of a circuit in a setting.
    """

    @abstractmethod
    def learner(
        self, *, root: Layer, setting: ComputationSetting
    ) -> CircuitParameterLearning:
        """
        :param root: The root of the circuit placed as the setting says.
        :param setting: The setting that trains.
        :return: The learner that trains the circuit in the setting.
        """
        raise NotImplementedError


# %% training context


@dataclass(kw_only=True)
class LearnedCircuit:
    """
    A circuit a method learned and how its iterative training ended.
    """

    circuit: LayeredProbabilisticCircuit
    """
    The learned circuit, its parameters stored as the setting it was learned in says.
    """

    history: ConvergenceHistory | None
    """
    The losses of the epochs of the iterative training, ``None`` for methods without.
    """


@dataclass(kw_only=True)
class TrainingContext:
    """
    The limits a method trains within.
    """

    convergence: Convergence
    """
    When iterative training stops.
    """

    memory_budget_bytes: int
    """
    The most memory of its device a training step may allocate.
    """

    def device_memory(self, *, setting: ComputationSetting) -> DeviceMemory:
        """
        :param setting: The setting that trains.
        :return: The memory of its device within :attr:`memory_budget_bytes`.
        """
        memory = (
            JaxDeviceMemory(device=jax.devices(Device.GRAPHICS_PROCESSOR)[0])
            if setting.uses_graphics_processor
            else HostMemory()
        )
        return BudgetedMemory(memory=memory, budget_bytes=self.memory_budget_bytes)

    def log_likelihood_evaluation(
        self,
        *,
        circuit: LayeredProbabilisticCircuit,
        setting: ComputationSetting,
        rows: npt.NDArray[np.float64],
    ) -> ChunkedLogLikelihoodEvaluation:
        """
        :param circuit: The circuit, placed as the setting says.
        :param setting: The setting it computes in.
        :param rows: Encoded rows like those it will evaluate.
        :return: The evaluation of its log-likelihood in chunks that fit in the memory
            of the setting's device within :attr:`memory_budget_bytes`.
        """
        return ChunkedLogLikelihoodEvaluation.fitting_in_memory(
            circuit=circuit, memory=self.device_memory(setting=setting), rows=rows
        )

    def is_out_of_time(self) -> bool:
        """
        :return: Whether no training time is left within the limits.
        """
        return self.convergence.is_out_of_time(elapsed=timedelta())

    def rows_per_step(
        self,
        *,
        circuit: LayeredProbabilisticCircuit,
        setting: ComputationSetting,
        rows: npt.NDArray[np.float64],
        learner_builder: ParameterLearnerBuilder,
    ) -> int:
        """
        :param circuit: The circuit, with host parameters.
        :param setting: The setting that trains.
        :param rows: The encoded training rows.
        :param learner_builder: The builder of the learner that trains.
        :return: The most rows a training step of the builder's learner fits in the
            memory budget, as XLA measures the step in jax on the setting's device with
            the setting's edges, at most all rows.
        """
        jax_setting = dataclasses.replace(setting, array_library=ArrayLibrary.JAX)
        placed = jax_setting.placed(circuit=circuit)
        step_memory = learner_builder.learner(
            root=placed.root, setting=jax_setting
        ).step_memory(jax_setting.asarray(rows=rows))
        batch_size = MiniBatches.fitting_in_memory(
            memory=self.device_memory(setting=setting), step_memory=step_memory
        ).batch_size
        return min(batch_size, len(rows))

    def train_until_converged(
        self,
        *,
        learner: CircuitParameterLearning,
        circuit: LayeredProbabilisticCircuit,
        setting: ComputationSetting,
        rows: npt.NDArray[np.float64],
        most_rows_per_step: int,
        seed_sequence: ComparableSeedSequence,
    ) -> TrainingRun:
        """
        :param learner: The learner of the circuit's root.
        :param circuit: The circuit placed as the setting says.
        :param setting: The setting that trains.
        :param rows: The training rows, as the datasets encode them.
        :param most_rows_per_step: The most rows a step may train on.
        :param seed_sequence: The seed sequence of the order of the rows.
        :return: The run of shuffled mini-batches until :attr:`convergence` stops it.
        """
        mini_batches = MiniBatches(
            batch_size=learner.largest_even_batch_size(rows=most_rows_per_step),
            seed_sequence=seed_sequence,
        )
        return learner.minimize_until_converged(
            setting.asarray(rows=rows),
            convergence=self.convergence,
            mini_batches=mini_batches,
        )


# %% expectation maximization phases


@dataclass(kw_only=True)
class ExpectationMaximizationPhase(ParameterLearnerBuilder):
    """
    Tensorized expectation maximization with one schedule of updates, trained until the
    training context's convergence stops it.
    """

    batch_size: int | None = None
    """
    The most rows per step, fewer if they do not fit in memory; as many as fit if
    ``None``.
    """

    batches_per_update: int | None = None
    """
    The batches after which the parameters are updated, once per epoch if ``None``.
    """

    step_size: float = 1.0
    """
    The share of the way to the maximizing parameters that an update moves.
    """

    step_size_scaling: StepSizeScaling = StepSizeScaling.UNIFORM
    """
    How the step size is scaled for every node.
    """

    statistics_momentum: StatisticsMomentum | None = None
    """
    The running average of the statistics that updates maximize, none if ``None``.
    """

    regularization: MaximizationRegularization = field(
        default_factory=MaximizationRegularization
    )
    """
    The regularization of the maximizing parameters.
    """

    data_softening: DataSoftening | None = None
    """
    The softening of the training rows, none if ``None``.
    """

    entropy_regularization: EntropyRegularization | None = None
    """
    The regularization of the weights by the entropy of the circuit, none if ``None``.
    """

    @classmethod
    def mini_batch(cls) -> Self:
        """
        :return: Mini-batch expectation maximization that moves a tenth of the way to
            the maximizing parameters after every batch of 512 rows.
        """
        return cls(batch_size=512, batches_per_update=1, step_size=0.1)

    def learner(
        self, *, root: Layer, setting: ComputationSetting
    ) -> TensorizedExpectationMaximization:
        if setting.array_library is ArrayLibrary.TORCH:
            return TorchExpectationMaximization(
                layer=root,
                batches_per_update=self.batches_per_update,
                step_size=self.step_size,
                step_size_scaling=self.step_size_scaling,
                statistics_momentum=self.statistics_momentum,
                regularization=self.regularization,
                data_softening=self.data_softening,
                entropy_regularization=self.entropy_regularization,
                records_cuda_graphs=True,
            )
        return JaxExpectationMaximization(
            layer=root,
            batches_per_update=self.batches_per_update,
            step_size=self.step_size,
            step_size_scaling=self.step_size_scaling,
            statistics_momentum=self.statistics_momentum,
            regularization=self.regularization,
            data_softening=self.data_softening,
            entropy_regularization=self.entropy_regularization,
        )


# %% methods


@dataclass(kw_only=True)
class BenchmarkMethod(DependsOnSeedSequence, ABC):
    """
    A way of learning a circuit from the training rows of a dataset.
    """

    seed_sequence: ComparableSeedSequence = field(
        default_factory=lambda: ComparableSeedSequence(entropy=(69,))
    )
    """
    The seed sequence of the structure, the initial parameters and the order of the
    rows.
    """

    @property
    def structure_seed_sequence(self) -> ComparableSeedSequence:
        """
        :return: The child of :attr:`seed_sequence` that the structure and the initial
            parameters are drawn from.
        """
        [structure_seed_sequence, _] = self.seed_sequence.children(number=2)
        return structure_seed_sequence

    @property
    def row_order_seed_sequence(self) -> ComparableSeedSequence:
        """
        :return: The child of :attr:`seed_sequence` that the order of the rows is drawn
            from.
        """
        [_, row_order_seed_sequence] = self.seed_sequence.children(number=2)
        return row_order_seed_sequence

    @property
    @abstractmethod
    def name(self) -> LearningMethod:
        """
        :return: The name of the method.
        """

    @abstractmethod
    def settings(self) -> list[ComputationSetting]:
        """
        :return: The settings the method can learn in, the one it is measured in
            first leading.
        """

    def supports(self, *, dataset: BenchmarkDataset) -> bool:
        """
        :param dataset: A dataset.
        :return: Whether the method learns from the kinds of variables of the dataset.
        """
        return True

    @abstractmethod
    def learn(
        self,
        *,
        dataset: BenchmarkDataset,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        """
        :param dataset: The dataset, of which only the training and validation rows are
            read.
        :param setting: The setting to learn in, one of :meth:`settings`.
        :param context: The limits of training.
        :return: The learned circuit.
        """


@dataclass(kw_only=True)
class RandomTensorizedSumProductNetworkLearning(BenchmarkMethod, ABC):
    """
    A way of learning the parameters of a RAT-SPN :cite:`peharz2020random`, built from a
    random region graph.
    """

    depth: int = 3
    """
    The number of splits of a region graph repetition, at most the base two logarithm of
    the number of variables.
    """

    repetitions: int = 10
    """
    The number of random repetitions of the region graph.
    """

    units: int = 10
    """
    The number of input distributions of a leaf region and sum units of a region.
    """

    def random_circuit(
        self, *, dataset: BenchmarkDataset
    ) -> LayeredProbabilisticCircuit:
        """
        :param dataset: The dataset.
        :return: The randomly initialized RAT-SPN over the variables of the dataset.
        """
        depth = min(self.depth, max(int(np.log2(len(dataset.variables))), 1))
        return (
            RegionGraph(
                variables=dataset.variables,
                partitions=2,
                depth=depth,
                repetitions=self.repetitions,
                seed_sequence=self.structure_seed_sequence,
            )
            .create_random_region_graph()
            .to_probabilistic_circuit(input_units=self.units, sum_units=self.units)
        )


@dataclass(kw_only=True)
class RandomTensorizedSumProductNetworkByMiniBatches(
    RandomTensorizedSumProductNetworkLearning, ParameterLearnerBuilder, ABC
):
    """
    A RAT-SPN whose parameters a learner of the setting's array library trains on
    shuffled mini-batches until the training loss converges.
    """

    batch_size: int = 1024
    """
    The most rows per step, fewer if they do not fit in memory.
    """

    def learn(
        self,
        *,
        dataset: BenchmarkDataset,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        host = self.random_circuit(dataset=dataset)
        rows = dataset.encoded(frame=dataset.train)
        circuit = setting.placed(circuit=host)
        run = context.train_until_converged(
            learner=self.learner(root=circuit.root, setting=setting),
            circuit=circuit,
            setting=setting,
            rows=rows,
            most_rows_per_step=min(
                self.batch_size,
                context.rows_per_step(
                    circuit=host, setting=setting, rows=rows, learner_builder=self
                ),
            ),
            seed_sequence=self.row_order_seed_sequence,
        )
        circuit.root = run.trained_root
        return LearnedCircuit(circuit=circuit, history=run.history)


@dataclass(kw_only=True)
class RandomTensorizedSumProductNetworkByGradientDescent(
    RandomTensorizedSumProductNetworkByMiniBatches
):
    """
    A RAT-SPN trained generatively by mini-batch gradient descent with Adam, whose
    learning rate is reduced on plateaus of the training loss, on batches of at most the
    largest size :cite:`liu2025rethinking` tune Adam over.
    """

    learning_rate: float = 1e-2
    """
    The initial learning rate of Adam.
    """

    learning_rate_plateau: LearningRatePlateau = field(
        default_factory=LearningRatePlateau
    )
    """
    The schedule of the learning rate.
    """

    @property
    def name(self) -> LearningMethod:
        return LearningMethod.RANDOM_TENSORIZED_SUM_PRODUCT_NETWORK_GRADIENT_DESCENT

    @property
    def dropout(self) -> ProbabilisticDropout | None:
        """
        :return: The dropout of every step, none if ``None``.
        """
        return None

    def settings(self) -> list[ComputationSetting]:
        return ComputationSetting.grid(
            array_libraries=(ArrayLibrary.JAX, ArrayLibrary.TORCH)
        )

    def learner(
        self, *, root: Layer, setting: ComputationSetting
    ) -> CircuitParameterLearning:
        if setting.array_library is ArrayLibrary.TORCH:
            return TorchGradientDescent(
                layer=root,
                loss=AverageNegativeLogLikelihood(),
                learning_rate=self.learning_rate,
                learning_rate_plateau=self.learning_rate_plateau,
                records_cuda_graphs=True,
                dropout=self.dropout,
            )
        return JaxGradientDescent(
            layer=root,
            loss=AverageNegativeLogLikelihood(),
            optimizer=optax.inject_hyperparams(optax.adam)(
                learning_rate=self.learning_rate
            ),
            learning_rate_plateau=self.learning_rate_plateau,
            dropout=self.dropout,
        )


@dataclass(kw_only=True)
class RandomTensorizedSumProductNetworkByProbabilisticDropout(
    RandomTensorizedSumProductNetworkByGradientDescent
):
    """
    A RAT-SPN trained as :class:`RandomTensorizedSumProductNetworkByGradientDescent`
    trains one, under the probabilistic dropout at inputs and sums of
    :cite:`peharz2020random`.
    """

    input_keep_probability: float = 0.75
    """
    The probability that an input variable of a row is observed in a step.
    """

    sum_keep_probability: float = 0.75
    """
    The probability that a child node of a sum layer stays in the mixtures of a row in a
    step.
    """

    @property
    def dropout_seed_sequence(self) -> ComparableSeedSequence:
        """
        :return: The child of :attr:`seed_sequence` that the dropout is drawn from,
            independent of :attr:`structure_seed_sequence` and
            :attr:`row_order_seed_sequence`.
        """
        [_, _, dropout_seed_sequence] = self.seed_sequence.children(number=3)
        return dropout_seed_sequence

    @property
    def name(self) -> LearningMethod:
        """
        :return: The name of gradient descent under dropout, see
            :meth:`RandomTensorizedSumProductNetworkByGradientDescent.name`.
        """
        return (
            LearningMethod.RANDOM_TENSORIZED_SUM_PRODUCT_NETWORK_PROBABILISTIC_DROPOUT
        )

    @property
    def dropout(self) -> ProbabilisticDropout:
        """
        Dropout with :attr:`input_keep_probability` and :attr:`sum_keep_probability`,
        see :attr:`RandomTensorizedSumProductNetworkByGradientDescent.dropout`.
        """
        return ProbabilisticDropout(
            input_keep_probability=self.input_keep_probability,
            sum_keep_probability=self.sum_keep_probability,
            seed_sequence=self.dropout_seed_sequence,
        )


@dataclass(kw_only=True)
class RandomTensorizedSumProductNetworkByExpectationMaximization(
    RandomTensorizedSumProductNetworkByMiniBatches
):
    """
    A RAT-SPN trained by full-batch expectation maximization until the training
    log-likelihood converges: on its rustworkx form in the host setting, tensorized on
    mini-batches whose statistics accumulate over every epoch in the other settings.
    """

    expectation_maximization: ExpectationMaximization = field(
        default_factory=ExpectationMaximization
    )
    """
    The host expectation maximization, whose regularization the tensorized one shares.
    """

    batches_per_update: int | None = None
    """
    The batches after which the tensorized parameters are updated, once per epoch if
    ``None``.
    """

    step_size: float = 1.0
    """
    The share of the way to the maximizing parameters that a tensorized update moves.
    """

    step_size_scaling: StepSizeScaling = StepSizeScaling.UNIFORM
    """
    How the step size of a tensorized update is scaled for every node.
    """

    statistics_momentum: StatisticsMomentum | None = None
    """
    The running average of the statistics that tensorized updates maximize, none if
    ``None``.
    """

    @property
    def name(self) -> LearningMethod:
        return LearningMethod.RANDOM_TENSORIZED_SUM_PRODUCT_NETWORK_EXPECTATION_MAXIMIZATION

    def settings(self) -> list[ComputationSetting]:
        return [ComputationSetting.host()] + ComputationSetting.grid(
            array_libraries=(ArrayLibrary.JAX, ArrayLibrary.TORCH)
        )

    def learner(
        self, *, root: Layer, setting: ComputationSetting
    ) -> CircuitParameterLearning:
        return ExpectationMaximizationPhase(
            batches_per_update=self.batches_per_update,
            step_size=self.step_size,
            step_size_scaling=self.step_size_scaling,
            statistics_momentum=self.statistics_momentum,
            regularization=self.expectation_maximization.regularization,
        ).learner(root=root, setting=setting)

    def learn(
        self,
        *,
        dataset: BenchmarkDataset,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        """
        Like :meth:`RandomTensorizedSumProductNetworkByMiniBatches.learn`, but in the
        host setting on the rustworkx form of the circuit, all rows in one batch.
        """
        if setting.array_library is not ArrayLibrary.NUMPY:
            return super().learn(dataset=dataset, setting=setting, context=context)
        representations = CircuitRepresentations()
        circuit = representations.convert(
            circuit=self.random_circuit(dataset=dataset),
            representation=ProbabilisticCircuit,
        )
        rows = dataset.encoded(frame=dataset.train)
        history = context.convergence.history_until_converged(
            training=ExpectationMaximizationTraining(
                arguments=(rows,),
                mini_batches=MiniBatches(),
                circuit=circuit,
                learnable_units=LearnableUnits.from_units(units=circuit.nodes()),
                expectation_maximization=self.expectation_maximization,
            )
        )
        return LearnedCircuit(
            circuit=setting.placed(
                circuit=representations.convert(
                    circuit=circuit, representation=LayeredProbabilisticCircuit
                )
            ),
            history=history,
        )


@dataclass(kw_only=True)
class RandomTensorizedSumProductNetworkByOnlineExpectationMaximization(
    RandomTensorizedSumProductNetworkByExpectationMaximization
):
    """
    A RAT-SPN trained by online expectation maximization, an update after every batch
    with the step size of the experiments of Einsum Networks :cite:`peharz2020einsum`.
    """

    batches_per_update: int | None = 1
    """
    An update after every batch.
    """

    step_size: float = 0.05
    """
    The step size of the online expectation maximization of Einsum Networks.
    """

    @property
    def name(self) -> LearningMethod:
        """
        The online variant, see
        :attr:`RandomTensorizedSumProductNetworkByExpectationMaximization.name`.
        """
        return LearningMethod.RANDOM_TENSORIZED_SUM_PRODUCT_NETWORK_ONLINE_EXPECTATION_MAXIMIZATION

    def settings(self) -> list[ComputationSetting]:
        """
        The tensorized settings alone, since the host learns all rows in one batch, see
        :meth:`RandomTensorizedSumProductNetworkByExpectationMaximization.settings`.
        """
        return ComputationSetting.grid(
            array_libraries=(ArrayLibrary.JAX, ArrayLibrary.TORCH)
        )


@dataclass(kw_only=True)
class RandomTensorizedSumProductNetworkByAnemone(
    RandomTensorizedSumProductNetworkByOnlineExpectationMaximization
):
    """
    A RAT-SPN trained by Anemone :cite:`liu2025rethinking`: an update after every batch
    of 512 rows, every node's step scaled by its flow relative to its top-down
    probability, of statistics averaged with the momentum of the paper's experiments.
    """

    batch_size: int = 512
    """
    The smaller of the two batch sizes the paper's experiments search.
    """

    step_size: float = 0.4
    """
    A step size of the paper's experiments, which the online updates scale per node.
    """

    step_size_scaling: StepSizeScaling = StepSizeScaling.BY_RELATIVE_FLOW
    """
    Every node's step scaled by its flow relative to its top-down probability.
    """

    statistics_momentum: StatisticsMomentum | None = field(
        default_factory=StatisticsMomentum
    )
    """
    The momentum of the paper's experiments.
    """

    @property
    def name(self) -> LearningMethod:
        """
        Anemone, see
        :attr:`RandomTensorizedSumProductNetworkByExpectationMaximization.name`.
        """
        return LearningMethod.RANDOM_TENSORIZED_SUM_PRODUCT_NETWORK_ANEMONE


@dataclass(kw_only=True)
class JointProbabilityTreeBaseline(BenchmarkMethod):
    """
    A joint probability tree :cite:`nyga2023joint`.
    """

    minimum_samples_per_leaf: float = 0.1
    """
    The fraction of the training rows a leaf holds at least.
    """

    @property
    def name(self) -> LearningMethod:
        return LearningMethod.JOINT_PROBABILITY_TREE

    def settings(self) -> list[ComputationSetting]:
        return [ComputationSetting.host()]

    def learn(
        self,
        *,
        dataset: BenchmarkDataset,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        variables = infer_variables_from_dataframe(
            pd.concat([dataset.train, dataset.validation, dataset.test])
        )
        tree = JointProbabilityTree(
            minimum_samples_per_leaf=self.minimum_samples_per_leaf
        ).fit(data=dataset.train, variables=variables)
        return LearnedCircuit(
            circuit=setting.placed(
                circuit=CircuitRepresentations().convert(
                    circuit=tree, representation=LayeredProbabilisticCircuit
                )
            ),
            history=None,
        )


@dataclass(kw_only=True)
class TrainedByExpectationMaximizationPhases(BenchmarkMethod, ABC):
    """
    A method that trains the parameters of the circuit it starts from by phases of
    tensorized expectation maximization.
    """

    phases: list[ExpectationMaximizationPhase] = field(
        default_factory=lambda: [ExpectationMaximizationPhase()]
    )
    """
    The phases of training, in order.
    """

    def learned_by_phases(
        self,
        *,
        host: LayeredProbabilisticCircuit,
        rows: npt.NDArray[np.float64],
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        """
        :param host: The circuit to train, with numpy parameters.
        :param rows: The encoded training rows.
        :param setting: The setting that trains.
        :param context: The limits of the training.
        :return: The circuit placed as the setting says and trained by every phase in
            order, each until the context's convergence stops it.
        """
        circuit = setting.placed(circuit=host)
        histories = []
        for phase in self.phases:
            run = context.train_until_converged(
                learner=phase.learner(root=circuit.root, setting=setting),
                circuit=circuit,
                setting=setting,
                rows=rows,
                most_rows_per_step=min(
                    phase.batch_size or len(rows),
                    context.rows_per_step(
                        circuit=host,
                        setting=setting,
                        rows=rows,
                        learner_builder=phase,
                    ),
                ),
                seed_sequence=self.row_order_seed_sequence,
            )
            circuit.root = run.trained_root
            histories.append(run.history)
        return LearnedCircuit(
            circuit=circuit,
            history=ConvergenceHistory.from_consecutive(histories=histories),
        )


@dataclass(kw_only=True)
class HiddenChowLiuTreeByExpectationMaximization(
    TrainedByExpectationMaximizationPhases
):
    """
    One hidden Chow-Liu tree circuit :cite:`liu2021tractable` trained by mini-batch and
    then full-batch expectation maximization, each phase until the training loss
    converges.
    """

    hidden_states: int = 12
    """
    The number of states of every latent variable.
    """

    mutual_information: MutualInformationEstimator = field(
        default_factory=BinnedMutualInformation
    )
    """
    The estimator of the mutual information the tree is spanned over.
    """

    phases: list[ExpectationMaximizationPhase] = field(
        default_factory=lambda: [
            ExpectationMaximizationPhase.mini_batch(),
            ExpectationMaximizationPhase(),
        ]
    )
    """
    The phases of training, in order.
    """

    @property
    def name(self) -> LearningMethod:
        return LearningMethod.HIDDEN_CHOW_LIU_TREE

    def settings(self) -> list[ComputationSetting]:
        return ComputationSetting.grid(
            array_libraries=(ArrayLibrary.JAX, ArrayLibrary.TORCH)
        )

    def learn(
        self,
        *,
        dataset: BenchmarkDataset,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        return self.learned_by_phases(
            host=self.initial_circuit(dataset=dataset, setting=setting),
            rows=dataset.encoded(frame=dataset.train),
            setting=setting,
            context=context,
        )

    def structure(self, *, dataset: BenchmarkDataset) -> HiddenChowLiuTree:
        """
        :param dataset: The dataset.
        :return: The hidden Chow-Liu tree over the variables of the dataset.
        """
        return HiddenChowLiuTree(
            variables=dataset.variables,
            hidden_states=self.hidden_states,
            mutual_information=self.mutual_information,
            seed_sequence=self.structure_seed_sequence,
        )

    def initial_circuit(
        self, *, dataset: BenchmarkDataset, setting: ComputationSetting
    ) -> LayeredProbabilisticCircuit:
        """
        :param dataset: The dataset, of which only the training rows are read.
        :param setting: The setting the circuit is trained in.
        :return: The circuit the expectation maximization phases start from, with
            random initial numpy parameters.
        """
        return self.structure(dataset=dataset).build_circuit(
            data=dataset.encoded(frame=dataset.train)
        )


@dataclass(kw_only=True)
class RegularizedHiddenChowLiuTree(HiddenChowLiuTreeByExpectationMaximization):
    """
    The hidden Chow-Liu tree of :class:`HiddenChowLiuTreeByExpectationMaximization`,
    every phase trained on softened rows with entropy-regularized weights
    :cite:`liu2021tractable`.
    """

    data_softening: DataSoftening = field(
        default_factory=lambda: DataSoftening(keep_probability=0.999)
    )
    """
    The softening of the training rows in every phase, by default a value of the paper's
    search grid.
    """

    entropy_regularization: EntropyRegularization = field(
        default_factory=lambda: EntropyRegularization(strength=0.01)
    )
    """
    The entropy regularization of every phase, by default a value of the paper's search
    grid.
    """

    def __post_init__(self) -> None:
        """
        Soften the rows and regularize the entropy in every phase.
        """
        self.phases = [
            dataclasses.replace(
                phase,
                data_softening=self.data_softening,
                entropy_regularization=self.entropy_regularization,
            )
            for phase in self.phases
        ]

    @property
    def name(self) -> LearningMethod:
        """
        :attr:`HiddenChowLiuTreeByExpectationMaximization.name` of the regularized
        method.
        """
        return LearningMethod.REGULARIZED_HIDDEN_CHOW_LIU_TREE


@dataclass(kw_only=True)
class LatentVariableDistillationByExpectationMaximization(
    HiddenChowLiuTreeByExpectationMaximization
):
    """
    One hidden Chow-Liu tree circuit whose initial parameters are distilled from a
    masked autoencoder :cite:`liu2023scaling`, then fine-tuned like
    :class:`HiddenChowLiuTreeByExpectationMaximization`.
    """

    autoencoder: MaskedAutoencoderTraining = field(
        default_factory=MaskedAutoencoderTraining
    )
    """
    The autoencoder the latent states are distilled from, and its training.
    """

    @property
    def name(self) -> LearningMethod:
        """
        :return: The name of latent variable distillation, see
            :meth:`HiddenChowLiuTreeByExpectationMaximization.name`.
        """
        return LearningMethod.LATENT_VARIABLE_DISTILLATION

    def distillation(
        self, *, dataset: BenchmarkDataset, setting: ComputationSetting
    ) -> LatentVariableDistillation:
        """
        :param dataset: The dataset.
        :param setting: The setting the circuit is fine-tuned in.
        :return: The distillation into the hidden Chow-Liu tree of the dataset, on the
            device of the setting.
        """
        return LatentVariableDistillation(
            structure=self.structure(dataset=dataset),
            autoencoder=self.autoencoder,
            device=setting.device,
        )

    def initial_circuit(
        self, *, dataset: BenchmarkDataset, setting: ComputationSetting
    ) -> LayeredProbabilisticCircuit:
        """
        :return: The circuit with initial numpy parameters counted from the distilled
            latent states, see :meth:`HiddenChowLiuTreeByExpectationMaximization.initial_circuit`.
        """
        return self.distillation(dataset=dataset, setting=setting).build_circuit(
            data=dataset.encoded(frame=dataset.train)
        )


@dataclass(kw_only=True, order=True, frozen=True)
class ValidationScore:
    """
    How well a candidate circuit fits the validation rows; a larger score fits better.

    A circuit that gives more rows a positive likelihood scores higher, whatever their
    log-likelihoods; among circuits with as many such rows, the higher mean scores
    higher.
    """

    possible_rows: int
    """
    The number of rows with a positive likelihood.
    """

    mean_log_likelihood_of_possible_rows: float
    """
    The mean log-likelihood of the rows with a positive likelihood, ``-inf`` if none.
    """

    @classmethod
    def from_log_likelihoods(cls, *, log_likelihoods: npt.NDArray[np.float64]) -> Self:
        """
        :param log_likelihoods: The log-likelihood of every validation row.
        :return: The score of those log-likelihoods.
        """
        possible = log_likelihoods[np.isfinite(log_likelihoods)]
        return cls(
            possible_rows=len(possible),
            mean_log_likelihood_of_possible_rows=(
                float(possible.mean()) if len(possible) else -np.inf
            ),
        )


@dataclass(kw_only=True)
class SumProductNetworkByValidation(BenchmarkMethod, ABC):
    """
    A sum product network learned top down by every learner of a grid, of which the
    circuit with the best :class:`ValidationScore` is kept.
    """

    def settings(self) -> list[ComputationSetting]:
        return [ComputationSetting.host()]

    @abstractmethod
    def candidates(
        self, *, dataset: BenchmarkDataset
    ) -> list[SumProductNetworkLearning]:
        """
        :param dataset: The dataset.
        :return: One learner per point of the grid.
        """
        raise NotImplementedError

    def learn(
        self,
        *,
        dataset: BenchmarkDataset,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        rows = dataset.encoded(frame=dataset.train)
        validation_rows = dataset.encoded(frame=dataset.validation)
        circuits = (
            learner.build_circuit(data=rows)
            for learner in self.candidates(dataset=dataset)
        )
        best = max(
            circuits,
            key=lambda circuit: ValidationScore.from_log_likelihoods(
                log_likelihoods=context.log_likelihood_evaluation(
                    circuit=circuit, setting=setting, rows=validation_rows
                ).compute_log_likelihoods(rows=validation_rows)
            ),
        )
        return LearnedCircuit(circuit=setting.placed(circuit=best), history=None)


@dataclass(kw_only=True)
class LearnSumProductNetworkByValidation(SumProductNetworkByValidation):
    """
    The sum product network learning of :cite:`gens2013learning` with the cluster
    penalty and the significance level of the G-test chosen from a grid.
    """

    cluster_penalties: tuple[float, ...] = (0.2, 0.4)
    """
    The penalties per cluster and free parameter the grid search tries.
    """

    significance_levels: tuple[float, ...] = (0.0015,)
    """
    The p-values of the G-test the grid search tries.
    """

    row_sample: RowSample = field(default_factory=lambda: RowSample(most_rows=10000))
    """
    The rows a clustering visits.
    """

    @property
    def name(self) -> LearningMethod:
        return LearningMethod.LEARN_SUM_PRODUCT_NETWORK

    def candidates(self, *, dataset: BenchmarkDataset) -> list[LearnSumProductNetwork]:
        learners = a(LearnSumProductNetwork)(
            variables=dataset.variables,
            dependence_test=a(GTest)(
                significance_level=variable_from(self.significance_levels)
            ),
            clustering=a(HardIncrementalExpectationMaximization)(
                cluster_penalty=variable_from(self.cluster_penalties),
                row_sample=self.row_sample,
            ),
            seed_sequence=self.structure_seed_sequence,
        )
        return list(learners.evaluate(backend=EntityQueryLanguageGenerativeBackend()))


@dataclass(kw_only=True)
class SoftLearnSumProductNetworkByValidation(SumProductNetworkByValidation):
    """
    SoftLearn of :cite:`ghandi2024soft` with the soft clustering and the significance
    level of the chi-square test chosen from a grid.
    """

    clusterings: tuple[SoftRowClustering, ...] = field(
        default_factory=lambda: (WeightedExpectationMaximization(), WeightedKMeans())
    )
    """
    The soft clusterings of rows the grid search tries.
    """

    significance_levels: tuple[float, ...] = (0.001,)
    """
    The p-values of the chi-square test the grid search tries.
    """

    pseudocount: float = 0.1
    """
    The count added to every state of a discrete leaf.
    """

    @property
    def name(self) -> LearningMethod:
        return LearningMethod.SOFT_LEARN_SUM_PRODUCT_NETWORK

    def candidates(
        self, *, dataset: BenchmarkDataset
    ) -> list[SoftLearnSumProductNetwork]:
        learners = a(SoftLearnSumProductNetwork)(
            variables=dataset.variables,
            dependence_test=a(PearsonChiSquareTest)(
                significance_level=variable_from(self.significance_levels)
            ),
            clustering=variable_from(self.clusterings),
            discrete_leaf_fitting=DiscreteLeafFitting(pseudocount=self.pseudocount),
            seed_sequence=self.structure_seed_sequence,
        )
        return list(learners.evaluate(backend=EntityQueryLanguageGenerativeBackend()))


@dataclass(kw_only=True)
class MixedSumProductNetworkByValidation(SumProductNetworkByValidation):
    """
    The mixed sum product network learning of :cite:`molina2018mixed` with the threshold
    of the randomized dependence coefficient chosen from a grid.
    """

    dependence_thresholds: tuple[float, ...] = (0.1, 0.3)
    """
    The coefficients above which two variables count as dependent that the grid search
    tries.
    """

    minimum_rows: int = 200
    """
    The fewest rows whose variables are split by dependence rather than fully
    factorized.
    """

    row_sample: RowSample = field(default_factory=lambda: RowSample(most_rows=10000))
    """
    The rows the coefficient and the clustering are computed on.
    """

    @property
    def name(self) -> LearningMethod:
        return LearningMethod.MIXED_SUM_PRODUCT_NETWORK

    def candidates(self, *, dataset: BenchmarkDataset) -> list[MixedSumProductNetwork]:
        learners = a(MixedSumProductNetwork)(
            variables=dataset.variables,
            dependence_test=a(RandomizedDependenceTest)(
                threshold=variable_from(self.dependence_thresholds),
                row_sample=self.row_sample,
            ),
            clustering=RandomFeatureKMeans(row_sample=self.row_sample),
            minimum_rows=self.minimum_rows,
            seed_sequence=self.structure_seed_sequence,
        )
        return list(learners.evaluate(backend=EntityQueryLanguageGenerativeBackend()))


# %% pruning and growing


@dataclass(kw_only=True)
class BenchmarkRelearning(CircuitRelearning):
    """
    Relearns a pruned and grown circuit by the expectation maximization phases of a
    hidden Chow-Liu tree method, within the limits of the training context.
    """

    method: HiddenChowLiuTreeByExpectationMaximization
    """
    The method whose phases relearn the parameters.
    """

    rows: npt.NDArray[np.float64]
    """
    The encoded training rows.
    """

    validation_rows: npt.NDArray[np.float64]
    """
    The encoded validation rows.
    """

    setting: ComputationSetting
    """
    The setting that trains.
    """

    context: TrainingContext
    """
    The limits of the training.
    """

    histories: list[ConvergenceHistory] = field(default_factory=list)
    """
    The history of every relearning so far, in order.
    """

    def relearned_circuit(
        self, *, circuit: LayeredProbabilisticCircuit
    ) -> LayeredProbabilisticCircuit:
        learned = self.method.learned_by_phases(
            host=circuit, rows=self.rows, setting=self.setting, context=self.context
        )
        self.histories.append(learned.history)
        return learned.circuit

    def expected_edge_counts(
        self, *, circuit: LayeredProbabilisticCircuit
    ) -> ExpectedEdgeCounts:
        full_batch = ExpectationMaximizationPhase()
        return ExpectedEdgeCounts.from_rows(
            learning=full_batch.learner(root=circuit.root, setting=self.setting),
            data=self.setting.asarray(rows=self.rows),
            mini_batches=MiniBatches(
                batch_size=self.context.rows_per_step(
                    circuit=circuit.to_namespace(namespace=np),
                    setting=self.setting,
                    rows=self.rows,
                    learner_builder=full_batch,
                ),
                seed_sequence=self.method.row_order_seed_sequence,
            ),
        )

    def validation_log_likelihood(
        self, *, circuit: LayeredProbabilisticCircuit
    ) -> float:
        return float(
            self.context.log_likelihood_evaluation(
                circuit=circuit, setting=self.setting, rows=self.validation_rows
            )
            .compute_log_likelihoods(rows=self.validation_rows)
            .mean()
        )


@dataclass(kw_only=True)
class PruningAndGrowingFromHiddenChowLiuTree(
    HiddenChowLiuTreeByExpectationMaximization
):
    """
    Sparse circuits by pruning and growing :cite:`dang2022sparse`, starting from a
    hidden Chow-Liu tree trained like
    :class:`HiddenChowLiuTreeByExpectationMaximization` and relearned by the same phases
    after every iteration.
    """

    pruning_and_growing: PruningAndGrowing = field(default_factory=PruningAndGrowing)
    """
    The iterations of pruning, growing and relearning.

    Learning replaces its seed sequence by :attr:`growing_seed_sequence`.
    """

    @property
    def growing_seed_sequence(self) -> ComparableSeedSequence:
        """
        :return: The child of :attr:`seed_sequence` that the noise of the growing is
            drawn from, independent of :attr:`structure_seed_sequence` and
            :attr:`row_order_seed_sequence`.
        """
        [_, _, growing_seed_sequence] = self.seed_sequence.children(number=3)
        return growing_seed_sequence

    @property
    def name(self) -> LearningMethod:
        """
        :return: The name of pruning and growing, see
            :meth:`HiddenChowLiuTreeByExpectationMaximization.name`.
        """
        return LearningMethod.PRUNING_AND_GROWING

    def learn(
        self,
        *,
        dataset: BenchmarkDataset,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        """
        Prune and grow the trained hidden Chow-Liu tree, see
        :meth:`HiddenChowLiuTreeByExpectationMaximization.learn`; the history holds the
        training of the tree and every relearning, in order.
        """
        relearning = BenchmarkRelearning(
            method=self,
            rows=dataset.encoded(frame=dataset.train),
            validation_rows=dataset.encoded(frame=dataset.validation),
            setting=setting,
            context=context,
        )
        trained = relearning.relearned_circuit(
            circuit=self.initial_circuit(dataset=dataset, setting=setting)
        )
        run = dataclasses.replace(
            self.pruning_and_growing, seed_sequence=self.growing_seed_sequence
        ).fit(circuit=trained, relearning=relearning)
        return LearnedCircuit(
            circuit=run.circuit,
            history=ConvergenceHistory.from_consecutive(histories=relearning.histories),
        )


# %% greedy structure searches

GreedyStructureSearchType = TypeVar(
    "GreedyStructureSearchType", bound=GreedyStructureSearch
)


@dataclass(kw_only=True)
class GreedyStructureSearchByValidation(
    Generic[GreedyStructureSearchType], SubClassSafeGeneric, BenchmarkMethod, ABC
):
    """
    One deterministic circuit learned by a greedy structure search, the circuit after
    the operation with the best validation log-likelihood.
    """

    search: GreedyStructureSearchType
    """
    The search, whose time limit the training context sets.
    """

    def settings(self) -> list[ComputationSetting]:
        return [ComputationSetting.host()]

    def learn(
        self,
        *,
        dataset: BenchmarkDataset,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        run = dataclasses.replace(
            self.search, maximum_duration=context.convergence.maximum_duration
        ).learn(
            variables=dataset.variables,
            data=dataset.encoded(frame=dataset.train),
            validation_data=dataset.encoded(frame=dataset.validation),
        )
        return LearnedCircuit(circuit=setting.placed(circuit=run.circuit), history=None)


@dataclass(kw_only=True)
class StrudelByValidation(GreedyStructureSearchByValidation[Strudel]):
    """
    One deterministic circuit learned by Strudel :cite:`dang2020strudel`, the circuit
    after the split with the best validation log-likelihood.
    """

    search: Strudel = field(default_factory=Strudel)
    """
    The search, whose time limit the training context sets.
    """

    @property
    def name(self) -> LearningMethod:
        return LearningMethod.STRUDEL


@dataclass(kw_only=True)
class LearnProbabilisticSententialDecisionDiagramByValidation(
    GreedyStructureSearchByValidation[LearnProbabilisticSententialDecisionDiagram]
):
    """
    One probabilistic sentential decision diagram learned by LearnPSDD
    :cite:`liang2017learning`, the circuit after the operation with the best validation
    log-likelihood.
    """

    search: LearnProbabilisticSententialDecisionDiagram = field(
        default_factory=LearnProbabilisticSententialDecisionDiagram
    )
    """
    The search, whose time limit the training context sets.
    """

    @property
    def name(self) -> LearningMethod:
        return LearningMethod.LEARN_PROBABILISTIC_SENTENTIAL_DECISION_DIAGRAM


# %% cutset networks


@dataclass(kw_only=True)
class CutsetNetworkByStoppedSplitting(BenchmarkMethod):
    """
    One cutset network :cite:`rahman2014cutset` whose OR tree stops splitting at the
    thresholds of its learning.
    """

    learning: CutsetNetworkLearning = field(default_factory=CutsetNetworkLearning)
    """
    The learning of the network.
    """

    @property
    def name(self) -> LearningMethod:
        return LearningMethod.CUTSET_NETWORK

    def settings(self) -> list[ComputationSetting]:
        return [ComputationSetting.host()]

    def learn(
        self,
        *,
        dataset: BenchmarkDataset,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        network = self.learning.learn(
            variables=dataset.variables, data=dataset.encoded(frame=dataset.train)
        )
        return LearnedCircuit(
            circuit=setting.placed(circuit=network.to_circuit()), history=None
        )


@dataclass(kw_only=True)
class CutsetNetworkByReducedErrorPruning(BenchmarkMethod):
    """
    One cutset network :cite:`rahman2014cutset` grown until at most five rows reach a
    leaf, then pruned bottom up on the validation rows.
    """

    learning: CutsetNetworkLearning = field(
        default_factory=lambda: CutsetNetworkLearning(
            minimum_rows_to_split=6.0, minimum_mean_entropy=0.0
        )
    )
    """
    The learning of the fully grown network.
    """

    @property
    def name(self) -> LearningMethod:
        return LearningMethod.PRUNED_CUTSET_NETWORK

    def settings(self) -> list[ComputationSetting]:
        return [ComputationSetting.host()]

    def learn(
        self,
        *,
        dataset: BenchmarkDataset,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        rows = dataset.encoded(frame=dataset.train)
        pruned = ReducedErrorPruning(leaf_fitting=self.learning.leaf_fitting).prune(
            network=self.learning.learn(variables=dataset.variables, data=rows),
            data=rows,
            validation_data=dataset.encoded(frame=dataset.validation),
        )
        return LearnedCircuit(
            circuit=setting.placed(circuit=pruned.to_circuit()), history=None
        )


@dataclass(kw_only=True)
class MixtureOfCutsetNetworksByExpectationMaximization(
    TrainedByExpectationMaximizationPhases
):
    """
    A mixture of cutset networks :cite:`rahman2014cutset` whose structures are learned
    once and whose parameters are then trained by expectation maximization, with the
    number of components of the best :class:`ValidationScore` among those tried; once
    the training time is spent, no further number of components is tried.
    """

    numbers_of_components: tuple[int, ...] = (5, 10, 20, 40)
    """
    The numbers of components tried, which share the training time.
    """

    learning: CutsetNetworkLearning = field(default_factory=CutsetNetworkLearning)
    """
    The learning of the structure of every component.
    """

    most_epochs: int = 100
    """
    The most epochs of expectation maximization per number of components.
    """

    phases: list[ExpectationMaximizationPhase] = field(
        default_factory=lambda: [
            ExpectationMaximizationPhase(
                regularization=MaximizationRegularization(smoothing=1.0)
            )
        ]
    )
    """
    The phases of training, in order: full-batch expectation maximization with every
    weight smoothed by a count of one.
    """

    @property
    def name(self) -> LearningMethod:
        return LearningMethod.MIXTURE_OF_CUTSET_NETWORKS

    def settings(self) -> list[ComputationSetting]:
        return ComputationSetting.grid(
            array_libraries=(ArrayLibrary.JAX, ArrayLibrary.TORCH)
        )

    def learn(
        self,
        *,
        dataset: BenchmarkDataset,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        rows = dataset.encoded(frame=dataset.train)
        validation_rows = dataset.encoded(frame=dataset.validation)
        training_times = ComponentTrainingTimes(
            context=dataclasses.replace(
                context,
                convergence=dataclasses.replace(
                    context.convergence,
                    maximum_epochs=min(
                        context.convergence.maximum_epochs, self.most_epochs
                    ),
                ),
            ),
            number_of_components=len(self.numbers_of_components),
        )
        best: LearnedCircuit | None = None
        best_score: ValidationScore | None = None
        for number_of_components, seed_sequence in zip(
            self.numbers_of_components,
            self.structure_seed_sequence.children(
                number=len(self.numbers_of_components)
            ),
        ):
            mixture = self.initial_circuit(
                dataset=dataset,
                number_of_components=number_of_components,
                seed_sequence=seed_sequence,
            )
            candidate_context = training_times.next_context()
            if best is not None and candidate_context.is_out_of_time():
                break
            learned = self.learned_by_phases(
                host=mixture, rows=rows, setting=setting, context=candidate_context
            )
            score = ValidationScore.from_log_likelihoods(
                log_likelihoods=candidate_context.log_likelihood_evaluation(
                    circuit=learned.circuit, setting=setting, rows=validation_rows
                ).compute_log_likelihoods(rows=validation_rows)
            )
            if best_score is None or score > best_score:
                best, best_score = learned, score
        return best

    def initial_circuit(
        self,
        *,
        dataset: BenchmarkDataset,
        number_of_components: int,
        seed_sequence: ComparableSeedSequence,
    ) -> LayeredProbabilisticCircuit:
        """
        :param dataset: The dataset, of which only the training rows are read.
        :param number_of_components: The number of components.
        :param seed_sequence: The seed sequence of the random responsibilities.
        :return: The mixture the expectation maximization starts from, with numpy
            parameters.
        """
        return MixtureOfCutsetNetworks(
            number_of_components=number_of_components,
            learning=self.learning,
            seed_sequence=seed_sequence,
        ).build_circuit(
            variables=dataset.variables, data=dataset.encoded(frame=dataset.train)
        )


# %% ensembles


@dataclass(kw_only=True)
class EnsembleOfLearnedCircuits(BenchmarkMethod, ABC):
    """
    A sum unit over circuits that another method learned, each from a child of the
    ensemble's seed sequence and from training rows the ensemble selects.
    """

    method: BenchmarkMethod
    """
    The method that learns every component.
    """

    number_of_components: int = 10
    """
    The number of circuits learned.
    """

    @property
    @abstractmethod
    def kind(self) -> EnsembleKind:
        """
        :return: How the components are learned and weighted.
        """

    def __post_init__(self) -> None:
        """
        :raises UnnamedEnsembleError: If the benchmark has no name for the ensemble.
        """
        if self.name_text not in set(LearningMethod):
            raise UnnamedEnsembleError(method=self.method, ensemble_name=self.name_text)

    @property
    def name_text(self) -> str:
        """
        :return: The text of the ensemble's name: its method's name and its kind.
        """
        return f"{self.method.name}, {self.kind}"

    @property
    def name(self) -> LearningMethod:
        return LearningMethod(self.name_text)

    def settings(self) -> list[ComputationSetting]:
        return self.method.settings()

    def supports(self, *, dataset: BenchmarkDataset) -> bool:
        """
        Unlike :meth:`BenchmarkMethod.supports`, an ensemble supports exactly the
        datasets its :attr:`method` does.
        """
        return self.method.supports(dataset=dataset)

    def component_seed_sequences(self) -> list[ComponentSeedSequences]:
        """
        :return: The seed sequences of every component, in the order they are learned.
        """
        return [
            ComponentSeedSequences(
                method_seed_sequence=method_seed_sequence,
                row_selection_seed_sequence=row_selection_seed_sequence,
            )
            for method_seed_sequence, row_selection_seed_sequence in zip(
                self.structure_seed_sequence.children(number=self.number_of_components),
                self.row_order_seed_sequence.children(number=self.number_of_components),
            )
        ]

    def learn_component(
        self,
        *,
        dataset: BenchmarkDataset,
        training_rows: npt.NDArray[np.int64],
        seed_sequence: ComparableSeedSequence,
        setting: ComputationSetting,
        training_times: ComponentTrainingTimes,
    ) -> LayeredProbabilisticCircuit:
        """
        :param dataset: The dataset.
        :param training_rows: The positions of the training rows the component learns
            from, repeated as often as it sees them.
        :param seed_sequence: The seed sequence of the component's method.
        :param setting: The setting the component is learned in.
        :param training_times: The training time of the ensemble, which the component
            takes its share of.
        :return: The component, with numpy parameters.
        """
        learned = dataclasses.replace(self.method, seed_sequence=seed_sequence).learn(
            dataset=dataset.select_training_rows(positions=training_rows),
            setting=setting,
            context=training_times.next_context(),
        )
        return learned.circuit.to_namespace(namespace=np)

    @staticmethod
    def placed_mixture(
        *,
        components: list[LayeredProbabilisticCircuit],
        log_weights: npt.NDArray[np.float64],
        setting: ComputationSetting,
    ) -> LearnedCircuit:
        """
        :param components: The components, with numpy parameters.
        :param log_weights: The logarithm of the weight of every component.
        :param setting: The setting the ensemble was learned in.
        :return: The sum unit over the components of a positive weight, placed as the
            setting says.
        """
        kept = np.isfinite(log_weights)
        mixture = LayeredProbabilisticCircuit.mixture_of(
            components=[
                component for component, is_kept in zip(components, kept) if is_kept
            ],
            log_weights=log_weights[kept],
        )
        return LearnedCircuit(circuit=setting.placed(circuit=mixture), history=None)


@dataclass(kw_only=True, frozen=True)
class ComponentSeedSequences:
    """
    The seed sequences one component of an ensemble draws from.
    """

    method_seed_sequence: ComparableSeedSequence
    """
    The seed sequence of the method that learns the component.
    """

    row_selection_seed_sequence: ComparableSeedSequence
    """
    The seed sequence of the training rows the component learns from.
    """


@dataclass(kw_only=True)
class ComponentTrainingTimes:
    """
    The training time of an ensemble, shared by its components in the order they are
    learned, so that together they train no longer than one method would.
    """

    context: TrainingContext
    """
    The limits of the ensemble's training.
    """

    number_of_components: int
    """
    The number of components that share the training time.
    """

    started: float = field(default_factory=time.monotonic)
    """
    When the ensemble started training, in seconds of :func:`time.monotonic`.
    """

    learned_components: int = 0
    """
    The number of components that were given their share.
    """

    def next_context(self) -> TrainingContext:
        """
        :return: The limits of the next component: the training time left, shared
            equally by the components still to learn, or none if the ensemble has none.
        """
        maximum_duration = self.context.convergence.maximum_duration
        components_left = self.number_of_components - self.learned_components
        self.learned_components += 1
        if maximum_duration is None:
            return self.context
        time_left = maximum_duration - timedelta(
            seconds=time.monotonic() - self.started
        )
        return dataclasses.replace(
            self.context,
            convergence=dataclasses.replace(
                self.context.convergence,
                maximum_duration=max(time_left, timedelta()) / components_left,
            ),
        )


@dataclass(kw_only=True)
class BaggedEnsemble(EnsembleOfLearnedCircuits):
    """
    Bagging :cite:`breiman1996bagging` of learned circuits, as
    :cite:`rahman2016learning` bag cutset networks: every component is learned from a
    bootstrap sample of the training rows, and all are weighted equally.
    """

    @property
    def kind(self) -> EnsembleKind:
        return EnsembleKind.BAGGING

    def learn(
        self,
        *,
        dataset: BenchmarkDataset,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        number_of_rows = len(dataset.train)
        training_times = ComponentTrainingTimes(
            context=context, number_of_components=self.number_of_components
        )
        components = [
            self.learn_component(
                dataset=dataset,
                training_rows=seed_sequences.row_selection_seed_sequence.random_number_generator().integers(
                    number_of_rows, size=number_of_rows
                ),
                seed_sequence=seed_sequences.method_seed_sequence,
                setting=setting,
                training_times=training_times,
            )
            for seed_sequences in self.component_seed_sequences()
        ]
        return self.placed_mixture(
            components=components,
            log_weights=np.full(len(components), -np.log(len(components))),
            setting=setting,
        )


@dataclass(kw_only=True)
class BoostedEnsemble(EnsembleOfLearnedCircuits):
    """
    Density boosting :cite:`rosset2002boosting`, as :cite:`rahman2016learning` boost
    cutset networks: every component after the first is learned from the training rows
    weighted by the inverse likelihood of the ensemble so far, and mixed in with the
    weight that maximizes the training log-likelihood.
    """

    row_weight_ratio_limit: float = 100.0
    """
    The most a training row may weigh relative to the least weighted one, so that no
    component is learned from a few repeated rows.
    """

    line_search_iterations: int = 50
    """
    The number of bisections of the interval of the weight a component is mixed in with.
    """

    @property
    def kind(self) -> EnsembleKind:
        return EnsembleKind.BOOSTING

    def learn(
        self,
        *,
        dataset: BenchmarkDataset,
        setting: ComputationSetting,
        context: TrainingContext,
    ) -> LearnedCircuit:
        rows = dataset.encoded(frame=dataset.train)
        training_times = ComponentTrainingTimes(
            context=context, number_of_components=self.number_of_components
        )
        [first, *rest] = self.component_seed_sequences()
        components = [
            self.learn_component(
                dataset=dataset,
                training_rows=np.arange(len(rows)),
                seed_sequence=first.method_seed_sequence,
                setting=setting,
                training_times=training_times,
            )
        ]
        log_weights = np.zeros(1)
        ensemble_log_likelihoods = context.log_likelihood_evaluation(
            circuit=components[0], setting=setting, rows=rows
        ).compute_log_likelihoods(rows=rows)
        for seed_sequences in rest:
            component = self.learn_component(
                dataset=dataset,
                training_rows=seed_sequences.row_selection_seed_sequence.random_number_generator().choice(
                    len(rows),
                    size=len(rows),
                    p=self.row_weights(log_likelihoods=ensemble_log_likelihoods),
                ),
                seed_sequence=seed_sequences.method_seed_sequence,
                setting=setting,
                training_times=training_times,
            )
            component_log_likelihoods = context.log_likelihood_evaluation(
                circuit=component, setting=setting, rows=rows
            ).compute_log_likelihoods(rows=rows)
            weight = self.component_weight(
                ensemble_log_likelihoods=ensemble_log_likelihoods,
                component_log_likelihoods=component_log_likelihoods,
            )
            with np.errstate(divide="ignore"):
                kept_share, new_share = np.log1p(-weight), np.log(weight)
            components.append(component)
            log_weights = np.append(log_weights + kept_share, new_share)
            ensemble_log_likelihoods = np.logaddexp(
                ensemble_log_likelihoods + kept_share,
                component_log_likelihoods + new_share,
            )
        return self.placed_mixture(
            components=components, log_weights=log_weights, setting=setting
        )

    def row_weights(
        self, *, log_likelihoods: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        :param log_likelihoods: The log-likelihood of every training row under the
            ensemble so far.
        :return: The probability of every row to be drawn, proportional to its inverse
            likelihood but at most :attr:`row_weight_ratio_limit` times that of the most
            likely row.
        """
        inverse = np.minimum(
            -log_likelihoods,
            np.min(-log_likelihoods) + np.log(self.row_weight_ratio_limit),
        )
        weights = np.exp(inverse - inverse.max())
        return weights / weights.sum()

    def component_weight(
        self,
        *,
        ensemble_log_likelihoods: npt.NDArray[np.float64],
        component_log_likelihoods: npt.NDArray[np.float64],
    ) -> float:
        """
        :param ensemble_log_likelihoods: The log-likelihood of every training row under
            the ensemble so far.
        :param component_log_likelihoods: The log-likelihood of every training row under
            the new component.
        :return: The weight α in [0, 1] that maximizes the training log-likelihood of
            ``(1 - α) * ensemble + α * component``.
        """
        largest = np.maximum(ensemble_log_likelihoods, component_log_likelihoods)
        possible = np.isfinite(largest)
        ensemble = np.exp(ensemble_log_likelihoods[possible] - largest[possible])
        component = np.exp(component_log_likelihoods[possible] - largest[possible])
        difference = component - ensemble

        def slope(weight: float) -> float:
            """
            :param weight: A weight of the component.
            :return: The derivative of the training log-likelihood at that weight.
            """
            with np.errstate(divide="ignore"):
                return float(np.sum(difference / (ensemble + weight * difference)))

        if slope(0.0) <= 0:
            return 0.0
        if slope(1.0) >= 0:
            return 1.0
        lower, upper = 0.0, 1.0
        for _ in range(self.line_search_iterations):
            middle = (lower + upper) / 2
            if slope(middle) > 0:
                lower = middle
            else:
                upper = middle
        return (lower + upper) / 2


# %% all methods


@dataclass(kw_only=True)
class BenchmarkMethods:
    """
    Every method of the benchmark in its default configuration.
    """

    methods: list[BenchmarkMethod] = field(
        default_factory=lambda: [
            RandomTensorizedSumProductNetworkByGradientDescent(),
            RandomTensorizedSumProductNetworkByExpectationMaximization(),
            RandomTensorizedSumProductNetworkByOnlineExpectationMaximization(),
            RandomTensorizedSumProductNetworkByAnemone(),
            JointProbabilityTreeBaseline(),
            HiddenChowLiuTreeByExpectationMaximization(),
            LatentVariableDistillationByExpectationMaximization(),
            LearnSumProductNetworkByValidation(),
            SoftLearnSumProductNetworkByValidation(),
            MixedSumProductNetworkByValidation(),
            PruningAndGrowingFromHiddenChowLiuTree(),
            RegularizedHiddenChowLiuTree(),
            RandomTensorizedSumProductNetworkByProbabilisticDropout(),
            StrudelByValidation(),
            LearnProbabilisticSententialDecisionDiagramByValidation(),
            CutsetNetworkByStoppedSplitting(),
            CutsetNetworkByReducedErrorPruning(),
            MixtureOfCutsetNetworksByExpectationMaximization(),
            *[
                ensemble_type(method=method)
                for method in (
                    JointProbabilityTreeBaseline(),
                    HiddenChowLiuTreeByExpectationMaximization(),
                    LearnSumProductNetworkByValidation(),
                    StrudelByValidation(),
                    CutsetNetworkByStoppedSplitting(),
                )
                for ensemble_type in (BaggedEnsemble, BoostedEnsemble)
            ],
        ]
    )
    """
    The methods.
    """

    def find(self, *, name: LearningMethod) -> BenchmarkMethod:
        """
        :param name: The name of a method.
        :return: The method of that name.
        """
        return next(method for method in self.methods if method.name is name)
