"""
Tests for training a layered circuit on mini-batches until its loss converges: when the
convergence criterion stops, how the rows are split into mini-batches, and that both
trainers raise the log-likelihood of their data that way.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from enum import IntEnum
from datetime import timedelta
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence
import numpy.typing as npt
import optax
import pytest
from array_api_compat import array_namespace
from krrood.random_events.set import Set
from krrood.random_events.variable import Continuous, Integer, Symbolic
from sortedcontainers import SortedSet
from krrood.adapters.json_serializer import from_json

from krrood.probabilistic_models.learning.parameters.gradient_descent.exceptions import (
    UnscheduledOptimizerError,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.gradient_descent import (
    AverageNegativeLogLikelihood,
)
from krrood.probabilistic_models.learning.structure.region_graph.region_graph import (
    RegionGraph,
)
from krrood.probabilistic_models.learning.parameters.jax_circuit_parameter_learning import (
    CompiledStep,
    CompilerOption,
    CompilerVariable,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.jax_gradient_descent import (
    JaxGradientDescent,
)
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
    ConvergenceHistory,
    LearningRatePlateau,
    MiniBatches,
    MiniBatchTraining,
    PlateauScheduledTraining,
)
from krrood.probabilistic_models.distributions.binomial import BinomialDistribution
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.binomial_layer import (
    BinomialLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.discrete_layer import (
    SymbolicLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.gaussian_layer import (
    GaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table import (
    SparseProbabilityTable,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)

from .test_circuit_parameters_and_training import (
    minimum_improvement,
    parameters_shifted,
)
from .split_batch_training_result import SplitBatchTrainingResult
# %% convergence criterion


@dataclass(kw_only=True)
class ScriptedLossTraining(MiniBatchTraining):
    """
    Training whose every step reports the next loss of a fixed script, one batch per
    epoch.
    """

    losses: list[float | np.ndarray]
    """
    The loss each step reports, in order, a float or a scalar array.
    """

    def step_on_batch(self, *, batch: tuple[np.ndarray, ...]) -> float | np.ndarray:
        return self.losses.pop(0)


def scripted_training(losses: list[float]) -> ScriptedLossTraining:
    """
    :param losses: The loss of every epoch, in order.
    :return: A training whose epochs report these losses.
    """
    return ScriptedLossTraining(
        arguments=(np.zeros(1),),
        mini_batches=MiniBatches(),
        losses=losses,
    )


@pytest.fixture
def convergence() -> Convergence:
    """
    A criterion that stops after two epochs that improve by less than 0.1, at most ten
    epochs.
    """
    return Convergence(tolerance=0.1, patience=2, maximum_epochs=10)


def test_small_improvements_for_the_patience_converge(convergence):
    """
    Losses whose last improvements are all below the tolerance, as many as the patience,
    have converged.
    """
    assert convergence.has_converged(epoch_losses=[5.0, 2.0, 1.95, 1.9])


def test_one_large_improvement_within_the_patience_has_not_converged(convergence):
    """
    A single improvement of at least the tolerance among the last ones keeps training.
    """
    assert not convergence.has_converged(epoch_losses=[5.0, 2.0, 1.5, 1.45])


def test_fewer_epochs_than_the_patience_have_not_converged(convergence):
    """
    Training never stops before it has seen as many improvements as the patience.
    """
    assert not convergence.has_converged(epoch_losses=[1.0, 1.0])


def test_a_loss_that_stops_improving_ends_training_once_converged(convergence):
    """
    A constant loss converges after the first epoch plus the patience.
    """
    history = convergence.history_until_converged(
        training=scripted_training([1.0] * convergence.maximum_epochs)
    )

    assert history.converged
    assert history.epochs == convergence.patience + 1


def test_a_loss_that_keeps_improving_ends_training_at_the_epoch_limit(convergence):
    """
    A loss that improves by more than the tolerance every epoch stops at the epoch limit
    without converging.
    """
    history = convergence.history_until_converged(
        training=scripted_training([float(loss) for loss in range(100, 0, -1)])
    )

    assert not history.converged
    assert history.epochs == convergence.maximum_epochs


def test_an_elapsed_time_limit_starts_no_further_epoch(convergence):
    """
    Once the time limit has passed, no epoch starts and training ends without having
    converged.
    """
    convergence.maximum_duration = timedelta()
    history = convergence.history_until_converged(
        training=scripted_training([1.0] * convergence.maximum_epochs)
    )

    assert not history.converged
    assert history.epochs == 0


def test_every_epoch_records_its_duration(convergence):
    """
    Training records one duration per epoch, which together take no longer than the
    whole training.
    """
    history = convergence.history_until_converged(
        training=scripted_training([1.0] * convergence.maximum_epochs)
    )

    assert len(history.epoch_durations) == history.epochs
    assert sum(history.epoch_durations, timedelta()) <= history.duration


def test_the_average_epoch_duration_leaves_out_the_first_epoch():
    """
    The average duration of an epoch is that of the epochs after the first, which also
    compiles the training step.
    """
    history = ConvergenceHistory(
        epoch_losses=[3.0, 2.0, 1.0],
        converged=True,
        epoch_durations=[
            timedelta(seconds=10),
            timedelta(seconds=1),
            timedelta(seconds=3),
        ],
    )

    assert history.average_epoch_duration == timedelta(seconds=2)


def test_a_single_epoch_is_its_own_average_duration():
    """
    With a single epoch, the average duration of an epoch is its duration.
    """
    history = ConvergenceHistory(
        epoch_losses=[1.0], converged=False, epoch_durations=[timedelta(seconds=4)]
    )

    assert history.average_epoch_duration == timedelta(seconds=4)


def test_no_epoch_has_no_average_duration():
    """
    A training that ran no epoch has no average epoch duration.
    """
    assert (
        ConvergenceHistory(epoch_losses=[], converged=False).average_epoch_duration
        is None
    )


def test_consecutive_histories_join_their_epochs_in_order():
    """
    Trainings run one after another give the history of all their epochs, converged only
    if each of them converged.
    """
    first = ConvergenceHistory(
        epoch_losses=[3.0, 2.0],
        converged=True,
        duration=timedelta(seconds=3),
        epoch_durations=[timedelta(seconds=1), timedelta(seconds=2)],
    )
    second = ConvergenceHistory(
        epoch_losses=[1.5],
        converged=False,
        duration=timedelta(seconds=4),
        epoch_durations=[timedelta(seconds=4)],
    )

    joined = ConvergenceHistory.from_consecutive(histories=[first, second])

    assert joined == ConvergenceHistory(
        epoch_losses=first.epoch_losses + second.epoch_losses,
        converged=False,
        duration=first.duration + second.duration,
        epoch_durations=first.epoch_durations + second.epoch_durations,
    )


# %% learning rate plateau


def test_a_plateau_reduces_the_learning_rate_after_the_patience():
    """
    The learning rate is reduced once more epochs than the patience brought no relative
    improvement, and not before.
    """
    plateau = LearningRatePlateau(factor=0.5, patience=2, relative_tolerance=0.01)
    for loss in [10.0, 9.0, 8.95, 8.95]:
        plateau.record(average_loss=loss)
    assert plateau.scale == 1.0
    plateau.record(average_loss=8.95)
    assert plateau.scale == plateau.factor


def test_a_plateau_settles_after_its_reductions():
    """
    A constant loss reduces the learning rate every patience plus one epochs until the
    plateau has settled.
    """
    plateau = LearningRatePlateau(patience=1, reductions_until_settled=2)
    for _ in range(1 + 2 * (plateau.patience + 1)):
        plateau.record(average_loss=1.0)
    assert plateau.is_settled
    assert plateau.reductions == plateau.reductions_until_settled


@dataclass(kw_only=True)
class ScriptedPlateauTraining(PlateauScheduledTraining, ScriptedLossTraining):
    """
    Scripted training under a learning rate schedule that records every scale it is
    given.
    """

    scales: list[float]
    """
    The scale of the learning rate after every epoch, in order.
    """

    def scale_learning_rate(self, *, scale: float) -> None:
        self.scales.append(scale)


def test_training_under_a_plateau_converges_only_once_the_plateau_settled(
    convergence,
):
    """
    A constant loss converges by the criterion after the patience, but training goes on
    until the plateau has reduced the learning rate often enough.
    """
    plateau = LearningRatePlateau(patience=1, reductions_until_settled=2)
    training = ScriptedPlateauTraining(
        arguments=(np.zeros(1),),
        mini_batches=MiniBatches(),
        losses=[1.0] * convergence.maximum_epochs,
        scales=[],
        learning_rate_plateau=plateau,
    )
    history = convergence.history_until_converged(training=training)

    assert history.converged
    assert history.epochs == 1 + plateau.reductions_until_settled * (
        plateau.patience + 1
    )
    assert training.scales[-1] == plateau.factor**plateau.reductions_until_settled


@pytest.fixture
def jax_circuit(mixture_of_products_case):
    """
    The mixture of products of :func:`mixture_of_products_case` with jax parameters.
    """
    return mixture_of_products_case.circuit(namespace=np).to_namespace(namespace=jnp)


def test_a_plateau_needs_an_optimizer_whose_learning_rate_can_change(jax_circuit):
    """
    A schedule for an optax optimizer with a fixed learning rate is rejected.
    """
    trainer = JaxGradientDescent(
        layer=jax_circuit.root,
        loss=AverageNegativeLogLikelihood(),
        optimizer=optax.adam(1e-2),
        learning_rate_plateau=LearningRatePlateau(),
    )
    with pytest.raises(UnscheduledOptimizerError):
        trainer.start_training(
            arguments=(jnp.zeros((1, len(jax_circuit.variables))),),
            mini_batches=MiniBatches(),
        )


def test_every_gradient_descent_training_records_epochs_in_its_own_plateau(
    jax_circuit,
):
    """
    A training starts from a fresh copy of the plateau of its gradient descent, so an
    epoch it records changes neither the learner's plateau nor that of another training.
    """
    plateau = LearningRatePlateau(patience=0)
    trainer = JaxGradientDescent(
        layer=jax_circuit.root,
        loss=AverageNegativeLogLikelihood(),
        optimizer=optax.inject_hyperparams(optax.adam)(learning_rate=0.1),
        learning_rate_plateau=plateau,
    )
    arguments = (jnp.zeros((1, len(jax_circuit.variables))),)
    first = trainer.start_training(arguments=arguments, mini_batches=MiniBatches())
    first.finish_epoch(average_loss=1.0)
    second = trainer.start_training(arguments=arguments, mini_batches=MiniBatches())

    assert first.learning_rate_plateau.best_loss == 1.0
    assert second.learning_rate_plateau == plateau
    assert second.learning_rate_plateau is not plateau


def test_jax_training_scales_the_learning_rate_of_its_optimizer(jax_circuit):
    """
    Scaling the learning rate multiplies the initial learning rate of the optimizer.
    """
    learning_rate = 0.1
    training = JaxGradientDescent(
        layer=jax_circuit.root,
        loss=AverageNegativeLogLikelihood(),
        optimizer=optax.inject_hyperparams(optax.adam)(learning_rate=learning_rate),
        learning_rate_plateau=LearningRatePlateau(),
    ).start_training(
        arguments=(jnp.zeros((1, len(jax_circuit.variables))),),
        mini_batches=MiniBatches(),
    )
    training.scale_learning_rate(scale=0.5)

    assert float(
        training.state.optimizer_state.hyperparams["learning_rate"]
    ) == pytest.approx(0.5 * learning_rate)


def test_torch_training_scales_the_learning_rate_of_its_optimizer(
    mixture_of_products_case,
):
    """
    Scaling the learning rate multiplies the learning rate of every parameter group.
    """
    torch = pytest.importorskip("torch")
    torch_gradient_descent = pytest.importorskip(
        "krrood.probabilistic_models.learning.parameters.gradient_descent.torch_gradient_descent"
    )
    circuit = mixture_of_products_case.circuit(namespace=np).to_namespace(
        namespace=array_namespace(torch.zeros(0))
    )
    trainer = torch_gradient_descent.TorchGradientDescent(
        layer=circuit.root,
        loss=AverageNegativeLogLikelihood(),
        learning_rate=0.1,
        learning_rate_plateau=LearningRatePlateau(),
    )
    training = trainer.start_training(
        arguments=(torch.zeros((1, len(circuit.variables))),),
        mini_batches=MiniBatches(),
    )
    training.scale_learning_rate(scale=0.5)

    assert [group["lr"] for group in training.optimizer.param_groups] == [
        pytest.approx(0.5 * trainer.learning_rate)
    ] * len(training.optimizer.param_groups)


# %% mini-batches


def test_the_batches_of_an_epoch_hold_every_row_once():
    """
    The mini-batches of one epoch together hold every row exactly once, in batches of
    the batch size and one smaller rest.
    """
    rows = np.arange(10.0)

    batches = list(
        MiniBatches(batch_size=4).batches_of_epoch(
            arguments=(rows,), random_number_generator=np.random.default_rng(0)
        )
    )

    assert [len(batch) for (batch,) in batches] == [4, 4, 2]
    assert sorted(np.concatenate([batch for (batch,) in batches])) == list(rows)


def test_the_batches_keep_the_rows_of_all_arguments_together():
    """
    Every argument is split by the same rows, so a row of data stays with its label.
    """
    data = np.arange(10.0)
    labels = np.arange(10.0) * 2

    for batch_data, batch_labels in MiniBatches(batch_size=3).batches_of_epoch(
        arguments=(data, labels), random_number_generator=np.random.default_rng(0)
    ):
        np.testing.assert_array_equal(batch_labels, batch_data * 2)


def test_without_a_batch_size_an_epoch_is_one_batch_of_every_row():
    """
    No batch size means full-batch training.
    """
    rows = np.arange(10.0)

    batches = list(
        MiniBatches(batch_size=None).batches_of_epoch(
            arguments=(rows,), random_number_generator=np.random.default_rng(0)
        )
    )

    assert len(batches) == 1
    assert sorted(batches[0][0]) == list(rows)


def test_the_row_indices_of_an_epoch_select_the_rows_of_its_batches():
    """
    The row indices of an epoch pick out the rows of the batches of an epoch shuffled by
    a new generator of the same seed sequence, batch by batch.
    """
    data = np.arange(10.0)
    labels = np.arange(10.0) * 2
    mini_batches = MiniBatches(batch_size=4)

    row_indices = mini_batches.row_indices_of_epoch(
        number_of_rows=10,
        random_number_generator=mini_batches.seed_sequence.random_number_generator(),
    )
    batches = mini_batches.batches_of_epoch(
        arguments=(data, labels),
        random_number_generator=mini_batches.seed_sequence.random_number_generator(),
    )

    for rows, (batch_data, batch_labels) in zip(row_indices, batches, strict=True):
        np.testing.assert_array_equal(batch_data, data[rows])
        np.testing.assert_array_equal(batch_labels, labels[rows])


@dataclass(kw_only=True)
class BatchRecordingTraining(MiniBatchTraining):
    """
    Training whose steps record the batch they are given and report no loss.
    """

    batches: list[tuple[np.ndarray, ...]]
    """
    The batch of every step so far, in order.
    """

    def step_on_batch(self, *, batch: tuple[np.ndarray, ...]) -> float:
        self.batches.append(batch)
        return 0.0


def test_a_step_on_rows_steps_on_the_batch_of_those_rows_of_every_argument():
    """
    A step on some rows is a step on the batch holding those rows of every training
    array, in the order of the rows.
    """
    data = np.arange(10.0)
    labels = np.arange(10.0) * 2
    rows = np.asarray([7, 2, 5])
    training = BatchRecordingTraining(
        arguments=(data, labels), mini_batches=MiniBatches(), batches=[]
    )

    training.step_on_rows(rows=rows)

    [(batch_data, batch_labels)] = training.batches
    np.testing.assert_array_equal(batch_data, data[rows])
    np.testing.assert_array_equal(batch_labels, labels[rows])


def test_a_jax_step_on_rows_learns_what_a_step_on_the_batch_of_those_rows_learns(
    mixture_of_products_case, jax_circuit
):
    """
    Jax gradient descent stepping on rows of its training array learns the parameters of
    stepping on the batches of those rows.
    """
    np.random.seed(0)
    data = jnp.asarray(
        mixture_of_products_case.circuit(namespace=np).sample(number_of_samples=12)
    )
    row_indices = [np.asarray([3, 0, 7, 11]), np.asarray([5, 1]), np.asarray([9])]

    def trained_parameters(steps_on_rows: bool) -> list[np.ndarray]:
        """
        :param steps_on_rows: Whether every step is given rows instead of their batch.
        :return: The parameters after one step on each of the rows.
        """
        training = JaxGradientDescent(
            layer=jax_circuit.root,
            loss=AverageNegativeLogLikelihood(),
            optimizer=optax.adam(1e-2),
        ).start_training(arguments=(data,), mini_batches=MiniBatches())
        for rows in row_indices:
            if steps_on_rows:
                training.step_on_rows(rows=rows)
            else:
                training.step_on_batch(batch=(data[rows],))
        return [np.asarray(parameter) for parameter in training.state.parameters]

    for on_rows, on_batches in zip(
        trained_parameters(True), trained_parameters(False), strict=True
    ):
        np.testing.assert_allclose(on_rows, on_batches, rtol=1e-6, atol=1e-7)


# %% losses of an epoch


def test_an_epoch_averages_the_losses_of_its_batches_over_their_rows():
    """
    The loss of an epoch is the average of the scalar array losses of its batches, each
    weighted by its number of rows, as a float.
    """
    batch_losses = [np.asarray(1.0), np.asarray(4.0), np.asarray(10.0)]
    training = ScriptedLossTraining(
        arguments=(np.zeros(5),),
        mini_batches=MiniBatches(batch_size=2),
        losses=list(batch_losses),
    )

    average = training.train_one_epoch()

    assert type(average) is float
    assert average == pytest.approx(
        float(2 * batch_losses[0] + 2 * batch_losses[1] + batch_losses[2]) / 5
    )


def test_a_jax_step_reports_its_loss_as_a_jax_array(jax_circuit):
    """
    A step of jax training reports the loss of its batch as a jax array.
    """
    training = JaxGradientDescent(
        layer=jax_circuit.root,
        loss=AverageNegativeLogLikelihood(),
        optimizer=optax.adam(1e-2),
    ).start_training(
        arguments=(jnp.zeros((1, len(jax_circuit.variables))),),
        mini_batches=MiniBatches(),
    )

    assert isinstance(training.step_on_batch(batch=training.arguments), jax.Array)


def test_jax_training_on_one_device_compiles_its_step_once(
    jax_circuit, caplog: pytest.LogCaptureFixture
):
    """
    A circuit and data placed on one device train with a single compilation of the step,
    over several epochs whose learning rate a schedule sets.
    """
    [device, *others] = jax.devices()
    if others:
        pytest.skip("needs a single training device")
    data = np.random.default_rng(0).uniform(size=(8, len(jax_circuit.variables)))
    training = JaxGradientDescent(
        layer=jax_circuit.root.copy_with_circuit_parameters(
            parameters=jax.device_put(jax_circuit.root.circuit_parameters, device)
        ),
        loss=AverageNegativeLogLikelihood(),
        optimizer=optax.inject_hyperparams(optax.adam)(learning_rate=1e-2),
        learning_rate_plateau=LearningRatePlateau(),
    ).start_training(
        arguments=(jax.device_put(jnp.asarray(data), device),),
        mini_batches=MiniBatches(batch_size=4),
    )

    with jax.log_compiles(), caplog.at_level(logging.WARNING, logger="jax"):
        for _ in range(3):
            training.finish_epoch(average_loss=training.train_one_epoch())

    compilations = [
        record
        for record in caplog.records
        if record.getMessage().startswith("Compiling")
        and CompiledStep.step_on_gathered_rows.__name__ in record.getMessage()
    ]
    assert len(compilations) == 1


def test_a_torch_step_reports_its_loss_as_a_tensor(mixture_of_products_case):
    """
    A step of torch training reports the loss of its batch as a tensor without a
    gradient.
    """
    torch = pytest.importorskip("torch")
    torch_gradient_descent = pytest.importorskip(
        "krrood.probabilistic_models.learning.parameters.gradient_descent.torch_gradient_descent"
    )
    circuit = mixture_of_products_case.circuit(namespace=np).to_namespace(
        namespace=array_namespace(torch.zeros(0))
    )
    training = torch_gradient_descent.TorchGradientDescent(
        layer=circuit.root, loss=AverageNegativeLogLikelihood(), learning_rate=0.1
    ).start_training(
        arguments=(torch.zeros((1, len(circuit.variables)), dtype=torch.float64),),
        mini_batches=MiniBatches(),
    )

    loss = training.step_on_batch(batch=training.arguments)

    assert isinstance(loss, torch.Tensor)
    assert not loss.requires_grad


# %% steps recorded as CUDA graphs


def torch_parameters_after_training(
    *,
    host: LayeredProbabilisticCircuit,
    device: str,
    records_cuda_graphs: bool,
    takes_steps_one_by_one: bool,
) -> list[npt.NDArray[np.float64]]:
    """
    :param host: The circuit with numpy parameters to train and to sample the data from.
    :param device: The torch device to train on.
    :param records_cuda_graphs: Whether the steps may be recorded as CUDA graphs.
    :param takes_steps_one_by_one: Whether every step is taken by
        :meth:`TorchGradientDescent.step` with the optimizer of the training, instead
        of by the training itself.
    :return: The parameters after four epochs of mini-batches of 100 rows of data the
        circuit samples, the learning rate scaled by a tenth before the last epoch.
    """
    torch = pytest.importorskip("torch")
    torch_gradient_descent = pytest.importorskip(
        "krrood.probabilistic_models.learning.parameters.gradient_descent.torch_gradient_descent"
    )
    np.random.seed(0)
    namespace = array_namespace(torch.zeros(0))
    circuit = host.to_namespace(namespace=namespace, device=device)
    data = namespace.asarray(host.sample(number_of_samples=450), device=device)
    trainer = torch_gradient_descent.TorchGradientDescent(
        layer=circuit.root,
        loss=AverageNegativeLogLikelihood(),
        learning_rate=0.05,
        records_cuda_graphs=records_cuda_graphs,
        learning_rate_plateau=LearningRatePlateau(),
    )
    training = trainer.start_training(
        arguments=(data,),
        mini_batches=MiniBatches(
            batch_size=100, seed_sequence=ComparableSeedSequence(entropy=(0,))
        ),
    )
    for epoch in range(4):
        if epoch == 3:
            training.scale_learning_rate(scale=0.1)
        for batch in training.mini_batches.batches_of_epoch(
            arguments=(data,), random_number_generator=training.row_order_generator
        ):
            if takes_steps_one_by_one:
                trainer.step(
                    optimizer=training.optimizer, arguments=batch, random_numbers=None
                )
            else:
                training.step_on_batch(batch=batch)
    return [parameter.detach().cpu().numpy() for parameter in trainer.parameters]


def test_batches_of_the_same_array_shapes_share_their_recorded_step():
    """
    Batches whose arrays have the same shapes have one batch shape, which tells them
    apart from batches of other shapes.
    """
    torch = pytest.importorskip("torch")
    torch_circuit_parameter_learning = pytest.importorskip(
        "krrood.probabilistic_models.learning.parameters.torch_circuit_parameter_learning"
    )
    batch_shape = torch_circuit_parameter_learning.BatchShape.from_batch

    first = batch_shape(batch=(torch.zeros(100, 3),))

    assert first == batch_shape(batch=(torch.ones(100, 3),))
    assert hash(first) == hash(batch_shape(batch=(torch.ones(100, 3),)))
    assert first != batch_shape(batch=(torch.zeros(50, 3),))


def test_steps_recorded_as_cuda_graphs_train_as_steps_taken_one_by_one(
    mixture_of_products_case, edge_matrix_type
):
    """
    Recording the steps as CUDA graphs and replaying them gives the parameters that
    taking every step on its own with the same optimizer gives, also after the learning
    rate is scaled.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    recorded, taken = (
        torch_parameters_after_training(
            host=mixture_of_products_case.circuit(
                namespace=np, edge_matrix_type=edge_matrix_type
            ),
            device="cuda",
            records_cuda_graphs=True,
            takes_steps_one_by_one=one_by_one,
        )
        for one_by_one in (False, True)
    )
    for recorded_parameter, taken_parameter in zip(recorded, taken):
        np.testing.assert_array_equal(recorded_parameter, taken_parameter)


class Bit(IntEnum):
    """
    The values of a binary symbolic variable.
    """

    ZERO = 0
    ONE = 1


@pytest.fixture
def circuit_with_symbolic_leaves() -> LayeredProbabilisticCircuit:
    """
    A RAT-SPN over four binary symbolic and four continuous variables, whose leaves are
    symbolic and Gaussian layers.
    """
    variables = SortedSet(
        [
            Symbolic(name=f"bit_{index}", domain=Set.from_iterable(iterable=Bit))
            for index in range(4)
        ]
        + [Continuous(name=f"x_{index}") for index in range(4)]
    )
    region_graph = RegionGraph(
        variables=variables,
        depth=2,
        repetitions=2,
        seed_sequence=ComparableSeedSequence(entropy=(0,)),
    ).create_random_region_graph()
    np.random.seed(0)
    return region_graph.to_probabilistic_circuit(input_units=4, sum_units=4)


def test_steps_recorded_as_cuda_graphs_train_symbolic_leaves_as_steps_taken_one_by_one(
    circuit_with_symbolic_leaves,
):
    """
    Recording the steps of a circuit with symbolic and Gaussian leaves as CUDA graphs
    and replaying them gives the parameters that taking every step on its own gives, up
    to the rounding of the gradient of the symbolic lookup, which the GPU accumulates in
    no fixed order.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    recorded, taken = (
        torch_parameters_after_training(
            host=circuit_with_symbolic_leaves,
            device="cuda",
            records_cuda_graphs=True,
            takes_steps_one_by_one=one_by_one,
        )
        for one_by_one in (False, True)
    )
    for recorded_parameter, taken_parameter in zip(recorded, taken):
        np.testing.assert_allclose(
            recorded_parameter, taken_parameter, rtol=0.0, atol=1e-12
        )


def test_every_layer_of_a_rat_spn_trains_without_host_copies(
    circuit_with_symbolic_leaves,
):
    """
    The sum, product, symbolic and Gaussian layers of a RAT-SPN all train without host
    copies, so its steps can be recorded.
    """
    assert all(
        layer.trains_without_host_copies
        for layer in circuit_with_symbolic_leaves.root.all_layers()
    )


def test_a_symbolic_layer_with_a_sparse_table_does_not_train_without_host_copies(
    circuit_with_symbolic_leaves,
):
    """
    A symbolic layer whose probabilities are stored in a sparse table looks them up on
    the host.
    """
    symbolic_layer = next(
        layer
        for layer in circuit_with_symbolic_leaves.root.all_layers()
        if isinstance(layer, SymbolicLayer)
    )

    assert not symbolic_layer.stored_as(
        table_type=SparseProbabilityTable
    ).trains_without_host_copies


def test_a_circuit_with_a_layer_that_copies_from_the_host_takes_its_steps_one_by_one():
    """
    Asking for CUDA graphs on a circuit with a binomial layer, which copies from the
    host, takes every step one by one instead of recording it.
    """
    torch = pytest.importorskip("torch")
    torch_gradient_descent = pytest.importorskip(
        "krrood.probabilistic_models.learning.parameters.gradient_descent.torch_gradient_descent"
    )
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    count = Integer(name="count")
    layer = BinomialLayer.from_distributions(
        variable_index=0,
        distributions=[
            BinomialDistribution(
                variable=count, number_of_trials=4, success_probability=0.3, offset=0
            )
        ],
    )
    circuit = LayeredProbabilisticCircuit(
        variables=SortedSet([count]), root=layer
    ).to_namespace(namespace=array_namespace(torch.zeros(0)), device="cuda")

    trainer = torch_gradient_descent.TorchGradientDescent(
        layer=circuit.root,
        loss=AverageNegativeLogLikelihood(),
        records_cuda_graphs=True,
    )

    assert not trainer.replays_recorded_steps


def test_steps_on_the_cpu_are_taken_one_by_one_even_if_cuda_graphs_are_asked_for(
    mixture_of_products_case, edge_matrix_type
):
    """
    Parameters on the CPU are trained step by step with the same optimizer, whether CUDA
    graphs are asked for or not.
    """
    asked, not_asked = (
        torch_parameters_after_training(
            host=mixture_of_products_case.circuit(
                namespace=np, edge_matrix_type=edge_matrix_type
            ),
            device="cpu",
            records_cuda_graphs=records,
            takes_steps_one_by_one=False,
        )
        for records in (True, False)
    )
    for asked_parameter, not_asked_parameter in zip(asked, not_asked):
        np.testing.assert_array_equal(asked_parameter, not_asked_parameter)


# %% batches split across devices


def split_batch_training(*, devices: int, output: Path) -> SplitBatchTrainingResult:
    """
    :param devices: The number of CPU devices jax starts with.
    :param output: The JSON file the training writes its result to.
    :return: What :func:`split_batch_training.train_on_split_batches` gives, run in a
        process of its own.
    """
    repository = Path(__file__).resolve().parents[3]
    environment = dict(os.environ)
    environment[CompilerVariable.ACCELERATED_LINEAR_ALGEBRA_OPTIONS] = (
        CompilerOption.HOST_PLATFORM_DEVICE_COUNT.to_flag(value=devices)
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "test.krrood_probabilistic_models_test.test_tensorized.split_batch_training",
            str(output),
        ],
        cwd=repository,
        env=environment,
        check=True,
    )
    return from_json(json.loads(output.read_text()))


def test_batches_split_across_devices_train_as_on_one_device(tmp_path: Path):
    """
    With four CPU devices, every batch whose rows four divides is split across them and
    the others run whole on every device; training gives the parameters and losses of
    training on one device, and the trained parameters are back on one device.
    """
    one, four = (
        split_batch_training(devices=devices, output=tmp_path / f"{devices}.json")
        for devices in (1, 4)
    )

    assert (four.number_of_devices, four.devices_of_state) == (4, 4)
    assert four.devices_of_trained_parameters == 1
    np.testing.assert_allclose(four.epoch_losses, one.epoch_losses, rtol=1e-12)
    for split, whole in zip(four.parameters, one.parameters):
        np.testing.assert_allclose(split, whole, rtol=1e-10, atol=1e-12)


def test_the_largest_even_batch_size_is_a_multiple_of_the_devices(tmp_path: Path):
    """
    The largest batch size of at most 450 rows that four devices split evenly is 448,
    and one device splits every batch size evenly.
    """
    assert (
        split_batch_training(devices=4, output=tmp_path / "4.json").even_batch_size
        == 448
    )
    assert (
        split_batch_training(devices=1, output=tmp_path / "1.json").even_batch_size
        == 450
    )


# %% training until convergence


@pytest.fixture
def training_convergence() -> Convergence:
    """
    The criterion the trainers are run with: tight enough to train every one of its few
    epochs, so that the tests stay fast.
    """
    return Convergence(tolerance=1e-4, patience=3, maximum_epochs=20)


def test_training_a_jax_circuit_on_mini_batches_raises_the_log_likelihood(
    mixture_of_products_case, minimum_improvement, training_convergence
):
    """
    Maximizing the likelihood on mini-batches until convergence, starting from a circuit
    with moved locations, raises the average log-likelihood of the data.
    """
    case = mixture_of_products_case
    np.random.seed(0)
    data = case.circuit(namespace=np).sample(number_of_samples=500)
    start = case.circuit(namespace=np)
    with jax.enable_x64(True):
        circuit = start.copy_with_parameters(
            parameters=parameters_shifted(start, GaussianLayer, 1.5)
        ).to_namespace(namespace=jnp)
        events = jnp.asarray(data)
        before = float(jnp.mean(circuit.log_likelihood(events=events)))
        run = JaxGradientDescent(
            layer=circuit.root,
            loss=AverageNegativeLogLikelihood(),
            optimizer=optax.adam(5e-2),
        ).minimize_until_converged(
            events,
            convergence=training_convergence,
            mini_batches=MiniBatches(batch_size=100),
        )
        after = float(
            jnp.mean(run.trained_root.log_likelihood_of_nodes(events=events)[:, 0])
        )
    assert after > before + minimum_improvement


def test_training_a_torch_circuit_on_mini_batches_raises_the_log_likelihood(
    mixture_of_products_case, minimum_improvement, training_convergence
):
    """
    Maximizing the likelihood on mini-batches until convergence with torch raises the
    average log-likelihood of the data.
    """
    torch = pytest.importorskip("torch")
    torch_gradient_descent = pytest.importorskip(
        "krrood.probabilistic_models.learning.parameters.gradient_descent.torch_gradient_descent"
    )

    case = mixture_of_products_case
    np.random.seed(0)
    data = case.circuit(namespace=np).sample(number_of_samples=500)
    start = case.circuit(namespace=np)
    namespace = array_namespace(torch.zeros(0))
    circuit = start.copy_with_parameters(
        parameters=parameters_shifted(start, GaussianLayer, 1.5)
    ).to_namespace(namespace=namespace)
    events = namespace.asarray(data)
    before = float(circuit.log_likelihood(events=events).mean())
    run = torch_gradient_descent.TorchGradientDescent(
        layer=circuit.root, loss=AverageNegativeLogLikelihood(), learning_rate=5e-2
    ).minimize_until_converged(
        events,
        convergence=training_convergence,
        mini_batches=MiniBatches(batch_size=100),
    )
    after = float(run.trained_root.log_likelihood_of_nodes(events=events)[:, 0].mean())
    assert after > before + minimum_improvement
