"""
Training the parameters of a layered circuit by gradient descent with jax: the loss is a
pure function of the parameter arrays, so that :func:`jax.grad` and :func:`jax.jit`
apply.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import optax

from krrood.probabilistic_models.learning.parameters.circuit_parameter_learning import (
    LayerType,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.exceptions import (
    UnscheduledOptimizerError,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.gradient_descent import (
    GradientDescent,
    GradientDescentTraining,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.probabilistic_dropout import (
    RandomNumberStream,
)
from krrood.probabilistic_models.learning.parameters.jax_circuit_parameter_learning import (
    CompiledStep,
    JaxCircuitParameterLearning,
    JaxCircuitParameterTraining,
    JaxTrainingState,
)
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    MiniBatches,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    SampleRows,
)

# %% training state


@jax.tree_util.register_dataclass
@dataclass(kw_only=True)
class TrainingState(JaxTrainingState):
    """
    The values one compiled gradient descent step reads and returns.
    """

    optimizer_state: optax.OptState
    """
    The state of the optimizer after the last step.
    """

    random_key: jax.Array | None = None
    """
    The key the random numbers of the next step are split from, ``None`` for a training
    that draws none.
    """


# %% random numbers


@dataclass(kw_only=True)
class JaxRandomNumberStream(RandomNumberStream):
    """
    Random numbers of jax, derived from one key, which a compiled function may draw.
    """

    key: jax.Array
    """
    The key every draw is derived from.
    """

    number_of_draws: int = 0
    """
    The number of draws so far, which tells every draw's key apart.
    """

    def draw_uniform(self, *, shape: tuple[int, ...]) -> jax.Array:
        self.number_of_draws += 1
        return jax.random.uniform(
            jax.random.fold_in(self.key, self.number_of_draws), shape
        )


# %% gradient descent


@dataclass(kw_only=True)
class JaxGradientDescent(
    GradientDescent[LayerType], JaxCircuitParameterLearning[LayerType]
):
    """
    Gradient descent with jax, one compiled step per batch.

    A circuit with torch parameters is trained the same way by
    :class:`~krrood.probabilistic_models.learning.parameters.gradient_descent.torch_gradient_descent.TorchGradientDescent`.
    """

    optimizer: optax.GradientTransformation | None = None
    """
    The optimizer to use, Adam with a learning rate of 1e-3 if ``None``.
    """

    def __post_init__(self) -> None:
        """
        Default the optimizer and record the parameters before training.
        """
        super().__post_init__()
        if self.optimizer is None:
            self.optimizer = optax.adam(1e-3)

    def loss_of_parameters(
        self,
        *,
        parameters: list[jax.Array],
        arguments: tuple[jax.Array, ...],
        random_key: jax.Array | None,
    ) -> jax.Array:
        """
        :param parameters: Arrays in the order of :attr:`initial_parameters`.
        :param arguments: The arrays the :attr:`loss` takes after the circuit.
        :param random_key: The key of the random numbers of the dropout of the step,
            ``None`` without dropout.
        :return: The :attr:`loss` of the circuit with these parameter arrays.
        """
        return self.loss_of_root(
            root=self.layer.copy_with_circuit_parameters(parameters=parameters),
            arguments=arguments,
            random_numbers=(
                None if random_key is None else JaxRandomNumberStream(key=random_key)
            ),
        )

    def step(
        self, *, state: TrainingState, batch: tuple[jax.Array, ...]
    ) -> TrainingState:
        random_key, step_key = (
            (None, None)
            if state.random_key is None
            else jax.random.split(state.random_key)
        )
        loss, gradients = jax.value_and_grad(
            lambda parameters: self.loss_of_parameters(
                parameters=parameters, arguments=batch, random_key=step_key
            )
        )(state.parameters)
        updates, optimizer_state = self.optimizer.update(
            gradients, state.optimizer_state, state.parameters
        )
        updated = [
            jnp.where(zero_probability, -jnp.inf, parameter)
            for zero_probability, parameter in zip(
                self.zero_probability_entries,
                optax.apply_updates(state.parameters, updates),
            )
        ]
        parameters = self.layer.projected_circuit_parameters(parameters=updated)
        return TrainingState(
            parameters=parameters,
            optimizer_state=optimizer_state,
            loss=loss,
            random_key=random_key,
        )

    def start_training(
        self,
        *,
        arguments: tuple[jax.Array, ...],
        mini_batches: MiniBatches,
    ) -> JaxGradientDescentTraining[LayerType]:
        return JaxGradientDescentTraining(
            arguments=arguments,
            mini_batches=mini_batches,
            learning=self,
            learning_rate_plateau=self.copied_learning_rate_plateau(),
        )

    def initial_state(self) -> TrainingState:
        """
        :return: The state before the first step: the parameters before training, a
            fresh optimizer state and the key of the seed of the :attr:`dropout`.
        """
        return TrainingState(
            parameters=self.initial_parameters,
            optimizer_state=self.optimizer.init(self.initial_parameters),
            loss=self.loss_before_any_step(),
            random_key=(
                None
                if self.dropout is None
                else jax.random.PRNGKey(self.dropout.seed_sequence.integer_seed())
            ),
        )


# %% training on mini-batches


@dataclass(kw_only=True)
class JaxGradientDescentTraining(
    GradientDescentTraining[LayerType], JaxCircuitParameterTraining[LayerType]
):
    """
    Mini-batch training by :class:`JaxGradientDescent`, one compiled step per batch.
    """

    learning: JaxGradientDescent[LayerType]
    """
    The gradient descent whose steps are taken.
    """

    compiled_step: CompiledStep = field(init=False)
    """
    :meth:`JaxGradientDescent.step`, compiled.
    """

    initial_learning_rate: jax.Array | None = field(init=False, default=None)
    """
    The learning rate before any reduction, ``None`` without a schedule.
    """

    def __post_init__(self) -> None:
        """
        Compile the step.

        :raises UnscheduledOptimizerError: If a schedule is given for an optimizer whose
            learning rate cannot be changed.
        """
        super().__post_init__()
        self.compiled_step = CompiledStep.from_step(step=self.learning.step)
        if self.learning_rate_plateau is None:
            return
        if not isinstance(
            self.state.optimizer_state,
            (optax.InjectHyperparamsState, optax.InjectStatefulHyperparamsState),
        ):
            raise UnscheduledOptimizerError()
        self.initial_learning_rate = self.state.optimizer_state.hyperparams[
            "learning_rate"
        ]

    def scale_learning_rate(self, *, scale: float) -> None:
        self.state.optimizer_state.hyperparams["learning_rate"] = (
            self.initial_learning_rate * scale
        )

    def step_on_batch(self, *, batch: tuple[jax.Array, ...]) -> jax.Array:
        return self.take_compiled_step(step=self.compiled_step, batch=batch)

    def step_on_rows(self, *, rows: SampleRows) -> jax.Array:
        """
        On a single training device, the rows are gathered by the compiled step itself,
        see :meth:`MiniBatchTraining.step_on_rows`.
        """
        return self.take_compiled_step_on_rows(step=self.compiled_step, rows=rows)
