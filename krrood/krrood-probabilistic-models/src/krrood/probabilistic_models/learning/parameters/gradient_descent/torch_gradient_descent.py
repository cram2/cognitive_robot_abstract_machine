"""
Training the parameters of a tensorized circuit with torch: the parameter arrays are
leaf tensors of a torch optimizer and the loss is differentiated by autograd.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

import torch

from krrood.probabilistic_models.learning.parameters.circuit_parameter_learning import (
    LayerType,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.gradient_descent import (
    GradientDescent,
    GradientDescentTraining,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.probabilistic_dropout import (
    RandomNumberStream,
)
from krrood.probabilistic_models.learning.parameters.torch_circuit_parameter_learning import (
    TorchCircuitParameterLearning,
    TorchCircuitParameterTraining,
)
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    MiniBatches,
)


# %% random numbers


@dataclass(kw_only=True)
class TorchRandomNumberStream(RandomNumberStream):
    """
    Random numbers of torch, on the device of their generator.
    """

    generator: torch.Generator
    """
    The generator every draw advances.
    """

    def draw_uniform(self, *, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, generator=self.generator, device=self.generator.device)


# %% gradient descent


@dataclass(kw_only=True)
class TorchGradientDescent(
    GradientDescent[LayerType], TorchCircuitParameterLearning[LayerType]
):
    """
    Gradient descent with torch, one optimizer step per batch, after which the
    parameters are projected onto valid parameters with
    ``projected_circuit_parameters``.

    A recorded step needs an optimizer that accepts ``capturable``.
    """

    learning_rate: float = 1e-3
    """
    The learning rate of the optimizer.
    """

    optimizer_type: type[torch.optim.Optimizer] = torch.optim.Adam
    """
    The torch optimizer to use.
    """

    def new_random_numbers(self) -> TorchRandomNumberStream | None:
        """
        :return: The random numbers of the :attr:`dropout` on the device of the
            parameters, started from its seed sequence; ``None`` without dropout.
        """
        if self.dropout is None:
            return None
        return TorchRandomNumberStream(
            generator=torch.Generator(device=self.parameters[0].device).manual_seed(
                self.dropout.seed_sequence.integer_seed()
            )
        )

    @property
    def replays_recorded_steps(self) -> bool:
        """
        Never under :attr:`dropout`, whose steps are taken operation by operation, see
        :attr:`TorchCircuitParameterLearning.replays_recorded_steps`.
        """
        return self.dropout is None and super().replays_recorded_steps

    def start_training(
        self,
        *,
        arguments: tuple[torch.Tensor, ...],
        mini_batches: MiniBatches,
    ) -> TorchGradientDescentTraining[LayerType]:
        return TorchGradientDescentTraining(
            arguments=arguments,
            mini_batches=mini_batches,
            learning=self,
            replays_recorded_steps=self.replays_recorded_steps,
            optimizer=(
                self.optimizer_type(
                    self.parameters,
                    lr=torch.tensor(
                        self.learning_rate,
                        dtype=self.parameters[0].dtype,
                        device=self.parameters[0].device,
                    ),
                    capturable=True,
                )
                if self.replays_recorded_steps
                else self.optimizer_type(self.parameters, lr=self.learning_rate)
            ),
            learning_rate_plateau=self.copied_learning_rate_plateau(),
            random_numbers=self.new_random_numbers(),
        )

    def compute_step_without_update(self, *, batch: tuple[torch.Tensor, ...]) -> None:
        """
        The loss and its gradient on the batch, see
        :meth:`TorchCircuitParameterLearning.compute_step_without_update`; the gradient
        is discarded afterwards.
        """
        self.loss_of_root(
            root=self.layer.copy_with_circuit_parameters(parameters=self.parameters),
            arguments=batch,
            random_numbers=self.new_random_numbers(),
        ).backward()
        for parameter in self.parameters:
            parameter.grad = None

    def step(
        self,
        *,
        optimizer: torch.optim.Optimizer,
        arguments: tuple[torch.Tensor, ...],
        random_numbers: TorchRandomNumberStream | None,
    ) -> torch.Tensor:
        """
        Update the parameters by one optimizer step and project them onto valid
        parameters.

        :param optimizer: The optimizer of :attr:`parameters`.
        :param arguments: The tensors the :attr:`loss` takes after the circuit.
        :param random_numbers: The random numbers of the :attr:`dropout` of the step,
            ``None`` without dropout.
        :return: The loss of the parameters before the step, a scalar tensor without a
            gradient on the device of the parameters.
        """
        optimizer.zero_grad()
        loss = self.loss_of_root(
            root=self.layer.copy_with_circuit_parameters(parameters=self.parameters),
            arguments=arguments,
            random_numbers=random_numbers,
        )
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for parameter, zero_probability in zip(
                self.parameters, self.zero_probability_entries
            ):
                parameter.masked_fill_(zero_probability, -torch.inf)
            projected = self.layer.projected_circuit_parameters(
                parameters=self.parameters
            )
            for parameter, valid in zip(self.parameters, projected):
                parameter.copy_(valid)
        return loss.detach()


# %% training on mini-batches


@dataclass(kw_only=True)
class TorchGradientDescentTraining(
    GradientDescentTraining[LayerType], TorchCircuitParameterTraining[LayerType]
):
    """
    Mini-batch training by :class:`TorchGradientDescent`, one optimizer step per batch.
    """

    learning: TorchGradientDescent[LayerType]
    """
    The gradient descent whose parameters are updated.
    """

    optimizer: torch.optim.Optimizer
    """
    The optimizer of the parameters of :attr:`learning`.
    """

    random_numbers: TorchRandomNumberStream | None = None
    """
    The random numbers of the dropout of every step, ``None`` without dropout.
    """

    def take_step(self, *, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """
        :param batch: The same rows of every training array.
        :return: The loss of the batch before one optimizer step on it.
        """
        return self.learning.step(
            optimizer=self.optimizer,
            arguments=batch,
            random_numbers=self.random_numbers,
        )

    def step_on_batch(self, *, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return self.take_step_or_replay(step=self.take_step, batch=batch)

    def scale_learning_rate(self, *, scale: float) -> None:
        learning_rate = self.learning.learning_rate * scale
        for group in self.optimizer.param_groups:
            if isinstance(group["lr"], torch.Tensor):
                # a recorded step reads the learning rate from this tensor
                group["lr"].fill_(learning_rate)
            else:
                group["lr"] = learning_rate
