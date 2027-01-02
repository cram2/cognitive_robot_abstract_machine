"""
Learns the mixture of products by online expectation maximization with jax and prints
what the test of splitting batches across devices compares, as one JSON object.

It runs in a process of its own, since jax fixes its number of CPU devices when it
starts.
"""

from __future__ import annotations

# %% imports
import json

import jax
import jax.numpy as jnp
import numpy as np
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence
from krrood.random_events.variable import Continuous

from krrood.probabilistic_models.learning.parameters.expectation_maximization.jax_expectation_maximization import (
    JaxExpectationMaximization,
)
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    MiniBatches,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    BlockEdgeMatrix,
)

from .test_inner_layers_on_array_backends import MixtureOfProductsCase

# %% training


def main() -> None:
    """
    Learn four epochs of batches of 100 rows of 450 sampled rows, updating after every
    batch with step size one half, so that the last batch of every epoch has a number of
    rows no number of devices above two divides, and print the learned parameters and
    where the arrays lived.
    """
    np.random.seed(0)
    host = MixtureOfProductsCase(
        x=Continuous(name="x"), y=Continuous(name="y")
    ).circuit(namespace=np, edge_matrix_type=BlockEdgeMatrix)
    circuit = host.to_namespace(namespace=jnp)
    data = jnp.asarray(host.sample(number_of_samples=450))
    training = JaxExpectationMaximization(
        layer=circuit.root, batches_per_update=1, step_size=0.5
    ).start_training(
        arguments=(data,),
        mini_batches=MiniBatches(
            batch_size=100, seed_sequence=ComparableSeedSequence(entropy=(0,))
        ),
    )
    epoch_losses = [training.train_one_epoch() for _ in range(4)]
    trained = training.trained_root().circuit_parameters
    print(
        json.dumps(
            {
                "devices": len(jax.devices()),
                "devices_of_state": len(training.state.parameters[0].devices()),
                "devices_of_trained_parameters": len(trained[0].devices()),
                "epoch_losses": epoch_losses,
                "parameters": [np.asarray(p).tolist() for p in trained],
            }
        )
    )


if __name__ == "__main__":
    main()
