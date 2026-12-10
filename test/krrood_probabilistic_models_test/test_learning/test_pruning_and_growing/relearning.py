"""
Relearning of the parameters of a pruned and grown circuit for the tests: full-batch
expectation maximization with jax for a fixed number of epochs.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from krrood.probabilistic_models.learning.parameters.expectation_maximization.jax_expectation_maximization import (
    JaxExpectationMaximization,
)
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
    MiniBatches,
)
from krrood.probabilistic_models.learning.structure.pruning_and_growing.pruning_and_growing import (
    CircuitRelearning,
    ExpectedEdgeCounts,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)


# %% relearning by expectation maximization for a fixed number of epochs


@dataclass(kw_only=True)
class ExpectationMaximizationForEpochs(CircuitRelearning):
    """
    Full-batch expectation maximization with jax for a fixed number of epochs, scored by
    the mean log-likelihood of the validation rows.
    """

    rows: npt.NDArray[np.float64]
    """
    The training rows, encoded as the circuits read them.
    """

    validation_rows: npt.NDArray[np.float64]
    """
    The validation rows, encoded as the circuits read them.
    """

    epochs: int = 20
    """
    The number of epochs of every relearning.
    """

    mini_batches: MiniBatches = field(default_factory=MiniBatches)
    """
    How the rows are split into batches.
    """

    def relearned_circuit(
        self, *, circuit: LayeredProbabilisticCircuit
    ) -> LayeredProbabilisticCircuit:
        placed = circuit.to_namespace(namespace=jnp, floating_point_type=jnp.float64)
        run = JaxExpectationMaximization(layer=placed.root).minimize_until_converged(
            jnp.asarray(placed.encoded(events=self.rows)),
            convergence=Convergence(maximum_epochs=self.epochs, patience=self.epochs),
            mini_batches=self.mini_batches,
        )
        placed.root = run.trained_root
        return placed

    def expected_edge_counts(
        self, *, circuit: LayeredProbabilisticCircuit
    ) -> ExpectedEdgeCounts:
        return ExpectedEdgeCounts.from_rows(
            learning=JaxExpectationMaximization(layer=circuit.root),
            data=jnp.asarray(circuit.encoded(events=self.rows)),
            mini_batches=self.mini_batches,
        )

    def validation_log_likelihood(
        self, *, circuit: LayeredProbabilisticCircuit
    ) -> float:
        return float(
            jnp.mean(
                circuit.log_likelihood(
                    events=jnp.asarray(circuit.encoded(events=self.validation_rows))
                )
            )
        )
