"""
Tests that a circuit of rustworkx stored in a database is loaded back as an equivalent
circuit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from krrood.ormatic.data_access_objects.helper import (
    get_data_access_object_class,
    to_data_access_object,
)
from krrood.probabilistic_models.learning.structure.jpt.jpt import JointProbabilityTree
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
)

# %% circuits


@pytest.fixture
def circuit() -> ProbabilisticCircuit:
    """
    The circuit of a joint probability tree fitted on a discrete and a continuous column
    whose values depend on each other.
    """
    generator = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "group": [1] * 30 + [3] * 10,
            "value": np.concatenate(
                [generator.normal(0.0, 1.0, 30), generator.normal(10.0, 1.0, 10)]
            ),
        }
    )
    return JointProbabilityTree(minimum_samples_per_leaf=5).fit(data=data)


@pytest.fixture
def loaded_circuit(
    circuit: ProbabilisticCircuit, session: Session
) -> ProbabilisticCircuit:
    """
    The circuit after it was stored in the database and loaded back, without the
    session's cache.
    """
    session.add(to_data_access_object(source_object=circuit))
    session.commit()
    session.expunge_all()
    circuit_table = get_data_access_object_class(ProbabilisticCircuit)
    return session.scalars(select(circuit_table)).one().from_data_access_object()


# %% round trip


def test_a_loaded_circuit_has_the_variables_of_the_stored_one(
    circuit: ProbabilisticCircuit, loaded_circuit: ProbabilisticCircuit
):
    assert [variable.name for variable in loaded_circuit.variables] == [
        variable.name for variable in circuit.variables
    ]


def test_a_loaded_circuit_has_the_log_likelihoods_of_the_stored_one(
    circuit: ProbabilisticCircuit, loaded_circuit: ProbabilisticCircuit
):
    samples = circuit.sample(number_of_samples=50)
    np.testing.assert_allclose(
        loaded_circuit.log_likelihood(events=samples),
        circuit.log_likelihood(events=samples),
    )
