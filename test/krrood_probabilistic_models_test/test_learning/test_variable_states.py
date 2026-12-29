"""
Tests of the states the variables of rows are split into.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest

from krrood.probabilistic_models.learning.structure.variable_states import (
    LeafLayerType,
    StateDiscretization,
)


# %% leaf layers


@pytest.mark.parametrize("variable_index", [0, 1])
def test_leaf_layer_holds_the_leaf_of_every_state_in_the_bound_layer_type(
    mixed_rows, mixed_variables, variable_index
):
    """
    Over a continuous and a symbolic variable, the leaf layer of the states is of the
    layer type the kind of states binds, and node ``i`` is the leaf of state ``i``.
    """
    variable_states = StateDiscretization(
        number_of_intervals=4
    ).variable_states_of_training_rows(variables=mixed_variables, data=mixed_rows)[
        variable_index
    ]
    states = np.arange(variable_states.number_of_states)[::-1]

    layer = variable_states.leaf_layer(variable_index=variable_index, states=states)

    assert type(layer) is variable_states.get_type_of_generic_parameter(
        parameter=LeafLayerType
    )
    assert layer.node_distributions(variables=mixed_variables) == [
        variable_states.leaf_distribution(state=state) for state in states.tolist()
    ]
