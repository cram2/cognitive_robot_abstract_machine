"""
Tests of the names of world entities.
"""

from __future__ import annotations

from krrood.symbol_graph.symbol_graph import SymbolGraph
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName

# %% names and the symbol graph


def test_a_name_is_not_kept_in_the_symbol_graph():
    """
    Creating a name leaves the symbol graph as it is, so names cost it no memory.
    """
    instances_before = len(SymbolGraph().wrapped_instances)

    name = PrefixedName(name="handle", prefix="door")

    assert SymbolGraph().get_wrapped_instance(instance=name) is None
    assert len(SymbolGraph().wrapped_instances) == instances_before
