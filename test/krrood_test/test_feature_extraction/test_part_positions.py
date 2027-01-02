"""
Positions of parts in relations whose parts are of known classes.
"""

import pytest

from krrood.probabilistic_models.probabilistic_circuit.relational.structures.part_positions import (
    PartClasses,
    PartPosition,
)

from ..dataset.ordered_and_unordered_parts import Dessert, Starter

# %% parts a structure lacks


@pytest.mark.parametrize(
    "relation_name, index, is_lacking",
    [
        ("courses", 1, False),
        ("courses", 2, True),
        ("courses", -2, False),
        ("courses", -3, True),
        ("drinks", 0, False),
    ],
)
def test_lacks_part_at_positions_beyond_the_parts(relation_name, index, is_lacking):
    """
    A relation lacks the parts beyond its number of parts, counted from either end; a
    relation whose classes are not given lacks none.
    """
    part_classes = PartClasses(courses=[Starter, Dessert])
    position = PartPosition(relation_name=relation_name, index=index)
    assert part_classes.lacks_part(position=position) is is_lacking
