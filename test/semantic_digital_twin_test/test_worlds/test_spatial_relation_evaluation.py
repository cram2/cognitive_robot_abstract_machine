"""
Tests that evaluating a spatial relation answers it without changing it.
"""

from __future__ import annotations

import pytest

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.reasoning.predicates import (
    Above,
    Behind,
    Below,
    InFrontOf,
    LeftOf,
    RightOf,
    ViewDependentSpatialRelation,
)

# %% evaluating a relation


@pytest.mark.parametrize("relation", [LeftOf, RightOf, Above, Below, Behind, InFrontOf])
def test_evaluating_a_relation_leaves_no_answer_behind_on_it(
    relation: type[ViewDependentSpatialRelation],
):
    """
    The answer is only returned, for whichever answer a relation gives.
    """
    for coordinate in (1.0, -1.0):
        evaluated = relation(
            point=Point3Dimensional(x=coordinate, y=coordinate, z=coordinate),
            other=Point3Dimensional(x=0.0, y=0.0, z=0.0),
            point_of_view=HomogeneousTransformationMatrix3Dimensional(),
        )
        attributes_before = dict(vars(evaluated))
        evaluated()

        assert vars(evaluated) == attributes_before
