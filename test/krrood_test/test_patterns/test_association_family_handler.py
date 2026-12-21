from krrood.class_diagrams.class_diagram import HasAssociatedObject
from krrood.entity_query_language.core.mapped_variable import (
    AssociationMapping,
    DerivedAssociationValue,
    TakenRole,
)
from krrood.patterns.dataclass_association_with_delegation import (
    DataclassAssociationWithDelegation,
)
from krrood.patterns.role import HasRoleTaker, Role

from ..dataset.derived_summaries import AnimalSummary
from ..dataset.narrowed_role_fields import LoadedPallet

# %% the family a handler binds


def test_a_handler_that_binds_no_family_handles_every_association_class():
    assert (
        HasAssociatedObject.handled_association_family
        is DataclassAssociationWithDelegation
    )


def test_a_handler_handles_the_family_it_binds():
    assert HasRoleTaker.handled_association_family is Role


# %% the handler of an association class


def test_a_role_is_handled_by_the_handler_of_roles():
    assert (
        HasAssociatedObject.handler_of_association_class(association_class=LoadedPallet)
        is HasRoleTaker
    )
    assert (
        AssociationMapping.handler_of_association_class(association_class=LoadedPallet)
        is TakenRole
    )


def test_a_derived_association_is_handled_by_the_handler_of_its_nearest_family():
    assert (
        HasAssociatedObject.handler_of_association_class(
            association_class=AnimalSummary
        )
        is HasAssociatedObject
    )
    assert (
        AssociationMapping.handler_of_association_class(association_class=AnimalSummary)
        is DerivedAssociationValue
    )
