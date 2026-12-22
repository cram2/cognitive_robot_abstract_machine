"""
The fields of domain classes that a model learns.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import sqlalchemy

from krrood.ormatic.data_access_objects.helper import (
    get_alternative_mapping,
    get_data_access_object_class,
)
from krrood.ormatic.data_access_objects.relationships import (
    CollectionRelationship,
    SingleRelationship,
)
from krrood.ormatic.data_access_objects.schema import get_dao_schema
from krrood.ormatic.exceptions import NoDAOFoundForTypeError
from krrood.parametrization.feature_extraction.feature_definition import (
    FeatureDefinition,
)

# %% learned fields


@dataclass(kw_only=True)
class LearnedFields:
    """
    The stored fields of a class that are learned, over every table its objects are
    stored in.
    """

    columns: list[sqlalchemy.Column]
    """
    The columns of the scalar fields.
    """

    single_relationships: list[SingleRelationship]
    """
    The relationships of the fields holding one object.
    """

    collection_relationships: list[CollectionRelationship]
    """
    The relationships of the fields holding a collection of objects.
    """

    @classmethod
    def from_domain_class(
        cls,
        *,
        domain_class: type,
        field_names_learned_elsewhere: frozenset[str] = frozenset(),
    ) -> LearnedFields:
        """
        :param domain_class: A class of domain objects.
        :param field_names_learned_elsewhere: The fields to leave out besides those its
            :class:`FeatureDefinition` excludes.
        :return: The learned fields of the class; of a class stored through an
            alternative mapping, only fields of the mapping are learned.
        :raises NoDAOFoundForTypeError: If the class is not mapped.
        """
        data_access_object_class = get_data_access_object_class(domain_class)
        if data_access_object_class is None:
            raise NoDAOFoundForTypeError(obj=domain_class)
        schemas = get_dao_schema(data_access_object_class).schemas_of_all_tables
        left_out = field_names_learned_elsewhere | (
            FeatureDefinition.field_names_excluded_of(described_class=domain_class)
        )
        mapping = get_alternative_mapping(domain_class)
        if mapping is not None:
            mapped_names = {field_.name for field_ in fields(mapping)}
            left_out |= {
                name
                for schema in schemas
                for name in (
                    *schema.data_column_names,
                    *(relationship.key for relationship in schema.single_relationships),
                    *(
                        relationship.key
                        for relationship in schema.collection_relationships
                    ),
                )
                if name not in mapped_names
            }
        return cls(
            columns=[
                column
                for schema in schemas
                for column in schema.data_columns
                if column.name not in left_out
            ],
            single_relationships=[
                relationship
                for schema in schemas
                for relationship in schema.single_relationships
                if relationship.key not in left_out
            ],
            collection_relationships=[
                relationship
                for schema in schemas
                for relationship in schema.collection_relationships
                if relationship.key not in left_out
            ],
        )
