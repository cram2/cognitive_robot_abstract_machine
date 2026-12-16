"""
The extraction of symbolic features from the object graphs of domain classes.
"""

from __future__ import annotations

import enum
import itertools
from collections import defaultdict, deque
from dataclasses import dataclass, fields

import pandas as pd
import sqlalchemy
from typing_extensions import Any, get_args, get_origin

from krrood.class_diagrams.utils import get_type_hints_of_object
from krrood.entity_query_language.core.mapped_variable import MappedVariable
from krrood.entity_query_language.core.variable import Variable
from krrood.entity_query_language.factories import variable
from krrood.ormatic.data_access_objects.dao import DataAccessObject
from krrood.ormatic.data_access_objects.relationships import (
    CollectionRelationship,
    SingleRelationship,
)
from krrood.ormatic.data_access_objects.schema import get_dao_schema
from krrood.ormatic.data_access_objects.helper import (
    get_alternative_mapping,
    get_data_access_object_class,
)
from krrood.ormatic.exceptions import NoDAOFoundForTypeError
from krrood.ormatic.utils import get_python_type_from_sqlalchemy_column
from krrood.parametrization.feature_extraction.aggregations import get_aggregation_class
from krrood.parametrization.feature_extraction.entity_features import EntityFeatures
from krrood.parametrization.feature_extraction.exceptions import (
    NoInstancesProvidedError,
    UnsupportedFeatureTypeError,
)
from krrood.symbolic_math.symbolic_math import SymbolicMathType
from krrood.random_events.variable import compatible_types


@dataclass(kw_only=True)
class ExtractedFeatures:
    """
    The result of traversing an object graph for features.
    """

    features: list[MappedVariable]
    """
    Symbolic variables for every extractable feature, in traversal order.
    """

    exchangeable_features: dict[str, list[MappedVariable]]
    """
    Mapping from each exchangeable-part field name to its aggregation variables.
    """


@dataclass(kw_only=True)
class FeatureExtractor:
    """
    Extracts symbolic features from domain objects, including scalar attributes, unique-
    part sub-trees, and aggregation statistics over exchangeable parts.

    The objects are read as they are. Which of their attributes are scalar features,
    unique parts or exchangeable parts is taken from the data access object class of
    their type, so no object has to be converted.

    Prefer ``FeatureExtractor.from_instances`` for construction; the direct constructor
    receives an already-built :class:`ExtractedFeatures`.
    """

    extracted_features: ExtractedFeatures
    """
    The discovered features produced by traversing the object graph.
    """

    @property
    def features(self) -> list[MappedVariable]:
        """
        Symbolic variables representing every extractable feature, in traversal order.
        """
        return self.extracted_features.features

    @property
    def exchangeable_features(self) -> dict[str, list[MappedVariable]]:
        """
        Mapping from each exchangeable-part field name to its aggregation variables.
        """
        return self.extracted_features.exchangeable_features

    @property
    def aggregation_features(self) -> set[MappedVariable]:
        """
        :return: The aggregation variables of all exchangeable parts, flattened into one set.
        """
        return set(itertools.chain.from_iterable(self.exchangeable_features.values()))

    @classmethod
    def from_instances(
        cls,
        *,
        instances: list[Any],
        entity_features: tuple[type[EntityFeatures], ...] = (),
        relation_field_names: frozenset[str] = frozenset(),
    ) -> FeatureExtractor:
        """
        Create a new feature extractor from the given instances.

        Exchangeable parts whose domain class has no :class:`~krrood.parametrization.feature_extraction.aggregations.AggregationStatistic`
        are silently skipped; the remaining scalar and unique-part features are still extracted.

        :param instances: The instances to create the feature extractor from.
        :param entity_features: The entities to learn by their declared features alone,
            the instances themselves included.
        :param relation_field_names: The single fields of the instances that hold the
            part of a relation, which the relation's template learns instead.
        :return: A new feature extractor.
        :raises NoInstancesProvidedError: If ``instances`` is empty.
        """
        if not instances:
            raise NoInstancesProvidedError()

        first_instance = instances[0]
        root = variable(type(first_instance), [])
        extracted = cls._extract_features(
            example_instance=first_instance,
            symbolic_root=root,
            entity_features=entity_features,
            relation_field_names=relation_field_names,
        )
        return cls(extracted_features=extracted)

    @staticmethod
    def stored_field_names(*, instance: Any) -> frozenset[str] | None:
        """
        :param instance: A domain object.
        :return: The fields of the alternative mapping its class is stored through,
            which are what is learned of it, rather than the tables its bases share;
            ``None`` for a class stored as it is.
        """
        mapping = get_alternative_mapping(type(instance))
        if mapping is None:
            return None
        return frozenset(field_.name for field_ in fields(mapping))

    @staticmethod
    def _data_access_object_class_of(*, instance: Any) -> type[DataAccessObject]:
        """
        :param instance: A domain object.
        :return: The data access object class that describes the attributes of its type.
        :raises NoDAOFoundForTypeError: If the type of the instance is not mapped.
        """
        data_access_object_class = get_data_access_object_class(type(instance))
        if data_access_object_class is None:
            raise NoDAOFoundForTypeError(obj=type(instance))
        return data_access_object_class

    @staticmethod
    def _extract_features(
        *,
        example_instance: Any,
        symbolic_root: Variable,
        entity_features: tuple[type[EntityFeatures], ...],
        relation_field_names: frozenset[str],
    ) -> ExtractedFeatures:
        """
        Traverses the object graph breadth-first and collects all features.

        :param example_instance: A representative instance that defines the schema.
        :param symbolic_root: The root symbolic variable for the traversal.
        :param entity_features: The entities to learn by their declared features alone.
        :param relation_field_names: The single fields of the example instance that are
            not followed.
        :return: The discovered scalar features and per-relation aggregation features.
        """
        result = []
        # A property may build the object it returns, which would be freed after its
        # visit and hand its id to a later object. Holding the visited objects keeps
        # their ids theirs.
        seen = {}
        exchangeable_features = defaultdict(list)
        queue = deque()
        queue.append((example_instance, symbolic_root))

        while queue:
            current_instance, current_symbolic = queue.popleft()

            # An entity stops the traversal, so it is learned at every reference to it.
            declaration = EntityFeatures.find_declaration(
                entity_class=type(current_instance), declarations=entity_features
            )
            if declaration is not None:
                result.extend(
                    declaration.symbolic_features(symbolic_entity=current_symbolic)
                )
                continue

            if id(current_instance) in seen:
                continue
            seen[id(current_instance)] = current_instance

            data_access_object_class = FeatureExtractor._data_access_object_class_of(
                instance=current_instance
            )
            stored_field_names = FeatureExtractor.stored_field_names(
                instance=current_instance
            )
            # The fields of secondary bases are stored in parts, not in the DAO itself.
            for table_class in (
                data_access_object_class,
                *get_dao_schema(data_access_object_class).part_classes,
            ):
                schema = get_dao_schema(table_class)
                result.extend(
                    FeatureExtractor._process_attributes(
                        instance=current_instance,
                        symbolic_root=current_symbolic,
                        data_access_object_class=table_class,
                        column_names=tuple(
                            name
                            for name in schema.data_column_names
                            if stored_field_names is None or name in stored_field_names
                        ),
                    )
                )
                exchangeable_features.update(
                    FeatureExtractor._process_many_to_many(
                        current_instance=current_instance,
                        relationships=tuple(
                            relationship
                            for relationship in schema.collection_relationships
                            if stored_field_names is None
                            or relationship.key in stored_field_names
                        ),
                    )
                )
                queue.extend(
                    FeatureExtractor._process_many_to_one(
                        instance=current_instance,
                        symbolic_root=current_symbolic,
                        relationships=tuple(
                            relationship
                            for relationship in schema.single_relationships
                            if (
                                current_instance is not example_instance
                                or relationship.key not in relation_field_names
                            )
                            and (
                                stored_field_names is None
                                or relationship.key in stored_field_names
                            )
                        ),
                    )
                )

        result.extend(itertools.chain.from_iterable(exchangeable_features.values()))
        return ExtractedFeatures(
            features=result, exchangeable_features=exchangeable_features
        )

    @staticmethod
    def _process_attributes(
        *,
        instance: Any,
        symbolic_root: Variable,
        data_access_object_class: type[DataAccessObject],
        column_names: tuple[str, ...],
    ) -> list[MappedVariable]:
        """
        Collects symbolic variables for all scalar data columns of ``instance``.

        Columns whose value is not a compatible primitive type are skipped.
        :param instance: The domain object to inspect.
        :param symbolic_root: The symbolic variable rooted at ``instance``.
        :param data_access_object_class: The data access object class of the instance's
            type.
        :param column_names: Names of the scalar data columns of the instance's schema.
        :return: One typed ``MappedVariable`` per compatible scalar attribute.
        """
        mapper = sqlalchemy.inspection.inspect(data_access_object_class)
        column_by_name = {column.name: column for column in mapper.columns}
        result = []
        for name in column_names:
            column = column_by_name[name]
            value = FeatureExtractor._as_feature_value(
                value=getattr(instance, column.key),
                type_=get_python_type_from_sqlalchemy_column(column),
            )

            if not isinstance(value, (*compatible_types, type)):
                continue

            symbolic_attribute = getattr(symbolic_root, column.name)
            symbolic_attribute._type_ = FeatureExtractor._type_of_column_value(
                column=column,
                value=value,
                owner=get_alternative_mapping(type(instance)) or type(instance),
            )
            result.append(symbolic_attribute)
        return result

    @staticmethod
    def _as_feature_value(*, value: Any, type_: type) -> Any:
        """
        The value as a feature holds it.

        A domain object may hold a number as a constant symbolic expression where its
        column holds the number itself, so such an expression is evaluated.

        :param value: The value read from a domain object.
        :param type_: The type the feature of that value ranges over.
        :return: The value as ``type_`` if it is a constant symbolic expression of a
            number, otherwise the value unchanged.
        """
        if (
            isinstance(value, SymbolicMathType)
            and type_ in (int, float, bool)
            and value.is_constant()
        ):
            return type_(value)
        return value

    @staticmethod
    def _type_of_column_value(
        *, column: sqlalchemy.Column, value: Any, owner: type
    ) -> type:
        """
        The python type of what a column holds.

        A column storing enum members says only :class:`enum.Enum`, so the value says
        which enum it is; a column storing classes says only :class:`type`, so the
        owner's field hint, such as ``type[Base]``, says which classes it may hold.

        :param column: The column the value was read from.
        :param value: The value read from it.
        :param owner: The class whose field the column stores.
        :return: The type a variable over this column ranges over.
        """
        column_type = get_python_type_from_sqlalchemy_column(column)
        if column_type is enum.Enum:
            return type(value)
        if column_type is type:
            hint = get_type_hints_of_object(owner)[column.key]
            class_hints = [
                member for member in get_args(hint) if get_origin(member) is type
            ]
            return class_hints[0] if len(class_hints) == 1 else hint
        return column_type

    @staticmethod
    def _process_many_to_one(
        *,
        instance: Any,
        symbolic_root: Variable,
        relationships: tuple[SingleRelationship, ...],
    ) -> deque[Any]:
        """
        Enqueues non-null single-valued relations for further BFS traversal.

        :param instance: The domain object to inspect.
        :param symbolic_root: The symbolic variable rooted at ``instance``.
        :param relationships: Single-valued relationships of the instance's schema.
        :return:``(child_instance, child_symbolic)`` pairs ready for BFS expansion.
        """
        queue = deque()
        for relationship in relationships:
            value = getattr(instance, relationship.key)

            if value is None:
                continue

            queue.append((value, getattr(symbolic_root, relationship.key)))
        return queue

    @staticmethod
    def _process_many_to_many(
        *,
        current_instance: Any,
        relationships: tuple[CollectionRelationship, ...],
    ) -> dict[str, list[MappedVariable]]:
        """
        Collects aggregation statistic variables for all collection-valued relations of
        ``current_instance``.

        :param current_instance: The domain object to inspect.
        :param relationships: Collection-valued relationships of the instance's schema.
        :return: A mapping from each collection field name to its aggregation variables.
        """
        result = defaultdict(list)
        aggregation_cls = get_aggregation_class(type(current_instance))
        if aggregation_cls is None:
            return result

        for relationship in relationships:
            if not getattr(current_instance, relationship.key):
                continue
            aggregation_instance = aggregation_cls(
                role_taker=current_instance, field_name=relationship.key
            )
            for feature in aggregation_instance.symbolic_aggregation_features():
                result[relationship.key].append(feature)

        return result

    def apply_mapping(self, *, instance: Any) -> list[Any]:
        """
        Extracts the mapped values for each feature from the given instance.

        :param instance: The instance to extract features from.
        :return: A list of mapped values.
        """
        aggregation_features = self.aggregation_features
        result = []
        aggregation_cls = get_aggregation_class(type(instance))
        aggregation_instance = (
            aggregation_cls(role_taker=instance)
            if aggregation_cls is not None
            else None
        )
        reached_values = {}
        for feature in self.features:
            if feature in aggregation_features:
                result.append(
                    feature.apply_mapping_on_external_root(
                        instance=aggregation_instance
                    )
                )
            else:
                result.append(
                    self._as_feature_value(
                        value=feature.apply_mapping_on_external_root(
                            instance=instance, reached_values=reached_values
                        ),
                        type_=feature._type_,
                    )
                )
        return result

    def create_dataframe(self, *, instances: list[Any]) -> pd.DataFrame:
        """
        Create a dataframe from the given instances.

        :param instances: The instances to create the dataframe from.
        :return: A dataframe containing the mapped values for each feature.
        """
        result = [self.apply_mapping(instance=instance) for instance in instances]
        features_names = [feature._name_ for feature in self.features]
        return pd.DataFrame(columns=features_names, data=result)

    def hold_enumeration_members(
        self, *, df: pd.DataFrame, column_names: list[str]
    ) -> None:
        """
        Make every column of a feature of an enumeration hold its members, also of an
        enumeration whose members are numbers, which the frame would store as numbers; a
        missing value stays missing.

        :param df: A dataframe of rows of the features.
        :param column_names: The column of every feature, in the order of
            :attr:`features`.
        """
        for feature, column in zip(self.features, column_names):
            if isinstance(feature._type_, enum.EnumType):
                df[column] = pd.Series(
                    [
                        value if pd.isna(value) else feature._type_(value)
                        for value in df[column]
                    ],
                    index=df.index,
                    dtype=object,
                )

    def preprocess_dataframe(self, *, df: pd.DataFrame) -> pd.DataFrame:
        """
        Check the dataframe's columns can be fitted on.

        An enum column holds its members (:meth:`hold_enumeration_members`) and a
        boolean column is left as it is, so either becomes a ``Symbolic`` variable over
        the values a query conditions on.

        :param df: The dataframe to preprocess.
        :return: The dataframe in a JPT compatible format.
        :raises UnsupportedFeatureTypeError: If a column's type cannot be fitted on.
        """
        self.hold_enumeration_members(df=df, column_names=list(df.columns))
        feature_map = dict(zip(df.columns, self.features))
        for column in df.columns:
            feature = feature_map[column]
            if isinstance(feature._type_, enum.EnumType) or (
                get_origin(feature._type_) is type
            ):
                continue
            if feature._type_ not in compatible_types and feature._type_ is not None:
                raise UnsupportedFeatureTypeError(
                    feature_type=feature._type_, column_name=column
                )
        return df
