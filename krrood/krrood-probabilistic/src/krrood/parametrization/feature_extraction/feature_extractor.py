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
from krrood.parametrization.feature_extraction.feature_definition import (
    FeatureDefinition,
)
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
class ReachedObject:
    """
    An object reached while features are extracted.

    The objects are held, not only their ids: a property may build the object it
    returns, which would be freed after its visit and hand its id to a later object.
    """

    instance: Any
    """
    The object.
    """

    symbolic: Variable | MappedVariable
    """
    The symbolic variable that stands for the object.
    """

    objects_above: dict[int, Any]
    """
    The objects on the path that leads to this one, by their id.
    """

    visited_objects: dict[int, Any]
    """
    The objects visited already, by their id, shared with the objects below.
    """

    def enter(self, *, starts_own_visit: bool) -> bool:
        """
        Mark the object as visited.

        :param starts_own_visit: Whether the object is learned at every reference to it,
            with all it leads to, rather than at the first one only.
        :return: Whether it has to be visited, which an object that leads back to itself
            never is again.
        """
        if starts_own_visit:
            self.visited_objects = dict(self.objects_above)
        if id(self.instance) in self.visited_objects:
            return False
        self.visited_objects[id(self.instance)] = self.instance
        return True

    def object_below(self, *, instance: Any, field_name: str) -> ReachedObject:
        """
        :param instance: The object a field of this one holds.
        :param field_name: The name of the field.
        :return: That object as reached through this one.
        """
        return ReachedObject(
            instance=instance,
            symbolic=getattr(self.symbolic, field_name),
            objects_above={**self.objects_above, id(self.instance): self.instance},
            visited_objects=self.visited_objects,
        )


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
        relation_field_names: frozenset[str] = frozenset(),
    ) -> FeatureExtractor:
        """
        Create a new feature extractor from the given instances.

        Exchangeable parts whose domain class has no aggregation statistic in its :class:`~krrood.parametrization.feature_extraction.feature_definition.FeatureDefinition`
        are silently skipped; the remaining scalar and unique-part features are still extracted.

        :param instances: The instances to create the feature extractor from.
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
        relation_field_names: frozenset[str],
    ) -> ExtractedFeatures:
        """
        Traverses the object graph breadth-first and collects all features.

        An object whose class has a feature definition is learned at every reference to
        it.

        :param example_instance: A representative instance that defines the schema.
        :param symbolic_root: The root symbolic variable for the traversal.
        :param relation_field_names: The single fields of the example instance that are
            not followed.
        :return: The discovered scalar features and per-relation aggregation features.
        """
        result = []
        exchangeable_features = defaultdict(list)
        queue = deque()
        queue.append(
            ReachedObject(
                instance=example_instance,
                symbolic=symbolic_root,
                objects_above={},
                visited_objects={},
            )
        )

        while queue:
            reached = queue.popleft()
            current_instance = reached.instance
            definition = FeatureDefinition.class_for(
                domain_class=type(current_instance)
            )
            if not reached.enter(starts_own_visit=definition is not None):
                continue

            if definition is not None:
                result.extend(
                    definition.symbolic_additional_features(
                        symbolic_object=reached.symbolic
                    )
                )
            excluded_field_names = FeatureDefinition.field_names_excluded_of(
                described_class=type(current_instance)
            )
            if current_instance is example_instance:
                excluded_relation_names = excluded_field_names | relation_field_names
            else:
                excluded_relation_names = excluded_field_names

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
                        symbolic_root=reached.symbolic,
                        data_access_object_class=table_class,
                        column_names=tuple(
                            name
                            for name in schema.data_column_names
                            if name not in excluded_field_names
                            and (
                                stored_field_names is None or name in stored_field_names
                            )
                        ),
                    )
                )
                exchangeable_features.update(
                    FeatureExtractor._process_many_to_many(
                        current_instance=current_instance,
                        relationships=tuple(
                            relationship
                            for relationship in schema.collection_relationships
                            if relationship.key not in excluded_field_names
                            and (
                                stored_field_names is None
                                or relationship.key in stored_field_names
                            )
                        ),
                    )
                )
                queue.extend(
                    FeatureExtractor._process_many_to_one(
                        reached=reached,
                        relationships=tuple(
                            relationship
                            for relationship in schema.single_relationships
                            if relationship.key not in excluded_relation_names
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
        reached: ReachedObject,
        relationships: tuple[SingleRelationship, ...],
    ) -> list[ReachedObject]:
        """
        :param reached: The object whose single-valued relations are followed.
        :param relationships: Single-valued relationships of the object's schema.
        :return: The objects the relations hold, without those that are ``None``.
        """
        return [
            reached.object_below(instance=value, field_name=relationship.key)
            for relationship in relationships
            if (value := getattr(reached.instance, relationship.key)) is not None
        ]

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
        definition = FeatureDefinition.class_for(domain_class=type(current_instance))
        if definition is None:
            return result

        for relationship in relationships:
            if not getattr(current_instance, relationship.key):
                continue
            result[relationship.key].extend(
                definition.symbolic_features_of_field(field_name=relationship.key)
            )

        return result

    def apply_mapping(self, *, instance: Any) -> list[Any]:
        """
        Extracts the mapped values for each feature from the given instance.

        :param instance: The instance to extract features from.
        :return: A list of mapped values.
        """
        aggregation_features = self.aggregation_features
        result = []
        definition_of_instance = (
            FeatureDefinition.class_for(domain_class=type(instance)).from_instance(
                instance=instance
            )
            if aggregation_features
            else None
        )
        reached_values = {}
        for feature in self.features:
            if feature in aggregation_features:
                result.append(
                    feature.apply_mapping_on_external_root(
                        instance=definition_of_instance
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
