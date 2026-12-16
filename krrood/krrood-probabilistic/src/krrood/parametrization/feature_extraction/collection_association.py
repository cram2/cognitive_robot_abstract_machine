"""
The collection relations of a class, the concrete classes of their parts, and the
number of parts of each class, which a relational circuit models without the developer
declaring it.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, is_dataclass
from enum import StrEnum

from typing_extensions import Any

from krrood.class_diagrams.class_diagram import (
    Association,
    ClassDiagram,
    WrappedClass,
)
from krrood.class_diagrams.wrapped_field import WrappedField
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.caching import weak_key_cache
from krrood.entity_query_language.core.variable import Variable
from krrood.entity_query_language.query.match import Match
from krrood.ormatic.data_access_objects.helper import (
    get_alternative_mapping,
    get_data_access_object_class,
)
from krrood.parametrization.feature_extraction.aggregations import get_aggregation_class
from krrood.parametrization.feature_extraction.entity_features import EntityFeatures

# %% the names of the variables of a relation


class RelationVariableNamePart(StrEnum):
    """
    The fixed words in the names of the variables a relation adds to the circuit of its
    owner class.
    """

    COUNT = "_count"
    """
    Ends the name of a count of parts.
    """


# %% collection relations


@dataclass(kw_only=True, eq=False)
class CollectionAssociation(Association):
    """
    A collection association of a class, with the concrete classes of the parts its
    objects hold in it.
    """

    wrapped_field: WrappedField[Collection]
    """
    The field of the owner class that holds the parts.
    """

    part_classes: tuple[type, ...]
    """
    The concrete classes of the parts, ordered by their qualified name.
    """

    @property
    def holds_one_part(self) -> bool:
        """
        Whether the field holds a single object rather than a collection: one whose
        class has relations of its own, which makes it the one part of this relation.
        """
        return not self.wrapped_field.holds_collection

    @property
    def counted_part_classes(self) -> tuple[type, ...]:
        """
        The part classes whose number of parts is modelled: every one, unless the parts
        are of one class and the owner declares aggregation statistics of the relation,
        which then describe it.
        """
        aggregation_class = get_aggregation_class(self.source.clazz)
        if (
            len(self.part_classes) == 1
            and aggregation_class is not None
            and aggregation_class.aggregation_features_of_field(
                field_name=self.wrapped_field.name
            )
        ):
            return ()
        return self.part_classes

    def count_name(self, *, part_class: type) -> str:
        """
        :param part_class: A concrete class of the parts.
        :return: The name of the column and the variable that hold the number of parts
            of exactly that class.
        """
        return (
            f"{self.source.name}.{self.wrapped_field.name}."
            f"{part_class.__name__}{RelationVariableNamePart.COUNT}"
        )

    @property
    def count_names(self) -> list[str]:
        """
        The names of the counts of the :attr:`counted_part_classes`, in their order.
        """
        return [
            self.count_name(part_class=part_class)
            for part_class in self.counted_part_classes
        ]

    def parts_in(self, *, instance: Any) -> list[Any]:
        """
        :param instance: An object of the owner class.
        :return: The parts the relation of the object holds, in their order in it; none
            if the relation is ``None``.
        """
        value = getattr(instance, self.wrapped_field.name)
        if self.holds_one_part:
            return [] if value is None else [value]
        return list(value or [])

    def parts_of_class_in(self, *, instance: Any, part_class: type) -> list[Any]:
        """
        :param instance: An object of the owner class.
        :param part_class: A concrete class of the parts; parts of its subclasses are
            not included.
        :return: The parts of exactly that class in the relation of the object, in their
            order in it.
        """
        return [
            part
            for part in self.parts_in(instance=instance)
            if type(part) is part_class
        ]

    def part_classes_in(self, *, instance: Any) -> list[type]:
        """
        :param instance: An object of the owner class.
        :return: The concrete class of every part the relation of the object holds, in
            their order in it.
        """
        return [type(part) for part in self.parts_in(instance=instance)]

    @staticmethod
    def class_of(*, part: Any) -> type:
        """
        :param part: A part, a pattern of one, or a variable ranging over parts.
        :return: The class of the part.
        """
        return part._type_ if isinstance(part, (Match, Variable)) else type(part)

    def stated_parts_in(self, *, query: Match) -> Any:
        """
        :param query: A query of the owner class that states the relation.
        :return: What the query states for the relation: its collection of parts, or,
            for a relation of one part, a list of that part; none if it states ``None``.
        """
        stated = query._kwargs_[self.wrapped_field.name]
        if not self.holds_one_part:
            return stated
        return [] if stated is None else [stated]

    def part_classes_stated_in(self, *, query: Match) -> list[type]:
        """
        :param query: A query of the owner class that states every part of the relation.
        :return: The class of every part the query states for the relation, in order.
        """
        return [self.class_of(part=part) for part in self.stated_parts_in(query=query)]

    def counts_in(self, *, instance: Any) -> dict[str, int]:
        """
        :param instance: An object of the owner class.
        :return: The number of parts of each of the :attr:`counted_part_classes` in the
            relation of the object, keyed by the name of the count.
        """
        return self.counts_of_part_classes(
            part_classes=self.part_classes_in(instance=instance)
        )

    def counts_of_part_classes(self, *, part_classes: Sequence[type]) -> dict[str, int]:
        """
        :param part_classes: The concrete class of every part of a relation.
        :return: The number of parts of each of the :attr:`counted_part_classes` among
            them, keyed by the name of the count.
        """
        return {
            self.count_name(part_class=counted_class): sum(
                part_class is counted_class for part_class in part_classes
            )
            for counted_class in self.counted_part_classes
        }

    @classmethod
    def relations_holding_parts(
        cls,
        *,
        owner_class: type,
        instances: list[Any],
        entity_features: tuple[type[EntityFeatures], ...] = (),
        classes_being_checked: frozenset[type] = frozenset(),
    ) -> list[CollectionAssociation]:
        """
        :param owner_class: The class of the instances.
        :param instances: Objects of the class.
        :param entity_features: The entities learned by their declared features alone,
            whose fields hold no relation.
        :param classes_being_checked: The classes whose relations are being looked for
            already, which a cycle reaches again and whose single fields are not
            followed into them.
        :return: Every collection association of the class in its class diagram in
            which any of the instances holds a part, in the order the class declares
            them, and every single field whose objects hold parts of relations of their
            own, as a relation of one part; none for an entity class, which is learned
            by its features alone. A relation that is ``None`` holds none.
        """
        if (
            EntityFeatures.find_declaration(
                entity_class=owner_class, declarations=entity_features
            )
            is not None
        ):
            return []
        described_class = get_alternative_mapping(owner_class) or owner_class
        class_diagram = cls.class_diagram_of_collections(described_class)
        relations = []
        for association in class_diagram.get_outgoing_relations(clazz=described_class):
            if not isinstance(association, Association):
                continue
            if not (
                association.wrapped_field.holds_collection
                or cls.holds_objects_with_relations(
                    field_name=association.wrapped_field.name,
                    instances=instances,
                    entity_features=entity_features,
                    classes_being_checked=classes_being_checked | {owner_class},
                )
                or cls.holds_objects_more_specific_than_declared(
                    wrapped_field=association.wrapped_field,
                    instances=instances,
                    entity_features=entity_features,
                )
            ):
                continue
            relation = cls(
                source=association.source,
                target=association.target,
                wrapped_field=association.wrapped_field,
                part_classes=(),
            )
            part_classes = {
                type(part)
                for instance in instances
                for part in relation.parts_in(instance=instance)
            }
            if part_classes:
                relation.part_classes = tuple(
                    sorted(part_classes, key=lambda part_class: part_class.__qualname__)
                )
                relations.append(relation)
        return relations

    @staticmethod
    def names_of_one_part_relations(
        *, relations: list[CollectionAssociation]
    ) -> frozenset[str]:
        """
        :param relations: Relations of one class.
        :return: The fields of those that hold one part.
        """
        return frozenset(
            relation.wrapped_field.name
            for relation in relations
            if relation.holds_one_part
        )

    @staticmethod
    def holds_objects_more_specific_than_declared(
        *,
        wrapped_field: WrappedField,
        instances: list[Any],
        entity_features: tuple[type[EntityFeatures], ...],
    ) -> bool:
        """
        :param wrapped_field: A single field of the instances.
        :param instances: Objects of a class.
        :param entity_features: The entities learned by their declared features alone.
        :return: Whether the field holds, in any of the instances, an object of a strict
            subclass of the dataclass it declares, stored through an alternative mapping
            and no entity, whose class is then drawn as the class of a part.
        """
        declared_class = wrapped_field.type_endpoint
        if not is_dataclass(declared_class):
            return False
        for instance in instances:
            value = getattr(instance, wrapped_field.name)
            if (
                value is not None
                and type(value) is not declared_class
                and isinstance(value, declared_class)
                and get_alternative_mapping(type(value)) is not None
                and EntityFeatures.find_declaration(
                    entity_class=type(value), declarations=entity_features
                )
                is None
            ):
                return True
        return False

    @classmethod
    def holds_objects_with_relations(
        cls,
        *,
        field_name: str,
        instances: list[Any],
        entity_features: tuple[type[EntityFeatures], ...],
        classes_being_checked: frozenset[type],
    ) -> bool:
        """
        :param field_name: A single field of the instances.
        :param instances: Objects of a class.
        :param entity_features: The entities learned by their declared features alone.
        :param classes_being_checked: The classes whose relations are being looked for
            already.
        :return: Whether an object the field holds in any of the instances, which is a
            dataclass the database stores and of no class being checked, holds parts of
            a relation of its own.
        """
        values_by_class = {}
        for instance in instances:
            value = getattr(instance, field_name)
            if value is None:
                continue
            values_by_class.setdefault(type(value), []).append(value)
        return any(
            is_dataclass(value_class)
            and value_class not in classes_being_checked
            and get_data_access_object_class(value_class) is not None
            and cls.relations_holding_parts(
                owner_class=value_class,
                instances=class_values,
                entity_features=entity_features,
                classes_being_checked=classes_being_checked,
            )
            for value_class, class_values in values_by_class.items()
        )

    @staticmethod
    @weak_key_cache
    @called_positionally
    def class_diagram_of_collections(owner_class: type) -> ClassDiagram:
        """
        :param owner_class: A class.
        :return: The subgraph of the class diagram made of the class and the declared
            classes of its fields of dataclasses, in collections or alone.
        """
        element_classes = [
            wrapped_field.type_endpoint
            for wrapped_field in WrappedClass(clazz=owner_class).fields
            if is_dataclass(wrapped_field.type_endpoint)
        ]
        return ClassDiagram(classes=[owner_class, *element_classes])

    def __hash__(self) -> int:
        """
        Hash the relation by its field and part classes rather than by the indices of
        its classes in a class diagram, as :meth:`Association.__hash__` does.
        """
        return hash((self.wrapped_field, self.part_classes))

    def __eq__(self, other: object) -> bool:
        """
        Compare the relation by its field and part classes rather than by the indices of
        its classes in a class diagram, as :meth:`Association.__eq__` does.
        """
        if not isinstance(other, CollectionAssociation):
            return False
        return (self.wrapped_field, self.part_classes) == (
            other.wrapped_field,
            other.part_classes,
        )
