"""
The collection relations of a class, the concrete classes of their parts, and the
number of parts of each class, which a relational circuit models without the developer
declaring it.
"""

from __future__ import annotations

import collections.abc
import itertools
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
from krrood.entity_query_language.core.mapped_variable import Index
from krrood.entity_query_language.core.variable import Variable
from krrood.entity_query_language.query.match import Match
from krrood.ormatic.data_access_objects.helper import (
    get_alternative_mapping,
    get_data_access_object_class,
)
from krrood.parametrization.feature_extraction.feature_definition import (
    FeatureDefinition,
)
from krrood.random_events.set import Set
from krrood.random_events.variable import Symbolic
from krrood.utils import get_class_and_attribute_name

# %% the names of the variables of a relation


class RelationVariableNamePart(StrEnum):
    """
    The fixed words in the names of the variables a relation adds to the circuit of its
    owner class.
    """

    COUNT = "_count"
    """
    Ends the name of a count of parts or of successions of parts.
    """

    FOLLOWED_BY = "_followed_by_"
    """
    Joins the two part classes in the name of a count of successions.
    """


class EmptyPosition(StrEnum):
    """
    What a position of a relation holds when the relation has fewer parts.
    """

    PAST_THE_LAST_PART = "past the last part"
    """
    The position comes after the last part of the relation.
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
    def is_ordered(self) -> bool:
        """
        Whether the order of the parts is modelled. The declared type of the field
        decides this. A set is unordered. Every other collection is ordered, also a list
        whose order means nothing. A single part counts as ordered.
        """
        return self.holds_one_part or not issubclass(
            self.wrapped_field.container_type, collections.abc.Set
        )

    @property
    def qualified_field_name(self) -> str:
        """
        The name of the relation with that of its owner class, which begins the name of
        every variable of the relation.
        """
        return get_class_and_attribute_name(
            class_name=self.source.name, attribute_name=self.wrapped_field.name
        )

    @property
    def counted_part_classes(self) -> tuple[type, ...]:
        """
        The part classes whose number of parts is modelled: every one, unless the parts
        are of one class and the owner declares aggregation statistics of the relation,
        which then describe it.
        """
        definition = FeatureDefinition.nearest_bound_class(
            domain_class=self.source.clazz
        )
        if (
            len(self.part_classes) == 1
            and definition is not None
            and definition.aggregation_features_of_field(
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
            f"{self.qualified_field_name}."
            f"{part_class.__name__}{RelationVariableNamePart.COUNT}"
        )

    @property
    def counted_successions(self) -> list[tuple[type, type]]:
        """
        The pairs of part classes whose number of direct successions is modelled, which
        tell the orders of the parts apart: every pair of the
        :attr:`counted_part_classes` of an ordered relation of several of them.
        """
        if not self.is_ordered or len(self.counted_part_classes) < 2:
            return []
        return [
            (predecessor_class, successor_class)
            for predecessor_class in self.counted_part_classes
            for successor_class in self.counted_part_classes
        ]

    def succession_count_name(
        self, *, predecessor_class: type, successor_class: type
    ) -> str:
        """
        :param predecessor_class: The class of a part.
        :param successor_class: The class of the part directly after it.
        :return: The name of the column and the variable that hold how often a part of
            the successor class directly follows one of the predecessor class.
        """
        return (
            f"{self.qualified_field_name}."
            f"{predecessor_class.__name__}{RelationVariableNamePart.FOLLOWED_BY}"
            f"{successor_class.__name__}{RelationVariableNamePart.COUNT}"
        )

    @property
    def succession_count_names(self) -> list[str]:
        """
        The names of the counts of the :attr:`counted_successions`, in their order.
        """
        return [
            self.succession_count_name(
                predecessor_class=predecessor_class, successor_class=successor_class
            )
            for predecessor_class, successor_class in self.counted_successions
        ]

    def succession_counts_of_part_classes(
        self, *, part_classes: Sequence[type]
    ) -> dict[str, int]:
        """
        :param part_classes: The concrete class of every part of the relation, in order.
        :return: How often each of the :attr:`counted_successions` occurs among them,
            keyed by the name of its count.
        """
        successions = list(itertools.pairwise(part_classes))
        return {
            self.succession_count_name(
                predecessor_class=predecessor_class, successor_class=successor_class
            ): successions.count((predecessor_class, successor_class))
            for predecessor_class, successor_class in self.counted_successions
        }

    def succession_counts_in(self, *, instance: Any) -> dict[str, int]:
        """
        :param instance: An object of the owner class.
        :return: How often each of the :attr:`counted_successions` occurs in the
            relation of the object, keyed by the name of its count.
        """
        return self.succession_counts_of_part_classes(
            part_classes=self.part_classes_in(instance=instance)
        )

    def position_variables(self, *, maximum_number_of_parts: int) -> list[Symbolic]:
        """
        :param maximum_number_of_parts: The most parts the positions have to hold.
        :return: The variable of the class of the part at every position, in order, one
            more than the parts, so the last one is always
            :attr:`EmptyPosition.PAST_THE_LAST_PART`.
        """
        domain = Set.from_iterable(
            iterable=(*self.part_classes, EmptyPosition.PAST_THE_LAST_PART)
        )
        return [
            Symbolic(name=self.position_name(index=index), domain=domain)
            for index in range(maximum_number_of_parts + 1)
        ]

    def position_name(self, *, index: int) -> str:
        """
        :param index: The index of a position, negative for one counted from the end.
        :return: The name of the part at the position, which begins the name of every
            variable of the part.
        """
        return Index._name_of_element_(
            container_name=self.qualified_field_name, key=index
        )

    def part_name(self, *, index: int) -> str:
        """
        :param index: The index of a part of the relation.
        :return: The name of the part, which begins the name of every variable of it: its
            :meth:`position_name`, or that of the relation if it holds one part.
        """
        if self.holds_one_part:
            return self.qualified_field_name
        return self.position_name(index=index)

    def maximum_number_of_parts(self, *, instances: Sequence[Any]) -> int:
        """
        :param instances: Objects of the owner class.
        :return: The most parts any of the objects holds in the relation.
        """
        return max(
            (len(self.parts_in(instance=instance)) for instance in instances),
            default=0,
        )

    def position_variables_in(self, *, instances: Sequence[Any]) -> list[Symbolic]:
        """
        :param instances: Objects of the owner class.
        :return: The :meth:`position_variables` that hold the parts of every object.
        """
        return self.position_variables(
            maximum_number_of_parts=self.maximum_number_of_parts(instances=instances)
        )

    def position_columns_in(
        self, *, instance: Any, position_variables: Sequence[Symbolic]
    ) -> dict[str, type | EmptyPosition]:
        """
        :param instance: An object of the owner class.
        :param position_variables: The variable of every position, in order.
        :return: The class of the part at every position in the relation of the object,
            as :meth:`positions_of_part_classes` gives it, keyed by the name of the
            variable of the position.
        """
        return {
            variable.name: value
            for variable, value in self.position_values(
                part_classes=self.part_classes_in(instance=instance),
                position_variables=position_variables,
            ).items()
        }

    def structure_column_names(
        self, *, position_variables: Sequence[Symbolic]
    ) -> list[str]:
        """
        :param position_variables: The variable of every position, in order.
        :return: The names of the columns :meth:`structure_columns_in` gives, in their
            order.
        """
        return [
            *self.count_names,
            *self.succession_count_names,
            *[variable.name for variable in position_variables],
        ]

    def structure_columns_in(
        self, *, instance: Any, position_variables: Sequence[Symbolic]
    ) -> dict[str, int | type | EmptyPosition]:
        """
        :param instance: An object of the owner class.
        :param position_variables: The variable of every position, in order.
        :return: The counts of the part classes and of their successions in the relation
            of the object, and the class of the part at every position, keyed by the
            names of their variables.
        """
        return {
            **self.counts_in(instance=instance),
            **self.succession_counts_in(instance=instance),
            **self.position_columns_in(
                instance=instance, position_variables=position_variables
            ),
        }

    def positions_of_part_classes(
        self, *, part_classes: Sequence[type], number_of_positions: int
    ) -> list[type | EmptyPosition]:
        """
        :param part_classes: The concrete class of every part of the relation, in order;
            at most as many as there are positions.
        :param number_of_positions: How many positions to fill.
        :return: The class at every position, followed by
            :attr:`EmptyPosition.PAST_THE_LAST_PART`; the classes of an unordered
            relation come in the order of :attr:`part_classes`, since its order carries
            no meaning.
        """
        if not self.is_ordered:
            part_classes = sorted(part_classes, key=self.part_classes.index)
        return [
            *part_classes,
            *[EmptyPosition.PAST_THE_LAST_PART]
            * (number_of_positions - len(part_classes)),
        ]

    def position_values(
        self, *, part_classes: Sequence[type], position_variables: Sequence[Symbolic]
    ) -> dict[Symbolic, type | EmptyPosition]:
        """
        :param part_classes: The concrete class of every part of the relation, in order;
            at most as many as there are positions.
        :param position_variables: The variable of every position, in order.
        :return: The value of every position variable, as
            :meth:`positions_of_part_classes` gives it.
        """
        return dict(
            zip(
                position_variables,
                self.positions_of_part_classes(
                    part_classes=part_classes,
                    number_of_positions=len(position_variables),
                ),
            )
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
    def concrete_part_class(*, part: Any) -> type:
        """
        :param part: A part, a pattern of one, or a variable ranging over parts.
        :return: The class of the part.
        """
        return part._type_ if isinstance(part, (Match, Variable)) else type(part)

    def value_stated_in(self, *, query: Match) -> Any:
        """
        :param query: A query of the owner class whose unstated fields are generated.
        :return: What the query states for the relation, or the value the relation keeps
            if the query does not state it; ``...`` if its factory does not take it.
        """
        field_name = self.wrapped_field.name
        if field_name in query._kwargs_:
            return query._kwargs_[field_name]
        if field_name not in query._factory_parameters_:
            return ...
        return query._factory_parameters_[field_name].unset_value

    def is_left_open_in(self, *, query: Match) -> bool:
        """
        :param query: A query of the owner class, as :meth:`value_stated_in` takes it.
        :return: Whether the query allows other parts than those it states.
        """
        value = self.value_stated_in(query=query)
        return value is ... or (
            not self.holds_one_part and any(part is ... for part in value or ())
        )

    def stated_parts_in(self, *, query: Match) -> Any:
        """
        :param query: A query of the owner class that states the relation or leaves it at
            its default.
        :return: What the query states for the relation: its collection of parts, or,
            for a relation of one part, a list of that part; none if it states ``None``.
        """
        stated = self.value_stated_in(query=query)
        if not self.holds_one_part:
            return stated or []
        return [] if stated is None else [stated]

    def part_classes_stated_in(self, *, query: Match) -> list[type]:
        """
        :param query: A query of the owner class that states every part of the relation.
        :return: The class of every part the query states for the relation, in order.
        """
        return [
            self.concrete_part_class(part=part)
            for part in self.stated_parts_in(query=query)
        ]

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
        classes_being_checked: frozenset[type] = frozenset(),
    ) -> list[CollectionAssociation]:
        """
        :param owner_class: The class of the instances.
        :param instances: Objects of the class.
        :param classes_being_checked: The classes whose relations are being looked for
            already, which a cycle reaches again and whose single fields are not
            followed into them.
        :return: Every collection association of the class in its class diagram in
            which any of the instances holds a part, in the order the class declares
            them, and every single field whose objects hold parts of relations of their
            own, as a relation of one part; none of a field the class's
            :class:`~krrood.parametrization.feature_extraction.feature_definition.FeatureDefinition`
            excludes. A relation that is ``None`` holds none.
        """
        excluded_field_names = FeatureDefinition.field_names_excluded_of(
            described_class=owner_class
        )
        described_class = get_alternative_mapping(owner_class) or owner_class
        class_diagram = cls.class_diagram_of_collections(described_class)
        relations = []
        for association in class_diagram.get_outgoing_relations(clazz=described_class):
            if (
                not isinstance(association, Association)
                or association.wrapped_field.name in excluded_field_names
            ):
                continue
            if not (
                association.wrapped_field.holds_collection
                or cls.holds_objects_with_relations(
                    field_name=association.wrapped_field.name,
                    instances=instances,
                    classes_being_checked=classes_being_checked | {owner_class},
                )
                or cls.holds_objects_more_specific_than_declared(
                    wrapped_field=association.wrapped_field,
                    instances=instances,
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
    ) -> bool:
        """
        :param wrapped_field: A single field of the instances.
        :param instances: Objects of a class.
        :return: Whether the field holds, in any of the instances, an object of a strict
            subclass of the dataclass it declares, stored through an alternative
            mapping, whose class is then drawn as the class of a part.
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
            ):
                return True
        return False

    @classmethod
    def holds_objects_with_relations(
        cls,
        *,
        field_name: str,
        instances: list[Any],
        classes_being_checked: frozenset[type],
    ) -> bool:
        """
        :param field_name: A single field of the instances.
        :param instances: Objects of a class.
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
