"""
The exchangeable relations of a class, the concrete classes of their parts, and the
number of parts of each class, which a relational circuit models without the developer
declaring it.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Any

from krrood.ormatic.data_access_objects.helper import get_data_access_object_class
from krrood.ormatic.data_access_objects.schema import get_dao_schema
from krrood.parametrization.feature_extraction.aggregations import get_aggregation_class


@dataclass(kw_only=True, frozen=True)
class RelationOfClass:
    """
    A collection relation that the objects of a class hold.
    """

    owner_class: type
    """
    The class whose objects hold the relation.
    """

    relation_name: str
    """
    The field name of the relation.
    """

    def parts_in(self, *, instance: Any) -> list[Any]:
        """
        :param instance: An object of :attr:`owner_class`.
        :return: The parts the relation of the object holds, in their order in it; none
            if the relation is ``None``.
        """
        return list(getattr(instance, self.relation_name) or [])


@dataclass(kw_only=True, frozen=True)
class PartClassCount(RelationOfClass):
    """
    The number of parts of exactly one concrete class in one relation of an object.
    """

    part_class: type
    """
    The concrete class of the parts counted.

    Parts of its subclasses are not counted.
    """

    @property
    def name(self) -> str:
        """
        The name of the column and the variable that hold the count.
        """
        return f"{self.owner_class.__name__}.{self.relation_name}.{self.part_class.__name__}_count"

    def counted_parts(self, *, instance: Any) -> list[Any]:
        """
        :param instance: An object of :attr:`owner_class`.
        :return: The parts of exactly :attr:`part_class` in the relation of the object,
            in their order in it.
        """
        return [
            part
            for part in self.parts_in(instance=instance)
            if type(part) is self.part_class
        ]

    def value_in(self, *, instance: Any) -> int:
        """
        :param instance: An object of :attr:`owner_class`.
        :return: How many parts of exactly :attr:`part_class` the relation of the object
            holds.
        """
        return len(self.counted_parts(instance=instance))


@dataclass(kw_only=True, frozen=True)
class ExchangeableRelation(RelationOfClass):
    """
    A collection relation of a class, with the concrete classes of the parts its objects
    hold in it.
    """

    part_classes: tuple[type, ...]
    """
    The concrete classes of the parts, ordered by their qualified name.
    """

    @property
    def part_class_counts(self) -> list[PartClassCount]:
        """
        The counts of the parts of every class, unless the parts are of one class and
        the owner declares aggregation statistics of the relation, which then describe
        it.
        """
        aggregation_class = get_aggregation_class(self.owner_class)
        if (
            len(self.part_classes) == 1
            and aggregation_class is not None
            and aggregation_class.aggregation_features_of_field(
                field_name=self.relation_name
            )
        ):
            return []
        return [
            PartClassCount(
                owner_class=self.owner_class,
                relation_name=self.relation_name,
                part_class=part_class,
            )
            for part_class in self.part_classes
        ]

    @classmethod
    def relations_holding_parts(
        cls, *, owner_class: type, instances: list[Any]
    ) -> list[ExchangeableRelation]:
        """
        :param owner_class: The class of the instances.
        :param instances: Objects of the class.
        :return: Every collection relation of the class in which any of the instances
            holds a part, in the order the class declares them. A relation that is
            ``None`` holds none.
        """
        schema = get_dao_schema(get_data_access_object_class(owner_class))
        relations = []
        for relationship in schema.collection_relationships:
            relation = RelationOfClass(
                owner_class=owner_class, relation_name=relationship.key
            )
            part_classes = {
                type(part)
                for instance in instances
                for part in relation.parts_in(instance=instance)
            }
            if not part_classes:
                continue
            relations.append(
                cls(
                    owner_class=owner_class,
                    relation_name=relationship.key,
                    part_classes=tuple(
                        sorted(
                            part_classes,
                            key=lambda part_class: part_class.__qualname__,
                        )
                    ),
                )
            )
        return relations
