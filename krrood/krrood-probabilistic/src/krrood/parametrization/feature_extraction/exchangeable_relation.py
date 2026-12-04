"""
The exchangeable relations of a class, the concrete classes of their parts, and the
number of parts of each class, which a relational circuit models without the developer
declaring it.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Any

from krrood.class_diagrams.class_diagram import WrappedClass
from krrood.class_diagrams.wrapped_field import WrappedField
from krrood.ormatic.data_access_objects.helper import get_data_access_object_class
from krrood.ormatic.data_access_objects.schema import get_dao_schema
from krrood.parametrization.feature_extraction.aggregations import get_aggregation_class


@dataclass(kw_only=True, frozen=True)
class ExchangeableRelation:
    """
    A collection relation of a class, with the concrete classes of the parts its objects
    hold in it.
    """

    collection: WrappedField
    """
    The field of the owner class that holds the parts.
    """

    part_classes: tuple[type, ...]
    """
    The concrete classes of the parts, ordered by their qualified name.
    """

    @property
    def counted_part_classes(self) -> tuple[type, ...]:
        """
        The part classes whose number of parts is modelled: every one, unless the parts
        are of one class and the owner declares aggregation statistics of the relation,
        which then describe it.
        """
        aggregation_class = get_aggregation_class(self.collection.clazz.clazz)
        if (
            len(self.part_classes) == 1
            and aggregation_class is not None
            and aggregation_class.aggregation_features_of_field(
                field_name=self.collection.name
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
        return f"{self.collection.clazz.name}.{self.collection.name}.{part_class.__name__}_count"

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
        return list(getattr(instance, self.collection.name) or [])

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

    def counts_in(self, *, instance: Any) -> dict[str, int]:
        """
        :param instance: An object of the owner class.
        :return: The number of parts of each of the :attr:`counted_part_classes` in the
            relation of the object, keyed by the name of the count.
        """
        return {
            self.count_name(part_class=part_class): len(
                self.parts_of_class_in(instance=instance, part_class=part_class)
            )
            for part_class in self.counted_part_classes
        }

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
        owner = WrappedClass(clazz=owner_class)
        relations = []
        for relationship in schema.collection_relationships:
            collection = owner.get_field(name=relationship.key)
            part_classes = {
                type(part)
                for instance in instances
                for part in cls(collection=collection, part_classes=()).parts_in(
                    instance=instance
                )
            }
            if not part_classes:
                continue
            relations.append(
                cls(
                    collection=collection,
                    part_classes=tuple(
                        sorted(
                            part_classes,
                            key=lambda part_class: part_class.__qualname__,
                        )
                    ),
                )
            )
        return relations
