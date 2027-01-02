"""
Where the parts of a structure are in its relations, and of which classes they are.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.class_diagrams.values_by_field import ValuesByField

# %% positions of parts


@dataclass(frozen=True, kw_only=True)
class PartPosition:
    """
    A position in a relation, counted from 0 at its start, or from -1 at its end.
    """

    relation_name: str
    """
    The name of the relation.
    """

    index: int
    """
    The index of the position, negative for one counted from the end.
    """

    @property
    def is_counted_from_the_end(self) -> bool:
        """
        Whether the index counts from the end of the relation.
        """
        return self.index < 0

    @property
    def minimum_number_of_parts(self) -> int:
        """
        The fewest parts the relation holds when it has a part at the position.
        """
        return -self.index if self.is_counted_from_the_end else self.index + 1

    def index_from_the_start(self, *, number_of_parts: int) -> int | None:
        """
        :param number_of_parts: How many parts the relation holds.
        :return: The index of the position counted from the start; ``None`` if the
            relation has no part there.
        """
        if number_of_parts < self.minimum_number_of_parts:
            return None
        return (
            number_of_parts + self.index if self.is_counted_from_the_end else self.index
        )


# %% classes of parts


@dataclass(frozen=True, kw_only=True)
class RelationPartClass:
    """
    One of the classes the parts of a relation are of.
    """

    relation_name: str
    """
    The name of the relation.
    """

    part_class: type
    """
    The class.
    """


class PartClasses(ValuesByField[list[type]]):
    """
    The concrete class of every part of some relations, in order, keyed by the name of
    the relation.
    """

    def lacks_part(self, *, position: PartPosition) -> bool:
        """
        :param position: A position in a relation.
        :return: Whether the relation is among these and has no part at the position.
        """
        return (
            position.relation_name in self
            and position.index_from_the_start(
                number_of_parts=len(self[position.relation_name])
            )
            is None
        )
