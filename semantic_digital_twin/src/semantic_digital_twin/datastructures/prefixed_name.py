"""
Names with an optional prefix that tells equally named entities apart.
"""

from __future__ import annotations

from dataclasses import dataclass


from krrood.entity_query_language.predicate import Symbol


@dataclass(kw_only=True)
class PrefixedName(Symbol):
    """
    The name of an entity, with an optional prefix that tells it apart from equally
    named entities in other scopes.
    """

    name: str
    """
    The local name identifying the entity.
    """

    prefix: str | None = None
    """
    Optional namespace that disambiguates the name from equally named entities in other scopes.
    """

    def __hash__(self):
        return hash((self.prefix, self.name))

    def __str__(self):
        if self.prefix is None or self.prefix == "":
            return self.name
        return f"{self.prefix}/{self.name}"

    def __repr__(self):
        return f"{self.__class__.__name__}('{self.prefix}/{self.name}')"

    def __eq__(self, other):
        if not isinstance(other, type(self)):
            return False
        return self.prefix == other.prefix and self.name == other.name

    def __lt__(self, other):
        return str(self) < str(other)

    def __le__(self, other):
        return str(self) <= str(other)

    def __gt__(self, other):
        return str(self) > str(other)

    def __ge__(self, other):
        return str(self) >= str(other)
