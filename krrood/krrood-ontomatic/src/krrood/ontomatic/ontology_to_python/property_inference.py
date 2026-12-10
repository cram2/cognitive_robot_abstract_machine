"""
Domains and ranges of object properties the ontology leaves undeclared, inferred from
related properties.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING, Callable, Iterator

if TYPE_CHECKING:
    from krrood.ontomatic.ontology_to_python.ontology_info import (
        OntologyInfo,
        PropertyInfo,
    )


# %% inferring domains and ranges


@dataclass(kw_only=True)
class PropertyDomainAndRangeInference:
    """
    Completes the domains and ranges of an object property from its equivalent
    properties, its inverses and its superproperties, and falls back to the base class
    of the ontology when nothing relates it to a class.
    """

    property_information: PropertyInfo
    """
    The property whose domains and ranges are completed.
    """

    ontology: OntologyInfo
    """
    The ontology the property belongs to.
    """

    def complete(self) -> None:
        """
        Add the domains and ranges every rule concludes, until no rule adds anything
        new.
        """
        while self._add_new(
            values=self.property_information.domains,
            conclusions=self.inferred_domains(),
        ) | self._add_new(
            values=self.property_information.ranges, conclusions=self.inferred_ranges()
        ):
            pass

    @staticmethod
    def _add_new(*, values: list[str], conclusions: Iterator[list[str]]) -> bool:
        """
        Append the concluded values that are not among the values yet.

        :return: Whether a value was added.
        """
        added = False
        for conclusion in conclusions:
            for value in conclusion:
                if value not in values:
                    values.append(value)
                    added = True
        return added

    @property
    def declared(self) -> PropertyInfo:
        """
        The property as the ontology declares it.
        """
        return self.ontology.original_properties[self.property_information.name]

    def declared_names(self, *, names: list[str]) -> list[str]:
        """
        :return: The names among *names* of the properties the ontology declares.
        """
        return [name for name in names if name in self.ontology.original_properties]

    @property
    def declared_superproperties(self) -> list[str]:
        """
        The superproperties of the property the ontology declares.
        """
        return self.declared_names(names=self.property_information.superproperties)

    @property
    def declared_inverses(self) -> list[str]:
        """
        The inverses of the property the ontology declares.
        """
        return self.declared_names(names=self.property_information.inverses)

    @property
    def declared_equivalent_properties(self) -> list[str]:
        """
        The properties equivalent to the property the ontology declares.
        """
        return self.declared_names(
            names=self.property_information.equivalent_properties
        )

    @property
    def has_related_properties(self) -> bool:
        """
        Whether the property has superproperties, inverses or equivalent properties the
        ontology declares.
        """
        return bool(
            self.declared_superproperties
            or self.declared_inverses
            or self.declared_equivalent_properties
        )

    def inferred_domains(self) -> Iterator[list[str]]:
        """
        :return: The domains each applicable rule concludes.
        """
        if len(self.declared_equivalent_properties) == 1:
            yield self.ontology.properties[
                self.declared_equivalent_properties[0]
            ].domains
        if len(self.declared_inverses) == 1:
            yield self.ontology.properties[self.declared_inverses[0]].ranges
        if self.declared.domains:
            return
        inverses_declare_no_ranges = all(
            not self.ontology.original_properties[inverse].ranges
            for inverse in self.declared_inverses
        )
        if inverses_declare_no_ranges and self.declared_superproperties:
            yield list(
                dict.fromkeys(
                    domain
                    for superproperty in self.declared_superproperties
                    for domain in self.ontology.properties[superproperty].domains
                )
            )
        if not self.has_related_properties:
            yield [self.ontology.base_class_name]
        if inverses_declare_no_ranges and not self.declared_equivalent_properties:
            yield self.declared_values_of_superproperties(
                values_of=lambda superproperty: superproperty.domains
            )

    def inferred_ranges(self) -> Iterator[list[str]]:
        """
        :return: The ranges each applicable rule concludes.
        """
        if self.declared_equivalent_properties:
            yield self.ontology.properties[
                self.declared_equivalent_properties[0]
            ].ranges
        if self.declared_inverses:
            yield self.ontology.properties[self.declared_inverses[0]].domains
        if self.declared.ranges:
            return
        inverses_declare_no_domains = all(
            not self.ontology.original_properties[inverse].domains
            for inverse in self.declared_inverses
        )
        if inverses_declare_no_domains and not self.declared_equivalent_properties:
            yield self.declared_values_of_superproperties(
                values_of=lambda superproperty: superproperty.ranges
            )
        if not self.has_related_properties:
            yield [self.ontology.base_class_name]

    def declared_values_of_superproperties(
        self, *, values_of: Callable[[PropertyInfo], list[str]]
    ) -> list[str]:
        """
        :param values_of: Selects the domains or the ranges of a property.
        :return: The declared domains or ranges of the superproperties, from the most specific superproperty on.
        """
        return [
            value
            for superproperty in reversed(
                self.property_information.superproperties_from_most_general
            )
            for value in values_of(self.ontology.original_properties[superproperty])
        ]
