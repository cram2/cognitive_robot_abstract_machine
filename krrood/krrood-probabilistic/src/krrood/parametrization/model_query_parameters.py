"""
What a query needs of a probabilistic model, and the parameters of queries that select
attributes or state a condition.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property

from typing_extensions import Iterable

import krrood.random_events.variable
from krrood.entity_query_language.core.mapped_variable import Attribute, MappedVariable
from krrood.entity_query_language.factories import ConditionType
from krrood.parametrization.exceptions import (
    AttributeNotParameterized,
    JointQueryAcrossClassesNotSupported,
)
from krrood.parametrization.random_events_translator import (
    WhereExpressionToRandomEventTranslator,
)
from krrood.random_events.product_algebra import Event
from krrood.random_events.variable import variable_from_name_and_type

# %% parameters of queries


class ModelQueryParameters(ABC):
    """
    Shared interface between EQL constructs and ``ProbabilisticModel``: whatever a
    :class:`~krrood.parametrization.model_registries.ModelRegistry` needs to resolve a
    model, regardless of which EQL construct is asking.

    Three constructs each build their own parameters this way --
    :class:`~krrood.parametrization.parameterizer.UnderspecifiedParameters` for a
    ``Match`` (``distribution_of(...)`` too, which wraps one),
    :class:`SelectedAttributesParameters` for a bare attribute selection
    (``average(...)``), and :class:`ConditionParameters` for a bare condition
    (``probability_of(...)``) -- so a registry can type against this one interface
    instead of a union of the three.
    """

    @property
    @abstractmethod
    def variables(self) -> dict[str, krrood.random_events.variable.Variable]:
        """
        :return: A dictionary that maps variable names to the random events variables
            this query references.
        """

    def variable_of(
        self, *, attribute: MappedVariable
    ) -> krrood.random_events.variable.Variable:
        """
        :param attribute: An attribute of the query, such as
            ``query.pose.position.x``.
        :return: The random events variable that stands for the attribute.
        :raises AttributeNotParameterized: If the query has no variable for the
            attribute.
        """
        name = attribute._variable_rooted_._name_
        if name not in self.variables:
            raise AttributeNotParameterized(attribute=attribute)
        return self.variables[name]

    @property
    @abstractmethod
    def queried_class(self) -> type:
        """
        :return: The single class this query's model must be resolved for.
        :raises JointQueryAcrossClassesNotSupported: If the query references
            attributes reached from more than one owner class.
        """

    @staticmethod
    def _single_owner_class(*, attributes: Iterable[Attribute]) -> type:
        """
        Shared ``queried_class`` implementation for the two subclasses
        (:class:`SelectedAttributesParameters`, :class:`ConditionParameters`) that
        resolve their class from a plain collection of attributes rather than a
        ``Match``'s own selected variable.

        :param attributes: The attributes a subclass's ``queried_class`` was given.
        :return: The single class every attribute is reached from -- the class of each
            attribute chain's root ``variable(...)``, not its immediate parent (so a
            multi-hop chain like ``x.arm.battery`` resolves to ``x``'s class, matching
            what every :class:`ModelRegistry
            <krrood.parametrization.model_registries.ModelRegistry>` is keyed on, not
            ``Arm``).
        :raises JointQueryAcrossClassesNotSupported: If the attributes are reached from
            more than one owner class -- every :class:`ModelRegistry
            <krrood.parametrization.model_registries.ModelRegistry>` resolves a single
            model per class, so a query joining several classes' models is not
            supported.
        """
        owner_classes = {attribute._chain_root_._type_ for attribute in attributes}
        if len(owner_classes) != 1:
            raise JointQueryAcrossClassesNotSupported(owner_classes=owner_classes)
        return owner_classes.pop()


# %% parameters of attributes and conditions


@dataclass(kw_only=True)
class SelectedAttributesParameters(ModelQueryParameters):
    """
    A class that extracts all necessary information from a bare selection of attributes
    and binds it together.

    This serves the same role as
    :class:`~krrood.parametrization.parameterizer.UnderspecifiedParameters` does for
    :class:`~krrood.entity_query_language.query.match.Match` -- glue between
    `ProbabilisticModel` and EQL -- but for constructs that select attributes directly
    rather than a structural match, since there are no where conditions, literal
    assignments or cause/confounder markers to extract. Used to resolve a bare
    ``average(...)`` selection under
    :class:`~krrood.parametrization.probabilistic_backend.ProbabilisticBackend`.
    """

    attributes: tuple[Attribute, ...]
    """
    The attributes to extract information from.
    """

    @cached_property
    def queried_class(self) -> type:
        """
        :return: The single class every selected attribute is reached from.
        :raises JointQueryAcrossClassesNotSupported: If the selected attributes are
            reached from more than one owner class.
        """
        return self._single_owner_class(attributes=self.attributes)

    @cached_property
    def variables(self) -> dict[str, krrood.random_events.variable.Variable]:
        """
        :return: A dictionary that maps variable names to random events variables for
            the selected attributes.
        """
        return {
            attribute._name_: variable_from_name_and_type(
                attribute._name_, attribute._type_
            )
            for attribute in self.attributes
        }


@dataclass(kw_only=True)
class ConditionParameters(ModelQueryParameters):
    """
    The variables and event of a condition given to
    :class:`~krrood.parametrization.probabilistic_queries.Probability`, translated as
    a match's ``where`` conditions are, by
    :class:`~krrood.parametrization.random_events_translator.WhereExpressionToRandomEventTranslator`.
    """

    condition: ConditionType
    """
    The condition to extract information from.
    """

    @cached_property
    def _translator(self) -> WhereExpressionToRandomEventTranslator:
        """
        :return: What translates the condition to a random event.
        """
        return WhereExpressionToRandomEventTranslator(conditions_root=self.condition)

    @cached_property
    def event(self) -> Event:
        """
        :return: The random event the condition translates to.
        """
        return self._translator.translate()

    @cached_property
    def variables(self) -> dict[str, krrood.random_events.variable.Variable]:
        """
        :return: A dictionary that maps variable names to random events variables that
            appear in the condition.
        """
        return {v.name: v for v in self._translator.variables.values()}

    @cached_property
    def queried_class(self) -> type:
        """
        :return: The single class every variable in the condition is reached from.
        :raises JointQueryAcrossClassesNotSupported: If the condition constrains
            attributes reached from more than one owner class.
        """
        return self._single_owner_class(attributes=self._translator.variables.keys())
