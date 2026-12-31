"""
The parameters a match is translated to for a probabilistic model: its random variables
and the events its conditions describe.
"""

from __future__ import annotations

import copy
import itertools
import math
import uuid
from dataclasses import dataclass, field
from functools import cached_property
from types import EllipsisType

import numpy as np
from scipy.special import logsumexp
from typing_extensions import (
    Any,
    Collection,
    Hashable,
    Iterable,
    Iterator,
    TYPE_CHECKING,
)
from krrood.parametrization.exceptions import (
    AmbiguousVariableName,
    AssignedValueOfIncompatibleType,
    AssignedValueHasNoRandomEventRepresentation,
    EmptyVariableDomain,
    InvalidEllipsis,
    ModelVariableNotBound,
)
import krrood.random_events.variable
from krrood.entity_query_language.core.base_expressions import (
    Bindings,
    SymbolicExpression,
)
from krrood.entity_query_language.core.mapped_variable import (
    Attribute,
    Index,
    MappedVariable,
)
from krrood.entity_query_language.operators.causal import (
    Cause,
    CausesEffect,
    Confounder,
)
from krrood.entity_query_language.core.variable import Literal, Variable
from krrood.entity_query_language.factories import and_
from krrood.entity_query_language.operators.core_logical_operators import (
    AND,
    flatten_operands,
)
from krrood.entity_query_language.query.match import Match, AttributeMatch
from krrood.entity_query_language.query.unstated_field_generation import (
    UnstatedFieldGeneration,
)
from krrood.parametrization.model_query_parameters import ModelQueryParameters
from krrood.parametrization.pattern_variable_domains import (
    DomainObjectFeature,
    CountedEvent,
    DomainObjectPoints,
    FeatureDensities,
    ModelledChoices,
    FeatureValuesOfObjects,
    PatternVariableDomain,
    ValueDomain,
)
from krrood.parametrization.random_events_translator import (
    WhereExpressionToRandomEventTranslator,
)
from krrood.parametrization.random_variable_generation import RandomVariableGeneration
from krrood.parametrization.sample_bindings import (
    DomainObjectChoice,
    RandomPreference,
    SampleBinding,
    SampleColumn,
)
from krrood.parametrization.sampled_variable import SampledVariable
from krrood.parametrization.feature_extraction.feature_definition import (
    FeatureDefinition,
)
from krrood.parametrization.feature_extraction.feature_extractor import FeatureExtractor
from krrood.entity_query_language.class_diagram_lookup import get_method_return_type
from krrood.probabilistic_models.query_results import LogTruncation
from krrood.random_events.product_algebra import Event, SimpleEvent
from krrood.random_events.variable import (
    compatible_types,
    is_class_type,
    is_variable_type,
    variable_from_name_and_type,
)

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_model import ProbabilisticModel


# %% parameters of a match


@dataclass(kw_only=True)
class UnderspecifiedParameters(ModelQueryParameters):
    """
    A class that extracts all necessary information from a
    {py:class}`~krrood.entity_query_language.query.match.Match` and binds it together.

    Instances of this can be used to parameterize objects with underspecified variables
    using generative models. This generally serves as glue between `ProbabilisticModel`
    and `Match`.
    """

    statement: Match
    """
    The match to extract information from.
    """

    field_generation: UnstatedFieldGeneration = field(
        default_factory=RandomVariableGeneration
    )
    """
    What generates the fields the statement does not state.
    """

    parameter_condition: Event | None = None
    """
    A condition on the parameters that the statement does not state itself, which the
    model is truncated on together with the where conditions.
    """

    are_instances_checked: bool = False
    """
    Whether the instances drawn are checked against the statement, so that where
    conditions no random event represents are left out instead of refused.
    """

    _random_event_compiler: WhereExpressionToRandomEventTranslator | None = field(
        init=False
    )
    """
    The translator that extracts a random event from the where conditions.

    Only exists if the statement has a where condition.
    """

    truncation_assignments_from_where_conditions: Event | None = field(
        init=False, default=None
    )
    """
    The where condition as random event.

    Only exists if the statement has a where condition.
    """

    conditioning_assignments_from_literal_values: dict[
        krrood.random_events.variable.Variable, Any
    ] = field(init=False, default_factory=dict)
    """
    Dictionary of events that are created from literal values, e.g. actual values.

    These are the assignments, that the probabilistic model is *conditioned* on.
    """

    _domains_of_variables: list[PatternVariableDomain] = field(
        init=False, default_factory=list
    )
    """
    The domains of the variables of the pattern, which a model is truncated to, in their
    order.
    """

    _variables_of_assigned_expressions: dict[
        SymbolicExpression, dict[str, krrood.random_events.variable.Variable]
    ] = field(init=False, default_factory=dict)
    """
    The variables, keyed by their name, extracted from each assigned expression that
    ranges over objects, so an expression assigned twice has the same variables.
    """

    _domain_objects_cache: dict[SymbolicExpression, list[Any]] = field(
        init=False, default_factory=dict
    )
    """
    The values each assigned expression evaluated to, so an expression creating its
    values anew on every evaluation offers the same objects wherever its domain is read.
    """

    search_cause_variables: list[krrood.random_events.variable.Variable] = field(
        init=False, default_factory=list
    )
    """
    Variables assigned a `Cause` (`cause`) marker: the do()-intervention targets
    `ProbabilisticBackend` should search over.
    """

    search_confounder_variables: list[krrood.random_events.variable.Variable] = field(
        init=False, default_factory=list
    )
    """
    Variables assigned a `Confounder` (`confounder`) marker: Pearl's backdoor-criterion
    adjustment set `ProbabilisticBackend` should sum out of each cause candidate's
    interventional probability, so it is not left baked into the correlation between
    cause and effect.
    """

    effect_variables_from_causes_effect: list[
        krrood.random_events.variable.Variable
    ] = field(init=False, default_factory=list)
    """
    Variables compared in a `causes_effect(...)` condition: the effect(s) a `Cause`
    search should optimize the interventional probability of.
    """

    feature_values_of_objects: dict[tuple[int, ...], FeatureValuesOfObjects] = field(
        default_factory=dict
    )
    """
    The features of the objects pattern variables range over, keyed by the identities of
    the objects, computed once for every variable over the same objects, and shared by
    the parameters of every instance drawn from one unchanged world.
    """

    _domain_object_features: dict[str, DomainObjectFeature] = field(
        init=False, default_factory=dict
    )
    """
    The features of the objects a pattern variable ranges over, keyed by the name of the
    model variable each feature is represented by.
    """

    derived_adjustment_variables: dict[
        krrood.random_events.variable.Variable,
        list[krrood.random_events.variable.Variable],
    ] = field(init=False, default_factory=dict)
    """
    Per cause variable, the variables a learned causal structure chose to adjust for,
    among those the query names, in place of those marked ``confounder``.
    """

    def __post_init__(self) -> None:
        """
        Leaves the fields the statement does not state to :attr:`field_generation`,
        builds the statement and translates its conditions into the truncation of the
        model.
        """
        self.field_generation.state_fields_to_generate(expression=self.statement)
        self.statement._get_expression_().build()
        conditions = self.statement._where_conditions_beyond_stated_values_
        self._random_event_compiler = WhereExpressionToRandomEventTranslator(
            conditions_root=and_(*conditions) if conditions else None
        )
        if self.are_instances_checked:
            self._random_event_compiler = (
                self._random_event_compiler.without_inexpressible_conditions()
            )
        if self._random_event_compiler.conditions_root is not None:
            self.truncation_assignments_from_where_conditions = (
                self._random_event_compiler.translate()
            )
        if self.parameter_condition is not None:
            self.restrict_truncation(condition=self.parameter_condition)
        _ = self.variables  # make variables available
        self._extract_effect_variables_from_causes_effect_conditions()

    def restrict_truncation(self, *, condition: Event) -> None:
        """
        Restrict :attr:`truncation_assignments_from_where_conditions` to where the
        condition holds too.

        :param condition: A condition on parameters of the statement.
        """
        if self.truncation_assignments_from_where_conditions is None:
            self.truncation_assignments_from_where_conditions = condition
            return
        where_event = self.truncation_assignments_from_where_conditions
        variables = set(where_event.variables) | set(condition.variables)
        self.truncation_assignments_from_where_conditions = (
            where_event.fill_missing_variables_pure(variables=variables)
            & condition.fill_missing_variables_pure(variables=variables)
        )

    def adjustment_variables_of(
        self, *, cause_variable: krrood.random_events.variable.Variable
    ) -> list[krrood.random_events.variable.Variable]:
        """
        :param cause_variable: A cause variable of the query.
        :return: The variables intervening on it adjusts for: those a learned causal
            structure chose for it, else those marked ``confounder``.
        """
        return self.derived_adjustment_variables.get(
            cause_variable, self.search_confounder_variables
        )

    @property
    def adjustment_variables(self) -> list[krrood.random_events.variable.Variable]:
        """
        :return: The variables any cause of the query adjusts for, each once.
        """
        return list(
            dict.fromkeys(
                variable
                for cause_variable in self.search_cause_variables
                for variable in self.adjustment_variables_of(
                    cause_variable=cause_variable
                )
            )
        ) or list(self.search_confounder_variables)

    def _extract_effect_variables_from_causes_effect_conditions(self) -> None:
        """
        Populate :attr:`effect_variables_from_causes_effect` by walking the where
        conditions for
        :class:`~krrood.entity_query_language.operators.causal.CausesEffect` nodes and
        reading the variable(s) their wrapped comparator(s) compare.
        """
        root = self._random_event_compiler.conditions_root
        if root is None:
            return
        for expression in itertools.chain([root], root._descendants_):
            if not isinstance(expression, CausesEffect):
                continue
            for comparator in flatten_operands(expression._child_, AND):
                self.effect_variables_from_causes_effect.append(
                    self._random_event_compiler.variables[comparator.left]
                )

    @cached_property
    def variables(self) -> dict[str, krrood.random_events.variable.Variable]:
        """
        :return: A dictionary that maps variable names to random events variables that appear in
        the `where` or `Match` statement.
        """
        result = {v.name: v for v in self._random_event_compiler.variables.values()}

        for attribute_match in [
            *self.statement._matches_with_variables_,
            *self._matches_choosing_instances,
        ]:
            if attribute_match.assigned_value is None:
                continue

            result.update(
                self._extract_variables_from_attribute_match(
                    attribute_match=attribute_match
                )
            )

        return result

    @property
    def _matches_choosing_instances(self) -> list[AttributeMatch]:
        """
        The attribute matches assigned a nested pattern whose instance is chosen among
        the instances it ranges over, rather than built.
        """
        return [
            expression
            for expression in self.statement._descendants_
            if isinstance(expression, AttributeMatch)
            and isinstance(expression.assigned_value, Match)
            and self.field_generation.chooses_instance(
                pattern=expression.assigned_value
            )
        ]

    @property
    def queried_class(self) -> type:
        """
        :return: The class the match's selected variable is an instance of.
        """
        return self.statement._expression.selected_variable._type_

    def resolve_conditioned_and_truncated_model(
        self, *, model: ProbabilisticModel
    ) -> ProbabilisticModel | None:
        """
        Apply this match's literal-value conditions, then its where-conditions, then
        its krrood-variable-assignment truncations, to ``model``, in that order -- the
        same sequence
        :class:`~krrood.parametrization.probabilistic_backend.ProbabilisticBackend` already
        applies to a non-causal match before sampling from it.

        :param model: The model to condition and truncate.
        :return: The resulting model, or ``None`` if any step leaves no solution.
        """
        truncated = self.log_truncated_to_statement(model=model).distribution
        if truncated is None:
            return None
        return self.log_truncated_to_domains(model=truncated).distribution

    def log_truncated_to_statement(
        self,
        *,
        model: ProbabilisticModel,
        ignored_values: Collection[krrood.random_events.variable.Variable] = (),
    ) -> LogTruncation[ProbabilisticModel]:
        """
        Condition the model on the literal values the match states and truncate it to
        the match's conditions.

        :param model: The model to condition and truncate.
        :param ignored_values: The variables whose literal value is ignored.
        :return: The resulting model, with the log-density of the literal values and the
            conditions together; the objects a variable of the match ranges over are
            left out.
        """
        conditioned = model.log_conditional(
            point={
                variable: value
                for variable, value in self.conditioning_assignments_from_literal_values.items()
                if variable not in ignored_values
            }
        )
        if conditioned.distribution is None:
            return LogTruncation.impossible()
        event = self.truncation_assignments_from_where_conditions
        if event is None:
            return LogTruncation(
                distribution=conditioned.distribution,
                log_probability=conditioned.log_likelihood,
            )
        event = event.fill_missing_variables_pure(
            variables=conditioned.distribution.variables
        )
        truncation = conditioned.distribution.log_truncated(event=event)
        return LogTruncation(
            distribution=truncation.distribution,
            log_probability=conditioned.log_likelihood + truncation.log_probability,
        )

    @property
    def truncation_assignments_from_krrood_variables(self) -> list[Event]:
        """
        The events the variables of the pattern truncate a model to, such as the objects
        a variable ranges over.

        Unlike conditioning, a truncation to them does not change the weights of sum
        nodes in probabilistic circuits.
        """
        return [domain.event for domain in self._domains_of_variables]

    def log_truncated_to_domains(
        self, *, model: ProbabilisticModel
    ) -> LogTruncation[ProbabilisticModel]:
        """
        Truncate the model to the domains of the variables of the match (e.g.
        ``z=variable(int, domain=[1, 2, 3])``), if any.

        :param model: The model to truncate.
        :return: The truncated model, ``None`` if truncating leaves no solution, with
            the log of the summed likelihoods of every combination of values, one of
            each domain.
        """
        domains = [
            domain
            for domain in self._domains_of_variables
            if domain.restricts(modelled_variables=model.variables)
        ]
        densities = self._feature_densities(model=model, domains=domains)
        events_of_domains = [
            domain.truncation_events(densities=densities.get(domain))
            for domain in domains
        ]
        if not all(events_of_domains):
            return LogTruncation.impossible()
        truncation = LogTruncation(distribution=model, log_probability=0.0)
        for events in self._merged_truncation_events(
            events_of_domains=events_of_domains, model=model
        ):
            truncation_to_events = self._log_truncated_to_counted_events(
                model=truncation.distribution, events=events
            )
            if truncation_to_events.distribution is None:
                return truncation_to_events
            truncation = LogTruncation(
                distribution=truncation_to_events.distribution,
                log_probability=truncation.log_probability
                + truncation_to_events.log_probability,
            )
        return truncation

    @staticmethod
    def _log_truncated_to_counted_events(
        *, model: ProbabilisticModel, events: list[CountedEvent]
    ) -> LogTruncation[ProbabilisticModel]:
        """
        :param model: The model to truncate.
        :param events: Disjoint events over the variables of the model.
        :return: The model truncated to the union of the events, each weighted by its
            count, with the log of their summed weighted likelihoods.
        """
        components, log_weights = [], []
        for counted_event in events:
            truncation = model.log_truncated(
                event=counted_event.event, singleton_allowed=True
            )
            if truncation.distribution is not None:
                components.append(truncation.distribution)
                log_weights.append(
                    truncation.log_probability + np.log(counted_event.count)
                )
        if not components:
            return LogTruncation.impossible()
        return LogTruncation(
            distribution=(
                components[0]
                if len(components) == 1
                else type(components[0]).mixture_of(
                    components=components, log_weights=log_weights
                )
            ),
            log_probability=float(logsumexp(log_weights)),
        )

    @property
    def domains_of_objects(self) -> list[DomainObjectPoints]:
        """
        The domains of the variables of the pattern that range over objects.
        """
        return [
            domain
            for domain in self._domains_of_variables
            if isinstance(domain, DomainObjectPoints)
        ]

    def modelled_choices(
        self, *, modelled_variables: Collection[krrood.random_events.variable.Variable]
    ) -> ModelledChoices:
        """
        :param modelled_variables: The variables of a model.
        :return: The choices among the values the variables of the pattern range over.
        """
        choices = (
            domain.modelled_choice(modelled_variables=modelled_variables)
            for domain in self._domains_of_variables
        )
        return ModelledChoices.from_choices(
            choices=[choice for choice in choices if choice is not None]
        )

    @staticmethod
    def _feature_densities(
        *, model: ProbabilisticModel, domains: list[PatternVariableDomain]
    ) -> dict[PatternVariableDomain, FeatureDensities]:
        """
        :param model: The model to truncate.
        :param domains: The domains of the variables the model is truncated to.
        :return: The densities the model gives the features of every domain that has
            features to score, scored in one pass over the model.
        """
        features_of_domains = {}
        for domain in domains:
            features = domain.features_to_score(modelled_variables=model.variables)
            if features is not None:
                features_of_domains[domain] = features
        log_likelihoods = model.marginal_log_likelihoods(
            event_groups=list(features_of_domains.values())
        )
        return {
            domain: FeatureDensities(features=features, log_likelihoods=likelihoods)
            for (domain, features), likelihoods in zip(
                features_of_domains.items(), log_likelihoods
            )
        }

    def _merged_truncation_events(
        self, *, events_of_domains: list[list[CountedEvent]], model: ProbabilisticModel
    ) -> list[list[CountedEvent]]:
        """
        :param events_of_domains: The events every domain truncates a model to, over
            some of the variables.
        :param model: The model.
        :return: Events over its variables that truncate the model as all of them do:
            the domains of one point merged into one, every other domain alone, so their
            points are never multiplied.
        """
        single_points = []
        domains_of_more_points = []
        for events in events_of_domains:
            if len(events) == 1 and len(events[0].event.simple_sets) == 1:
                single_points.append(events[0])
            else:
                domains_of_more_points.append(events)
        merged_point = (
            [
                [
                    CountedEvent(
                        event=self._merged_point(
                            events=[point.event for point in single_points]
                        ),
                        count=math.prod(point.count for point in single_points),
                    )
                ]
            ]
            if single_points
            else []
        )
        return [
            [
                CountedEvent(
                    event=self._event_over_model(
                        event=counted_event.event, model=model
                    ),
                    count=counted_event.count,
                )
                for counted_event in events
            ]
            for events in [*merged_point, *domains_of_more_points]
        ]

    @staticmethod
    def _merged_point(*, events: list[Event]) -> Event:
        """
        :param events: Events of one point each.
        :return: The event of the one point every one of them holds.
        """
        assignments = {}
        for event in events:
            [point] = event.simple_sets
            for variable_, value in point.items():
                assignments[variable_] = (
                    value.intersection_with(other=assignments[variable_])
                    if variable_ in assignments
                    else value
                )
        return SimpleEvent.from_data(assignments).as_composite_set()

    @staticmethod
    def _event_over_model(*, event: Event, model: ProbabilisticModel) -> Event:
        """
        :param event: An event whose simple sets are disjoint over the variables of the
            model.
        :param model: A model.
        :return: The event over the variables of the model, leaving those it says
            nothing about unconstrained.
        """
        return Event.from_simple_sets(
            *(
                simple_event.fill_missing_variables_pure(variables=model.variables)
                for simple_event in event.simple_sets
            )
        )

    def _extract_variables_from_attribute_match(
        self, *, attribute_match: AttributeMatch
    ) -> dict[str, krrood.random_events.variable.Variable]:
        """
        Extract variables from an attribute match by dispatching to specific handlers.

        :param attribute_match: The attribute match to extract variables from.
        :return: A dictionary of extracted variables.
        :raises AssignedValueHasNoRandomEventRepresentation: If the attribute is
            assigned an expression none of the handlers covers.
        """
        krrood_variable = attribute_match.assigned_variable

        if isinstance(krrood_variable, Cause):
            return self._handle_cause_attribute_match(attribute_match=attribute_match)

        if isinstance(krrood_variable, Confounder):
            return self._handle_confounder_attribute_match(
                attribute_match=attribute_match
            )

        if isinstance(krrood_variable, Literal):
            return self._handle_literal_attribute_match(attribute_match=attribute_match)

        if isinstance(krrood_variable, (Variable, MappedVariable)):
            return self._handle_variable_attribute_match(
                attribute_match=attribute_match
            )

        raise AssignedValueHasNoRandomEventRepresentation(
            attribute_match=attribute_match
        )

    def _handle_cause_attribute_match(
        self, *, attribute_match: AttributeMatch
    ) -> dict[str, krrood.random_events.variable.Variable]:
        """
        Handle attribute matches assigned a
        :class:`~krrood.entity_query_language.operators.causal.Cause` (``cause``) marker:
        register the variable to search over, the same way an unstated field would
        be, and record it as a cause variable for
        :class:`~krrood.parametrization.probabilistic_backend.ProbabilisticBackend`'s
        interventional search.

        :param attribute_match: The attribute match with a ``Cause`` assigned value.
        :return: A dictionary of extracted variables.
        """
        name, type_ = self._resolve_search_variable_name_and_type(
            attribute_match=attribute_match
        )

        if not is_variable_type(type_):
            raise InvalidEllipsis(type_=type_)

        cause_variable = variable_from_name_and_type(name=name, type_=type_)
        self.search_cause_variables.append(cause_variable)
        return {name: cause_variable}

    def _handle_confounder_attribute_match(
        self, *, attribute_match: AttributeMatch
    ) -> dict[str, krrood.random_events.variable.Variable]:
        """
        Handle attribute matches assigned a
        :class:`~krrood.entity_query_language.operators.causal.Confounder`
        (``confounder``) marker: register the variable to search over, the same way an
        unstated field would be, and record it as an adjustment variable for
        :class:`~krrood.parametrization.probabilistic_backend.ProbabilisticBackend`'s
        interventional search.

        :param attribute_match: The attribute match with a ``Confounder`` assigned
            value.
        :return: A dictionary of extracted variables.
        """
        name, type_ = self._resolve_search_variable_name_and_type(
            attribute_match=attribute_match
        )

        if not is_variable_type(type_):
            raise InvalidEllipsis(type_=type_)

        confounder_variable = variable_from_name_and_type(name=name, type_=type_)
        self.search_confounder_variables.append(confounder_variable)
        return {name: confounder_variable}

    def _resolve_search_variable_name_and_type(
        self, *, attribute_match: AttributeMatch
    ) -> tuple[str, type | None]:
        """
        Resolve the qualified name and type a ``cause``/``confounder``-marked attribute
        match ranges over.

        A marked keyword usually names a literal field, whose access path already
        gives the right qualified name and whose type
        :meth:`AttributeMatch.assigned_variable` already carries. One that instead
        names an aggregation statistic (e.g. ``chlorine_count`` on a class whose
        :class:`~krrood.parametrization.feature_extraction.feature_definition.FeatureDefinition`
        declares it) has no field of its own on the owner class: its type
        falls back to that statistic's own return annotation, and its name is built
        the same way EQL's own ``variable(Definition).method()`` attribute
        access names it (``"{Definition}.{method}()"``), matching how grounding
        actually names that variable on the circuit -- the owner class's own dotted
        access path does not.

        :param attribute_match: The attribute match to resolve a name and type for.
        :return: The resolved name, and the resolved type (``None`` if neither a
            field nor a matching aggregation statistic exists).
        """
        type_ = RandomVariableGeneration.type_without_union(
            type_=attribute_match.assigned_variable._type_
        )
        if type_ is not None:
            return attribute_match.name_from_variable_access_path, type_

        owner_class = attribute_match.attribute._owner_class_
        if owner_class is None:
            return attribute_match.name_from_variable_access_path, None
        definition = FeatureDefinition.nearest_bound_class(domain_class=owner_class)
        if definition is None:
            return attribute_match.name_from_variable_access_path, None
        name = f"{definition.__name__}.{attribute_match.attribute_name}()"
        type_ = get_method_return_type(definition, attribute_match.attribute_name)
        return name, type_

    def _handle_literal_attribute_match(
        self, *, attribute_match: AttributeMatch
    ) -> dict[str, krrood.random_events.variable.Variable]:
        """
        Handle attribute matches where the assigned value is a literal.

        :param attribute_match: The attribute match with a literal assigned value.
        :return: A dictionary of extracted variables.
        """
        name = attribute_match.name_from_variable_access_path
        value = attribute_match.assigned_value
        krrood_variable = attribute_match.assigned_variable
        type_ = RandomVariableGeneration.type_without_union(
            type_=krrood_variable._type_
        )
        self._validate_literal_value(type_=type_, value=value)

        if isinstance(value, EllipsisType):
            return {name: variable_from_name_and_type(name=name, type_=type_)}

        if is_class_type(type_):
            return self._handle_compatible_type_literal(
                name=name, value=value, type_=type_
            )

        if isinstance(value, compatible_types):
            result = {name: variable_from_name_and_type(name=name, type_=type(value))}
            self.conditioning_assignments_from_literal_values[result[name]] = value
            return result

        if isinstance(value, (list, tuple, set)):
            return self._extract_variables_from_iterable_literal(name=name, value=value)

        if isinstance(value, compatible_types) or isinstance(type_, compatible_types):
            return self._handle_compatible_type_literal(
                name=name, value=value, type_=type_
            )

        return self._extract_variables_from_non_primitive_literal(
            value=value, name_prefix=name
        )

    @staticmethod
    def _validate_literal_value(*, type_: Any, value: Any) -> None:
        """
        :param type_: The processed declared type of an attribute.
        :param value: The literal the attribute is assigned.
        :raises AssignedValueOfIncompatibleType: If a variable can stand for the type
            but the value is no value, class, collection or ``...`` it takes.
        :raises InvalidEllipsis: If the value is ``...`` for a type no variable can
            stand for.
        """
        if (
            is_variable_type(type_)
            and not isinstance(value, compatible_types)
            and not (is_class_type(type_) and isinstance(value, type))
            and not isinstance(value, (list, tuple, set))
            and not isinstance(value, EllipsisType)
        ):
            raise AssignedValueOfIncompatibleType(attribute_type=type_, value=value)
        if isinstance(value, EllipsisType) and not is_variable_type(type_):
            raise InvalidEllipsis(type_=type_)

    def _handle_compatible_type_literal(
        self,
        *,
        name: str,
        value: Any,
        type_: type,
    ) -> dict[str, krrood.random_events.variable.Variable]:
        """
        Handle a literal whose value or declared type is a primitive compatible type.

        Picks ``type_`` when it is a concrete compatible type; falls back to
        ``type(value)`` otherwise.

        :param name: The variable name derived from the attribute access path.
        :param value: The literal value being matched.
        :param type_: The processed declared type of the attribute.
        :return: A dictionary containing the extracted variable.
        """
        effective_type = type_ if is_variable_type(type_) else type(value)
        result = {name: variable_from_name_and_type(name=name, type_=effective_type)}
        self.conditioning_assignments_from_literal_values[result[name]] = value
        return result

    def _extract_variables_from_iterable_literal(
        self, *, name: str, value: list | tuple
    ) -> dict[str, krrood.random_events.variable.Variable]:
        """
        Extract variables from an iterable literal by processing each element with an
        indexed name prefix (e.g. ``walls[0].height``, ``walls[1].start_point.x``).

        Primitive elements become a single conditioning variable; non-primitive elements
        are decomposed via
        :py:class:`~krrood.parametrization.feature_extraction.feature_extractor.FeatureExtractor`.

        :param name: Base variable name derived from the attribute access path.
        :param value: The iterable assigned value.
        :return: A dictionary of extracted variables.
        """
        result = {}
        for index, element in enumerate(value):
            if element is None:
                continue

            type_ = RandomVariableGeneration.type_without_union(type_=type(element))
            if isinstance(element, EllipsisType) and not issubclass(
                type_, compatible_types
            ):
                raise InvalidEllipsis(type_=type_)

            indexed_name = Index._name_of_element_(container_name=name, key=index)
            if isinstance(element, compatible_types):
                result.update(
                    self._handle_compatible_type_literal(
                        name=indexed_name, value=element, type_=type_
                    )
                )
            else:
                result.update(
                    self._extract_variables_from_non_primitive_literal(
                        value=element, name_prefix=indexed_name
                    )
                )
        return result

    def _extract_variables_from_non_primitive_literal(
        self, *, value: Any, name_prefix: str
    ) -> dict[str, krrood.random_events.variable.Variable]:
        """
        Extract variables from a single non-primitive literal value.

        Runs feature extraction on ``value`` and registers a conditioning assignment for
        every discovered feature.

        :param value: The non-primitive literal to decompose.
        :param name_prefix: Attribute access path used to namespace the feature names
            (e.g. ``"obj"`` yields ``"obj.position.x"``).
        :return: A dictionary mapping prefixed feature names to their variables.
        """
        result = {}
        extractor = FeatureExtractor.from_instances(instances=[value])
        for feature in extractor.features:
            feature_name = (
                f"{name_prefix}.{feature.get_clean_name_from_mapped_variable()}"
            )
            random_events_variable = variable_from_name_and_type(
                name=feature_name, type_=feature._type_
            )
            result[feature_name] = random_events_variable
            mapping = feature.apply_mapping_on_external_root(instance=value)
            if not isinstance(mapping, feature._type_):
                mapping = feature._type_(mapping)
            self.conditioning_assignments_from_literal_values[
                random_events_variable
            ] = mapping
        return result

    def _handle_variable_attribute_match(
        self, *, attribute_match: AttributeMatch
    ) -> dict[str, krrood.random_events.variable.Variable]:
        """
        Handle attribute matches where the assigned value is a KRROOD variable or an
        expression derived from one.

        :param attribute_match: The attribute match with a KRROOD variable, or an
            expression derived from one, assigned as its value.
        :return: A dictionary of extracted variables.
        """
        type_ = RandomVariableGeneration.type_without_union(
            type_=attribute_match.assigned_variable._type_
        )
        if attribute_match.assigned_value in self._variables_of_assigned_expressions:
            return self._variables_of_assigned_expressions[
                attribute_match.assigned_value
            ]

        domain_objects = self._domain_objects_of(
            assigned_value=attribute_match.assigned_value
        )

        if not domain_objects:
            raise EmptyVariableDomain(variable=attribute_match._variable_)

        if is_variable_type(type_):
            return self._extract_variables_from_primitive_krrood_variable(
                attribute_match=attribute_match, domain_objects=domain_objects
            )

        return self._extract_variables_from_non_primitive_krrood_variable(
            attribute_match=attribute_match, domain_objects=domain_objects
        )

    def _extract_variables_from_primitive_krrood_variable(
        self, *, attribute_match: AttributeMatch, domain_objects: list[Any]
    ) -> dict[str, krrood.random_events.variable.Variable]:
        """
        Extract variables from a KRROOD variable with a primitive type.

        :param attribute_match: The attribute match.
        :param domain_objects: The objects in the variable's domain.
        :return: A dictionary of extracted variables.
        """
        name = attribute_match.name_from_variable_access_path
        type_ = RandomVariableGeneration.type_without_union(
            type_=attribute_match.assigned_variable._type_
        )
        random_events_variable = variable_from_name_and_type(name=name, type_=type_)
        result = {random_events_variable.name: random_events_variable}

        self._domains_of_variables.append(
            ValueDomain(variable=random_events_variable, values=domain_objects)
        )
        return result

    def _feature_values_of(
        self, *, domain_objects: list[Any]
    ) -> FeatureValuesOfObjects:
        """
        :param domain_objects: The objects a pattern variable ranges over.
        :return: Their features and the values of them, the same for every variable
            that ranges over the same objects.
        """
        key = tuple(id(domain_object) for domain_object in domain_objects)
        if key not in self.feature_values_of_objects:
            self.feature_values_of_objects[key] = (
                FeatureValuesOfObjects.from_domain_objects(
                    domain_objects=domain_objects
                )
            )
        return self.feature_values_of_objects[key]

    def _extract_variables_from_non_primitive_krrood_variable(
        self, *, attribute_match: AttributeMatch, domain_objects: list[Any]
    ) -> dict[str, krrood.random_events.variable.Variable]:
        """
        Extract variables from a KRROOD variable with a non-primitive type.

        :param attribute_match: The attribute match.
        :param domain_objects: The objects in the variable's domain.
        :return: A dictionary of extracted variables.
        """
        domain = DomainObjectPoints.from_feature_values(
            feature_values=self._feature_values_of(domain_objects=domain_objects),
            access_path=attribute_match.name_from_variable_access_path,
        )
        for feature in domain.domain_object_features(
            assigned_variable=attribute_match.assigned_variable,
            domain_objects=domain_objects,
        ):
            self._domain_object_features[feature.variable.name] = feature
        result = {variable_.name: variable_ for variable_ in domain.variables}
        self._domains_of_variables.append(domain)
        self._variables_of_assigned_expressions[attribute_match.assigned_value] = result
        return result

    @cached_property
    def _attribute_matches_by_name(self) -> dict[str, list[AttributeMatch]]:
        """
        :return: The attribute matches of the statement's pattern that assign a
            variable, keyed by the name of the random events variable they correspond
            to.
        """
        attribute_matches_by_name: dict[str, list[AttributeMatch]] = {}
        for attribute_match in self.statement._matches_with_variables_:
            attribute_matches_by_name.setdefault(
                attribute_match.name_from_variable_access_path, []
            ).append(attribute_match)
        return attribute_matches_by_name

    def _attribute_match_of(
        self, *, variable_: krrood.random_events.variable.Variable
    ) -> AttributeMatch | None:
        """
        :param variable_: A variable of a probabilistic model.
        :return: The attribute match of the statement that has the name of the
            variable, or ``None`` if there is none.
        :raises AmbiguousVariableName: If several attributes of the statement have the
            name of the variable.
        """
        attribute_matches = self._attribute_matches_by_name.get(variable_.name, [])
        if len(attribute_matches) > 1:
            raise AmbiguousVariableName(
                variable=variable_, attribute_matches=attribute_matches
            )
        if not attribute_matches:
            return None
        [attribute_match] = attribute_matches
        return attribute_match

    def bindings_from_model_samples(
        self,
        *,
        variables: Iterable[krrood.random_events.variable.Variable],
        samples: np.ndarray,
    ) -> Iterator[Bindings]:
        """
        Bind the statement's pattern variables to every sample of a probabilistic model.

        :param variables: The variables of the model, in the order of the columns of the
            samples.
        :param samples: Samples of the model.
        :return: The value of every sampled variable of the pattern, keyed by the
            identifier of the variable assigned to its attribute, one row per sample in
            the order of the samples.
        :raises AmbiguousVariableName: If several attributes of the statement have the
            name of a variable.
        """
        variables = list(variables)
        columns = self._sample_columns_of(variables=variables)
        preference = RandomPreference()
        sample_bindings: list[SampleBinding] = [
            *columns,
            *self._domain_object_choices_of(
                variables=variables, columns=columns, preference=preference
            ),
        ]
        for sample in samples:
            preference.draw_anew()
            yield {
                binding.assigned_variable._id_: binding.value_in(sample=sample)
                for binding in sample_bindings
            }

    def _domain_object_choices_of(
        self,
        *,
        variables: list[krrood.random_events.variable.Variable],
        columns: list[SampleColumn],
        preference: RandomPreference,
    ) -> list[DomainObjectChoice]:
        """
        :param variables: The variables of a model, in the order of the columns of its
            samples.
        :param columns: The columns of the samples that bind variables of the pattern.
        :param preference: What chooses among objects no feature tells apart.
        :return: How the samples bind every pattern variable ranging over objects that
            no column binds, by the features of the objects the samples hold.
        """
        bound = {column.assigned_variable._id_ for column in columns}
        features_by_column_of_variables: dict[
            uuid.UUID, dict[int, DomainObjectFeature]
        ] = {}
        for index, variable_ in enumerate(variables):
            feature = self._domain_object_features.get(variable_.name)
            if feature is None or feature.assigned_variable._id_ in bound:
                continue
            features_by_column_of_variables.setdefault(
                feature.assigned_variable._id_, {}
            )[index] = feature
        return [
            DomainObjectChoice.from_features(
                features_by_column=features_by_column, preference=preference
            )
            for features_by_column in features_by_column_of_variables.values()
        ]

    def _sample_columns_of(
        self, *, variables: Iterable[krrood.random_events.variable.Variable]
    ) -> list[SampleColumn]:
        """
        :param variables: The variables of a model, in the order of the columns of its
            samples.
        :return: How every column that belongs to an attribute of the statement binds
            the variable assigned to that attribute.
        :raises AmbiguousVariableName: If several attributes of the statement have the
            name of a variable.
        """
        columns = []
        for index, variable_ in enumerate(variables):
            attribute_match = self._attribute_match_of(variable_=variable_)
            if attribute_match is None or attribute_match.assigned_variable is None:
                continue
            columns.append(
                SampleColumn(
                    index=index,
                    assigned_variable=attribute_match.assigned_variable,
                    values_by_sample_value=self._values_by_sample_value(
                        variable_=variable_, attribute_match=attribute_match
                    ),
                    is_integer=isinstance(
                        variable_, krrood.random_events.variable.Integer
                    ),
                )
            )
        return columns

    def _domain_objects_of(
        self, *, assigned_value: SymbolicExpression | Match
    ) -> list[Any]:
        """
        :param assigned_value: An expression or a nested pattern assigned to an
            attribute of the match.
        :return: The values the expression evaluates to, or the instances the pattern
            ranges over, the same objects on every call.
        """
        if assigned_value not in self._domain_objects_cache:
            self._domain_objects_cache[assigned_value] = (
                assigned_value._domain_instances_
                if isinstance(assigned_value, Match)
                else assigned_value.tolist()
            )
        return self._domain_objects_cache[assigned_value]

    def model_sample_from_bindings(
        self,
        *,
        variables: Iterable[krrood.random_events.variable.Variable],
        bindings: Bindings,
    ) -> np.ndarray:
        """
        Translate bindings of the statement's pattern variables into a sample of a
        probabilistic model, the inverse of :meth:`bindings_from_model_samples`.

        A variable the statement states a literal value for takes that value, and a
        feature of an object the bindings give a pattern variable takes that object's
        value of the feature.

        :param variables: The variables of a probabilistic model.
        :param bindings: The values of the pattern's variables, keyed by the identifier
            of the variable assigned to each attribute.
        :return: A sample holding a single row over the variables.
        :raises ModelVariableNotBound: If neither the bindings nor the literal values
            give a variable a value.
        :raises ValueOutsideVariableDomain: If a value the bindings give is outside the
            domain of a variable of the model.
        """
        return np.array(
            [
                [
                    self._model_sample_value(variable_=variable_, bindings=bindings)
                    for variable_ in variables
                ]
            ],
            dtype=float,
        )

    def _model_sample_value(
        self, *, variable_: krrood.random_events.variable.Variable, bindings: Bindings
    ) -> Any:
        """
        :param variable_: A variable of a probabilistic model.
        :param bindings: The values of the pattern's variables, keyed by the identifier
            of the variable assigned to each attribute.
        :return: The value of the variable in a model sample.
        :raises ModelVariableNotBound: If neither the bindings nor the literal values
            give the variable a value.
        :raises AmbiguousVariableName: If several attributes of the statement have the
            name of the variable.
        :raises ValueOutsideVariableDomain: If a value the bindings give is outside the
            domain of the variable.
        """
        sampled_variable = SampledVariable(variable=variable_)
        attribute_match = self._attribute_match_of(variable_=variable_)
        if (
            attribute_match is not None
            and attribute_match.assigned_variable._id_ in bindings
        ):
            value = bindings[attribute_match.assigned_variable._id_]
            if self._is_assigned_a_domain_variable(attribute_match=attribute_match):
                return sampled_variable.domain_object_to_sample(domain_object=value)
            return sampled_variable.value_to_sample(value=value)
        domain_object_feature = self._domain_object_features.get(variable_.name)
        if (
            domain_object_feature is not None
            and domain_object_feature.assigned_variable._id_ in bindings
        ):
            return domain_object_feature.model_sample_of(
                domain_object=bindings[domain_object_feature.assigned_variable._id_]
            )
        if variable_ in self.conditioning_assignments_from_literal_values:
            return sampled_variable.value_to_sample(
                value=self.conditioning_assignments_from_literal_values[variable_]
            )
        raise ModelVariableNotBound(variable=variable_)

    @staticmethod
    def _is_assigned_a_domain_variable(*, attribute_match: AttributeMatch) -> bool:
        """
        :param attribute_match: An attribute match of the statement.
        :return: Whether the attribute is assigned a variable ranging over a domain of
            objects, whose values a model samples as keys of that domain.
        """
        return isinstance(
            attribute_match.assigned_value, SymbolicExpression
        ) and not isinstance(attribute_match.assigned_value, Literal)

    def _values_by_sample_value(
        self,
        *,
        variable_: krrood.random_events.variable.Variable,
        attribute_match: AttributeMatch,
    ) -> dict[int, Hashable] | None:
        """
        :param variable_: A variable of a model.
        :param attribute_match: The attribute the variable belongs to.
        :return: The value of the attribute for every position a sample of a symbolic
            variable can hold, or ``None`` for a numeric variable, whose samples are the
            values themselves.
        """
        if self._is_assigned_a_domain_variable(attribute_match=attribute_match):
            domain_objects_by_hash = {
                hash(domain_object): domain_object
                for domain_object in self._domain_objects_of(
                    assigned_value=attribute_match.assigned_value
                )
            }
            return {
                index: domain_objects_by_hash[element]
                for element, index in variable_.domain.element_indices.items()
                if element in domain_objects_by_hash
            }
        if not variable_.is_numeric:
            return dict(enumerate(variable_.domain.all_elements))
        return None
