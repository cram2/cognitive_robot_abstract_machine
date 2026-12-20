"""
The parameters an entity query is translated to for a probabilistic model: its random
variables and the events its conditions describe.
"""

from __future__ import annotations

import copy
import itertools
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import EnumType
from functools import cached_property
from types import UnionType, EllipsisType

import numpy as np
from typing_extensions import (
    Any,
    Collection,
    Hashable,
    Iterable,
    Iterator,
    TYPE_CHECKING,
    get_args,
    get_origin,
)
from krrood.parametrization.exceptions import (
    AmbiguousVariableName,
    AssignedValueOfIncompatibleType,
    AssignedValueHasNoRandomEventRepresentation,
    AttributeNotParameterized,
    NoDomainObjectHasSampledFeatures,
    EmptyVariableDomain,
    InvalidEllipsis,
    JointQueryAcrossClassesNotSupported,
    ModelVariableNotBound,
    ValueOutsideVariableDomain,
)
import krrood.random_events.variable
from krrood.entity_query_language.core.base_expressions import (
    Bindings,
    SymbolicExpression,
)
from krrood.entity_query_language.core.mapped_variable import Attribute, MappedVariable
from krrood.entity_query_language.operators.causal import (
    Cause,
    CausesEffect,
    Confounder,
)
from krrood.entity_query_language.core.variable import Literal, Variable
from krrood.entity_query_language.factories import and_, ConditionType
from krrood.entity_query_language.operators.core_logical_operators import (
    AND,
    flatten_operands,
)
from krrood.entity_query_language.query.match import Match, AttributeMatch
from krrood.ormatic.data_access_objects.helper import get_alternative_mapping
from krrood.entity_query_language.query.unstated_field_generation import (
    UnstatedFieldGeneration,
)
from krrood.class_diagrams.factory_parameter import FactoryParameter
from krrood.parametrization.random_events_translator import (
    WhereExpressionToRandomEventTranslator,
)
from krrood.parametrization.feature_extraction.feature_definition import (
    FeatureDefinition,
)
from krrood.parametrization.feature_extraction.feature_extractor import FeatureExtractor
from krrood.entity_query_language.class_diagram_lookup import get_method_return_type
from krrood.random_events.interval import singleton
from krrood.random_events.product_algebra import Event, SimpleEvent, VariableMap
from krrood.random_events.set import Set
from krrood.random_events.variable import (
    compatible_types,
    is_variable_type,
    variable_from_name_and_type,
    most_appropriate_variable_type,
)

from krrood.probabilistic_models.probabilistic_model import EventsOverVariables

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_model import ProbabilisticModel


class ModelQueryParameters(ABC):
    """
    Shared interface between EQL constructs and ``ProbabilisticModel``: whatever a
    :class:`~krrood.parametrization.model_registries.ModelRegistry` needs to resolve a
    model, regardless of which EQL construct is asking.

    Three constructs each build their own parameters this way --
    :class:`UnderspecifiedParameters` for a ``Match`` (``distribution_of(...)`` too,
    which wraps one), :class:`SelectedAttributesParameters` for a bare attribute
    selection (``average(...)``), and :class:`ConditionParameters` for a bare condition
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


@dataclass(kw_only=True)
class DomainObjectFeature:
    """
    A feature of the objects a pattern variable ranges over, which a probabilistic model
    represents as a variable of its own.
    """

    attribute_match: AttributeMatch
    """
    The attribute match whose assigned variable ranges over the objects.
    """

    variable: krrood.random_events.variable.Variable
    """
    The variable of the model that represents the feature.
    """

    values_by_object_hash: dict[int, Any] = field(default_factory=dict)
    """
    The value of the feature for every object in the domain, keyed by the object's hash.
    """

    def value_of(self, *, domain_object: Any) -> Any:
        """
        :param domain_object: An object in the domain of the assigned variable.
        :return: The value of the feature for that object.
        :raises ValueOutsideVariableDomain: If the object is not in the domain of the
            assigned variable.
        """
        if hash(domain_object) not in self.values_by_object_hash:
            raise ValueOutsideVariableDomain(
                variable=self.variable, value=domain_object
            )
        return self.values_by_object_hash[hash(domain_object)]


@dataclass(kw_only=True)
class DomainObjectChoice:
    """
    How the samples of a probabilistic model that has no variable for the choice among
    the objects a pattern variable ranges over bind it: to the object whose features
    the sample holds.
    """

    assigned_variable: SymbolicExpression
    """
    The pattern variable that ranges over the objects.
    """

    domain_objects: list[Any]
    """
    The objects the variable ranges over.
    """

    features_by_column: dict[int, DomainObjectFeature]
    """
    The features of the objects that columns of the samples hold, keyed by the index of
    their column.
    """

    def value_in(self, *, sample: np.ndarray) -> Any:
        """
        :param sample: A sample of the model.
        :return: The first object whose features the sample holds, so every reference
            to objects no feature tells apart chooses the same one.
        :raises NoDomainObjectHasSampledFeatures: If no object has the features.
        """
        columns = list(self.features_by_column)
        matching = np.flatnonzero(
            np.isclose(
                self.feature_samples_of_objects,
                np.asarray(sample[columns], dtype=float),
            ).all(axis=1)
        )
        if matching.size == 0:
            raise NoDomainObjectHasSampledFeatures(
                assigned_variable=self.assigned_variable
            )
        return self.domain_objects[int(matching[0])]

    @cached_property
    def feature_samples_of_objects(self) -> np.ndarray:
        """
        The features of every object as a model sample holds them, one row per object
        and one column per entry of :attr:`features_by_column`.
        """
        return np.array(
            [
                [
                    UnderspecifiedParameters._value_to_model_sample(
                        variable_=feature.variable,
                        value=feature.value_of(domain_object=domain_object),
                    )
                    for feature in self.features_by_column.values()
                ]
                for domain_object in self.domain_objects
            ],
            dtype=float,
        )


@dataclass(kw_only=True)
class FeatureValuesOfObjects:
    """
    The features of the objects a pattern variable ranges over, with their values.
    """

    extractor: FeatureExtractor
    """
    What extracts the features of the objects.
    """

    values: list[list[Any]]
    """
    The value of every feature of :attr:`extractor` for every object, in their orders.
    """

    hashes: list[int]
    """
    The hash of every object, which tells the objects apart, in their order.
    """

    @cached_property
    def identifier_domain(self) -> Set:
        """
        The set of the :attr:`hashes`, which a variable telling the objects apart ranges
        over.
        """
        return Set.from_iterable(iterable=self.hashes)


@dataclass(kw_only=True)
class DomainObjectPoints:
    """
    The objects a pattern variable ranges over, each as the point of its identifier and
    its features that a model is truncated to.
    """

    points: list[VariableMap]
    """
    The value of the identifier and of every feature, one point per object.
    """

    identifier: krrood.random_events.variable.Symbolic
    """
    The variable whose values tell the objects apart.
    """

    @cached_property
    def event(self) -> Event:
        """
        The event of every point.
        """
        return Event.from_simple_sets(
            *(SimpleEvent.from_data(point) for point in self.points)
        )

    def features_in(
        self,
        *,
        modelled_variables: Collection[krrood.random_events.variable.Variable],
    ) -> list[krrood.random_events.variable.Variable]:
        """
        :param modelled_variables: The variables of a model.
        :return: The variables of the model the points give values of.
        """
        return [
            variable_ for variable_ in modelled_variables if variable_ in self.points[0]
        ]

    def events_over_features(
        self,
        *,
        modelled_variables: Collection[krrood.random_events.variable.Variable],
    ) -> EventsOverVariables | None:
        """
        :param modelled_variables: The variables of a model.
        :return: The features of every point that the model has a variable of, as model
            samples; ``None`` if it has none but the identifier.
        """
        features = [
            variable_
            for variable_ in self.features_in(modelled_variables=modelled_variables)
            if variable_ != self.identifier
        ]
        if not features:
            return None
        return EventsOverVariables(
            variables=features,
            events=np.array(
                [
                    [
                        UnderspecifiedParameters._value_to_model_sample(
                            variable_=variable_, value=point[variable_]
                        )
                        for variable_ in features
                    ]
                    for point in self.points
                ],
                dtype=float,
            ),
        )

    def event_of_points_of_positive_density(
        self, *, features: EventsOverVariables, log_likelihoods: np.ndarray
    ) -> Event | None:
        """
        :param features: The :meth:`events_over_features` of the points for a model.
        :param log_likelihoods: The log-likelihood the model gives every row of them.
        :return: The event of the points whose features the model gives a positive
            density, the first only of points whose features in the model are equal,
            as :meth:`DomainObjectChoice.value_in` chooses; ``None`` if no point
            has one.
        """
        kept = {}
        for point, sample, log_likelihood in zip(
            self.points, map(tuple, features.events), log_likelihoods
        ):
            if log_likelihood > -np.inf and sample not in kept:
                kept[sample] = SimpleEvent.from_data(point)
        if not kept:
            return None
        return Event.from_simple_sets(*kept.values())


@dataclass(kw_only=True)
class SampleColumn:
    """
    How one column of the samples of a probabilistic model binds the variable assigned
    to an attribute of a match's pattern.
    """

    index: int
    """
    The index of the column.
    """

    assigned_variable: SymbolicExpression
    """
    The variable assigned to the attribute, which the column binds.
    """

    values_by_sample_value: dict[int, Hashable] | None = None
    """
    The value of the attribute for every position a symbolic column holds, or ``None``
    if the samples are the values themselves.
    """

    is_integer: bool = False
    """
    Whether the attribute holds whole numbers, which the samples store as floats.
    """

    def value_in(self, *, sample: np.ndarray) -> Any:
        """
        :param sample: A sample of the model.
        :return: The value the sample gives the assigned variable.
        """
        value = sample[self.index]
        if self.values_by_sample_value is not None:
            return self.values_by_sample_value[int(value)]
        if self.is_integer:
            return int(value)
        return value.item()


@dataclass(kw_only=True)
class RandomVariableGeneration(UnstatedFieldGeneration):
    """
    Generating the unstated fields of a pattern as random variables of a model.
    """

    def can_generate(self, *, unstated_field: FactoryParameter) -> bool:
        """
        A field of a type a random variable takes can be generated, a field declared to
        hold a class, ``type[X]``, as one over the classes it allows.
        """
        declared_class_type = UnderspecifiedParameters._process_attribute_match_type(
            type_=unstated_field.resolved_type
        )
        value_type = (
            declared_class_type
            if get_origin(declared_class_type) is type
            else UnderspecifiedParameters._process_attribute_match_type(
                type_=unstated_field.type_endpoint
            )
        )
        return not unstated_field.holds_collection and is_variable_type(value_type)

    def value_to_generate(self, *, unstated_field: FactoryParameter) -> Any:
        """
        Unlike :meth:`~UnstatedFieldGeneration.value_to_generate`, a field holding a
        class stored through an alternative mapping is generated as a pattern of the
        mapping, whose fields the model learned.
        """
        mapping = (
            None
            if unstated_field.dataclass_type is None
            else get_alternative_mapping(unstated_field.dataclass_type)
        )
        if mapping is None:
            return super().value_to_generate(unstated_field=unstated_field)
        return Match(
            _factory_=mapping,
            _declared_type_=unstated_field.dataclass_type,
            _value_conversion_=mapping.to_domain_object,
        )()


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

    _truncations_of_variables: list[Event | DomainObjectPoints] = field(
        init=False, default_factory=list
    )
    """
    What the variables of the pattern truncate a model to, in their order: the event of
    a variable over values, the points of a variable over objects.
    """

    _symbolic_expression_event_cache: dict[
        SymbolicExpression,
        tuple[
            Event | DomainObjectPoints,
            dict[str, krrood.random_events.variable.Variable],
        ],
    ] = field(init=False, default_factory=dict)
    """
    A cache for events that are created from symbolic expressions.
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
    the objects, computed once for every variable over the same objects; parameters over
    one unchanged world may share them.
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
            conditions_root=and_(*conditions)
        )
        if conditions:
            self.truncation_assignments_from_where_conditions = (
                self._random_event_compiler.translate()
            )
        _ = self.variables  # make variables available
        self._extract_effect_variables_from_causes_effect_conditions()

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

        for attribute_match in self.statement._matches_with_variables_:
            if attribute_match.assigned_value is None:
                continue

            result.update(
                self._extract_variables_from_attribute_match(
                    attribute_match=attribute_match
                )
            )

        return result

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
        conditioned = model.conditional(
            point=self.conditioning_assignments_from_literal_values
        ).distribution
        if conditioned is None:
            return None

        if self.truncation_assignments_from_where_conditions:
            truncated = conditioned.truncated(
                event=self.truncation_assignments_from_where_conditions
            ).distribution
        else:
            truncated = conditioned
        if truncated is None:
            return None

        return self.apply_krrood_variable_truncation(model=truncated)

    @property
    def truncation_assignments_from_krrood_variables(self) -> list[Event]:
        """
        The events the variables of the pattern truncate a model to, such as the objects
        a variable ranges over.

        Unlike conditioning, a truncation to them does not change the weights of sum
        nodes in probabilistic circuits.
        """
        return [
            truncation.event
            if isinstance(truncation, DomainObjectPoints)
            else truncation
            for truncation in self._truncations_of_variables
        ]

    def apply_krrood_variable_truncation(
        self, *, model: ProbabilisticModel
    ) -> ProbabilisticModel | None:
        """
        Truncate ``model`` on this match's symbolic-variable-assignment constraints
        (e.g. ``z=variable(int, domain=[1, 2, 3])``), if any.

        :param model: The model to truncate.
        :return:``model`` unchanged if there are no such constraints, the truncated
            model otherwise, or ``None`` if truncating leaves no solution.
        """
        if not self._truncations_of_variables:
            return model
        modelled_variables = model.variables
        features_of_points = {
            id(truncation): truncation.events_over_features(
                modelled_variables=modelled_variables
            )
            for truncation in self._truncations_of_variables
            if isinstance(truncation, DomainObjectPoints)
        }
        featured = [
            (truncation, features_of_points[id(truncation)])
            for truncation in self._truncations_of_variables
            if features_of_points.get(id(truncation)) is not None
        ]
        log_likelihoods = dict(
            zip(
                (id(truncation) for truncation, _ in featured),
                model.marginal_log_likelihoods(
                    event_groups=[features for _, features in featured]
                ),
            )
        )
        events = [
            (
                truncation.event_of_points_of_positive_density(
                    features=features_of_points[id(truncation)],
                    log_likelihoods=log_likelihoods[id(truncation)],
                )
                if id(truncation) in log_likelihoods
                else truncation.event
                if isinstance(truncation, DomainObjectPoints)
                else truncation
            )
            for truncation in self._truncations_of_variables
            if not isinstance(truncation, DomainObjectPoints)
            or truncation.features_in(modelled_variables=modelled_variables)
        ]
        if any(event is None for event in events):
            return None
        if not events:
            return model
        truncated = model
        for event in self._merged_truncation_events(events=events):
            truncated = truncated.truncated(
                event=event, singleton_allowed=True
            ).distribution
            if truncated is None:
                return None
        return truncated

    def _merged_truncation_events(self, *, events: list[Event]) -> list[Event]:
        """
        :param events: Events to truncate a model by, each over some of the variables.
        :return: Events over every variable that truncate a model as all of them do:
            the events of one point merged into one, every other event alone, so their
            points are never multiplied.
        """
        events_of_one_point = [event for event in events if len(event.simple_sets) == 1]
        events_of_more_points = [
            event for event in events if len(event.simple_sets) != 1
        ]
        merged = []
        if events_of_one_point:
            assignments = {}
            for event in events_of_one_point:
                [point] = event.simple_sets
                for variable_, value in point.items():
                    assignments[variable_] = (
                        value.intersection_with(other=assignments[variable_])
                        if variable_ in assignments
                        else value
                    )
            complete_event = SimpleEvent.from_data(assignments).as_composite_set()
            complete_event.fill_missing_variables(variables=self.variables.values())
            merged.append(complete_event)
        for event in events_of_more_points:
            complete_event = copy.deepcopy(event)
            complete_event.fill_missing_variables(variables=self.variables.values())
            merged.append(complete_event)
        return merged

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
        type_ = self._process_attribute_match_type(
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
        type_ = self._process_attribute_match_type(type_=krrood_variable._type_)

        holds_classes = get_origin(type_) is type
        if (
            is_variable_type(type_)
            and not isinstance(value, compatible_types)
            and not (holds_classes and isinstance(value, type))
            and not isinstance(value, (list, tuple, set))
            and not isinstance(value, EllipsisType)
        ):
            raise AssignedValueOfIncompatibleType(attribute_type=type_, value=value)

        if isinstance(value, EllipsisType) and not is_variable_type(type_):
            raise InvalidEllipsis(type_=type_)

        if isinstance(value, EllipsisType):
            return {name: variable_from_name_and_type(name=name, type_=type_)}

        if holds_classes:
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

            type_ = self._process_attribute_match_type(type_=type(element))
            if isinstance(element, EllipsisType) and not issubclass(
                type_, compatible_types
            ):
                raise InvalidEllipsis(type_=type_)

            indexed_name = f"{name}[{index}]"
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
        type_ = self._process_attribute_match_type(
            type_=attribute_match.assigned_variable._type_
        )
        if attribute_match.assigned_value in self._symbolic_expression_event_cache:
            return self._symbolic_expression_event_cache[
                attribute_match.assigned_value
            ][1]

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
        type_ = self._process_attribute_match_type(
            type_=attribute_match.assigned_variable._type_
        )
        re_variable = variable_from_name_and_type(name=name, type_=type_)
        result = {re_variable.name: re_variable}

        if isinstance(type_, EnumType):
            simple_events = [
                SimpleEvent.from_data(
                    {re_variable: Set.from_iterable(iterable=domain_objects)}
                )
            ]
        else:
            simple_events = [
                SimpleEvent.from_data({re_variable: singleton(obj)})
                for obj in domain_objects
            ]
        self._truncations_of_variables.append(Event.from_simple_sets(*simple_events))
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
            extractor = FeatureExtractor.from_instances(instances=domain_objects)
            self.feature_values_of_objects[key] = FeatureValuesOfObjects(
                extractor=extractor,
                values=[
                    extractor.apply_mapping(instance=domain_object)
                    for domain_object in domain_objects
                ],
                hashes=[hash(domain_object) for domain_object in domain_objects],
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
        feature_values = self._feature_values_of(domain_objects=domain_objects)
        hashes = feature_values.hashes
        path = attribute_match.name_from_variable_access_path

        result = {}
        feature_variables = []
        for feature in feature_values.extractor.features:
            name = f"{path}.{feature.get_clean_name_from_mapped_variable()}"
            re_variable = variable_from_name_and_type(name=name, type_=feature._type_)
            result[re_variable.name] = re_variable
            feature_variables.append(re_variable)
            self._domain_object_features[re_variable.name] = DomainObjectFeature(
                attribute_match=attribute_match, variable=re_variable
            )

        identifier_variable = krrood.random_events.variable.Symbolic(
            name=path, domain=feature_values.identifier_domain
        )
        result[identifier_variable.name] = identifier_variable

        points = []
        for hash_, current_feature_values in zip(hashes, feature_values.values):
            data = VariableMap({identifier_variable: hash_})
            for re_variable, value in zip(feature_variables, current_feature_values):
                data[re_variable] = value
                self._domain_object_features[re_variable.name].values_by_object_hash[
                    hash_
                ] = value
            points.append(data)

        domain_object_points = DomainObjectPoints(
            points=points, identifier=identifier_variable
        )
        self._truncations_of_variables.append(domain_object_points)
        self._symbolic_expression_event_cache[attribute_match.assigned_value] = (
            domain_object_points,
            result,
        )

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
        choices = self._domain_object_choices_of(variables=variables, columns=columns)
        for sample in samples:
            yield {
                **{
                    column.assigned_variable._id_: column.value_in(sample=sample)
                    for column in columns
                },
                **{
                    choice.assigned_variable._id_: choice.value_in(sample=sample)
                    for choice in choices
                },
            }

    def _domain_object_choices_of(
        self,
        *,
        variables: list[krrood.random_events.variable.Variable],
        columns: list[SampleColumn],
    ) -> list[DomainObjectChoice]:
        """
        :param variables: The variables of a model, in the order of the columns of its
            samples.
        :param columns: The columns of the samples that bind variables of the pattern.
        :return: How the samples bind every pattern variable ranging over objects that
            no column binds, by the features of the objects the samples hold.
        """
        bound = {column.assigned_variable._id_ for column in columns}
        column_by_name = {
            variable_.name: index for index, variable_ in enumerate(variables)
        }
        features_by_assigned_variable: dict[int, list[DomainObjectFeature]] = {}
        for feature in self._domain_object_features.values():
            if feature.variable.name in column_by_name:
                features_by_assigned_variable.setdefault(
                    feature.attribute_match.assigned_variable._id_, []
                ).append(feature)
        return [
            DomainObjectChoice(
                assigned_variable=features[0].attribute_match.assigned_variable,
                domain_objects=self._domain_objects_of(
                    assigned_value=features[0].attribute_match.assigned_value
                ),
                features_by_column={
                    column_by_name[feature.variable.name]: feature
                    for feature in features
                },
            )
            for assigned_variable_id, features in features_by_assigned_variable.items()
            if assigned_variable_id not in bound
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

    def _domain_objects_of(self, *, assigned_value: SymbolicExpression) -> list[Any]:
        """
        :param assigned_value: An expression assigned to an attribute of the match.
        :return: The values `assigned_value` evaluates to, the same objects on every
            call.
        """
        if assigned_value not in self._domain_objects_cache:
            self._domain_objects_cache[assigned_value] = assigned_value.tolist()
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
        attribute_match = self._attribute_match_of(variable_=variable_)
        if (
            attribute_match is not None
            and attribute_match.assigned_variable._id_ in bindings
        ):
            return self._value_to_model_sample(
                variable_=variable_,
                value=bindings[attribute_match.assigned_variable._id_],
                attribute_match=attribute_match,
            )
        domain_object_feature = self._domain_object_features.get(variable_.name)
        if (
            domain_object_feature is not None
            and domain_object_feature.attribute_match.assigned_variable._id_ in bindings
        ):
            domain_object = bindings[
                domain_object_feature.attribute_match.assigned_variable._id_
            ]
            return self._value_to_model_sample(
                variable_=variable_,
                value=domain_object_feature.value_of(domain_object=domain_object),
            )
        if variable_ in self.conditioning_assignments_from_literal_values:
            return self._value_to_model_sample(
                variable_=variable_,
                value=self.conditioning_assignments_from_literal_values[variable_],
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

    @classmethod
    def _value_to_model_sample(
        cls,
        *,
        variable_: krrood.random_events.variable.Variable,
        value: Any,
        attribute_match: AttributeMatch | None = None,
    ) -> Any:
        """
        The inverse of :meth:`SampleColumn.value_in`.

        :param variable_: A variable of a probabilistic model.
        :param value: A value of the attribute the variable corresponds to.
        :param attribute_match: The attribute match the variable corresponds to, if the
            statement has one.
        :return: The value the model samples for the variable to stand for the given
            value.
        :raises ValueOutsideVariableDomain: If the value is outside the domain of a
            symbolic variable.
        """
        if attribute_match is not None and cls._is_assigned_a_domain_variable(
            attribute_match=attribute_match
        ):
            return cls._single_sample_value(
                variable_=variable_,
                value=value,
                sample_values=[
                    index
                    for element, index in variable_.domain.element_indices.items()
                    if element == hash(value)
                ],
            )
        if not variable_.is_numeric:
            return cls._single_sample_value(
                variable_=variable_,
                value=value,
                sample_values=[
                    domain_value.element_index
                    for domain_value in variable_.domain
                    if domain_value.element == value
                ],
            )
        return value

    @staticmethod
    def _single_sample_value(
        *,
        variable_: krrood.random_events.variable.Variable,
        value: Any,
        sample_values: list[Any],
    ) -> Any:
        """
        :param variable_: A symbolic variable of a model.
        :param value: A value of the attribute the variable corresponds to.
        :param sample_values: The values a sample of the variable holds for the value.
        :return: The one value a sample of the variable holds for the value.
        :raises ValueOutsideVariableDomain: If a sample of the variable holds no value
            for the value, as it is outside the variable's domain.
        """
        if not sample_values:
            raise ValueOutsideVariableDomain(variable=variable_, value=value)
        [sample_value] = sample_values
        return sample_value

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

    @staticmethod
    def _process_attribute_match_type(*, type_: Any) -> Any:
        """
        Process the type of an attribute matches assigned variable such that there are
        no unions: a union holding one ``type[X]``, such as ``type[X] | None``, is
        ``type[X]``.

        :param type_: The type to process
        :return: The processed type.
        """
        if not isinstance(type_, UnionType):
            return type_
        types = get_args(type_)
        class_types = [member for member in types if get_origin(member) is type]
        if len(class_types) == 1:
            return class_types[0]
        return most_appropriate_variable_type(types)


@dataclass(kw_only=True)
class SelectedAttributesParameters(ModelQueryParameters):
    """
    A class that extracts all necessary information from a bare selection of attributes
    and binds it together.

    This serves the same role as :class:`UnderspecifiedParameters` does for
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
