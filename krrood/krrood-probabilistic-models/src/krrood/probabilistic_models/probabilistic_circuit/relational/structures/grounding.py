"""
The distribution over the structures a query of a relational circuit allows: which parts
of which concrete classes each relation holds, and in which order.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
from collections.abc import (
    Hashable,
    Mapping,
    Set,
)
from dataclasses import dataclass, field
from functools import cached_property

from typing_extensions import TYPE_CHECKING

from krrood.class_diagrams.values_by_field import ValuesByField
from krrood.entity_query_language.factories import and_
from krrood.entity_query_language.operators.core_logical_operators import (
    OR,
)
from krrood.entity_query_language.query.match import Match
from krrood.parametrization.feature_extraction.collection_association import (
    CollectionAssociation,
)
from krrood.parametrization.parameterizer import UnderspecifiedParameters
from krrood.parametrization.pattern_variable_domains import (
    FeatureValuesOfObjects,
)
from krrood.parametrization.random_variable_generation import (
    RandomVariableGeneration,
    RelationGeneration,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.alternatives import (
    PatternAlternatives,
    PatternOrAlternatives,
    StructureAlternative,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.candidates import (
    StructureCandidateFactory,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.conditions import (
    StructureConditionTranslator,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.distributions import (
    CircuitStructureDistribution,
    EnumeratedStructureDistribution,
    StructureDistribution,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.exceptions import (
    CausalQueryLeavesStructureOpenError,
    NoPossibleStructureError,
    SameStructureTwiceError,
    StructureParameterModelsMissingError,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.likelihoods import (
    StructureParameterModels,
    StructureWeighting,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.open_structure_limits import (
    OpenStructureLimits,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.part_patterns import (
    StatedPattern,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.part_positions import (
    PartPosition,
    RelationPartClass,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.stated_parts import (
    StatedParts,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.stated_structures import (
    SampledStructure,
)
from krrood.probabilistic_models.query_results import LogTruncation
from krrood.random_events.product_algebra import Event
from krrood.random_events.variable import Continuous
from krrood.utils import get_class_and_attribute_name

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_circuit.groundable_circuit import (
        GroundableCircuit,
    )
    from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
        CollectionDistributionTemplate,
        RelationalProbabilisticCircuit,
    )
    from krrood.probabilistic_models.probabilistic_model import (
        PartialPointType,
    )


# %% grounding the structures of a query


@dataclass(kw_only=True)
class StructureGrounding:
    """
    Gives the distribution over the structures a query allows, given everything it
    states. What it states about parts weighs only the most probable structures.

    .. note:: The density of a continuous value weighs alternatives against each other
        only if all of them state the value.
    """

    relational_circuit: RelationalProbabilisticCircuit
    """
    The fitted relational circuit whose structures are weighed.
    """

    open_structure_limits: OpenStructureLimits = field(
        default_factory=OpenStructureLimits
    )
    """
    How many parts a relation left open may have, and how many structures are weighed
    by the models of their parameters.
    """

    parameter_models: StructureParameterModels | None = None
    """
    The models of the parameters of the structures, needed only by conditions on
    parameters the class circuit does not model; without them, values stated for parts
    do not weigh the structures.
    """

    field_generation: RandomVariableGeneration = field(
        default_factory=RelationGeneration
    )
    """
    What draws the fields and relations a query does not state.
    """

    validate_samples_with_query: bool = False
    """
    Whether the instances drawn are checked against the query, so that what a condition
    says beyond the model of a structure is left out instead of refused.
    """

    feature_values_of_objects: dict[tuple[int, ...], FeatureValuesOfObjects] = field(
        default_factory=dict
    )
    """
    The features of the objects parts choose among, keyed by the identities of the
    objects, computed once as long as the world they are in is unchanged.
    """

    _groundings_of_parts: dict[RelationPartClass, StructureGrounding] = field(
        init=False, repr=False, default_factory=dict
    )
    """
    The grounding of the parts of every relation and class met so far.
    """

    _structures_of_open_patterns: dict[Hashable, StructureDistribution] = field(
        init=False, repr=False, default_factory=dict
    )
    """
    The structures of patterns that leave every value open, keyed by the fields that are
    generated for them.
    """

    # %% the circuit

    @property
    def templates(self) -> ValuesByField[CollectionDistributionTemplate]:
        """
        The fitted template of every relation of the circuit, keyed by its name.
        """
        return self.relational_circuit.collection_distribution_templates

    @cached_property
    def class_circuit(self) -> GroundableCircuit:
        """
        The fitted circuit of the owner class, every variable named as a query of the
        class names it, also where the class is that of a part.
        """
        circuit = self.relational_circuit.class_probabilistic_circuit
        class_name = self.relational_circuit.class_.__name__
        qualified_variables = {
            variable: dataclasses.replace(
                variable,
                name=get_class_and_attribute_name(class_name, variable.name),
            )
            for variable in circuit.variables
            if not variable.name.startswith(f"{class_name}.")
        }
        if not qualified_variables:
            return circuit
        qualified = copy.deepcopy(circuit)
        qualified.update_variables(new_variables=qualified_variables)
        return qualified

    def grounding_of_part(
        self, *, relation_name: str, part_class: type
    ) -> StructureGrounding:
        """
        :param relation_name: The name of a relation of the circuit.
        :param part_class: The class of a part of the relation.
        :return: The grounding of the structures of parts of that class.
        """
        key = RelationPartClass(relation_name=relation_name, part_class=part_class)
        if key not in self._groundings_of_parts:
            self._groundings_of_parts[key] = StructureGrounding(
                relational_circuit=self.templates[relation_name].template_of_part_class(
                    part_class=part_class
                ),
                open_structure_limits=self.open_structure_limits,
                parameter_models=self.parameter_models,
                field_generation=self.field_generation,
                validate_samples_with_query=self.validate_samples_with_query,
                feature_values_of_objects=self.feature_values_of_objects,
            )
        return self._groundings_of_parts[key]

    @cached_property
    def candidate_factory(self) -> StructureCandidateFactory:
        """
        What gives the structures to weigh by what a query states.
        """
        return StructureCandidateFactory(grounding=self)

    # %% what a query leaves open

    def describes_own_class(self, *, query: Match) -> bool:
        """
        :param query: A query.
        :return: Whether it is a query of the class of the circuit.
        """
        return query._type_ is self.relational_circuit.class_

    def patterns_of_parts(self, *, query: Match) -> list[StatedPattern]:
        """
        :param query: A query.
        :return: The patterns the query states for parts of classes the circuit was
            fitted on; none for a query of another class.
        """
        if not self.describes_own_class(query=query):
            return []
        return [
            StatedPattern(
                pattern=part,
                position=PartPosition(relation_name=name, index=index),
                name=template.relation.part_name(index=index),
                grounding=self.grounding_of_part(
                    relation_name=name, part_class=part._type_
                ),
            )
            for name, template in self.templates.items()
            for index, part in enumerate(template.relation.stated_parts_in(query=query))
            if isinstance(part, Match) and part._type_ in template.relation.part_classes
        ]

    def leaves_structure_open(self, *, query: Match) -> bool:
        """
        :param query: A query of the class of the circuit.
        :return: Whether the query allows more than the one structure it states; a
            query of another class states no structure of the circuit.
        """
        self.field_generation.state_fields_to_generate(expression=query)
        return self.describes_own_class(query=query) and any(
            template.relation.is_left_open_in(query=query)
            for template in self.templates.values()
        )

    def leaves_any_structure_open(self, *, query: Match) -> bool:
        """
        :param query: A query of the class of the circuit.
        :return: Whether the query, a part it states or a part nested in one leaves a
            relation open.
        """
        return self.leaves_structure_open(query=query) or any(
            part.grounding.leaves_any_structure_open(query=part.pattern)
            for part in self.patterns_of_parts(query=query)
        )

    def states_conditions_of_a_part(self, *, query: Match) -> bool:
        """
        :param query: A query of the class of the circuit.
        :return: Whether the pattern of a part the query states, or of a part nested in
            one, has conditions of its own.
        """
        return any(
            bool(part.pattern._conditions_beyond_implied_domains_)
            or part.grounding.states_conditions_of_a_part(query=part.pattern)
            for part in self.patterns_of_parts(query=query)
        )

    def states_parts_without_order(self, *, query: Match) -> bool:
        """
        :param query: A query of the class of the circuit.
        :return: Whether the query states the parts of a relation without order, such
            as a set, whose parts are sampled by the positions of its structure.
        """
        return self.describes_own_class(query=query) and any(
            isinstance(query._kwargs_.get(name), Set)
            for name, template in self.templates.items()
            if not template.relation.is_ordered
        )

    # %% sampling structures

    def structures_to_sample(
        self, *, query: PatternOrAlternatives
    ) -> StructureDistribution | None:
        """
        :param query: A query, or alternatives of them.
        :return: The structures the query allows; ``None`` if it states its one
            structure in an order it can be sampled in and what it states does not
            constrain the structure of any part jointly with it.
        """
        if (
            isinstance(query, OR)
            or self.leaves_structure_open(query=query)
            or self.states_parts_without_order(query=query)
            or self.states_conditions_of_a_part(query=query)
            or (
                query._conditions_beyond_implied_domains_
                and any(
                    part.grounding.leaves_any_structure_open(query=part.pattern)
                    for part in self.patterns_of_parts(query=query)
                )
            )
        ):
            return self.ground(query=query)
        return None

    def sample_structures_of_parts(self, *, query: Match) -> Match:
        """
        :param query: A query of the class of the circuit that states every part of
            its relations.
        :return: The query, every part that leaves a relation of its own open given a
            structure sampled from the circuit of the part's class, in nested parts too.
        """
        replaced_parts = {}
        for part in self.patterns_of_parts(query=query):
            sampled = part.grounding.pattern_with_sampled_structure(
                pattern=part.pattern
            )
            if sampled is not part.pattern:
                replaced_parts[part.position] = sampled
        return self.replace_parts(query=query, replaced_parts=replaced_parts)

    def sample_statements(
        self, *, query: Match, number_of_samples: int
    ) -> list[SampledStructure]:
        """
        :param query: A query as :meth:`sample_structures_of_parts` takes it.
        :param number_of_samples: How many times to sample the structures of its parts.
        :return: Every different combination of structures sampled, with how often.
        """
        samples = {}
        for _ in range(number_of_samples):
            statement = self.sample_structures_of_parts(query=query)
            if statement is query:
                return [
                    SampledStructure(query=query, number_of_samples=number_of_samples)
                ]
            combination = samples.setdefault(
                self.stated_structure(query=statement),
                SampledStructure(query=statement, number_of_samples=0),
            )
            combination.number_of_samples += 1
        return list(samples.values())

    def stated_structure(self, *, query: Match) -> Hashable:
        """
        :param query: A query of the class of the circuit that states every part of its
            relations.
        :return: The classes of its parts and of the parts nested in them, equal for
            two statements of one query exactly if they state the same structure.
        """
        nested_structures = {
            part.position: part.grounding.stated_structure(query=part.pattern)
            for part in self.patterns_of_parts(query=query)
        }
        return tuple(
            (
                name,
                index,
                CollectionAssociation.concrete_part_class(part=part),
                nested_structures.get(PartPosition(relation_name=name, index=index)),
            )
            for name, template in self.templates.items()
            for index, part in enumerate(template.relation.stated_parts_in(query=query))
        )

    def pattern_with_sampled_structure(self, *, pattern: Match) -> Match:
        """
        :param pattern: A pattern of the class of the circuit that stands for a part.
        :return: The pattern, given the structures :meth:`sample_structures_of_parts`
            samples, unresolved where its own relations were open; the
            :meth:`RandomVariableGeneration.value_of_generated_part` of a pattern that
            states nothing.
        """
        if not pattern._kwargs_:
            value = self.field_generation.value_of_generated_part(part=pattern)
            if value is not pattern:
                return value
        if self.leaves_structure_open(query=pattern):
            [sampled] = self.structures_of_pattern(pattern=pattern).sample_structures(
                number_of_samples=1
            )
            pattern = sampled.query._pattern_copy_(replaced_values={})
        return self.sample_structures_of_parts(query=pattern)

    def structures_of_pattern(self, *, pattern: Match) -> StructureDistribution:
        """
        :param pattern: A pattern of the class of the circuit.
        :return: The structures it allows, grounded once for every pattern that
            leaves every value open.
        """
        if not pattern._leaves_every_value_open_:
            return self.ground(query=pattern)
        key = pattern._factory_, frozenset(pattern._kwargs_)
        if key not in self._structures_of_open_patterns:
            self._structures_of_open_patterns[key] = self.ground(
                query=pattern._pattern_copy_(replaced_values={})
            )
        return self._structures_of_open_patterns[key]

    def replace_parts(
        self, *, query: Match, replaced_parts: Mapping[PartPosition, Match]
    ) -> Match:
        """
        :param query: A query of the class of the circuit that states every part of its
            relations.
        :param replaced_parts: Patterns that replace parts of the query, keyed by
            the position of the part.
        :return: A copy of the query with the replaced parts; the query itself if there
            are none.
        """
        if not replaced_parts:
            return query
        replaced_values = {}
        for name in {position.relation_name for position in replaced_parts}:
            relation = self.templates[name].relation
            stated = relation.stated_parts_in(query=query)
            parts = [
                replaced_parts.get(PartPosition(relation_name=name, index=index), part)
                for index, part in enumerate(stated)
            ]
            replaced_values[name] = (
                parts[0] if relation.holds_one_part else type(stated)(parts)
            )
        return query._pattern_copy_(
            replaced_values=replaced_values,
            enumerated_set_types=query._enumerated_set_types_,
        )

    # %% weighing structures

    def ground(self, *, query: PatternOrAlternatives) -> StructureDistribution:
        """
        :param query: A query of the class of the circuit, or alternatives of them.
        :return: The distribution over the structures the query allows, the impossible
            ones left out.
        :raises NoPossibleStructureError: If every structure is impossible.
        :raises SameStructureTwiceError: If two alternatives allow the same structure.
        :raises StructureParameterModelsMissingError: If a condition constrains a
            parameter the class circuit does not model and there are no
            :attr:`parameter_models`.
        :raises ConditionOnUnmodelledParameterError: If these do not model it either,
            unless :attr:`validate_samples_with_query`.
        :raises CausalQueryLeavesStructureOpenError: If the query asks for a cause.
        """
        self.field_generation.state_fields_to_generate(expression=query)
        patterns = PatternAlternatives.from_query(query=query).patterns
        for pattern in patterns:
            if pattern._has_cause_attributes_:
                raise CausalQueryLeavesStructureOpenError(query=pattern)
        alternatives = [
            self.structure_alternative(alternative=pattern) for pattern in patterns
        ]
        constrains_parts = any(
            alternative.needs_parameter_models(variables=self.class_circuit.variables)
            or self.states_conditions_of_a_part(query=alternative.query)
            for alternative in alternatives
        )
        if constrains_parts and self.parameter_models is None:
            raise StructureParameterModelsMissingError(query=query)
        distribution = self.distribution_given_owner(alternatives=alternatives)
        if distribution is None:
            raise NoPossibleStructureError(query=query)
        is_weighed_by_parts = (
            self.parameter_models is not None
            and any(
                alternative.has_part_with_literal
                or alternative.query._ranges_over_values_
                for alternative in alternatives
            )
            and (len(alternatives) > 1 or alternatives[0].is_open)
        )
        if not constrains_parts and not is_weighed_by_parts:
            return distribution
        structures = StructureWeighting(grounding=self).weigh_by_likelihood(
            selection=self.candidate_factory.select_candidates(
                distribution=distribution
            )
        )
        if not structures:
            raise NoPossibleStructureError(query=query)
        return EnumeratedStructureDistribution(structures=structures)

    def structure_alternative(self, *, alternative: Match) -> StructureAlternative:
        """
        :param alternative: A query of the class of the circuit.
        :return: The alternative with the parts it states for every relation and its
            conditions.
        """
        conditions = alternative._conditions_beyond_implied_domains_
        translator = StructureConditionTranslator(
            conditions_root=and_(*conditions) if conditions else None,
            owner_class=self.relational_circuit.class_,
            templates=self.templates,
        )
        return StructureAlternative(
            query=alternative,
            stated_parts={
                name: StatedParts.from_query(
                    query=alternative,
                    template=template,
                    class_circuit=self.class_circuit,
                    field_generation=self.field_generation,
                )
                for name, template in self.templates.items()
            },
            condition_translator=(
                translator.without_inexpressible_conditions()
                if self.validate_samples_with_query
                else translator
            ),
        )

    def distribution_given_owner(
        self, *, alternatives: list[StructureAlternative]
    ) -> CircuitStructureDistribution | None:
        """
        :param alternatives: The alternatives of a query.
        :return: The distribution over their structures given the values they state for
            the owner and their conditions, as far as the class circuit models them;
            ``None`` if every structure is impossible.
        :raises SameStructureTwiceError: If two alternatives allow the same structure,
            as any two alternatives of a class without relations do.
        """
        if not self.templates and len(alternatives) > 1:
            first, second, *_ = alternatives
            raise SameStructureTwiceError(first=first.query, second=second.query)
        structure_events = [
            alternative.allowed_structures_event(limits=self.open_structure_limits)
            for alternative in alternatives
        ]
        for (first, first_event), (second, second_event) in itertools.combinations(
            zip(alternatives, structure_events), 2
        ):
            if not (first_event & second_event).is_empty():
                raise SameStructureTwiceError(first=first.query, second=second.query)
        variables = list(self.class_circuit.variables)
        values = [
            self.values_of_owner(alternative=alternative)
            for alternative in alternatives
        ]
        shared_values = set.intersection(
            *(set(values_of_alternative) for values_of_alternative in values)
        )
        truncations = []
        for alternative, structure_event, point in zip(
            alternatives, structure_events, values
        ):
            event = structure_event.fill_missing_variables_pure(
                variables=variables
            ) & alternative.condition_event(variables=variables)
            truncation = self.class_circuit_given(point=point, event=event)
            if truncation.distribution is None:
                continue
            comparable_point = {
                variable: value
                for variable, value in point.items()
                if variable in shared_values or not isinstance(variable, Continuous)
            }
            truncations.append(
                LogTruncation(
                    distribution=truncation.distribution.marginal(
                        variables=self.relational_circuit.position_variables
                    ),
                    log_probability=(
                        truncation.log_probability
                        if len(comparable_point) == len(point)
                        else self.class_circuit_given(
                            point=comparable_point, event=event
                        ).log_probability
                    ),
                )
            )
        circuit = LogTruncation.mixture(truncations=truncations).distribution
        if circuit is None:
            return None
        return CircuitStructureDistribution(circuit=circuit, alternatives=alternatives)

    def values_of_owner(self, *, alternative: StructureAlternative) -> PartialPointType:
        """
        :param alternative: An alternative of a query.
        :return: The literal values it states for variables of the class circuit.
        """
        statement = alternative.query_without_parts
        if not statement._states_a_literal_:
            return {}
        parameters = UnderspecifiedParameters(
            statement=statement, field_generation=self.field_generation
        )
        variable_by_name = {
            variable.name: variable for variable in self.class_circuit.variables
        }
        return {
            variable_by_name[variable.name]: value
            for variable, value in parameters.conditioning_assignments_from_literal_values.items()
            if variable.name in variable_by_name
        }

    def class_circuit_given(
        self, *, point: PartialPointType, event: Event
    ) -> LogTruncation[GroundableCircuit]:
        """
        :param point: Values of variables of the class circuit.
        :param event: An event over every variable of the class circuit.
        :return: The class circuit conditioned on the values and truncated to the event,
            with the log of their joint density.
        """
        if not point:
            return self.class_circuit.log_truncated(event=event)
        return self.class_circuit.log_conditional(point=point).log_truncated(
            event=event
        )
