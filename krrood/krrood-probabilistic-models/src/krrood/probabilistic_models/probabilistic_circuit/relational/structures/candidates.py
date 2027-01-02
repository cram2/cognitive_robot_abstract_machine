"""
The structures of a relational circuit whose likelihood is worth computing.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import (
    Collection,
    Hashable,
)
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from sortedcontainers import SortedSet
from typing_extensions import TYPE_CHECKING

from krrood.entity_query_language.query.match import Match
from krrood.parametrization.feature_extraction.collection_association import (
    CollectionAssociation,
)
from krrood.parametrization.parameterizer import UnderspecifiedParameters
from krrood.parametrization.pattern_variable_domains import (
    DomainObjectPoints,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.conditions import (
    StructureConditionTranslator,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.distributions import (
    CircuitStructureDistribution,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.likelihoods import (
    CandidateSelection,
    ParameterizedCandidate,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.open_structure_limits import (
    StructureSelectionProgress,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.part_patterns import (
    PartStructureCombination,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.part_positions import (
    PartClasses,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.stated_structures import (
    StructureCandidate,
    WeightedStructure,
)
from krrood.probabilistic_models.probabilistic_model import EventsOverVariables
from krrood.random_events.product_algebra import Event, SimpleEvent
from krrood.random_events.variable import Variable

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_circuit.relational.structures.grounding import (
        StructureGrounding,
    )


# %% choosing candidates


@dataclass(kw_only=True)
class StructureCandidateFactory:
    """
    Gives the structures of a circuit that are weighed by what a query states, each with
    the structures of its parts and its parameters.
    """

    grounding: StructureGrounding
    """
    The grounding whose structures are candidates.
    """

    _exclusions_of_objects: dict[Hashable, bool] = field(
        init=False, repr=False, default_factory=dict
    )
    """
    Whether the class circuit gives none of some objects a density, keyed by the
    features of the objects.
    """

    # %% structures with those of their parts

    def initial_candidates(
        self, *, structures: list[WeightedStructure]
    ) -> list[StructureCandidate]:
        """
        :param structures: Structures of the relations of the circuit.
        :return: Each of them as a candidate, before the structures of its parts, with
            the log of the probability the class circuit gives it as its prior.
        """
        [log_priors] = self.grounding.class_circuit.log_likelihoods_under_marginals(
            event_groups=[
                EventsOverVariables(
                    variables=self.grounding.relational_circuit.position_variables,
                    events=np.array(
                        [
                            [
                                value
                                for name, template in self.grounding.templates.items()
                                for value in template.position_value_indices(
                                    part_classes=structure.part_classes[name]
                                )
                            ]
                            for structure in structures
                        ]
                    ),
                )
            ]
        )
        return [
            StructureCandidate(structure=structure, log_prior=float(log_prior))
            for structure, log_prior in zip(structures, log_priors)
        ]

    def structure_candidates(
        self,
        *,
        distribution: CircuitStructureDistribution,
        constrained_names: Collection[str] = (),
    ) -> list[StructureCandidate]:
        """
        :param distribution: The distribution over structures of the circuit.
        :param constrained_names: The names of the variables that conditions on an
            object the instance is a part of constrain.
        :return: The most probable structures, each with every structure of the parts
            that the query constrains, without the conditions of the parts.
        """
        structures = distribution.most_probable_structures(
            limits=self.grounding.open_structure_limits
        )
        return self.grounding.open_structure_limits.most_probable_structures(
            structures=[
                candidate
                for initial_candidate in self.initial_candidates(structures=structures)
                for candidate in self.candidates_with_parts(
                    candidate=initial_candidate, constrained_names=constrained_names
                )
            ],
            log_weight=lambda candidate: candidate.structure.log_weight,
        )

    def select_candidates(
        self, *, distribution: CircuitStructureDistribution
    ) -> CandidateSelection:
        """
        :param distribution: The distribution over structures of the circuit.
        :return: The most probable structures, as :meth:`structure_candidates` gives
            them, but with those a part of which no object fits set apart, which do not
            count towards the limits.
        """
        selection = CandidateSelection()
        progress = StructureSelectionProgress(
            limits=self.grounding.open_structure_limits
        )
        structures = distribution.structures_by_probability()
        while not progress.is_complete and (
            batch := list(
                itertools.islice(
                    structures,
                    self.grounding.open_structure_limits.maximum_number_of_structures,
                )
            )
        ):
            for initial_candidate in self.initial_candidates(structures=batch):
                if progress.is_complete:
                    return selection
                candidates = [
                    self.parameterize_candidate(candidate=candidate)
                    for candidate in self.candidates_with_parts(
                        candidate=initial_candidate, constrained_names=()
                    )
                ]
                number_of_possible = len(selection.possible)
                for candidate in candidates:
                    if self.is_ruled_out_by_objects(candidate=candidate):
                        selection.impossible.append(candidate)
                    else:
                        selection.possible.append(candidate)
                progress.count_structure(
                    probability=float(np.exp(initial_candidate.structure.log_weight)),
                    is_possible=len(selection.possible) > number_of_possible,
                )
        return selection

    def candidates_of_pattern(
        self, *, pattern: Match, constrained_names: Collection[str]
    ) -> list[StructureCandidate]:
        """
        :param pattern: A pattern of the class of the circuit that stands for a part.
        :param constrained_names: As :meth:`structure_candidates` takes them.
        :return: The :meth:`structure_candidates` of the pattern; none if it allows no
            structure.
        """
        self.grounding.field_generation.state_fields_to_generate(expression=pattern)
        alternative = self.grounding.structure_alternative(alternative=pattern)
        if not self.grounding.templates:
            if not alternative.condition_translator.admits(part_classes=PartClasses()):
                return []
            return [
                StructureCandidate(
                    structure=WeightedStructure(
                        query=pattern._pattern_copy_(
                            replaced_values={},
                            satisfied_conditions=pattern._conditions_beyond_implied_domains_,
                        ),
                        part_classes=PartClasses(),
                        parameter_condition=alternative.condition_translator.parameter_condition(
                            part_classes=PartClasses()
                        ),
                    ),
                    log_prior=0.0,
                )
            ]
        distribution = self.grounding.distribution_given_owner(
            alternatives=[alternative]
        )
        if distribution is None:
            return []
        return self.structure_candidates(
            distribution=distribution, constrained_names=constrained_names
        )

    def candidates_with_parts(
        self, *, candidate: StructureCandidate, constrained_names: Collection[str]
    ) -> list[StructureCandidate]:
        """
        :param candidate: A structure of the relations of the circuit.
        :param constrained_names: As :meth:`structure_candidates` takes them.
        :return: The structure with every combination of the structures of the parts
            the query constrains; none where a condition needs a part it lacks.
        """
        query = candidate.structure.query
        condition = candidate.structure.parameter_condition
        names = {
            *constrained_names,
            *(variable.name for variable in (condition.variables if condition else ())),
        }
        combinations = [
            PartStructureCombination(
                log_weight=candidate.structure.log_weight, log_prior=candidate.log_prior
            )
        ]
        for part in self.grounding.patterns_of_parts(query=query):
            if not part.is_constrained_by(names=names):
                continue
            candidates_of_part = part.grounding.candidate_factory.candidates_of_pattern(
                pattern=part.pattern,
                constrained_names=part.names_within(names=names),
            )
            combinations = (
                self.grounding.open_structure_limits.most_probable_structures(
                    structures=[
                        combination.combine_with_part(
                            part=part, candidate=candidate_of_part
                        )
                        for combination in combinations
                        for candidate_of_part in candidates_of_part
                    ],
                    log_weight=lambda combination: combination.log_weight,
                )
            )
        result = []
        for combination in combinations:
            query_with_parts = self.grounding.replace_parts(
                query=query, replaced_parts=combination.replaced_parts
            )
            conditions = list(combination.conditions)
            if condition is not None:
                conditions.append(
                    self.condition_on_present_parts(
                        condition=condition, query=query_with_parts
                    )
                )
            if any(part_condition.is_empty() for part_condition in conditions):
                continue
            result.append(
                StructureCandidate(
                    structure=dataclasses.replace(
                        candidate.structure,
                        query=query_with_parts,
                        parameter_condition=(
                            Event.intersection(events=conditions)
                            if conditions
                            else None
                        ),
                        log_weight=combination.log_weight,
                    ),
                    log_prior=combination.log_prior,
                )
            )
        return result

    # %% conditions on parts of parts

    def condition_on_present_parts(self, *, condition: Event, query: Match) -> Event:
        """
        :param condition: A condition on the parameters of a structure.
        :param query: The query that states the structure, and those of the parts the
            condition constrains.
        :return: The condition, every part counted from the start; it does not hold
            where it constrains a parameter of a part that is not there.
        """
        names = {
            variable: self.parameter_name_in(name=variable.name, query=query)
            for variable in condition.variables
        }
        if all(variable.name == name for variable, name in names.items()):
            return condition
        kept = []
        for simple_set in condition.simple_sets:
            if any(
                names[variable] is None and simple_set.constrains(variable=variable)
                for variable in simple_set.variables
            ):
                continue
            kept.append(
                SimpleEvent.from_constraints(
                    constraints=(
                        (dataclasses.replace(variable, name=names[variable]), values)
                        for variable, values in simple_set.items()
                        if names[variable] is not None
                    )
                )
            )
        return Event.from_simple_sets(*kept).make_disjoint()

    def parameter_name_in(self, *, name: str, query: Match) -> str | None:
        """
        :param name: The name of a parameter of an instance or of a part in it, which
            may count parts from the end.
        :param query: The query that states the structure of the instance.
        :return: The name, every part counted from the start; ``None`` if the instance
            lacks the part or the class of the part does not declare the parameter.
        """
        for relation_name, template in self.grounding.templates.items():
            relation = template.relation
            if not name.startswith(
                (
                    f"{relation.qualified_field_name}[",
                    f"{relation.qualified_field_name}.",
                )
            ):
                continue
            parts = list(relation.stated_parts_in(query=query))
            for index in range(-len(parts), len(parts)):
                prefix = f"{relation.part_name(index=index)}."
                if not name.startswith(prefix):
                    continue
                part, name_in_part = parts[index], name.removeprefix(prefix)
                name_from_the_start = relation.part_name(index=index % len(parts))
                part_class = CollectionAssociation.concrete_part_class(part=part)
                if (
                    "[" not in name_in_part
                    and StructureConditionTranslator.declared_type(
                        circuit=template.template_of_part_class(part_class=part_class),
                        attribute_names=name_in_part.split("."),
                    )
                    is None
                ):
                    return None
                if not isinstance(part, Match):
                    return f"{name_from_the_start}.{name_in_part}"
                nested_name = self.grounding.grounding_of_part(
                    relation_name=relation_name, part_class=part_class
                ).candidate_factory.parameter_name_in(
                    name=f"{part_class.__name__}.{name_in_part}", query=part
                )
                return (
                    None
                    if nested_name is None
                    else name_from_the_start
                    + nested_name.removeprefix(part_class.__name__)
                )
            return None
        return name

    # %% what the objects rule out

    def factories_by_part_name(
        self, *, query: Match
    ) -> dict[str, StructureCandidateFactory]:
        """
        :param query: A query of the class of the circuit that states every part of its
            relations.
        :return: This factory and that of every part the query states and of the parts
            nested in them, keyed by what the names of their variables begin with.
        """
        class_name = self.grounding.relational_circuit.class_.__name__
        factories = {class_name: self}
        for part in self.grounding.patterns_of_parts(query=query):
            factories.update(
                {
                    part.name + name.removeprefix(part.class_name): factory
                    for name, factory in part.grounding.candidate_factory.factories_by_part_name(
                        query=part.pattern
                    ).items()
                }
            )
        return factories

    @cached_property
    def _variables_of_class_circuit(self) -> SortedSet[Variable]:
        """
        The variables of the class circuit.
        """
        return self.grounding.class_circuit.variables

    def modelled_variables(
        self, *, name: str, parameters: UnderspecifiedParameters
    ) -> dict[Variable, Variable]:
        """
        :param name: What the names of the variables of an instance of the class of the
            circuit begin with in the parameters.
        :param parameters: The parameters of a structure that holds the instance.
        :return: The variable of the class circuit for every variable of the instance
            it models.
        """
        class_name = self.grounding.relational_circuit.class_.__name__
        return {
            parameters.variables[qualified_name]: variable
            for variable in self._variables_of_class_circuit
            if (qualified_name := name + variable.name.removeprefix(class_name))
            in parameters.variables
        }

    def parameterize_candidate(
        self, *, candidate: StructureCandidate
    ) -> ParameterizedCandidate:
        """
        :param candidate: A structure of the relations of the circuit.
        :return: The structure with its parameters, a part that nothing constrains given
            a sampled structure, which the likelihood does not depend on.
        """
        statement = self.grounding.sample_structures_of_parts(
            query=candidate.structure.query
        )
        parameters = UnderspecifiedParameters(
            statement=statement,
            field_generation=self.grounding.field_generation,
            parameter_condition=candidate.structure.parameter_condition,
            feature_values_of_objects=self.grounding.feature_values_of_objects,
        )
        return ParameterizedCandidate(
            candidate=candidate,
            parameters=parameters,
            choices=parameters.modelled_choices(
                modelled_variables={
                    variable
                    for name, factory in self.factories_by_part_name(
                        query=statement
                    ).items()
                    for variable in factory.modelled_variables(
                        name=name, parameters=parameters
                    )
                }
            ),
        )

    def is_ruled_out_by_objects(self, *, candidate: ParameterizedCandidate) -> bool:
        """
        :param candidate: A structure of the relations of the circuit.
        :return: Whether a part of it chooses among objects that parts of its class
            never have in any structure; never for a structure whose probability the
            query changes by more than its choices.
        """
        if not candidate.states_only_choices:
            return False
        parameters = candidate.parameters
        return any(
            factory.excludes_objects(
                domain=domain,
                modelled_variables=factory.modelled_variables(
                    name=name, parameters=parameters
                ),
            )
            for name, factory in self.factories_by_part_name(
                query=parameters.statement
            ).items()
            for domain in parameters.domains_of_objects
        )

    def excludes_objects(
        self,
        *,
        domain: DomainObjectPoints,
        modelled_variables: dict[Variable, Variable],
    ) -> bool:
        """
        :param domain: Objects.
        :param modelled_variables: The variable of the class circuit for variables of
            the features of the objects.
        :return: Whether the class circuit gives none of the objects a density.
        """
        features = domain.features_to_score(modelled_variables=modelled_variables)
        if features is None:
            return False
        variables = [modelled_variables[variable] for variable in features.variables]
        key = (
            tuple(variable.name for variable in variables),
            features.events.tobytes(),
        )
        if key not in self._exclusions_of_objects:
            [log_likelihoods] = self.grounding.class_circuit.marginal_log_likelihoods(
                event_groups=[
                    EventsOverVariables(variables=variables, events=features.events)
                ]
            )
            self._exclusions_of_objects[key] = bool(np.all(log_likelihoods == -np.inf))
        return self._exclusions_of_objects[key]
