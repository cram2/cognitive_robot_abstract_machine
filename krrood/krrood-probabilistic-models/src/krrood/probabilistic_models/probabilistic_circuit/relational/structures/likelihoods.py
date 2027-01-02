"""
How probable structures make what their query states about values.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from collections.abc import (
    Collection,
)
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.special import logsumexp
from typing_extensions import TYPE_CHECKING

from krrood.parametrization.parameterizer import UnderspecifiedParameters
from krrood.parametrization.pattern_variable_domains import (
    ModelledChoices,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.choice_weights import (
    ChoiceWeights,
    WeightedChoices,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.exceptions import (
    ConditionOnUnmodelledParameterError,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.stated_structures import (
    StructureCandidate,
    WeightedStructure,
)
from krrood.probabilistic_models.query_results import LogTruncation
from krrood.random_events.product_algebra import Event
from krrood.random_events.variable import Continuous, Variable

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
        RelationalProbabilisticCircuit,
    )
    from krrood.probabilistic_models.probabilistic_circuit.relational.structures.grounding import (
        StructureGrounding,
    )
    from krrood.probabilistic_models.probabilistic_model import (
        ProbabilisticModel,
    )


# %% the models of the parameters of structures


@dataclass(kw_only=True)
class StructureParameterModels(ABC):
    """
    Gives the model of the parameters of a structure.
    """

    @abstractmethod
    def parameter_model(
        self,
        *,
        relational_circuit: RelationalProbabilisticCircuit,
        parameters: UnderspecifiedParameters,
    ) -> ProbabilisticModel:
        """
        :param relational_circuit: The circuit of the class of the statement.
        :param parameters: The parameters of a statement that states every part of its
            relations, and of the relations of its parts.
        :return: The model of the parameters, neither conditioned on the values the
            statement states nor truncated to its conditions.
        """


@dataclass(kw_only=True)
class ParameterizedCandidate:
    """
    A structure whose likelihood is to be computed, with its parameters.
    """

    candidate: StructureCandidate
    """
    The structure.
    """

    parameters: UnderspecifiedParameters
    """
    The parameters of the structure, with the values and conditions its query states.
    """

    choices: ModelledChoices
    """
    What the structure chooses among the values its fields range over.
    """

    @property
    def states_only_choices(self) -> bool:
        """
        Whether the query states neither a value nor a condition on the parameters, so
        that they do not change the probability of the structure.
        """
        return (
            not self.parameters.conditioning_assignments_from_literal_values
            and self.parameters.truncation_assignments_from_where_conditions is None
        )


@dataclass(kw_only=True)
class CandidateSelection:
    """
    The structures to weigh against each other.
    """

    possible: list[ParameterizedCandidate] = field(default_factory=list)
    """
    The structures whose likelihood is to be computed.
    """

    impossible: list[ParameterizedCandidate] = field(default_factory=list)
    """
    Structures that no object there is to choose from makes possible.
    """


@dataclass(kw_only=True)
class StructureLikelihood:
    """
    How probable a structure makes the values and conditions of its query.
    """

    parameterized_candidate: ParameterizedCandidate
    """
    The structure with its parameters.
    """

    model: ProbabilisticModel
    """
    The model of the parameters.
    """

    @property
    def candidate(self) -> StructureCandidate:
        """
        The structure.
        """
        return self.parameterized_candidate.candidate

    @property
    def parameters(self) -> UnderspecifiedParameters:
        """
        The parameters of the structure.
        """
        return self.parameterized_candidate.parameters

    @cached_property
    def truncation(self) -> LogTruncation[ProbabilisticModel]:
        """
        The model conditioned on the values and truncated to the conditions, with the
        log of their joint density.
        """
        return self.parameters.log_truncated_to_statement(model=self.model)

    @property
    def log_weight(self) -> float:
        """
        The log of the joint density of the structure, the values and the conditions.
        """
        return self.candidate.log_prior + self.truncation.log_probability

    @property
    def log_likelihood_of_domains(self) -> float:
        """
        The log of the likelihood that the structure chooses any of the values its
        fields range over, given the values and the conditions.
        """
        return self.parameters.log_truncated_to_domains(
            model=self.truncation.distribution
        ).log_probability

    @property
    def continuous_values(self) -> set[Variable]:
        """
        The continuous variables whose value is stated, which only have a density.
        """
        return {
            variable
            for variable in self.parameters.conditioning_assignments_from_literal_values
            if isinstance(variable, Continuous)
        }

    def log_weight_without(self, *, ignored_values: Collection[Variable]) -> float:
        """
        :param ignored_values: Variables whose stated value is ignored.
        :return: The :attr:`log_weight` if the query did not state these values.
        """
        return (
            self.candidate.log_prior
            + self.parameters.log_truncated_to_statement(
                model=self.model, ignored_values=ignored_values
            ).log_probability
        )


# %% weighing structures


@dataclass(kw_only=True)
class StructureWeighting:
    """
    Weighs structures by what their query states about the values of their parameters.
    """

    grounding: StructureGrounding
    """
    The grounding whose structures are weighed.
    """

    def weigh_by_likelihood(
        self, *, selection: CandidateSelection
    ) -> list[WeightedStructure]:
        """
        :param selection: Structures of the relations of the circuit.
        :return: Those that can have the values, satisfy the conditions of their queries
            and choose among the objects these offer, each weighed by the log of its
            probability given them.
        """
        likelihoods_of_alternatives: dict[int, list[StructureLikelihood]] = {}
        for candidate in self.grounding.open_structure_limits.most_probable_structures(
            structures=selection.possible,
            log_weight=lambda possible: possible.candidate.structure.log_weight,
        ):
            likelihoods_of_alternatives.setdefault(
                candidate.candidate.structure.alternative_index, []
            ).append(self.structure_likelihood(candidate=candidate))
        if not likelihoods_of_alternatives:
            return []
        values_of_alternatives = {
            index: set.union(*(item.continuous_values for item in likelihoods))
            for index, likelihoods in likelihoods_of_alternatives.items()
        }
        shared_values = set.intersection(*values_of_alternatives.values())
        possible: list[StructureLikelihood] = []
        weighted_choices: list[WeightedChoices] = []
        for index, likelihoods in likelihoods_of_alternatives.items():
            log_weight = logsumexp([item.log_weight for item in likelihoods])
            if log_weight == -np.inf:
                continue
            ignored_values = values_of_alternatives[index] - shared_values
            comparable_log_weight = (
                logsumexp(
                    [
                        item.log_weight_without(ignored_values=ignored_values)
                        for item in likelihoods
                    ]
                )
                if ignored_values
                else log_weight
            )
            for item in likelihoods:
                if item.log_weight == -np.inf:
                    continue
                possible.append(item)
                weighted_choices.append(
                    WeightedChoices(
                        choices=item.parameterized_candidate.choices,
                        log_prior=item.log_weight - log_weight + comparable_log_weight,
                        log_likelihood=item.log_likelihood_of_domains,
                    )
                )
        weighted_choices.extend(
            WeightedChoices(
                choices=candidate.choices,
                log_prior=candidate.candidate.log_prior,
                log_likelihood=-np.inf,
            )
            for candidate in selection.impossible
        )
        log_weights = ChoiceWeights(structures=weighted_choices).log_weights
        if np.all(log_weights == -np.inf):
            return []
        return [
            dataclasses.replace(item.candidate.structure, log_weight=float(log_weight))
            for item, log_weight in zip(possible, log_weights - logsumexp(log_weights))
            if log_weight > -np.inf
        ]

    def structure_likelihood(
        self, *, candidate: ParameterizedCandidate
    ) -> StructureLikelihood:
        """
        :param candidate: A structure of the relations of the circuit.
        :return: The likelihood of what its query states.
        :raises ConditionOnUnmodelledParameterError: If a condition constrains a
            parameter the model of the structure lacks, unless
            :attr:`StructureGrounding.validate_samples_with_query`.
        """
        structure = candidate.candidate.structure
        condition = structure.parameter_condition
        model = self.grounding.parameter_models.parameter_model(
            relational_circuit=self.grounding.relational_circuit,
            parameters=candidate.parameters,
        )
        unmodelled = self.constrained_variables(condition=condition).difference(
            model.variables
        )
        if unmodelled and self.grounding.validate_samples_with_query:
            modelled = set(condition.variables).intersection(model.variables)
            return self.structure_likelihood(
                candidate=self.grounding.candidate_factory.parameterize_candidate(
                    candidate=dataclasses.replace(
                        candidate.candidate,
                        structure=dataclasses.replace(
                            structure,
                            parameter_condition=(
                                condition.marginal(variables=modelled)
                                if modelled
                                else None
                            ),
                        ),
                    )
                )
            )
        if unmodelled:
            raise ConditionOnUnmodelledParameterError(
                query=structure.query,
                parameter_names=sorted(variable.name for variable in unmodelled),
            )
        return StructureLikelihood(parameterized_candidate=candidate, model=model)

    @staticmethod
    def constrained_variables(*, condition: Event | None) -> set[Variable]:
        """
        :param condition: A condition on parameters; ``None`` for no condition.
        :return: The variables the condition does not leave on their full domain.
        """
        if condition is None:
            return set()
        return {
            variable
            for simple_set in condition.simple_sets
            for variable in simple_set.variables
            if simple_set.constrains(variable=variable)
        }
