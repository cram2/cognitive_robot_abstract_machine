"""
Registries that provide the probabilistic model of each parametrized class.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from krrood.class_diagrams.factory_parameter import FactoryParameter
from krrood.parametrization.exceptions import (
    RelationalCircuitRegistryRequiresMatch,
    UnboundedParameterError,
)
from krrood.parametrization.model_query_parameters import ModelQueryParameters
from krrood.parametrization.parameterizer import UnderspecifiedParameters
from krrood.entity_query_language.query.unstated_field_generation import (
    UnstatedFieldGeneration,
)
from krrood.entity_query_language.operators.core_logical_operators import OR
from krrood.entity_query_language.query.match import Match
from krrood.utils import get_class_and_attribute_name
from krrood.probabilistic_models.probabilistic_circuit.causal.causal_circuit import (
    CausalCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.causal import (
    RelationalCausalCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_grounding import (
    RelationalGrounding,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    GroundingMode,
    RelationalProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.groundable_circuit import (
    GroundableCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.open_structure_limits import (
    OpenStructureLimits,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structure_distribution import (
    StructureDistribution,
    StructureGrounding,
    StructureParameterModels,
)
from krrood.probabilistic_models.probabilistic_circuit.probabilistic_circuit_representation import (
    RepresentationType,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.helper import fully_factorized
from krrood.probabilistic_models.probabilistic_circuit.tensorized.factories import (
    uniform_measure_of_event,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.exceptions import UnboundedEventError
from krrood.probabilistic_models.probabilistic_model import ProbabilisticModel


@dataclass(kw_only=True)
class ModelRegistry(ABC):
    """
    A registry that selects probabilistic models for given underspecified parameters of
    match-queries (or other probabilistic queries).
    """

    @abstractmethod
    def get_model(self, *, parameters: ModelQueryParameters) -> ProbabilisticModel:
        """
        :param parameters: The parameters to get a model for.
        :return: A probabilistic model that can be used to generate answers for the given expression.
        """


@dataclass(kw_only=True)
class FullyFactorizedRegistry(ModelRegistry):
    """
    A registry that always returns a fully factorized model.
    """

    def get_model(self, *, parameters: ModelQueryParameters) -> ProbabilisticModel:
        return fully_factorized(parameters.variables.values())


@dataclass(kw_only=True)
class UniformPriorRegistry(ModelRegistry):
    """
    A registry that knows nothing but what a statement allows: every parameter is drawn
    uniformly from where the statement's ``where`` conditions permit it.

    The model is the uniform measure of the values the conditions allow, also when they
    form several separate regions.
    """

    def get_model(
        self, *, parameters: ModelQueryParameters
    ) -> LayeredProbabilisticCircuit:
        """
        :param parameters: The parameters of the statement. Only a ``Match`` brings
            ``where`` conditions; the bare selection of ``average(...)`` and the
            condition of ``probability_of(...)`` bring none.
        :raises UnboundedParameterError: If the conditions leave a parameter without a
            lower or an upper bound, which they always do when there are none.
        """
        if not isinstance(parameters, UnderspecifiedParameters):
            raise UnboundedParameterError(
                parameter_name=", ".join(parameters.variables)
            )
        allowed = parameters.truncation_assignments_from_where_conditions
        if allowed is None:
            raise UnboundedParameterError(
                parameter_name=", ".join(parameters.variables)
            )
        for name, variable in parameters.variables.items():
            if variable not in allowed.variables:
                raise UnboundedParameterError(parameter_name=name)
        try:
            return uniform_measure_of_event(allowed)
        except UnboundedEventError as error:
            raise UnboundedParameterError(parameter_name=error.variable.name) from error


@dataclass(kw_only=True)
class DictRegistry(ModelRegistry):
    """
    A registry that uses a dictionary to keep all models.
    """

    models: dict[type, ProbabilisticModel]
    """
    A dictionary that maps classes to probabilistic models.
    """

    def get_model(self, *, parameters: ModelQueryParameters) -> ProbabilisticModel:
        return self.models[parameters.queried_class]


@dataclass(kw_only=True)
class StructureRegistry(ABC):
    """
    A registry that also gives the distribution over the structures of a statement that
    leaves them open, so the structure is drawn before the parameters.
    """

    @abstractmethod
    def structure_distribution(
        self, *, statement: Match | OR
    ) -> StructureDistribution | None:
        """
        :param statement: A statement, or alternatives of statements.
        :return: The distribution over the structures the statement allows; ``None``
            when the statement states its one structure in an order it can be drawn in,
            unless it has conditions and a part whose own structure is open.
        """

    @abstractmethod
    def models_relation(self, *, unstated_field: FactoryParameter) -> bool:
        """
        :param unstated_field: A field a pattern does not state.
        :return: Whether the structure of the field can be drawn.
        """

    @abstractmethod
    def draw_structures_of_parts(
        self, *, statement: Match, field_generation: UnstatedFieldGeneration
    ) -> Match:
        """
        :param statement: A statement that states every part of its relations.
        :param field_generation: What draws the fields the parts do not state.
        :return: The statement, every part that leaves a relation of its own open
            given a structure drawn for it, in nested parts too.
        """


@dataclass(kw_only=True)
class RelationalCircuitRegistry(
    ModelRegistry, StructureRegistry, StructureParameterModels
):
    """
    A registry that grounds a relational circuit for the queried statement, with
    :attr:`grounding_mode`, in the circuit type it was fitted in.

    A query marking a cause gets
    a verified :class:`~krrood.probabilistic_models.probabilistic_circuit.causal.causal_circuit.CausalCircuit`.
    It resolves only :class:`~krrood.parametrization.parameterizer.UnderspecifiedParameters`.
    """

    relational_probabilistic_circuit: RelationalProbabilisticCircuit
    """
    The trained relational probabilistic circuit to ground.
    """

    grounding_mode: GroundingMode = GroundingMode.SAMPLED
    """
    How undetermined aggregation latents are represented during grounding.

    See
    :class:`~krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit.GroundingMode`.
    """

    open_structure_limits: OpenStructureLimits = field(
        default_factory=OpenStructureLimits
    )
    """
    How many structures of a relation a statement leaves open are drawn from.
    """

    def structure_distribution(
        self, *, statement: Match | OR
    ) -> StructureDistribution | None:
        grounding = StructureGrounding(
            relational_circuit=self.relational_probabilistic_circuit,
            open_structure_limits=self.open_structure_limits,
            parameter_models=self,
        )
        if not (
            grounding.leaves_structure_open(query=statement)
            or grounding.states_parts_without_order(query=statement)
            or grounding.conditions_a_query_with_open_parts(query=statement)
        ):
            return None
        return grounding.ground(query=statement)

    def models_relation(self, *, unstated_field: FactoryParameter) -> bool:
        return self.relational_probabilistic_circuit.models_relation(
            owner_class=unstated_field.owner_type, relation_name=unstated_field.name
        )

    def draw_structures_of_parts(
        self, *, statement: Match, field_generation: UnstatedFieldGeneration
    ) -> Match:
        return StructureGrounding(
            relational_circuit=self.relational_probabilistic_circuit,
            open_structure_limits=self.open_structure_limits,
            field_generation=field_generation,
        ).draw_structures_of_parts(query=statement)

    def parameter_model(self, *, structure_query: Match) -> GroundableCircuit:
        return self._ground_and_rename(
            parameters=UnderspecifiedParameters(statement=structure_query)
        )

    def get_model(self, *, parameters: ModelQueryParameters) -> ProbabilisticModel:
        if not isinstance(parameters, UnderspecifiedParameters):
            raise RelationalCircuitRegistryRequiresMatch(parameters=parameters)
        grounded = self._ground_and_rename(parameters=parameters)
        if not parameters.search_cause_variables:
            return grounded
        return self._to_causal_circuit(grounded=grounded, parameters=parameters)

    def _ground_and_rename(
        self, *, parameters: UnderspecifiedParameters
    ) -> GroundableCircuit:
        """
        Ground the relational circuit for ``parameters.statement`` and align its
        variable names to the ``UnderspecifiedParameters`` convention.

        :param parameters: The parameters extracted from the queried statement.
        :return: The grounded, renamed circuit.
        """
        grounded = RelationalGrounding(
            relational_circuit=self.relational_probabilistic_circuit,
            grounding_mode=self.grounding_mode,
            field_generation=parameters.field_generation,
        ).ground(query=parameters.statement)
        class_prefix = self.relational_probabilistic_circuit.class_.__name__
        rename_map = {}
        for circuit_var in grounded.variables:
            qualified_name = get_class_and_attribute_name(
                class_prefix, circuit_var.name
            )
            if qualified_name in parameters.variables:
                rename_map[circuit_var] = parameters.variables[qualified_name]
        grounded.update_variables(new_variables=rename_map)
        return grounded

    @staticmethod
    def _to_causal_circuit(
        *, grounded: RepresentationType, parameters: UnderspecifiedParameters
    ) -> CausalCircuit[RepresentationType]:
        """
        Wrap an already-grounded, already-renamed circuit as a verified
        ``CausalCircuit`` registering the query's declared cause, effect and confounder
        variables, trimmed down to just those.

        Trimming matters for cost, not correctness (see
        ``RelationalCausalCircuit.from_grounded_circuit``): a class circuit fitted
        over many unrelated scalar and exchangeable variables otherwise makes
        ``verify_support_determinism`` compute over all of them, not just the ones
        this query actually declared. The variables adjusted for, marked ``confounder``
        or chosen by a learned causal structure, are trimmed in alongside the cause and
        effect, not just registered later, so a caller's own
        ``backdoor_adjustment(..., adjustment_variables=...)`` call still finds them
        on the returned circuit.

        :param grounded: The grounded, renamed circuit to wrap.
        :param parameters: The parameters extracted from the queried statement, carrying
            the declared cause, effect and confounder variables.
        :return: A verified, support-deterministic ``CausalCircuit``.
        """
        return RelationalCausalCircuit().from_grounded_circuit(
            grounded_circuit=grounded,
            causal_variables=parameters.search_cause_variables,
            effect_variables=list(parameters.effect_variables_from_causes_effect),
            adjustment_variables=parameters.adjustment_variables,
            trim_to_registered_variables=True,
        )


@dataclass(kw_only=True)
class CausalCircuitRegistry(ModelRegistry):
    """
    A registry that maps target classes directly to pre-built causal circuits, so a
    ``cause``/``causes_effect()`` query can be routed through that circuit's
    ``backdoor_adjustment`` method.

    See
    :class:`~krrood.probabilistic_models.probabilistic_circuit.causal.causal_circuit.CausalCircuit`.
    """

    circuits: dict[type, CausalCircuit]
    """
    A dictionary that maps classes to pre-built causal circuits.
    """

    def get_model(self, *, parameters: ModelQueryParameters) -> ProbabilisticModel:
        return self.circuits[parameters.queried_class]
