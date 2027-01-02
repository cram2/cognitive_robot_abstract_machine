"""
Exceptions raised by relational circuits.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING, Any

from krrood.probabilistic_models.exceptions import ProbabilisticModelException

if TYPE_CHECKING:
    from krrood.entity_query_language.core.base_expressions import SymbolicExpression
    from krrood.entity_query_language.operators.core_logical_operators import OR
    from krrood.entity_query_language.query.match import Match
    from krrood.random_events.variable import Variable


@dataclass(kw_only=True)
class CircuitNotFittedError(ProbabilisticModelException):
    """
    Raised when a RelationalProbabilisticCircuit is grounded before it has been fitted.
    """

    def error_message(self) -> str:
        return (
            "A RelationalProbabilisticCircuit must be fitted before it can be grounded."
        )

    def suggest_correction(self) -> str:
        return "Call `fit` with training instances before calling `ground`."


@dataclass(kw_only=True)
class ClassCircuitGroundingFailedError(ProbabilisticModelException):
    """
    Raised when conditioning the class circuit on aggregation statistics leaves it with
    no nodes at all.
    """

    class_: type
    """
    The domain class whose class circuit failed to ground.
    """

    def error_message(self) -> str:
        return (
            f"Grounding the class circuit for {self.class_.__name__} produced an "
            f"empty circuit."
        )

    def suggest_correction(self) -> str:
        return (
            "Check that the conditioning aggregation statistics are consistent with "
            "the fitted circuit's support."
        )


@dataclass(kw_only=True)
class MixedCircuitTypesError(ProbabilisticModelException):
    """
    Raised when the template of a collection relation is fitted in another circuit type
    than the class circuit, which grounding cannot combine.
    """

    class_: type
    """
    The domain class whose relational circuit was fitted.
    """

    exchangeable_part: str
    """
    Field name of the collection relation.
    """

    class_circuit_type: type
    """
    The type of the class circuit.
    """

    part_circuit_type: type
    """
    The type of the class circuit of the template.
    """

    def error_message(self) -> str:
        return (
            f"The relational circuit for {self.class_.__name__} is fitted as "
            f"{self.class_circuit_type.__name__}, but the template of "
            f"{self.exchangeable_part!r} as {self.part_circuit_type.__name__}."
        )

    def suggest_correction(self) -> str:
        return (
            "Fit the class circuit and every part with learning methods that return "
            "the same circuit type."
        )


@dataclass(kw_only=True)
class UnknownExchangeablePartsError(ProbabilisticModelException):
    """
    Raised when learning methods are given for parts that are not exchangeable parts of
    the class.
    """

    class_: type
    """
    The domain class whose relational circuit is fitted.
    """

    parts: list[str]
    """
    The field names that name no exchangeable part of the class.
    """

    def error_message(self) -> str:
        return (
            f"{self.class_.__name__} has no exchangeable parts named "
            f"{', '.join(map(repr, self.parts))}."
        )

    def suggest_correction(self) -> str:
        return (
            "Key the part learning methods by attribute accesses on a variable of the "
            "class that end at a one-to-many relation."
        )


@dataclass(kw_only=True)
class NotAnAttributeAccessError(ProbabilisticModelException):
    """
    Raised when a part learning method is keyed by something other than an attribute
    access on an EQL variable.
    """

    part: Any
    """
    The key that is not an attribute access on an EQL variable.
    """

    def error_message(self) -> str:
        return f"Expected an attribute access on an EQL variable, got {self.part!r}."

    def suggest_correction(self) -> str:
        return (
            "Key the part learning methods by attribute accesses such as "
            "`variable(SceneBuilding).floors.rooms`."
        )


@dataclass(kw_only=True)
class MissingPartLearningMethodError(ProbabilisticModelException):
    """
    Raised when an exchangeable part has no learning method and there is no default.
    """

    path: str
    """
    The path of the part, such as ``"floors.rooms"``.
    """

    def error_message(self) -> str:
        return f"The part {self.path!r} has no learning method and there is no default."

    def suggest_correction(self) -> str:
        return (
            "Give the part a learning method or give `PartLearningMethods` a default."
        )


@dataclass(kw_only=True)
class InvalidMonteCarloSampleCountError(ProbabilisticModelException):
    """
    Raised when grounding must integrate out undetermined aggregation statistics but the
    configured Monte-Carlo sample count is not positive.
    """

    sample_count: int
    """
    The invalid, non-positive sample count.
    """

    def error_message(self) -> str:
        return (
            f"Integrating out undetermined aggregation statistics requires a positive "
            f"Monte-Carlo sample count, but got {self.sample_count}."
        )

    def suggest_correction(self) -> str:
        return "Set `monte_carlo_sample_count` to a positive integer."


@dataclass(kw_only=True)
class UndeterminedLatentsNotModeledError(ProbabilisticModelException):
    """
    Raised when the conditioned class circuit does not model the undetermined
    aggregation statistics, so they cannot be sampled and integrated out.
    """

    undetermined_latents: list[Variable]
    """
    The undetermined latent variables that the conditioned circuit fails to model.
    """

    def error_message(self) -> str:
        names = ", ".join(latent.name for latent in self.undetermined_latents)
        return (
            f"The conditioned class circuit does not model the undetermined "
            f"aggregation statistics [{names}], so they cannot be integrated out."
        )

    def suggest_correction(self) -> str:
        return (
            "Ensure the class circuit is fitted with these aggregation statistics "
            "as latent variables before grounding."
        )


@dataclass(kw_only=True)
class UndeterminedLatentsNotPartitionedError(ProbabilisticModelException):
    """
    Raised when the undetermined latents' marginal support -- grouped by the fitted
    circuit's own mixture branches -- is not a genuine, pairwise-disjoint partition:
    either the fitted circuit never actually split on these latents at all (a single,
    undifferentiated branch), or the branches it did split into overlap.

    Exact-partition grounding requires at least two mutually exclusive branches so each
    grounded exchangeable instance stays tied to the latent value its own branch
    represents.
    """

    undetermined_latents: list[Variable]
    """
    The undetermined latent variables whose marginal support is not a genuine, disjoint
    partition.
    """

    def error_message(self) -> str:
        names = ", ".join(latent.name for latent in self.undetermined_latents)
        return (
            f"The marginal support of undetermined latents [{names}] is not a "
            f"genuine, pairwise-disjoint partition, so exact-partition grounding "
            f"would not be support-deterministic."
        )

    def suggest_correction(self) -> str:
        return (
            "Refit the template so these latents are split on, or use "
            "GroundingMode.SAMPLED instead."
        )


@dataclass(kw_only=True)
class VariableNotFoundError(ProbabilisticModelException):
    """
    Raised when a dotted access path does not match any variable in a grounded circuit.
    """

    path: str
    """
    The access path that failed to resolve.
    """

    available_variables: list[Variable]
    """
    The variables the grounded circuit actually has, for diagnosis.
    """

    def error_message(self) -> str:
        names = ", ".join(variable.name for variable in self.available_variables)
        return (
            f"No variable's name matches '{self.path}'. Available variables: [{names}]."
        )

    def suggest_correction(self) -> str:
        return (
            "Check the access path against the grounded circuit's actual variable "
            "names, e.g. 'objects[0].type' or 'chair_count()'."
        )


@dataclass(kw_only=True)
class AmbiguousVariablePathError(ProbabilisticModelException):
    """
    Raised when a dotted access path matches more than one variable in a grounded
    circuit.
    """

    path: str
    """
    The access path that matched more than one variable.
    """

    matches: list[Variable]
    """
    The variables that matched.
    """

    def error_message(self) -> str:
        names = ", ".join(variable.name for variable in self.matches)
        return f"'{self.path}' matches more than one variable: [{names}]."

    def suggest_correction(self) -> str:
        return "Use a longer, more specific suffix of the variable's full name."


@dataclass(kw_only=True)
class NoCommonSuperclassError(ProbabilisticModelException):
    """
    Raised when the instances a relational circuit is fitted on share no superclass but
    ``object``.
    """

    classes: list[type]
    """
    The classes of the instances.
    """

    def error_message(self) -> str:
        return (
            f"The classes {', '.join(clazz.__name__ for clazz in self.classes)} have "
            f"no common superclass."
        )

    def suggest_correction(self) -> str:
        return "Fit on instances of one class, or pass the class to `fit`."


@dataclass(kw_only=True)
class InstanceNotOfClassError(ProbabilisticModelException):
    """
    Raised when a relational circuit is fitted for a class on an instance of another
    class.
    """

    class_: type
    """
    The class the circuit is fitted for.
    """

    instance_class: type
    """
    The class of the instance.
    """

    def error_message(self) -> str:
        return (
            f"An instance of {self.instance_class.__name__} is not an instance of "
            f"{self.class_.__name__}."
        )

    def suggest_correction(self) -> str:
        return "Pass a class that every instance is an instance of."


@dataclass(kw_only=True)
class SeveralPartClassesError(ProbabilisticModelException):
    """
    Raised when the one template of a relation is asked for, but its parts are of
    several concrete classes, each with a template of its own.
    """

    relation_name: str
    """
    The field name of the relation.
    """

    part_classes: list[type]
    """
    The concrete classes of the parts of the relation.
    """

    def error_message(self) -> str:
        return (
            f"The parts of the relation {self.relation_name} are of several classes, "
            f"{[part_class.__name__ for part_class in self.part_classes]}, so it has no "
            f"single template."
        )

    def suggest_correction(self) -> str:
        return "Ask for the template of one part class instead."


@dataclass(kw_only=True)
class UnknownPartClassError(ProbabilisticModelException):
    """
    Raised when a template is asked for a class of parts that no training instance held
    in the relation.
    """

    relation_name: str
    """
    The field name of the relation.
    """

    part_class: type
    """
    The class asked for.
    """

    fitted_part_classes: list[type]
    """
    The classes of the parts the relation was fitted on.
    """

    def error_message(self) -> str:
        return (
            f"No part of class {self.part_class.__name__} was in the relation "
            f"{self.relation_name} when it was fitted; it was fitted on "
            f"{[part_class.__name__ for part_class in self.fitted_part_classes]}."
        )

    def suggest_correction(self) -> str:
        return (
            "Fit the circuit on instances that hold parts of this class, or ask only "
            "for parts of the fitted classes."
        )


@dataclass(kw_only=True)
class NoPossibleStructureError(ProbabilisticModelException):
    """
    Raised when the relational circuit gives every structure a query allows the
    probability zero.
    """

    query: Match | OR
    """
    The query, or the alternatives of queries, whose structures are all impossible.
    """

    def error_message(self) -> str:
        return (
            f"The relational circuit gives every structure the query {self.query} "
            f"allows the probability zero."
        )

    def suggest_correction(self) -> str:
        return (
            "Allow a structure of part classes, counts and order that the training "
            "instances had, or fit the circuit on instances that have the structures "
            "the query allows."
        )


@dataclass(kw_only=True)
class SameStructureTwiceError(ProbabilisticModelException):
    """
    Raised when two alternatives of a query give every relation parts of the same
    classes, which makes them one structure.
    """

    first: Match
    """
    The first alternative of the structure.
    """

    second: Match
    """
    The second alternative of the structure.
    """

    def error_message(self) -> str:
        return (
            f"The alternatives {self.first} and {self.second} give every relation "
            f"parts of the same classes, in the same order."
        )

    def suggest_correction(self) -> str:
        return "Give each structure one alternative."


@dataclass(kw_only=True)
class AlternativeIsNotAPatternError(ProbabilisticModelException):
    """
    Raised when an alternative of the structures of a query is not the pattern of a
    match.
    """

    alternative: SymbolicExpression
    """
    The alternative that is not a pattern.
    """

    def error_message(self) -> str:
        return f"The alternative {self.alternative} is not the pattern of a match."

    def suggest_correction(self) -> str:
        return (
            "Give the alternatives as patterns, as in "
            "`or_(a(Toolbox)(tools=[a(Hammer)()]), a(Toolbox)(tools=[a(Saw)()]))`."
        )


@dataclass(kw_only=True)
class StructureParameterModelsMissingError(ProbabilisticModelException):
    """
    Raised when a query conditions the parameters of the structures it leaves open but
    nothing gives the models of their parameters.
    """

    query: Match
    """
    The query whose conditions constrain parameters.
    """

    def error_message(self) -> str:
        return (
            f"The query {self.query} conditions the parameters of its structures, "
            f"which are weighed by the probability of the condition."
        )

    def suggest_correction(self) -> str:
        return (
            "Give the structure grounding the models of the parameters, as a "
            "`RelationalCircuitRegistry` gives them."
        )


@dataclass(kw_only=True)
class ConditionOnUnmodelledParameterError(ProbabilisticModelException):
    """
    Raised when a query that leaves its structure open has a condition on parameters no
    model covers, such as a field a class computes, which the instances drawn could
    violate.
    """

    query: Match
    """
    The query of a structure, whose condition cannot be modelled.
    """

    parameter_names: list[str]
    """
    The names of the constrained parameters.
    """

    def error_message(self) -> str:
        return (
            f"The query {self.query} has a condition on "
            f"{', '.join(self.parameter_names)}, which the relational circuit does not "
            f"model."
        )

    def suggest_correction(self) -> str:
        return (
            "Constrain the fields the parameter is computed from, or state every part "
            "of the relations, so that drawn instances are checked against the "
            "condition."
        )


@dataclass(kw_only=True)
class CausalQueryLeavesStructureOpenError(ProbabilisticModelException):
    """
    Raised when a query with a cause does not state its structure as an ordered
    collection of parts, so its structure would have to be drawn before intervening.
    """

    query: Match
    """
    The causal query.
    """

    def error_message(self) -> str:
        return (
            f"The query {self.query} asks for a cause, but its structure would have to "
            f"be drawn."
        )

    def suggest_correction(self) -> str:
        return "State every part of each relation, in order and without `...`."


@dataclass(kw_only=True)
class StructureOfNoAlternativeError(ProbabilisticModelException):
    """
    Raised when a structure of a :class:`CircuitStructureDistribution` is one of none of the
    alternatives of its query.
    """

    part_classes: dict[str, list[type]]
    """
    The class of every part of every relation of the structure, in order, keyed by the
    name of the relation.
    """

    def error_message(self) -> str:
        return (
            f"The structure {self.part_classes} is one of none of the alternatives of "
            f"its query."
        )

    def suggest_correction(self) -> str:
        return "Draw structures only from the distribution of the query they belong to."


@dataclass(kw_only=True)
class OpenRelationNotGroundableError(ProbabilisticModelException):
    """
    Raised when a relation left open with ``...`` is grounded into one circuit, which
    only a mixture over its structures can represent.
    """

    relation_name: str
    """
    The name of the relation left open.
    """

    def error_message(self) -> str:
        return (
            f"The relation {self.relation_name} is left open, which one grounded "
            f"circuit cannot represent."
        )

    def suggest_correction(self) -> str:
        return (
            "Draw the structure first with `StructureGrounding`, which gives the "
            "distribution over the structures of the relation, or give the relation "
            "its parts."
        )
