"""
Exceptions raised when the structures a query allows are weighed.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from krrood.probabilistic_models.exceptions import ProbabilisticModelException

if TYPE_CHECKING:
    from krrood.entity_query_language.core.base_expressions import SymbolicExpression
    from krrood.entity_query_language.query.match import Match
    from krrood.probabilistic_models.probabilistic_circuit.relational.structures.alternatives import (
        PatternOrAlternatives,
    )
    from krrood.probabilistic_models.probabilistic_circuit.relational.structures.part_positions import (
        PartClasses,
    )


# %% queries whose structures cannot be weighed


@dataclass(kw_only=True)
class NoPossibleStructureError(ProbabilisticModelException):
    """
    Raised when the relational circuit gives every structure a query allows the
    probability zero.
    """

    query: PatternOrAlternatives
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
    Raised when a structure of a :class:`~krrood.probabilistic_models.probabilistic_circuit.relational.structures.distributions.CircuitStructureDistribution` is one of none of the
    alternatives of its query.
    """

    part_classes: PartClasses
    """
    The classes of the parts of every relation of the structure.
    """

    def error_message(self) -> str:
        return (
            f"The structure {self.part_classes} is one of none of the alternatives of "
            f"its query."
        )

    def suggest_correction(self) -> str:
        return (
            "Sample structures only from the distribution of the query they belong to."
        )
