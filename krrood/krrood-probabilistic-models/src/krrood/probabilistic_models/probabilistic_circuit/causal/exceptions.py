"""
Violations and exceptions of the checks a causal circuit makes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing_extensions import Generic

from krrood.probabilistic_models.exceptions import ProbabilisticModelException
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.random_events.variable import Variable

from krrood.probabilistic_models.probabilistic_circuit.probabilistic_circuit_representation import (
    NodeType,
)


@dataclass(kw_only=True)
class SupportDeterminismViolation(ProbabilisticModelException):
    """
    Base class for all violations produced by verify_support_determinism().

    Each violation is also a raiseable
    :class:`~krrood.probabilistic_models.exceptions.ProbabilisticModelException`.
    Subclasses implement error_message().
    """


@dataclass(kw_only=True)
class MissingQueryVariableViolation(SupportDeterminismViolation):
    """
    Violation raised when a Variable declared in a query_set is absent from the circuit.

    Produced by Check 1 of verify_support_determinism().
    """

    missing_variables: list[Variable]
    """
    Variables present in the query_set but not in the circuit.
    """

    available_variables: list[Variable]
    """
    All Variables currently registered in the circuit.
    """

    def error_message(self) -> str:
        missing = [v.name for v in self.missing_variables]
        available = [v.name for v in self.available_variables]
        return (
            f"Query-set Variables {missing} not found in circuit. "
            f"Available: {available}"
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class UnnormalizedMixtureViolation(
    SupportDeterminismViolation, Generic[NodeType], SubClassSafeGeneric
):
    """
    Violation raised when the log-weights of a mixture do not sum to log(1).

    Produced by Check 2 of verify_support_determinism(). Unnormalized mixtures produce
    incorrect backdoor adjustment probabilities.
    """

    mixture: NodeType
    """
    The offending mixture, as the representation it was read from refers to its nodes.
    """

    actual_log_weight_sum: float
    """
    The actual sum of log-weights, which should be 0.0.
    """

    def error_message(self) -> str:
        return (
            f"The log-weights of mixture {self.mixture} sum to "
            f"{self.actual_log_weight_sum:.6f}, expected 0.0. "
            f"Unnormalized circuits produce incorrect backdoor probabilities."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class OverlappingComponentsViolation(
    SupportDeterminismViolation, Generic[NodeType], SubClassSafeGeneric
):
    """
    Violation raised when the components of a mixture have overlapping support on a
    declared query Variable.

    Produced by Check 3 of verify_support_determinism(). Overlapping supports violate
    the support-determinism property required for tractable backdoor adjustment.
    """

    mixture: NodeType
    """
    The offending mixture, as the representation it was read from refers to its nodes.
    """

    query_variable: Variable
    """
    The declared query Variable on which the overlap was detected.
    """

    def error_message(self) -> str:
        return (
            f"The components of mixture {self.mixture} have overlapping supports "
            f"on declared query Variable '{self.query_variable.name}': they are not "
            f"support-deterministic for this Variable."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class SupportDeterminismVerificationResult(ProbabilisticModelException):
    """
    Result of verifying support determinism of a circuit against its Marginal
    Determinism Variable Tree.

    Support determinism requires that for each declared cause Variable,
    SumUnit children have disjoint support regions — i.e. each child
    exclusively owns a non-overlapping partition of that Variable's domain.
    This structural property is required for tractable backdoor adjustment.

    Based on the Q-determinism condition from:
        Broadrick et al. (2023), Tractable Probabilistic Circuits
        https://arxiv.org/abs/2304.07438
    """

    passed: bool
    """
    True if all three checks passed with no violations.
    """

    violations: list[SupportDeterminismViolation]
    """
    Typed violations found, in check order.

    Empty when passed is True.
    """

    checked_query_sets: list[set[Variable]]
    """
    All non-empty query_sets from the Marginal Determinism Variable Tree.
    """

    circuit_variables: list[Variable]
    """
    All Variables present in the circuit at verification time.
    """

    def error_message(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        checked_names = [{v.name for v in qs} for qs in self.checked_query_sets]
        circuit_names = [v.name for v in self.circuit_variables]
        lines = [
            f"Support determinism verification: {status}",
            f"  Checked query_sets: {checked_names}",
            f"  Circuit variables:  {circuit_names}",
        ]
        if self.violations:
            lines.append("  Violations:")
            for violation in self.violations:
                lines.append(f"    - {str(violation)}")
        return "\n".join(lines)

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class UnregisteredVariableError(ProbabilisticModelException):
    """
    Raised when a Variable passed to backdoor_adjustment or diagnose_failure is not
    registered as a cause or effect Variable in the CausalCircuit.
    """

    variable_name: str
    """
    Name of the unregistered Variable.
    """

    registered_names: list[str]
    """
    Names of all Variables registered in the relevant role.
    """

    role: str
    """
    Either 'cause' or 'effect', describing which role the Variable was expected in.
    """

    def error_message(self) -> str:
        return (
            f"'{self.variable_name}' is not a registered {self.role} Variable. "
            f"Registered: {self.registered_names}."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class EmptyInterventionalCircuitError(ProbabilisticModelException):
    """
    Raised when backdoor_adjustment produces no ProductUnit components, meaning the
    interventional circuit is empty.

    This indicates the cause Variable's observed value lies entirely outside the
    training distribution, or the adjustment variables produce no valid strata.
    """

    cause_variable_name: str
    """
    Name of the cause Variable for which the circuit is empty.
    """

    adjustment_variable_names: list[str]
    """
    Names of adjustment Variables used, empty list if no adjustment was applied.
    """

    def error_message(self) -> str:
        if self.adjustment_variable_names:
            return (
                f"Interventional circuit with adjustment is empty. "
                f"cause='{self.cause_variable_name}', "
                f"adjustment={self.adjustment_variable_names}."
            )
        return (
            f"Interventional circuit is empty for cause '{self.cause_variable_name}'."
        )

    def suggest_correction(self) -> str:
        return "ensure the circuit was trained on data covering this Variable's domain."


@dataclass(kw_only=True)
class NoCauseVariablesError(ProbabilisticModelException):
    """
    Raised when diagnose_failure finds no numeric cause Variables in observed_values
    that match any registered cause Variable.
    """

    registered_cause_names: list[str]
    """
    Names of all cause Variables registered in the CausalCircuit.
    """

    def error_message(self) -> str:
        return (
            f"No cause Variables found in observed_values. "
            f"Expected at least one of: {self.registered_cause_names}."
        )

    def suggest_correction(self) -> str:
        return ""
