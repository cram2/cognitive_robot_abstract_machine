"""
Probabilities of conditions, from a model or by counting rows.
"""

import pytest
from krrood.random_events.interval import closed
from krrood.random_events.product_algebra import SimpleEvent

from krrood.entity_query_language.backends import EntityQueryLanguageBackend
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.entity_query_language.exceptions import EvidenceHasZeroProbability
from krrood.entity_query_language.factories import (
    and_,
    variable,
)
from krrood.entity_query_language.factories import probability_of
from krrood.parametrization.exceptions import JointQueryAcrossClassesNotSupported
from krrood.parametrization.model_registries import DictRegistry

from ._fixtures import Coin, OtherClass, build_three_independent_variables_circuit

# A small, hand-picked domain (not sampled) so the expected fraction is exact, not an
# approximation -- 4 out of 6 coins have a < 0.5.
_COIN_DOMAIN = [
    Coin(a=0.1, b=1.0, c=1.0),
    Coin(a=0.2, b=1.0, c=1.0),
    Coin(a=0.3, b=0.5, c=1.0),
    Coin(a=0.4, b=0.5, c=1.0),
    Coin(a=0.6, b=1.0, c=1.0),
    Coin(a=0.9, b=1.0, c=1.0),
]


def test_probability_matches_direct_computation():
    circuit, var_a, var_b, var_c = build_three_independent_variables_circuit()
    x = variable(Coin)

    backend = ProbabilisticBackend(model_registry=DictRegistry(models={Coin: circuit}))
    result = probability_of(x.a < 0.5).first(backend=backend)

    expected = circuit.probability(
        event=SimpleEvent.from_data({var_a: closed(0, 0.5)}).as_composite_set()
    )
    assert result == pytest.approx(expected)
    # a is independent of b/c and uniform on [0, 1], so P(a < 0.5) == 0.5 regardless
    assert result == pytest.approx(0.5)


def test_probability_of_conjunction():
    circuit, var_a, var_b, var_c = build_three_independent_variables_circuit()
    x = variable(Coin)

    backend = ProbabilisticBackend(model_registry=DictRegistry(models={Coin: circuit}))
    result = probability_of(and_(x.a < 0.5, x.b < 1)).first(backend=backend)

    # independent uniforms: P(a < 0.5) * P(b < 1) == 0.5 * 0.5
    assert result == pytest.approx(0.25)


def test_probability_rejects_cross_class():
    x = variable(Coin)
    y = variable(OtherClass)

    with pytest.raises(JointQueryAcrossClassesNotSupported):
        probability_of(and_(x.a < 0.5, y.d < 0.5)).first(
            backend=ProbabilisticBackend(model_registry=DictRegistry(models={}))
        )


def test_probability_evaluates_natively_by_counting_matching_rows():
    """
    Unlike distribution_of, probability_of also has a native evaluation strategy: a
    probability is definitionally the fraction of a domain's rows the condition holds
    for, so it's counted directly -- no ProbabilisticBackend/fitted model needed, just
    an enumerable domain.
    """
    x = variable(Coin, domain=_COIN_DOMAIN)
    result = probability_of(x.a < 0.5).first()  # no backend -> defaults to native

    assert result == pytest.approx(4 / 6)


def test_probability_native_evaluation_explicit_backend_and_conjunction():
    x = variable(Coin, domain=_COIN_DOMAIN)
    result = probability_of(and_(x.a < 0.5, x.b < 1)).first(
        backend=EntityQueryLanguageBackend()
    )

    # 2 of 6 coins have both a < 0.5 and b < 1 (a=0.3,b=0.5 and a=0.4,b=0.5)
    assert result == pytest.approx(2 / 6)


def test_probability_of_true_rejected_natively_too():
    """
    A content-free condition names no class either way -- there's neither a model to
    resolve (ProbabilisticBackend) nor a domain to count over (native).
    """
    with pytest.raises(JointQueryAcrossClassesNotSupported):
        probability_of(True).first()


# %% conditional probability given evidence


def test_probability_given_evidence_matches_direct_computation():
    circuit, var_a, var_b, var_c = build_three_independent_variables_circuit()
    x = variable(Coin)

    backend = ProbabilisticBackend(model_registry=DictRegistry(models={Coin: circuit}))
    result = probability_of(x.a < 0.5, evidence=x.a < 0.8).first(backend=backend)

    query_and_evidence = SimpleEvent.from_data({var_a: closed(0, 0.5)})
    evidence = SimpleEvent.from_data({var_a: closed(0, 0.8)})
    expected = circuit.probability(
        event=query_and_evidence.as_composite_set()
    ) / circuit.probability(event=evidence.as_composite_set())
    assert result == pytest.approx(expected)


def test_probability_given_evidence_evaluates_natively_by_counting_evidence_rows():
    x = variable(Coin, domain=_COIN_DOMAIN)
    result = probability_of(x.b < 1, evidence=x.a < 0.5).first()

    # 4 coins have a < 0.5, 2 of them also have b < 1
    assert result == pytest.approx(2 / 4)


def test_probability_given_impossible_evidence_raises():
    circuit, var_a, var_b, var_c = build_three_independent_variables_circuit()
    x = variable(Coin)

    backend = ProbabilisticBackend(model_registry=DictRegistry(models={Coin: circuit}))
    with pytest.raises(EvidenceHasZeroProbability):
        probability_of(x.a < 0.5, evidence=x.a > 2).first(backend=backend)


def test_probability_given_evidence_no_row_satisfies_raises_natively():
    x = variable(Coin, domain=_COIN_DOMAIN)

    with pytest.raises(EvidenceHasZeroProbability):
        probability_of(x.a < 0.5, evidence=x.a > 2).first()


def test_probability_given_evidence_on_other_class_rejected():
    x = variable(Coin)
    y = variable(OtherClass)

    with pytest.raises(JointQueryAcrossClassesNotSupported):
        probability_of(x.a < 0.5, evidence=y.d < 0.5).first(
            backend=ProbabilisticBackend(model_registry=DictRegistry(models={}))
        )


def test_probability_takes_evidence_as_second_positional_argument():
    x = variable(Coin, domain=_COIN_DOMAIN)

    result = probability_of(x.b < 1, x.a < 0.5).first()

    assert result == probability_of(x.b < 1, evidence=x.a < 0.5).first()
