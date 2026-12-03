"""
Small structural causal models whose effects are known in closed form, for the
benchmark's tests.
"""

from __future__ import annotations

from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)

from experiments.causal_structure_learning.structural_causal_models import (
    NoisyOrMechanism,
    StructuralCausalModel,
)

# %% a confounded effect


def noisy_or_fork(*, hidden: list[str] | None = None) -> StructuralCausalModel:
    """
    :param hidden: The nodes the rows leave out.
    :return: Z → X, Z → Y, X → Y, each a noisy-or with leak 0.05: Z is on with
        probability 0.5, X turns on from Z with strength 0.8, and Y from X with 0.3 and
        from Z with 0.9.
    """
    return StructuralCausalModel(
        graph=DirectedGraphWithHiddenNodes(
            directed=[("Z", "X"), ("Z", "Y"), ("X", "Y")], hidden=hidden or []
        ),
        mechanisms={
            "Z": NoisyOrMechanism(parents=[], strengths=[], leak=0.5),
            "X": NoisyOrMechanism(parents=["Z"], strengths=[0.8], leak=0.05),
            "Y": NoisyOrMechanism(parents=["X", "Z"], strengths=[0.3, 0.9], leak=0.05),
        },
    )
