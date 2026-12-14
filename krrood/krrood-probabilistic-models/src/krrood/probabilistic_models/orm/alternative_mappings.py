"""
Alternative mappings that store probabilistic models through another representation.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Self

from krrood.ormatic.data_access_objects.alternative_mappings import AlternativeMapping
from krrood.probabilistic_models.adapters.rustworkx_tensorized.rustworkx_to_tensorized import (
    RustworkxCircuitToLayeredCircuitConverter,
)
from krrood.probabilistic_models.adapters.rustworkx_tensorized.tensorized_to_rustworkx import (
    LayeredCircuitToRustworkxCircuitConverter,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)

# %% circuits of rustworkx


@dataclass(kw_only=True, eq=False)
class ProbabilisticCircuitMapping(AlternativeMapping[ProbabilisticCircuit]):
    """
    Alternative mapping for a circuit of rustworkx, stored as its folded layered circuit
    and loaded back as a circuit of rustworkx with the same units and distribution.
    """

    folded_circuit: LayeredProbabilisticCircuit
    """
    The layered form of the circuit, its layers of one type at one height folded into
    one layer each.
    """

    @classmethod
    def from_domain_object(cls, *, obj: ProbabilisticCircuit) -> Self:
        return cls(
            folded_circuit=RustworkxCircuitToLayeredCircuitConverter.convert(
                data=obj
            ).folded()
        )

    def to_domain_object(self) -> ProbabilisticCircuit:
        return LayeredCircuitToRustworkxCircuitConverter.convert(
            data=self.folded_circuit
        )
