"""
A layer of a layered circuit with its depth from the root.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
        Layer,
    )


@dataclass(kw_only=True)
class LayerWithDepth:
    """
    A layer of a circuit together with its distance from the root.
    """

    depth: int
    """
    The number of layers between the root layer and this layer.
    """

    layer: Layer
    """
    The layer at that depth.
    """
