"""
The supports of the components of every node of a layered circuit.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.random_events.product_algebra import Event


@dataclass(kw_only=True)
class NodeComponentSupports:
    """
    What the components of one node of a layer model.
    """

    node: int
    """
    Which node of the layer it is.
    """

    supports: list[Event]
    """
    What each of that node's components models, one event per component.
    """

    def mixes(self) -> bool:
        """
        :return: Whether the node draws on more than one component, which is what makes
            it a mixture rather than a node passing one component through.
        """
        return len(self.supports) > 1
