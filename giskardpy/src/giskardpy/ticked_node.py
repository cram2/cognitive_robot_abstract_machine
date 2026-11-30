"""
The base class of the nodes Giskard ticks, which names Giskard as their framework.
"""

from __future__ import annotations

from dataclasses import dataclass

from cramph.data_types import Framework
from cramph.node import StatechartNode


@dataclass(eq=False, repr=False, kw_only=True)
class GiskardTickedNode(StatechartNode):
    """
    A node that Giskard ticks, which every node class of giskardpy inherits apart from
    the terminal nodes, see :class:`~cramph.node.TerminalNode`.
    """

    ticking_framework: Framework | None = Framework.GISKARDPY
    """
    Giskard, see :attr:`~cramph.node.StatechartNode.ticking_framework`.
    """
