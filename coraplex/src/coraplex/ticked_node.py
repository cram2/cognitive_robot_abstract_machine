"""
The base class of the nodes coraplex ticks, which names coraplex as their framework.
"""

from __future__ import annotations

from dataclasses import dataclass

from cramph.data_types import Framework
from cramph.node import StatechartNode


@dataclass(eq=False, repr=False, kw_only=True)
class CoraplexTickedNode(StatechartNode):
    """
    A node that coraplex ticks, which every node class of coraplex inherits apart from
    the terminal nodes, see :class:`~cramph.node.TerminalNode`.
    """

    ticking_framework: Framework | None = Framework.CORAPLEX
    """
    Coraplex, see :attr:`~cramph.node.StatechartNode.ticking_framework`.
    """
