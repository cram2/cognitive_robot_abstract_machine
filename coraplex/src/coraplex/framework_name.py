"""
The framework that ticks the nodes of coraplex: its name, and the base class of its
nodes that names it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from cramph.node import StatechartNode
from krrood.patterns.classproperty import classproperty


class PlanFramework(StrEnum):
    """
    The frameworks of coraplex, as :attr:`~cramph.node.StatechartNode.ticking_framework`
    names them.
    """

    CORAPLEX = "coraplex"
    """
    Ticks the nodes of coraplex, see :class:`CoraplexTickedNode`.
    """


@dataclass(eq=False, repr=False, kw_only=True)
class CoraplexTickedNode(StatechartNode):
    """
    A node that coraplex ticks, which every node class of coraplex inherits apart from
    the terminal nodes, see :class:`~cramph.node.TerminalNode`.
    """

    @classproperty
    def ticking_framework(cls) -> str:
        """
        :return: coraplex, see :attr:`~cramph.node.StatechartNode.ticking_framework`.
        """
        return PlanFramework.CORAPLEX
