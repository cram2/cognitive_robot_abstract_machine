"""
The framework that ticks the nodes of giskardpy: its name, and the base class of its
nodes that names it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from cramph.node import StatechartNode
from krrood.patterns.classproperty import classproperty


class MotionFramework(StrEnum):
    """
    The frameworks of giskardpy, as
    :attr:`~cramph.node.StatechartNode.ticking_framework` names them.
    """

    GISKARD = "giskard"
    """
    Ticks the nodes of giskardpy, see :class:`GiskardTickedNode`.
    """


@dataclass(eq=False, repr=False, kw_only=True)
class GiskardTickedNode(StatechartNode):
    """
    A node that Giskard ticks, which every node class of giskardpy inherits apart from
    the terminal nodes, see :class:`~cramph.node.TerminalNode`.
    """

    @classproperty
    def ticking_framework(cls) -> str:
        """
        :return: Giskard, see :attr:`~cramph.node.StatechartNode.ticking_framework`.
        """
        return MotionFramework.GISKARD
