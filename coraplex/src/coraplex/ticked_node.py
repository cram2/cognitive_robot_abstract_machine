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

    .. warning::
        A subclass lists this class before every other base that derives from
        :class:`~cramph.node.StatechartNode`, since a dataclass takes a field's default
        from the first such base.
    """

    ticking_framework: Framework | None = Framework.CORAPLEX
    """
    Coraplex, see :attr:`~cramph.node.StatechartNode.ticking_framework`.
    """
