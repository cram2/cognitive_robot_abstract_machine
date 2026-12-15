"""
A package's own actions and object annotations outside CRAM, which the action discovery
offers and a library model's objects carry only because the identifier registry declares
them.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import List

from coraplex.robot_plans.actions.base import SequentialAction
from cramph.node import StatechartNode
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody


@dataclass(eq=False, repr=False, kw_only=True)
class BowAction(SequentialAction):
    """
    Bow, as a package outside CRAM declares it.
    """

    depth: float = 0.3
    """
    How deep to bow, in metres.
    """

    def create_steps(self) -> List[StatechartNode]:
        return []


@dataclass(eq=False, kw_only=True)
class Tray(HasRootBody):
    """
    A tray things are put into, as a package outside CRAM declares it.
    """


@dataclass(eq=False, repr=False, kw_only=True)
class FillTrayAction(SequentialAction):
    """
    Fill a tray, as a package outside CRAM declares it.
    """

    tray: Tray
    """
    The tray filled.
    """

    def create_steps(self) -> List[StatechartNode]:
        return []
