"""
Steps of work in a workshop, of which only some use tools, for conditions that hold for
one class of steps only.
"""

from __future__ import annotations

import enum
from abc import ABC
from dataclasses import dataclass

# %% tools and times


@dataclass(kw_only=True, eq=False)
class Tool:
    """
    A tool of the workshop, which is equal only to itself.
    """

    weight: float
    """
    The weight of the tool in kilograms.
    """


class WaitingTime(enum.Enum):
    """
    How long a step waits.
    """

    SHORT = enum.auto()
    LONG = enum.auto()


# %% steps


@dataclass(kw_only=True)
class WorkStep(ABC):
    """
    A step of work.
    """


@dataclass(kw_only=True)
class DrillStep(WorkStep):
    """
    A drilling, which needs a tool.
    """

    tool: Tool
    """
    The tool drilled with.
    """

    depth: float = 1.0
    """
    The depth drilled to in centimetres.
    """


@dataclass(kw_only=True)
class SwapStep(WorkStep):
    """
    An exchange of one tool for another.
    """

    removed_tool: Tool
    """
    The tool put away.
    """

    inserted_tool: Tool
    """
    The tool taken instead.
    """


@dataclass(kw_only=True)
class InspectionStep(WorkStep):
    """
    An inspection, which may have a spare tool at hand.
    """

    spare_tool: Tool | None = None
    """
    The spare tool, or ``None`` without one.
    """

    magnification: float = 1.0
    """
    The magnification of the lens looked through.
    """


@dataclass(kw_only=True)
class WaitStep(WorkStep):
    """
    A pause, which uses no tool.
    """

    duration: WaitingTime
    """
    How long the pause is.
    """


@dataclass(kw_only=True)
class WorkPlan:
    """
    Steps of work done in order.
    """

    steps: list[WorkStep]
    """
    The steps.
    """
