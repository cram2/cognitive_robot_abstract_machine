"""
A relation whose parts are of several concrete subclasses of its declared element type,
each with attributes of its own, and no aggregation statistic declared for it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# %% the parts


@dataclass(kw_only=True)
class Tool:
    """
    A hand tool, of which only its concrete kinds are ever packed.
    """

    mass: float
    """
    The mass of the tool, in kilograms.
    """


@dataclass(kw_only=True)
class Hammer(Tool):
    """
    A tool for striking.
    """

    head_mass: float
    """
    The mass of the head alone, in kilograms.
    """


@dataclass(kw_only=True)
class Screwdriver(Tool):
    """
    A tool for turning screws.
    """

    tip_width: float
    """
    The width of the blade at its tip, in millimetres.
    """


@dataclass(kw_only=True)
class Wrench(Tool):
    """
    A tool that no toolbox of the training data holds.
    """

    jaw_width: float
    """
    The width the jaw opens to, in millimetres.
    """


# %% the owner of the parts


@dataclass(kw_only=True)
class Toolbox:
    """
    A toolbox whose size grows with the number of tools in it.
    """

    capacity: float
    """
    How much the toolbox holds, in litres.
    """

    tools: list[Tool]
    """
    The tools in the toolbox.
    """

    spare_tools: list[Tool] | None = None
    """
    The tools kept in the lid, or ``None`` for a toolbox without a lid.
    """


@dataclass(kw_only=True)
class ToolboxPacking:
    """
    Packs toolboxes with hammers and screwdrivers.
    """

    litres_per_tool: float = 0.5
    """
    How much more a toolbox holds for every tool in it, in litres.
    """

    def packed_toolboxes(self, *, count: int, seed: int) -> list[Toolbox]:
        """
        :param count: The number of toolboxes.
        :param seed: The seed of the random draws.
        :return: Toolboxes of one to three hammers and none to two screwdrivers each,
            the first of which holds only screwdrivers.
        """
        generator = np.random.default_rng(seed)
        toolboxes = [
            self.toolbox(hammer_count=0, screwdriver_count=2, generator=generator)
        ]
        for index in range(count - 1):
            toolboxes.append(
                self.toolbox(
                    hammer_count=1 + index % 3,
                    screwdriver_count=(index // 3) % 3,
                    generator=generator,
                )
            )
        return toolboxes

    def toolbox(
        self,
        *,
        hammer_count: int,
        screwdriver_count: int,
        generator: np.random.Generator,
    ) -> Toolbox:
        """
        :param hammer_count: The number of hammers in the toolbox.
        :param screwdriver_count: The number of screwdrivers in the toolbox.
        :param generator: Where the random draws come from.
        :return: A toolbox holding the hammers, then the screwdrivers.
        """
        hammers = [
            Hammer(
                mass=float(generator.uniform(0.5, 0.8)),
                head_mass=float(generator.uniform(0.3, 0.5)),
            )
            for _ in range(hammer_count)
        ]
        screwdrivers = [
            Screwdriver(
                mass=float(generator.uniform(0.05, 0.1)),
                tip_width=float(generator.uniform(3.0, 6.0)),
            )
            for _ in range(screwdriver_count)
        ]
        return Toolbox(
            capacity=self.litres_per_tool * (hammer_count + screwdriver_count)
            + float(generator.uniform(0.0, 0.1)),
            tools=[*hammers, *screwdrivers],
        )
