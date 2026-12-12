"""
A coraplex demo for the onboarding tests: it lowers a box onto a table by a plan, which
a coraplex plan executor runs in a statechart, one step per height.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

from typing_extensions import Optional

from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.node import StatechartNode, SucceedsOnObservingTrue
from cramph.statechart import Statechart
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Box, Color, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

TABLE_HEIGHT = 0.75
"""
The height of the table's top, in metres.
"""

BOX_SIZE = 0.1
"""
The edge length of the box, in metres.
"""

BOX_HEIGHTS = (1.2, 1.0, 0.9, TABLE_HEIGHT + BOX_SIZE / 2)
"""
The heights the box is moved to, the last one resting on the table.
"""

FAILURE_ARGUMENT = "--fail"
"""
Makes the demo exit with :data:`FAILURE_STATUS` once its plan was compiled.
"""

FAILURE_STATUS = 3
"""
The exit status of a demo asked to fail.
"""

# %% world


@dataclass
class SlidingBoxWorld:
    """
    A table fixed to the root and a free box above it.
    """

    world: World
    """
    The world.
    """

    table: Body
    """
    The table.
    """

    box: Body
    """
    The box.
    """

    box_connection: Connection6DoF
    """
    The connection holding the box.
    """

    @classmethod
    def build(cls) -> SlidingBoxWorld:
        """
        :return: A new world with the box above the table.
        """
        world = World()
        root = Body(name=PrefixedName(name="map"))
        table = Body(
            name=PrefixedName(name="table", prefix="demo"),
            visual=ShapeCollection(
                shapes=[
                    Box(
                        scale=Scale(x=1.0, y=0.6, z=0.05),
                        color=Color.from_red_green_blue(red=0.6, green=0.4, blue=0.2),
                    )
                ]
            ),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=1.0, y=0.6, z=0.05))]),
        )
        box = Body(
            name=PrefixedName(name="box", prefix="demo"),
            visual=ShapeCollection(
                shapes=[Box(scale=Scale(x=BOX_SIZE, y=BOX_SIZE, z=BOX_SIZE))]
            ),
            collision=ShapeCollection(
                shapes=[Box(scale=Scale(x=BOX_SIZE, y=BOX_SIZE, z=BOX_SIZE))]
            ),
        )
        with world.modify_world():
            world.add_kinematic_structure_entity(kinematic_structure_entity=root)
            world.add_connection(
                connection=FixedConnection(
                    parent=root,
                    child=table,
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=0.0, y=0.0, z=TABLE_HEIGHT - 0.025
                    ),
                )
            )
            box_connection = Connection6DoF.create_with_dofs(
                parent=root, child=box, world=world
            )
            world.add_connection(connection=box_connection)
        built = cls(world=world, table=table, box=box, box_connection=box_connection)
        built.move_box(BOX_HEIGHTS[0])
        return built

    def move_box(self, height: float) -> None:
        """
        :param height: The height the box's centre is moved to, above the table's centre.
        """
        lower_box(self.box_connection, height)


def lower_box(box_connection: Connection6DoF, height: float) -> None:
    """
    :param box_connection: The connection holding the box to its world's root.
    :param height: The height the box's centre is moved to.
    """
    box_connection.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.0, y=0.0, z=height, reference_frame=box_connection.parent
    )


# %% plan


@dataclass(eq=False, repr=False)
class BoxLowering(SucceedsOnObservingTrue, StatechartNode):
    """
    Moves the box to one height on its first tick, and is done then.
    """

    box_connection: Optional[Connection6DoF] = field(default=None, kw_only=True)
    """
    The connection holding the box, which the plan's document refers to by its id.
    """

    height: float = field(default=0.0, kw_only=True)
    """
    The height the box is moved to.
    """

    def on_tick(self) -> ObservationStateValue:
        lower_box(self.box_connection, self.height)
        return ObservationStateValue.TRUE


# %% demo


def main() -> None:
    """
    Lower the box onto the table, one height after another, by a plan a coraplex
    executor runs.

    :raises SystemExit: With :data:`FAILURE_STATUS` when the demo is asked to fail.
    """
    scene = SlidingBoxWorld.build()
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext(world=scene.world)
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(
        node=Sequence(
            nodes=[
                BoxLowering(
                    name=f"lower to {height}",
                    box_connection=scene.box_connection,
                    height=height,
                )
                for height in BOX_HEIGHTS
            ]
        )
    )
    executor.compile(statechart=statechart)
    if FAILURE_ARGUMENT in sys.argv[1:]:
        sys.exit(FAILURE_STATUS)
    executor.execute()


if __name__ == "__main__":
    main()
