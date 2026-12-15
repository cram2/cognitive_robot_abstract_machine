"""
The world a simulated camera is rendered from, whose joints follow the world a plan's
steps move: a validation renders the robot's camera with the head where the plan's
steps before turned it, as a run's simulation does.
"""

from __future__ import annotations

from dataclasses import dataclass

from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF

# %% following the plan's world


@dataclass(frozen=True, kw_only=True)
class RenderedRobotPosture:
    """
    The world a simulated camera is rendered from, holding the plan's robots and the
    simulated scene's objects.
    """

    rendered_world: World
    """
    The world the camera is rendered from.
    """

    def follow(self, *, world: World) -> None:
        """
        :param world: A world of the plan whose steps moved its joints; every joint of
            one degree of freedom that :attr:`rendered_world` holds under the same name
            is put where it stands there. The objects keep where the scene stands them.
        """
        rendered = {
            connection.name: connection
            for connection in self.rendered_world.connections
            if isinstance(connection, ActiveConnection1DOF)
        }
        for connection in world.connections:
            if (
                isinstance(connection, ActiveConnection1DOF)
                and connection.name in rendered
            ):
                rendered[connection.name].position = connection.position
        self.rendered_world.notify_state_change()
