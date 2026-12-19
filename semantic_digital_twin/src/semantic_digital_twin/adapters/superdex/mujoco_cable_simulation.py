"""
A MuJoCo simulation of a world's rigid bodies with its cables simulated by SuperDex
alongside.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import mujoco
import numpy
from krrood.patterns.called_positionally import called_positionally
from numpy.typing import NDArray
from physics_simulators.mujoco_simulator import MujocoSimulator
from typing_extensions import Any

from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.adapters.superdex.cable_simulation import (
    BodyPoses,
    SuperdexCableSimulation,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

# %% body poses


@dataclass(kw_only=True)
class MujocoBodyPoses(BodyPoses):
    """
    The poses MuJoCo simulates the bodies of a world in; unlike the world's state, they
    show where a servoed joint has got to rather than where it was commanded to.
    """

    simulator: MujocoSimulator
    """
    The simulator the bodies are simulated in.
    """

    def world_T_body(self, *, body: Body) -> NDArray[numpy.float64]:
        body_data = self.simulator._mj_data.body(body.name.name)
        rotation = numpy.zeros(9)
        mujoco.mju_quat2Mat(rotation, body_data.xquat)
        pose = numpy.eye(4)
        pose[:3, :3] = rotation.reshape(3, 3)
        pose[:3, 3] = body_data.xpos
        return pose


# %% simulation


class MujocoSuperdexSim(MujocoSim):
    """
    Simulates the rigid bodies of a world in MuJoCo and its cables in SuperDex; the
    cables touch the collision shapes of a chosen set of bodies.

    Only the stepped simulation advances the cables: every
    :meth:`step_simulation` steps MuJoCo and then the cables over the same period. The
    cables push nothing back onto the rigid bodies; MuJoCo shows a cable through the
    visual shapes of its node bodies, which follow the world's state and are never taken
    back from MuJoCo.
    """

    cable_simulation: SuperdexCableSimulation
    """
    The simulation of the world's cables.
    """

    def __init__(
        self,
        world: World,
        colliding_bodies: list[Body],
        headless: bool = False,
        step_size: float = 1e-3,
        file_path: Path | None = None,
        **kwargs: Any,
    ) -> None:
        """
        :param world: The world to simulate.
        :param colliding_bodies: The bodies whose collision shapes the cables touch.
        :param headless: Whether to run the simulation without a viewer.
        :param step_size: The step size of the MuJoCo simulation, in seconds.
        :param file_path: The file to save the world to, see :class:`MujocoSim`.
        """
        super().__init__(
            world=world,
            headless=headless,
            step_size=step_size,
            file_path=file_path,
            **kwargs,
        )
        # The body poses are only computed once the kinematics has run.
        mujoco.mj_forward(self.simulator._mj_model, self.simulator._mj_data)
        self.cable_simulation = SuperdexCableSimulation(
            world=world,
            colliding_bodies=colliding_bodies,
            body_poses=MujocoBodyPoses(simulator=self.simulator),
        )
        self.synchronizer.connections_moved_elsewhere = {
            node_body.parent_connection
            for simulated_cable in self.cable_simulation.cables
            for node_body in simulated_cable.cable.node_bodies
        }

    def start_stepped_simulation(self) -> None:
        """
        Start the simulation as :meth:`MujocoSim.start_stepped_simulation` does, with
        the body poses the cables see computed for the state it starts in, and the world
        taking in the rigid bodies once per :meth:`step_simulation` only.
        """
        super().start_stepped_simulation()
        self.synchronizer.sync_rate_hz = 0
        mujoco.mj_forward(self.simulator._mj_model, self.simulator._mj_data)

    @called_positionally
    def step_simulation(self, *, duration: timedelta) -> None:
        """
        Advance the rigid bodies as :meth:`MujocoSim.step_simulation` does and the
        cables over the same period, then have the world take in the rigid bodies.
        """
        super().step_simulation(duration=duration)
        self.cable_simulation.step(duration=duration)
        self.synchronizer.read_simulation_state()
