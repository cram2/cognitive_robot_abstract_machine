"""
The control loop of Giskard, which runs a compiled motion statechart until it ends.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cramph.executor import StatechartExecutor
from cramph.statechart_run import RunInterruption
from giskardpy.middleware.ros2.command_publishing import CommandPublisher
from giskardpy.middleware.ros2.exceptions import WorldModelModifiedDuringMotionError
from giskardpy.middleware.ros2.cycle_counter import CycleCounter
from semantic_digital_twin.input_synchronization import WorldStateInputs
from giskardpy.middleware.ros2.world_updates import IncomingWorldUpdates
from giskardpy.motion_control import MotionControl
from semantic_digital_twin.world import World


# %% running a motion


@dataclass(kw_only=True)
class ControlLoop:
    """
    Runs a compiled motion statechart until it ends.

    Every cycle reads the inputs of the robot, ticks the controller and sends the
    resulting velocities back to the robot.
    """

    executor: StatechartExecutor
    """
    Computes the next command from the motion statechart.
    """

    inputs: WorldStateInputs
    """
    Writes the state of the robot into the world at the start of every cycle.
    """

    cycle_counter: CycleCounter
    """
    Ticked at the end of every cycle, shared with the idle loop of the motion server.
    """

    world_updates: IncomingWorldUpdates
    """
    Delivers the world updates of other processes at the start of every cycle.

    State updates are applied right away; a model change would invalidate the compiled
    motion statechart, so it terminates the motion and is applied by the idle loop
    instead.
    """

    command_publishers: list[CommandPublisher] = field(default_factory=list)
    """
    Sends the computed velocities to the robot at the end of every cycle.
    """

    @property
    def world(self) -> World:
        return self.executor.context.world

    def run(self, *, interruption: RunInterruption) -> None:
        """
        Run cycles until the motion statechart reaches an end motion.

        :raises Exception: What `interruption` raises, checked in every cycle.
        """
        while True:
            self.run_cycle(interruption=interruption)
            if self.executor.statechart.is_ended():
                return
            self.executor.pacer.sleep()

    def run_cycle(self, *, interruption: RunInterruption) -> None:
        """
        Synchronize the inputs, compute the next command and publish it.

        :raises Exception: What `interruption` raises.
        :raises WorldModelModifiedDuringMotionError: If another process modified the
            world model.
        """
        self.apply_world_updates()
        self.inputs.synchronize()
        interruption.raise_if_interrupted()
        self.executor.tick()
        self.publish_commands()
        self.cycle_counter.tick()

    def apply_world_updates(self) -> None:
        """
        Take over the state of other processes and stop on a model change.

        :raises WorldModelModifiedDuringMotionError: If another process modified the
            world model, or is in the middle of doing so.
        """
        if self.world.world_is_being_modified:
            raise WorldModelModifiedDuringMotionError()
        self.world_updates.apply_state_updates()
        if self.world_updates.has_pending_model_change:
            raise WorldModelModifiedDuringMotionError()

    def publish_commands(self) -> None:
        """
        Send the velocities of the current cycle to the robot.
        """
        for command_publisher in self.command_publishers:
            command_publisher.publish()

    def stop(self) -> None:
        """
        Bring the robot to a halt and clear the commanded velocities.
        """
        for command_publisher in self.command_publishers:
            command_publisher.stop()
        MotionControl.set_velocity_acceleration_jerk_to_zero(world=self.world)
        self.world.notify_state_change()
