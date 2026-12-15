"""
Starts a Giskard that simulates Tracy, prints the process identity of its Giskard and
waits until it is killed.
"""

import threading

from cramera_bridge.real_robot import GiskardProcess, GiskardScript

STANDALONE = GiskardScript(
    module="giskardpy.middleware.ros2.scripts.iai_robots.tracy.tracy_standalone",
    commands_the_real_robot=False,
)

if __name__ == "__main__":
    with GiskardProcess(STANDALONE).running() as giskard:
        print(giskard.pid, flush=True)
        threading.Event().wait()
