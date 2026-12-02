#!/usr/bin/env python
"""
Runs the PR2 apartment cupboard demo in kinematic simulation and checks that the
cupboard above the oven ends up open.
"""

from __future__ import annotations

import traceback

from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF

# %% running the demo


def main() -> None:
    """
    Run the demo, and exit non-zero with a traceback on failure or if the cupboard door
    did not reach its upper limit.
    """
    try:
        import demo

        world = demo.main(executor_type=KinematicallySimulatedPlanExecutor)
        door_hinge = world.get_body_by_name(
            demo.ApartmentBody.CUPBOARD_HANDLE
        ).get_first_parent_connection_of_type(ActiveConnection1DOF)
        opened_by = door_hinge.position
        fully_open = door_hinge.dof.limits.upper.position
        print(f"The cupboard door stands at {opened_by:.3f} of {fully_open:.3f} rad.")
        if abs(opened_by - fully_open) > 0.05:
            exit(1)
    except Exception:
        traceback.print_exc()
        exit(1)


if __name__ == "__main__":
    main()
