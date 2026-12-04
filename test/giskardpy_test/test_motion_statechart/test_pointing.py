"""
Tests of the debug expressions the pointing tasks draw.
"""

from __future__ import annotations

from giskardpy.motion_statechart.tasks.pointing import Pointing, PointingCone
from krrood_spatial_math.spatial_types import (
    Point3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world import World
from test.giskardpy_test.test_motion_statechart.debug_expression_helpers import (
    CURRENT_COLOR,
    GOAL_COLOR,
    debug_expression_by_name,
)
from ..motion_control_context import add_to_statechart_with_motion_control
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain


class TestPointingDebugExpressions:
    """
    Pointing tasks register the pointing axis (current) and goal axis (goal) as
    green/red debug expressions, named with the task name.
    """

    def test_pointing(self, *, cylinder_bot_world: World):
        """
        A pointing task draws the direction to its goal and its pointing axis as vectors
        in the goal and the current colour.
        """
        root = cylinder_bot_world.root
        tip = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="bot")
        task = Pointing(
            kinematic_chain=KinematicChain(root=root, tip=tip),
            goal_point=Point3Dimensional(x=1, reference_frame=root),
            pointing_axis=Vector3Dimensional(x=1, reference_frame=tip),
            name="point",
        )

        add_to_statechart_with_motion_control(task, cylinder_bot_world)
        artifacts = task.build()

        goal = debug_expression_by_name(artifacts.debug_expressions, "point/goal")
        current = debug_expression_by_name(artifacts.debug_expressions, "point/current")
        assert isinstance(goal.expression, Vector3Dimensional)
        assert isinstance(current.expression, Vector3Dimensional)
        assert goal.color == GOAL_COLOR
        assert current.color == CURRENT_COLOR

    def test_pointing_cone(self, *, cylinder_bot_world: World):
        """
        A pointing cone task draws the direction to its goal and its pointing axis as
        vectors in the goal and the current colour.
        """
        root = cylinder_bot_world.root
        tip = cylinder_bot_world.get_kinematic_structure_entity_by_name(name="bot")
        task = PointingCone(
            kinematic_chain=KinematicChain(root=root, tip=tip),
            goal_point=Point3Dimensional(x=1, reference_frame=root),
            pointing_axis=Vector3Dimensional(x=1, reference_frame=tip),
            cone_theta=0.1,
            name="cone",
        )

        add_to_statechart_with_motion_control(task, cylinder_bot_world)
        artifacts = task.build()

        goal = debug_expression_by_name(artifacts.debug_expressions, "cone/goal")
        current = debug_expression_by_name(artifacts.debug_expressions, "cone/current")
        assert isinstance(goal.expression, Vector3Dimensional)
        assert isinstance(current.expression, Vector3Dimensional)
        assert goal.color == GOAL_COLOR
        assert current.color == CURRENT_COLOR
