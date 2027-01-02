"""
The demo tries the requested approaches without losing other Simox candidates.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from types import ModuleType
from unittest.mock import Mock

import pytest

from coraplex.external_interfaces.simox_grasp_planner import (
    RankedGrasp,
    SimoxConfiguration,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale
from semantic_digital_twin.world_description.world_entity import Body

from .test_simox_demo import simox_demo_module

# %% Test geometry and service results


@dataclass(kw_only=True)
class CartonScene:
    """
    A symmetric carton with a base on either side of it.
    """

    milk: Milk
    """
    The object grasped by a candidate.
    """

    robot: Body
    """
    The simulated base frame from which the grasp is approached.
    """

    @classmethod
    def create(cls, *, carton_yaw: float = 0.0, robot_x: float = -1.0) -> CartonScene:
        """
        Create a stationary scene with independent carton rotation and base position.
        """
        world = World.create_with_root_body()
        carton = BodySpecification.box(name="milk", scale=Scale(x=0.1, y=0.1, z=0.2))
        carton_root = carton.spawn(
            world=world,
            parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                z=1.0, yaw=carton_yaw, reference_frame=world.root
            ),
        )
        robot = BodySpecification(name="robot").spawn(
            world=world,
            parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=robot_x, reference_frame=world.root
            ),
        )
        milk = Milk(root=carton_root)
        with world.modify_world():
            world.add_semantic_annotation(semantic_annotation=milk)
        return cls(milk=milk, robot=robot)

    def grasp(
        self, *, yaw: float = 0.0, pitch: float = 0.0, y: float = 0.0
    ) -> GraspCandidate:
        """
        Place an inward approach at the desired lateral offset in the carton frame.
        """
        return GraspCandidate(
            graspable=self.milk,
            grasp_pose=Pose3Dimensional.from_xyz_rpy(
                y=y, pitch=pitch, yaw=yaw, reference_frame=self.milk.root
            ),
        )

    def planner(self, *, grasps: list[GraspCandidate]) -> Mock:
        """
        Return the requested candidates in decreasing Simox quality order.
        """
        planner = Mock()
        planner.plan_grasps_for_body.return_value = [
            RankedGrasp(candidate=grasp, quality=1 / rank, is_force_closure=True)
            for rank, grasp in enumerate(grasps, start=1)
        ]
        return planner


# %% Robot-relative preference


@pytest.mark.parametrize(
    ("carton_yaw", "robot_x", "facing_yaw"),
    [(0.0, -1.0, 0.0), (pi, -1.0, pi), (0.0, 1.0, pi)],
    ids=["initial", "rotated-carton", "robot-on-opposite-side"],
)
def test_auto_prefers_the_robot_facing_side(
    simox_demo_module: ModuleType, carton_yaw: float, robot_x: float, facing_yaw: float
) -> None:
    """
    Changing the carton or base pose changes which local yaw is tried first.
    """
    scene = CartonScene.create(carton_yaw=carton_yaw, robot_x=robot_x)
    front = scene.grasp(yaw=facing_yaw)
    back = scene.grasp(yaw=facing_yaw + pi)
    demo = simox_demo_module.SimoxDemonstration(
        planner=scene.planner(grasps=[back, front])
    )
    assert demo.candidates(
        graspable=scene.milk, arm=Mock(), robot_root=scene.robot
    ) == [front, back]


def test_auto_prefers_square_centered_approaches(simox_demo_module: ModuleType) -> None:
    """
    Place the face-on grasp ahead of comparable grasps near a corner.
    """
    scene = CartonScene.create()
    corner = scene.grasp(yaw=pi / 5)
    off_center = scene.grasp(y=0.045)
    center = scene.grasp()
    demo = simox_demo_module.SimoxDemonstration(
        planner=scene.planner(grasps=[off_center, corner, center])
    )
    assert (
        demo.candidates(graspable=scene.milk, arm=Mock(), robot_root=scene.robot)[0]
        is center
    )


def test_top_preference_keeps_other_grasps_available(
    simox_demo_module: ModuleType,
) -> None:
    """
    A lower-quality top grasp goes first and leaves a side grasp as a fallback.
    """
    scene = CartonScene.create()
    front, top = scene.grasp(), scene.grasp(pitch=pi / 2)
    demo = simox_demo_module.SimoxDemonstration(
        planner=scene.planner(grasps=[front, top]),
        grasp_approach=simox_demo_module.GraspApproach.TOP,
    )
    assert demo.candidates(
        graspable=scene.milk, arm=Mock(), robot_root=scene.robot
    ) == [top, front]


def test_any_preserves_quality_order(simox_demo_module: ModuleType) -> None:
    """
    The unrestricted approach preserves Simox's original order.
    """
    scene = CartonScene.create()
    grasps = [scene.grasp(pitch=-pi / 2), scene.grasp(yaw=pi), scene.grasp()]
    demo = simox_demo_module.SimoxDemonstration(
        planner=scene.planner(grasps=grasps),
        grasp_approach=simox_demo_module.GraspApproach.ANY,
    )
    assert (
        demo.candidates(graspable=scene.milk, arm=Mock(), robot_root=scene.robot)
        == grasps
    )


# %% Completed pickup and placement


def test_blocked_front_grasp_falls_back_to_top(
    simox_demo_module: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Reject a preferred pose in the full task trial and complete placement from above.
    """
    module = simox_demo_module
    planner = Mock()
    demo = module.profile_demo(
        robot=module.DemoRobot.PR2,
        carton=module.Carton.CEREAL,
        configuration=Mock(spec=SimoxConfiguration),
        surface_fallback=False,
        grasp_approach=module.GraspApproach.FRONT,
    )
    demo.planner = planner
    world = demo.build_simulated_world()
    carton = demo.target_carton(world=world)
    blocked = GraspCandidate(
        graspable=carton,
        grasp_pose=Pose3Dimensional.from_xyz_rpy(x=100, reference_frame=carton.root),
    )
    top = GraspCandidate(
        graspable=carton,
        # A recorded PR2 cereal grasp keeps the reachable wrist roll in this fixture.
        grasp_pose=Pose3Dimensional.from_xyz_quaternion(
            pos_x=-0.0610835060,
            pos_y=-0.0018819346,
            pos_z=0.0795995409,
            quat_x=0.7112014853,
            quat_y=0.0596323975,
            quat_z=-0.6978408389,
            quat_w=-0.0604531890,
            reference_frame=carton.root,
        ),
    )
    planner.plan_grasps_for_body.return_value = [
        RankedGrasp(candidate=blocked, quality=0.9, is_force_closure=True),
        RankedGrasp(candidate=top, quality=0.8, is_force_closure=True),
    ]
    executor = demo.create_executor(world=world)
    executor.compile(statechart=demo.build_statechart(context=executor.context))
    executor.execute()
    executor.close()
    demo.tear_down()
    demo.report_grasp_selection()
    result = module.PlacementResult.measure(
        goal=demo.placement_goal, carton=carton, world=world
    )
    assert result.meets_goal()
    assert (
        "Placement used a fallback grasp for the front preference."
        in capsys.readouterr().out
    )
