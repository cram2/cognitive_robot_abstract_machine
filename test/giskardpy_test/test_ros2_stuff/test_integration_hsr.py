"""
Integration tests of Giskard controlling the HSR.
"""

from dataclasses import dataclass, field

import pytest
from giskardpy.middleware.ros2.robot_interface_config import (
    StandAloneRobotInterfaceConfig,
)
from giskardpy.middleware.ros2.server_config import GiskardServerConfig
from giskardpy.middleware.ros2.giskard import Giskard
from giskardpy.middleware.ros2.giskard_tester import GiskardTester
from cramph.composites import Sequence
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.monitors.overwrite_state_monitors import SetOdometry
from cramph.statechart import Statechart
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from giskardpy.qp.qp_controller_config import QPControllerConfig
from numpy import pi
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain


@pytest.fixture()
def default_joint_state(default_hsr_pose: dict[str, float]) -> dict[str, float]:
    return default_hsr_pose


@dataclass(kw_only=True)
class HSRTester(GiskardTester):
    base_footprint: KinematicStructureEntity = field(init=False)
    map: KinematicStructureEntity = field(init=False)

    def __post_init__(self):
        super().__post_init__()
        self.base_footprint = self.client_world.get_kinematic_structure_entity_by_name(
            name="base_footprint"
        )
        self.map = self.client_world.root

    def setup_giskard(self) -> Giskard:
        return Giskard(
            world_source=WorldSpecification(
                robots=[
                    RobotSpecification.specify_real_robot(semantic_annotation_type=HSRB)
                ]
            ),
            robot_interface_config=StandAloneRobotInterfaceConfig(),
            server_config=GiskardServerConfig(),
            publishes_visualization_markers=False,
            existing_tf_waiting_time=0,
            qp_controller_config=QPControllerConfig.create_with_simulation_defaults(),
        )


@pytest.fixture()
def robot():
    c = HSRTester()
    try:
        yield c
    finally:
        print("tear down")
        c.close()


# %% motions through the action server


def test_move_base(giskard: HSRTester) -> None:
    """
    The base of the HSR reaches goal poses after its odometry was set.
    """
    statechart = Statechart(context=giskard.api.context)
    statechart.add_node(
        node=(
            node := Sequence(
                nodes=[
                    SetOdometry(
                        base_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_axis_angle(
                            x=1.0,
                            y=1.0,
                            axis=Vector3Dimensional.Z(),
                            angle=pi / 3,
                            reference_frame=giskard.map,
                        ),
                    ),
                    CartesianPose(
                        kinematic_chain=KinematicChain(
                            root=giskard.default_root, tip=giskard.base_footprint
                        ),
                        goal_pose=Pose3Dimensional.from_xyz_axis_angle(
                            x=1.0,
                            axis=Vector3Dimensional.Z(),
                            angle=pi,
                            reference_frame=giskard.map,
                        ),
                    ),
                ]
            )
        )
    )
    statechart.add_node(node=EndMotion.when_true(node=node))
    giskard.api.compile(statechart=statechart)
    giskard.api.execute()
