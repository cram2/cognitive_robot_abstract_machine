"""
Demonstrations of the HSRB acting in the scenes of the Sage10k dataset.
"""

from __future__ import annotations

from dataclasses import field
from functools import cached_property

import numpy as np

from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.entity_query_language.factories import *
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from cramph.context import ContextExtension
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from experiments.sage_10k.sage10k_actions import Sage10kOpenDoor
from coraplex.robot_plans.actions.composite.transporting import (
    MoveAndPickUpAction,
    MoveAndPlaceAction,
)
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from semantic_digital_twin.adapters.sage_10k_dataset.loader import Sage10kDatasetLoader
from semantic_digital_twin.adapters.sage_10k_dataset.utils import (
    Sage10kActionableScenes,
    create_hsrb_in_world,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    RoomWithWallsAndDoors,
    DoorWithType,
)
from semantic_digital_twin.semantic_annotations.natural_language import (
    NaturalLanguageWithTypeDescription,
)
from semantic_digital_twin.reasoning.predicates import (
    compute_euclidean_planar_distance,
    SupportedBy,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from krrood_spatial_math.spatial_types import (
    Point3Dimensional,
    Pose3Dimensional,
    Vector3Dimensional,
)
from krrood.symbolic_math.symbolic_math import Scalar
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from cramph.composites import Sequence
from cramph.node import StatechartNode


@dataclass(kw_only=True)
class Sage10kAbstractDemoHSRB:
    """
    Base class for all Sage10k demos with the HSRB robot.

    Extend this class to create a new demo.
    """

    scene_url: ClassVar[str]
    """
    The URL of the scene to use for the demo.
    """

    world: Optional[World] = field(init=False, default=None)
    """
    The world to execute the demo in.

    Only available after calling `create_world()`.
    """

    def create_world(self):
        """
        Create the world and the HSRB robot.

        Updated self.world `in-place`.
        """
        loader = Sage10kDatasetLoader()
        self.world = loader.create_scene(scene_url=self.scene_url).create_world()
        create_hsrb_in_world(self.world)
        self.preprocess_world()

    def preprocess_world(self):
        """
        Preprocess the world before executing the demo `in-place`.

        Removes every body associated with a NaturalLanguageWithTypeDescription too
        close to the main entrance.

        Can only be used after the world has been created.
        """
        self.robot.root.parent_connection.origin = self.robot_starting_pose
        v = variable(
            NaturalLanguageWithTypeDescription,
            self.world.semantic_annotations,
        )
        obstacles_of_main_entrance = an(
            entity(v).where(
                compute_euclidean_planar_distance(
                    v.root, self.main_entrance.root, Vector3Dimensional.Z()
                )
                < 0.9
            )
        )

        self.remove_rooted_annotations(
            semantic_annotations=obstacles_of_main_entrance.evaluate()
        )

    @cached_property
    def robot(self) -> HSRB:
        """
        :return: The HSRB of this demo's world.
        """
        return self.world.get_semantic_annotations_by_type(
            semantic_annotation_type=HSRB
        )[0]

    @property
    def arm(self) -> Arm:
        """
        :return: The HSRB's only arm.
        """
        return self.robot.all_arms[0]

    def remove_rooted_annotations(
        self, *, semantic_annotations: Iterable[HasRootBody]
    ) -> None:
        """
        Remove the given semantic annotations and their root bodies from the world.
        Updated self.world `in-place`.

        :param semantic_annotations: The semantic annotations to remove.
        """
        with self.world.modify_world():
            for annotation in semantic_annotations:
                self.world.remove_kinematic_structure_entity(
                    kinematic_structure_entity=annotation.root
                )
                self.world.remove_semantic_annotation(semantic_annotation=annotation)

    @property
    def robot_starting_pose(self) -> Pose3Dimensional:
        """
        The pose the robot starts the demo from.
        """
        raise NotImplementedError

    @cached_property
    def main_entrance(self) -> DoorWithType:
        door_v = variable(DoorWithType, self.world.semantic_annotations)
        main_entrance: DoorWithType = an(entity(door_v)).first()
        return main_entrance

    @cached_property
    def context_extensions(self) -> list[ContextExtension]:
        """
        What the demo's plan reads from its context: the robot of the world, and the
        probabilistic backend its statements are grounded with.
        """
        return [
            RobotAccess(
                robot=self.world.get_semantic_annotations_by_type(
                    semantic_annotation_type=AbstractRobot
                )[0]
            ),
            StatementGrounding(query_backend=ProbabilisticBackend()),
        ]

    @property
    def plan(self) -> StatechartNode:
        """
        The plan the robot executes in this demo.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class Sage10kGymDemo(Sage10kAbstractDemoHSRB):
    """
    Collect a bottle from the bench and put it in the bin.
    """

    scene_url: ClassVar[str] = Sage10kActionableScenes.GYM

    @property
    def robot_starting_pose(self) -> Pose3Dimensional:
        """
        The pose the robot starts the demo from.
        """
        return Pose3Dimensional.from_xyz_rpy(
            x=3, y=-7, z=0, reference_frame=self.world.root
        )

    @property
    def world_P_object_of_interest(self) -> Point3Dimensional:
        return Point3Dimensional(1.03, -0.716, 0.203, reference_frame=self.world.root)

    @property
    def pickup_navigation_pose(self) -> Pose2Dimensional:
        """
        Where the robot stands to pick up the object of interest.
        """
        return Pose2Dimensional.from_xy_yaw(
            x=0.94, y=0.2, yaw=-np.pi / 2, reference_frame=self.world.root
        )

    @property
    def place_pose(self) -> Pose3Dimensional:
        """
        The pose at which the demo places the object.
        """
        return Pose3Dimensional.from_xyz_rpy(
            x=-0.15, y=4.55, z=0.865, yaw=np.pi / 2, reference_frame=self.world.root
        )

    @property
    def place_navigation_pose(self) -> Pose2Dimensional:
        """
        Where the robot stands to put the object down at :attr:`place_pose`.
        """
        return Pose2Dimensional.from_xy_yaw(
            x=-0.12, y=4, yaw=np.pi / 2, reference_frame=self.world.root
        )

    @cached_property
    def main_entrance(self):
        room = variable(RoomWithWallsAndDoors, self.world.semantic_annotations)
        gym = an(entity(room).where(contains(room.room_type, "gym"))).first()
        main_entrance: DoorWithType = an(
            entity(v := variable_from(gym.doors)).where(
                contains(v.type_description, "main")
            )
        ).first()
        return main_entrance

    @property
    def plan(self) -> StatechartNode:
        """
        Opens the main entrance, drives to the bottle, picks it up and places it in the
        bin.
        """
        arm = self.arm
        open_door = Sage10kOpenDoor(door=self.main_entrance)

        [body] = self.world.get_bodies_by_global_position(
            world_P_body=self.world_P_object_of_interest, maximum_distance=0.1
        )
        object_of_interest = an(
            entity(
                semantic_annotation := variable(
                    IsGraspable, domain=self.world.semantic_annotations
                )
            ).where(semantic_annotation.root == body)
        ).first()

        plan = Sequence(
            nodes=[
                open_door,
                ParkArmsAction(arms=self.robot.all_arms),
                NavigateAction(
                    planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                        x=2.81, y=-3.76, reference_frame=self.world.root
                    )
                ),
                NavigateAction(
                    planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                        x=-0.75, y=-3.33, reference_frame=self.world.root
                    )
                ),
                NavigateAction(
                    planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                        x=0, y=0.8, reference_frame=self.world.root
                    )
                ),
                MoveAndPickUpAction.from_standing_position(
                    grasp=object_of_interest.grasp_candidates()[0],
                    standing_position=self.pickup_navigation_pose,
                    arm=arm,
                ),
                ParkArmsAction(arms=self.robot.all_arms),
                MoveAndPlaceAction.from_standing_position(
                    graspable=object_of_interest,
                    standing_position=self.place_navigation_pose,
                    arm=arm,
                    goal_pose=self.place_pose,
                ),
            ]
        )
        return plan


@dataclass(kw_only=True)
class Sage10kTVStudioDemo(Sage10kAbstractDemoHSRB):
    """
    Get the book from the table and present it to the audience.
    """

    scene_url: ClassVar[str] = Sage10kActionableScenes.TV_STUDIO

    @property
    def robot_starting_pose(self) -> Pose3Dimensional:
        """
        The pose the robot starts the demo from.
        """
        return Pose3Dimensional.from_xyz_rpy(
            x=12.5, y=3, z=0, reference_frame=self.world.root
        )

    @property
    def book_to_pick(self) -> NaturalLanguageWithTypeDescription:
        """
        :return: The book on the coffee table with the smallest y coordinate in the table's
            frame.
        """

        @symbolic_function
        def closes_to_border(target) -> float:
            """
            :return: The y coordinate of ``target``'s global pose in the coffee table's frame.
            """
            return self.world.transform(
                spatial_object=target.global_pose, target_frame=couch_table.root
            ).y

        v = variable(
            NaturalLanguageWithTypeDescription,
            self.world.semantic_annotations,
        )
        couch_table = an(
            entity(v).where(contains(v.description, "coffee table"))
        ).first()

        v = variable(
            NaturalLanguageWithTypeDescription,
            self.world.semantic_annotations,
        )
        target = an(
            entity(v)
            .where(
                contains(v.type_description, "book"),
                SupportedBy(supported=v.root, supporting=couch_table.root),
            )
            .ordered_by(
                variable=v,
                key=lambda x: closes_to_border(
                    x.root,
                ),
                descending=False,
            )
        )
        return target.first()

    @property
    def plan(self) -> StatechartNode:
        """
        Opens the main entrance, picks up the book and brings it back to
        :attr:`robot_starting_pose` to present it.
        """
        open_door = Sage10kOpenDoor(door=self.main_entrance)
        mpa = MoveAndPickUpAction.from_standing_position(
            standing_position=Pose2Dimensional.from_xy_yaw(
                x=6.83, y=5.38, yaw=1.78, reference_frame=self.world.root
            ),
            grasp=self.book_to_pick.grasp_candidates()[0],
            arm=self.arm,
        )
        present_book = NavigateAction(
            planar_goal_pose=Pose2Dimensional.from_pose(pose=self.robot_starting_pose)
        )

        return Sequence(nodes=[open_door, mpa, present_book])


@dataclass(kw_only=True)
class Sage10kCraftsmanLobbyDemo(Sage10kAbstractDemoHSRB):
    """
    Put something to read next to the clean couch.
    """

    scene_url: ClassVar[str] = Sage10kActionableScenes.CRAFTSMAN_LOBBY

    @property
    def robot_starting_pose(self) -> Pose3Dimensional:
        """
        The pose the robot starts the demo from.
        """
        return Pose3Dimensional.from_xyz_rpy(
            x=14, y=6, z=0, reference_frame=self.world.root
        )

    @property
    def pickup_navigation_pose(self) -> Pose2Dimensional:
        """
        Where the robot stands to pick up the object of interest.
        """
        return Pose2Dimensional.from_xy_yaw(
            x=6.83, y=5.38, yaw=1.78, reference_frame=self.world.root
        )

    @property
    def book_to_pick(self) -> NaturalLanguageWithTypeDescription:
        """
        :return: The book on the coffee table with the smallest y coordinate in the table's
            frame.
        """

        @symbolic_function
        def closes_to_border(target) -> float:
            """
            :return: The y coordinate of ``target``'s global pose in the coffee table's frame.
            """
            return self.world.transform(
                spatial_object=target.global_pose, target_frame=couch_table.root
            ).y

        v = variable(
            NaturalLanguageWithTypeDescription,
            self.world.semantic_annotations,
        )
        couch_table = an(
            entity(v).where(contains(v.description, "coffee table"))
        ).first()

        v = variable(
            NaturalLanguageWithTypeDescription,
            self.world.semantic_annotations,
        )
        target = an(
            entity(v)
            .where(
                contains(v.type_description, "book"),
                SupportedBy(supported=v.root, supporting=couch_table.root),
            )
            .ordered_by(
                variable=v,
                key=lambda x: closes_to_border(
                    x.root,
                ),
                descending=False,
            )
        )
        return target.first()

    @property
    def plan(self) -> StatechartNode:
        """
        Opens the main entrance, picks the book up and places it next to the couch.
        """
        target_pose = Pose3Dimensional.from_xyz_rpy(
            x=5.48, y=7.46, z=0.8, yaw=-np.pi / 2, reference_frame=self.world.root
        )
        open_door = Sage10kOpenDoor(door=self.main_entrance)
        mpu = MoveAndPickUpAction.from_standing_position(
            standing_position=self.pickup_navigation_pose,
            grasp=self.book_to_pick.grasp_candidates()[0],
            arm=self.arm,
        )
        mpp = MoveAndPlaceAction.from_standing_position(
            graspable=self.book_to_pick,
            standing_position=Pose2Dimensional.from_xy_yaw(
                x=5.48, y=6.96, reference_frame=self.world.root
            ),
            goal_pose=target_pose,
            arm=self.arm,
        )

        return Sequence(nodes=[open_door, mpu, mpp])


@dataclass(kw_only=True)
class Sage10kTropicalWarehouse(Sage10kAbstractDemoHSRB):
    """
    Fetch me a cup from the warehouse.
    """

    scene_url: ClassVar[str] = Sage10kActionableScenes.TROPICAL_WAREHOUSE

    @property
    def robot_starting_pose(self) -> Pose3Dimensional:
        """
        The pose the robot starts the demo from.
        """
        return Pose3Dimensional.from_xyz_rpy(
            x=14, y=4.5, z=0, reference_frame=self.world.root
        )

    @property
    def pickup_navigation_pose(self) -> Pose2Dimensional:
        """
        Where the robot stands to pick up the object of interest.
        """
        return Pose2Dimensional.from_xy_yaw(
            x=2.45265, y=7.28, yaw=2.16, reference_frame=self.world.root
        )

    @property
    def target_to_pick(self) -> NaturalLanguageWithTypeDescription:

        @symbolic_function
        def planar_distance(
            point1: Point3Dimensional, point2: Point3Dimensional
        ) -> Scalar:
            """
            :return: The straight-line distance between the two points.
            """
            return point1.euclidean_distance(other=point2)

        point_guess = Pose3Dimensional.from_xyz_rpy(
            x=2.19, y=7.64, z=0.35, reference_frame=self.world.root
        ).position
        target_v = variable(
            NaturalLanguageWithTypeDescription,
            self.world.semantic_annotations,
        )
        target = (
            an(entity(target_v).where(target_v.type_description == "cup"))
            .ordered_by(
                variable=target_v,
                key=lambda x: planar_distance(x.root.global_pose.position, point_guess),
                descending=False,
            )
            .first()
        )
        return target

    @property
    def plan(self) -> StatechartNode:
        """
        Opens the main entrance, picks up the cup between two drives to the same place
        with the arm parked, and brings it back to :attr:`robot_starting_pose`.
        """
        navigate1 = NavigateAction(
            planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                x=2.86, y=5.89, reference_frame=self.world.root
            )
        )
        navigate2 = NavigateAction(
            planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                x=2.86, y=5.89, reference_frame=self.world.root
            )
        )
        mpu = MoveAndPickUpAction.from_standing_position(
            standing_position=self.pickup_navigation_pose,
            grasp=self.target_to_pick.grasp_candidates()[0],
            arm=self.arm,
        )

        open_door = Sage10kOpenDoor(door=self.main_entrance)
        park_arms = ParkArmsAction(arms=[self.arm])
        present = NavigateAction(
            planar_goal_pose=Pose2Dimensional.from_pose(pose=self.robot_starting_pose)
        )

        return Sequence(
            nodes=[open_door, park_arms, navigate1, mpu, park_arms, navigate2, present]
        )


@dataclass(kw_only=True)
class Sage10kVaporwave(Sage10kAbstractDemoHSRB):
    """
    Fetch me a cup from the warehouse.
    """

    scene_url: ClassVar[str] = Sage10kActionableScenes.VAPORWAVE

    @property
    def robot_starting_pose(self) -> Pose3Dimensional:
        """
        The pose the robot starts the demo from.
        """
        return Pose3Dimensional.from_xyz_rpy(
            x=4.4, y=10, z=0, reference_frame=self.world.root
        )

    @property
    def pickup_navigation_pose(self) -> Pose2Dimensional:
        """
        Where the robot stands to pick up the object of interest.
        """
        return Pose2Dimensional.from_xy_yaw(
            x=0.93235, y=4.74108, yaw=2.90782, reference_frame=self.world.root
        )

    @property
    def target_to_pick(self) -> NaturalLanguageWithTypeDescription:

        @symbolic_function
        def planar_distance(
            point1: Point3Dimensional, point2: Point3Dimensional
        ) -> Scalar:
            """
            :return: The straight-line distance between the two points.
            """
            return point1.euclidean_distance(other=point2)

        point_guess = Pose3Dimensional.from_xyz_rpy(
            x=0.468, y=4.87, z=0.528, reference_frame=self.world.root
        ).position
        target_v = variable(
            NaturalLanguageWithTypeDescription,
            self.world.semantic_annotations,
        )
        target = (
            an(entity(target_v))
            .ordered_by(
                variable=target_v,
                key=lambda x: planar_distance(x.root.global_pose.position, point_guess),
                descending=False,
            )
            .first()
        )
        return target

    @property
    def plan(self) -> StatechartNode:
        """
        Opens the main entrance, picks the target up and places it.
        """
        mpu = MoveAndPickUpAction.from_standing_position(
            standing_position=self.pickup_navigation_pose,
            grasp=self.target_to_pick.grasp_candidates()[0],
            arm=self.arm,
        )

        open_door = Sage10kOpenDoor(door=self.main_entrance)
        park_arms = ParkArmsAction(arms=[self.arm])
        place_target_pose = Pose3Dimensional.from_xyz_rpy(
            x=0.605, y=1.615, z=0.66, reference_frame=self.world.root
        )
        mpp = MoveAndPlaceAction.from_standing_position(
            graspable=self.target_to_pick,
            standing_position=Pose2Dimensional.from_xy_yaw(
                x=0.605, y=2.115, yaw=-1.5708, reference_frame=self.world.root
            ),
            goal_pose=place_target_pose,
            arm=self.arm,
        )

        return Sequence(
            nodes=[open_door, park_arms, mpu, ParkArmsAction(arms=[self.arm]), mpp]
        )


@dataclass(kw_only=True)
class Sage10kEclecticResidence(Sage10kAbstractDemoHSRB):
    """
    Fetch me a cup from the warehouse.
    """

    scene_url: ClassVar[str] = Sage10kActionableScenes.ECLECTIC_RESIDENCE

    @property
    def robot_starting_pose(self) -> Pose3Dimensional:
        """
        The pose the robot starts the demo from.
        """
        return Pose3Dimensional.from_xyz_rpy(
            x=1.5, y=8, z=0, yaw=np.pi / 2, reference_frame=self.world.root
        )

    @property
    def pickup_navigation_pose(self) -> Pose2Dimensional:
        """
        Where the robot stands to pick up the object of interest.
        """
        return Pose2Dimensional.from_xy_yaw(
            x=2.7337, y=4.60152, yaw=-1.79685, reference_frame=self.world.root
        )

    @property
    def target_to_pick(self) -> NaturalLanguageWithTypeDescription:

        @symbolic_function
        def planar_distance(
            point1: Point3Dimensional, point2: Point3Dimensional
        ) -> Scalar:
            """
            :return: The straight-line distance between the two points.
            """
            return point1.euclidean_distance(other=point2)

        point_guess = Pose3Dimensional.from_xyz_rpy(
            x=2.66, y=4.35, z=0.442, reference_frame=self.world.root
        ).position
        target_v = variable(
            NaturalLanguageWithTypeDescription,
            self.world.semantic_annotations,
        )
        target = (
            an(entity(target_v))
            .ordered_by(
                variable=target_v,
                key=lambda x: planar_distance(x.root.global_pose.position, point_guess),
                descending=False,
            )
            .first()
        )
        return target

    @property
    def plan(self) -> StatechartNode:
        """
        Opens the main entrance, picks up the cup between two drives to the same place
        with the arm parked, and brings it back to :attr:`robot_starting_pose`.
        """
        navigate1 = NavigateAction(
            planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                x=1.27, y=4.45, reference_frame=self.world.root
            )
        )
        navigate2 = NavigateAction(
            planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                x=1.27, y=4.45, reference_frame=self.world.root
            )
        )
        mpu = MoveAndPickUpAction.from_standing_position(
            standing_position=self.pickup_navigation_pose,
            grasp=self.target_to_pick.grasp_candidates()[0],
            arm=self.arm,
        )

        open_door = Sage10kOpenDoor(door=self.main_entrance)
        park_arms = ParkArmsAction(arms=[self.arm])
        present = NavigateAction(
            planar_goal_pose=Pose2Dimensional.from_pose(pose=self.robot_starting_pose)
        )

        return Sequence(
            nodes=[
                open_door,
                navigate1,
                park_arms,
                mpu,
                ParkArmsAction(arms=[self.arm]),
                navigate2,
                present,
            ]
        )


@dataclass(kw_only=True)
class Sage10kSouthwesternStoreDemo(Sage10kAbstractDemoHSRB):
    """
    Moves an object from one place to another in the southwestern store scene.
    """

    scene_url = Sage10kActionableScenes.SOUTHWESTERN_STORE

    @property
    def plan(self) -> StatechartNode:
        """
        Opens the main entrance, moves the object of interest and drives on.
        """
        arm = self.arm
        open_door = Sage10kOpenDoor(door=self.main_entrance)

        plan = Sequence(
            nodes=[
                open_door,
                ParkArmsAction(arms=self.robot.all_arms),
                NavigateAction(
                    planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                        x=0.81, y=4.81, reference_frame=self.world.root
                    )
                ),
                MoveAndPickUpAction.from_standing_position(
                    grasp=self.object_of_interest.grasp_candidates()[0],
                    standing_position=self.pickup_navigation_pose,
                    arm=arm,
                ),
                ParkArmsAction(arms=self.robot.all_arms),
                NavigateAction(
                    planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                        x=0.81, y=4.81, reference_frame=self.world.root
                    )
                ),
                MoveAndPlaceAction.from_standing_position(
                    graspable=self.object_of_interest,
                    standing_position=self.place_navigation_pose,
                    arm=arm,
                    goal_pose=self.place_pose,
                ),
                ParkArmsAction(arms=self.robot.all_arms),
                NavigateAction(
                    planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                        x=0.48, y=4.81, reference_frame=self.world.root
                    )
                ),
            ]
        )
        return plan

    @property
    def object_of_interest(self) -> NaturalLanguageWithTypeDescription:
        @symbolic_function
        def planar_distance(
            point1: Point3Dimensional, point2: Point3Dimensional
        ) -> Scalar:
            """
            :return: The straight-line distance between the two points.
            """
            return point1.euclidean_distance(other=point2)

        near_pose = Pose3Dimensional.from_xyz_rpy(
            x=1.7, y=0.49, z=1.17, reference_frame=self.world.root
        )
        v_final = variable(
            NaturalLanguageWithTypeDescription,
            self.world.semantic_annotations,
        )
        bottle = (
            an(entity(v_final)).where(
                contains(v_final.type_description, "toyshelf"),
                planar_distance(v_final.root.global_pose.position, near_pose.position)
                < 0.9,
            )
        ).first()

        return bottle

    @property
    def robot_starting_pose(self):
        """
        The pose the robot starts the demo from.
        """
        return Pose3Dimensional.from_xyz_rpy(x=3.8, y=6.5)

    @property
    def pickup_navigation_pose(self) -> Pose2Dimensional:
        """
        Where the robot stands to pick up the object of interest.
        """
        return Pose2Dimensional.from_xy_yaw(
            x=0.63, y=0.7, yaw=np.pi / 2, reference_frame=self.world.root
        )

    @property
    def place_pose(self) -> Pose3Dimensional:
        """
        The pose at which the demo places the object.
        """
        return Pose3Dimensional.from_xyz_rpy(
            x=4.41, y=4.46, z=0.368, reference_frame=self.world.root
        )

    @property
    def place_navigation_pose(self) -> Pose2Dimensional:
        """
        Where the robot stands to put the object down at :attr:`place_pose`.
        """
        return Pose2Dimensional.from_xy_yaw(
            x=3.99, y=4.66, reference_frame=self.world.root
        )

    @cached_property
    def main_entrance(self):
        room = variable(RoomWithWallsAndDoors, self.world.semantic_annotations)
        store = an(entity(room).where(contains(room.room_type, "toy store"))).first()
        main_entrance: DoorWithType = an(
            entity(v := variable_from(store.doors)).where(
                contains(v.type_description, "main")
            )
        ).first()
        return main_entrance

    def preprocess_world(self) -> None:
        """
        Also remove the benches, see :meth:`Sage10kAbstractDemoHSRB.preprocess_world`.
        """
        super().preprocess_world()
        v = variable(
            NaturalLanguageWithTypeDescription,
            self.world.semantic_annotations,
        )
        obstacles_of_main_entrance = an(
            entity(v).where(
                compute_euclidean_planar_distance(
                    v.root, self.main_entrance.root, Vector3Dimensional.Z()
                )
                < 0.9
            )
        )
        benches = an(entity(v).where(contains(v.type_description, "bench")))
        self.remove_rooted_annotations(
            semantic_annotations=obstacles_of_main_entrance.evaluate()
        )
        self.remove_rooted_annotations(semantic_annotations=benches.evaluate())


@dataclass(kw_only=True)
class Sage10kBrutalistStoreDemo(Sage10kAbstractDemoHSRB):
    """
    Moves an object from one place to another in the brutalist store scene.
    """

    scene_url = Sage10kActionableScenes.BRUTALIST_STORE

    @property
    def plan(self) -> StatechartNode:
        """
        Opens the main entrance, moves the object of interest and drives on.
        """
        arm = self.arm
        open_door = Sage10kOpenDoor(door=self.main_entrance)

        plan = Sequence(
            nodes=[
                open_door,
                ParkArmsAction(arms=self.robot.all_arms),
                NavigateAction(
                    planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                        x=12, y=8.13, reference_frame=self.world.root
                    )
                ),
                MoveAndPickUpAction.from_standing_position(
                    grasp=self.object_of_interest.grasp_candidates()[0],
                    standing_position=self.pickup_navigation_pose,
                    arm=arm,
                ),
                ParkArmsAction(arms=self.robot.all_arms),
                MoveAndPlaceAction.from_standing_position(
                    graspable=self.object_of_interest,
                    standing_position=self.place_navigation_pose,
                    arm=arm,
                    goal_pose=self.place_pose,
                ),
                NavigateAction(
                    planar_goal_pose=Pose2Dimensional.from_xy_yaw(
                        x=12, y=8.13, reference_frame=self.world.root
                    )
                ),
            ]
        )
        return plan

    @property
    def object_of_interest(self) -> NaturalLanguageWithTypeDescription:
        @symbolic_function
        def planar_distance(
            point1: Point3Dimensional, point2: Point3Dimensional
        ) -> Scalar:
            """
            :return: The straight-line distance between the two points.
            """
            return point1.euclidean_distance(other=point2)

        near_pose = Pose3Dimensional.from_xyz_rpy(
            x=8.28, y=0.35, z=0.69, reference_frame=self.world.root
        )
        v_final = variable(
            NaturalLanguageWithTypeDescription,
            self.world.semantic_annotations,
        )
        bottle = (
            an(entity(v_final)).where(
                contains(v_final.type_description, "bottle"),
                planar_distance(v_final.root.global_pose.position, near_pose.position)
                < 0.9,
            )
        ).first()

        return bottle

    @property
    def robot_starting_pose(self):
        """
        The pose the robot starts the demo from.
        """
        return Pose3Dimensional.from_xyz_rpy(x=18.5, y=8)

    @property
    def pickup_navigation_pose(self) -> Pose2Dimensional:
        """
        Where the robot stands to pick up the object of interest.
        """
        return Pose2Dimensional.from_xy_yaw(
            x=8.31, y=0.82, yaw=np.pi, reference_frame=self.world.root
        )

    @property
    def place_pose(self) -> Pose3Dimensional:
        """
        The pose at which the demo places the object.
        """
        return Pose3Dimensional.from_xyz_rpy(
            x=0.32, y=5.81, z=0.588, yaw=np.pi / 2, reference_frame=self.world.root
        )

    @property
    def place_navigation_pose(self) -> Pose2Dimensional:
        """
        Where the robot stands to put the object down at :attr:`place_pose`.
        """
        return Pose2Dimensional.from_xy_yaw(
            x=0.66, y=5.81, yaw=np.pi / 2, reference_frame=self.world.root
        )

    @cached_property
    def main_entrance(self):
        room = variable(RoomWithWallsAndDoors, self.world.semantic_annotations)
        store = an(
            entity(room).where(contains(room.room_type, "grocery_store"))
        ).first()
        main_entrance: DoorWithType = an(
            entity(v := variable_from(store.doors)).where(
                contains(v.type_description, "main")
            )
        ).first()
        return main_entrance


@dataclass(kw_only=True)
class Sage10kAmericanBuffetDemo(Sage10kAbstractDemoHSRB):
    """
    Moves an object from one place to another in the American buffet restaurant scene.
    """

    scene_url = Sage10kActionableScenes.AMERICAN_BUFFET_RESTAURANT

    @property
    def plan(self) -> StatechartNode:
        """
        Opens the main entrance and moves the object of interest.
        """
        arm = self.arm
        open_door = Sage10kOpenDoor(door=self.main_entrance)
        navigate = Pose2Dimensional.from_xy_yaw(
            x=5.14, y=2.85, reference_frame=self.world.root
        )

        plan = Sequence(
            nodes=[
                open_door,
                ParkArmsAction(arms=self.robot.all_arms),
                MoveAndPickUpAction.from_standing_position(
                    grasp=self.object_of_interest.grasp_candidates()[0],
                    standing_position=self.pickup_navigation_pose,
                    arm=arm,
                ),
                ParkArmsAction(arms=self.robot.all_arms),
                NavigateAction(planar_goal_pose=navigate),
                MoveAndPlaceAction.from_standing_position(
                    graspable=self.object_of_interest,
                    standing_position=self.place_navigation_pose,
                    arm=arm,
                    goal_pose=self.place_pose,
                ),
            ]
        )
        return plan

    @property
    def robot_starting_pose(self):
        """
        The pose the robot starts the demo from.
        """
        return Pose3Dimensional.from_xyz_rpy(
            x=5.45, y=13.00, reference_frame=self.world.root
        )

    @property
    def object_of_interest(self) -> NaturalLanguageWithTypeDescription:
        @symbolic_function
        def planar_distance(
            point1: Point3Dimensional, point2: Point3Dimensional
        ) -> Scalar:
            """
            :return: The straight-line distance between the two points.
            """
            return point1.euclidean_distance(other=point2)

        pose = Pose3Dimensional.from_xyz_rpy(
            x=4.06, y=8.64, reference_frame=self.world.root
        )
        v_table = variable(
            NaturalLanguageWithTypeDescription,
            self.world.semantic_annotations,
        )
        v_cup = variable(
            NaturalLanguageWithTypeDescription,
            self.world.semantic_annotations,
        )
        table = an(entity(v_table)).where(
            v_table.type_description == "table",
            planar_distance(v_table.root.global_pose.position, pose.position) < 0.9,
        )

        cup = (
            an(entity(v_cup)).where(
                contains(v_cup.type_description, "cup"),
                SupportedBy(
                    supported=v_cup.root,
                    supporting=table.root,
                    maximum_intersection_height=0.05,
                ),
            )
        ).first()
        return cup

    @property
    def pickup_navigation_pose(self) -> Pose2Dimensional:
        """
        Where the robot stands to pick up the object of interest.
        """
        return Pose2Dimensional.from_xy_yaw(
            x=4.66, y=8.62, yaw=0, reference_frame=self.world.root
        )

    @property
    def place_pose(self) -> Pose3Dimensional:
        """
        The pose at which the demo places the object.
        """
        return Pose3Dimensional.from_xyz_rpy(
            x=7.61, y=0.997, z=0.6, yaw=np.pi / 2, reference_frame=self.world.root
        )

    @property
    def place_navigation_pose(self) -> Pose2Dimensional:
        """
        Where the robot stands to put the object down at :attr:`place_pose`.
        """
        return Pose2Dimensional.from_xy_yaw(
            x=7.23, y=1.16, yaw=np.pi / 2, reference_frame=self.world.root
        )

    @cached_property
    def main_entrance(self):
        room = variable(RoomWithWallsAndDoors, self.world.semantic_annotations)
        gym = an(
            entity(room).where(contains(room.room_type, "buffet restaurant"))
        ).first()
        main_entrance: DoorWithType = an(
            entity(v := variable_from(gym.doors)).where(
                contains(v.type_description, "main")
            )
        ).first()
        return main_entrance
