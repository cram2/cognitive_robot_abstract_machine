"""
A player of episodes recorded as JSON files.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
from dataclasses import dataclass, field

import numpy as np
import trimesh
from trimesh import Geometry


from segmind.players.data_player import FilePlayer, FrameData
from krrood_spatial_math.spatial_types import RotationMatrix
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

logger = logging.getLogger(__name__)


@dataclass(eq=False, kw_only=True)
class JSONPlayer(FilePlayer):
    """
    Plays the episode from a JSON file.
    """

    scene_id: int = 1
    """
    ID of the scene to play.
    """

    mesh_scale: float = 0.001
    """
    Sets the scale of the meshes.
    """

    obj_id_to_name: dict[int, str] | None = None
    """
    Mapping from object ID to object name.

    It also selects what is replayed: objects whose ID is not in this mapping are ignored, since the file may contain objects that have no body
    in the world.
    """

    data_object_names: set[str] = field(default=None, init=False)
    """
    The names of the objects in the file.
    """

    object_meshes: dict[Body, Geometry] = field(default_factory=dict, init=False)
    """
    Meshes of the objects in the file.
    """

    correction_quaternions: dict[Body, np.ndarray] = field(
        default_factory=dict, init=False
    )
    """
    Correction quaternions for the objects in the file.
    """

    base_origin_of_objects: dict[Body, np.ndarray] = field(
        default_factory=dict, init=False
    )
    """
    Sets the origin of the objects to the base of the robot.
    """

    average_rotation_correction_matrix: np.ndarray | None = field(
        default=None, init=False
    )
    """
    Correction matrix for the average rotation of the objects.
    """

    def get_frame_data_generator(self):
        """
        Generates the frame data from the json file.
        """
        with open(self.file_path, "r") as f:
            self.data_frames = json.load(f)[str(self.scene_id)]
        self.data_frames = {
            int(frame_id): objects_data
            for frame_id, objects_data in self.data_frames.items()
        }
        self.data_frames = dict(sorted(self.data_frames.items(), key=lambda x: x[0]))
        for i, (frame_id, objects_data) in enumerate(self.data_frames.items()):
            yield FrameData(
                time=i * self.time_between_frames.total_seconds(),
                objects_data=objects_data,
                frame_idx=i,
            )

    def _pause(self): ...

    def _resume(self): ...

    def get_objects_poses(
        self, *, frame_data: FrameData
    ) -> dict[Body, Pose3Dimensional]:
        """
        Extracts the poses of the objects from the frame data.

        :param frame_data: The frame data.
        :return: A dictionary mapping bodies to poses.
        """
        objects_data = frame_data.objects_data
        obj_id_to_name = self.obj_id_to_name or {}
        objects_poses: dict[Body, Pose3Dimensional] = {}
        for obj_name, obj_data in objects_data.items():
            body_name = obj_id_to_name.get(int(obj_name))
            if body_name is None:
                logger.debug(
                    f"Skipping object {obj_name}, it has no entry in obj_id_to_name."
                )
                continue
            for detection in obj_data:
                position = detection["t"]
                rotation_matrix = RotationMatrix(
                    data=np.array(detection["R"]).reshape(3, 3)
                )
                orientation = rotation_matrix.quaternion.to_np()
                obj_pose = Pose3Dimensional.from_xyz_quaternion(
                    pos_x=position[0],
                    pos_y=position[1],
                    pos_z=position[2],
                    quat_x=orientation[0],
                    quat_y=orientation[1],
                    quat_z=orientation[2],
                    quat_w=orientation[3],
                    reference_frame=self.world.root,
                )
                obj_pose.timestamp = detection["time"]
                body = self.world.get_body_by_name(name=body_name)
                objects_poses[body] = obj_pose

        return objects_poses

    def get_joint_states(self, *, frame_data: FrameData) -> dict[str, float]:
        """
        Read no joint states yet: the method returns nothing.

        :param frame_data: The frame to read from.
        """

    def transform_to_stl(self, *, path: str) -> None:
        """
        Transform ply files to stl files.

        :param path: Path to ply files
        """
        for filename in os.listdir(path):
            if filename.lower().endswith(".ply"):
                ply_path = os.path.join(path, filename)
                stl_path = os.path.join(path, os.path.splitext(filename)[0] + ".stl")
                mesh = trimesh.load(ply_path)
                mesh.export(stl_path)
