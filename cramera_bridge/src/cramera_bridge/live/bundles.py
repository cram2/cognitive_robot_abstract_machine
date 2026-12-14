"""
Writing the live world into scene bundles: the ``__live__`` bundle of the current model,
and the ``__recording__`` bundle of a recorded run.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

from typing_extensions import TYPE_CHECKING, Dict, List, Optional, Sequence

from cramera_bridge.documents import DocumentFile
from cramera_bridge.exceptions import EmptyRecording
from cramera_bridge.export.assets import FileWork
from cramera_bridge.export.world_models import ObjectFiles, WorldModels
from cramera_bridge.geometry import NumericPose
from cramera_bridge.live.perception_images import bundle_file
from cramera_bridge.live.recorded_collision_checks import RecordedCollisionCheckSets
from cramera_bridge.live.recorded_statecharts import RecordedStatecharts
from cramera_bridge.live.recording import FrameRange, FrameTiming, RecordedFrame
from cramera_bridge.live.segments import RecordedRun
from cramera_bridge.live.world_model import ObjectKey, WorldModelView
from cramera_bridge.robots import RobotRoster
from cramera_protocol.bundle.files import BundleFile
from cramera_protocol.bundle.index import ReservedSceneName
from cramera_protocol.bundle.scene import (
    DetectedEvent,
    ObjectDescription,
    PlanConstraint,
    PlanNode,
    SceneDescription,
)
from cramera_protocol.bundle.trajectory import Trajectory
from cramera_protocol.exceptions import ProtocolError
from cramera_protocol.live_messages import LivePlan
from cramera_protocol.query_steps import QuerySteps
from cramera_protocol.version import CURRENT_VERSION
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world_description.geometry import Mesh
from semantic_digital_twin.world_description.world_entity import Body

if TYPE_CHECKING:
    from cramera_bridge.live.plan import PerformedPlan

logger = logging.getLogger(__name__)

SIGNATURE_LENGTH = 16
"""
How many hexadecimal digits of the model digest a signature keeps.
"""

FALLBACK_FRAMES_PER_SECOND = 30.0
"""
The frame rate written for a recording too short to measure one, the rate the viewer
plays a trajectory at by default.
"""

STAGING_PREFIX = "."
"""
Starts the name of a bundle directory being written, which the viewer skips.
"""

STAGING_SUFFIX = ".writing"
"""
Ends the name of a bundle directory being written.
"""

REPLACED_SUFFIX = ".replaced"
"""
The suffix of an old bundle version moved aside while the new one takes its place.
"""

LIVE_MESH_DIRECTORY = "live"
"""
The directory below ``meshes`` holding the live bundle's meshes.
"""

RECORDING_MESH_DIRECTORY = "recording"
"""
The directory below ``meshes`` holding a recording's meshes.
"""

# %% model identity


@dataclass(frozen=True)
class WorldSignature:
    """
    The identity of what a live bundle shows: every body outside the free objects with
    its parent, its connection type and how it is drawn, every free object with how it
    is drawn, and the selected robot.

    Poses do not count, nor what holds a free object.
    """

    model: WorldModelView
    """
    The world's current model.
    """

    selected_robot: Optional[AbstractRobot]
    """
    The selected robot.
    """

    def digest(self) -> str:
        """
        :return: The signature.
        """
        objects = {body.id for body in self.model.objects}
        entries = sorted(
            f"{body.id}<-{self.parent_of(body)}{self.drawing_of(body)}"
            for body in self.model.world.bodies
            if body.id not in objects
        ) + sorted(f"{body.id}{self.drawing_of(body)}" for body in self.model.objects)
        robot = (
            ""
            if self.selected_robot is None
            else RobotRoster.identifier(self.selected_robot)
        )
        text = "|".join(entries) + f"|robot:{robot}"
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:SIGNATURE_LENGTH]

    @staticmethod
    def drawing_of(body: Body) -> str:
        """
        :param body: A body of the world.
        :return: How it is drawn: the kind of each visual shape with its size, or the
            file and scale of a mesh, whose size would need the file read.
        """
        return "".join(
            (
                f"[{type(shape).__name__} {shape.filename} {shape.scale}]"
                if isinstance(shape, Mesh)
                else f"[{type(shape).__name__} {shape.local_frame_bounding_box.dimensions}]"
            )
            for shape in body.visual.shapes
        )

    @staticmethod
    def parent_of(body: Body) -> str:
        """
        :param body: A body of the world.
        :return: Its parent's identity and connection type, or ``root``.
        """
        connection = body.parent_connection
        if connection is None:
            return "root"
        return f"{connection.parent.id}:{type(connection).__name__}"


# %% bundle directories


@dataclass(frozen=True)
class BundleDirectory:
    """
    A bundle directory that is written beside its old version and swapped in when
    complete, so a reader never sees a half-written bundle.
    """

    path: Path
    """
    The bundle directory.
    """

    def staging_path(self) -> Path:
        """
        :return: Where the new version is written, which :meth:`staging` empties.
        """
        return self.path.parent / f"{STAGING_PREFIX}{self.path.name}{STAGING_SUFFIX}"

    def staging(self) -> Path:
        """
        :return: An empty directory to write the new version into.
        """
        staging = self.staging_path()
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        return staging

    def signature(self) -> Optional[str]:
        """
        :return: The signature of the model the written version shows, or None
            without one: also when its ``scene.json`` cannot be read, such as one
            written by another version of cramera, so that it is written again rather
            than stopping every write.
        """
        try:
            existing = DocumentFile(self.path / BundleFile.SCENE).read_if_present(
                SceneDescription
            )
        except (ProtocolError, ValueError) as problem:
            logger.warning(
                "%s cannot be read and is written again: %s",
                self.path / BundleFile.SCENE,
                problem,
            )
            return None
        return None if existing is None else existing.bundle_signature

    def publish(self, staging: Path) -> None:
        """
        Move the old version aside, the new one into place, and only then delete the old
        one, so the directory never holds a partly deleted bundle.

        :param staging: The complete new version.
        """
        replaced = self.path.parent / (
            f"{STAGING_PREFIX}{self.path.name}{REPLACED_SUFFIX}"
        )
        if replaced.exists():
            shutil.rmtree(replaced)
        if self.path.exists():
            self.path.rename(replaced)
        staging.rename(self.path)
        if replaced.exists():
            shutil.rmtree(replaced)


@dataclass(frozen=True)
class PlanNodeFrames:
    """
    The frames each node of a plan ran in, read from the recorded frames: a node runs in
    every frame in which it, or one of its descendants, is the deepest running action.
    """

    plan: LivePlan
    """
    The plan.
    """

    frames: List[RecordedFrame]
    """
    The recorded frames.
    """

    def ranges(self) -> Dict[str, FrameRange]:
        """
        :return: The first and the last frame of every node that ran, by its identity.
        """
        parents = {node.identifier: node.parent for node in self.plan.nodes}
        first: Dict[str, int] = {}
        last: Dict[str, int] = {}
        for index, frame in enumerate(self.frames):
            identifier = frame.action_node
            while identifier in parents:
                first.setdefault(identifier, index)
                last[identifier] = index
                identifier = parents[identifier]
        return {
            identifier: FrameRange(first[identifier], last[identifier])
            for identifier in first
        }


@dataclass(frozen=True)
class PlanTrees:
    """
    Turns the flat live plan into the nested plan trees a bundle stores.
    """

    plan: LivePlan
    """
    The plan.
    """

    robot: Optional[str]
    """
    The display name of the robot that performed the plan, named on its roots.
    """

    frames: Dict[str, FrameRange] = field(default_factory=dict)
    """
    The frames each node ran in, by its identity; a node without an entry never ran.
    """

    def roots(self) -> List[PlanNode]:
        """
        :return: The plan's roots with their children nested.
        """
        identifiers = {node.identifier for node in self.plan.nodes}
        nodes: Dict[str, PlanNode] = {}
        for node in self.plan.nodes:
            frames = self.frames.get(node.identifier)
            nodes[node.identifier] = PlanNode(
                kind=node.kind,
                label=node.label,
                status=node.status,
                target=node.target,
                arm=node.arm,
                identifier=node.identifier,
                parent=node.parent,
                start=None if frames is None else frames.first,
                end=None if frames is None else frames.last,
                robot=None if node.parent in identifiers else self.robot,
                parameters=dict(node.parameters),
                perceived=(None if node.perceived is None else list(node.perceived)),
                reason=node.reason,
                images=(
                    None
                    if node.images is None
                    else [
                        replace(image, file=bundle_file(image.file))
                        for image in node.images
                    ]
                ),
                constraints=[
                    PlanConstraint(
                        text=constraint.text,
                        monitor=constraint.monitor,
                        observation=constraint.observation,
                    )
                    for constraint in node.constraints
                ],
            )
        roots = []
        for node in self.plan.nodes:
            if node.parent in nodes:
                nodes[node.parent].children.append(nodes[node.identifier])
            else:
                roots.append(nodes[node.identifier])
        return roots


# %% writers


@dataclass
class BundleDraft:
    """
    A bundle read from the world but not written yet: what is left to write it reads no
    world, so it is written once the world's lock is released and the world goes on
    meanwhile.
    """

    name: str
    """
    The bundle's name.
    """

    directory: BundleDirectory
    """
    The bundle directory.
    """

    signature: str
    """
    The signature of the model the bundle shows.
    """

    work: FileWork
    """
    Writes the bundle's files into the staging directory, its scene description last.
    """

    revision: int
    """
    How many drafts of the same writer came before, so a draft is not written over a
    newer one.
    """

    keeps_equal: bool
    """
    Whether a written version showing the same model is kept rather than written again.
    """


@dataclass
class LiveBundleWriter:
    """
    Writes the live world's current model into a scenes directory; one writer per
    publisher.

    A bundle is drafted from the world while the caller holds the world's lock, and
    written after the caller released it, as copying the meshes and encoding the
    surfaces can take long for a large world.
    """

    scenes_directory: Path
    """
    The local scenes directory.
    """

    lock: threading.Lock = field(default_factory=threading.Lock)
    """
    Serializes writes; never taken while a world is drafted, so a long write never holds
    up a draft.
    """

    drafts: int = field(default=0, init=False)
    """
    How many bundles were drafted.
    """

    drafts_lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    """
    Guards :attr:`drafts`.
    """

    written_revisions: Dict[Path, int] = field(default_factory=dict, init=False)
    """
    The revision of the newest draft written into each bundle directory.
    """

    def live_directory(self) -> BundleDirectory:
        """
        :return: The ``__live__`` bundle's directory.
        """
        return BundleDirectory(self.scenes_directory / ReservedSceneName.LIVE)

    def shows(self, signature: str) -> bool:
        """
        :param signature: The signature of a model.
        :return: Whether the ``__live__`` bundle shows it, once a write under way ended.
        """
        with self.lock:
            return self.live_directory().signature() == signature

    def live_draft(
        self, model: WorldModelView, selected_robot: Optional[AbstractRobot]
    ) -> BundleDraft:
        """
        Draft the ``__live__`` bundle; the caller holds the world's lock.

        :param model: The world's current model.
        :param selected_robot: The selected robot.
        :return: The draft, kept unwritten when the bundle shows the model already.
        """
        directory = self.live_directory()
        staging = directory.staging_path()
        work = FileWork(deferred=True)
        signature = WorldSignature(model, selected_robot).digest()
        models = WorldModels(model.world, staging, LIVE_MESH_DIRECTORY, work).write(
            model.objects, selected_robot
        )
        objects = self.current_objects(model, staging, work)

        def describe() -> None:
            scene = SceneDescription(
                name=ReservedSceneName.LIVE,
                format_version=CURRENT_VERSION,
                models=models.models,
                robot=models.robot,
                objects=objects,
                missing_assets=models.missing_assets,
                bundle_signature=signature,
                world_bound=True,
                classes=models.classes,
                annotations=models.annotations,
            )
            DocumentFile(staging / BundleFile.SCENE).write(scene)

        work.do(describe)
        return self.draft(ReservedSceneName.LIVE, directory, signature, work, True)

    def recording_draft(
        self,
        model: WorldModelView,
        selected_robot: Optional[AbstractRobot],
        frames: List[RecordedFrame],
        plans: List[PerformedPlan],
        query_steps: Optional[QuerySteps] = None,
        detected_events: Sequence[DetectedEvent] = (),
        frames_per_second: Optional[float] = None,
    ) -> BundleDraft:
        """
        Draft a recorded run as the ``__recording__`` bundle; the caller holds the
        world's lock.

        :param model: The world's current model.
        :param selected_robot: The selected robot.
        :param frames: The recorded frames.
        :param plans: The plans the run performed, in the order each began.
        :param query_steps: The queries the run asked, or None where it published none.
        :param detected_events: What detectors saw during the run, placed on its frames.
        :param frames_per_second: The rate the frames were taken at, or None to measure
            it from their times.
        :return: The draft.
        :raises EmptyRecording: When there are no frames.
        """
        if not frames:
            raise EmptyRecording()
        directory = BundleDirectory(self.scenes_directory / ReservedSceneName.RECORDING)
        staging = directory.staging_path()
        work = FileWork(deferred=True)
        signature = WorldSignature(model, selected_robot).digest()
        models = WorldModels(
            model.world, staging, RECORDING_MESH_DIRECTORY, work
        ).write(model.objects, selected_robot)
        objects = self.objects(model, frames, staging, work)
        detected_events = list(detected_events)
        frames_per_second = (
            frames_per_second
            or FrameTiming(frames).frames_per_second()
            or FALLBACK_FRAMES_PER_SECOND
        )

        def describe() -> None:
            statecharts = RecordedStatecharts.of_frames(
                [frame.statechart for frame in frames]
            )
            collision_checks = RecordedCollisionCheckSets.of_frames(
                [frame.collision_checks for frame in frames]
            )
            scene = SceneDescription(
                name=ReservedSceneName.RECORDING,
                format_version=CURRENT_VERSION,
                frames_per_second=frames_per_second,
                trajectory=BundleFile.TRAJECTORY,
                statecharts=None if statecharts.is_empty() else BundleFile.STATECHARTS,
                query_steps=None if query_steps is None else BundleFile.QUERY_STEPS,
                collision_checks=(
                    None if collision_checks.is_empty() else BundleFile.COLLISION_CHECKS
                ),
                models=models.models,
                robot=models.robot,
                objects=objects,
                segments=RecordedRun(frames).segments(),
                plan_trees=self.plan_trees(plans, frames),
                detected_events=detected_events,
                missing_assets=models.missing_assets,
                bundle_signature=signature,
                world_bound=True,
                classes=models.classes,
                annotations=models.annotations,
            )
            DocumentFile(staging / BundleFile.TRAJECTORY).write(
                self.trajectory(frames, frames_per_second)
            )
            self.perception_images(plans, staging)
            if not statecharts.is_empty():
                DocumentFile(staging / BundleFile.STATECHARTS).write(
                    statecharts.document()
                )
            if query_steps is not None:
                DocumentFile(staging / BundleFile.QUERY_STEPS).write(query_steps)
            if not collision_checks.is_empty():
                DocumentFile(staging / BundleFile.COLLISION_CHECKS).write(
                    collision_checks.document(), indent=None
                )
            DocumentFile(staging / BundleFile.SCENE).write(scene)

        work.do(describe)
        return self.draft(
            ReservedSceneName.RECORDING, directory, signature, work, False
        )

    def draft(
        self,
        name: str,
        directory: BundleDirectory,
        signature: str,
        work: FileWork,
        keeps_equal: bool,
    ) -> BundleDraft:
        """
        :param name: The bundle's name.
        :param directory: The bundle directory.
        :param signature: The signature of the model the bundle shows.
        :param work: Writes the bundle's files.
        :param keeps_equal: Whether a written version showing the same model is kept.
        :return: The draft, numbered after every draft before it.
        """
        with self.drafts_lock:
            self.drafts += 1
            revision = self.drafts
        return BundleDraft(name, directory, signature, work, revision, keeps_equal)

    def write(self, draft: BundleDraft) -> str:
        """
        Write a drafted bundle beside its old version and swap it in; a version showing
        the same model is kept when the draft says so, and a draft older than the one
        written last is dropped. Holds no world's lock.

        :param draft: The draft.
        :return: The bundle's name.
        """
        directory = draft.directory
        with self.lock:
            if draft.revision < self.written_revisions.get(directory.path, 0):
                return draft.name
            if draft.keeps_equal and directory.signature() == draft.signature:
                return draft.name
            staging = directory.staging()
            draft.work.finish()
            directory.publish(staging)
            self.written_revisions[directory.path] = draft.revision
        return draft.name

    @staticmethod
    def perception_images(plans: List[PerformedPlan], staging: Path) -> None:
        """
        Write the image of every perception step the plans' snapshots name.

        :param plans: The plans the run performed.
        :param staging: The bundle being written.
        """
        for plan in plans:
            for node in plan.latest.nodes:
                for image in node.images or []:
                    taken = plan.images.image(image.file)
                    if taken is None:
                        continue
                    path = staging / taken.bundle_file
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(taken.image.png)

    @staticmethod
    def plan_trees(
        plans: List[PerformedPlan], frames: List[RecordedFrame]
    ) -> List[PlanNode]:
        """
        :param plans: The plans the run performed, in the order each began.
        :param frames: The recorded frames.
        :return: The roots of every plan, each naming its robot, with the frames each
            node ran in.
        """
        return [
            root
            for plan in plans
            for root in PlanTrees(
                plan.latest,
                plan.robot,
                PlanNodeFrames(plan.latest, frames).ranges(),
            ).roots()
        ]

    @staticmethod
    def objects(
        model: WorldModelView,
        frames: List[RecordedFrame],
        output_directory: Path,
        work: FileWork,
    ) -> List[ObjectDescription]:
        """
        :param model: The world's current model.
        :param frames: The recorded frames.
        :param output_directory: The bundle being written.
        :param work: Writes the objects' files.
        :return: Every recorded object still in the world, spawned where it was first
            recorded.
        """
        first_poses = {}
        for frame in frames:
            for key, pose in frame.objects.items():
                first_poses.setdefault(key, pose)
        files = ObjectFiles(output_directory, work)
        return [
            files.describe(body, ObjectKey.of(body), first_poses[ObjectKey.of(body)])
            for body in model.objects
            if ObjectKey.of(body) in first_poses
        ]

    @staticmethod
    def current_objects(
        model: WorldModelView, output_directory: Path, work: FileWork
    ) -> List[ObjectDescription]:
        """
        :param model: The world's current model.
        :param output_directory: The bundle being written.
        :param work: Writes the objects' files.
        :return: Every free object, spawned where it is now.
        """
        files = ObjectFiles(output_directory, work)
        return [
            files.describe(
                body,
                ObjectKey.of(body),
                NumericPose.of_entity(model.world, body).published(),
            )
            for body in model.objects
        ]

    @staticmethod
    def trajectory(frames: List[RecordedFrame], frames_per_second: float) -> Trajectory:
        """
        :param frames: The recorded frames.
        :param frames_per_second: The recording's frame rate.
        :return: The trajectory; the base track only when every frame has a robot, the
            camera track only when a frame places a camera.
        """
        bases = [frame.base for frame in frames]
        camera_poses = [frame.camera_poses for frame in frames]
        return Trajectory(
            frames=[frame.frames for frame in frames],
            frames_per_second=frames_per_second,
            frame_times=[frame.time for frame in frames],
            base=bases if all(base is not None for base in bases) else [],
            model_bases=[frame.model_bases for frame in frames],
            objects=[frame.objects for frame in frames],
            camera_poses=camera_poses if any(camera_poses) else None,
        )
