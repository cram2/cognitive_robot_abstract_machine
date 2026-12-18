"""
Draw ranked grasps and the completed manipulation's grasp in RViz.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
from enum import StrEnum
from time import sleep
from uuid import uuid4

from rclpy.duration import Duration
from std_msgs.msg import ColorRGBA
from typing_extensions import TYPE_CHECKING
from visualization_msgs.msg import Marker

from coraplex.robot_plans.actions.composite.transporting import PickAndPlaceAction
from cramph.data_types import LifeCycleValue
from cramph.executor import TickingExecutorExtension
from semantic_digital_twin.adapters.ros.visualization.spatial_type_marker_renderer import (
    SpatialTypeVisualization,
)
from semantic_digital_twin.adapters.ros.visualization.spatial_type_publisher import (
    CompiledSpatialTypeVisualizations,
    EvaluatedSpatialTypePublisher,
)

if TYPE_CHECKING:
    from rclpy.node import Node

    from coraplex.external_interfaces.simox_grasp_planner import RankedGrasp
    from cramph.composites import StatementNode
    from cramph.executor import Executor, StatechartExecutor
    from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate

# %% Grasp marker labels


class GraspMarkerName(StrEnum):
    """
    Topic and labels used by the standalone grasp display.
    """

    TOPIC = "/coraplex/grasp_markers"
    SIMOX = "Simox"
    SURFACE = "Surface"


@dataclass(frozen=True, kw_only=True)
class DisplayedGrasp:
    """
    One grasp and its rank in the proposing planner's results.
    """

    candidate: GraspCandidate
    """
    Object-relative grasp offered to the manipulation statement.
    """

    rank: int
    """
    One-based position in the proposing planner's results.
    """

    quality: float | None = None
    """
    External planner quality, when available.
    """

    @property
    def label(self) -> str:
        """
        Give the source and rank of this grasp, with its score when present.
        """
        if self.quality is None:
            return f"{GraspMarkerName.SURFACE} #{self.rank}"
        return f"{GraspMarkerName.SIMOX} #{self.rank} (q={self.quality:.3f})"

    @property
    def source(self) -> GraspMarkerName:
        """
        Identify the planner that proposed the grasp.
        """
        return (
            GraspMarkerName.SURFACE if self.quality is None else GraspMarkerName.SIMOX
        )


# %% Publishing and observing the executed statechart


@dataclass(kw_only=True)
class GraspOverlay(TickingExecutorExtension):
    """
    Show candidate axes and the grasp whose actual placement succeeded.
    """

    node: Node
    """
    Borrowed ROS node in the same session as the world visualization.
    """

    root_frame_name: str
    """
    Scene root used by the shared pose renderer.
    """

    highlight_seconds: float = 4.0
    """
    Wall time the final scene stays visible at the end of the run.
    """

    candidate_arrow_length: float = 0.055
    """
    Length of each candidate axis arrow, in metres.
    """

    selected_arrow_length: float = 0.085
    """
    Length of each highlighted axis arrow, in metres.
    """

    task: StatementNode | None = None
    """
    The pickup and placement statement in the live plan.
    """

    _publisher: EvaluatedSpatialTypePublisher = field(init=False)
    """
    Publisher of the frame-locked markers and their deletions.
    """

    _namespace: str = field(init=False, default_factory=lambda: uuid4().hex)
    """
    Scope of this run's marker identities on the shared display topic.
    """

    _grasps: list[DisplayedGrasp] = field(init=False, default_factory=list)
    """
    The grasp candidates in the current run.
    """

    _published_candidates: bool = field(init=False, default=False)
    """
    Whether the candidate preview has been sent to RViz.
    """

    _selected: DisplayedGrasp | None = field(init=False, default=None)
    """
    The grasp that completed pickup and placement in this run.
    """

    _closed: bool = field(init=False, default=False)
    """
    Whether the overlay has released its publisher.
    """

    def __post_init__(self) -> None:
        """
        Create the marker publisher on the borrowed ROS node.
        """
        self._publisher = EvaluatedSpatialTypePublisher(
            node=self.node, topic_name=GraspMarkerName.TOPIC.value
        )

    def set_candidates(
        self, *, ranked: list[RankedGrasp], surface: list[GraspCandidate]
    ) -> None:
        """
        Keep the source and one-based rank for the grasps offered to the plan.
        """
        self._grasps = [
            DisplayedGrasp(
                candidate=result.candidate, rank=rank, quality=result.quality
            )
            for rank, result in enumerate(ranked, start=1)
        ] + [
            DisplayedGrasp(candidate=candidate, rank=rank)
            for rank, candidate in enumerate(surface, start=1)
        ]
        self._published_candidates = False
        self._selected = None

    def before_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Publish the initial grasp preview once the world visualization has started.
        """
        if self._published_candidates or not self._grasps:
            return
        self._publish(grasps=self._grasps, selected=False)
        self._published_candidates = True

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Highlight the actual grasp after the placement statement succeeds.
        """
        if self._selected is not None or self.task is None:
            return
        if self.task.life_cycle_state is not LifeCycleValue.SUCCEEDED:
            return
        completed = self.task.grounded_nodes[-1]
        if not isinstance(completed, PickAndPlaceAction):
            return
        chosen = completed.pick_up.grasp_candidate
        self._selected = next(
            (grasp for grasp in self._grasps if grasp.candidate is chosen), None
        )
        if self._selected is not None:
            self._publish(grasps=[self._selected], selected=True)

    def _publish(self, *, grasps: list[DisplayedGrasp], selected: bool) -> None:
        """
        Render axes in the carton frame and send them as one update.
        """
        requests = [
            SpatialTypeVisualization(
                spatial_type=grasp.candidate.grasp_pose,
                namespace=f"{self._namespace}/{grasp.source}/{grasp.rank}",
                label=f"Selected {grasp.label}" if selected else grasp.label,
                arrow_length=self.selected_arrow_length
                if selected
                else self.candidate_arrow_length,
            )
            for grasp in grasps
        ]
        batch = CompiledSpatialTypeVisualizations(
            root_frame_name=self.root_frame_name, visualizations=requests
        ).evaluate()
        for visualization in batch:
            for marker in visualization.spatial_type_markers.markers:
                self._style(marker=marker, selected=selected)
        self._publisher.publish(evaluated_visualizations=batch)

    @staticmethod
    def _style(*, marker: Marker, selected: bool) -> None:
        """
        Keep candidate axes small and distinguish the completed grasp in gold.
        """
        if selected:
            marker.color = ColorRGBA(r=1.0, g=0.8, b=0.15, a=1.0)
        if marker.type == Marker.TEXT_VIEW_FACING:
            marker.scale.z = 0.025 if selected else 0.016
            return
        marker.scale.x = 0.006 if selected else 0.003
        marker.scale.y = 0.012 if selected else 0.007
        marker.scale.z = marker.scale.y

    def after_run(self, *, executor: Executor) -> None:
        """
        Keep a successful grasp visible briefly, then remove the overlay.
        """
        with ExitStack() as cleanup:
            cleanup.callback(self.close)
            if self._selected is not None:
                sleep(self.highlight_seconds)

    def close(self) -> None:
        """
        Clear this run's markers before releasing the publisher.
        """
        if self._closed:
            return
        self._closed = True
        with ExitStack() as cleanup:
            cleanup.callback(self._publisher.close)
            self._publisher.publish(evaluated_visualizations=[])
            self._publisher.publisher.wait_for_all_acked(Duration(seconds=0.25))
