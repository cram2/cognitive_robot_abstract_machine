"""
Render native RoboKudo snapshots and forward input to the annotators that produced them.
"""

from __future__ import annotations

# %% Imports

import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from functools import partial

import cv2
import numpy as np
from krrood.patterns.called_positionally import called_positionally
from open3d.visualization.gui import Application
from sensor_msgs.msg import Image
from typing_extensions import TYPE_CHECKING, Any, Callable

from robokudo.statechart.visualization import (
    KeyInput,
    MouseInput,
    PipelineSnapshot,
    AnnotatorVisualizationSnapshot,
)
from robokudo.utils.cv_bridge_workaround import CVBridgeWorkaround
from robokudo.vis.o3d_visualizer import Viewer3D

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from rclpy.node import Node
    from rclpy.publisher import Publisher

    from robokudo.statechart.perception_context import PerceptionVisualizationContext

# %% Selection and focus


@dataclass(kw_only=True)
class PipelineView:
    """
    Keep the current publication and annotator selection for desktop and ROS output.

    The view exists while its pipeline is waiting for its first publication.
    """

    snapshot: PipelineSnapshot | None
    """
    The most recently displayed publication, if the pipeline has published.
    """

    pipeline_view_name: str = ""
    """
    The pipeline's unique name within this viewer session.
    """

    selected_annotator_view_name: str | None = None
    """
    View name of the selected annotator.
    """

    def __post_init__(self) -> None:
        """
        Select the first available annotator when a view opens.
        """
        if self.snapshot is not None:
            self.pipeline_view_name = self.snapshot.pipeline_view_name
            self.update_snapshot(snapshot=self.snapshot)

    @property
    def selected_visualization(self) -> AnnotatorVisualizationSnapshot | None:
        """
        The published visualization of the selected annotator.
        """
        if self.snapshot is None:
            return None
        return next(
            (
                annotator_visualization
                for annotator_visualization in self.snapshot.visualizations
                if annotator_visualization.annotator_view_name
                == self.selected_annotator_view_name
            ),
            None,
        )

    def update_snapshot(self, *, snapshot: PipelineSnapshot) -> None:
        """
        Keep the selected annotator if the new snapshot contains its visualization.

        :param snapshot: Latest publication for this pipeline view.
        """
        self.snapshot = snapshot
        if not snapshot.last_run_failed and self.selected_visualization is None:
            self.selected_annotator_view_name = (
                snapshot.visualizations[0].annotator_view_name
                if snapshot.visualizations
                else None
            )

    @property
    def last_run_failed(self) -> bool:
        """
        Whether the displayed pipeline is waiting after a failed run.
        """
        return self.snapshot is not None and self.snapshot.last_run_failed

    def select_relative_annotator(self, *, offset: int) -> None:
        """
        Move the selection relative to the current annotator with wraparound.

        :param offset: Signed number of positions to move through the available
            drawings.
        """
        selected = self.selected_visualization
        if selected is None or self.snapshot is None:
            return
        visualizations = self.snapshot.visualizations
        self.selected_annotator_view_name = visualizations[
            (visualizations.index(selected) + offset) % len(visualizations)
        ].annotator_view_name

    @property
    def window_title(self) -> str:
        """
        Window title used for display and routing focused keyboard input.
        """
        return f"RoboKudo/{self.pipeline_view_name}"


# %% ROS image topics


@dataclass(kw_only=True)
class RosImageOutputs:
    """
    Publish the selected image and each annotator's original image.
    """

    node: Node
    """
    ROS node that owns all created publishers.
    """

    _publishers: dict[str, Publisher] = field(default_factory=dict, init=False)
    """
    Active publishers by relative ROS topic.
    """

    _bridge: CVBridgeWorkaround = field(default_factory=CVBridgeWorkaround, init=False)
    """
    Converts original annotator pixel formats to ROS images.
    """

    @staticmethod
    def resolve_image_topic(
        *, pipeline_view_name: str, annotator_view_name: str | None = None
    ) -> str:
        """
        Resolve the ROS path for the selected image or a specific annotator.

        :param pipeline_view_name: Unique pipeline name used as the topic prefix.
        :param annotator_view_name: Specific output to publish, or None for the current
            selection.
        """
        if annotator_view_name is None:
            return f"{pipeline_view_name}/output_image"
        return f"{pipeline_view_name}/{annotator_view_name}/output_image"

    def publish(self, *, topic: str, pixels: NDArray[np.generic]) -> None:
        """
        Publish pixels, creating the topic when an annotator first provides an image.

        :param topic: Relative ROS topic for this image.
        :param pixels: Original image pixels in the annotator’s encoding.
        """
        if topic not in self._publishers:
            self._publishers[topic] = self.node.create_publisher(Image, topic, 10)
        self._publishers[topic].publish(self._bridge.cv2_to_imgmsg(cv_image=pixels))

    def publish_annotator_images(self, *, snapshot: PipelineSnapshot) -> None:
        """
        Publish each annotator's original image once per pipeline snapshot.

        :param snapshot: Newly committed images for one pipeline.
        """
        for annotator_visualization in snapshot.visualizations:
            self.publish(
                topic=self.resolve_image_topic(
                    pipeline_view_name=snapshot.pipeline_view_name,
                    annotator_view_name=annotator_visualization.annotator_view_name,
                ),
                pixels=annotator_visualization.image,
            )

    def retain_pipeline_images(
        self, *, snapshots: Mapping[str, PipelineSnapshot | None]
    ) -> None:
        """
        Keep publishers for the selected image and every current annotator image.

        Waiting and failed pipelines have no images to publish.
        """
        topics: set[str] = set()
        for name, snapshot in snapshots.items():
            if snapshot is None or not snapshot.visualizations:
                continue
            topics.add(self.resolve_image_topic(pipeline_view_name=name))
            topics.update(
                self.resolve_image_topic(
                    pipeline_view_name=name,
                    annotator_view_name=drawing.annotator_view_name,
                )
                for drawing in snapshot.visualizations
            )
        self.retain_topics(topics=topics)

    def retain_topics(self, *, topics: set[str]) -> None:
        """
        Release publishers whose topics are absent from the current view.

        :param topics: Image topics still represented in the active views.
        """
        for topic in self._publishers.keys() - topics:
            self.node.destroy_publisher(self._publishers.pop(topic))


# %% Viewer service


class ViewerKey(IntEnum):
    """
    Keyboard codes accepted from the different OpenCV window backends.
    """

    ESCAPE = 27
    SPACE = ord(" ")
    LEFT = 81
    RIGHT = 83
    LEFT_X11 = 65361
    RIGHT_X11 = 65363
    LEFT_WINDOWS = 2424832
    RIGHT_WINDOWS = 2555904
    PREVIOUS = ord("p")
    NEXT = ord("n")
    PREVIOUS_ALTERNATIVE = ord("j")
    NEXT_ALTERNATIVE = ord("k")


class WaitingScreenText(StrEnum):
    """
    Messages displayed while there is no annotator output to show.
    """

    WAITING = "Waiting for perception output"
    LAST_RUN_FAILED = "Last pipeline run failed."


@dataclass(kw_only=True)
class PipelineViewManager:
    """
    Render pipeline views, publish ROS images, and route desktop input.
    """

    visualization: PerceptionVisualizationContext
    """
    Source of committed snapshots and destination for queued input.
    """

    ros_images: RosImageOutputs | None
    """
    Publisher of selected and original images, or None for desktop-only rendering.
    """

    include_gui: bool = True
    """
    Open desktop windows and process local input when enabled.
    """

    enable_open3d: bool = True
    """
    Whether to create Open3D windows alongside OpenCV windows.
    """

    manual: bool = False
    """
    Whether Space requests another pipeline pass.
    """

    window_focus: Callable[[], str | None] = field(
        default_factory=lambda: PipelineViewManager.focused_window_title
    )
    """
    Looks up the focused window for keyboard navigation.
    """

    stop_requested: bool = field(default=False, init=False)
    """
    Whether a desktop viewer requested process termination.
    """

    _views: dict[str, PipelineView] = field(default_factory=dict, init=False)
    """
    Displayed pipelines, indexed by their stable topic component.
    """

    _windows: set[str] = field(default_factory=set, init=False)
    """
    OpenCV window titles currently owned by this service.
    """

    _geometry_viewers: dict[str, Viewer3D] = field(default_factory=dict, init=False)
    """
    Open3D windows indexed by pipeline topic component.
    """

    _mouse_pipeline: str | None = field(default=None, init=False)
    """
    Most recently interacted-with OpenCV pipeline when focus is unavailable.
    """

    _selection_drawn: dict[str, AnnotatorVisualizationSnapshot | None] = field(
        default_factory=dict, init=False
    )
    """
    Last visualization drawn for each pipeline.

    A waiting view stores None.
    """

    def pump(self) -> None:
        """
        Update changed outputs and process GUI input even without a new frame.
        """
        snapshots = self.visualization.viewer_outputs
        for name in self._views.keys() - snapshots.keys():
            self._close_pipeline_view(name=name)
        for name, snapshot in snapshots.items():
            self._refresh_view(name=name, snapshot=snapshot)
        if self.ros_images is not None:
            self.ros_images.retain_pipeline_images(snapshots=snapshots)
        if self._geometry_viewers and not Application.instance.run_one_tick():
            self.stop_requested = True
        if self._windows:
            self._poll_keyboard()

    def _refresh_view(self, *, name: str, snapshot: PipelineSnapshot | None) -> None:
        """
        Publish new images and redraw when the selection or failure status changes.

        :param name: Stable name of the pipeline view.
        :param snapshot: Latest publication, or None while waiting for the first one.
        """
        if name not in self._views:
            self._views[name] = PipelineView(snapshot=None, pipeline_view_name=name)
        view = self._views[name]
        previously_failed = view.last_run_failed
        if snapshot is not None and view.snapshot is not snapshot:
            view.update_snapshot(snapshot=snapshot)
            if self.ros_images is not None:
                self.ros_images.publish_annotator_images(snapshot=snapshot)
        selection = view.selected_visualization
        if (
            name not in self._selection_drawn
            or self._selection_drawn[name] is not selection
            or previously_failed != view.last_run_failed
        ):
            self._draw_selection(view=view, annotator_visualization=selection)

    def _draw_selection(
        self,
        *,
        view: PipelineView,
        annotator_visualization: AnnotatorVisualizationSnapshot | None,
    ) -> None:
        """
        Show the selected annotator's image or the waiting screen.

        :param view: Pipeline view that owns the windows.
        :param annotator_visualization: Selected drawing, or None to clear the view.
        """
        name = view.pipeline_view_name
        if annotator_visualization is None and not self.include_gui:
            self._selection_drawn[name] = None
            return
        if annotator_visualization is None:
            image = np.zeros((96, 360, 3), dtype=np.uint8)
            cv2.putText(
                image,
                WaitingScreenText.WAITING,
                (18, 42 if view.last_run_failed else 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
            if view.last_run_failed:
                cv2.putText(
                    image,
                    WaitingScreenText.LAST_RUN_FAILED,
                    (18, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (160, 180, 255),
                    1,
                    cv2.LINE_AA,
                )
        else:
            image = annotator_visualization.image.copy()
            color = (0, 255, 0) if image.ndim == 3 and image.shape[2] >= 3 else 255
            cv2.putText(
                image,
                annotator_visualization.name,
                (15, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )
        if annotator_visualization is not None and self.ros_images is not None:
            self.ros_images.publish(
                topic=self.ros_images.resolve_image_topic(pipeline_view_name=name),
                pixels=image,
            )
        if self.include_gui:
            title = view.window_title
            if title not in self._windows:
                cv2.namedWindow(title)
                self._windows.add(title)
                cv2.setMouseCallback(title, partial(self._mouse_callback, name))
            cv2.imshow(title, image)
            if self.enable_open3d:
                self._show_geometries(
                    view=view, annotator_visualization=annotator_visualization
                )
        self._selection_drawn[name] = annotator_visualization

    def _show_geometries(
        self,
        *,
        view: PipelineView,
        annotator_visualization: AnnotatorVisualizationSnapshot | None,
    ) -> None:
        """
        Update the Open3D window using the selected annotator's geometry.

        :param view: Pipeline view that owns the windows.
        :param annotator_visualization: Selected drawing, or None to clear the view.
        """
        name = view.pipeline_view_name
        if name not in self._geometry_viewers:
            viewer = Viewer3D(f"{view.window_title}_3D")
            self._geometry_viewers[name] = viewer
        viewer = self._geometry_viewers[name]
        if (
            annotator_visualization is not None
            or self._selection_drawn.get(name) is not None
        ):
            geometries = (
                annotator_visualization.geometries
                if annotator_visualization is not None
                else ()
            )
            viewer.update_cloud(
                geometries=[
                    dict(geometry) if isinstance(geometry, Mapping) else geometry
                    for geometry in geometries
                ]
            )
        viewer.main_vis.post_redraw()

    @staticmethod
    def focused_window_title() -> str | None:
        """
        Read the X11 window title when the desktop exposes that information.
        """
        executable = shutil.which("xprop")
        if executable is None or not os.environ.get("DISPLAY"):
            return None
        active_window = subprocess.run(
            [executable, "-root", "_NET_ACTIVE_WINDOW"],
            capture_output=True,
            text=True,
            check=False,
        )
        identifier = re.search(r"0x[0-9a-fA-F]+$", active_window.stdout.strip())
        if (
            active_window.returncode
            or identifier is None
            or int(identifier[0], 16) == 0
        ):
            return None
        properties = subprocess.run(
            [executable, "-id", identifier[0], "_NET_WM_NAME", "WM_NAME"],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        title = re.search(r'= "(.*)"', properties.stdout)
        return title[1] if title is not None else None

    def _poll_keyboard(self) -> None:
        """
        Route OpenCV's global key event to the pipeline window with focus.
        """
        key = cv2.waitKeyEx(1)
        if key < 0:
            return
        focused = self.window_focus()
        if focused is not None:
            candidates = [
                view for view in self._views.values() if view.window_title == focused
            ]
        elif len(self._windows) == 1:
            candidates = [
                view
                for view in self._views.values()
                if view.window_title in self._windows
            ]
        else:
            candidates = [
                view
                for name, view in self._views.items()
                if name == self._mouse_pipeline
            ]
        if candidates:
            self.handle_key(view=candidates[0], key=key)

    def handle_key(self, *, view: PipelineView, key: int) -> None:
        """
        Apply viewer controls or queue the remaining key for the annotator.

        :param view: Pipeline view receiving keyboard input.
        :param key: Key code returned by OpenCV.
        """
        if key == ViewerKey.ESCAPE:
            self.stop_requested = True
            return
        if key in (
            ViewerKey.LEFT,
            ViewerKey.LEFT_X11,
            ViewerKey.LEFT_WINDOWS,
            ViewerKey.PREVIOUS,
            ViewerKey.PREVIOUS_ALTERNATIVE,
        ):
            view.select_relative_annotator(offset=-1)
            return
        if key in (
            ViewerKey.RIGHT,
            ViewerKey.RIGHT_X11,
            ViewerKey.RIGHT_WINDOWS,
            ViewerKey.NEXT,
            ViewerKey.NEXT_ALTERNATIVE,
        ):
            view.select_relative_annotator(offset=1)
            return
        if self.manual and key == ViewerKey.SPACE:
            self.visualization.request_trigger(
                pipeline_view_name=view.pipeline_view_name
            )
        self._queue_input(view=view, event=KeyInput(key=key))

    @called_positionally
    def _mouse_callback(
        self, name: str, event: int, x: int, y: int, flags: int, param: Any
    ) -> None:
        """
        Forward a mouse event using the selection at the time of the event.

        :param name: Pipeline view bound to the OpenCV window.
        :param event: OpenCV mouse event code.
        :param x: Horizontal pixel coordinate.
        :param y: Vertical pixel coordinate.
        :param flags: Button and modifier state.
        :param param: User data supplied by OpenCV.
        """
        self._mouse_pipeline = name
        self._queue_input(
            view=self._views[name],
            event=MouseInput(event=event, x=x, y=y, flags=flags, param=param),
        )

    def _queue_input(self, *, view: PipelineView, event: KeyInput | MouseInput) -> None:
        """
        Address input to the annotator whose visualization was visible at the time.

        :param view: View whose current selection identifies the recipient.
        :param event: Input captured while that selection was visible.
        """
        annotator_visualization = view.selected_visualization
        if annotator_visualization is not None and view.snapshot is not None:
            self.visualization.queue_input(
                snapshot=view.snapshot,
                annotator_view_name=annotator_visualization.annotator_view_name,
                event=event,
            )

    def _close_windows(self, *, name: str, view: PipelineView) -> None:
        """
        Release the desktop windows for a pipeline whose view has closed.

        :param name: Pipeline identifier used to track rendering resources.
        :param view: View whose windows should be released.
        """
        self._selection_drawn.pop(name, None)
        if view.window_title in self._windows:
            self._windows.remove(view.window_title)
            cv2.destroyWindow(view.window_title)
        viewer = self._geometry_viewers.pop(name, None)
        if viewer is not None:
            viewer.main_vis.close()

    def _close_pipeline_view(self, *, name: str) -> None:
        """
        Release a removed pipeline's view.

        :param name: Pipeline identifier retired from the compiled chart.
        """
        self._close_windows(name=name, view=self._views.pop(name))

    def close(self) -> None:
        """
        Release all owned windows and ROS publishers.
        """
        had_open3d_windows = bool(self._geometry_viewers)
        for name in list(self._views):
            self._close_pipeline_view(name=name)
        if had_open3d_windows:
            Application.instance.run_one_tick()
        if self.ros_images is not None:
            self.ros_images.retain_topics(topics=set())
