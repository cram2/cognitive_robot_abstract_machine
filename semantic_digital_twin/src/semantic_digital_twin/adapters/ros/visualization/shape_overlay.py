"""
Shows shapes on top of a world in RViz without adding them to the world.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing_extensions import Any

from visualization_msgs.msg import Marker, MarkerArray

from semantic_digital_twin.adapters.ros.visualization.viz_marker import (
    VizMarkerPublisher,
)
from semantic_digital_twin.world_description.geometry import Shape
from semantic_digital_twin.world_description.world_entity import Body


@dataclass(eq=False, kw_only=True)
class ShapeOverlayPublisher(VizMarkerPublisher):
    """
    Publishes shapes that move with the bodies of a world, instead of the bodies.

    It can share its topic with a :class:`VizMarkerPublisher`, since it only ever
    deletes its own markers.
    """

    shapes_of_bodies: dict[Body, list[Shape]] = field(default_factory=dict)
    """
    The shapes to show for each body, in the frame of that body.
    """

    namespace_prefix: str = "overlay/"
    """
    What the namespaces of the markers start with, to tell them apart from those of the
    bodies.
    """

    def show_shapes(self, *, shapes_of_bodies: dict[Body, list[Shape]]) -> None:
        """
        Show other shapes instead of the current ones.

        :param shapes_of_bodies: The shapes to show for each body, in the frame of that
            body.
        """
        self.shapes_of_bodies = shapes_of_bodies
        self.on_model_change()

    def on_model_change(self, **kwargs: Any) -> None:
        """
        Overrides :meth:`VizMarkerPublisher.on_model_change` to publish only the given
        shapes, and to delete markers published before that are not among them.
        """
        previous_markers = self.markers.markers
        self.markers = MarkerArray()
        frame_names = self.tf_publisher.tf_model_callback.frame_names
        for body, shapes in self.shapes_of_bodies.items():
            self._add_markers_for_shapes(
                shapes=shapes,
                marker_ns=self.namespace_prefix + frame_names.assign(entity=body),
                frame_names=frame_names,
            )
        current_ids = {(marker.ns, marker.id) for marker in self.markers.markers}
        deletions = [
            Marker(
                header=marker.header, ns=marker.ns, id=marker.id, action=Marker.DELETE
            )
            for marker in previous_markers
            if (marker.ns, marker.id) not in current_ids
        ]
        self.publisher.publish(MarkerArray(markers=deletions + self.markers.markers))
