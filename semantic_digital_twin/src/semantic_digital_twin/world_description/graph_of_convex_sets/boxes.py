"""
Graphs of convex sets whose nodes are axis-aligned boxes of free space, in three
dimensions or on the floor plane.
"""

from __future__ import annotations

import logging
import time
from abc import abstractmethod
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import rustworkx as rx
from krrood.random_events.interval import Bound, closed, Interval, SimpleInterval
from krrood.random_events.plotting import EventPlotter
from krrood.random_events.product_algebra import Event
from krrood.random_events.product_algebra import SimpleEvent
from rtree import index
from typing_extensions import Generic, Iterable, Sequence, Self

from krrood.entity_query_language.core.mapped_variable import (
    CanBehaveLikeAVariable,
    MappedVariable,
)
from krrood.entity_query_language.factories import ConditionType, and_, or_
from krrood.entity_query_language.query.query import Query
from semantic_digital_twin.datastructures.variables import SpatialVariables
from semantic_digital_twin.exceptions import PointOccupiedError
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    SemanticEnvironmentAnnotation,
    Wall,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Point2Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import (
    VolumetricBoundingBox,
    PlanarBoundingBox,
    CoordinateBounds,
)
from semantic_digital_twin.world_description.graph_of_convex_sets.base import (
    GraphOfConvexSets,
    PointT,
)
from semantic_digital_twin.world_description.graph_of_convex_sets.exceptions import (
    AmbiguousSelectedVariableError,
    NoFreeSpaceError,
    PointOutsideSearchSpaceError,
)
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
    BoxT,
)
from semantic_digital_twin.world_description.world_entity import Body

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class BoundingBoxAdjacency(Generic[BoxT]):
    """
    Edge payload connecting two adjacent bounding boxes in a
    :class:`GraphOfBoundingBoxes`.
    """

    intersection: BoxT
    """
    The region where the two adjacent boxes overlap or touch.
    """

    distance: float
    """
    Euclidean distance between the centers of the two adjacent boxes.

    Used as the edge cost for shortest-path search, so that the search minimizes
    travelled distance instead of the number of boxes crossed.
    """


@dataclass(kw_only=True)
class GraphOfBoundingBoxes(
    Generic[BoxT, PointT],
    GraphOfConvexSets[PointT, BoundingBoxCollection[BoxT, PointT]],
):
    """
    Abstract base for graphs of convex sets whose nodes are axis-aligned bounding boxes.

    Free space is decomposed into an exact, exhaustive partition of boxes via the
    `random_events` product algebra (obstacles subtracted from the search space). Every
    node is a box; every edge represents the adjacency between two boxes. Concrete
    subclasses differ in how many dimensions that decomposition happens in --
    :class:`VolumetricGraphOfBoundingBoxes` partitions all three,
    :class:`PlanarGraphOfBoundingBoxes` partitions the floor plane only.
    """

    graph: rx.PyGraph[BoxT, BoundingBoxAdjacency[BoxT]] = field(
        default_factory=lambda: rx.PyGraph(multigraph=False)
    )
    """
    The connectivity graph of the convex sets.
    """

    box_to_index_map: dict[BoxT, int] = field(default_factory=dict)
    """
    A mapping from bounding boxes to their indices in the graph.
    """

    @abstractmethod
    def _default_search_space(self) -> BoundingBoxCollection[BoxT]:
        raise NotImplementedError

    @abstractmethod
    def _express_in_search_space(self, *, point: PointT) -> PointT:
        """
        :param point: A point in any reference frame of this graph's world.
        :return: The point this graph's boxes are compared with, in the search space's
            reference frame.
        """

    @classmethod
    def box_type(cls) -> type[BoxT]:
        """
        :return: The concrete box type this subclass decomposes free space into --
            :class:`VolumetricBoundingBox` for :class:`VolumetricGraphOfBoundingBoxes`,
            :class:`PlanarBoundingBox` for :class:`PlanarGraphOfBoundingBoxes`.
        """
        return cls.get_generic_type_parameters()[0]

    @property
    def dimensionality(self) -> int:
        """
        :return: The number of spatial axes this graph's boxes are expressed over.
        """
        return self.box_type().dimensionality()

    def create_subgraph(self, *, nodes: Sequence[int]) -> Self:
        """
        Create a subgraph of the current graph containing only the given nodes.

        :param nodes: The nodes to include in the subgraph.
        :return: The subgraph.
        """
        subgraph = type(self)(world=self.world, search_space=self.search_space)
        subgraph.graph = self.graph.subgraph(nodes)
        subgraph.box_to_index_map = {
            box: index for box, index in self.box_to_index_map.items() if index in nodes
        }
        return subgraph

    def add_node(self, *, box: BoxT) -> None:
        """
        :param box: The box to add as a node.
        """
        self.box_to_index_map[box] = self.graph.add_node(box)

    def calculate_connectivity(
        self, *, tolerance: float = 0.001, rounding_error: float = 1e-6
    ) -> None:
        """
        Calculate the connectivity of the graph by checking for intersections between
        the bounding boxes of the nodes. This uses an R-tree for efficient spatial
        indexing and intersection queries. Each edge is weighted by the Euclidean
        distance between the centers of the two boxes it connects, for use by
        :meth:`path_from_to`.

        :param tolerance: The tolerance for the intersection when calculating the
            connectivity.
        :param rounding_error: The largest gap between two boxes that are still
            neighbours, which their bounds miss each other by after rounding.
        """
        node_indices = list(self.graph.node_indices())
        if not node_indices:
            return
        node_list = [self.graph[node_index] for node_index in node_indices]

        # VolumetricBoundingBox.x_interval/y_interval/z_interval (and their planar counterparts)
        # recompute symbolic arithmetic on every access, so every node's bounds are read
        # as plain floats exactly once here rather than once per pair below.
        bounds_list = [node.to_array_bounds() for node in node_list]
        dimensionality = self.dimensionality
        centers = [(bounds.lower + bounds.upper) / 2 for bounds in bounds_list]
        expanded = [
            tuple(bounds.lower - tolerance) + tuple(bounds.upper + tolerance)
            for bounds in bounds_list
        ]

        index_properties = index.Property()
        index_properties.dimension = dimensionality
        spatial_index = index.Index(properties=index_properties)
        for box_position, box_expansion in enumerate(expanded):
            spatial_index.insert(box_position, box_expansion)

        # link every pair of overlapping boxes once, skipping self-loops
        for first_position, first_bounds in enumerate(bounds_list):
            for second_position in spatial_index.intersection(expanded[first_position]):
                if second_position <= first_position:
                    continue
                second_bounds = bounds_list[second_position]
                lower = np.maximum(first_bounds.lower, second_bounds.lower)
                upper = np.minimum(first_bounds.upper, second_bounds.upper)
                if np.any(lower > upper + rounding_error):
                    continue  # apart by a real gap
                # boxes apart by a rounding error share the face between them
                lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)
                box = type(node_list[first_position]).from_array_bounds(
                    lower=lower,
                    upper=upper,
                    origin=HomogeneousTransformationMatrix3Dimensional(
                        reference_frame=self.search_space.reference_frame
                    ),
                )
                distance = float(
                    np.linalg.norm(centers[first_position] - centers[second_position])
                )

                self.graph.add_edge(
                    node_indices[first_position],
                    node_indices[second_position],
                    BoundingBoxAdjacency(intersection=box, distance=distance),
                )

    def draw(self):
        import rustworkx.visualization

        rustworkx.visualization.mpl_draw(self.graph)
        plt.show()

    def plot_free_space(self) -> list[go.BaseTraceType]:
        """
        Plot the free space of the environment in blue.

        :return: A list of traces that can be put into a plotly figure.
        """
        return EventPlotter(event=self.free_space_event).plot(color="blue")

    def plot_and_show_free_space(self) -> None:
        import plotly.graph_objects as go

        go.Figure(self.plot_free_space()).show()

    def plot_occupied_space(self) -> list[go.BaseTraceType]:
        """
        Plot the occupied space of the environment in red.

        :return: A list of traces that can be put into a plotly figure.
        """
        free_space = Event.from_simple_sets(
            *[node.simple_event for node in self.graph.nodes()]
        )
        occupied_space = ~free_space & self.search_space.event
        return EventPlotter(event=occupied_space).plot(color="red")

    def plot_and_show_occupied_space(self) -> None:
        import plotly.graph_objects as go

        go.Figure(self.plot_occupied_space()).show()

    def _node_of_point(self, *, point: PointT) -> BoxT | None:
        """
        Find the node that contains a point, without checking the search space.

        :return: The node that contains the point or None if no node contains the point.
        """
        for node in self.graph.nodes():
            if node.contains(point=point):
                return node
        return None

    def node_of_point(self, *, point: PointT) -> BoxT:
        """
        Find the free-space node that contains a point.

        :param point: The point to locate, in any reference frame.
        :return: The node that contains the point.
        :raises PointOutsideSearchSpaceError: If the point lies beyond the region this
            graph was built over, so whether it is free was never determined.
        :raises PointOccupiedError: If the point lies within that region but in none of
            its free-space nodes.
        """
        point_in_search_space = self._express_in_search_space(point=point)
        if not self.search_space.contains(point=point_in_search_space):
            raise PointOutsideSearchSpaceError(
                point=point, search_space=self.search_space.bounding_box()
            )
        node = self._node_of_point(point=point_in_search_space)
        if node is None:
            raise PointOccupiedError(point=point)
        return node

    def is_free(self, *, point: PointT) -> bool:
        """
        :param point: The point to check, in any reference frame.
        :return: Whether the point lies in one of this graph's free-space nodes; a
            point beyond the region this graph was built over is not.
        """
        point_in_search_space = self._express_in_search_space(point=point)
        return (
            self.search_space.contains(point=point_in_search_space)
            and self._node_of_point(point=point_in_search_space) is not None
        )

    def nearest_free_point(self, *, point: PointT) -> PointT:
        """
        :param point: The point to start from, in any reference frame.
        :return: The point of this graph's free space nearest ``point``, in the search
            space's reference frame: ``point`` itself where it is free.
        :raises NoFreeSpaceError: If this graph holds no free space.
        """
        if self.graph.num_nodes() == 0:
            raise NoFreeSpaceError(point=point)
        reference_frame = self.search_space.reference_frame
        coordinates = self._express_in_search_space(point=point).to_np()[
            : self.dimensionality
        ]
        nearest = min(
            (
                np.clip(coordinates, bounds.lower, bounds.upper)
                for bounds in (node.to_array_bounds() for node in self.graph.nodes())
            ),
            key=lambda clamped: np.linalg.norm(clamped - coordinates),
        )
        return type(point)(*nearest, reference_frame=reference_frame)

    def path_from_to(self, *, start: PointT, goal: PointT) -> list[PointT] | None:
        """
        Calculate a connected path from a start point to a goal point.

        .. note::
            Uses a single-source Dijkstra search, weighted by the Euclidean distance
            between adjacent boxes' centers, rather than enumerating all shortest paths
            and picking the first one. Free-space decompositions with thousands of
            nodes routinely have an exponential number of equally-short (by hop count)
            paths, which makes enumerating all of them intractable; finding the one
            that minimizes travelled distance is not.

        .. note::
            The resulting waypoints are shortcut afterwards: any waypoint that a
            straight line can bypass without leaving free space is dropped. See
            :meth:`_shortcut_waypoints`.

        :param start: The start point, in any reference frame.
        :param goal: The goal point, in any reference frame.
        :return: The path as a sequence of points to navigate to, in the search space's
            reference frame, or None if no path exists.
        :raises PointOutsideSearchSpaceError: If either point lies beyond the region
            this graph was built over.
        :raises PointOccupiedError: If either point lies within that region but in none
            of its free-space nodes.
        """
        start = self._express_in_search_space(point=start)
        goal = self._express_in_search_space(point=goal)

        start_node = self.node_of_point(point=start)
        goal_node = self.node_of_point(point=goal)

        if start_node == goal_node:
            return [start, goal]

        start_index = self.box_to_index_map[start_node]
        goal_index = self.box_to_index_map[goal_node]

        paths = rx.dijkstra_shortest_paths(
            self.graph,
            start_index,
            target=goal_index,
            weight_fn=lambda adjacency: adjacency.distance,
        )

        # if it is not possible to find a path
        if goal_index not in paths:
            return None

        path = paths[goal_index]

        waypoints = [start]
        for source, target in zip(path, path[1:]):
            intersection = self.graph.get_edge_data(source, target).intersection
            waypoints.append(intersection.center)
        waypoints.append(goal)

        return self._shortcut_waypoints(waypoints=waypoints)

    def _shortcut_waypoints(self, *, waypoints: list[PointT]) -> list[PointT]:
        """
        Drop waypoints that a straight line can bypass without leaving free space.

        Greedily extends the current anchor waypoint forward as far as a straight line
        to it stays collision-free, then commits the farthest waypoint still visible
        from it and continues from there (classic "string pulling"). Each waypoint is
        tested against the current anchor at most once, so this is linear in the number
        of waypoints rather than quadratic.

        :param waypoints: The waypoints of a path, in the search space's reference
            frame.
        :return: The shortcut waypoints.
        """
        if len(waypoints) <= 2:
            return list(waypoints)

        node_bounds = [node.to_array_bounds() for node in self.graph.nodes()]

        result = [waypoints[0]]
        anchor_index = 0
        for index in range(2, len(waypoints)):
            if not self._segment_is_collision_free(
                start=waypoints[anchor_index],
                end=waypoints[index],
                node_bounds=node_bounds,
            ):
                result.append(waypoints[index - 1])
                anchor_index = index - 1
        result.append(waypoints[-1])
        return result

    def _segment_is_collision_free(
        self, *, start: PointT, end: PointT, node_bounds: list[CoordinateBounds]
    ) -> bool:
        """
        Check whether a straight-line segment stays entirely within free space.

        :param start: The segment's start point, in the search space's reference frame.
        :param end: The segment's end point, in the search space's reference frame.
        :param node_bounds: The graph's nodes' bounds, in the same order
            :meth:`_shortcut_waypoints` collected them.
        :return: True if the segment never leaves the union of the graph's bounding-box
            nodes.
        """
        dimensionality = self.dimensionality
        coordinates = np.asarray(start.to_np()[:dimensionality], dtype=float)
        end_coordinates = np.asarray(end.to_np()[:dimensionality], dtype=float)
        deltas = end_coordinates - coordinates
        covered_intervals = [
            interval
            for bounds in node_bounds
            if (interval := bounds.clip_segment(start=coordinates, direction=deltas))
            is not None
        ]
        if not covered_intervals:
            return False
        covered = Interval.from_simple_sets(*covered_intervals).make_disjoint()
        return (closed(0.0, 1.0) - covered).is_empty()

    @property
    def free_space_event(self) -> Event:
        return Event.from_simple_sets(
            *[node.simple_event for node in self.graph.nodes()]
        )

    def constrain_to_free_space(self, *, variable: MappedVariable) -> ConditionType:
        """
        Add a where condition to ``variable``'s query, restricting it to lie within this
        graph's free space: an ``OR`` over one ``AND`` per box of a lower and an upper
        bound per coordinate of :attr:`free_space_event`.

        :param variable: The eql variable to constrain, or the query itself.
        :return: The condition that was added.
        :raises NotNumberLikeFieldError: If ``variable`` has no number-like field for
            one of this graph's spatial coordinates.
        """
        chain_root = (
            variable._chain_root_ if isinstance(variable, MappedVariable) else variable
        )
        selected_variable = GraphOfBoundingBoxes._selected_variable_of(root=chain_root)
        if selected_variable is not None:
            variable = (
                variable._reroot_on_(root=selected_variable, replaced=chain_root)
                if isinstance(variable, MappedVariable)
                else selected_variable
            )

        free_space_event = self.free_space_event
        fields = {
            spatial_variable.name: getattr(
                variable, spatial_variable.name
            ).number_like_field()
            for spatial_variable in free_space_event.variables
        }

        simple_event_conditions = [
            and_(
                *(
                    self._axis_condition(
                        field=fields[name], intervals=simple_event[name].simple_sets
                    )
                    for name in fields
                )
            )
            for simple_event in free_space_event.simple_sets
        ]

        condition = or_(*simple_event_conditions)
        chain_root.where(condition)
        return condition

    @staticmethod
    def _axis_condition(
        *, field: MappedVariable, intervals: Sequence[SimpleInterval]
    ) -> ConditionType:
        """
        Build the condition constraining one coordinate to a union of intervals.

        Mirrors the event's own OR-of-AND structure for that coordinate directly,
        rather than joining it with every other coordinate's intervals first: a
        query condition does not need each axis combination spelled out as its own
        convex clause the way a :class:`GraphOfBoundingBoxes` node does -- that
        flattening exists only to keep the graph's own nodes convex, and belongs on
        :meth:`~semantic_digital_twin.world_description.geometry.AxisAlignedBox.from_simple_event`,
        not here.

        :param field: The query field this coordinate constrains.
        :param intervals: The simple intervals the field must lie within one of.
        :return: An OR of one AND(lower bound, upper bound) condition per interval.
        """
        return or_(
            *(
                and_(
                    (
                        field >= interval.lower
                        if interval.left == Bound.CLOSED
                        else field > interval.lower
                    ),
                    (
                        field <= interval.upper
                        if interval.right == Bound.CLOSED
                        else field < interval.upper
                    ),
                )
                for interval in intervals
            )
        )

    @staticmethod
    def _selected_variable_of(
        *, root: CanBehaveLikeAVariable
    ) -> CanBehaveLikeAVariable | None:
        """
        :param root: The chain root of an eql variable.
        :return: The single variable ``root`` selects, or None if ``root`` is not a
            query at all (e.g. a bare :class:`~krrood.entity_query_language.core.variable.Variable`).
        :raises AmbiguousSelectedVariableError: If ``root`` is a query selecting more
            than one variable -- an :class:`Entity` picking the first would silently
            constrain the wrong one, and a :class:`SetOf` has no single variable to
            constrain at all.
        """
        if not isinstance(root, Query):
            return None
        selected_variable_count = len(root._selected_variables_)
        if selected_variable_count != 1:
            raise AmbiguousSelectedVariableError(
                query=root, selected_variable_count=selected_variable_count
            )
        return root._selected_variables_[0]


@dataclass(kw_only=True)
class VolumetricGraphOfBoundingBoxes(
    GraphOfBoundingBoxes[VolumetricBoundingBox, Point3Dimensional]
):
    """
    A graph of convex sets whose nodes are axis-aligned bounding boxes, partitioning
    free space in all three dimensions.
    """

    def _express_in_search_space(
        self, *, point: Point3Dimensional
    ) -> Point3Dimensional:
        return self.world.transform(
            spatial_object=point, target_frame=self.search_space.reference_frame
        )

    def _default_search_space(
        self,
    ) -> BoundingBoxCollection[VolumetricBoundingBox, Point3Dimensional]:
        """
        :return: A search space spanning the entire three-dimensional space around
            ``self.world.root``.
        """
        return BoundingBoxCollection(
            shapes=[
                VolumetricBoundingBox(
                    min_x=-np.inf,
                    min_y=-np.inf,
                    min_z=-np.inf,
                    max_x=np.inf,
                    max_y=np.inf,
                    max_z=np.inf,
                    origin=HomogeneousTransformationMatrix3Dimensional(
                        reference_frame=self.world.root
                    ),
                )
            ],
            reference_frame=self.world.root,
        )

    @classmethod
    def free_space_from_bounding_boxes(
        cls,
        *,
        bounding_boxes: BoundingBoxCollection[VolumetricBoundingBox, Point3Dimensional],
        search_space_event: Event,
    ) -> Event:
        """
        Compute the free space by subtracting each obstacle bounding box from the search
        space incrementally (subtract_disjoint), avoiding complement in the full ambient
        space and the costly union-then-complement pipeline.

        This is 40-50× faster than computing the obstacles' union directly and
        complementing it, because:
        - The subtraction stays bounded inside search_space_event at every step.
        - No make_disjoint() calls are needed (disjointness is maintained by construction).
        - The intermediate obstacle union is never materialised.

        :param bounding_boxes: The obstacle bounding boxes to subtract.
        :param search_space_event: The search space; the result is always a subset of this.
        :return: The free space as a disjoint Event.
        """
        free_space = search_space_event
        for bounding_box in bounding_boxes:
            obstacle = bounding_box.simple_event.as_composite_set()
            obstacle_in_search = obstacle & search_space_event
            if not obstacle_in_search.is_empty():
                free_space = free_space.subtract_disjoint(other=obstacle_in_search)
            if free_space.is_empty():
                break
        return free_space

    @classmethod
    def free_space_from_semantic_annotation(
        cls,
        *,
        search_space: BoundingBoxCollection[VolumetricBoundingBox, Point3Dimensional],
        semantic_obstacle_annotation: SemanticEnvironmentAnnotation,
        semantic_wall_annotation: Wall | None = None,
        tolerance=0.001,
        bloat_obstacles: float = 0.0,
        bloat_walls: float = 0.0,
        obstacle_height_clearance: float = 0.01,
        excluded_bodies: Iterable[Body] = (),
    ) -> Self:
        """
        Create a connectivity graph from the free space in the belief state of the
        robot.

        :param search_space: The search space for the connectivity graph.
        :param semantic_obstacle_annotation: The semantic annotation containing the
            obstacles.
        :param semantic_wall_annotation: An optional wall annotation to be considered as
            an obstacle.
        :param tolerance: The tolerance for the intersection when calculating the
            connectivity.
        :param bloat_obstacles: The amount to bloat the obstacles in x and y.
        :param bloat_walls: The amount to bloat the walls.
        :param obstacle_height_clearance: The amount to bloat every obstacle and wall
            upwards and downwards.
        :param excluded_bodies: Bodies that are no obstacles, such as an object to be
            reached into.
        :return: The connectivity graph. If no obstacles are found, an empty graph is
            returned.
        """
        bloated_obstacles = (
            semantic_obstacle_annotation.build_bloated_obstacle_collection(
                search_space=search_space,
                semantic_wall_annotation=semantic_wall_annotation,
                bloat_obstacles=bloat_obstacles,
                bloat_walls=bloat_walls,
                obstacle_height_clearance=obstacle_height_clearance,
                excluded_bodies=excluded_bodies,
            )
        )

        search_event = search_space.event

        start_time = time.time_ns()
        # compute free space via bounded incremental subtraction (avoids complement in ℝ³)
        free_space = cls.free_space_from_bounding_boxes(
            bounding_boxes=bloated_obstacles, search_space_event=search_event
        )
        logger.info(
            f"Free space calculated in {(time.time_ns() - start_time) / 1e6} ms"
        )

        # create a connectivity graph from the free space and calculate the edges
        result = cls(
            search_space=search_space, world=semantic_obstacle_annotation._world
        )
        [
            result.add_node(box=bounding_box)
            for bounding_box in BoundingBoxCollection.from_event(
                box_type=cls.box_type(),
                reference_frame=search_space.reference_frame,
                event=free_space,
            )
        ]

        start_time = time.time_ns()
        result.calculate_connectivity(tolerance=tolerance)
        logger.info(
            f"Connectivity calculated in {(time.time_ns() - start_time) / 1e6} ms"
        )

        return result

    @classmethod
    def free_space_from_world(
        cls,
        *,
        world: World,
        search_space: BoundingBoxCollection[VolumetricBoundingBox, Point3Dimensional],
        tolerance=0.001,
        bloat_obstacles: float = 0.0,
        obstacle_height_clearance: float = 0.01,
        excluded_bodies: Iterable[Body] = (),
    ) -> Self:
        """
        Create a connectivity graph from the free space in the belief state of the
        robot.

        :param world: The belief state.
        :param search_space: The search space for the connectivity graph.
        :param tolerance: The tolerance for the intersection when calculating the
            connectivity.
        :param bloat_obstacles: The amount to bloat the obstacles.
        :param obstacle_height_clearance: The amount to bloat every obstacle upwards and
            downwards.
        :param excluded_bodies: Bodies that are no obstacles, such as an object to be
            reached into.
        :return: The connectivity graph.
        """
        semantic_annotation = SemanticEnvironmentAnnotation(
            root=world.root, _world=world
        )

        return cls.free_space_from_semantic_annotation(
            search_space=search_space,
            semantic_obstacle_annotation=semantic_annotation,
            tolerance=tolerance,
            bloat_obstacles=bloat_obstacles,
            obstacle_height_clearance=obstacle_height_clearance,
            excluded_bodies=excluded_bodies,
        )


@dataclass(kw_only=True)
class PlanarGraphOfBoundingBoxes(
    GraphOfBoundingBoxes[PlanarBoundingBox, Point2Dimensional]
):
    """
    A graph of convex sets whose nodes are axis-aligned bounding boxes, partitioning
    free space on a single navigable plane, for base navigation: a query asks whether an
    x,y footprint is free, and an obstacle blocks a footprint at every height.

    A point given on another plane is taken as its projection onto the search space's.
    """

    def _express_in_search_space(
        self, *, point: Point2Dimensional
    ) -> Point2Dimensional:
        if point.reference_frame == self.search_space.reference_frame:
            return point
        return Point2Dimensional.from_point_3_dimensional(
            point=self.world.transform(
                spatial_object=point.to_point_3_dimensional(),
                target_frame=self.search_space.reference_frame,
            )
        )

    def _default_search_space(
        self,
    ) -> BoundingBoxCollection[PlanarBoundingBox, Point2Dimensional]:
        """
        :return: A search space spanning the entire two-dimensional plane around
            ``self.world.root``.
        """
        return BoundingBoxCollection(
            shapes=[
                PlanarBoundingBox(
                    min_x=-np.inf,
                    min_y=-np.inf,
                    max_x=np.inf,
                    max_y=np.inf,
                    origin=HomogeneousTransformationMatrix3Dimensional(
                        reference_frame=self.world.root
                    ),
                )
            ],
            reference_frame=self.world.root,
        )

    @classmethod
    def free_space_from_bounding_boxes(
        cls,
        *,
        bounding_boxes: BoundingBoxCollection[VolumetricBoundingBox, Point3Dimensional],
        search_space_event: Event,
    ) -> Event:
        """
        Compute the floor-plan free space by subtracting each obstacle's floor
        footprint from the search space's floor footprint incrementally
        (subtract_disjoint), the same way :meth:`VolumetricGraphOfBoundingBoxes.free_space_from_bounding_boxes`
        does in three dimensions: an obstacle blocks a footprint at every height
        within the search space, since the robot has to fit through the entire column
        of space above it, not just its floor-level silhouette -- but an obstacle
        outside the search space's own height range (e.g. the floor itself, sitting
        below where the robot's navigable space begins) does not block anything.

        Intersecting each obstacle with the full, three-dimensional search space
        before marginalizing onto x,y is what makes the height range matter: doing it
        the other way around -- marginalizing the obstacle first -- would drop its
        z-extent before ever comparing it to the search space's, so no obstacle could
        ever be excluded by height.

        :param bounding_boxes: The obstacle bounding boxes to subtract.
        :param search_space_event: The three-dimensional search space; the result is
            always a subset of its floor footprint.
        :return: The floor-plan free space as a disjoint, two-dimensional Event.
        """
        free_space = search_space_event.marginal(variables=SpatialVariables.xy)
        for bounding_box in bounding_boxes:
            obstacle_in_search_space = (
                bounding_box.simple_event.as_composite_set() & search_space_event
            )
            if obstacle_in_search_space.is_empty():
                continue
            obstacle_in_search = obstacle_in_search_space.marginal(
                variables=SpatialVariables.xy
            )
            if not obstacle_in_search.is_empty():
                free_space = free_space.subtract_disjoint(other=obstacle_in_search)
            if free_space.is_empty():
                break
        return free_space

    @classmethod
    def free_space_from_semantic_annotation(
        cls,
        *,
        search_space: BoundingBoxCollection[VolumetricBoundingBox, Point3Dimensional],
        semantic_obstacle_annotation: SemanticEnvironmentAnnotation,
        semantic_wall_annotation: Wall | None = None,
        tolerance=0.001,
        bloat_obstacles: float = 0.0,
        bloat_walls: float = 0.0,
        obstacle_height_clearance: float = 0.01,
        excluded_bodies: Iterable[Body] = (),
    ) -> Self:
        """
        Create a GCS of the floor plane from the free space in the belief state of the
        robot, for navigation: a robot cannot change its height on it, and has to fit
        through the whole height of the search space, not only past the obstacles on the
        floor.

        :param search_space: The three-dimensional search space for the connectivity
            graph -- its height range bounds which obstacles count as blocking, since
            the robot has to fit through the entire space, not just the floor-level
            obstacles. The graph's own :attr:`search_space` is this volume's floor
            footprint.
        :param semantic_obstacle_annotation: The semantic annotation containing the
            obstacles.
        :param semantic_wall_annotation: An optional wall annotation to be considered
            as an obstacle.
        :param tolerance: The tolerance for the intersection when calculating the
            connectivity.
        :param bloat_obstacles: The amount to bloat the obstacles.
        :param bloat_walls: The amount to bloat the walls.
        :param obstacle_height_clearance: The amount every obstacle bounding box gets
            expanded by in z, regardless of ``bloat_obstacles``/``bloat_walls``.
        :param excluded_bodies: Bodies that are no obstacles, such as an object to be
            reached into.
        :return: The connectivity graph. If no obstacles are found, an empty graph is
            returned.
        """
        world = search_space.reference_frame._world
        floor_search_space = BoundingBoxCollection.from_event(
            box_type=cls.box_type(),
            reference_frame=search_space.reference_frame,
            event=search_space.event.marginal(variables=SpatialVariables.xy),
        )

        nav_obstacles = semantic_obstacle_annotation.build_bloated_obstacle_collection(
            search_space=search_space,
            semantic_wall_annotation=semantic_wall_annotation,
            bloat_obstacles=bloat_obstacles,
            bloat_walls=bloat_walls,
            obstacle_height_clearance=obstacle_height_clearance,
            excluded_bodies=excluded_bodies,
        )

        if not nav_obstacles:
            return cls(world=world, search_space=floor_search_space)

        free_space = cls.free_space_from_bounding_boxes(
            bounding_boxes=nav_obstacles, search_space_event=search_space.event
        )

        # create a connectivity graph from the free space and calculate the edges
        result = cls(world=world, search_space=floor_search_space)
        free_space_boxes = BoundingBoxCollection.from_event(
            box_type=cls.box_type(),
            reference_frame=search_space.reference_frame,
            event=free_space,
        )
        [result.add_node(box=bounding_box) for bounding_box in free_space_boxes]
        result.calculate_connectivity(tolerance=tolerance)

        return result

    @classmethod
    def navigation_map_from_world(
        cls,
        *,
        world: World,
        tolerance=0.001,
        search_space: (
            BoundingBoxCollection[VolumetricBoundingBox, Point3Dimensional] | None
        ) = None,
        bloat_obstacles: float = 0.0,
    ) -> Self:
        """
        Create a GCS from the free space in the belief state of the robot for
        navigation. The resulting GCS describes the paths for navigation, meaning that
        changing the z-axis position is not possible. Furthermore, it is taken into
        account that the robot has to fit through the entire space and not just through
        the floor level obstacles.

        :param world: The belief state.
        :param search_space: The three-dimensional search space for the connectivity
            graph -- three-dimensional, not planar, because its height range bounds
            which obstacles count as blocking: the robot has to fit through the entire
            space, not just the floor-level obstacles. The graph's own
            :attr:`~GraphOfConvexSets.search_space` is this volume's floor footprint.
        :param tolerance: The tolerance for the intersection when calculating the
            connectivity.
        :param bloat_obstacles: The amount to bloat the obstacles.
        :return: The connectivity graph.
        """
        semantic_annotation = SemanticEnvironmentAnnotation(
            root=world.root, _world=world
        )

        return cls.free_space_from_semantic_annotation(
            search_space=search_space,
            semantic_obstacle_annotation=semantic_annotation,
            tolerance=tolerance,
            bloat_obstacles=bloat_obstacles,
        )

    @classmethod
    def navigation_map_at_target(
        cls,
        *,
        target: Body,
        search_range_x: float = 2.0,
        search_range_y: float = 2.0,
        max_height: float = 2.0,
        bloat_obstacles: float = 0.02,
    ) -> Self:
        """
        Create a navigation map around a target.

        The navigation map is a graph of convex sets representing the navigable space
        around the target. The search space is constructed as a box around the target
        with the specified search ranges in the x and y directions.

        :param target: The target around which the navigation map is created.
        :param search_range_x: The search range in the x-direction.
        :param search_range_y: The search range in the y-direction.
        :param max_height: The maximum height of the navigation map from the floor.
        :param bloat_obstacles: The amount to bloat obstacles in the navigation map.
        :return: The navigation map.
        """
        search_space = BoundingBoxCollection.from_simple_event(
            box_type=VolumetricBoundingBox,
            reference_frame=target,
            simple_event=SimpleEvent.from_data(
                {
                    SpatialVariables.x.value: closed(
                        -search_range_x / 2, search_range_x / 2
                    ),
                    SpatialVariables.y.value: closed(
                        -search_range_y / 2, search_range_y / 2
                    ),
                    SpatialVariables.z.value: closed(
                        -target.global_pose.z, max_height - target.global_pose.z
                    ),
                }
            ),
        )

        return cls.navigation_map_from_world(
            world=target._world,
            search_space=search_space,
            bloat_obstacles=bloat_obstacles,
        )
