"""
Tests of graphs of convex sets built from a world's free space, and the questions they
answer.
"""

import os.path
from copy import deepcopy

import numpy as np
import plotly.graph_objects as go
import pytest
from dataclasses import dataclass

from numpy import allclose

from krrood.entity_query_language.exceptions import NotNumberLikeFieldError
from krrood.entity_query_language.factories import a, entity, set_of, variable
from krrood.random_events.interval import SimpleInterval
from krrood.random_events.product_algebra import SimpleEvent
from semantic_digital_twin.adapters.mjcf import MJCFParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.datastructures.variables import SpatialVariables
from semantic_digital_twin.exceptions import (
    NoSupportingSurfaceError,
    PointOccupiedError,
)
from semantic_digital_twin.robots.exceptions import MissingMobileBaseError
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from krrood_spatial_math.spatial_types import (
    Point3Dimensional,
    Pose3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Point2Dimensional
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import (
    VolumetricBoundingBox,
    PlanarBoundingBox,
    Box,
    Scale,
)
from semantic_digital_twin.world_description.graph_of_convex_sets.base import (
    create_reference_frame_with_only_yaw_from_body,
)
from semantic_digital_twin.world_description.graph_of_convex_sets.boxes import (
    PlanarGraphOfBoundingBoxes,
    VolumetricGraphOfBoundingBoxes,
)
from semantic_digital_twin.world_description.graph_of_convex_sets.exceptions import (
    AmbiguousSelectedVariableError,
    NoFreeSpaceError,
    PointOutsideSearchSpaceError,
)
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
    ShapeCollection,
)
from semantic_digital_twin.world_description.world_entity import Body, Region

MJCF_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "..",
    "semantic_digital_twin",
    "resources",
    "mjcf",
)


@dataclass(kw_only=True)
class VolumetricGraphOfBoundingBoxesFixture:
    """
    Data class for Graph of Convex Sets test fixture.
    """

    world: World
    graph_of_convex_sets: VolumetricGraphOfBoundingBoxes


@pytest.fixture
def graph_of_convex_sets_unit_box() -> VolumetricGraphOfBoundingBoxesFixture:
    """
    Create a VolumetricGraphOfBoundingBoxes for navigation around a unit box.
    """
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=Body())

    graph_of_convex_sets = VolumetricGraphOfBoundingBoxes(world=world)

    obstacle = VolumetricBoundingBox(
        min_x=0,
        min_y=0,
        min_z=0,
        max_x=1,
        max_y=1,
        max_z=1,
        origin=world.root.global_pose,
    )

    z_lim = SimpleInterval.from_data(lower=0.45, upper=0.55)
    x_lim = SimpleInterval.from_data(lower=-2, upper=3)
    y_lim = SimpleInterval.from_data(lower=-2, upper=3)
    limiting_event = SimpleEvent.from_data(
        {
            SpatialVariables.x.value: x_lim,
            SpatialVariables.y.value: y_lim,
            SpatialVariables.z.value: z_lim,
        }
    )
    obstacles = BoundingBoxCollection.from_event(
        box_type=VolumetricBoundingBox,
        reference_frame=world.root,
        event=~obstacle.simple_event.as_composite_set()
        & limiting_event.as_composite_set(),
    )
    for bounding_box in obstacles:
        graph_of_convex_sets.add_node(box=bounding_box)

    graph_of_convex_sets.calculate_connectivity()
    return VolumetricGraphOfBoundingBoxesFixture(
        world=world, graph_of_convex_sets=graph_of_convex_sets
    )


def test_reachability(
    graph_of_convex_sets_unit_box: VolumetricGraphOfBoundingBoxesFixture,
):
    """
    Verify if a path can be found around the unit box.
    """
    start_point = Point3Dimensional(
        -1, -1, 0.5, reference_frame=graph_of_convex_sets_unit_box.world.root
    )
    target_point = Point3Dimensional(
        2, 2, 0.5, reference_frame=graph_of_convex_sets_unit_box.world.root
    )

    path = graph_of_convex_sets_unit_box.graph_of_convex_sets.path_from_to(
        start=start_point, goal=target_point
    )
    # Shortcutting collapses the two waypoints hugging the box's corner into one,
    # since a straight line from start_point to (0, 2, 0.5) already clears the box.
    assert len(path) == 3


def test_plot(graph_of_convex_sets_unit_box: VolumetricGraphOfBoundingBoxesFixture):
    """
    Verify if the free and occupied space can be plotted.
    """
    free_space_plot = go.Figure(
        graph_of_convex_sets_unit_box.graph_of_convex_sets.plot_free_space()
    )
    assert free_space_plot is not None
    occupied_space_plot = go.Figure(
        graph_of_convex_sets_unit_box.graph_of_convex_sets.plot_occupied_space()
    )
    assert occupied_space_plot is not None


def test_from_world(table_world: World):
    """
    Verify the generation of a connectivity graph from a world.
    """
    search_space = BoundingBoxCollection(
        shapes=[
            VolumetricBoundingBox(
                min_x=-5,
                max_x=-2,
                min_y=-1,
                max_y=2,
                min_z=0,
                max_z=2,
                origin=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=table_world.root
                ),
            )
        ],
        reference_frame=table_world.root,
    )
    graph_of_convex_sets = VolumetricGraphOfBoundingBoxes.free_space_from_world(
        world=table_world, search_space=search_space
    )
    assert graph_of_convex_sets is not None
    assert len(graph_of_convex_sets.graph.nodes()) > 0
    assert len(graph_of_convex_sets.graph.edges()) > 0

    start = Point3Dimensional(-4.5, -0.5, 0.4, reference_frame=table_world.root)
    target = Point3Dimensional(-2.5, 1.5, 0.9, reference_frame=table_world.root)

    path = graph_of_convex_sets.path_from_to(start=start, goal=target)

    assert path is not None
    assert len(path) > 1

    with pytest.raises(PointOutsideSearchSpaceError):
        start_unsearched = Point3Dimensional(
            -10, -10, -10, reference_frame=table_world.root
        )
        target_unsearched = Point3Dimensional(
            10, 10, 10, reference_frame=table_world.root
        )
        graph_of_convex_sets.path_from_to(
            start=start_unsearched, goal=target_unsearched
        )


def test_a_body_left_out_of_the_obstacles_leaves_its_space_free(table_world: World):
    """
    What is to be reached into, such as an object to grasp, is left out of the
    obstacles, so that the space it fills counts as free.
    """
    search_space = BoundingBoxCollection(
        shapes=[
            VolumetricBoundingBox(
                min_x=-5,
                max_x=-2,
                min_y=-1,
                max_y=2,
                min_z=0,
                max_z=2,
                origin=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=table_world.root
                ),
            )
        ],
        reference_frame=table_world.root,
    )
    top = table_world.get_body_by_name(name="top")
    inside_the_top = (
        top.collision.bounding_box_collection_in_frame(reference_frame=table_world.root)
        .bounding_box()
        .center
    )

    with_the_top = VolumetricGraphOfBoundingBoxes.free_space_from_world(
        world=table_world, search_space=search_space
    )
    without_the_top = VolumetricGraphOfBoundingBoxes.free_space_from_world(
        world=table_world, search_space=search_space, excluded_bodies=[top]
    )

    assert not with_the_top.is_free(point=inside_the_top)
    assert without_the_top.is_free(point=inside_the_top)


def test_constrain_to_free_space_requires_floatlike_fields(table_world: World):
    """
    constrain_to_free_space must check that the given variable has a float-like field
    for every spatial coordinate its free space is expressed over, rather than silently
    building a nonsensical condition -- EQL's own attribute access never raises for a
    field that does not actually exist on the queried type.
    """
    search_space = BoundingBoxCollection(
        shapes=[
            VolumetricBoundingBox(
                min_x=-1,
                min_y=-1,
                min_z=0,
                max_x=1,
                max_y=1,
                max_z=1,
                origin=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=table_world.root
                ),
            )
        ],
        reference_frame=table_world.root,
    )
    graph_of_convex_sets = VolumetricGraphOfBoundingBoxes.free_space_from_world(
        world=table_world, search_space=search_space
    )

    query = entity(variable(str))

    with pytest.raises(NotNumberLikeFieldError):
        graph_of_convex_sets.constrain_to_free_space(variable=query)


def test_constrain_to_free_space_adds_a_where_condition(table_world: World):
    """
    constrain_to_free_space attaches its condition to the variable's own query, rather
    than merely returning it for the caller to attach.

    This test only checks that a condition ends up attached, without depending on
    ``UnderspecifiedParameters``' behaviour for a bare top-level selection.
    """
    search_space = BoundingBoxCollection(
        shapes=[
            VolumetricBoundingBox(
                min_x=-1,
                min_y=-1,
                min_z=0,
                max_x=1,
                max_y=1,
                max_z=1,
                origin=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=table_world.root
                ),
            )
        ],
        reference_frame=table_world.root,
    )
    graph_of_convex_sets = VolumetricGraphOfBoundingBoxes.free_space_from_world(
        world=table_world, search_space=search_space
    )

    query = a(Point3Dimensional)(reference_frame=None)

    condition = graph_of_convex_sets.constrain_to_free_space(
        variable=query._get_expression_()
    )

    assert condition is not None
    assert condition._children_


def test_constrain_to_free_space_rejects_a_query_selecting_multiple_variables(
    table_world: World,
):
    """
    A query over more than one variable has no single variable to constrain, so
    constrain_to_free_space must reject it rather than resolving one of its selected
    variables' fields regardless.
    """
    search_space = BoundingBoxCollection(
        shapes=[
            VolumetricBoundingBox(
                min_x=-1,
                min_y=-1,
                min_z=0,
                max_x=1,
                max_y=1,
                max_z=1,
                origin=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=table_world.root
                ),
            )
        ],
        reference_frame=table_world.root,
    )
    graph_of_convex_sets = VolumetricGraphOfBoundingBoxes.free_space_from_world(
        world=table_world, search_space=search_space
    )

    query = set_of(variable(Point3Dimensional), variable(Point3Dimensional))

    with pytest.raises(AmbiguousSelectedVariableError):
        graph_of_convex_sets.constrain_to_free_space(variable=query)


def test_navigation_map_from_world(table_world: World):
    """
    Verify the generation of a navigation map from a world.
    """
    search_space = BoundingBoxCollection(
        shapes=[
            VolumetricBoundingBox(
                min_x=-5,
                max_x=-2,
                min_y=-1,
                max_y=2,
                min_z=0,
                max_z=2,
                origin=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=table_world.root
                ),
            )
        ],
        reference_frame=table_world.root,
    )
    graph_of_convex_sets = PlanarGraphOfBoundingBoxes.navigation_map_from_world(
        world=table_world, search_space=search_space
    )
    assert len(graph_of_convex_sets.graph.nodes()) > 0
    assert len(graph_of_convex_sets.graph.edges()) > 0

    # Regression test for the z-reinflation hack this class replaces: the
    # decomposition never touches z, so its nodes and search space are genuinely
    # two-dimensional rather than 3-D boxes with a fake z=reals() extent.
    assert all(
        isinstance(node, PlanarBoundingBox)
        for node in graph_of_convex_sets.graph.nodes()
    )
    assert all(
        isinstance(box, PlanarBoundingBox)
        for box in graph_of_convex_sets.search_space.bounding_boxes
    )


def test_navigation_map_path_returns_point_2_dimensional_waypoints(
    table_world: World,
):
    """
    A planar GCS's path is expressed in Point2Dimensional, not
    Point3Dimensional: there is no z to report, and interior waypoints (portals
    between boxes) carry no meaningful orientation.
    """
    search_space = BoundingBoxCollection(
        shapes=[
            VolumetricBoundingBox(
                min_x=-5,
                max_x=-2,
                min_y=-1,
                max_y=2,
                min_z=0,
                max_z=2,
                origin=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=table_world.root
                ),
            )
        ],
        reference_frame=table_world.root,
    )
    graph_of_convex_sets = PlanarGraphOfBoundingBoxes.navigation_map_from_world(
        world=table_world, search_space=search_space
    )

    start = Point2Dimensional(-4.5, -0.5, reference_frame=table_world.root)
    goal = Point2Dimensional(-2.5, 1.5, reference_frame=table_world.root)
    path = graph_of_convex_sets.path_from_to(start=start, goal=goal)

    assert path is not None
    assert len(path) > 1
    for waypoint in path:
        assert isinstance(waypoint, Point2Dimensional)


def test_from_world_with_rotated_box():
    """
    Verify if a path can be found in a world with two boxes, where one is rotated and a
    gcs is calculated for the rotated box.
    """
    world = World()
    with world.modify_world():
        root_body = Body(name=PrefixedName(name="map"))
        world.add_kinematic_structure_entity(kinematic_structure_entity=root_body)

        # Box 1: at origin
        axis_aligned_box_body = Body(name=PrefixedName(name="box_one"))
        world.add_connection(
            connection=FixedConnection.create_with_dofs(
                world=world, parent=root_body, child=axis_aligned_box_body
            )
        )
        axis_aligned_box = Box(scale=Scale(x=1, y=1, z=1))
        axis_aligned_box_body.collision.append(shape=axis_aligned_box)

        # Box 2: at (2, 0, 0) rotated 45 deg around Z
        rotated_box_body = Body(name=PrefixedName(name="box_two"))
        rotated_box_body_pose = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=2,
                y=0,
                z=0,
                roll=0,
                pitch=np.pi / 4,
                yaw=np.pi / 4,
                reference_frame=root_body,
            )
        )
        world.add_connection(
            connection=FixedConnection.create_with_dofs(
                world=world,
                parent=root_body,
                child=rotated_box_body,
                parent_T_connection_expression=rotated_box_body_pose,
            )
        )
        rotated_box = Box(scale=Scale(x=1, y=1, z=1))
        rotated_box_body.collision.append(shape=rotated_box)

    vertical_stabilized_base = create_reference_frame_with_only_yaw_from_body(
        rotated_box_body
    )

    search_space = BoundingBoxCollection(
        shapes=[
            VolumetricBoundingBox(
                min_x=-5,
                max_x=5,
                min_y=-5,
                max_y=5,
                min_z=0,
                max_z=2,
                origin=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=vertical_stabilized_base
                ),
            )
        ],
        reference_frame=vertical_stabilized_base,
    )

    graph_of_convex_sets = VolumetricGraphOfBoundingBoxes.free_space_from_world(
        world=world, search_space=search_space
    )

    assert len(graph_of_convex_sets.graph.nodes()) > 0

    start = Point3Dimensional(-1, 0, 0.5, reference_frame=world.root)
    target = Point3Dimensional(4, 0, 0.5, reference_frame=world.root)

    path = graph_of_convex_sets.path_from_to(start=start, goal=target)
    assert path is not None

    for bounding_box in graph_of_convex_sets.graph.nodes():
        bounding_box_T_world: Pose3Dimensional = world.transform(
            spatial_object=bounding_box.to_box().origin, target_frame=world.root
        ).pose

        assert bounding_box_T_world.roll == 0
        assert bounding_box_T_world.pitch == 0
        assert allclose(bounding_box_T_world.yaw, rotated_box_body_pose.pose.yaw)


def test_path_from_to_prefers_shorter_distance_over_fewer_hops():
    """
    A detour with many small hops that is geometrically short must be preferred over a
    detour with few large hops that is geometrically long.

    Regression test: ``path_from_to`` used to run an unweighted (hop-count) Dijkstra
    search, so a four-hop detour through three huge boxes could beat an eleven-hop
    detour through small boxes even though the four-hop detour is far longer in real
    distance. There is no direct line of sight between start and goal (a "wall" blocks
    it), so this keeps being true even after shortcutting simplifies whichever detour
    was chosen.
    """
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=Body())

    graph_of_convex_sets = VolumetricGraphOfBoundingBoxes(world=world)

    origin = world.root.global_pose
    start_box = VolumetricBoundingBox(
        min_x=0, min_y=0, min_z=0, max_x=1, max_y=1, max_z=1, origin=origin
    )
    goal_box = VolumetricBoundingBox(
        min_x=10, min_y=0, min_z=0, max_x=11, max_y=1, max_z=1, origin=origin
    )
    # No boxes exist at y=[0, 1] between start_box and goal_box - a "wall" that rules
    # out a direct line of sight, so reaching goal_box always requires a detour.

    # Short way: hop over the wall through a chain of ten small boxes.
    over_the_wall = [
        VolumetricBoundingBox(
            min_x=i, min_y=1, min_z=0, max_x=i + 1, max_y=2, max_z=1, origin=origin
        )
        for i in range(10)
    ]

    # Long way: dip far below the wall and back up through three huge boxes. Costs
    # only four hops overall, but each hop's center-to-center distance is huge.
    below_the_wall = [
        VolumetricBoundingBox(
            min_x=0, min_y=-100, min_z=0, max_x=1, max_y=1, max_z=1, origin=origin
        ),
        VolumetricBoundingBox(
            min_x=0, min_y=-100, min_z=0, max_x=11, max_y=-99, max_z=1, origin=origin
        ),
        VolumetricBoundingBox(
            min_x=10, min_y=-100, min_z=0, max_x=11, max_y=1, max_z=1, origin=origin
        ),
    ]

    for box in [start_box, goal_box, *over_the_wall, *below_the_wall]:
        graph_of_convex_sets.add_node(box=box)
    graph_of_convex_sets.calculate_connectivity()

    start = Point3Dimensional(0.5, 0.5, 0.5, reference_frame=world.root)
    goal = Point3Dimensional(10.5, 0.5, 0.5, reference_frame=world.root)

    path = graph_of_convex_sets.path_from_to(start=start, goal=goal)

    total_length = sum(
        float(np.linalg.norm(a.to_np()[:3] - b.to_np()[:3]))
        for a, b in zip(path, path[1:])
    )
    # The short way over the wall totals roughly 10-11 units; the long way below it
    # totals roughly 200 (a ~100-unit dip, there and back). 30 comfortably separates
    # the two, so this only passes if the short way was chosen.
    assert total_length < 30


# %% boxes apart by a rounding error


def graph_of_two_unit_boxes(
    *, second_box_min_x: float
) -> VolumetricGraphOfBoundingBoxes:
    """
    The connected graph of a unit box at the origin and a unit box from
    ``second_box_min_x`` along x.
    """
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=Body())
    graph_of_convex_sets = VolumetricGraphOfBoundingBoxes(world=world)
    origin = world.root.global_pose
    for min_x in (0, second_box_min_x):
        graph_of_convex_sets.add_node(
            box=VolumetricBoundingBox(
                min_x=min_x,
                min_y=0,
                min_z=0,
                max_x=min_x + 1,
                max_y=1,
                max_z=1,
                origin=origin,
            )
        )
    graph_of_convex_sets.calculate_connectivity()
    return graph_of_convex_sets


def test_boxes_apart_by_a_rounding_error_are_connected():
    """
    Boxes whose shared face was computed along different paths miss each other by a
    rounding error; they are still neighbours.
    """
    graph_of_convex_sets = graph_of_two_unit_boxes(
        second_box_min_x=float(np.nextafter(1.0, 2.0))
    )
    assert len(graph_of_convex_sets.graph.edge_list()) == 1


def test_boxes_apart_by_a_real_gap_are_not_connected():
    """
    Boxes with a gap between them, however narrow, are not neighbours.
    """
    graph_of_convex_sets = graph_of_two_unit_boxes(second_box_min_x=1.0005)
    assert len(graph_of_convex_sets.graph.edge_list()) == 0


def test_path_from_to_shortcuts_redundant_waypoints():
    """
    Waypoints that a straight line can bypass without leaving free space must be dropped
    from the returned path.
    """
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=Body())

    graph_of_convex_sets = VolumetricGraphOfBoundingBoxes(world=world)

    origin = world.root.global_pose
    start_box = VolumetricBoundingBox(
        min_x=0, min_y=0, min_z=0, max_x=1, max_y=1, max_z=1, origin=origin
    )
    # Ten boxes tiling one straight, unobstructed corridor from start_box to goal_box.
    chain = [
        VolumetricBoundingBox(
            min_x=i, min_y=0, min_z=0, max_x=i + 1, max_y=1, max_z=1, origin=origin
        )
        for i in range(1, 10)
    ]
    goal_box = VolumetricBoundingBox(
        min_x=10, min_y=0, min_z=0, max_x=11, max_y=1, max_z=1, origin=origin
    )

    for box in [start_box, *chain, goal_box]:
        graph_of_convex_sets.add_node(box=box)
    graph_of_convex_sets.calculate_connectivity()

    start = Point3Dimensional(0.5, 0.5, 0.5, reference_frame=world.root)
    goal = Point3Dimensional(10.5, 0.5, 0.5, reference_frame=world.root)

    path = graph_of_convex_sets.path_from_to(start=start, goal=goal)

    # Every intermediate waypoint is redundant: the straight line from start to goal
    # never leaves the corridor, so it should be shortcut down to just the endpoints.
    assert path == [start, goal]


def test_path_from_to_scales_to_a_real_apartment_scene():
    """
    Regression test for a real scalability bug: ``path_from_to`` used to enumerate *all*
    shortest (by hop count) paths via ``rustworkx.all_shortest_paths`` before picking
    the first one, which never finished once the free-space decomposition of a real-
    sized scene reached a few thousand nodes (there can be exponentially many equally-
    short paths).

    It now runs a single-source Dijkstra search instead.
    """
    world = MJCFParser(
        file_path=os.path.join(MJCF_DIR, "iai_apartment.xml")
    ).create_world()
    search_space = BoundingBoxCollection(
        shapes=[
            VolumetricBoundingBox(
                min_x=-0.2,
                max_x=3.0,
                min_y=1.0,
                max_y=2.4,
                min_z=0.0,
                max_z=1.2,
                origin=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=world.root
                ),
            )
        ],
        reference_frame=world.root,
    )
    graph_of_convex_sets = VolumetricGraphOfBoundingBoxes.free_space_from_world(
        world=world, search_space=search_space, bloat_obstacles=0.06
    )
    # Confirms this is a genuinely large graph, not an accidentally-trivial one.
    assert len(graph_of_convex_sets.graph.nodes()) > 1000

    start = Point3Dimensional(0.8, 1.0, 0.6, reference_frame=world.root)
    goal = Point3Dimensional(0.8, 2.3, 0.6, reference_frame=world.root)
    path = graph_of_convex_sets.path_from_to(start=start, goal=goal)

    assert path is not None
    assert len(path) > 1


# %% the free space above a supporting surface


def _floor_with_an_obstacle_standing_on_it() -> Floor:
    """
    A four by four metre floor with a single box standing in the middle of it.

    The floor is left without a supporting surface, so a test can decide whether to
    attach one itself.

    :return: The floor annotation.
    """
    world = World.create_with_root_body(root_body_name="root")
    with world.modify_world():
        floor = Floor.create_with_new_body_in_world(
            name="floor", world=world, scale=Scale(x=4, y=4, z=0.01)
        )
        obstacle = Body(name=PrefixedName(name="obstacle"))
        world.add_connection(
            connection=FixedConnection.create_with_dofs(
                world=world,
                parent=world.root,
                child=obstacle,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.0, y=0.0, z=0.5, reference_frame=world.root
                ),
            )
        )
        obstacle.collision.append(shape=Box(scale=Scale(x=0.4, y=0.4, z=1.0)))
    return floor


def test_a_robot_navigates_only_where_its_base_keeps_its_margin_from_obstacles(
    hsr_world_copy: World,
):
    """
    The space a robot navigates is the floor's free space kept clear of every obstacle
    by the base's radius and the margin asked for.
    """
    floor = _floor_with_an_obstacle_standing_on_it()
    world = floor._world
    world.merge_world(other=hsr_world_copy)
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=HSRB)[0]
    margin = 0.1
    obstacle_half_side = 0.2
    clearance = obstacle_half_side + robot.mobile_base.base_radius + margin

    navigable_space = floor.navigable_space(robot=robot, margin=margin)

    assert not navigable_space.is_free(
        point=Point2Dimensional(clearance - 0.05, 0.0, reference_frame=world.root)
    )
    assert navigable_space.is_free(
        point=Point2Dimensional(clearance + 0.05, 0.0, reference_frame=world.root)
    )


def test_a_robot_without_a_mobile_base_has_no_navigable_space(tracy_world: World):
    """
    Only a robot that drives on a mobile base navigates a floor.
    """
    floor = _floor_with_an_obstacle_standing_on_it()
    world = floor._world
    world.merge_world(other=deepcopy(tracy_world))
    robot = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)[0]

    with pytest.raises(MissingMobileBaseError):
        floor.navigable_space(robot=robot, margin=0.1)


def test_planar_free_space_uses_the_supporting_surface_as_search_space():
    """
    HasSupportingSurface.planar_free_space must derive its search space from the
    supporting surface's own area, rather than requiring the caller to build one.
    """
    floor = _floor_with_an_obstacle_standing_on_it()
    world = floor._world
    with world.modify_world():
        surface = Region.from_shape_collection(
            name=PrefixedName(name="floor_surface"),
            shape_collection=ShapeCollection(
                shapes=[Box(scale=Scale(x=4, y=4, z=0.001))], reference_frame=floor.root
            ),
        )
        world.add_region(region=surface)
        world.add_connection(
            connection=FixedConnection(parent=floor.root, child=surface)
        )
        floor.supporting_surface = surface

    graph = floor.planar_free_space(max_height=2.0)

    assert isinstance(graph, PlanarGraphOfBoundingBoxes)
    search_box = graph.search_space.bounding_box()
    assert search_box.min_x == pytest.approx(-2.0)
    assert search_box.max_x == pytest.approx(2.0)
    assert search_box.min_y == pytest.approx(-2.0)
    assert search_box.max_y == pytest.approx(2.0)
    assert len(graph.graph.nodes()) > 0


def test_planar_free_space_computes_a_missing_supporting_surface():
    """
    An annotation that never had a supporting surface attached still gets a free space
    built over the surface its own geometry offers.
    """
    floor = _floor_with_an_obstacle_standing_on_it()
    assert floor.supporting_surface is None

    graph = floor.planar_free_space(max_height=2.0)

    surface_box = floor.supporting_surface.area.bounding_box_collection_at_origin(
        origin=HomogeneousTransformationMatrix3Dimensional(reference_frame=floor.root)
    ).bounding_box()
    search_box = graph.search_space.bounding_box()
    assert search_box.min_x == pytest.approx(surface_box.min_x)
    assert search_box.max_x == pytest.approx(surface_box.max_x)
    assert search_box.min_y == pytest.approx(surface_box.min_y)
    assert search_box.max_y == pytest.approx(surface_box.max_y)
    assert len(graph.graph.nodes()) > 0


def test_planar_free_space_lays_its_path_on_the_surface_top():
    """
    The free space starts at the top of the surface, so the path laid out through it
    lies on that top rather than inside the slab the surface belongs to.
    """
    floor = _floor_with_an_obstacle_standing_on_it()
    world = floor._world
    floor_top = (
        floor.root.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        )
        .bounding_box()
        .max_z
    )

    graph = floor.planar_free_space(max_height=2.0)
    path = graph.path_from_to(
        start=Point2Dimensional(-1.5, 0.0, reference_frame=world.root),
        goal=Point2Dimensional(1.5, 0.0, reference_frame=world.root),
    )

    for waypoint in path:
        world_P_waypoint = world.transform(
            spatial_object=waypoint.to_point_3_dimensional(), target_frame=world.root
        )
        assert float(world_P_waypoint.z) == pytest.approx(float(floor_top))


def test_planar_free_space_rejects_an_annotation_without_any_surface():
    """
    An annotation whose geometry offers nothing to stand on cannot have a free space
    built over it.
    """
    world = World.create_with_root_body(root_body_name="root")
    with world.modify_world():
        body = Body(name=PrefixedName(name="floor"))
        world.add_connection(connection=FixedConnection(parent=world.root, child=body))
        floor = Floor(root=body)
        world.add_semantic_annotation(semantic_annotation=floor)

    with pytest.raises(NoSupportingSurfaceError) as raised:
        floor.planar_free_space()

    assert raised.value.annotation is floor


def test_planar_free_space_is_built_once_while_the_world_stays_the_same():
    """
    Asking again for the free space above a surface with the same arguments returns the
    graph built before, as long as the world did not change in between.
    """
    floor = _floor_with_an_obstacle_standing_on_it()
    floor.planar_free_space(max_height=2.0)

    first = floor.planar_free_space(max_height=2.0)
    second = floor.planar_free_space(max_height=2.0)

    assert second is first


def test_planar_free_space_is_built_for_each_set_of_arguments():
    """
    A free space built for one height is not the answer for another.
    """
    floor = _floor_with_an_obstacle_standing_on_it()

    low = floor.planar_free_space(max_height=0.2)
    high = floor.planar_free_space(max_height=2.0)

    assert high is not low


def test_planar_free_space_is_built_again_after_the_world_changes():
    """
    An obstacle added after the free space was built blocks the free space asked for
    afterwards.
    """
    floor = _floor_with_an_obstacle_standing_on_it()
    world = floor._world
    free_corner = Point2Dimensional(1.5, 1.5, reference_frame=world.root)
    assert floor.planar_free_space(max_height=2.0).is_free(point=free_corner)

    with world.modify_world():
        blocker = Body(name=PrefixedName(name="blocker"))
        world.add_connection(
            connection=FixedConnection.create_with_dofs(
                world=world,
                parent=world.root,
                child=blocker,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1.5, y=1.5, z=0.5, reference_frame=world.root
                ),
            )
        )
        blocker.collision.append(shape=Box(scale=Scale(x=0.4, y=0.4, z=1.0)))

    assert not floor.planar_free_space(max_height=2.0).is_free(point=free_corner)


# %% what path_from_to rejects, and which frame it answers in


def test_path_from_to_answers_every_waypoint_in_the_search_spaces_frame():
    """
    A graph decomposed in a frame of its own has to answer in that frame throughout: a
    waypoint carrying the search space's numbers under the world root's name puts the
    path somewhere else entirely.
    """
    world = World.create_with_root_body(root_body_name="root")
    with world.modify_world():
        floor = Floor.create_with_new_body_in_world(
            name="floor",
            world=world,
            scale=Scale(x=6, y=6, z=0.01),
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=10.0, y=0.0, z=0.0, reference_frame=world.root
            ),
        )
        wall = Body(name=PrefixedName(name="wall"))
        world.add_connection(
            connection=FixedConnection.create_with_dofs(
                world=world,
                parent=world.root,
                child=wall,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=10.0, y=0.0, z=0.5, reference_frame=world.root
                ),
            )
        )
        wall.collision.append(shape=Box(scale=Scale(x=0.4, y=4.0, z=1.0)))

    graph = floor.planar_free_space(max_height=1.0)

    world_P_start = Point2Dimensional(8.0, 0.0, reference_frame=world.root)
    path = graph.path_from_to(
        start=world_P_start,
        goal=Point2Dimensional(12.0, 0.0, reference_frame=world.root),
    )

    # The wall forces a detour, so the path carries waypoints beyond its two endpoints.
    assert len(path) > 2
    assert all(
        waypoint.reference_frame == graph.search_space.reference_frame
        for waypoint in path
    )
    world_P_first = _footprint_in_frame(world=world, point=path[0], frame=world.root)
    assert float(world_P_first.x) == pytest.approx(float(world_P_start.x))
    assert float(world_P_first.y) == pytest.approx(float(world_P_start.y))


def _footprint_in_frame(
    *, world: World, point: Point2Dimensional, frame: Body
) -> Point2Dimensional:
    """
    :param world: The world both frames belong to.
    :param point: A point on the plane of its reference frame.
    :param frame: A frame whose plane may lie at another height.
    :return: The projection of ``point`` onto the plane of ``frame``.
    """
    return Point2Dimensional.from_point_3_dimensional(
        point=world.transform(
            spatial_object=point.to_point_3_dimensional(), target_frame=frame
        )
    )


def _navigation_map_around_the_table(
    table_world: World,
) -> PlanarGraphOfBoundingBoxes:
    """
    The floor plan of the region the table stands in.

    :param table_world: The world holding the table.
    :return: The navigation map.
    """
    search_space = BoundingBoxCollection(
        shapes=[
            VolumetricBoundingBox(
                min_x=-5,
                max_x=-2,
                min_y=-1,
                max_y=2,
                min_z=0,
                max_z=2,
                origin=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=table_world.root
                ),
            )
        ],
        reference_frame=table_world.root,
    )
    return PlanarGraphOfBoundingBoxes.navigation_map_from_world(
        world=table_world, search_space=search_space
    )


def test_path_from_to_rejects_a_point_outside_the_search_space(table_world: World):
    """
    A point the decomposition never covered is reported as outside the search space, not
    as occupied: nothing is known about what stands there.
    """
    navigation_map = _navigation_map_around_the_table(table_world)

    free = Point2Dimensional(-4.5, -0.5, reference_frame=table_world.root)
    unsearched = Point2Dimensional(10, 10, reference_frame=table_world.root)

    with pytest.raises(PointOutsideSearchSpaceError) as raised:
        navigation_map.path_from_to(start=free, goal=unsearched)

    assert raised.value.point is unsearched
    assert raised.value.search_space == navigation_map.search_space.bounding_box()


def test_path_from_to_rejects_a_point_inside_an_obstacle(table_world: World):
    """
    A point the decomposition covered but left out of its free space is occupied.
    """
    navigation_map = _navigation_map_around_the_table(table_world)

    free = Point2Dimensional(-4.5, -0.5, reference_frame=table_world.root)
    under_the_table = Point2Dimensional(-3.5, 0.5, reference_frame=table_world.root)

    with pytest.raises(PointOccupiedError):
        navigation_map.path_from_to(start=free, goal=under_the_table)


def test_path_from_to_accepts_points_in_another_reference_frame(table_world: World):
    """
    Start and goal may be given in any frame, and the waypoints come back in the search
    space's own frame rather than in a mix of the two.
    """
    navigation_map = _navigation_map_around_the_table(table_world)
    table_top = table_world.get_body_by_name(name="top")

    world_P_start = Point2Dimensional(-4.5, -0.5, reference_frame=table_world.root)
    world_P_goal = Point2Dimensional(-2.5, 1.5, reference_frame=table_world.root)

    path = navigation_map.path_from_to(
        start=_footprint_in_frame(
            world=table_world, point=world_P_start, frame=table_top
        ),
        goal=_footprint_in_frame(
            world=table_world, point=world_P_goal, frame=table_top
        ),
    )

    assert all(
        waypoint.reference_frame == navigation_map.search_space.reference_frame
        for waypoint in path
    )
    np.testing.assert_allclose(
        path[0].to_np().flatten(), world_P_start.to_np().flatten(), atol=1e-9
    )
    np.testing.assert_allclose(
        path[-1].to_np().flatten(), world_P_goal.to_np().flatten(), atol=1e-9
    )


# %% locating the node a point falls into


def test_node_of_point_answers_with_the_free_box_a_point_falls_into(
    table_world: World,
):
    """
    Asking where a point sits is answered with the free-space box around it.
    """
    navigation_map = _navigation_map_around_the_table(table_world)

    free = Point2Dimensional(-4.5, -0.5, reference_frame=table_world.root)

    assert navigation_map.node_of_point(point=free).contains(point=free)


def test_node_of_point_rejects_a_point_no_free_box_covers(table_world: World):
    """
    A point the decomposition covered but left out of its free space has no node, which
    is a rejected query rather than an empty answer.
    """
    navigation_map = _navigation_map_around_the_table(table_world)

    under_the_table = Point2Dimensional(-3.5, 0.5, reference_frame=table_world.root)

    with pytest.raises(PointOccupiedError):
        navigation_map.node_of_point(point=under_the_table)


def test_node_of_point_rejects_a_point_outside_the_search_space(table_world: World):
    """
    A point the decomposition never covered is reported as outside the search space, so
    it is not confused with one that was checked and found occupied.
    """
    navigation_map = _navigation_map_around_the_table(table_world)

    unsearched = Point2Dimensional(10, 10, reference_frame=table_world.root)

    with pytest.raises(PointOutsideSearchSpaceError):
        navigation_map.node_of_point(point=unsearched)


def test_the_unchecked_lookup_answers_with_nothing_for_an_occupied_point(
    table_world: World,
):
    """
    The protected lookup the checked one builds on reports a missing node rather than
    raising, which is what lets the checked one tell the two rejections apart.
    """
    navigation_map = _navigation_map_around_the_table(table_world)

    under_the_table = Point2Dimensional(-3.5, 0.5, reference_frame=table_world.root)

    assert navigation_map._node_of_point(point=under_the_table) is None


# %% asking whether a point is free


def test_a_point_in_a_free_box_is_free(table_world: World):
    """
    A point beside the table, where a free box lies, is free.
    """
    navigation_map = _navigation_map_around_the_table(table_world)

    assert navigation_map.is_free(
        point=Point2Dimensional(-4.5, -0.5, reference_frame=table_world.root)
    )


def test_a_point_no_free_box_covers_is_not_free(table_world: World):
    """
    A point under the table, which no free box covers, is not free.
    """
    navigation_map = _navigation_map_around_the_table(table_world)

    assert not navigation_map.is_free(
        point=Point2Dimensional(-3.5, 0.5, reference_frame=table_world.root)
    )


def test_a_point_outside_the_search_space_is_not_free(table_world: World):
    """
    Nothing is known about what stands beyond the search space, so nothing there is free
    to move to.
    """
    navigation_map = _navigation_map_around_the_table(table_world)

    assert not navigation_map.is_free(
        point=Point2Dimensional(10, 10, reference_frame=table_world.root)
    )


def test_whether_a_point_is_free_does_not_depend_on_its_frame(table_world: World):
    """
    A free point is free whichever frame it is given in.
    """
    navigation_map = _navigation_map_around_the_table(table_world)
    table_top = table_world.get_body_by_name(name="top")
    free = Point2Dimensional(-4.5, -0.5, reference_frame=table_world.root)

    assert navigation_map.is_free(
        point=_footprint_in_frame(world=table_world, point=free, frame=table_top)
    )


# %% the free point nearest a point


def test_the_nearest_free_point_of_a_free_point_is_the_point_itself(table_world: World):
    """
    A point that is free already is its own nearest free point.
    """
    navigation_map = _navigation_map_around_the_table(table_world)
    free = Point2Dimensional(-4.5, -0.5, reference_frame=table_world.root)

    nearest = table_world.transform(
        spatial_object=navigation_map.nearest_free_point(point=free),
        target_frame=table_world.root,
    )

    assert nearest.to_np()[:2] == pytest.approx(free.to_np()[:2])


def test_the_nearest_free_point_of_an_occupied_point_is_free_and_nearer_than_others(
    table_world: World,
):
    """
    Of all free points, the one answered lies nearest: no free box comes closer.
    """
    navigation_map = _navigation_map_around_the_table(table_world)
    under_the_table = Point2Dimensional(-3.5, 0.5, reference_frame=table_world.root)

    nearest = navigation_map.nearest_free_point(point=under_the_table)

    assert navigation_map.is_free(point=nearest)
    distance = np.linalg.norm(
        table_world.transform(
            spatial_object=nearest, target_frame=table_world.root
        ).to_np()[:2]
        - under_the_table.to_np()[:2]
    )
    corners = [
        table_world.transform(
            spatial_object=corner, target_frame=table_world.root
        ).to_np()[:2]
        for node in navigation_map.graph.nodes()
        for corner in node.get_points()
    ]
    assert all(
        np.linalg.norm(corner - under_the_table.to_np()[:2]) >= distance - 1e-9
        for corner in corners
    )


def test_a_graph_without_free_space_has_no_nearest_free_point(table_world: World):
    """
    Where no free space was found there is no free point to answer with.
    """
    empty = PlanarGraphOfBoundingBoxes(
        world=table_world,
        search_space=_navigation_map_around_the_table(table_world).search_space,
    )

    with pytest.raises(NoFreeSpaceError):
        empty.nearest_free_point(
            point=Point2Dimensional(-4.5, -0.5, reference_frame=table_world.root)
        )


# %% keeping clearance above and below obstacles


def test_free_space_from_world_keeps_the_given_height_clearance_off_obstacles():
    """
    Free space starts only the given height clearance above the top of an obstacle.
    """
    world = World()
    with world.modify_world():
        root_body = Body(name=PrefixedName(name="map"))
        world.add_kinematic_structure_entity(kinematic_structure_entity=root_body)
        box_body = Body(name=PrefixedName(name="box"))
        world.add_connection(
            connection=FixedConnection.create_with_dofs(
                world=world, parent=root_body, child=box_body
            )
        )
        box_body.collision.append(shape=Box(scale=Scale(x=1, y=1, z=1)))
    search_space = BoundingBoxCollection(
        shapes=[
            VolumetricBoundingBox(
                min_x=-2,
                max_x=2,
                min_y=-2,
                max_y=2,
                min_z=-1,
                max_z=2,
                origin=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=root_body
                ),
            )
        ],
        reference_frame=root_body,
    )
    height_clearance = 0.2

    graph_of_convex_sets = VolumetricGraphOfBoundingBoxes.free_space_from_world(
        world=world,
        search_space=search_space,
        obstacle_height_clearance=height_clearance,
    )

    box_top = 0.5
    within_the_clearance = Point3Dimensional(
        0, 0, box_top + height_clearance / 2, reference_frame=root_body
    )
    above_the_clearance = Point3Dimensional(
        0, 0, box_top + 2 * height_clearance, reference_frame=root_body
    )
    with pytest.raises(PointOccupiedError):
        graph_of_convex_sets.node_of_point(point=within_the_clearance)
    assert graph_of_convex_sets.node_of_point(point=above_the_clearance).contains(
        point=above_the_clearance
    )
