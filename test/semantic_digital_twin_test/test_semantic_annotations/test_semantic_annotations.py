"""
Tests of the semantic annotations of an environment and how they are found in a world.
"""

import logging
from uuid import UUID

import numpy as np

from krrood.adapters.json_serializer import from_json, to_json
from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.entity_query_language.explanation.explanation import explain_inference
from krrood.entity_query_language.factories import entity, variable, in_, inference, an
from krrood.entity_query_language.verbalization.pipeline import (
    verbalize_expression,
    VerbalizationPipeline,
)
from krrood.entity_query_language.verbalization.rendering.renderer import (
    HierarchicalRenderer,
)
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.predefined_maps.kitchen_environment import (
    KitchenEnvironment,
)
from semantic_digital_twin.reasoning.world_reasoner import WorldReasoner
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.robots.robot_parts import AbstractRobot, RobotKinematicChain
from semantic_digital_twin.semantic_annotations.mixins import IsPerceivable
from semantic_digital_twin.semantic_annotations.semantic_annotations import *
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Handle,
    Drawer,
    Door,
)
from semantic_digital_twin.testing import *
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
)
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

try:
    from krrood.ripple_down_rules.user_interface.gui import RDRCaseViewer
    from PyQt6.QtWidgets import QApplication
except ImportError as e:
    logging.debug(e)
    QApplication = None
    RDRCaseViewer = None

try:
    from semantic_digital_twin.reasoning.world_rdr import world_rdr
except ImportError:
    world_rdr = None


@dataclass(eq=False, kw_only=True)
class TestSemanticAnnotation(SemanticAnnotation):
    """
    A Generic semantic annotation for multiple bodies.
    """

    _private_entity: Optional[KinematicStructureEntity] = None
    public_entity: Optional[KinematicStructureEntity] = None
    _private_entity_list: list[KinematicStructureEntity] = field(default_factory=list)
    public_entity_list: list[KinematicStructureEntity] = field(default_factory=list)
    _private_annotation: Optional[SemanticAnnotation] = None
    public_annotation: Optional[SemanticAnnotation] = None
    _private_annotation_list: list[SemanticAnnotation] = field(default_factory=list)
    public_annotation_list: list[SemanticAnnotation] = field(default_factory=list)


@dataclass(eq=False, kw_only=True)
class AnnotationThatGainsEntities(SemanticAnnotation):
    """
    An annotation created over one body that gains more bodies afterwards.
    """

    body: KinematicStructureEntity
    """
    The body the annotation is created over.
    """

    gained_bodies: list[KinematicStructureEntity] = field(default_factory=list)
    """
    The bodies the annotation gains after it is created.
    """


@dataclass(eq=False, kw_only=True)
class AnnotationOverASetOfBodies(SemanticAnnotation):
    """
    An annotation created over a set of bodies, whose iteration order is not defined.
    """

    bodies_in_set: set[KinematicStructureEntity]
    """
    The bodies the annotation is created over.
    """


def test_aggregate_bodies(kitchen_world):
    """
    Tests that SemanticAnnotation.kinematic_structure_entities aggregates:

    -  public direct kinematic structure entity fields
    - public list fields containing kinematic structure entities
    - public nested semantic annotations' kinematic structure entities
    but nothing from private fields
    The exact order is not specified by the contract, so we check set membership.
    """
    # Arrange: pick some existing bodies from the world fixture
    b0, b1, b2, b3 = kitchen_world.bodies[:4]

    # Private values (should NOT appear)
    private_entity = b0
    private_entity_list = [b0]
    private_annotation = TestSemanticAnnotation(public_entity=b0)
    private_annotation_list = [TestSemanticAnnotation(public_entity=b0)]

    # Public values (should appear)
    public_entity = b1
    public_entity_list = [b2]
    public_annotation = TestSemanticAnnotation(public_entity=b3)
    public_annotation_list = [TestSemanticAnnotation(public_entity=b1)]

    ann = TestSemanticAnnotation(
        _private_entity=private_entity,
        public_entity=public_entity,
        _private_entity_list=private_entity_list,
        public_entity_list=public_entity_list,
        _private_annotation=private_annotation,
        public_annotation=public_annotation,
        _private_annotation_list=private_annotation_list,
        public_annotation_list=public_annotation_list,
    )

    # Act
    aggregated_list = ann.kinematic_structure_entities

    # Expected to include public direct entities and entities from public lists
    expected_present = [public_entity, *public_entity_list]

    # Nested public annotations contribute their own public_entity
    if isinstance(public_annotation, SemanticAnnotation):
        expected_present.extend(public_annotation.kinematic_structure_entities)
    for x in public_annotation_list:
        expected_present.extend(x.kinematic_structure_entities)

    # Expected to exclude any private contributions
    unexpected = [private_entity, *private_entity_list]
    if isinstance(private_annotation, SemanticAnnotation):
        unexpected.extend(private_annotation.kinematic_structure_entities)
    for x in private_annotation_list:
        unexpected.extend(x.kinematic_structure_entities)

    sorting_key = lambda kse: kse.id
    # Check all expected are present
    assert sorted(aggregated_list, key=sorting_key) == sorted(
        expected_present, key=sorting_key
    )
    # no unexpected item
    assert set(aggregated_list) == set(expected_present) - set(unexpected)


def test_has_root_kinematic_structure_entity_aggregate_bodies(kitchen_world):
    annotation = SemanticEnvironmentAnnotation(root=kitchen_world.root)
    with kitchen_world.modify_world():
        kitchen_world.add_semantic_annotation(semantic_annotation=annotation)

    assert (
        annotation.kinematic_structure_entities
        == kitchen_world.kinematic_structure_entities
    )


def test_build_bloated_obstacle_collection_includes_bloated_walls():
    """
    A wall passed as ``semantic_wall_annotation`` must contribute its own bounding box
    to the result, bloated by ``bloat_walls``, in addition to the plain obstacles.
    """
    world = World()
    root = Body(name=PrefixedName(name="root"))
    obstacle_body = Body(name=PrefixedName(name="obstacle"))
    wall_body = Body(name=PrefixedName(name="wall"))
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=root)
        world.add_connection(
            connection=FixedConnection.create_with_dofs(
                world=world,
                parent=root,
                child=obstacle_body,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=-2.0, y=0.0, z=0.0, reference_frame=root
                ),
            )
        )
        world.add_connection(
            connection=FixedConnection.create_with_dofs(
                world=world,
                parent=root,
                child=wall_body,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=2.0, y=0.0, z=0.0, reference_frame=root
                ),
            )
        )
        obstacle_body.collision.append(shape=Box(scale=Scale(x=0.2, y=0.2, z=0.2)))
        wall_body.collision.append(shape=Box(scale=Scale(x=0.2, y=2.0, z=0.2)))

    origin = HomogeneousTransformationMatrix3Dimensional(reference_frame=root)
    search_space = BoundingBoxCollection(
        shapes=[
            VolumetricBoundingBox(
                min_x=-5, min_y=-5, min_z=-5, max_x=5, max_y=5, max_z=5, origin=origin
            )
        ],
        reference_frame=root,
    )

    obstacle_annotation = SemanticEnvironmentAnnotation(
        root=obstacle_body, _world=world
    )
    wall_annotation = Wall(root=wall_body, _world=world)

    result = obstacle_annotation.build_bloated_obstacle_collection(
        search_space=search_space,
        semantic_wall_annotation=wall_annotation,
        bloat_walls=0.5,
    )

    assert len(result.bounding_boxes) == 2


def test_semantic_annotation_hash(apartment_world_copy):
    semantic_annotation1 = Handle(root=apartment_world_copy.bodies[0])
    semantic_annotation2 = Handle(root=apartment_world_copy.bodies[0])
    with apartment_world_copy.modify_world():
        apartment_world_copy.add_semantic_annotation(
            semantic_annotation=semantic_annotation1
        )
        apartment_world_copy.add_semantic_annotation(
            semantic_annotation=semantic_annotation2
        )

    # hash of semantic annotations should be based on their properties, not ids
    assert id(semantic_annotation1) != id(semantic_annotation2)
    assert hash(semantic_annotation1) == hash(semantic_annotation2)
    assert semantic_annotation1 == semantic_annotation2


def test_the_world_finds_the_annotation_equal_to_a_freshly_built_one(
    apartment_world_copy,
):
    """
    An annotation is identified by its type and what it refers to, so one built
    separately stands for the one the world already holds.
    """
    body = apartment_world_copy.bodies[0]
    held = Handle(root=body)
    with apartment_world_copy.modify_world():
        apartment_world_copy.add_semantic_annotation(semantic_annotation=held)

    assert (
        apartment_world_copy.get_semantic_annotation_equal_to(
            semantic_annotation=Handle(root=body)
        )
        is held
    )


def test_the_world_finds_no_annotation_equal_to_one_it_does_not_hold(
    apartment_world_copy,
):
    """
    Nothing is returned for an annotation the world has never been given.
    """
    assert (
        apartment_world_copy.get_semantic_annotation_equal_to(
            semantic_annotation=Handle(root=apartment_world_copy.bodies[1])
        )
        is None
    )


def test_handle_semantic_annotation_eql(apartment_world_copy):
    body = variable(type_=Body, domain=apartment_world_copy.bodies)
    query = an(
        entity(inference(Handle)(root=body)).where(
            in_("handle", body.name.name.lower())
        )
    )
    handles = list(query.evaluate())
    assert len(handles) > 0


@pytest.mark.skipif(world_rdr is None, reason="requires world_rdr")
def test_generated_semantic_annotations(kitchen_world):
    found_semantic_annotations = world_rdr.classify(kitchen_world)[
        "semantic_annotations"
    ]
    drawer_container_names = [
        v.root.name.name
        for v in found_semantic_annotations
        if isinstance(v, HasCaseAsRootBody)
    ]
    assert len(drawer_container_names) == 17


HANDLED_DRAWER_BODY_NAME = "cabinet5_drawer_top"
"""
A drawer of the apartment that carries a handle.

Named so that the explanation tests always explain the same rule, since a drawer with a
handle and one without are inferred by different rules.
"""


def inferred_handled_drawer(world) -> Drawer:
    """
    The drawer of :data:`HANDLED_DRAWER_BODY_NAME`, as the reasoner infers it.
    """
    return next(
        annotation
        for annotation in WorldReasoner(world=world).infer_semantic_annotations()
        if isinstance(annotation, Drawer)
        and annotation.root.name.name == HANDLED_DRAWER_BODY_NAME
    )


@pytest.mark.order("second_to_last")
def test_explain_inferred_semantic_annotations(apartment_world_copy):
    """
    The listing names the conditions that held, each comparison with the values it held
    for, and the rule's negated condition as the sentence it states.
    """
    drawer = inferred_handled_drawer(apartment_world_copy)
    explanation = explain_inference(drawer)
    assert explanation is not None
    assert isinstance(explanation.query_root, SymbolicExpression)
    drawer_body = drawer.root
    handle_body = drawer.handle.root
    assert explanation.get_satisfied_conditions_as_string() == (
        "ScrewAxisConnection.behaves_like_a_prismatic_connection"
        " (ScrewAxisConnection)"
        "\nAND HasCollisionGeometry (ScrewAxisConnection.child)"
        "\nAND the child of a ScrewAxisConnection is not part of a robot"
        f"\nAND ((FixedConnection.parent = {drawer_body!r}) == "
        f"(ScrewAxisConnection.child = {drawer_body!r}))"
        f"\nAND ((FixedConnection.child = {handle_body!r}) == "
        f"(Handle.root = {handle_body!r}))"
    )
    visualize = False
    if visualize:
        explanation.condition_graph().visualize(filename="drawer_explanation.pdf")


@pytest.mark.order("fourth_to_last")
def test_verbalize_query_that_inferred_semantic_annotations(apartment_world_copy):
    drawer = inferred_handled_drawer(apartment_world_copy)
    explanation = explain_inference(drawer)
    verbalization_paragraph = verbalize_expression(explanation.query_root)
    verbalization_hierarchical = VerbalizationPipeline(
        renderer=HierarchicalRenderer()
    ).verbalize(expression=explanation.query_root)
    assert verbalization_paragraph == (
        "If a ScrewAxisConnection has"
        " behaves_like_a_prismatic_connection,"
        " the child of the ScrewAxisConnection has collision geometry,"
        " the child of the ScrewAxisConnection is not part of a robot,"
        " the parent of a FixedConnection is the child of the ScrewAxisConnection,"
        " the child of the FixedConnection is the root of a Handle,"
        " then there's a Drawer whose root is the child of the ScrewAxisConnection,"
        " and whose handle is the Handle"
    )
    assert verbalization_hierarchical == (
        "If\n"
        "  - a ScrewAxisConnection has"
        " behaves_like_a_prismatic_connection\n"
        "  - the child of the ScrewAxisConnection has collision geometry\n"
        "  - the child of the ScrewAxisConnection is not part of a robot\n"
        "  - the parent of a FixedConnection is the child of the ScrewAxisConnection\n"
        "  - the child of the FixedConnection is the root of a Handle\n"
        "then\n"
        "  there's a Drawer\n"
        "    - whose root is the child of the ScrewAxisConnection\n"
        "    - whose handle is the Handle"
    )


def test_semantic_annotation_serialization_deserialization_once(apartment_world_copy):
    handle_body = apartment_world_copy.bodies[0]
    door_body = apartment_world_copy.bodies[1]

    handle = Handle(root=handle_body)
    door = Door(root=door_body, handle=handle)
    with apartment_world_copy.modify_world():
        apartment_world_copy.add_semantic_annotation(semantic_annotation=handle)
        apartment_world_copy.add_semantic_annotation(semantic_annotation=door)

    door_se = door.to_json()

    with apartment_world_copy.modify_world():
        apartment_world_copy.remove_semantic_annotation(semantic_annotation=door)

    tracker = WorldEntityWithIDKwargsTracker.from_world(world=apartment_world_copy)
    kwargs = tracker.create_kwargs()

    door_de = Door.from_json(data=door_se, **kwargs)

    assert type(door.handle) == type(door_de.handle)
    assert type(door.root) == type(door_de.root)


def test_minimal_robot_annotation(pr2_world_state_reset):
    urdf_path = "package://iai_pr2_description/robots/pr2_with_ft2_cableguide.xacro"
    world_copy = URDFParser.from_xacro(xacro_path=urdf_path).create_world()
    with world_copy.modify_world():
        MinimalRobot.from_world(world=world_copy)
        pr2_root = world_copy.root
        localization_body = Body(name=PrefixedName(name="odom_combined"))
        world_copy.add_kinematic_structure_entity(
            kinematic_structure_entity=localization_body
        )
        c_root_bf = OmniDrive.create_with_dofs(
            parent=localization_body, child=pr2_root, world=world_copy
        )
        world_copy.add_connection(connection=c_root_bf)

    robot = world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    pr2 = pr2_world_state_reset.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]
    assert len(robot.bodies) == len(pr2.bodies)
    assert len(robot.connections) == len(pr2.connections)


def test_kinematic_chain_with_root_equal_tip_has_no_connections():
    """
    A kinematic chain whose root is its tip has no connections.
    """

    @dataclass(eq=False, kw_only=True)
    class ReviewKinematicChain(RobotKinematicChain):
        """
        Minimal concrete RobotKinematicChain for chain tests.
        """

        def setup_hardware_interfaces(self):
            pass

        def setup_joint_states(self) -> list[JointState]:
            return []

        @classmethod
        def setup_default_configuration_in_world_below_robot_root(
            cls, robot_root: KinematicStructureEntity
        ):
            raise NotImplementedError

    world = World()
    root = Body(name=PrefixedName(name="root", prefix="review"))
    link = Body(name=PrefixedName(name="link", prefix="review"))
    collision = Box(
        scale=Scale(),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            reference_frame=link
        ),
    )
    link.collision = ShapeCollection(shapes=[collision], reference_frame=link)
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=root)
        world.add_kinematic_structure_entity(kinematic_structure_entity=link)
        joint = ScrewAxisConnection.create_with_dofs(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z(reference_frame=root)
            ),
            world=world,
            parent=root,
            child=link,
        )
        world.add_connection(connection=joint)
        chain = ReviewKinematicChain(
            name=PrefixedName(name="chain", prefix="review"), root=link, tip=link
        )
        world.add_semantic_annotation(semantic_annotation=chain)

    assert chain.connections == []


# %% combined mesh

CASE_SCALE = Scale(x=0.4, y=0.6, z=0.2)
"""
Extents of the drawer case used by the combined mesh tests.
"""

HANDLE_SCALE = Scale(x=0.02, y=0.1, z=0.02)
"""
Extents of the drawer handle used by the combined mesh tests.
"""

NEGLIGIBLE_SCALE = Scale(x=0.01, y=0.01, z=0.01)
"""
Extents of a box that stays below both thresholds of :meth:`Body.has_collision`.
"""

HANDLE_OFFSET_X = 0.25
"""
Distance along the case's x axis at which the handle sits while its joint is at zero.
"""

HANDLE_TRAVEL = 0.3
"""
Distance the handle is slid along the case's x axis.
"""


@dataclass(kw_only=True)
class DrawerWithSlidingHandle:
    """
    A drawer whose handle slides along the case's x axis, together with the world
    holding it and the connections needed to pose it.
    """

    world: World
    """
    The world holding the drawer.
    """

    drawer: Drawer
    """
    The drawer annotation under test.
    """

    base_connection: Connection6DoF
    """
    Connects the world root to the case, so the whole drawer can be moved.
    """

    handle_connection: ScrewAxisConnection
    """
    Connects the case to the handle body, so the handle can be moved within the drawer.
    """

    @classmethod
    def build(
        cls, *, case_collision: ShapeCollection, handle_collision: ShapeCollection
    ) -> Self:
        """
        :param case_collision: Collision geometry of the drawer case.
        :param handle_collision: Collision geometry of the handle.
        """
        world = World()
        root = Body(name=PrefixedName(name="root", prefix="combined_mesh"))
        case = Body(
            name=PrefixedName(name="case", prefix="combined_mesh"),
            collision=case_collision,
        )
        handle_body = Body(
            name=PrefixedName(name="handle", prefix="combined_mesh"),
            collision=handle_collision,
        )
        handle = Handle(root=handle_body)
        drawer = Drawer(root=case, handle=handle)
        with world.modify_world():
            world.add_kinematic_structure_entity(kinematic_structure_entity=root)
            world.add_kinematic_structure_entity(kinematic_structure_entity=case)
            world.add_kinematic_structure_entity(kinematic_structure_entity=handle_body)
            base_connection = Connection6DoF.create_with_dofs(
                world=world, parent=root, child=case
            )
            world.add_connection(connection=base_connection)
            handle_connection = ScrewAxisConnection.create_with_dofs(
                screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                    axis=Vector3Dimensional.X(reference_frame=case)
                ),
                world=world,
                parent=case,
                child=handle_body,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=HANDLE_OFFSET_X, reference_frame=case
                ),
            )
            world.add_connection(connection=handle_connection)
            world.add_semantic_annotation(semantic_annotation=handle)
            world.add_semantic_annotation(semantic_annotation=drawer)
        return cls(
            world=world,
            drawer=drawer,
            base_connection=base_connection,
            handle_connection=handle_connection,
        )

    @classmethod
    def with_boxes(cls) -> Self:
        """
        Builds the drawer with a case and a handle that both count as collidable.
        """
        return cls.build(
            case_collision=ShapeCollection(shapes=[Box(scale=CASE_SCALE)]),
            handle_collision=ShapeCollection(shapes=[Box(scale=HANDLE_SCALE)]),
        )

    def expected_bounds(self, *, handle_position: float) -> np.ndarray:
        """
        The bounds the combined mesh has while the handle joint sits at
        ``handle_position``, given that the case dominates the drawer in every direction
        but positive x.
        """
        return np.array(
            [
                [-CASE_SCALE.x / 2, -CASE_SCALE.y / 2, -CASE_SCALE.z / 2],
                [
                    HANDLE_OFFSET_X + handle_position + HANDLE_SCALE.x / 2,
                    CASE_SCALE.y / 2,
                    CASE_SCALE.z / 2,
                ],
            ]
        )

    def move_drawer(self, *, position: float):
        """
        Moves the whole drawer along the world root's x axis.
        """
        self.world.state[self.base_connection.x.id].position = position
        self.world.notify_state_change()

    def move_handle(self, *, position: float):
        """
        Slides the handle along the case's x axis.
        """
        self.world.state[self.handle_connection.dof.id].position = position
        self.world.notify_state_change()


def test_combined_mesh_merges_every_body_of_the_annotation():
    """
    The mesh spans the case and the handle, not just the root body.
    """
    setup = DrawerWithSlidingHandle.with_boxes()

    np.testing.assert_allclose(
        setup.drawer.combined_mesh.bounds, setup.expected_bounds(handle_position=0.0)
    )


def test_combined_mesh_is_expressed_in_the_root_frame():
    """
    Moving the whole drawer through the world leaves the mesh untouched, since it is
    expressed relative to the drawer's root body.
    """
    setup = DrawerWithSlidingHandle.with_boxes()

    setup.move_drawer(position=5.0)

    np.testing.assert_allclose(
        setup.drawer.combined_mesh.bounds, setup.expected_bounds(handle_position=0.0)
    )


def test_combined_mesh_follows_the_bodies_of_the_annotation():
    """
    The mesh is rebuilt on every access, so sliding the handle within the drawer moves
    the mesh with it.
    """
    setup = DrawerWithSlidingHandle.with_boxes()
    bounds_before = setup.drawer.combined_mesh.bounds

    setup.move_handle(position=HANDLE_TRAVEL)

    bounds_after = setup.drawer.combined_mesh.bounds
    np.testing.assert_allclose(bounds_after[0], bounds_before[0])
    np.testing.assert_allclose(bounds_after[1][0] - bounds_before[1][0], HANDLE_TRAVEL)


def test_combined_mesh_skips_bodies_without_collision():
    """
    A body too small to count as collidable contributes nothing to the mesh.
    """
    setup = DrawerWithSlidingHandle.build(
        case_collision=ShapeCollection(shapes=[Box(scale=CASE_SCALE)]),
        handle_collision=ShapeCollection(shapes=[Box(scale=NEGLIGIBLE_SCALE)]),
    )
    assert not setup.drawer.handle.root.has_collision()

    np.testing.assert_allclose(
        setup.drawer.combined_mesh.bounds, setup.drawer.root.combined_mesh.bounds
    )


def test_combined_mesh_is_empty_without_collision_geometry():
    """
    An annotation without any collidable body yields an empty mesh, as an empty
    :class:`ShapeCollection` does.
    """
    setup = DrawerWithSlidingHandle.build(
        case_collision=ShapeCollection(), handle_collision=ShapeCollection()
    )

    assert len(setup.drawer.combined_mesh.vertices) == 0


# %% joints of openable parts
# A door or drawer built with semdt hangs straight from its whole on the active
# connection that moves it, even when its origin sits away from the hinge.


@pytest.fixture
def kitchen_environment_world() -> World:
    return KitchenEnvironment().create_world()


def test_door_joint_is_the_revolute_connection_it_hangs_from_its_whole_on(
    kitchen_environment_world,
):
    refrigerator = kitchen_environment_world.get_semantic_annotation_by_name(
        name="refrigerator"
    )
    fridge_door = kitchen_environment_world.get_semantic_annotation_by_name(
        name="fridge_door"
    )

    assert fridge_door.movable_joint is fridge_door.root.parent_connection
    assert fridge_door.movable_joint.behaves_like_a_revolute_connection
    assert fridge_door.movable_joint.parent is refrigerator.root


def test_drawer_joint_is_the_prismatic_connection_it_hangs_from_its_whole_on(
    kitchen_environment_world,
):
    drawer = kitchen_environment_world.get_semantic_annotation_by_name(
        name="counter_drawer_0"
    )

    assert drawer.movable_joint is drawer.root.parent_connection
    assert drawer.movable_joint.behaves_like_a_prismatic_connection


def test_a_drawer_built_with_rails_reports_how_far_it_stands_open(
    kitchen_environment_world,
):
    drawer = kitchen_environment_world.get_semantic_annotation_by_name(
        name="counter_drawer_0"
    )
    limits = drawer.movable_joint.dof.limits

    drawer.movable_joint.position = limits.lower.position
    kitchen_environment_world.notify_state_change()
    assert drawer.opening_ratio == 0

    drawer.movable_joint.position = limits.upper.position
    kitchen_environment_world.notify_state_change()
    assert drawer.opening_ratio == 1


def test_every_kitchen_drawer_stands_closed_at_the_lower_limit_of_its_rails(
    kitchen_environment_world,
):
    drawers = kitchen_environment_world.get_semantic_annotations_by_type(
        semantic_annotation_type=Drawer
    )
    assert drawers

    for drawer in drawers:
        drawer.movable_joint.position = drawer.movable_joint.dof.limits.lower.position
    kitchen_environment_world.notify_state_change()

    assert [drawer.opening_ratio for drawer in drawers] == [0] * len(drawers)


# %% perceived objects


def test_unknown_object_keeps_its_class_label_when_sent_to_another_process():
    """
    A perceived object keeps its class label through serialization to another process.
    """
    world = World()
    body = Body(name=PrefixedName(name="unknown_object"))
    with world.modify_world():
        world.add_body(body=body)
        unknown_object = UnknownObject(root=body, class_label="fork")
        world.add_semantic_annotation(semantic_annotation=unknown_object)
    tracker = WorldEntityWithIDKwargsTracker.from_world(world=world)

    received = from_json(to_json(unknown_object), **tracker.create_kwargs())

    assert type(received) is UnknownObject
    assert received.root is body
    assert received.class_label == unknown_object.class_label


def test_human_is_found_among_the_perceivable_objects_with_its_class_label():
    """
    A human is a perceivable object and keeps its class label.
    """
    world = World()
    body = Body(name=PrefixedName(name="human"))
    with world.modify_world():
        world.add_body(body=body)
        human = Human(root=body, class_label="person")
        world.add_semantic_annotation(semantic_annotation=human)

    assert world.get_semantic_annotations_by_type(
        semantic_annotation_type=IsPerceivable
    ) == [human]
    assert human.class_label == "person"


# %% identity


def test_annotations_over_different_annotations_are_not_equal():
    """
    An annotation is identified by the annotations its required fields hold as well as
    by the bodies they hold.
    """
    doors = [
        Door(root=Body(name=PrefixedName(name=f"door_{index}"))) for index in range(3)
    ]

    assert DoubleDoor(door_0=doors[0], door_1=doors[1]) != DoubleDoor(
        door_0=doors[0], door_1=doors[2]
    )


def test_the_world_finds_the_double_door_over_the_same_doors():
    """
    A world holding two double doors finds the one over the same doors as a freshly
    built double door.
    """
    world = World.create_with_root_body(root_body_name="root")
    with world.modify_world():
        doors = [
            Door.create_with_new_body_in_world(name=f"door_{index}", world=world)
            for index in range(4)
        ]
        first = DoubleDoor(door_0=doors[0], door_1=doors[1])
        second = DoubleDoor(door_0=doors[2], door_1=doors[3])
        world.add_semantic_annotation(semantic_annotation=first)
        world.add_semantic_annotation(semantic_annotation=second)

    assert (
        world.get_semantic_annotation_equal_to(
            semantic_annotation=DoubleDoor(door_0=doors[2], door_1=doors[3])
        )
        is second
    )


def test_an_annotation_stays_the_same_annotation_when_it_gains_entities():
    """
    Entities an annotation gains in a field with a default change neither what it equals
    nor its hash.
    """
    body = Body(name=PrefixedName(name="body"))
    annotation = AnnotationThatGainsEntities(body=body)
    hash_before = hash(annotation)

    annotation.gained_bodies.append(Body(name=PrefixedName(name="gained_body")))

    assert annotation == AnnotationThatGainsEntities(body=body)
    assert hash(annotation) == hash_before


def test_an_annotation_that_no_required_field_identifies_equals_only_itself():
    """
    Two beds, which have no required fields, are different beds.
    """
    bed = Bed()

    assert bed == bed
    assert bed != Bed()


def test_annotations_over_the_same_set_are_equal_whatever_its_iteration_order():
    """
    Two annotations over sets of the same bodies are equal and hash alike, even when the
    sets iterate their bodies in different orders.
    """
    # The hashes of these ids share a slot in a small set, so insertion order decides
    # the iteration order.
    first = Body(name=PrefixedName(name="first"), id=UUID(int=1))
    second = Body(name=PrefixedName(name="second"), id=UUID(int=9))
    set_in_insertion_order = {first, second}
    set_in_reverse_order = {second, first}
    assert list(set_in_insertion_order) != list(set_in_reverse_order)

    annotation = AnnotationOverASetOfBodies(bodies_in_set=set_in_insertion_order)
    other = AnnotationOverASetOfBodies(bodies_in_set=set_in_reverse_order)

    assert annotation == other
    assert hash(annotation) == hash(other)
