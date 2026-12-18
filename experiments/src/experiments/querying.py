"""
Queries about a robot's past execution behaviour, expressed in the KRROOD Entity Query
Language.

The plan mirrors the structure of the bullet-world demo
(coraplex/demos/coraplex_bullet_world_demo/demo.py): a PR2 parks its arms, raises its
torso, then transports three objects (milk, bowl, spoon) to a table.

Each :class:`BehaviourQuery` pairs a natural-language question with the EQL object that
answers it. :func:`run_experiment` evaluates all queries against a completed plan execution
and returns an :class:`~experiments.experiment_definitions.ExperimentsTable` suitable for
scientific reporting.

Run with (the ``experiments`` package must be importable)::

    python -m experiments.querying

.. note::
    This module deliberately does not use ``from __future__ import annotations``: the
    :class:`~experiments.experiment_definitions.ExperimentResult` introspector requires
    dataclass field annotations to be real classes rather than strings.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing_extensions import Any

import krrood.entity_query_language.factories as eql
from cramph.data_types import LifeCycleValue
from coraplex.plans.failures import PlanFailure
from coraplex.robot_plans.actions.base import Action
from cramph.composites import Sequence, StatementNode, TryInOrder
from cramph.node import StatechartNode
from coraplex.robot_plans.actions.composite.transporting import TransportAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from coraplex.testing import setup_world
from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood.ormatic.eql_interface import eql_to_sql
from krrood.ormatic.utils import create_engine, drop_database
from semantic_digital_twin.adapters.mesh import STLParser
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.reasoning.world_reasoner import WorldReasoner
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Drawer,
    Handle,
    Milk,
    Spoon,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_modification import (
    WorldModelModificationBlock,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from experiments.experiment_definitions import (
    ExperimentResult,
    ExperimentsTable,
    TypstRenderer,
)
from cramph.threaded_nodes import FunctionCall
from coraplex.plans.context_extensions import RobotAccess
from cramph.context import StatechartContext
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from cramph.statechart import Statechart

_DATABASE_PATH = Path(__file__).parent / "querying.db"


@dataclass(kw_only=True)
class BehaviourQuery:
    """
    A natural-language question paired with the EQL query that answers it.
    """

    question: str
    """
    The natural-language question posed to the robot.
    """

    query: Any
    """
    The EQL expression whose evaluation answers the question.
    """

    def evaluate(self) -> Any:
        """
        Evaluate the EQL query and return its raw result.

        :return: Whatever the EQL engine yields for this query.
        """
        return self.query.evaluate()

    def __repr__(self) -> str:
        return f"BehaviourQuery({self.question!r})"


@dataclass(kw_only=True)
class BehaviourQueryResult(ExperimentResult):
    """
    One row of the behaviour-query experiment table.

    Each row evaluates one query both via in-memory EQL and via SQL so the two
    approaches can be compared side-by-side.  Untranslatable SQL queries report ``-1`` /
    ``-1.0`` sentinel values.
    """

    question: str
    """
    The natural-language question posed to the robot.
    """

    eql_number_of_results: int
    """
    Number of results from in-memory EQL evaluation, or -1 on error.
    """

    eql_duration_ms: float
    """
    Wall-clock time in milliseconds for in-memory EQL evaluation.
    """

    sql_translation_duration_ms: float
    """
    Wall-clock time in milliseconds for EQL-to-SQL translation, or -1.0 on failure.
    """

    sql_number_of_results: int
    """
    Number of results returned by the SQL query, or -1 on error.
    """

    sql_execution_duration_ms: float
    """
    Wall-clock time in milliseconds for SQL execution against the database, or
    -1.0 on failure.
    """


def build_executor() -> KinematicallySimulatedPlanExecutor:
    """
    Set up the bullet-world scene the plan runs in.

    The scene mirrors ``coraplex/demos/coraplex_bullet_world_demo/demo.py`` exactly.

    :return: The executor running plans of the PR2 in the scene.
    """
    world = setup_world()

    spoon = STLParser(
        file_path="package://iai_objects/objects/spoon.stl"
    ).create_world()
    bowl = STLParser(file_path="package://iai_objects/objects/bowl.stl").create_world()

    with world.modify_world():
        world.merge_world_at_pose(
            other=bowl,
            pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                pos_x=2.4, pos_y=2.2, pos_z=1, reference_frame=world.root
            ),
        )
        connection = FixedConnection(
            parent=world.get_body_by_name(name="cabinet10_drawer_top"),
            child=spoon.root,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=-0.05, y=-0.05, z=0
            ),
        )
        world.merge_world(other=spoon, root_connection=connection)

    try:
        import rclpy

        rclpy.init()
        from semantic_digital_twin.adapters.ros.visualization.viz_marker import (
            VizMarkerPublisher,
        )

        ros_node = rclpy.create_node("viz_marker")
        VizMarkerPublisher(_world=world, node=ros_node)
    except ImportError:
        ros_node = None

    pr2 = PR2.from_world(world=world)
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext.with_extensions(
            world=world, extensions=[RobotAccess(robot=pr2)]
        ),
        ros_node=ros_node,
    )

    with world.modify_world():
        world_reasoner = WorldReasoner(world=world)
        world_reasoner.reason()
        bowl_annotation = Bowl(root=world.get_body_by_name(name="bowl.stl"))
        spoon_annotation = Spoon(root=world.get_body_by_name(name="spoon.stl"))
        world.add_semantic_annotations(
            semantic_annotations=[bowl_annotation, spoon_annotation]
        )
        world.add_semantic_annotation_recursively(
            semantic_annotation=Drawer(
                root=world.get_body_by_name(name="cabinet10_drawer_top"),
                handle=Handle(root=world.get_body_by_name(name="handle_cab10_t")),
            )
        )

    return executor


def build_plan(executor: KinematicallySimulatedPlanExecutor) -> StatechartNode:
    """
    Execute the plan in simulation and return it, completed.

    The action sequence mirrors ``coraplex/demos/coraplex_bullet_world_demo/demo.py``
    exactly: the PR2 parks its arms, raises its torso, then transports milk, bowl, and
    spoon to the dining table.

    :param executor: The executor running the plan.
    :return: The fully executed plan, ready for EQL queries.
    """
    world = executor.context.world
    pr2 = executor.context.require_extension(extension_type=RobotAccess).robot

    def _failing_step():
        raise PlanFailure()

    root = Sequence(
        nodes=[
            ParkArmsAction(arms=pr2.all_arms),
            MoveTorsoAction(torso_state=TorsoState.HIGH),
            TryInOrder(
                nodes=[
                    FunctionCall(function=_failing_step, failure_types=(PlanFailure,)),
                    TransportAction.from_graspable_by_closest_grasps(
                        graspable=world.get_semantic_annotations_by_type(
                            semantic_annotation_type=Milk
                        )[0],
                        goal_pose=Pose3Dimensional.from_xyz_rpy(
                            x=4.9, y=3.3, z=0.8, yaw=1.57, reference_frame=world.root
                        ),
                        arm=pr2.left_arm,
                        context=executor.context,
                    ),
                ]
            ),
            TransportAction.from_graspable_by_closest_grasps(
                graspable=world.get_semantic_annotations_by_type(
                    semantic_annotation_type=Bowl
                )[0],
                goal_pose=Pose3Dimensional.from_xyz_rpy(
                    x=5.0, y=3.3, z=0.75, yaw=1.57, reference_frame=world.root
                ),
                arm=pr2.left_arm,
                context=executor.context,
            ),
            TransportAction.from_graspable_by_closest_grasps(
                graspable=world.get_semantic_annotations_by_type(
                    semantic_annotation_type=Spoon
                )[0],
                goal_pose=Pose3Dimensional.from_xyz_rpy(
                    x=5.1, y=3.3, z=0.75, yaw=1.57, reference_frame=world.root
                ),
                arm=pr2.left_arm,
                context=executor.context,
            ),
        ]
    )

    statechart = Statechart(context=executor.context)
    statechart.add_node(node=root)
    executor.compile(statechart=statechart)
    executor.execute()

    return root


def _nodes_of(plan: StatechartNode) -> list[StatechartNode]:
    """
    :return: Every node the performed plan ran, its root first.
    """
    return [plan, *plan.descendants]


def _q_what_did_you_do(plan: StatechartNode) -> BehaviourQuery:
    """
    :return: The query answering the question it carries.
    """
    n = eql.variable(Action, domain=_nodes_of(plan))
    return BehaviourQuery(
        question="What did you just do?",
        query=eql.an(
            eql.entity(n).where(n.life_cycle_state == LifeCycleValue.SUCCEEDED)
        ).ordered_by(
            variable=n.start_time,
            descending=False,
        ),
    )


def _q_walk_through_in_order(plan: StatechartNode) -> BehaviourQuery:
    """
    :return: The query answering the question it carries.
    """
    n = eql.variable(StatechartNode, domain=_nodes_of(plan))
    return BehaviourQuery(
        question="Walk me through what you did in order.",
        query=eql.an(
            eql.entity(n).where(n.life_cycle_state == LifeCycleValue.SUCCEEDED)
        ).ordered_by(variable=n.start_time),
    )


def _q_total_duration(plan: StatechartNode) -> BehaviourQuery:
    """
    :return: The query answering the question it carries.
    """
    n = eql.variable(Action, domain=_nodes_of(plan))
    return BehaviourQuery(
        question="How long did the whole task take?",
        query=eql.set_of(
            min_start := eql.min(n.start_time),
            max_end := eql.max(n.end_time),
        ).where(n.start_time != None, n.end_time != None),  # noqa: E711
    )


def _q_duration_per_step(plan: StatechartNode) -> BehaviourQuery:
    """
    :return: The query answering the question it carries.
    """
    n = eql.variable(StatechartNode, domain=_nodes_of(plan))
    return BehaviourQuery(
        question="How long did each step take?",
        query=eql.an(eql.entity(n).where(n.end_time != None)).ordered_by(  # noqa: E711
            variable=n.start_time
        ),
    )


def _q_did_anything_go_wrong(plan: StatechartNode) -> BehaviourQuery:
    """
    :return: The query answering the question it carries.
    """
    n = eql.variable(StatechartNode, domain=_nodes_of(plan))
    return BehaviourQuery(
        question="Did anything go wrong?",
        query=eql.an(eql.entity(n).where(n.life_cycle_state == LifeCycleValue.FAILED)),
    )


def _q_why_did_you_fail(plan: StatechartNode) -> BehaviourQuery:
    """
    :return: The query answering the question it carries.
    """
    n = eql.variable(StatementNode, domain=_nodes_of(plan))
    return BehaviourQuery(
        question="Why did you fail at that step?",
        query=eql.an(eql.entity(n.failure_reasons)),
    )


def _q_how_many_retries(plan: StatechartNode) -> BehaviourQuery:
    """
    :return: The query answering the question it carries.
    """
    n = eql.variable(StatechartNode, domain=_nodes_of(plan))
    return BehaviourQuery(
        question="How many times did you retry before giving up?",
        query=(
            eql.set_of(c := eql.count_all()).where(
                n.life_cycle_state == LifeCycleValue.FAILED
            )
        ),
    )


def _q_which_fallback(plan: StatechartNode) -> BehaviourQuery:
    """
    :return: The query answering the question it carries.
    """
    n = eql.variable(StatechartNode, domain=_nodes_of(plan))
    s = eql.variable(StatechartNode, domain=n.left_siblings)
    return BehaviourQuery(
        question="Which fallback did you end up using?",
        query=eql.an(
            eql.entity(n).where(
                n.life_cycle_state == LifeCycleValue.SUCCEEDED,
                eql.exists(s, s.life_cycle_state == LifeCycleValue.FAILED),
            )
        ),
    )


def _q_longest_step(plan: StatechartNode) -> BehaviourQuery:
    """
    :return: The query answering the question it carries.
    """
    n = eql.variable(Action, domain=_nodes_of(plan))

    return BehaviourQuery(
        question="Which step took the longest?",
        query=eql.an(eql.entity(n).where(n.end_time != None))  # noqa: E711
        .ordered_by(variable=n.end_time, descending=True)
        .limit(n=1),
    )


def _q_status_breakdown(plan: StatechartNode) -> BehaviourQuery:
    """
    :return: The query answering the question it carries.
    """
    n = eql.variable(StatechartNode, domain=_nodes_of(plan))
    return BehaviourQuery(
        question="Were all subtasks successful, or did some fail?",
        query=(
            eql.set_of(status := n.life_cycle_state, c := eql.count(n))
            .grouped_by(status)
            .ordered_by(variable=c, descending=True)
        ),
    )


def _q_world_modifications(world: World) -> BehaviourQuery:
    """
    :return: The query answering the question it carries.
    """
    m = eql.variable(WorldModelModificationBlock, domain=world.modification_history)
    return BehaviourQuery(
        question="What world modifications were made?",
        query=eql.an(eql.entity(m)),
    )


def _q_world_state_at_end(world: World) -> BehaviourQuery:
    """
    :return: The query answering the question it carries.
    """
    n = eql.variable(World, domain=[world])
    return BehaviourQuery(
        question="What was the state of the world when you finished?",
        query=eql.an(eql.entity(n.state)),
    )


def build_queries(plan: StatechartNode, world: World) -> list[BehaviourQuery]:
    """
    Construct all behaviour queries for a completed plan execution.

    :param plan: The plan whose execution history the queries will inspect.
    :param world: The world the plan was executed in.
    :return: All behaviour queries, in presentation order.
    """
    return [
        _q_what_did_you_do(plan),
        _q_walk_through_in_order(plan),
        _q_total_duration(plan),
        _q_duration_per_step(plan),
        _q_did_anything_go_wrong(plan),
        _q_why_did_you_fail(plan),
        _q_how_many_retries(plan),
        _q_which_fallback(plan),
        _q_longest_step(plan),
        _q_status_breakdown(plan),
        _q_world_modifications(world),
        _q_world_state_at_end(world),
    ]


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------


def _count_results(raw: Any) -> int:
    """
    Count the number of results returned by an EQL evaluation.

    :param raw: The raw value returned by ``BehaviourQuery.evaluate()``.
    :return: Number of items for iterable results, 1 for a single value, 0 for ``None``.
    """
    if raw is None:
        return 0
    if hasattr(raw, "__iter__"):
        return len(list(raw))
    return 1


def run_experiment(
    plan: StatechartNode, world: World, session: Session
) -> ExperimentsTable:
    """
    Evaluate all behaviour queries both via in-memory EQL and via SQL, collecting
    timings and result counts for each approach in a single row per query.

    EQL or SQL failures are recorded as ``-1`` / ``-1.0`` sentinels so a single failing
    query does not abort the experiment.

    :param plan: The fully executed plan to query.
    :param world: The world the plan was executed in.
    :param session: An open SQLAlchemy session connected to the persisted plan database.
    :return: A table with one :class:`BehaviourQueryResult` row per query.
    """
    rows: list[BehaviourQueryResult] = []
    for query in build_queries(plan, world):
        # EQL evaluation
        t0 = time.perf_counter()
        try:
            eql_count = _count_results(query.evaluate())
        except Exception:
            eql_count = -1
        eql_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        # SQL translation
        t0 = time.perf_counter()
        try:
            translator = eql_to_sql(query.query, session)
            sql_translation_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        except Exception:
            rows.append(
                BehaviourQueryResult(
                    question=query.question,
                    eql_number_of_results=eql_count,
                    eql_duration_ms=eql_ms,
                    sql_translation_duration_ms=-1.0,
                    sql_execution_duration_ms=-1.0,
                    sql_number_of_results=-1,
                )
            )
            continue

        # SQL execution
        t0 = time.perf_counter()
        try:
            sql_count = _count_results(translator.evaluate())
        except Exception:
            sql_count = -1
        sql_execution_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        rows.append(
            BehaviourQueryResult(
                question=query.question,
                eql_number_of_results=eql_count,
                eql_duration_ms=eql_ms,
                sql_translation_duration_ms=sql_translation_ms,
                sql_execution_duration_ms=sql_execution_ms,
                sql_number_of_results=sql_count,
            )
        )
    return ExperimentsTable(experiments=rows)


# ---------------------------------------------------------------------------
# Database serialization
# ---------------------------------------------------------------------------


def persist_plan(plan: StatechartNode) -> tuple[Session, Engine]:
    """
    Serialise *plan* to a SQLite database at :data:`_DATABASE_PATH` via ORMatic.

    Any pre-existing database is dropped first so each run starts from a clean slate.
    Returns the open session and engine so the caller can run SQL queries against the
    same database and close them when done.

    :param plan: The fully executed plan to persist.
    :return: Tuple of ``(session, engine)`` pointing at the populated database.
    """
    from coraplex.orm.ormatic_interface import Base

    engine = create_engine(f"sqlite:///{_DATABASE_PATH}")
    drop_database(engine)
    Base.metadata.create_all(bind=engine)

    dao = to_data_access_object(source_object=plan)

    session = sessionmaker(engine)()
    session.add(dao)
    session.commit()
    print(f"Plan persisted to {_DATABASE_PATH} with database_id={dao.database_id}")
    return session, engine


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """
    Run the bullet-world plan, persist it to a database, evaluate all behaviour queries
    both via EQL and via SQL, and print the combined result table.
    """
    executor = build_executor()
    plan = build_plan(executor)
    session, engine = persist_plan(plan)
    try:
        table = run_experiment(plan, executor.context.world, session)
    finally:
        session.close()
        engine.dispose()

    print(TypstRenderer(experiments_table=table).render_table())


if __name__ == "__main__":
    main()
