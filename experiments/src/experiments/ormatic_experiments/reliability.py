"""
This module provides functionality to build an HSRB robot world, create robot action
plans, execute plans in a simulated environment, and measure the performance of data
operations, such as serialization and database storage.

It includes tools for running experiments to evaluate the reliability and performance of
robotic action plans and data operations.
"""

import time
from copy import deepcopy
from dataclasses import dataclass

import plotly.graph_objects as go
import tqdm
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from cramph.context import ContextExtension, StatechartContext
from cramph.statechart import Statechart
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from experiments.experiment_definitions import (
    ExperimentResult,
    ExperimentsTable,
    MeanAndStandardDeviation,
    TypstRenderer,
)
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.entity_query_language.factories import a, an
from krrood.ormatic.data_access_objects.relationship_loading import selectin_loading
from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood.ormatic.utils import create_engine, drop_database
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.hsrb import HSRB
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    OmniDrive,
)
from semantic_digital_twin.world_description.world_entity import Body
from cramph.composites import Sequence, StatementNode

_APARTMENT_URDF = "package://iai_apartment/urdf/apartment.urdf"


def _build_hsrb_world() -> World:
    """
    :return: A world of the HSRB below ``map`` and ``odom_combined``, its base moved by
        an omnidirectional drive whose degrees of freedom have a hardware interface.
    """
    urdf_parser = URDFParser.from_file(file_path=HSRB.get_ros_file_path())
    world = urdf_parser.create_world()
    HSRB.from_world(world=world)

    with world.modify_world():
        old_root = world.root
        map_body = Body(name=PrefixedName(name="map"))
        odom = Body(name=PrefixedName(name="odom_combined"))
        map_C_odom = Connection6DoF.create_with_dofs(
            world=world, parent=map_body, child=odom
        )
        world.add_connection(connection=map_C_odom)
        drive = OmniDrive.create_with_dofs(parent=odom, child=old_root, world=world)
        world.add_connection(connection=drive)
        world.set_dofs_has_hardware_interface(dofs=drive.active_dofs, value=True)

    return world


def build_cram_world():
    """
    Build an HSRB+apartment world and return ``(world, hsrb, extensions)``, the
    extensions being what its plans read from their context.
    """
    hsrb_world = _build_hsrb_world()
    apartment = URDFParser.from_file(file_path=_APARTMENT_URDF).create_world()
    hsrb_world.merge_world(other=apartment)
    hsrb_world.get_body_by_name(
        name="base_footprint"
    ).parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.3, y=2, z=0)
    )
    hsrb = hsrb_world.get_semantic_annotations_by_type(semantic_annotation_type=HSRB)[0]
    extensions = [
        RobotAccess(robot=hsrb),
        StatementGrounding(query_backend=ProbabilisticBackend()),
    ]
    return hsrb_world, hsrb, extensions


def _random_navigate_action(world: World):
    """
    Return an underspecified :class:`NavigateAction` with randomised pose.
    """
    action = a(NavigateAction)(
        planar_goal_pose=a(Pose2Dimensional.from_xy_yaw)(reference_frame=world.root),
    )
    action.limit(n=10)
    return action


def create_plan(world: World, n_actions: int) -> Sequence:
    """
    Create a sequential plan with *n_actions* random :class:`NavigateAction` instances.
    """
    return Sequence(
        nodes=[
            StatementNode(statement=_random_navigate_action(world))
            for _ in range(n_actions)
        ]
    )


@dataclass(kw_only=True)
class ORMaticReliabilityExperimentResult(ExperimentResult):
    """
    Raw timings from a single plan-creation, execution and DB-write cycle.
    """

    plan_size: int
    """
    Number of actions in the plan.
    """

    world_building_duration: float
    """
    Seconds to build the PR2+apartment world.
    """

    plan_execution_duration: float
    """
    Seconds to execute the plan with a simulated executor.
    """

    to_data_access_object_duration: float
    """
    Seconds for to_data_access_object() to serialise the plan to a DAO.
    """

    writing_to_database_duration: float
    """
    Combined seconds for session.add(dao) + session.commit().
    """

    reading_from_database_duration: float
    """
    Seconds for reading the stored plan back with session.scalars(...).one().
    """

    reconstruction_duration: float
    """
    Seconds for fetched_plan.from_data_access_object().
    """


@dataclass(kw_only=True)
class ORMaticReliabilityAggregateResult(ExperimentResult):
    """
    Aggregated timings across multiple reliability experiment runs.
    """

    plan_size: int
    """
    Number of actions in each plan in this aggregate.
    """

    world_building_duration: MeanAndStandardDeviation
    """
    Mean and standard deviation of world-building time across runs (seconds).
    """

    plan_execution_duration: MeanAndStandardDeviation
    """
    Mean and standard deviation of plan execution time in simulation (seconds).
    """

    to_data_access_object_duration: MeanAndStandardDeviation
    """
    Mean and standard deviation of to_data_access_object() serialisation time (seconds).
    """

    writing_to_database_duration: MeanAndStandardDeviation
    """
    Mean and standard deviation of session.add() + session.commit() time (seconds).
    """

    reading_from_database_duration: MeanAndStandardDeviation
    """
    Mean and standard deviation of the time reading the stored plan back (seconds).
    """

    reconstruction_duration: MeanAndStandardDeviation
    """
    Mean and standard deviation of from_data_access_object() reconstruction time
    (seconds).
    """


def reliability_experiment(
    plan_size: int,
    world: World,
    extensions: list[ContextExtension],
    world_building_duration: float,
) -> ORMaticReliabilityExperimentResult:
    """
    Run a single reliability iteration: create and execute a plan, then write it to an
    in-memory SQLite database, measuring each phase separately.

    :param plan_size: Number of actions to include in the random plan.
    :param world: The pre-built world to create the plan in.
    :param extensions: What the plan reads from its context.
    :param world_building_duration: Pre-measured world building time (s).
    :return: Timing breakdown for this single run.
    """
    from coraplex.orm.ormatic_interface import Base
    from cramph.orm.ormatic_interface import SequenceDAO

    plan = create_plan(world, plan_size)

    t0 = time.perf_counter()
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext.with_extensions(world=world, extensions=extensions)
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=plan)
    executor.compile(statechart=statechart)
    executor.execute()
    plan_execution_duration = time.perf_counter() - t0

    t0 = time.perf_counter()
    dao = to_data_access_object(source_object=plan)
    to_data_access_object_duration = time.perf_counter() - t0

    engine = create_engine("sqlite:///:memory:")
    session = sessionmaker(engine)()
    Base.metadata.create_all(bind=session.bind)

    t0 = time.perf_counter()
    session.add(dao)
    session.commit()
    writing_to_database_duration = time.perf_counter() - t0

    with selectin_loading(session):
        t0 = time.perf_counter()
        fetched = session.scalars(
            select(SequenceDAO).where(SequenceDAO.database_id == dao.database_id)
        ).one()
        reading_from_database_duration = time.perf_counter() - t0

        t0 = time.perf_counter()
        fetched.from_data_access_object()
        reconstruction_duration = time.perf_counter() - t0

    drop_database(session.bind)
    session.close()
    engine.dispose()

    return ORMaticReliabilityExperimentResult(
        plan_size=plan_size,
        world_building_duration=round(world_building_duration, 3),
        plan_execution_duration=round(plan_execution_duration, 3),
        to_data_access_object_duration=round(to_data_access_object_duration, 3),
        writing_to_database_duration=round(writing_to_database_duration, 3),
        reading_from_database_duration=round(reading_from_database_duration, 3),
        reconstruction_duration=round(reconstruction_duration, 3),
    )


def run_reliability_experiment(
    plan_size: int,
    iterations: int = 10,
) -> tuple[ORMaticReliabilityAggregateResult, list[ORMaticReliabilityExperimentResult]]:
    """
    Run *iterations* reliability experiment cycles for plans of *plan_size* actions and
    aggregate the results.

    The world is rebuilt from scratch on every iteration so that
    ``world_building_duration`` is measured repeatedly and yields a meaningful
    mean and standard deviation.

    :param plan_size: Number of actions per plan.
    :param iterations: Number of independent iterations to aggregate.
    :return: Tuple of (aggregate result, raw per-iteration results).
    """
    raw = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        world, _, extensions = build_cram_world()
        world_building_duration = time.perf_counter() - t0

        result = reliability_experiment(
            plan_size, world, extensions, world_building_duration
        )
        raw.append(result)

    aggregate = ORMaticReliabilityAggregateResult(
        plan_size=plan_size,
        world_building_duration=MeanAndStandardDeviation.from_measurements(
            measurements=[r.world_building_duration for r in raw]
        ),
        plan_execution_duration=MeanAndStandardDeviation.from_measurements(
            measurements=[r.plan_execution_duration for r in raw]
        ),
        to_data_access_object_duration=MeanAndStandardDeviation.from_measurements(
            measurements=[r.to_data_access_object_duration for r in raw]
        ),
        writing_to_database_duration=MeanAndStandardDeviation.from_measurements(
            measurements=[r.writing_to_database_duration for r in raw]
        ),
        reading_from_database_duration=MeanAndStandardDeviation.from_measurements(
            measurements=[r.reading_from_database_duration for r in raw]
        ),
        reconstruction_duration=MeanAndStandardDeviation.from_measurements(
            measurements=[r.reconstruction_duration for r in raw]
        ),
    )
    return aggregate, raw


def plot_reliability(
    raw_results: list[ORMaticReliabilityExperimentResult],
) -> go.Figure:
    """
    Produce a grouped violin plot of plan size vs duration for each timing phase.

    :param raw_results: All per-iteration :class:`ORMaticReliabilityExperimentResult`
        instances across every plan size.
    :return: A Plotly figure ready for display or export.
    """
    phases = [
        ("plan_execution_duration", "Plan Execution"),
        ("to_data_access_object_duration", "to_data_access_object()"),
        ("writing_to_database_duration", "Write to DB"),
        ("reading_from_database_duration", "Read from DB"),
        ("reconstruction_duration", "from_data_access_object()"),
    ]

    traces = []
    for field, label in phases:
        traces.append(
            go.Violin(
                x=[str(r.plan_size) for r in raw_results],
                y=[getattr(r, field) for r in raw_results],
                name=label,
                box_visible=True,
                meanline_visible=True,
            )
        )

    fig = go.Figure(traces)
    fig.update_layout(
        violinmode="group",
        xaxis_title="Plan Size (actions)",
        yaxis_title="Duration (s)",
        title="ORMatic Reliability: Plan Size vs Timing",
    )
    return fig


def main() -> None:
    """
    Run the reliability experiment for plans of 1 and 3 actions, print its table and
    show its plot.
    """
    aggregate_results = []
    all_raw: list[ORMaticReliabilityExperimentResult] = []
    for plan_size in tqdm.tqdm(
        [
            1,
            3,
        ]
    ):
        aggregate, raw = run_reliability_experiment(plan_size, iterations=10)
        aggregate_results.append(aggregate)
        all_raw.extend(raw)

    table = ExperimentsTable(experiments=aggregate_results)
    print(TypstRenderer(experiments_table=table).render_table())
    plot_reliability(all_raw).show()


if __name__ == "__main__":
    main()
