"""
Trying grasps drawn from the statement of where an object may be grasped.
"""

from dataclasses import dataclass, field

import pytest
from krrood.bounds import Bounds
from krrood.parametrization.exceptions import UnboundedParameterError
import trimesh

from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.grasping.grasp_strategies import GraspFromAnySide
from semantic_digital_twin.grasping.grasp_trials import GraspPerformer, GraspTrials
from semantic_digital_twin.grasping.object_relative_grasp import GraspResult
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Handle,
    Milk,
    Mug,
)
from semantic_digital_twin.part_finding.locating import LocatedFacesFinder
from semantic_digital_twin.part_finding.splitting import PartSplitter
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Displacement,
    Vector3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Mesh
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from ._statements import allowed_intervals

# %% fixtures


@dataclass(kw_only=True)
class RecordingPerformer(GraspPerformer):
    """
    Lifts the object by every grasp it performs, and remembers which grasps they were.
    """

    tried: list[GraspCandidate] = field(default_factory=list)
    """
    The grasps tried so far.
    """

    def perform(self, grasp: GraspCandidate) -> GraspResult:
        self.tried.append(grasp)
        return GraspResult(
            object_raised=True,
            motion_completed=True,
            object_displacement=Displacement(
                translation=Vector3Dimensional(0.0, 0.0, 0.2)
            ),
            slip=Displacement(),
        )


def in_world(annotation_type, shape: trimesh.Trimesh, name: str):
    """
    :return: An annotation of ``annotation_type`` on a body colliding as ``shape``, in
        a world of its own.
    """
    body = Body(name=PrefixedName(name=name, prefix="grasp_trials"))
    body.collision = ShapeCollection(
        shapes=[
            Mesh.from_trimesh(
                mesh=shape,
                origin=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=body
                ),
            )
        ],
        reference_frame=body,
    )
    annotation = annotation_type(root=body)
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_semantic_annotation(semantic_annotation=annotation)
    return annotation


@pytest.fixture
def carton() -> Milk:
    return in_world(Milk, trimesh.creation.box(extents=[0.06, 0.08, 0.2]), "carton")


@pytest.fixture
def mug_with_handle() -> Mug:
    """
    A mug in a world whose box-shaped handle is split off its shape into a handle part.
    """
    handle_shape = trimesh.creation.box(extents=[0.03, 0.01, 0.04])
    handle_shape.apply_translation([0.055, 0.0, 0.0])
    mug = in_world(
        Mug,
        trimesh.util.concatenate(
            [
                trimesh.creation.annulus(r_min=0.035, r_max=0.04, height=0.1),
                handle_shape,
            ]
        ),
        "mug",
    )
    PartSplitter(
        part_type=Handle,
        finder=LocatedFacesFinder(face_centers=handle_shape.triangles_center),
    ).split(whole=mug)
    return mug


# %% trials


def test_drawn_grasps_lie_where_the_annotation_states(carton):
    trials = GraspTrials(
        graspable=carton, performer=RecordingPerformer(), number_of_trials=30
    )
    allowed = allowed_intervals(carton.grasp_strategy.statement(graspable=carton))

    grasps = trials.drawn_grasps()

    assert len(grasps) == trials.number_of_trials
    for grasp in grasps:
        for value, interval in (
            (grasp.yaw, allowed["yaw"]),
            (grasp.height, allowed["height"]),
            (grasp.depth, allowed["depth"]),
            (grasp.pitch, allowed["pitch"]),
            (grasp.roll, allowed["roll"]),
        ):
            assert interval.contains(item=value)


def test_trials_draw_grasps_where_the_strategy_they_are_given_states(carton):
    strategy = GraspFromAnySide(depth=Bounds(lower=0.5, upper=0.8))
    trials = GraspTrials(
        graspable=carton,
        performer=RecordingPerformer(),
        number_of_trials=30,
        grasp_strategy=strategy,
    )
    allowed_depth = allowed_intervals(strategy.statement(graspable=carton))["depth"]

    grasps = trials.drawn_grasps()

    assert len(grasps) == trials.number_of_trials
    for grasp in grasps:
        assert allowed_depth.contains(item=grasp.depth)


def test_every_tried_grasp_is_recorded_with_its_result(carton):
    performer = RecordingPerformer()
    trials = GraspTrials(graspable=carton, performer=performer, number_of_trials=5)

    records = list(trials.run())

    assert len(records) == len(performer.tried)
    for record in records:
        assert record.grasp.result.lifted
        assert record.grasped_part is carton


def test_an_object_with_a_handle_is_tried_at_its_handle(mug_with_handle):
    performer = RecordingPerformer()
    trials = GraspTrials(
        graspable=mug_with_handle, performer=performer, number_of_trials=5
    )

    records = list(trials.run())

    assert records
    for grasp in performer.tried:
        assert grasp.graspable is mug_with_handle.handle
    for record in records:
        assert record.grasped_part is mug_with_handle.handle


def test_trials_can_ask_only_for_lifting_grasps(carton):
    trials = GraspTrials(
        graspable=carton,
        performer=RecordingPerformer(),
        number_of_trials=1,
        result_pattern=GraspResult.lifting_pattern,
    )

    with pytest.raises(UnboundedParameterError):
        trials.drawn_grasps()
