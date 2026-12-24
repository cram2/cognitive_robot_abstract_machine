"""
Check the tabletop demo's robot selection and opt-in grasp supplement.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import pytest

from coraplex.external_interfaces import exceptions
from coraplex.simox_demo_profiles import Carton, DemoRobot
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.stretch import Stretch
from semantic_digital_twin.robots.tiago import Tiago
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.world import World

from .test_simox_demo import simox_demo_module

# %% Robot and carton profiles


@pytest.mark.parametrize(
    "profile, robot_type",
    [
        (DemoRobot.PR2, PR2),
        (DemoRobot.TRACY, Tracy),
        (DemoRobot.TIAGO, Tiago),
        (DemoRobot.STRETCH, Stretch),
    ],
)
def test_profile_selects_semantic_robot(profile: DemoRobot, robot_type: type) -> None:
    """
    Use each robot's own arm and tool semantics.
    """
    assert profile.annotation is robot_type


def test_pr2_milk_scene_builds_its_milk_target(simox_demo_module: ModuleType) -> None:
    """
    Spawn the selected carton before computing the placement target.
    """
    demo = simox_demo_module.SimoxDemonstration(carton=Carton.MILK)
    world = demo.build_simulated_world()
    assert isinstance(demo.target_carton(world=world), Milk)


def test_tracy_bundle_calibrates_centered_grasp_point(tmp_path: Path) -> None:
    """
    Read an external grasp frame from the portable bundle metadata.
    """
    (tmp_path / "assets.json").write_text(
        '{"simox_gcp_in_gripper_base_m": [0.01, -0.02, 0.13]}'
    )
    configuration = DemoRobot.TRACY.grasp_configuration(
        robot_model_path=tmp_path / "tracy.xml"
    )
    assert configuration.simox_T_tool.translation.to_np()[:3] == pytest.approx(
        [-0.01, 0.02, 0.014]
    )


def test_stretch_calibration_is_portable_between_worlds(tmp_path: Path) -> None:
    """
    Keep the calibrated offset free of body references from the model reader.
    """
    world = World.create_with_root_body()
    root = BodySpecification(name="r_gripper_gcp").spawn(world=world)
    goal = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=0.07)
    BodySpecification(name="link_grasp_center").spawn(
        world=world, parent=root, parent_T_self=goal
    )
    with patch.object(DemoRobot, "stretch_description") as description:
        description.return_value.create_world.return_value = world
        config = DemoRobot.STRETCH.grasp_configuration(
            robot_model_path=tmp_path / "stretch.xml"
        )
    assert config.simox_T_tool.to_np() == pytest.approx(goal.to_np())
    assert config.simox_T_tool.reference_frame is None
    assert config.simox_T_tool.child_frame is None


# %% Search outcome and fallback


def test_enabled_supplement_handles_empty_service_search(
    simox_demo_module: ModuleType,
) -> None:
    """
    Provide local surface candidates after the expected empty-search result.
    """
    planner = Mock()
    planner.plan_grasps_for_body.side_effect = exceptions.NoSimoxCandidates(
        reason="Empty search"
    )
    demo = simox_demo_module.SimoxDemonstration(
        planner=planner, surface_grasp_supplement=True
    )
    surface_candidate = Mock()
    with patch.object(demo, "surface_grasps", return_value=[surface_candidate]):
        assert demo.candidates(graspable=Mock(), arm=Mock(), robot_root=Mock()) == [
            surface_candidate
        ]


def test_disabled_supplement_preserves_empty_result(
    simox_demo_module: ModuleType,
) -> None:
    """
    Keep the normal Simox-only failure path when the option is absent.
    """
    planner = Mock()
    failure = exceptions.NoSimoxCandidates(reason="Empty search")
    planner.plan_grasps_for_body.side_effect = failure
    demo = simox_demo_module.SimoxDemonstration(planner=planner)
    with pytest.raises(exceptions.NoSimoxCandidates) as caught:
        demo.candidates(graspable=Mock(), arm=Mock(), robot_root=Mock())
    assert caught.value is failure


@pytest.mark.parametrize(
    "error_type", [exceptions.SimoxPlanningFailed, exceptions.InvalidSimoxResponse]
)
def test_service_failure_never_uses_supplement(
    simox_demo_module: ModuleType, error_type: type
) -> None:
    """
    Do not hide transport, configuration, or invalid-response failures.
    """
    planner = Mock()
    failure = error_type(reason="Service error")
    planner.plan_grasps_for_body.side_effect = failure
    demo = simox_demo_module.SimoxDemonstration(
        planner=planner, surface_grasp_supplement=True
    )
    with (
        patch.object(demo, "surface_grasps") as supplement,
        pytest.raises(error_type) as caught,
    ):
        demo.candidates(graspable=Mock(), arm=Mock(), robot_root=Mock())
    assert caught.value is failure
    supplement.assert_not_called()
