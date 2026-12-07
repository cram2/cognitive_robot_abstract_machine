import pytest

pytest.importorskip("robocasa", reason="robocasa is not installed")
pytest.importorskip("robosuite", reason="robosuite is not installed")

from semantic_digital_twin.adapters.robocasa_dataset.exceptions import (
    RoboCasaTaskNotFoundError,
)
from semantic_digital_twin.adapters.robocasa_dataset.loader import (
    RoboCasaDatasetLoader,
)
from semantic_digital_twin.adapters.robocasa_dataset.semantics import (
    RoboCasaKitchenApplianceCategory,
    RoboCasaObjectCategory,
)
from semantic_digital_twin.semantic_annotations.natural_language import (
    NaturalLanguageWithTypeDescription,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Dishwasher,
    Floor,
)

from robocasa.models.fixtures.others import Floor as RoboCasaFloor
from robocasa.models.scenes.scene_registry import LayoutType, StyleType


@pytest.fixture(scope="module")
def bread_and_cheese_environment(robocasa_loader):
    """
    The environment RoboCasa composes ``BreadAndCheese`` in, sampled from a fixed seed.
    """
    return robocasa_loader.build_task_environment(
        task_name="BreadAndCheese",
        layout_id=LayoutType.LAYOUT001,
        style_id=StyleType.STYLE001,
        seed=6,
    )


@pytest.fixture(scope="module")
def counter_to_drawer_environment(robocasa_loader):
    """
    The environment RoboCasa composes ``PickPlaceCounterToDrawer`` in, which opens the
    drawer to place into, sampled from a fixed seed.
    """
    return robocasa_loader.build_task_environment(
        task_name="PickPlaceCounterToDrawer",
        layout_id=LayoutType.LAYOUT001,
        style_id=StyleType.STYLE001,
        seed=0,
    )


# %% loading kitchens, appliances and objects


def test_load_kitchen(robocasa_loader):
    from robocasa.models.scenes.scene_registry import LayoutType, StyleType

    world = robocasa_loader.load_kitchen(
        layout_id=next(iter(LayoutType)), style_id=next(iter(StyleType))
    )
    assert len(world.bodies) > 0
    assert len(world.semantic_annotations) > 0


def test_load_kitchen_appliance(robocasa_loader):
    world = robocasa_loader.load_kitchen_appliance(
        category=RoboCasaKitchenApplianceCategory.CABINET
    )
    assert len(world.bodies) > 0
    assert len(world.semantic_annotations) >= 1


def test_load_kitchen_appliance_attaches_matching_annotation(robocasa_loader):
    """
    The loaded appliance is annotated with the semantic type of the requested category.
    """
    world = robocasa_loader.load_kitchen_appliance(
        category=RoboCasaKitchenApplianceCategory.DISHWASHER
    )
    assert any(
        isinstance(annotation, Dishwasher) for annotation in world.semantic_annotations
    )


def test_load_object(robocasa_loader):
    world = robocasa_loader.load_object(category=RoboCasaObjectCategory.APPLE)
    assert len(world.bodies) > 0
    annotations = world.semantic_annotations
    assert len(annotations) == 1
    assert not isinstance(annotations[0], NaturalLanguageWithTypeDescription)


def test_load_object_from_group_without_objaverse_assets(robocasa_loader):
    """
    A category with no objaverse assets still loads from another self-contained group.
    """
    world = robocasa_loader.load_object(category=RoboCasaObjectCategory.POT)
    assert len(world.bodies) > 0


# %% loading tasks


def test_load_task_binds_instruction_and_world(robocasa_loader):
    """
    The loaded task carries its natural-language instruction bound to the scene it plays
    out in.
    """
    from robocasa.models.scenes.scene_registry import LayoutType, StyleType

    task = robocasa_loader.load_task(
        task_name="TurnOnMicrowave",
        layout_id=LayoutType.LAYOUT001,
        style_id=StyleType.STYLE001,
    )
    assert "microwave" in task.instruction.lower()
    assert len(task.world.bodies) > 0
    assert len(task.world.semantic_annotations) > 0


def test_load_task_omits_robot(robocasa_loader):
    """
    The task world contains no robot, since semantic_digital_twin owns the robot.
    """
    from robocasa.models.scenes.scene_registry import LayoutType, StyleType

    task = robocasa_loader.load_task(
        task_name="TurnOnMicrowave",
        layout_id=LayoutType.LAYOUT001,
        style_id=StyleType.STYLE001,
    )
    assert not any(
        body.name.name.startswith(RoboCasaDatasetLoader.robot_body_name_prefixes)
        for body in task.world.bodies
    )


def test_load_task_manipulated_objects_are_in_world(robocasa_loader):
    """
    The task's manipulated objects are resolved to bodies present in the task world.
    """
    from robocasa.models.scenes.scene_registry import LayoutType, StyleType

    task = robocasa_loader.load_task(
        task_name="TurnOnMicrowave",
        layout_id=LayoutType.LAYOUT001,
        style_id=StyleType.STYLE001,
    )
    assert len(task.manipulated_objects) >= 1
    for manipulated_object in task.manipulated_objects:
        assert manipulated_object in task.world.bodies


def test_load_task_unknown_name_raises(robocasa_loader):
    """
    Requesting a task that is not registered raises a descriptive error.
    """
    from robocasa.models.scenes.scene_registry import LayoutType, StyleType

    with pytest.raises(RoboCasaTaskNotFoundError):
        robocasa_loader.load_task(
            task_name="ThisTaskDoesNotExist",
            layout_id=LayoutType.LAYOUT001,
            style_id=StyleType.STYLE001,
        )


def _object_positions(task) -> dict[str, list[float]]:
    """
    :return: Where each manipulated object of ``task`` stands, by its name.
    """
    return {
        body.name.name: task.world.compute_forward_kinematics_np(
            root=task.world.root, tip=body
        )[:3, 3].tolist()
        for body in task.manipulated_objects
    }


def test_a_task_composed_with_the_same_seed_places_its_objects_the_same(
    robocasa_loader,
):
    first, second = (
        robocasa_loader.load_task(
            task_name="BreadAndCheese",
            layout_id=LayoutType.LAYOUT001,
            style_id=StyleType.STYLE001,
            seed=6,
        )
        for _ in range(2)
    )

    assert _object_positions(first) == _object_positions(second)


# %% what a task's world takes over from RoboCasa's simulation of it


def test_a_task_world_weighs_its_objects_as_robocasa_simulates_them(
    robocasa_loader, bread_and_cheese_environment
):
    """
    Weighed from its geoms alone, an object would also weigh the geoms RoboCasa only
    draws or marks regions with.
    """
    model = bread_and_cheese_environment.sim.model

    task = robocasa_loader.load_task_from_environment(
        environment=bread_and_cheese_environment
    )

    assert {
        body.name.name: body.inertial.mass for body in task.manipulated_objects
    } == pytest.approx(
        {
            body.name.name: float(model.body_mass[model.body_name2id(body.name.name)])
            for body in task.manipulated_objects
        }
    )


def test_load_task_keeps_the_joints_where_robocasa_set_them(
    robocasa_loader, counter_to_drawer_environment
):
    """
    A drawer RoboCasa opens to set a task up stands open in the loaded world, as far as
    RoboCasa opened it.
    """
    environment = counter_to_drawer_environment
    model, data = environment.sim.model, environment.sim.data
    [drawer_joint] = [
        model.joint_id2name(joint)
        for joint in range(model.njnt)
        if environment.drawer.name in (model.joint_id2name(joint) or "")
    ]
    opened_to = float(data.qpos[model.jnt_qposadr[model.joint_name2id(drawer_joint)]])

    task = robocasa_loader.load_task_from_environment(environment=environment)

    assert opened_to != 0.0
    assert task.world.get_connection_by_name(
        name=drawer_joint
    ).position == pytest.approx(opened_to)


# %% the floor and the fixtures a task refers to


def test_a_task_world_marks_the_kitchen_floor_as_a_floor(
    robocasa_loader, bread_and_cheese_environment
):
    """
    A robot drives on the floor rather than around it, so only a floor annotated as one
    leaves room to stand on.
    """
    floor_names = {
        fixture.root_body
        for fixture in bread_and_cheese_environment.fixtures.values()
        if isinstance(fixture, RoboCasaFloor)
    }

    task = robocasa_loader.load_task_from_environment(
        environment=bread_and_cheese_environment
    )

    assert floor_names
    assert {
        annotation.root.name.name
        for annotation in task.world.get_semantic_annotations_by_type(
            semantic_annotation_type=Floor
        )
    } == floor_names


def test_load_task_names_the_fixtures_the_task_refers_to(
    robocasa_loader, counter_to_drawer_environment
):
    """
    The fixtures a task refers to, such as the drawer to place into, are given by the
    name the task refers to them by, as their bodies in the loaded world.
    """
    task = robocasa_loader.load_task_from_environment(
        environment=counter_to_drawer_environment
    )

    assert task.referenced_fixtures["drawer"].name.name.startswith(
        counter_to_drawer_environment.drawer.name
    )
