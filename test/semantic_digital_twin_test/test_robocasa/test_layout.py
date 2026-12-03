import pytest

pytest.importorskip("robocasa", reason="robocasa is not installed")
pytest.importorskip("robosuite", reason="robosuite is not installed")

from robocasa.models.scenes.scene_registry import LayoutType, StyleType

from semantic_digital_twin.adapters.robocasa_dataset.layout import (
    RoboCasaLayout,
    RoboCasaLayoutKey,
)
from semantic_digital_twin.adapters.robocasa_dataset.semantics import (
    RoboCasaKitchenApplianceCategory,
)


@pytest.fixture
def layout() -> RoboCasaLayout:
    return RoboCasaLayout.from_layout_type(layout=LayoutType.LAYOUT001)


@pytest.fixture
def counter_height() -> float:
    """
    A counter height the HSR works at.
    """
    return 0.75


# %% the layout as RoboCasa's file states it


def test_the_counter_height_is_that_of_the_lowest_counters():
    """
    Layout 11 has a bar counter standing higher than the counters it is worked at.
    """
    layout = RoboCasaLayout.from_layout_type(layout=LayoutType.LAYOUT011)
    counter_heights = {
        fixture.size.z
        for fixture in layout.floor_standing_fixtures
        if fixture.category == RoboCasaKitchenApplianceCategory.COUNTER
    }

    assert len(counter_heights) > 1
    assert layout.counter_height == min(counter_heights)


@pytest.mark.parametrize(
    "layout_type", [layout_type for layout_type in LayoutType if layout_type >= 0]
)
def test_every_layout_can_be_lowered(layout_type, counter_height):
    """
    Not every layout has the main group the first layouts have.
    """
    layout = RoboCasaLayout.from_layout_type(layout=layout_type)

    updates = layout.fixture_updates_for_counter_height(counter_height=counter_height)

    assert min(
        updates[fixture.name][RoboCasaLayoutKey.SIZE][2]
        for fixture in layout.floor_standing_fixtures
        if fixture.category == RoboCasaKitchenApplianceCategory.COUNTER
    ) == pytest.approx(counter_height)


# %% lowering the kitchen


def test_the_updates_put_every_counter_at_the_asked_height(layout, counter_height):
    counters = [
        fixture
        for fixture in layout.fixtures
        if fixture.row == RoboCasaLayoutKey.BOTTOM_ROW
        and fixture.category == RoboCasaKitchenApplianceCategory.COUNTER
    ]

    updates = layout.fixture_updates_for_counter_height(counter_height=counter_height)

    assert counters
    assert [
        updates[counter.name][RoboCasaLayoutKey.SIZE][2] for counter in counters
    ] == pytest.approx([counter_height] * len(counters))


def test_the_updates_scale_where_a_floor_standing_fixture_stands_by_the_same_factor(
    layout, counter_height
):
    counter = next(
        fixture
        for fixture in layout.fixtures
        if fixture.row == RoboCasaLayoutKey.BOTTOM_ROW
        and fixture.category == RoboCasaKitchenApplianceCategory.COUNTER
    )
    factor = counter_height / layout.counter_height

    update = layout.fixture_updates_for_counter_height(counter_height=counter_height)[
        counter.name
    ]

    assert update[RoboCasaLayoutKey.POSITION] == pytest.approx(
        [counter.position.x, counter.position.y, counter.position.z * factor]
    )


def test_the_updates_leave_a_height_the_layout_leaves_out_to_robocasa(
    counter_height,
):
    """
    A layout can leave a fixture's height for RoboCasa to choose, as it does for many
    cabinets and microwaves; the fixture's size then stays as the layout states it.
    """
    layout, fixture = next(
        (layout, fixture)
        for layout in (
            RoboCasaLayout.from_layout_type(layout=layout_type)
            for layout_type in LayoutType
            if layout_type >= 0
        )
        for fixture in layout.floor_standing_fixtures
        if fixture.size.x is not None and fixture.size.z is None
    )

    updates = layout.fixture_updates_for_counter_height(counter_height=counter_height)

    assert RoboCasaLayoutKey.SIZE not in updates.get(fixture.name, {})


def test_the_updates_leave_the_room_and_the_wall_cabinets_as_they_are(
    layout, counter_height
):
    unchanged = [
        fixture.name
        for fixture in layout.fixtures
        if fixture.group == RoboCasaLayoutKey.ROOM
        or fixture.row.startswith(RoboCasaLayoutKey.TOP_ROW)
    ]

    updates = layout.fixture_updates_for_counter_height(counter_height=counter_height)

    assert unchanged
    assert set(unchanged).isdisjoint(updates)


def test_the_objects_of_a_task_in_a_lowered_kitchen_rest_on_the_lowered_counter(
    robocasa_loader, layout, counter_height
):
    """
    RoboCasa places a task's objects itself, so they end up on the counters wherever
    those stand.
    """
    task = robocasa_loader.load_task(
        task_name="BreadAndCheese",
        layout_id=LayoutType.LAYOUT001,
        style_id=StyleType.STYLE001,
        seed=6,
        fixture_updates=layout.fixture_updates_for_counter_height(
            counter_height=counter_height
        ),
    )

    lowest_points = [
        body.collision.as_bounding_box_collection_in_frame(task.world.root)
        .bounding_box()
        .min_z
        for body in task.manipulated_objects
    ]

    assert lowest_points == pytest.approx(
        [counter_height] * len(lowest_points), abs=0.01
    )
