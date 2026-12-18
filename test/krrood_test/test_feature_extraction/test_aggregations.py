from dataclasses import dataclass
from typing_extensions import Self

import pytest

from krrood.entity_query_language.factories import variable
from krrood.parametrization.feature_extraction.aggregations import (
    AggregationStatistic,
    aggregation_statistic,
    get_aggregation_class,
)
from krrood.parametrization.feature_extraction.exceptions import (
    InvalidAggregatedFieldError,
    MissingFieldNameError,
)
from krrood.parametrization.feature_extraction.feature_extractor import (
    FeatureExtractor,
)
from krrood.entity_query_language.core.mapped_variable import Call
from krrood.patterns.role import Role
from krrood.random_events.interval import SimpleInterval, Bound
from ..dataset.example_classes import (
    SceneObject,
    SceneRoom,
    KRROODPosition,
    KRROODOrientation,
    SceneObjectType,
    SceneWithExchangeableParts,
    SceneRoomAggregations,
    SceneWithExchangeablePartsAggregations,
)


@pytest.fixture
def example_scenario():
    obj1 = SceneObject(type=SceneObjectType.TABLE)
    obj2 = SceneObject(type=SceneObjectType.CHAIR)
    obj3 = SceneObject(type=...)
    obj4 = SceneObject(type=...)
    obj5 = SceneObject(type=...)
    room = SceneRoom(
        position=KRROODPosition(x=0, y=0, z=0),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
        objects=[obj1, obj2, obj3, obj4, obj5],
    )
    return room


def test_single_aggregation(example_scenario):
    room = example_scenario
    aggregation_cls = get_aggregation_class(type(room))
    aggregation_instance = aggregation_cls(associated_object=room, field_name="objects")
    aggregation_features = aggregation_instance.aggregation_features
    aggregations = aggregation_instance.symbolic_aggregation_features()
    assert aggregation_features == aggregations
    values = aggregation_instance.apply_mapping()
    assert len(aggregations) == 3
    closed = Bound.CLOSED
    assert values == {
        "chair_count": SimpleInterval.from_data(
            lower=1, upper=4, left=closed, right=closed
        ),
        "table_count": SimpleInterval.from_data(
            lower=1, upper=4, left=closed, right=closed
        ),
        "total_count": 5,
    }


def test_feature_extraction_with_aggregation_statistics(example_scenario):
    room = example_scenario
    extractor = FeatureExtractor.from_instances(instances=[room])

    agg_features = [f for f in extractor.features if isinstance(f, Call)]
    assert len(agg_features) == 3

    names = {f._name_ for f in agg_features}
    assert any("table" in n for n in names)
    assert any("chair" in n for n in names)

    values = extractor.apply_mapping(instance=room)
    assert 1 in values


def test_multiple_exchangeable_parts():
    obj1 = SceneObject(type=SceneObjectType.TABLE)
    obj2 = SceneObject(type=SceneObjectType.CHAIR)
    room = SceneRoom(
        position=KRROODPosition(x=0, y=0, z=0),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
        objects=[obj1, obj2],
    )
    room2 = SceneRoom(
        position=KRROODPosition(x=1, y=1, z=1),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
        objects=[obj1],
    )
    scene = SceneWithExchangeableParts(objects=[obj1, obj2], rooms=[room, room2])

    extractor = FeatureExtractor.from_instances(instances=[scene])
    assert len([f for f in extractor.features if isinstance(f, Call)]) == 4
    assert extractor.apply_mapping(instance=scene) == [1, 1, 2, 2]


def test_aggregation_count_values(example_scenario):
    room = example_scenario
    aggregation_cls = get_aggregation_class(type(room))
    aggregation_instance = aggregation_cls(associated_object=room, field_name="objects")
    values = aggregation_instance.apply_mapping()
    assert values["chair_count"] == SimpleInterval.from_data(
        lower=1, upper=4, left=Bound.CLOSED, right=Bound.CLOSED
    )


def test_only_marked_methods_are_statistics():
    @dataclass(kw_only=True)
    class Owner:
        items: list[SceneObject]

    @dataclass(kw_only=True, eq=False)
    class PartiallyMarkedAggregations(AggregationStatistic[Owner]):
        @aggregation_statistic(variable(Owner).items)
        def marked_statistic(self) -> int:
            return 1

        def unmarked_helper(self) -> int:
            return 2

    owner = Owner(items=[SceneObject(type=SceneObjectType.TABLE)])
    instance = PartiallyMarkedAggregations(associated_object=owner, field_name="items")
    statistic_names = {function.__name__ for function in instance.aggregation_features}
    print(PartiallyMarkedAggregations.aggregation_registry)
    assert statistic_names == {"marked_statistic"}


def test_registry_is_isolated_between_unrelated_subclasses():
    @dataclass(kw_only=True)
    class OwnerA:
        items: list[SceneObject]

    @dataclass(kw_only=True)
    class OwnerB:
        items: list[SceneObject]

    @dataclass(kw_only=True, eq=False)
    class AggregationsA(AggregationStatistic[OwnerA]):
        @aggregation_statistic(variable(OwnerA).items)
        def count_a(self) -> int:
            return len(self.items)

    @dataclass(kw_only=True, eq=False)
    class AggregationsB(AggregationStatistic[OwnerB]):
        @aggregation_statistic(variable(OwnerB).items)
        def count_b(self) -> int:
            return len(self.items)

    owner_a = OwnerA(items=[SceneObject(type=SceneObjectType.TABLE)])
    owner_b = OwnerB(items=[SceneObject(type=SceneObjectType.CHAIR)])
    instance_a = AggregationsA(associated_object=owner_a, field_name="items")
    instance_b = AggregationsB(associated_object=owner_b, field_name="items")

    assert {f.__name__ for f in instance_a.aggregation_features} == {"count_a"}
    assert {f.__name__ for f in instance_b.aggregation_features} == {"count_b"}


def test_inherited_statistics_are_visible_in_subclass():
    @dataclass(kw_only=True)
    class Owner:
        items: list[SceneObject]

    @dataclass(kw_only=True, eq=False)
    class BaseAggregations(AggregationStatistic[Owner]):
        @aggregation_statistic(variable(Owner).items)
        def base_stat(self) -> int:
            return len(self.items)

    @dataclass(kw_only=True, eq=False)
    class DerivedAggregations(BaseAggregations):
        pass

    instance = DerivedAggregations(
        associated_object=Owner(items=[]), field_name="items"
    )
    assert {f.__name__ for f in instance.aggregation_features} == {"base_stat"}


def test_own_registry_contains_only_directly_defined_methods():
    @dataclass(kw_only=True)
    class Owner:
        items: list[SceneObject]

    @dataclass(kw_only=True, eq=False)
    class BaseAggregations(AggregationStatistic[Owner]):
        @aggregation_statistic(variable(Owner).items)
        def base_stat(self) -> int:
            return len(self.items)

    @dataclass(kw_only=True, eq=False)
    class DerivedAggregations(BaseAggregations):
        @aggregation_statistic(variable(Owner).items)
        def derived_stat(self) -> int:
            return 0

    own_names = {f.__name__ for f in DerivedAggregations.aggregation_registry["items"]}
    assert own_names == {"derived_stat"}

    instance = DerivedAggregations(
        associated_object=Owner(items=[]), field_name="items"
    )
    assert {f.__name__ for f in instance.aggregation_features} == {
        "base_stat",
        "derived_stat",
    }


def test_aggregation_class_discovered_for_concrete_subclasses():
    assert get_aggregation_class(SceneRoom) is not None
    assert get_aggregation_class(SceneWithExchangeableParts) is not None


def test_feature_extraction_over_empty_exchangeable_part_does_not_raise():
    room = SceneRoom(
        position=KRROODPosition(x=0, y=0, z=0),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
        objects=[],
    )
    extractor = FeatureExtractor.from_instances(instances=[room])
    assert extractor is not None
    assert all(not isinstance(feature, Call) for feature in extractor.features)


# --- SceneObjectAggregationBase shared-base-class tests ---


def test_scene_room_aggregations_exposes_correct_feature_names_for_objects_field():
    """
    SceneRoomAggregations must inherit all three statistics from
    SceneObjectAggregationBase for the 'objects' field.
    """
    room = SceneRoom(
        position=KRROODPosition(x=0, y=0, z=0),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
        objects=[],
    )
    instance = SceneRoomAggregations(associated_object=room, field_name="objects")
    feature_names = {feature.__name__ for feature in instance.aggregation_features}
    assert feature_names == {"chair_count", "table_count", "total_count"}


def test_scene_with_exchangeable_parts_aggregations_exposes_correct_feature_names_for_objects_field():
    """
    SceneWithExchangeablePartsAggregations must inherit all three statistics from
    SceneObjectAggregationBase for the 'objects' field.
    """
    scene = SceneWithExchangeableParts(objects=[], rooms=[])
    instance = SceneWithExchangeablePartsAggregations(
        associated_object=scene, field_name="objects"
    )
    feature_names = {feature.__name__ for feature in instance.aggregation_features}
    assert feature_names == {"chair_count", "table_count", "total_count"}


def test_base_class_statistics_are_not_duplicated_in_scene_room_aggregations():
    """
    Each statistic from SceneObjectAggregationBase should appear exactly once in
    SceneRoomAggregations.aggregation_features — no duplicates via multiple inheritance
    paths.
    """
    room = SceneRoom(
        position=KRROODPosition(x=0, y=0, z=0),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
        objects=[],
    )
    instance = SceneRoomAggregations(associated_object=room, field_name="objects")
    feature_names = [feature.__name__ for feature in instance.aggregation_features]
    assert len(feature_names) == len(set(feature_names))


def test_base_class_statistics_are_not_duplicated_in_scene_with_exchangeable_parts_aggregations():
    """
    Each statistic from SceneObjectAggregationBase should appear exactly once in
    SceneWithExchangeablePartsAggregations.aggregation_features — no duplicates via
    multiple inheritance paths.
    """
    scene = SceneWithExchangeableParts(objects=[], rooms=[])
    instance = SceneWithExchangeablePartsAggregations(
        associated_object=scene, field_name="objects"
    )
    feature_names = [feature.__name__ for feature in instance.aggregation_features]
    assert len(feature_names) == len(set(feature_names))


def test_scene_room_aggregations_has_no_features_for_rooms_field():
    """
    SceneRoomAggregations owns no 'rooms' statistics — that field belongs only to
    SceneWithExchangeablePartsAggregations.
    """
    room = SceneRoom(
        position=KRROODPosition(x=0, y=0, z=0),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
        objects=[],
    )
    instance = SceneRoomAggregations(associated_object=room, field_name="rooms")
    assert instance.aggregation_features == []


def test_scene_with_exchangeable_parts_aggregations_exposes_room_count_for_rooms_field():
    """
    SceneWithExchangeablePartsAggregations must expose exactly the 'room_count'
    statistic for the 'rooms' field.
    """
    scene = SceneWithExchangeableParts(objects=[], rooms=[])
    instance = SceneWithExchangeablePartsAggregations(
        associated_object=scene, field_name="rooms"
    )
    feature_names = {feature.__name__ for feature in instance.aggregation_features}
    assert feature_names == {"room_count"}


def test_get_aggregation_class_returns_scene_room_aggregations_for_scene_room():
    """
    The registry must resolve SceneRoom to SceneRoomAggregations specifically, not just
    any AggregationStatistic subclass.
    """
    assert get_aggregation_class(SceneRoom) is SceneRoomAggregations


def test_get_aggregation_class_returns_scene_with_exchangeable_parts_aggregations_for_scene_with_exchangeable_parts():
    """
    The registry must resolve SceneWithExchangeableParts to
    SceneWithExchangeablePartsAggregations specifically.
    """
    assert (
        get_aggregation_class(SceneWithExchangeableParts)
        is SceneWithExchangeablePartsAggregations
    )


def test_base_class_objects_aggregation_produces_same_values_for_scene_with_exchangeable_parts_as_for_scene_room(
    example_scenario,
):
    """
    The inherited chair_count, table_count, and total_count methods must produce
    identical results regardless of which concrete subclass executes them, given the
    same 'objects' list.
    """
    room = example_scenario
    scene = SceneWithExchangeableParts(objects=room.objects, rooms=[])

    room_aggregation = SceneRoomAggregations(
        associated_object=room, field_name="objects"
    )
    scene_aggregation = SceneWithExchangeablePartsAggregations(
        associated_object=scene, field_name="objects"
    )

    assert room_aggregation.apply_mapping() == scene_aggregation.apply_mapping()


def test_room_count_computes_correct_number_of_rooms():
    """
    The room_count statistic defined on SceneWithExchangeablePartsAggregations must
    return the exact number of SceneRoom instances in the 'rooms' field.
    """
    room1 = SceneRoom(
        position=KRROODPosition(x=0, y=0, z=0),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
        objects=[],
    )
    room2 = SceneRoom(
        position=KRROODPosition(x=1, y=1, z=1),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
        objects=[],
    )
    scene = SceneWithExchangeableParts(objects=[], rooms=[room1, room2])
    instance = SceneWithExchangeablePartsAggregations(
        associated_object=scene, field_name="rooms"
    )
    [room_count] = instance.apply_mapping().values()
    assert room_count == 2


def test_symbolic_features_are_derivable_without_a_domain_object():
    """
    The symbolic features of a field must be reconstructible from the class alone, so a
    model that was persisted without its training data can still evaluate them.
    """
    room = SceneRoom(
        position=KRROODPosition(x=0, y=0, z=0),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
        objects=[],
    )
    instance = SceneRoomAggregations(associated_object=room, field_name="objects")
    assert (
        SceneRoomAggregations.symbolic_features_of_field(field_name="objects")
        == instance.symbolic_aggregation_features()
    )


def test_symbolic_aggregation_features_require_a_field_name():
    room = SceneRoom(
        position=KRROODPosition(x=0, y=0, z=0),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
        objects=[],
    )
    with pytest.raises(MissingFieldNameError):
        SceneRoomAggregations(associated_object=room).symbolic_aggregation_features()


# %% aggregation statistics as roles


def test_aggregation_statistic_is_a_role_of_its_domain_object(example_scenario):
    room = example_scenario
    aggregation = SceneRoomAggregations(associated_object=room, field_name="objects")
    assert isinstance(aggregation, Role)
    assert aggregation.associated_object is room
    assert Role.roles_for(role_taker=room, role_type=AggregationStatistic) == [
        aggregation
    ]


def test_aggregation_statistic_is_a_distinct_object_from_its_domain_object(
    example_scenario,
):
    room = example_scenario
    aggregation = SceneRoomAggregations(associated_object=room, field_name="objects")
    assert aggregation != room
    assert aggregation.root_persistent_entity is room


def test_aggregation_statistic_reads_attributes_of_its_domain_object(
    example_scenario,
):
    room = example_scenario
    aggregation = SceneRoomAggregations(associated_object=room, field_name="objects")
    assert aggregation.objects is room.objects


def test_aggregation_statistic_role_taker_type_is_the_bound_domain_type():
    assert SceneRoomAggregations.get_role_taker_type() is SceneRoom


def test_statistics_are_registered_under_the_field_of_the_given_variable():
    @dataclass(kw_only=True)
    class Owner:
        items: list[SceneObject]
        rooms: list[SceneRoom]

    @dataclass(kw_only=True, eq=False)
    class TwoFieldAggregations(AggregationStatistic[Owner]):
        @aggregation_statistic(variable(Owner).items)
        def item_statistic(self) -> int:
            return 0

        @aggregation_statistic(variable(Owner).rooms)
        def room_statistic(self) -> int:
            return 0

    assert [
        function.__name__
        for function in TwoFieldAggregations.aggregation_features_of_field(
            field_name="items"
        )
    ] == [TwoFieldAggregations.item_statistic.__name__]
    assert [
        function.__name__
        for function in TwoFieldAggregations.aggregation_features_of_field(
            field_name="rooms"
        )
    ] == [TwoFieldAggregations.room_statistic.__name__]


def test_aggregation_statistic_rejects_a_field_name_string():
    with pytest.raises(InvalidAggregatedFieldError):
        aggregation_statistic("items")


def test_aggregation_statistic_rejects_a_variable_that_is_not_an_attribute():
    @dataclass(kw_only=True)
    class Owner:
        items: list[SceneObject]

    with pytest.raises(InvalidAggregatedFieldError):
        aggregation_statistic(variable(Owner))


def test_aggregation_statistic_rejects_an_attribute_of_an_attribute():
    @dataclass(kw_only=True)
    class Owner:
        items: list[SceneObject]

    with pytest.raises(InvalidAggregatedFieldError):
        aggregation_statistic(variable(Owner).items[0].type)
