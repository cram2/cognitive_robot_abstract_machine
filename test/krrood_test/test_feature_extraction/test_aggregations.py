from dataclasses import dataclass

from krrood.class_diagrams.utils import T
from typing_extensions import Self

import pytest

from krrood.entity_query_language.factories import variable
from krrood.parametrization.feature_extraction.feature_definition import (
    FeatureDefinition,
    aggregation_statistic,
)
from krrood.parametrization.feature_extraction.exceptions import (
    InvalidAggregatedFieldError,
    InvalidExcludedFeatureError,
)
from krrood.parametrization.feature_extraction.feature_extractor import (
    FeatureExtractor,
)
from krrood.entity_query_language.core.mapped_variable import Call
from krrood.random_events.interval import SimpleInterval, Bound
from krrood.random_events.variable import Continuous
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
    aggregation_cls = FeatureDefinition.nearest_bound_class(domain_class=type(room))
    aggregation_instance = aggregation_cls(associated_object=room)
    aggregation_features = aggregation_instance.aggregation_features_of_field(
        field_name="objects"
    )
    aggregations = aggregation_instance.symbolic_features_of_field(field_name="objects")
    assert aggregation_features == aggregations
    values = aggregation_instance.aggregation_statistics_of_field(field_name="objects")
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
    aggregation_cls = FeatureDefinition.nearest_bound_class(domain_class=type(room))
    aggregation_instance = aggregation_cls(associated_object=room)
    values = aggregation_instance.aggregation_statistics_of_field(field_name="objects")
    assert values["chair_count"] == SimpleInterval.from_data(
        lower=1, upper=4, left=Bound.CLOSED, right=Bound.CLOSED
    )


def test_only_marked_methods_are_statistics():
    @dataclass(kw_only=True)
    class Owner:
        items: list[SceneObject]

    @dataclass(kw_only=True, eq=False)
    class PartiallyMarkedAggregations(FeatureDefinition[Owner]):
        @aggregation_statistic(variable(Owner).items)
        def marked_statistic(self) -> int:
            return 1

        def unmarked_helper(self) -> int:
            return 2

    owner = Owner(items=[SceneObject(type=SceneObjectType.TABLE)])
    instance = PartiallyMarkedAggregations(associated_object=owner)
    statistic_names = {
        function.__name__
        for function in instance.aggregation_features_of_field(field_name="items")
    }
    assert statistic_names == {"marked_statistic"}


def test_registry_is_isolated_between_unrelated_subclasses():
    @dataclass(kw_only=True)
    class OwnerA:
        items: list[SceneObject]

    @dataclass(kw_only=True)
    class OwnerB:
        items: list[SceneObject]

    @dataclass(kw_only=True, eq=False)
    class AggregationsA(FeatureDefinition[OwnerA]):
        @aggregation_statistic(variable(OwnerA).items)
        def count_a(self) -> int:
            return len(self.items)

    @dataclass(kw_only=True, eq=False)
    class AggregationsB(FeatureDefinition[OwnerB]):
        @aggregation_statistic(variable(OwnerB).items)
        def count_b(self) -> int:
            return len(self.items)

    owner_a = OwnerA(items=[SceneObject(type=SceneObjectType.TABLE)])
    owner_b = OwnerB(items=[SceneObject(type=SceneObjectType.CHAIR)])
    instance_a = AggregationsA(associated_object=owner_a)
    instance_b = AggregationsB(associated_object=owner_b)

    assert {
        f.__name__ for f in instance_a.aggregation_features_of_field(field_name="items")
    } == {"count_a"}
    assert {
        f.__name__ for f in instance_b.aggregation_features_of_field(field_name="items")
    } == {"count_b"}


def test_inherited_statistics_are_visible_in_subclass():
    @dataclass(kw_only=True)
    class Owner:
        items: list[SceneObject]

    @dataclass(kw_only=True, eq=False)
    class BaseAggregations(FeatureDefinition[T]):
        @aggregation_statistic(variable(Owner).items)
        def base_stat(self) -> int:
            return len(self.items)

    @dataclass(kw_only=True, eq=False)
    class OwnerAggregations(BaseAggregations[Owner]):
        pass

    instance = OwnerAggregations(associated_object=Owner(items=[]))
    assert {
        f.__name__ for f in instance.aggregation_features_of_field(field_name="items")
    } == {"base_stat"}


def test_own_registry_contains_only_directly_defined_methods():
    @dataclass(kw_only=True)
    class Owner:
        items: list[SceneObject]

    @dataclass(kw_only=True, eq=False)
    class BaseAggregations(FeatureDefinition[T]):
        @aggregation_statistic(variable(Owner).items)
        def base_stat(self) -> int:
            return len(self.items)

    @dataclass(kw_only=True, eq=False)
    class OwnerAggregations(BaseAggregations[Owner]):
        @aggregation_statistic(variable(Owner).items)
        def derived_stat(self) -> int:
            return 0

    own_names = {f.__name__ for f in OwnerAggregations.aggregation_registry["items"]}
    assert own_names == {"derived_stat"}

    instance = OwnerAggregations(associated_object=Owner(items=[]))
    assert {
        f.__name__ for f in instance.aggregation_features_of_field(field_name="items")
    } == {"base_stat", "derived_stat"}


def test_aggregation_class_discovered_for_concrete_subclasses():
    assert FeatureDefinition.nearest_bound_class(domain_class=SceneRoom) is not None
    assert (
        FeatureDefinition.nearest_bound_class(domain_class=SceneWithExchangeableParts)
        is not None
    )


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
    instance = SceneRoomAggregations(associated_object=room)
    feature_names = {
        feature.__name__
        for feature in instance.aggregation_features_of_field(field_name="objects")
    }
    assert feature_names == {"chair_count", "table_count", "total_count"}


def test_scene_with_exchangeable_parts_aggregations_exposes_correct_feature_names_for_objects_field():
    """
    SceneWithExchangeablePartsAggregations must inherit all three statistics from
    SceneObjectAggregationBase for the 'objects' field.
    """
    scene = SceneWithExchangeableParts(objects=[], rooms=[])
    instance = SceneWithExchangeablePartsAggregations(associated_object=scene)
    feature_names = {
        feature.__name__
        for feature in instance.aggregation_features_of_field(field_name="objects")
    }
    assert feature_names == {"chair_count", "table_count", "total_count"}


def test_base_class_statistics_are_not_duplicated_in_scene_room_aggregations():
    """
    Each statistic from SceneObjectAggregationBase should appear exactly once in
    SceneRoomAggregations — no duplicates via multiple inheritance paths.
    """
    room = SceneRoom(
        position=KRROODPosition(x=0, y=0, z=0),
        orientation=KRROODOrientation(x=0, y=0, z=0, w=1),
        objects=[],
    )
    instance = SceneRoomAggregations(associated_object=room)
    feature_names = [
        feature.__name__
        for feature in instance.aggregation_features_of_field(field_name="objects")
    ]
    assert len(feature_names) == len(set(feature_names))


def test_base_class_statistics_are_not_duplicated_in_scene_with_exchangeable_parts_aggregations():
    """
    Each statistic from SceneObjectAggregationBase should appear exactly once in
    SceneWithExchangeablePartsAggregations — no duplicates via multiple inheritance
    paths.
    """
    scene = SceneWithExchangeableParts(objects=[], rooms=[])
    instance = SceneWithExchangeablePartsAggregations(associated_object=scene)
    feature_names = [
        feature.__name__
        for feature in instance.aggregation_features_of_field(field_name="objects")
    ]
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
    instance = SceneRoomAggregations(associated_object=room)
    assert instance.aggregation_features_of_field(field_name="rooms") == []


def test_scene_with_exchangeable_parts_aggregations_exposes_room_count_for_rooms_field():
    """
    SceneWithExchangeablePartsAggregations must expose exactly the 'room_count'
    statistic for the 'rooms' field.
    """
    scene = SceneWithExchangeableParts(objects=[], rooms=[])
    instance = SceneWithExchangeablePartsAggregations(associated_object=scene)
    feature_names = {
        feature.__name__
        for feature in instance.aggregation_features_of_field(field_name="rooms")
    }
    assert feature_names == {"room_count"}


def test_the_definition_found_is_scene_room_aggregations_for_scene_room():
    """
    The registry must resolve SceneRoom to SceneRoomAggregations specifically, not just
    any FeatureDefinition subclass.
    """
    assert (
        FeatureDefinition.nearest_bound_class(domain_class=SceneRoom)
        is SceneRoomAggregations
    )


def test_the_definition_found_is_scene_with_exchangeable_parts_aggregations_for_scene_with_exchangeable_parts():
    """
    The registry must resolve SceneWithExchangeableParts to
    SceneWithExchangeablePartsAggregations specifically.
    """
    assert (
        FeatureDefinition.nearest_bound_class(domain_class=SceneWithExchangeableParts)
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

    room_aggregation = SceneRoomAggregations(associated_object=room)
    scene_aggregation = SceneWithExchangeablePartsAggregations(associated_object=scene)

    assert room_aggregation.aggregation_statistics_of_field(
        field_name="objects"
    ) == scene_aggregation.aggregation_statistics_of_field(field_name="objects")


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
    instance = SceneWithExchangeablePartsAggregations(associated_object=scene)
    [room_count] = instance.aggregation_statistics_of_field(field_name="rooms").values()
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
    instance = SceneRoomAggregations(associated_object=room)
    assert SceneRoomAggregations.symbolic_features_of_field(
        field_name="objects"
    ) == instance.symbolic_features_of_field(field_name="objects")


# %% the definition and the object it describes


def test_a_definition_is_a_distinct_object_from_the_one_it_describes(
    example_scenario,
):
    room = example_scenario
    aggregation = SceneRoomAggregations(associated_object=room)
    assert aggregation != room
    assert aggregation.associated_object is room


def test_a_definition_reads_attributes_of_the_object_it_describes(
    example_scenario,
):
    room = example_scenario
    aggregation = SceneRoomAggregations(associated_object=room)
    assert aggregation.objects is room.objects


def test_a_definition_describes_the_type_it_binds():
    assert SceneRoomAggregations.associated_type() is SceneRoom
    assert SceneRoomAggregations.symbolic_object._type_ is SceneRoom


def test_statistics_are_registered_under_the_field_of_the_given_variable():
    @dataclass(kw_only=True)
    class Owner:
        items: list[SceneObject]
        rooms: list[SceneRoom]

    @dataclass(kw_only=True, eq=False)
    class TwoFieldAggregations(FeatureDefinition[Owner]):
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


# %% excluded features


def test_an_excluded_field_is_not_learned():
    @dataclass(kw_only=True, eq=False)
    class Owner:
        kept: int
        left_out: int

    class OwnerFeatures(FeatureDefinition[Owner]):
        @classmethod
        def excluded_features(cls):
            return [cls.symbolic_object.left_out]

    assert FeatureDefinition.field_names_excluded_of(described_class=Owner) == {
        "left_out"
    }


def test_a_class_without_a_definition_excludes_nothing():
    assert (
        FeatureDefinition.field_names_excluded_of(described_class=SceneObject)
        == frozenset()
    )


def test_excluding_something_that_is_no_field_is_refused():
    @dataclass(kw_only=True, eq=False)
    class Owner:
        kept: int

    class OwnerFeatures(FeatureDefinition[Owner]):
        @classmethod
        def excluded_features(cls):
            return [cls.symbolic_object.misspelled]

    with pytest.raises(InvalidExcludedFeatureError):
        OwnerFeatures.excluded_field_names()


# %% statistics a model's latent variables take


def test_a_statistic_that_cannot_be_calculated_is_left_undetermined():
    @dataclass(kw_only=True)
    class Owner:
        items: list[SceneObject]

    @dataclass(kw_only=True, eq=False)
    class OwnerAggregations(FeatureDefinition[Owner]):
        @aggregation_statistic(variable(Owner).items)
        def item_count(self) -> int:
            return len(self.items)

        @aggregation_statistic(variable(Owner).items)
        def mean_item_size(self) -> float | None:
            return None

    count_feature, mean_feature = OwnerAggregations.symbolic_features_of_field(
        field_name="items"
    )
    count_variable = Continuous(name=count_feature._name_)
    mean_variable = Continuous(name=mean_feature._name_)

    values = OwnerAggregations(
        associated_object=Owner(items=[])
    ).latent_variable_values(
        field_name="items", latent_variables=[count_variable, mean_variable]
    )

    assert values == {count_variable: 0}
