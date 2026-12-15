"""The documents the engine reads from a recorded bundle's files."""

from __future__ import annotations

import pytest

from cramera_bridge.questions.exceptions import MalformedQuestionDocument
from cramera_bridge.questions.recorded.documents import (
    DocumentReader,
    ModelDescription,
    ModelKey,
    ObjectDescription,
    Trajectory,
)

# %% reading keys


def test_a_key_the_object_has_is_read_and_one_it_lacks_falls_back_to_the_default():
    reader = DocumentReader(data={"name": "pr2"}, document="model")
    assert reader[ModelKey.NAME] == "pr2"
    assert reader.get(ModelKey.IDENTIFIER) is None
    assert reader.get(ModelKey.IDENTIFIER, "fallback") == "fallback"


def test_a_key_the_object_must_have_names_the_document_and_the_key():
    reader = DocumentReader(data={"name": "pr2"}, document="model")
    with pytest.raises(MalformedQuestionDocument) as refused:
        reader[ModelKey.URDF]
    assert refused.value.document == "model"
    assert refused.value.missing == ModelKey.URDF.value


def test_a_value_that_is_no_object_is_refused():
    with pytest.raises(MalformedQuestionDocument) as refused:
        DocumentReader(data=["pr2"], document="model")
    assert refused.value.document == "model"


def test_a_model_without_its_urdf_is_refused():
    with pytest.raises(MalformedQuestionDocument) as refused:
        ModelDescription.from_json(data={"name": "pr2", "robot": True})
    assert refused.value.missing == ModelKey.URDF.value


def test_a_model_is_read_with_the_keys_it_has():
    model = ModelDescription.from_json(
        data={"name": "pr2", "urdf": "pr2.urdf", "robot": True, "extra": 1}
    )
    assert (model.name, model.urdf, model.robot, model.identifier) == (
        "pr2",
        "pr2.urdf",
        True,
        None,
    )


# %% objects


def test_an_object_spawns_at_the_position_of_its_pose():
    milk = ObjectDescription.from_json(
        data={"id": "milk", "key": "milk_1", "spawn": [1.5, 2.0, -0.25, 0, 0, 0, 1]}
    )
    assert (float(milk.spawn.x), float(milk.spawn.y), float(milk.spawn.z)) == (
        1.5,
        2.0,
        -0.25,
    )


def test_an_object_whose_pose_lacks_a_coordinate_is_refused():
    with pytest.raises(MalformedQuestionDocument) as refused:
        ObjectDescription.from_json(data={"id": "milk", "key": "m", "spawn": [1, 2]})
    assert refused.value.document == "object"


# %% trajectory


def test_each_frame_carries_its_joint_values_and_the_time_it_was_recorded():
    trajectory = Trajectory.from_json(
        data={"frames": [{"a": 0.5}, {"a": 1.5, "b": 2.0}], "at": [10.0, 10.5]}
    )
    assert trajectory.frame_count() == 2
    assert [frame.joint_positions for frame in trajectory.frames] == [
        {"a": 0.5},
        {"a": 1.5, "b": 2.0},
    ]
    assert trajectory.frame_times() == (10.0, 10.5)


def test_a_trajectory_without_frame_times_has_none():
    trajectory = Trajectory.from_json(data={"frames": [{"a": 0.5}]})
    assert trajectory.frame_times() == ()
