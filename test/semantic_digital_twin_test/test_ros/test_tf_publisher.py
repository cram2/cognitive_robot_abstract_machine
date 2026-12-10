from copy import deepcopy
from unittest.mock import MagicMock, patch
import pytest
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from tf2_py import LookupException

from semantic_digital_twin.adapters.ros.semdt_to_ros2_converters import (
    HomogeneousTransformationMatrix3DimensionalToRos2Converter,
)
from semantic_digital_twin.adapters.ros.tf_publisher import TFPublisher, TfFrameNames
from semantic_digital_twin.adapters.ros.tfwrapper import TFWrapper
from semantic_digital_twin.adapters.ros.visualization.viz_marker import (
    VizMarkerPublisher,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    Connection6DoF,
)
from semantic_digital_twin.world_description.world_entity import Body, Region


def test_tf_publisher(rclpy_node, pr2_world_state_reset):
    tf_wrapper = TFWrapper(node=rclpy_node)
    tf_publisher = TFPublisher(
        node=rclpy_node,
        _world=pr2_world_state_reset,
    )

    assert tf_wrapper.wait_for_transform(
        target_frame="odom_combined",
        source_frame="pr2/base_footprint",
        timeout=Duration(seconds=1.0),
        time=Time(),
    )
    transform = tf_wrapper.lookup_transform(
        target_frame="odom_combined", source_frame="pr2/base_footprint"
    )
    odom_combined = pr2_world_state_reset.get_kinematic_structure_entities_by_name(
        name="odom_combined"
    )[0]
    base_footprint = pr2_world_state_reset.get_kinematic_structure_entities_by_name(
        name="base_footprint"
    )[0]
    fk = pr2_world_state_reset.compute_forward_kinematics(
        root=odom_combined, tip=base_footprint
    )
    transform2 = HomogeneousTransformationMatrix3DimensionalToRos2Converter.convert(
        data=fk
    )
    assert transform.transform == transform2.transform

    tf_wrapper.lookup_transform(
        target_frame="odom_combined", source_frame="pr2/r_gripper_tool_frame"
    )


def test_clear(rclpy_node, pr2_world_copy):
    tf_wrapper = TFWrapper(node=rclpy_node)
    tf_publisher = TFPublisher(
        node=rclpy_node,
        _world=pr2_world_copy,
    )

    assert tf_wrapper.wait_for_transform(
        target_frame="odom_combined",
        source_frame="pr2/base_footprint",
        timeout=Duration(seconds=1.0),
        time=Time(),
    )

    world_copy = deepcopy(pr2_world_copy)
    with pr2_world_copy.modify_world():
        pr2_world_copy.clear()
    tf_wrapper = TFWrapper(node=rclpy_node)
    tf_publisher = TFPublisher(
        node=rclpy_node,
        _world=pr2_world_copy,
    )

    with pr2_world_copy.modify_world():
        pr2_world_copy.merge_world(other=world_copy)

    tf_wrapper.tf_buffer.clear()
    pr2_world_copy.notify_state_change()

    assert tf_wrapper.wait_for_transform(
        target_frame="odom_combined",
        source_frame="pr2/base_footprint",
        timeout=Duration(seconds=1.0),
        time=Time(),
    )


def test_tf_publisher_ignore_robot(rclpy_node, pr2_world_copy):
    with pr2_world_copy.modify_world():
        box = Body(name=PrefixedName(name="box"))
        c = FixedConnection(parent=pr2_world_copy.root, child=box)
        pr2_world_copy.add_connection(connection=c)
    tf_wrapper = TFWrapper(node=rclpy_node)
    tf_publisher = TFPublisher.create_with_ignore_robot(
        node=rclpy_node,
        robot=pr2_world_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=AbstractRobot
        )[0],
    )

    assert not tf_wrapper.wait_for_transform(
        target_frame="pr2/base_link",
        source_frame="pr2/base_footprint",
        timeout=Duration(seconds=1.0),
        time=Time(),
    )

    assert tf_wrapper.wait_for_transform(
        target_frame="odom_combined",
        source_frame="box",
        timeout=Duration(seconds=1.0),
        time=Time(),
    )
    transform = tf_wrapper.lookup_transform(
        target_frame="odom_combined", source_frame="box"
    )

    odom_combined = pr2_world_copy.get_kinematic_structure_entities_by_name(
        name="odom_combined"
    )[0]
    base_footprint = pr2_world_copy.get_kinematic_structure_entities_by_name(
        name="box"
    )[0]
    fk = pr2_world_copy.compute_forward_kinematics(
        root=odom_combined, tip=base_footprint
    )
    transform2 = HomogeneousTransformationMatrix3DimensionalToRos2Converter.convert(
        data=fk
    )
    assert transform.transform == transform2.transform


def test_tf_publisher_kitchen(rclpy_node, pr2_apartment_world, ros_publishers):
    tf_wrapper = TFWrapper(node=rclpy_node)
    tf_publisher = ros_publishers.adopt(
        publisher=TFPublisher(
            node=rclpy_node,
            _world=pr2_apartment_world,
        )
    )
    ros_publishers.adopt(
        publisher=VizMarkerPublisher(_world=pr2_apartment_world, node=rclpy_node)
    )

    milk = pr2_apartment_world.get_kinematic_structure_entities_by_name(
        name="milk.stl"
    )[0]

    assert tf_wrapper.wait_for_transform(
        target_frame="apartment/apartment_root",
        source_frame="pr2/base_footprint",
        timeout=Duration(seconds=1.0),
        time=Time(),
    )

    assert tf_wrapper.wait_for_transform(
        target_frame="odom_combined",
        source_frame=str(milk.name),
        timeout=Duration(seconds=1.0),
        time=Time(),
    )

    # delete dofs
    with pr2_apartment_world.modify_world():
        new_connection = FixedConnection(
            parent=milk.parent_kinematic_structure_entity, child=milk
        )
        pr2_apartment_world.remove_connection(connection=milk.parent_connection)
        pr2_apartment_world.add_connection(connection=new_connection)

    assert tf_wrapper.wait_for_transform(
        target_frame="odom_combined",
        source_frame=str(milk.name),
        timeout=Duration(seconds=1.0),
        time=Time(),
    )

    # add dofs
    with pr2_apartment_world.modify_world():
        new_connection = Connection6DoF.create_with_dofs(
            world=pr2_apartment_world,
            parent=milk.parent_kinematic_structure_entity,
            child=milk,
        )
        pr2_apartment_world.remove_connection(connection=milk.parent_connection)
        pr2_apartment_world.add_connection(connection=new_connection)

    assert tf_wrapper.wait_for_transform(
        target_frame="odom_combined",
        source_frame=str(milk.name),
        timeout=Duration(seconds=1.0),
        time=Time(),
    )

    # delete body
    with pr2_apartment_world.modify_world():
        pr2_apartment_world.remove_connection(connection=milk.parent_connection)
        pr2_apartment_world.remove_kinematic_structure_entity(
            kinematic_structure_entity=milk
        )

    # make sure wrapper forgets about it too
    tf_wrapper.tf_buffer.clear()
    assert not tf_wrapper.wait_for_transform(
        target_frame="odom_combined",
        source_frame=str(milk.name),
        timeout=Duration(seconds=1.0),
        time=Time(),
    )

    # add body back
    with pr2_apartment_world.modify_world():
        new_connection = Connection6DoF.create_with_dofs(
            world=pr2_apartment_world,
            parent=pr2_apartment_world.root,
            child=milk,
        )
        pr2_apartment_world.add_connection(connection=new_connection)

    assert tf_wrapper.wait_for_transform(
        target_frame="odom_combined",
        source_frame=str(milk.name),
        timeout=Duration(seconds=1.0),
        time=Time(),
    )


def test_tf_publisher_with_Regions(rclpy_node, pr2_world_state_reset):
    tf_wrapper = TFWrapper(node=rclpy_node)
    tf_publisher = TFPublisher(
        node=rclpy_node,
        _world=pr2_world_state_reset,
    )

    assert tf_wrapper.wait_for_transform(
        target_frame="odom_combined",
        source_frame="pr2/base_footprint",
        timeout=Duration(seconds=1.0),
        time=Time(),
    )
    region = Region(name=PrefixedName(name="region"))
    connection = FixedConnection(parent=pr2_world_state_reset.root, child=region)
    with pr2_world_state_reset.modify_world():
        pr2_world_state_reset.add_region(region=region)
        pr2_world_state_reset.add_connection(connection=connection)


def test_empty_world(rclpy_node):
    world = World()

    tf_wrapper = TFWrapper(node=rclpy_node)
    tf_publisher = TFPublisher(
        node=rclpy_node,
        _world=world,
    )
    assert not tf_wrapper.wait_for_transform(
        target_frame="muh1",
        source_frame="muh2",
        timeout=Duration(seconds=0.5),
        time=Time(),
    )


def test_static_world(rclpy_node):
    world = World()
    with world.modify_world():
        body1 = Body(name=PrefixedName(name="body1"))
        body2 = Body(name=PrefixedName(name="body2"))
        body3 = Body(name=PrefixedName(name="body3"))
        body4 = Body(name=PrefixedName(name="body4"))
        body5 = Body(name=PrefixedName(name="body5"))

        body1_C_body2 = FixedConnection(parent=body1, child=body2)
        world.add_connection(connection=body1_C_body2)
        body2_C_body3 = FixedConnection(parent=body2, child=body3)
        world.add_connection(connection=body2_C_body3)

        body1_C_body4 = FixedConnection(parent=body1, child=body4)
        world.add_connection(connection=body1_C_body4)
        body4_C_body5 = FixedConnection(parent=body4, child=body5)
        world.add_connection(connection=body4_C_body5)

    tf_wrapper = TFWrapper(node=rclpy_node)
    tf_publisher = TFPublisher(
        node=rclpy_node,
        _world=world,
        ignored_kinematic_structure_entities={body2, body3, body5},
    )

    # body1 not ignored -> publish
    assert tf_wrapper.wait_for_transform(
        target_frame=str(body1.name),
        source_frame=str(body2.name),  # ignored
        timeout=Duration(seconds=1.0),
        time=Time(),
    )

    # both parent and child are ignored -> no publish
    assert not tf_wrapper.wait_for_transform(
        target_frame=str(body2.name),  # ignored
        source_frame=str(body3.name),  # ignored
        timeout=Duration(seconds=1.0),
        time=Time(),
    )

    # both parent and child are not ignored -> publish
    assert tf_wrapper.wait_for_transform(
        target_frame=str(body1.name),
        source_frame=str(body4.name),
        timeout=Duration(seconds=1.0),
        time=Time(),
    )

    # body4 not ignored -> publish
    assert tf_wrapper.wait_for_transform(
        target_frame=str(body4.name),
        source_frame=str(body5.name),  # ignored
        timeout=Duration(seconds=1.0),
        time=Time(),
    )


def test_static_world2(rclpy_node):
    world = World()
    with world.modify_world():
        body1 = Body(name=PrefixedName(name="body1"))
        body2 = Body(name=PrefixedName(name="body2"))

        body1_C_body2 = FixedConnection(parent=body1, child=body2)
        world.add_connection(connection=body1_C_body2)

    tf_wrapper = TFWrapper(node=rclpy_node)
    tf_publisher = TFPublisher(
        node=rclpy_node,
        _world=world,
        ignored_kinematic_structure_entities={body2},
    )

    # even though body2 is ignored, there is no other transform for body1, so we need to publish anyway
    assert tf_wrapper.wait_for_transform(
        target_frame=str(body1.name),
        source_frame=str(body2.name),
        timeout=Duration(seconds=1.0),
        time=Time(),
    )


def test_double_tf_publisher(rclpy_node, pr2_world_state_reset):
    tf_publisher = TFPublisher.create_with_ignore_existing_tf(
        node=rclpy_node,
        world=pr2_world_state_reset,
        wait_for_existing_tf=0,
    )
    all_frames = [
        str(kse.name) for kse in pr2_world_state_reset.kinematic_structure_entities
    ]
    # we have to patch this, because the tf wrapper inside the call won't receive any tf messages,
    # because other publisher is not ticked.
    with patch.object(TFWrapper, "get_tf_frames", return_value=all_frames):
        tf_publisher2 = TFPublisher.create_with_ignore_existing_tf(
            node=rclpy_node,
            world=pr2_world_state_reset,
            wait_for_existing_tf=0,
        )
    tf_publisher2.tf_pub.publish = MagicMock()
    with pr2_world_state_reset.modify_world():
        pr2_world_state_reset.state.positions[0] += 0.1

    assert tf_publisher2.tf_pub.publish.called
    published_msg = tf_publisher2.tf_pub.publish.call_args[0][0]
    assert len(published_msg.transforms) == 0


# %% listening to tf only while it is needed


def test_a_stopped_tf_wrapper_no_longer_listens(rclpy_node) -> None:
    subscriptions_before = list(rclpy_node.subscriptions)
    tf_wrapper = TFWrapper(node=rclpy_node)

    tf_wrapper.stop()

    assert list(rclpy_node.subscriptions) == subscriptions_before


def test_looking_for_existing_frames_leaves_no_listener_behind(
    rclpy_node, pr2_world_state_reset
) -> None:
    """
    The frames other publishers broadcast are only looked up once, so listening to every
    tf message afterwards would only cost time.
    """
    subscriptions_before = list(rclpy_node.subscriptions)

    tf_publisher = TFPublisher.create_with_ignore_existing_tf(
        node=rclpy_node, world=pr2_world_state_reset, wait_for_existing_tf=0
    )

    assert list(rclpy_node.subscriptions) == subscriptions_before
    tf_publisher.stop()


# %% fixed transforms are published once


def world_with_a_fixed_and_a_moving_body() -> tuple[World, Body, Body]:
    """
    Build a world whose root carries one body on a fixed connection and one on a
    connection with degrees of freedom.
    """
    world, (fixed,) = world_with_bodies("table")
    moving = Body(name=PrefixedName(name="cup"))
    with world.modify_world():
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                world=world, parent=world.root, child=moving
            )
        )
    return world, fixed, moving


def test_only_moving_transforms_are_republished_on_a_state_change(
    rclpy_node, ros_publishers
) -> None:
    world, fixed, moving = world_with_a_fixed_and_a_moving_body()

    tf_publisher = ros_publishers.adopt(
        publisher=TFPublisher(node=rclpy_node, _world=world)
    )

    assert {
        transform.child_frame_id
        for transform in tf_publisher.tf_model_callback.tf_message.transforms
    } == {str(moving.name)}


def test_a_listener_joining_later_still_receives_the_fixed_transforms(
    rclpy_node, ros_publishers
) -> None:
    world, fixed, moving = world_with_a_fixed_and_a_moving_body()
    ros_publishers.adopt(publisher=TFPublisher(node=rclpy_node, _world=world))

    tf_wrapper = TFWrapper(node=rclpy_node)

    assert tf_wrapper.wait_for_transform(
        target_frame=str(world.root.name),
        source_frame=str(fixed.name),
        timeout=Duration(seconds=1.0),
        time=Time(),
    )
    tf_wrapper.stop()


def test_a_fixed_body_added_later_reaches_a_listener_joining_afterwards(
    rclpy_node, ros_publishers
) -> None:
    world, fixed, moving = world_with_a_fixed_and_a_moving_body()
    ros_publishers.adopt(publisher=TFPublisher(node=rclpy_node, _world=world))
    shelf = attach_body(world, "shelf")

    tf_wrapper = TFWrapper(node=rclpy_node)

    assert tf_wrapper.wait_for_transform(
        target_frame=str(world.root.name),
        source_frame=str(shelf.name),
        timeout=Duration(seconds=1.0),
        time=Time(),
    )
    tf_wrapper.stop()


# %% tf frame naming


def world_with_bodies(*names: str) -> tuple[World, list[Body]]:
    """
    Build a world whose root carries one body per given name.
    """
    world = World()
    root = Body(name=PrefixedName(name="map"))
    bodies = [Body(name=PrefixedName(name=name)) for name in names]
    with world.modify_world():
        world.add_body(body=root)
        for body in bodies:
            world.add_connection(connection=FixedConnection(parent=root, child=body))
    return world, bodies


def attach_body(world: World, name: str) -> Body:
    body = Body(name=PrefixedName(name=name))
    with world.modify_world():
        world.add_connection(connection=FixedConnection(parent=world.root, child=body))
    return body


def test_frame_is_named_after_the_entity():
    world, (milk,) = world_with_bodies("milk")

    assert TfFrameNames().assign(entity=milk) == "milk"


def test_a_prefix_is_put_in_front_of_every_frame_name():
    world, (milk,) = world_with_bodies("milk")
    frame_names = TfFrameNames(prefix="copy/")

    assert frame_names.assign(entity=milk) == f"{frame_names.prefix}milk"


def test_a_prefixed_tree_hangs_under_the_root_of_the_unprefixed_one(rclpy_node):
    """
    A copy of a world published under a prefix is joined to the tree of the world it
    copies at their common root, so both can be shown in one fixed frame.
    """
    world, (milk,) = world_with_bodies("milk")
    frame_names = TfFrameNames(prefix="copy/")
    tf_wrapper = TFWrapper(node=rclpy_node)

    TFPublisher(node=rclpy_node, _world=world, frame_names=frame_names)

    assert tf_wrapper.wait_for_transform(
        target_frame=str(world.root.name),
        source_frame=frame_names.assign(entity=milk),
        timeout=Duration(seconds=1.0),
        time=Time(),
    )


def test_first_of_two_equally_named_bodies_keeps_the_plain_frame_name():
    world, (first, second) = world_with_bodies("milk", "milk")
    frame_names = TfFrameNames()

    assert frame_names.assign(entity=first) == "milk"
    assert frame_names.assign(entity=second) == f"milk_{second.id.hex}"


def test_frame_names_are_reused_on_every_republish():
    world, (first, second) = world_with_bodies("milk", "milk")
    frame_names = TfFrameNames()
    published = [frame_names.assign(entity=first), frame_names.assign(entity=second)]

    assert [
        frame_names.assign(entity=first),
        frame_names.assign(entity=second),
    ] == published


def test_a_body_arriving_later_does_not_rename_the_bodies_already_published():
    world, (first,) = world_with_bodies("milk")
    frame_names = TfFrameNames()
    published = frame_names.assign(entity=first)

    frame_names.assign(entity=attach_body(world, "milk"))

    assert frame_names.assign(entity=first) == published


def test_removing_a_body_leaves_the_frame_name_of_the_other_one_alone():
    world, (first, second) = world_with_bodies("milk", "milk")
    frame_names = TfFrameNames()
    frame_names.assign(entity=first)
    published = frame_names.assign(entity=second)

    with world.modify_world():
        world.remove_kinematic_structure_entity(kinematic_structure_entity=first)

    assert frame_names.assign(entity=second) == published


def published_child_frames(tf_publisher: TFPublisher) -> set[str]:
    """
    The tf frames the publisher broadcasts a transform for, on every state change or
    once per model change.
    """
    callback = tf_publisher.tf_model_callback
    return {
        transform.child_frame_id
        for message in (callback.tf_message, callback.static_tf_message)
        for transform in message.transforms
    }


def publisher_ignoring_existing_frames(
    world: World, node: Node, existing_frames: list[str]
) -> TFPublisher:
    """
    Build a publisher for a world whose tf tree already carries the given frames.
    """
    with patch.object(TFWrapper, "get_tf_frames", return_value=existing_frames):
        return TFPublisher.create_with_ignore_existing_tf(
            node=node, world=world, wait_for_existing_tf=0
        )


def test_a_body_another_publisher_broadcasts_keeps_that_frame_name(rclpy_node):
    world, (odom, milk) = world_with_bodies("odom_combined", "milk")

    tf_publisher = publisher_ignoring_existing_frames(
        world, rclpy_node, [str(odom.name)]
    )

    assert published_child_frames(tf_publisher) == {str(odom.name), str(milk.name)}


def test_two_equally_named_bodies_another_publisher_broadcasts_get_a_frame_each(
    rclpy_node,
):
    world, (first, second) = world_with_bodies("milk", "milk")

    tf_publisher = publisher_ignoring_existing_frames(
        world, rclpy_node, [str(first.name)]
    )

    assert published_child_frames(tf_publisher) == {
        str(first.name),
        f"{second.name}_{second.id.hex}",
    }


def test_two_equally_named_bodies_reach_the_tree_as_two_frames(rclpy_node):
    world, (first, second) = world_with_bodies("milk", "milk")
    tf_wrapper = TFWrapper(node=rclpy_node)
    TFPublisher(node=rclpy_node, _world=world)

    assert tf_wrapper.wait_for_transform(
        target_frame="map",
        source_frame="milk",
        timeout=Duration(seconds=1.0),
        time=Time(),
    )
    published_frames = set(tf_wrapper.get_tf_frames())
    told_apart_by_identifier = {
        f"milk_{first.id.hex}",
        f"milk_{second.id.hex}",
    }

    assert len(published_frames & told_apart_by_identifier) == 1


def test_a_body_named_after_a_path_keeps_its_slashes_in_its_frame(
    rclpy_node, ros_publishers
) -> None:
    """
    A body named after its prim's path below a scene's root, as
    :class:`~semantic_digital_twin.adapters.usd.parser.USDComponentParser` names them,
    is published and looked up under its prefixed name, slashes and all.
    """
    world = World()
    with world.modify_world():
        scene = Body(name=PrefixedName(name="scene", prefix="clinic"))
        chair = Body(
            name=PrefixedName(name="Meshes/Assets/Chair/Actor_0003", prefix="clinic")
        )
        world.add_connection(connection=FixedConnection(parent=scene, child=chair))
    ros_publishers.adopt(publisher=TFPublisher(node=rclpy_node, _world=world))

    tf_wrapper = TFWrapper(node=rclpy_node)

    assert tf_wrapper.wait_for_transform(
        target_frame="clinic/scene",
        source_frame="clinic/Meshes/Assets/Chair/Actor_0003",
        timeout=Duration(seconds=1.0),
        time=Time(),
    )
    tf_wrapper.stop()
