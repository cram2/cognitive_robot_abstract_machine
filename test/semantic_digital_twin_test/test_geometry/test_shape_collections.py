from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Sphere
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body


def test_post_init_transformation():
    w = World()
    root = Body(name=PrefixedName(name="root"))
    b1 = Body(name=PrefixedName(name="b1"))

    with w.modify_world():
        w.add_connection(
            connection=FixedConnection(
                parent=root,
                child=b1,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=1, reference_frame=root
                ),
            )
        )

    shape = Sphere(
        radius=1,
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=3, reference_frame=root
        ),
    )
    shape_collection = ShapeCollection(
        shapes=[shape],
        reference_frame=b1,
    )
    shape_collection.transform_all_shapes_to_own_frame()
    assert shape.origin.reference_frame == b1
    assert shape.origin.position.x == 2.0

    shape = Sphere(
        radius=1,
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=3, reference_frame=root
        ),
    )

    shape_collection = ShapeCollection(reference_frame=b1)
    shape_collection.append(shape=shape)
    shape_collection.transform_all_shapes_to_own_frame()
    assert shape.origin.reference_frame == b1
    assert shape.origin.position.x == 2.0
