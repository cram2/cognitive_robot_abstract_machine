from pathlib import Path
from xml.etree import ElementTree as ET

from semantic_digital_twin.adapters.mjcf import MJCFParser
from semantic_digital_twin.adapters.robocasa_dataset.loader import (
    RoboCasaDatasetLoader,
    _category_from_class_name,
    _mjcf_document_from_element_copy,
    _parse_robosuite_mjcf,
)
from semantic_digital_twin.adapters.robocasa_dataset.semantics import (
    RoboCasaKitchenApplianceCategory,
    RoboCasaKitchenApplianceResolver,
    RoboCasaObjectCategory,
    RoboCasaObjectResolver,
)
from semantic_digital_twin.semantic_annotations.natural_language import (
    NaturalLanguageWithTypeDescription,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Apple,
    Cabinet,
    Door,
    Handle,
    Microwave,
)

ROBOCASA_RESOURCES_DIR = (
    Path(__file__).resolve().parents[3]
    / "semantic_digital_twin"
    / "resources"
    / "robocasa"
)


def test_kitchen_appliance_resolver_resolves_known_category():
    resolver = RoboCasaKitchenApplianceResolver()
    assert resolver.resolve(category="cabinet") is Cabinet
    assert resolver.resolve(category="MICROWAVE") is Microwave


def test_kitchen_appliance_resolver_returns_none_for_unknown_category():
    resolver = RoboCasaKitchenApplianceResolver()
    assert resolver.resolve(category="paper_towel_holder") is None


def test_kitchen_appliance_resolver_resolves_compound_class_name():
    resolver = RoboCasaKitchenApplianceResolver()
    assert resolver.resolve(category="HingeCabinet") is Cabinet
    assert resolver.resolve(category="hinge_cabinet") is Cabinet


def test_kitchen_appliance_resolver_resolves_enum_category():
    resolver = RoboCasaKitchenApplianceResolver()
    assert (
        resolver.resolve(category=RoboCasaKitchenApplianceCategory.CABINET) is Cabinet
    )


def test_object_resolver_resolves_known_category():
    resolver = RoboCasaObjectResolver()
    assert resolver.resolve(category="apple") is Apple


def test_object_resolver_returns_none_for_unknown_category():
    resolver = RoboCasaObjectResolver()
    assert resolver.resolve(category="blender") is None


def test_object_resolver_resolves_enum_category():
    resolver = RoboCasaObjectResolver()
    assert resolver.resolve(category=RoboCasaObjectCategory.APPLE) is Apple


def test_category_from_class_name_converts_upper_camel_case():
    assert _category_from_class_name("HingeCabinet") == "hinge_cabinet"
    assert _category_from_class_name("Sink") == "sink"


def test_mjcf_document_from_element_copy_wraps_element_in_worldbody():
    fixture_body = ET.fromstring(
        '<body name="hinge_cabinet_main"><geom type="box" size="0.3 0.3 0.5"/></body>'
    )

    document = _mjcf_document_from_element_copy(fixture_body)

    root = ET.fromstring(document)
    assert root.tag == "mujoco"
    assert root.find("worldbody/body").attrib["name"] == "hinge_cabinet_main"


def test_mjcf_document_from_element_copy_does_not_mutate_original_element():
    fixture_body = ET.fromstring(
        '<body name="hinge_cabinet_main"><geom type="box" size="0.3 0.3 0.5"/></body>'
    )

    _mjcf_document_from_element_copy(fixture_body)

    # the original element must be unchanged, i.e. a copy (not the element itself) was reparented
    # into the new document
    assert [child.tag for child in fixture_body] == ["geom"]
    assert fixture_body.attrib["name"] == "hinge_cabinet_main"


def test_mjcf_document_from_element_copy_is_parseable_by_mjcf_parser():
    fixture_body = ET.fromstring(
        '<body name="hinge_cabinet_main">'
        '<inertial mass="5.0" pos="0 0 0" diaginertia="1 1 1"/>'
        '<geom type="box" size="0.3 0.3 0.5" contype="1" conaffinity="1" group="3"/>'
        "</body>"
    )

    world = MJCFParser.from_xml_string(
        xml_string=_mjcf_document_from_element_copy(fixture_body)
    ).create_world()

    assert world.get_body_by_name(name="hinge_cabinet_main") is not None


ROBOSUITE_STYLE_GEOM_GROUPS_MJCF = """
<mujoco>
  <worldbody>
    <body name="base">
      <geom type="box" size="0.1 0.1 0.1" rgba="1 0 0 1"/>
      <geom type="box" size="0.1 0.1 0.1" group="1" rgba="0 1 0 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_parse_robosuite_mjcf_excludes_default_group_geoms_from_visuals():
    """
    Robosuite's own convention (confirmed against its own ``mjcf_utils.sort_elements``) treats
    a geom with an unset ``group`` as collision-only, reserving group 1 for visual geoms - the
    opposite of this project's own MJCF convention. ``_parse_robosuite_mjcf`` must relabel that
    default-group geom before parsing, or it would be parsed as visible, as it would be by the
    unmodified, convention-agnostic ``MJCFParser`` alone.
    """
    world = _parse_robosuite_mjcf(
        MJCFParser.from_xml_string(xml_string=ROBOSUITE_STYLE_GEOM_GROUPS_MJCF)
    )
    base = world.get_kinematic_structure_entity_by_name(name="base")

    visual_colors = {
        tuple(shape.color.to_red_green_blue_opacity()) for shape in base.visual.shapes
    }
    assert (1.0, 0.0, 0.0, 1.0) not in visual_colors
    assert (0.0, 1.0, 0.0, 1.0) in visual_colors


def test_parse_robosuite_mjcf_keeps_default_group_geoms_collidable():
    """
    Relabelling a default-group geom to ONLY_COLLIDABLE must only affect its visibility, not
    whether it still collides - the whole point of RoboCasa's collision-decomposition proxy
    geoms is to still be collided with.
    """
    world = _parse_robosuite_mjcf(
        MJCFParser.from_xml_string(xml_string=ROBOSUITE_STYLE_GEOM_GROUPS_MJCF)
    )
    base = world.get_kinematic_structure_entity_by_name(name="base")

    assert len(base.collision.shapes) == 2


def test_attach_semantic_annotation_uses_kitchen_appliance_resolver():
    world = MJCFParser(
        file_path=str(ROBOCASA_RESOURCES_DIR / "cabinet_fixture.xml")
    ).create_world()
    body = world.get_body_by_name(name="hinge_cabinet_main")

    loader = RoboCasaDatasetLoader()
    loader._attach_semantic_annotation(world=world, body=body, category="cabinet")

    annotations = world.get_semantic_annotations_by_type(
        semantic_annotation_type=Cabinet
    )
    assert len(annotations) == 1
    assert annotations[0].root == body


def test_attach_semantic_annotation_falls_back_to_natural_language():
    world = MJCFParser(
        file_path=str(ROBOCASA_RESOURCES_DIR / "cabinet_fixture.xml")
    ).create_world()
    body = world.get_body_by_name(name="hinge_cabinet_main")

    loader = RoboCasaDatasetLoader()
    loader._attach_semantic_annotation(
        world=world, body=body, category="paper_towel_holder"
    )

    annotations = world.get_semantic_annotations_by_type(
        semantic_annotation_type=NaturalLanguageWithTypeDescription
    )
    assert len(annotations) == 1
    assert annotations[0].type_description == "paper_towel_holder"


def test_attach_semantic_annotation_attaches_door_and_handle_sub_parts():
    world = MJCFParser(
        file_path=str(ROBOCASA_RESOURCES_DIR / "cabinet_fixture.xml")
    ).create_world()
    body = world.get_body_by_name(name="hinge_cabinet_main")
    door_body = world.get_body_by_name(name="hinge_cabinet_door")

    loader = RoboCasaDatasetLoader()
    loader._attach_semantic_annotation(world=world, body=body, category="cabinet")

    [cabinet] = world.get_semantic_annotations_by_type(semantic_annotation_type=Cabinet)
    [door] = world.get_semantic_annotations_by_type(semantic_annotation_type=Door)
    [handle] = world.get_semantic_annotations_by_type(semantic_annotation_type=Handle)

    assert door in cabinet.doors
    assert door.root.name.name == "hinge_cabinet_door"

    assert door.handle == handle
    assert handle.root.name.name == "hinge_cabinet_handle"

    # the door's real hinge joint (parsed from the fixture's MJCF) must not have been disturbed by
    # recording the part-whole relationship
    assert door_body.parent_connection.behaves_like_a_revolute_connection
    assert door_body.parent_kinematic_structure_entity == body


def test_find_body_returns_none_for_missing_body():
    world = MJCFParser(
        file_path=str(ROBOCASA_RESOURCES_DIR / "cabinet_fixture.xml")
    ).create_world()
    assert RoboCasaDatasetLoader._find_body(world=world, name="does_not_exist") is None


def test_find_body_falls_back_to_prefix_match():
    world = MJCFParser(
        file_path=str(ROBOCASA_RESOURCES_DIR / "cabinet_fixture.xml")
    ).create_world()

    body = RoboCasaDatasetLoader._find_body(world=world, name="hinge_cabinet")

    assert body is not None
    assert body.name.name == "hinge_cabinet_main"


def test_apply_object_semantics_annotates_body_with_collision_not_root():
    world = MJCFParser(
        file_path=str(ROBOCASA_RESOURCES_DIR / "cabinet_fixture.xml")
    ).create_world()

    loader = RoboCasaDatasetLoader()
    loader._apply_object_semantics(world=world, category="cabinet")

    annotations = world.get_semantic_annotations_by_type(
        semantic_annotation_type=Cabinet
    )
    assert len(annotations) == 1
    assert annotations[0].root.name.name == "hinge_cabinet_main"
    assert annotations[0].root != world.root
