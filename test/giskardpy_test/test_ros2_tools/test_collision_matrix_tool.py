import importlib.util
import math
import os
import select
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
from lxml import etree
from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import QApplication
from typing_extensions import Any, Iterator

from krrood.patterns.called_positionally import called_positionally
from semantic_digital_twin.adapters.srdf import (
    CollisionSRDF,
    SRDFAttribute,
    SRDFElement,
)
from semantic_digital_twin.adapters.ros.visualization.viz_marker import (
    VizMarkerPublisher,
)
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck
from semantic_digital_twin.collision_checking.collision_rules import (
    SelfCollisionMatrixRule,
)
from semantic_digital_twin.collision_checking.collision_sphere_fitting import (
    SphereFitAccuracy,
    SphereFitOptions,
)
from semantic_digital_twin.exceptions import WorldEntityNotFoundError
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world_description.geometry import Sphere

# Mock PyQt5
QtWidgets = MagicMock()


class MockQWidget:
    def __init__(self, *args, **kwargs):
        pass

    @called_positionally
    def setLayout(self, layout):
        pass

    @called_positionally
    def setWindowTitle(self, title):
        pass

    @called_positionally
    def setMinimumSize(self, w, h):
        pass

    @called_positionally
    def setCentralWidget(self, widget):
        pass

    @called_positionally
    def setDisabled(self, active):
        pass

    def show(self):
        pass


QtWidgets.QWidget = MockQWidget
QtWidgets.QMainWindow = MockQWidget
QtWidgets.QDialog = MockQWidget
QtWidgets.QTableWidget = MockQWidget
QtWidgets.QCheckBox = MockQWidget
QtWidgets.QProgressBar = MockQWidget
QtWidgets.QLabel = MockQWidget
QtWidgets.QFrame = MockQWidget
QtWidgets.QScrollArea = MockQWidget


@contextmanager
def substituted_modules(substitutes: dict[str, Any]) -> Iterator[None]:
    """
    Makes imports of the given module names resolve to their substitutes inside the
    block, and to what they resolved to before once it is left.

    A submodule of a package that is imported already is also substituted as the
    attribute of that package, which ``from package import submodule`` reads first.

    :param substitutes: The substitute of each module name.
    """
    replaced_modules = {
        name: sys.modules[name] for name in substitutes if name in sys.modules
    }
    with ExitStack() as package_attributes:
        for name, substitute in substitutes.items():
            package_name, _, attribute = name.rpartition(".")
            if package_name in sys.modules and package_name not in substitutes:
                package_attributes.enter_context(
                    patch.object(
                        sys.modules[package_name], attribute, substitute, create=True
                    )
                )
        sys.modules.update(substitutes)
        try:
            yield
        finally:
            for name in substitutes:
                del sys.modules[name]
            sys.modules.update(replaced_modules)


# Import the tool
def import_tool(*, path: str, module_name: str) -> ModuleType:
    """
    :param path: The path of the tool.
    :param module_name: The name to import the tool under.
    :return: The tool as a module of its own.
    """
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


tool_path = os.path.abspath(
    files("giskardpy").joinpath("../../scripts/ros2-tools/collision_matrix_tool.py")
)
# Mock PyQt5 and ROS 2 only while importing the tool
with substituted_modules(
    {
        "giskardpy.middleware.ros2": MagicMock(),
        "semantic_digital_twin.adapters.ros.background_node": MagicMock(),
        "PyQt5": MagicMock(),
        "PyQt5.QtCore": MagicMock(),
        "PyQt5.QtGui": MagicMock(),
        "PyQt5.QtWidgets": QtWidgets,
    }
):
    tool = import_tool(path=tool_path, module_name="collision_matrix_tool")
tool_with_qt = import_tool(path=tool_path, module_name="collision_matrix_tool_with_qt")
from collision_matrix_tool import (
    DisableCollisionReason,
    FileChooser,
    FilePurpose,
    RobotFile,
    SelfCollisionMatrixInterface,
    SphereView,
)

STARTUP_TIMEOUT_SECONDS = 120
"""
How long the launched tool may take to report that it is ready before the test gives up
on it.
"""


def wait_until_ready(process: subprocess.Popen) -> None:
    """
    Read the launched tool's output until it reports that it is ready, and fail the test
    if it exits or does not report it within :data:`STARTUP_TIMEOUT_SECONDS`.
    """
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    output = []
    while time.monotonic() < deadline:
        readable, _, _ = select.select(
            [process.stdout], [], [], deadline - time.monotonic()
        )
        if not readable:
            break
        line = process.stdout.readline().decode()
        if not line:
            pytest.fail(f"Script exited before it was ready:\n{''.join(output)}")
        if tool.StatusMessage.READY in line:
            return
        output.append(line)
    pytest.fail(f"Script was not ready in time:\n{''.join(output)}")


@pytest.fixture
def interface():
    with patch("collision_matrix_tool.VizMarkerPublisher"):
        return SelfCollisionMatrixInterface()


def test_load_urdf(interface):
    pr2_xacro_path = (
        "package://iai_pr2_description/robots/pr2_with_ft2_cableguide.xacro"
    )
    interface.load_urdf(urdf_path=pr2_xacro_path)
    assert len(interface.world.bodies) > 0


def spheres_of_robot(
    interface: SelfCollisionMatrixInterface,
) -> dict[str, list[list[float]]]:
    """
    :return: The center and the radius of each collision sphere of the robot of the
        tool, in the frame of its link, by the name of the link.
    """
    return {
        body.name.name: [
            [*sphere.origin.to_np()[:3, 3], sphere.radius]
            for sphere in body.collision_spheres
        ]
        for body in interface.robot.bodies
        if body.collision_spheres
    }


def test_saving_to_another_srdf_file_keeps_the_loaded_spheres(interface, tmp_path):
    """
    The tool writes the spheres it loaded if they are not edited.
    """
    saved_file = tmp_path / "saved.srdf"
    interface.load_urdf(urdf_path=PR2.get_ros_file_path())
    interface.load_srdf(srdf_path=str(PR2.collision_srdf_file))
    loaded_spheres = spheres_of_robot(interface)

    interface.safe_srdf(file_path=str(saved_file))
    interface.load_urdf(urdf_path=PR2.get_ros_file_path())
    interface.load_srdf(srdf_path=str(saved_file))

    assert spheres_of_robot(interface) == loaded_spheres


def test_loading_another_robot_forgets_the_spheres(interface):
    interface.load_urdf(urdf_path=PR2.get_ros_file_path())
    interface.load_srdf(srdf_path=str(PR2.collision_srdf_file))

    interface.load_urdf(urdf_path=PR2.get_ros_file_path())

    assert spheres_of_robot(interface) == {}


def test_another_robot_is_published_under_the_names_of_its_links(interface):
    """
    RViz shows the markers of the new robot only if its tf tree joins the fixed frame,
    which is the plain name of the world root.
    """
    interface.load_urdf(urdf_path=PR2.get_ros_file_path())

    interface.load_urdf(urdf_path=PR2.get_ros_file_path())

    frame_names = interface.sphere_publisher.tf_publisher.tf_model_callback.frame_names
    entities = interface.world.kinematic_structure_entities
    assert [frame_names.assign(entity=entity) for entity in entities] == [
        str(entity.name) for entity in entities
    ]


def test_loading_another_robot_deletes_the_markers_of_the_previous_one(interface):
    interface.load_urdf(urdf_path=PR2.get_ros_file_path())
    previous_publishers = [interface.mesh_publisher, interface.sphere_publisher]

    with ExitStack() as stack:
        deletions = [
            stack.enter_context(patch.object(publisher, "delete_markers"))
            for publisher in previous_publishers
        ]
        interface.load_urdf(urdf_path=PR2.get_ros_file_path())

    assert [deletion.call_count for deletion in deletions] == [1, 1]
    assert VizMarkerPublisher.all_callbacks_of_this_type_from_world(
        world=interface.world
    ) == [interface.mesh_publisher, interface.sphere_publisher]


def test_spheres_of_disabled_links_are_not_saved(interface, tmp_path):
    saved_file = tmp_path / "saved.srdf"
    interface.load_urdf(urdf_path=PR2.get_ros_file_path())
    interface.load_srdf(srdf_path=str(PR2.collision_srdf_file))
    loaded_spheres = spheres_of_robot(interface)
    disabled_link = "r_forearm_link"

    interface.remove_body(body=interface.world.get_body_by_name(name=disabled_link))
    interface.safe_srdf(file_path=str(saved_file))
    interface.load_srdf(srdf_path=str(saved_file))

    del loaded_spheres[disabled_link]
    assert spheres_of_robot(interface) == loaded_spheres


def test_the_matrix_is_computed_with_the_selected_spheres(interface_with_spheres):
    """
    A link whose spheres were removed is checked by its exact shape again, and one with
    other spheres by these.
    """
    expected_spheres = spheres_of_robot(interface_with_spheres)
    editor = interface_with_spheres.sphere_editor
    without_spheres, with_other_spheres = (
        interface_with_spheres.world.get_body_by_name(name=link_name)
        for link_name in ("r_forearm_link", "l_forearm_link")
    )
    editor.histories[without_spheres].add_fit(fit=None)
    del expected_spheres[without_spheres.name.name]
    editor.add_spheres(body=with_other_spheres, spheres=[Sphere(radius=0.2)])
    expected_spheres[with_other_spheres.name.name] = [[0, 0, 0, 0.2]]

    checked_spheres = {}

    def record_checked_spheres(**_: Any) -> dict[CollisionCheck, Any]:
        checked_spheres.update(spheres_of_robot(interface_with_spheres))
        return {}

    with patch.object(
        SelfCollisionMatrixRule,
        "compute_self_collision_matrix",
        side_effect=record_checked_spheres,
    ):
        interface_with_spheres.compute_self_collision_matrix(progress_bar=MagicMock())

    assert checked_spheres == expected_spheres


@pytest.fixture
def interface_with_spheres(interface):
    """
    :return: An interface that loaded the PR2 and its spheres.
    """
    interface.load_urdf(urdf_path=PR2.get_ros_file_path())
    interface.load_srdf(srdf_path=str(PR2.collision_srdf_file))
    return interface


def test_spheres_are_shown_inside_transparent_meshes(interface_with_spheres):
    """
    RViz shows the meshes and the spheres on them at once, each with its own opacity.
    """
    view = SphereView(mesh_opacity=0.2, sphere_opacity=0.7)

    interface_with_spheres.show_spheres(selected_bodies=[], view=view)

    shown_spheres = {
        body.name.name: len(shapes)
        for body, shapes in (
            interface_with_spheres.sphere_publisher.shapes_of_bodies.items()
        )
    }
    assert shown_spheres == {
        body.name.name: len(spheres)
        for body, spheres in interface_with_spheres.spheres_of_bodies.items()
    }
    assert {
        shape.color.opacity
        for shapes in interface_with_spheres.sphere_publisher.shapes_of_bodies.values()
        for shape in shapes
    } == {view.sphere_opacity}
    assert {
        shape.color.opacity
        for body in interface_with_spheres.bodies
        for shape in body.collision.shapes
    } == {view.mesh_opacity}


def test_only_the_selected_links_can_be_shown(interface_with_spheres):
    selected_body = interface_with_spheres.world.get_body_by_name(name="r_forearm_link")
    view = SphereView(only_selected=True)

    interface_with_spheres.show_spheres(selected_bodies=[selected_body], view=view)

    assert list(interface_with_spheres.sphere_publisher.shapes_of_bodies) == [
        selected_body
    ]
    assert {
        body
        for body in interface_with_spheres.bodies
        for shape in body.collision.shapes
        if shape.color.opacity > 0
    } == {selected_body}


def test_the_bodies_of_a_clicked_cell_are_highlighted_in_rviz(interface_with_spheres):
    """
    A color change modifies nothing in the world, so the mesh publisher must be told of
    it, or RViz keeps the old colors.
    """
    highlighted_bodies = (
        interface_with_spheres.world.get_body_by_name(name="r_forearm_link"),
        interface_with_spheres.world.get_body_by_name(name="base_link"),
    )
    with patch.object(
        interface_with_spheres.mesh_publisher, "notify_model_change"
    ) as notify_model_change:
        interface_with_spheres.dye_all_bodies_white_transparent(
            highlighted_bodies=highlighted_bodies
        )

    notify_model_change.assert_called_once()
    assert {
        body
        for body in interface_with_spheres.bodies
        for shape in body.collision.shapes
        if shape.color.opacity == 1.0
    } == set(highlighted_bodies)


def choose_file(
    *, settings_file: Path, file: RobotFile, purpose: FilePurpose, answer: str
) -> str:
    """
    Choose a file in a newly started tool.

    :param settings_file: The file in which the tool keeps its settings.
    :param file: The kind of file to choose.
    :param purpose: What to choose the file for.
    :param answer: The path chosen in the dialog, or an empty string to cancel it.
    :return: The path at which the dialog opened.
    """
    chooser = FileChooser(
        settings=QSettings(str(settings_file), QSettings.IniFormat), parent=MagicMock()
    )
    with patch("collision_matrix_tool.QFileDialog") as dialog:
        open_dialog = {
            FilePurpose.LOAD: dialog.getOpenFileName,
            FilePurpose.SAVE: dialog.getSaveFileName,
        }[purpose]
        open_dialog.return_value = (answer, "")
        assert chooser.choose_file(file=file, purpose=purpose) == (answer or None)
    return open_dialog.call_args.kwargs["directory"]


def test_each_file_dialog_opens_at_the_last_file_after_a_restart(tmp_path):
    settings_file = tmp_path / "settings.ini"
    chosen_paths = {file: str(tmp_path / f"robot, 1.{file}") for file in RobotFile}
    for file, path in chosen_paths.items():
        choose_file(
            settings_file=settings_file,
            file=file,
            purpose=FilePurpose.LOAD,
            answer=path,
        )

    assert {
        file: choose_file(
            settings_file=settings_file,
            file=file,
            purpose=FilePurpose.LOAD,
            answer="",
        )
        for file in RobotFile
    } == chosen_paths


@pytest.mark.parametrize("first_purpose", FilePurpose)
@pytest.mark.parametrize("second_purpose", FilePurpose)
def test_loading_and_saving_share_the_last_file(
    tmp_path, first_purpose, second_purpose
):
    settings_file = tmp_path / "settings.ini"
    chosen_path = str(tmp_path / "robot.srdf")
    choose_file(
        settings_file=settings_file,
        file=RobotFile.SRDF,
        purpose=first_purpose,
        answer=chosen_path,
    )

    assert (
        choose_file(
            settings_file=settings_file,
            file=RobotFile.SRDF,
            purpose=second_purpose,
            answer="",
        )
        == chosen_path
    )


def test_canceling_a_file_dialog_keeps_the_last_file(tmp_path):
    settings_file = tmp_path / "settings.ini"
    chosen_path = str(tmp_path / "robot.urdf")

    opened_at = [
        choose_file(
            settings_file=settings_file,
            file=RobotFile.URDF,
            purpose=FilePurpose.LOAD,
            answer=answer,
        )
        for answer in (chosen_path, "", "")
    ]

    assert opened_at == ["", chosen_path, chosen_path]


@pytest.fixture(scope="module")
def qt_application():
    """
    :return: A Qt application that needs no screen.
    """
    return QApplication(["test", "-platform", "offscreen"])


@pytest.fixture
def fit_options_box(qt_application):
    """
    :return: The real inputs for how spheres are fitted.
    """
    return tool_with_qt.SphereFitOptionsBox()


@dataclass(kw_only=True)
class LimitsChange:
    """
    Numbers entered one after the other as limits, and the limits they lead to.
    """

    entered_limits: list[tuple[str, int]]
    """
    The name of the input and the number entered in it, in their order.
    """

    resulting_limits: tuple[float, float]
    """
    The lower and the upper limit afterwards.
    """


@pytest.mark.parametrize(
    "change",
    [
        LimitsChange(
            entered_limits=[("fewest_spheres", 5), ("most_spheres", 4)],
            resulting_limits=(4, 4),
        ),
        LimitsChange(
            entered_limits=[("most_spheres", 4), ("fewest_spheres", 5)],
            resulting_limits=(5, 5),
        ),
        LimitsChange(
            entered_limits=[("most_spheres", 6), ("fewest_spheres", 3)],
            resulting_limits=(3, 6),
        ),
    ],
)
def test_each_sphere_count_limit_moves_the_other_along(fit_options_box, change):
    inputs = {
        "fewest_spheres": fit_options_box.fewest_spheres,
        "most_spheres": fit_options_box.most_spheres,
    }

    for name, number in change.entered_limits:
        inputs[name].setValue(number)

    options = fit_options_box.create_options()
    assert (options.fewest_spheres, options.most_spheres) == change.resulting_limits


@pytest.mark.parametrize(
    "change",
    [
        LimitsChange(
            entered_limits=[
                ("maximum_radius", 50),
                ("minimum_radius", 20),
                ("maximum_radius", 10),
            ],
            resulting_limits=(10, 10),
        ),
        LimitsChange(
            entered_limits=[("maximum_radius", 50), ("minimum_radius", 60)],
            resulting_limits=(60, 60),
        ),
        LimitsChange(
            entered_limits=[("minimum_radius", 20), ("maximum_radius", 1)],
            resulting_limits=(20, 20),
        ),
        LimitsChange(
            entered_limits=[
                ("maximum_radius", 50),
                ("minimum_radius", 20),
                ("maximum_radius", 0),
            ],
            resulting_limits=(20, math.inf),
        ),
    ],
)
def test_each_radius_limit_moves_the_other_along(fit_options_box, change):
    """
    Lifting the upper limit leaves the lower one, and so does setting the upper one
    again.
    """
    inputs = {
        "minimum_radius": fit_options_box.minimum_radius,
        "maximum_radius": fit_options_box.maximum_radius,
    }

    for name, millimeters in change.entered_limits:
        inputs[name].setValue(millimeters)

    options = fit_options_box.create_options()
    assert (
        1000 * options.minimum_radius,
        1000 * options.maximum_radius,
    ) == pytest.approx(change.resulting_limits)


def test_the_fit_options_start_with_the_defaults(fit_options_box):
    assert fit_options_box.create_options() == SphereFitOptions()


def test_a_target_can_not_be_zero(fit_options_box):
    fit_options_box.uncovered_depth.setValue(0)
    fit_options_box.protrusion.setValue(0)

    goal = fit_options_box.create_options().goal

    assert min(goal.uncovered_depth, goal.protrusion) > 0


@pytest.mark.parametrize(
    "distance, text", [(0.048, "48.0 (target 15.0 missed)"), (0.015, "15.0")]
)
def test_only_a_missed_target_is_shown_next_to_the_distance(distance, text):
    assert (
        tool_with_qt.SphereTable.create_distance_text(distance=distance, target=0.015)
        == text
    )


def test_typing_a_larger_number_does_not_lower_the_other_limit(fit_options_box):
    """
    While 12 is typed, the 1 does not count as a new limit.
    """
    fit_options_box.fewest_spheres.setValue(5)

    fit_options_box.most_spheres.lineEdit().setText("1")
    fit_options_box.most_spheres.lineEdit().setText("12")
    fit_options_box.most_spheres.interpretText()

    options = fit_options_box.create_options()
    assert (options.fewest_spheres, options.most_spheres) == (5, 12)


def test_saving_keeps_the_reasons_of_the_loaded_srdf_file(interface, tmp_path):
    """
    Each pair is saved with the reason the loaded file gives it.
    """
    loaded_file = Path(
        files("semantic_digital_twin").joinpath(
            "../../resources/collision_configs/pr2.srdf"
        )
    )
    saved_file = tmp_path / "saved.srdf"
    interface.load_urdf(urdf_path=PR2.get_ros_file_path())
    interface.load_srdf(srdf_path=str(loaded_file))

    interface.safe_srdf(file_path=str(saved_file))

    assert CollisionSRDF(srdf_file=saved_file).load_disabled_pair_reasons(
        world=interface.world
    ) == CollisionSRDF(srdf_file=loaded_file).load_disabled_pair_reasons(
        world=interface.world
    )


def test_the_saved_robot_has_the_name_of_the_urdf(interface, tmp_path):
    saved_file = tmp_path / "saved.srdf"
    interface.load_urdf(urdf_path=PR2.get_ros_file_path())

    interface.safe_srdf(file_path=str(saved_file))

    urdf_name = URDFParser.from_file(file_path=PR2.get_ros_file_path()).parsed.name
    assert etree.parse(saved_file).getroot().get("name") == urdf_name


def test_the_computed_reasons_are_shown_for_their_pairs(interface):
    """
    A pair that was disabled before and is not computed has no reason any more.
    """
    interface.load_urdf(urdf_path=PR2.get_ros_file_path())
    body_a, body_b, body_c = interface.bodies[:3]
    interface.add_pair(
        body_a=body_a, body_b=body_c, reason=DisableCollisionReason.Unknown
    )

    with patch.object(
        SelfCollisionMatrixRule,
        "compute_self_collision_matrix",
        return_value={
            CollisionCheck.create_and_validate(body_a=body_a, body_b=body_b): (
                DisableCollisionReason.Adjacent
            ),
            CollisionCheck.create_and_validate(body_a=body_b, body_b=body_c): (
                DisableCollisionReason.Never
            ),
        },
    ):
        interface.compute_self_collision_matrix(progress_bar=MagicMock())

    assert [
        interface.get_reason_for_pair(body_a=body_a, body_b=body_b),
        interface.get_reason_for_pair(body_a=body_b, body_b=body_c),
        interface.get_reason_for_pair(body_a=body_a, body_b=body_c),
    ] == [DisableCollisionReason.Adjacent, DisableCollisionReason.Never, None]


@pytest.mark.parametrize(
    "element",
    [SRDFElement.DISABLE_ALL_COLLISIONS, SRDFElement.LINK_SPHERE_APPROXIMATION],
)
def test_a_failed_load_keeps_the_matrix_and_the_spheres(
    interface: SelfCollisionMatrixInterface, tmp_path: Path, element: SRDFElement
) -> None:
    """
    A file that names a link the robot does not have changes neither the matrix nor the
    spheres, whichever of them names the link.
    """
    broken_file = tmp_path / "broken.srdf"
    tree = etree.parse(PR2.collision_srdf_file)
    etree.SubElement(tree.getroot(), element, {SRDFAttribute.LINK: "missing_link"})
    tree.write(broken_file)
    interface.load_urdf(urdf_path=PR2.get_ros_file_path())
    previous_matrix = interface.self_collision_matrix_rule

    with pytest.raises(WorldEntityNotFoundError):
        interface.load_srdf(srdf_path=str(broken_file))

    assert spheres_of_robot(interface) == {}
    assert interface.self_collision_matrix_rule is previous_matrix


def test_a_failed_save_is_reported_and_keeps_the_file(
    interface: SelfCollisionMatrixInterface, tmp_path: Path
) -> None:
    """
    Saving over a file that is not valid XML shows an error instead of ending the tool.
    """
    truncated_file = tmp_path / "truncated.srdf"
    truncated_file.write_text(f"<{SRDFElement.ROBOT}>")
    interface.load_urdf(urdf_path=PR2.get_ros_file_path())
    with patch.object(tool.Application, "init_ui_components"):
        application = tool.Application()
    application.self_collision_matrix_interface = interface
    application.progress = MagicMock()

    application.file_chooser = MagicMock()
    application.file_chooser.choose_file.return_value = str(truncated_file)

    with patch.object(tool, "QMessageBox") as message_box:
        application._save_srdf_button_callback()

    message_box.critical.assert_called_once()
    application.progress.set_progress.assert_not_called()
    assert truncated_file.read_text() == f"<{SRDFElement.ROBOT}>"


def disabled_elements(srdf_file: Path) -> list[dict[str, str]]:
    """
    :return: The attributes of each element of an SRDF file that disables collisions.
    """
    return [
        dict(element.attrib)
        for element in etree.parse(srdf_file)
        .getroot()
        .iterchildren(
            SRDFElement.DISABLE_ALL_COLLISIONS, SRDFElement.DISABLE_SELF_COLLISION
        )
    ]


@pytest.fixture
def empty_srdf_file(tmp_path: Path) -> Path:
    """
    :return: An SRDF file that disables no collisions and saves no spheres.
    """
    srdf_file = tmp_path / "nothing_disabled.srdf"
    etree.ElementTree(etree.Element(SRDFElement.ROBOT)).write(srdf_file)
    return srdf_file


def test_loading_another_srdf_file_forgets_the_pairs_of_the_first(
    interface: SelfCollisionMatrixInterface, empty_srdf_file: Path, tmp_path: Path
) -> None:
    """
    Only the matrix of the file loaded last is saved.
    """
    saved_file = tmp_path / "saved.srdf"
    interface.load_urdf(urdf_path=PR2.get_ros_file_path())
    interface.load_srdf(srdf_path=str(PR2.collision_srdf_file))

    interface.load_srdf(srdf_path=str(empty_srdf_file))
    interface.safe_srdf(file_path=str(saved_file))

    assert disabled_elements(saved_file) == []


def test_loading_another_robot_forgets_the_pairs(
    interface: SelfCollisionMatrixInterface, tmp_path: Path
) -> None:
    """
    No pair of the previous robot is saved for the one loaded last.
    """
    saved_file = tmp_path / "saved.srdf"
    interface.load_urdf(urdf_path=PR2.get_ros_file_path())
    interface.load_srdf(srdf_path=str(PR2.collision_srdf_file))

    interface.load_urdf(urdf_path=PR2.get_ros_file_path())
    interface.safe_srdf(file_path=str(saved_file))

    assert disabled_elements(saved_file) == []


def test_add_remove_pair(interface):
    interface.self_collision_matrix_rule = MagicMock()
    interface.self_collision_matrix_rule.allowed_collision_pairs = set()
    body_a = MagicMock()
    body_b = MagicMock()

    # Mock sort_bodies and CollisionCheck
    with patch("collision_matrix_tool.CollisionCheck.create_and_validate") as mock_cc:
        mock_cc.return_value.body_a = body_a
        mock_cc.return_value.body_b = body_b

        interface.add_pair(
            body_a=body_a, body_b=body_b, reason=DisableCollisionReason.Never
        )
        assert (
            interface.get_reason_for_pair(body_a=body_a, body_b=body_b)
            == DisableCollisionReason.Never
        )

        interface.remove_pair(body_a=body_a, body_b=body_b)
        assert interface.get_reason_for_pair(body_a=body_a, body_b=body_b) is None


def test_compute_self_collision_matrix(interface):
    interface.robot = MagicMock()
    interface.self_collision_matrix_rule = MagicMock()
    interface.self_collision_matrix_rule.allowed_collision_pairs = []

    progress_mock = MagicMock()
    interface.compute_self_collision_matrix(progress_bar=progress_mock)

    interface.self_collision_matrix_rule.compute_self_collision_matrix.assert_called()


def test_disable_enable_body(interface):
    body = MagicMock()
    interface.self_collision_matrix_rule = MagicMock()

    interface.remove_body(
        body=body
    )  # Implementation: adds to allowed_collision_bodies (disables it)
    interface.self_collision_matrix_rule.allowed_collision_bodies.add.assert_called_with(
        body
    )

    interface.add_body(
        body=body
    )  # Implementation: discards from allowed_collision_bodies (enables it)
    interface.self_collision_matrix_rule.allowed_collision_bodies.discard.assert_called_with(
        body
    )


def test_script_launch_and_kill():
    script_path = files("giskardpy").joinpath(
        "../../scripts/ros2-tools/collision_matrix_tool.py"
    )

    # Start the process in a new process group
    process = subprocess.Popen(
        ["python3", script_path],
        stdout=subprocess.PIPE,
        # One stream, read while waiting for readiness, so neither pipe can fill up and block
        # the tool.
        stderr=subprocess.STDOUT,
        # start_new_session rather than preexec_fn=os.setsid: preexec_fn is documented
        # as unsafe in the presence of threads, and the xdist workers this runs under
        # are threaded.
        start_new_session=True,
        env={
            **os.environ,
            "QT_QPA_PLATFORM": "offscreen",
            "PYTHONPATH": os.pathsep.join(sys.path),
        },  # Add this
    )

    try:
        wait_until_ready(process)

        # Send SIGINT (Ctrl+C)
        os.killpg(os.getpgid(process.pid), signal.SIGINT)

        # Wait for clean shutdown
        process.communicate(timeout=15)

        # Return code 0 (Success) or -2 (SIGINT) are expected
        # Note: In headless environments, you might see -6 (SIGABRT) from Qt
        assert process.returncode in [0, -signal.SIGINT, -6]

    finally:
        if process.poll() is None:
            process.kill()


def test_load_urdf_and_compute_srdf_pr2(interface):
    pr2_xacro_path = (
        "package://iai_pr2_description/robots/pr2_with_ft2_cableguide.xacro"
    )
    interface.load_urdf(urdf_path=pr2_xacro_path)
    assert len(interface.world.bodies) > 0

    progess_mock = MagicMock()
    interface.compute_self_collision_matrix(
        progress_bar=progess_mock, number_of_tries_never=100
    )
    assert len(interface._reasons) > 0
