import importlib.util
import os
import select
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from importlib.resources import files
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from lxml import etree
from typing_extensions import Any, Iterator

from krrood.patterns.called_positionally import called_positionally
from semantic_digital_twin.adapters.srdf import SRDFAttribute, SRDFElement
from semantic_digital_twin.exceptions import WorldEntityNotFoundError
from semantic_digital_twin.robots.pr2 import PR2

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
def import_tool(path):
    spec = importlib.util.spec_from_file_location("collision_matrix_tool", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["collision_matrix_tool"] = module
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
    tool = import_tool(tool_path)
from collision_matrix_tool import SelfCollisionMatrixInterface, DisableCollisionReason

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
    The tool writes the spheres it loaded, although it does not edit them.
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

    with (
        patch.object(
            application,
            "popup_srdf_path_with_dialog",
            return_value=str(truncated_file),
        ),
        patch.object(tool, "QMessageBox") as message_box,
    ):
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
