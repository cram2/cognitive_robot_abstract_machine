#!/usr/bin/env python
"""
A graphical tool to compute and edit the self-collision matrix and the collision spheres
of a robot, and to save them as an SRDF file.
"""

from __future__ import annotations

import logging
import math
import os
import signal
import sys
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing_extensions import Callable, Iterator

import rclpy
from PyQt5.QtCore import QSettings, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QCloseEvent, QDoubleValidator, QIntValidator
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHeaderView,
    QMainWindow,
    QTableWidget,
    QCheckBox,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLineEdit,
    QFileDialog,
    QMessageBox,
    QProgressBar,
    QSlider,
    QSpinBox,
    QTableWidgetItem,
    QTabWidget,
    QLabel,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QScrollArea,
)

from semantic_digital_twin.adapters.ros import background_node
from semantic_digital_twin.adapters.ros.visualization.shape_overlay import (
    ShapeOverlayPublisher,
)
from semantic_digital_twin.adapters.ros.visualization.viz_marker import (
    VizMarkerPublisher,
    ShapeSource,
)
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck
from semantic_digital_twin.collision_checking.collision_rules import (
    SelfCollisionMatrixRule,
)
from semantic_digital_twin.adapters.srdf import CollisionSRDF
from semantic_digital_twin.collision_checking.collision_sphere_fitting import (
    SphereEditor,
    SphereFitAccuracy,
    SphereFitOptions,
    SphereFitTarget,
)
from semantic_digital_twin.collision_checking.disabled_collision_reasons import (
    DisabledCollisionReasons,
)
from semantic_digital_twin.collision_checking.srdf_disabled_pairs import (
    DisableCollisionReason,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.spatial_computations.sphere_approximation import (
    SphereApproximationFocus,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from krrood_image.color import Color
from semantic_digital_twin.world_description.geometry import Shape, Sphere
from semantic_digital_twin.world_description.world_entity import Body
from krrood.patterns.called_positionally import called_positionally

logger = logging.getLogger(__name__)


reason_color_map = {
    DisableCollisionReason.Never: (163, 177, 233),  # blue
    DisableCollisionReason.Adjacent: (233, 163, 163),  # red
    DisableCollisionReason.AlmostAlways: (233, 163, 231),  # purple
    DisableCollisionReason.Default: (233, 231, 163),  # yellow
    DisableCollisionReason.Unknown: (153, 76, 0),  # brown
    None: (100, 255, 100),
}


@dataclass(kw_only=True, frozen=True)
class SphereView:
    """
    How RViz shows the collision meshes and the spheres on top of them.
    """

    mesh_opacity: float = 0.3
    """
    The opacity of the collision meshes, from 0 to 1.
    """

    sphere_opacity: float = 0.6
    """
    The opacity of the spheres, from 0 to 1.
    """

    only_selected: bool = False
    """
    Whether to hide every link that is not selected.
    """


@dataclass(kw_only=True)
class SelfCollisionMatrixInterface:
    """
    Interface for managing self-collision matrix.
    """

    world: World = field(init=False)
    """
    World instance for managing bodies.
    """
    _reasons: dict[tuple[Body, Body], DisableCollisionReason] = field(
        init=False, default_factory=dict
    )
    """
    Dictionary for storing reasons for allowing collisions for pairs of bodies.
    """
    self_collision_matrix_rule: SelfCollisionMatrixRule = field(init=False)
    """
    SelfCollisionMatrixRule instance for computing self-collision matrix.
    """
    sphere_editor: SphereEditor = field(init=False)
    """
    The spheres of the links, which are saved with the matrix.
    """
    mesh_publisher: VizMarkerPublisher | None = field(init=False, default=None)
    """
    Shows the collision meshes in RViz once a robot is loaded.
    """
    sphere_publisher: ShapeOverlayPublisher | None = field(init=False, default=None)
    """
    Shows the spheres in RViz once a robot is loaded, on the topic of the meshes.
    """
    robot: AbstractRobot = field(init=False)
    """
    MinimalRobot instance for computing self-collision matrix.
    """
    robot_name: str = field(init=False)
    """
    The name of the robot in its URDF file, under which it is saved.
    """

    def __post_init__(self) -> None:
        """
        Create a world without a robot.
        """
        self.world = World()
        with self.world.modify_world():
            self.world.add_body(body=Body(name=PrefixedName(name="map")))
        self.sphere_editor = SphereEditor.from_bodies(bodies=[])

    @property
    def spheres_of_bodies(self) -> dict[Body, list[Sphere]]:
        """
        The spheres that are saved, which are those of all links that are not disabled.
        """
        return self.sphere_editor.selected_spheres(bodies=self.enabled_bodies)

    def load_urdf(self, *, urdf_path: str) -> None:
        """
        Replace the robot, and forget the matrix and the spheres of the previous one.

        :param urdf_path: The URDF file of the robot.
        """
        robot_world = URDFParser.from_file(file_path=urdf_path).create_world()
        self.robot_name = robot_world.name
        self.self_collision_matrix_rule = SelfCollisionMatrixRule()
        self._replace_reasons(reasons={})
        if self.sphere_publisher is not None:
            self.sphere_publisher.show_shapes(shapes_of_bodies={})
        with self.world.modify_world():
            self.world.clear()
            self.world.add_body(body=(map_body := Body(name=PrefixedName(name="map"))))
            self.world.merge_world(
                other=robot_world,
                root_connection=FixedConnection(
                    parent=map_body, child=robot_world.root
                ),
            )
        self.robot = MinimalRobot.from_world(world=self.world)
        self.sphere_editor = SphereEditor.from_bodies(bodies=self.bodies)
        if self.mesh_publisher is not None:
            return
        self.mesh_publisher = VizMarkerPublisher(
            _world=self.world,
            node=background_node.get_node(),
            shape_source=ShapeSource.COLLISION_ONLY,
        )
        self.sphere_publisher = ShapeOverlayPublisher(
            _world=self.world, node=background_node.get_node()
        )

    def show_spheres(self, *, selected_bodies: list[Body], view: SphereView) -> None:
        """
        Show the collision meshes and the spheres on top of them in RViz.

        :param selected_bodies: The bodies whose spheres are highlighted.
        :param view: How to show the meshes and the spheres.
        """
        shown_bodies = selected_bodies if view.only_selected else self.bodies
        for body in self.bodies:
            opacity = view.mesh_opacity if body in shown_bodies else 0.0
            body.collision.dye_shapes(color=Color(opacity=opacity))
        self.mesh_publisher.notify_model_change()
        self.sphere_publisher.show_shapes(
            shapes_of_bodies={
                body: self._create_sphere_shapes(
                    spheres=spheres, is_selected=body in selected_bodies, view=view
                )
                for body, spheres in self.spheres_of_bodies.items()
                if body in shown_bodies
            }
        )

    def _create_sphere_shapes(
        self, *, spheres: list[Sphere], is_selected: bool, view: SphereView
    ) -> list[Shape]:
        """
        :param spheres: The spheres of a body, which are left unchanged.
        :param is_selected: Whether to highlight the spheres.
        :param view: How to show the spheres.
        :return: The spheres as shapes for RViz.
        """
        if is_selected:
            color = Color.from_red_green_blue(
                red=1.0, green=0.5, blue=0.0, opacity=view.sphere_opacity
            )
        else:
            color = Color.from_red_green_blue(
                red=0.2, green=0.5, blue=1.0, opacity=view.sphere_opacity
            )
        return [
            Sphere(origin=sphere.origin, radius=sphere.radius, color=color)
            for sphere in spheres
        ]

    def hide_spheres(self) -> None:
        """
        Show only the collision meshes in RViz.
        """
        self.sphere_publisher.show_shapes(shapes_of_bodies={})
        self.dye_all_bodies_white_transparent()

    def dye_all_bodies_white_transparent(self):
        """
        Dye the collision shapes of every body translucent white, and those of bodies
        whose collisions are allowed translucent red.
        """
        with self.world.modify_world():
            for body in self.world.bodies_with_collision:
                for shape in body.collision.shapes:
                    if body in self.self_collision_matrix_rule.allowed_collision_bodies:
                        shape.color = Color.from_red_green_blue(
                            red=1.0, green=0.0, blue=0.0, opacity=0.25
                        )
                        continue
                    shape.color = Color.from_red_green_blue(
                        red=1.0, green=1.0, blue=1.0, opacity=0.5
                    )

    @property
    def bodies(self) -> list[Body]:
        return list(sorted(self.world.bodies_with_collision, key=lambda x: x.name.name))

    @property
    def enabled_bodies(self) -> list[Body]:
        return [
            body
            for body in self.bodies
            if body not in self.self_collision_matrix_rule.allowed_collision_bodies
        ]

    def sort_bodies(self, *, body_a: Body, body_b: Body) -> tuple[Body, Body]:
        """
        :return: The two bodies in the order a collision check between them takes.
        """
        if body_a == body_b:
            return body_a, body_b
        collision_check = CollisionCheck.create_and_validate(
            body_a=body_a, body_b=body_b
        )
        return collision_check.body_a, collision_check.body_b

    def get_reason_for_pair(
        self, *, body_a: Body, body_b: Body
    ) -> DisableCollisionReason | None:
        body_a, body_b = self.sort_bodies(body_a=body_a, body_b=body_b)
        return self._reasons.get((body_a, body_b), None)

    def set_reason_for_pair(
        self, *, body_a: Body, body_b: Body, reason: DisableCollisionReason | None
    ):
        body_a, body_b = self.sort_bodies(body_a=body_a, body_b=body_b)
        self._reasons[body_a, body_b] = reason

    def compute_self_collision_matrix(
        self, *, progress_bar: Callable[[int, str], None], **kwargs: float
    ) -> None:
        """
        Replace the disabled pairs and their reasons with computed ones, for links that
        are checked by their selected spheres.

        :param progress_bar: Shows a percentage and what is being computed.
        :param kwargs: The thresholds and numbers of tries of
            :meth:`SelfCollisionMatrixRule.compute_self_collision_matrix`.
        """
        self.sphere_editor.update_collision_spheres(world=self.world)
        self._replace_reasons(
            reasons=self.self_collision_matrix_rule.compute_self_collision_matrix(
                robot=self.robot, progress_callback=progress_bar, **kwargs
            )
        )

    def load_srdf(self, *, srdf_path: str) -> None:
        """
        Load the matrix and the spheres of the robot. If one of them cannot be loaded,
        both stay as they were.

        :param srdf_path: The SRDF file that holds them.
        """
        collision_srdf = CollisionSRDF(srdf_file=Path(srdf_path))
        loaded_rule = collision_srdf.load_self_collision_matrix(world=self.world)
        loaded_reasons = DisabledCollisionReasons.from_srdf(path=Path(srdf_path))
        with self.world.modify_world():
            collision_srdf.load_collision_spheres(bodies=self.robot.bodies)
        self.sphere_editor = SphereEditor.from_bodies(bodies=self.bodies)
        for body in self.bodies:
            if body.collision_spheres:
                self.sphere_editor.add_spheres(
                    body=body, spheres=list(body.collision_spheres)
                )
        self.self_collision_matrix_rule = loaded_rule
        self._replace_reasons(
            reasons={
                collision_check: loaded_reasons.reasons_of_link_pairs[
                    frozenset(body.name.name for body in collision_check.bodies())
                ]
                for collision_check in loaded_rule.allowed_collision_pairs
            }
        )

    def _replace_reasons(
        self, *, reasons: dict[CollisionCheck, DisableCollisionReason]
    ) -> None:
        """
        Forget the reasons of all pairs, and give these pairs these reasons.

        :param reasons: The reason of each pair.
        """
        self._reasons = {}
        for collision_check, reason in reasons.items():
            self.set_reason_for_pair(
                body_a=collision_check.body_a,
                body_b=collision_check.body_b,
                reason=reason,
            )

    def safe_srdf(self, *, file_path: str) -> None:
        """
        Save the matrix and the spheres of the robot.

        :param file_path: The SRDF file to write. If it exists, its matrix and its spheres
            are replaced.
        """
        self._sync_reasons_to_collision_pairs()
        collision_srdf = CollisionSRDF(srdf_file=Path(file_path))
        collision_srdf.save_self_collision_matrix(
            rule=self.self_collision_matrix_rule, robot_name=self.robot_name
        )
        DisabledCollisionReasons(
            reasons_of_link_pairs={
                frozenset({body_a.name.name, body_b.name.name}): reason
                for (body_a, body_b), reason in self._reasons.items()
                if reason is not None
            }
        ).save_to_srdf(path=Path(file_path))
        self.sphere_editor.update_collision_spheres(world=self.world)
        collision_srdf.save_collision_spheres(bodies=self.enabled_bodies)

    def _sync_reasons_to_collision_pairs(self):
        """
        Synchronizes the _reasons dictionary back into allowed_collision_pairs.
        This ensures UI changes are persisted when saving the SRDF.
        """
        self.self_collision_matrix_rule.allowed_collision_pairs.clear()
        for (body_a, body_b), reason in self._reasons.items():
            if reason is not None:
                collision_check = CollisionCheck.create_and_validate(
                    body_a=body_a, body_b=body_b
                )
                self.self_collision_matrix_rule.allowed_collision_pairs.add(
                    collision_check
                )

    def add_body(self, *, body: Body):
        self.self_collision_matrix_rule.allowed_collision_bodies.discard(body)

    def remove_body(self, *, body: Body):
        self.self_collision_matrix_rule.allowed_collision_bodies.add(body)

    def add_pair(
        self, *, body_a: Body, body_b: Body, reason: DisableCollisionReason
    ) -> None:
        """
        Stop checking collisions between the two bodies, for ``reason``.
        """
        collision_check = CollisionCheck.create_and_validate(
            body_a=body_a, body_b=body_b
        )
        self.self_collision_matrix_rule.allowed_collision_pairs.add(collision_check)
        self.set_reason_for_pair(body_a=body_a, body_b=body_b, reason=reason)

    def remove_pair(self, *, body_a: Body, body_b: Body) -> None:
        """
        Check collisions between the two bodies again.
        """
        collision_check = CollisionCheck.create_and_validate(
            body_a=body_a, body_b=body_b
        )
        self.self_collision_matrix_rule.allowed_collision_pairs.discard(collision_check)
        self.set_reason_for_pair(body_a=body_a, body_b=body_b, reason=None)


@dataclass(kw_only=True)
class ReasonCheckBox(QCheckBox):
    """
    A checkbox for the cells of Table.
    """

    row: int
    column: int
    table: CollisionMatrixTable
    """
    Backreference to the Table instance.
    """
    self_collision_matrix_interface: SelfCollisionMatrixInterface
    """
    Reference to a SelfCollisionMatrixInterface instance which is shares by other ui components.
    """

    def __post_init__(self):
        super().__init__()

    def connect_callback(self):
        self.stateChanged.connect(self.checkbox_callback)

    def sync_reason(self):
        """
        Synchronizes the checkbox with the reason for the pair.
        """
        body_a = self.table.table_id_to_body(index=self.row)
        body_b = self.table.table_id_to_body(index=self.column)
        reason = self.self_collision_matrix_interface.get_reason_for_pair(
            body_a=body_a, body_b=body_b
        )
        self.setChecked(reason is not None)
        self.setStyleSheet(f"background-color: rgb{reason_color_map[reason]};")

    @called_positionally
    def checkbox_callback(self, state, update_range: bool = True):
        if update_range:
            self.update_range(state=state)
        body_a = self.table.table_id_to_body(index=self.row)
        body_b = self.table.table_id_to_body(index=self.column)
        if state == Qt.Checked:
            reason = DisableCollisionReason.Unknown
        else:
            reason = None
        self.table.update_reason(body_a=body_a, body_b=body_b, new_reason=reason)

    def update_range(self, *, state: Qt.CheckState):
        """
        Update all selected checkboxes in the table to the values of this checkbox.
        :param state: New state of this checkbox
        """
        self.table.selectedRanges()
        for range_ in self.table.selectedRanges():
            for row in range(range_.topRow(), range_.bottomRow() + 1):
                for column in range(range_.leftColumn(), range_.rightColumn() + 1):
                    if row == column:
                        continue
                    item = self.table.get_cell(row=row, column=column)
                    # if state != item.checkState():
                    item.checkbox_callback(state, False)


@dataclass(kw_only=True)
class CollisionMatrixTable(QTableWidget):
    """
    Table for displaying and editing self-collision matrix.
    """

    self_collision_matrix_interface: SelfCollisionMatrixInterface
    """
    Reference to a SelfCollisionMatrixInterface instance which is shares by other ui components.
    """

    def __post_init__(self):
        super().__init__()
        self.cellClicked.connect(self._table_item_callback)

    def get_cell(self, *, row, column):
        return self.cellWidget(row, column).layout().itemAt(0).widget()

    def table_id_to_body(self, *, index: int) -> Body:
        return self.bodies[index]

    def body_to_table_id(self, *, body: Body) -> int:
        return self.bodies.index(body)

    def update_reason(
        self, *, body_a: Body, body_b: Body, new_reason: DisableCollisionReason | None
    ):
        if new_reason is None:
            self.self_collision_matrix_interface.remove_pair(
                body_a=body_a, body_b=body_b
            )
        self.self_collision_matrix_interface.set_reason_for_pair(
            body_a=body_a, body_b=body_b, reason=new_reason
        )
        row = self.body_to_table_id(body=body_a)
        column = self.body_to_table_id(body=body_b)
        self.get_cell(row=row, column=column).sync_reason()
        self.get_cell(row=column, column=row).sync_reason()

    @called_positionally
    def _table_item_callback(self, row: int, column: int) -> None:
        """
        Highlight the collision shapes of the two bodies of the clicked cell, after
        resetting every body as
        :meth:`SelfCollisionMatrixInterface.dye_all_bodies_white_transparent` does.
        """
        body_a = self.table_id_to_body(index=row)
        body_b = self.table_id_to_body(index=column)
        color = reason_color_map[DisableCollisionReason.Unknown]
        color_msg = Color.from_red_green_blue(
            red=color[0] / 255.0,
            green=color[1] / 255.0,
            blue=color[2] / 255.0,
            opacity=1.0,
        )

        with self.self_collision_matrix_interface.world.modify_world():
            self.self_collision_matrix_interface.dye_all_bodies_white_transparent()
            body_a.collision.dye_shapes(color=color_msg)
            body_b.collision.dye_shapes(color=color_msg)

    def add_table_item(self, *, row, column):
        checkbox = ReasonCheckBox(
            table=self,
            row=row,
            column=column,
            self_collision_matrix_interface=self.self_collision_matrix_interface,
        )
        checkbox.sync_reason()
        checkbox.connect_callback()
        if row == column:
            checkbox.setDisabled(True)

        widget = QWidget()
        layout = QVBoxLayout()
        layout.addWidget(checkbox)
        layout.setAlignment(checkbox, Qt.AlignCenter)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        widget.setLayout(layout)
        self.setCellWidget(row, column, widget)

    @property
    def bodies(self) -> list[Body]:
        return self.self_collision_matrix_interface.bodies

    @property
    def enabled_bodies(self) -> list[Body]:
        return self.self_collision_matrix_interface.enabled_bodies

    @property
    def body_names(self) -> list[str]:
        return [body.name.name for body in self.bodies]

    def synchronize(self):
        self.self_collision_matrix_interface.world.notify_state_change()
        self.clear()
        self.setRowCount(len(self.bodies))
        self.setColumnCount(len(self.bodies))
        self.setHorizontalHeaderLabels(self.body_names)
        self.setVerticalHeaderLabels(self.body_names)

        for row_id, link1 in enumerate(self.bodies):
            if link1 not in self.enabled_bodies:
                self.hideRow(row_id)
            for column_id, link2 in enumerate(self.bodies):
                self.add_table_item(row=row_id, column=column_id)
                if link2 not in self.enabled_bodies:
                    self.hideColumn(column_id)

        num_rows = self.rowCount()

        widths = []

        for row_id in range(num_rows):
            item = self.item(row_id, 0)
            if item is not None:
                widths.append(item.sizeHint().width())
        if widths:
            self.setColumnWidth(0, max(widths))


def get_readable_color(red: float, green: float, blue: float) -> tuple[int, int, int]:
    luminance = ((0.299 * red) + (0.587 * green) + (0.114 * blue)) / 255
    if luminance > 0.5:
        return 0, 0, 0
    else:
        return 255, 255, 255


class ProgressBarWithText(QProgressBar):
    @called_positionally
    def set_progress(self, value: int, text: str | None = None):
        value = int(min(max(value, 0), 100))
        self.setValue(value)
        if text is not None:
            self.setFormat(f"{text}: %p%")
        self.parent().repaint()


class SettingsLocation(StrEnum):
    """
    The names under which Qt stores the settings of this tool for the current user.
    """

    ORGANIZATION = "giskardpy"
    """
    The name shared by all tools of this package.
    """

    APPLICATION = "collision_matrix_tool"
    """
    The name of this tool.
    """


class RobotFile(StrEnum):
    """
    The kinds of files of a robot, by the key of the last one in the settings.
    """

    URDF = "urdf"
    """
    The description of the robot.
    """

    SRDF = "srdf"
    """
    The self-collision matrix and the spheres of the robot.
    """

    @property
    def name_filter(self) -> str:
        """
        The choices of which files a file dialog shows, in the format of Qt.
        """
        match self:
            case RobotFile.URDF:
                patterns = "*.urdf *.xacro"
            case RobotFile.SRDF:
                patterns = "*.srdf"
        return f"{self} files ({patterns});;All files (*)"


class FilePurpose(StrEnum):
    """
    What a file is chosen for, by how the title of the file dialog starts.
    """

    LOAD = "Load"
    """
    Read a file that exists.
    """

    SAVE = "Save"
    """
    Write a new file, or replace one after the user confirms it.
    """


@dataclass(kw_only=True)
class FileChooser:
    """
    Lets the user choose files, and remembers the last one of each kind even after the
    tool is closed.
    """

    parent: QWidget
    """
    The window the file dialogs belong to.
    """

    settings: QSettings = field(
        default_factory=lambda: QSettings(
            SettingsLocation.ORGANIZATION, SettingsLocation.APPLICATION
        )
    )
    """
    Where the last files are stored.
    """

    def choose_file(self, *, file: RobotFile, purpose: FilePurpose) -> str | None:
        """
        Open a file dialog at the last chosen file of the same kind, whatever that was
        chosen for.

        :param file: The kind of file to choose.
        :param purpose: What to choose the file for.
        :return: The path of the file, or None if the user cancels.
        """
        match purpose:
            case FilePurpose.LOAD:
                open_dialog = QFileDialog.getOpenFileName
            case FilePurpose.SAVE:
                open_dialog = QFileDialog.getSaveFileName
        path, _ = open_dialog(
            parent=self.parent,
            caption=f"{purpose} {file}",
            directory=self.settings.value(file, "", type=str),
            filter=file.name_filter,
            options=QFileDialog.Options() | QFileDialog.ReadOnly,
        )
        if not path:
            return None
        self.settings.setValue(file, path)
        self.settings.sync()
        return path


class HorizontalLine(QFrame):
    def __init__(self):
        super().__init__()
        self.setFrameShape(QFrame.HLine)
        self.setFrameShadow(QFrame.Sunken)


class ComputeSelfCollisionMatrixParameterDialog(QDialog):
    """
    Dialog for setting parameters for computing the self collision matrix.
    """

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Set Parameters")

        self.parameters = {}

        self.layout = QVBoxLayout(self)
        self.layout.addWidget(
            QLabel(
                "Set Thresholds for computing the self collision matrix. \n"
                "Collision checks for entries in this matrix will not be performed."
            )
        )
        self.layout.addWidget(HorizontalLine())
        self.layout.addWidget(
            QLabel(
                "Phase 1: Add link pairs that are in contact in default joint state."
            )
        )
        self.layout.addLayout(
            self.make_parameter_entry(
                text="Distance threshold:",
                default=0.0,
                parameter_name="distance_threshold_zero",
            )
        )
        self.layout.addWidget(HorizontalLine())
        self.layout.addWidget(
            QLabel("Phase 2: Add link pairs that are (almost) always in collision.")
        )
        self.layout.addLayout(
            self.make_parameter_entry(
                text="Do distance checks for:",
                default=200,
                parameter_name="number_of_tries_always",
                unit="random configurations.",
                int_=True,
            )
        )
        self.layout.addLayout(
            self.make_parameter_entry(
                text="Add all pairs that were closer than",
                default=0.005,
                parameter_name="distance_threshold_always",
            )
        )
        self.layout.addLayout(
            self.make_parameter_entry(
                text="in",
                default=0.95,
                parameter_name="almost_percentage",
                unit="% of configurations.",
            )
        )
        self.layout.addWidget(HorizontalLine())
        self.layout.addWidget(
            QLabel("Phase 3: Add link pairs that are never in collision.")
        )
        self.layout.addLayout(
            self.make_parameter_entry(
                text="Do distance checks for ",
                default=10000,
                parameter_name="number_of_tries_never",
                unit="random configurations.",
                int_=True,
            )
        )
        self.layout.addLayout(
            self.make_parameter_entry(
                text="Out of all pairs that are between",
                default=-0.02,
                parameter_name="distance_threshold_never_min",
            )
        )
        self.layout.addLayout(
            self.make_parameter_entry(
                text="and ",
                default=0.05,
                parameter_name="distance_threshold_never_max",
                unit="m apart.",
            )
        )
        self.layout.addLayout(
            self.make_parameter_entry(
                text="Step 3.1: Add pairs that were always above",
                default=0.0,
                parameter_name="distance_threshold_never_zero",
                unit="m apart.",
            )
        )
        self.layout.addLayout(
            self.make_parameter_entry(
                text="Step 3.2: Add links that were never further than",
                default=0.05,
                parameter_name="distance_threshold_never_range",
                unit="m apart.",
            )
        )

        self.buttonBox = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self
        )
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        self.layout.addWidget(self.buttonBox)

    def make_parameter_entry(
        self,
        *,
        text: str,
        default: float,
        parameter_name: str,
        int_: bool = False,
        unit: str = "m",
    ) -> QVBoxLayout:
        inner_box = QHBoxLayout()
        edit = QLineEdit(self)
        inner_box.addWidget(QLabel(text))
        inner_box.addWidget(edit)
        inner_box.addWidget(QLabel(unit))
        edit.setText(str(default))
        if int_:
            edit.setValidator(QIntValidator(self))
        else:
            edit.setValidator(QDoubleValidator(self))

        outer_box = QVBoxLayout()
        outer_box.addLayout(inner_box)
        self.parameters[parameter_name] = edit
        return outer_box

    def get_parameter_map(self) -> dict[str, float]:
        params = {
            param_name: float(edit.text())
            for param_name, edit in self.parameters.items()
        }
        return params


class ClickableLabel(QLabel):
    """
    A label that triggers the click of its parent checkbox.
    """

    def mousePressEvent(self, event):
        self.parent().checkbox.click()


@dataclass(kw_only=True)
class DisableBodyItem(QWidget):
    """
    One item in DisableBodiesDialog.
    """

    body: Body
    """
    The body represented by this item.
    """
    self_collision_matrix_interface: SelfCollisionMatrixInterface
    """
    Reference to a SelfCollisionMatrixInterface instance which is shares by other ui components.
    """
    parent: QWidget | None = None

    def __post_init__(self):
        super().__init__(self.parent)
        self.checkbox = QCheckBox()
        self.checkbox.stateChanged.connect(self.checkbox_callback)
        self.label = ClickableLabel(self.text, self)

        layout = QHBoxLayout()
        layout.addWidget(self.checkbox)
        layout.addWidget(self.label)
        layout.addStretch()
        self.setLayout(layout)

    @property
    def text(self) -> str:
        return self.body.name.name

    @called_positionally
    def checkbox_callback(self, state):
        if state == Qt.Checked:
            self.self_collision_matrix_interface.remove_body(body=self.body)
        else:
            self.self_collision_matrix_interface.add_body(body=self.body)
        self.self_collision_matrix_interface.dye_all_bodies_white_transparent()

    def set_checked(self, *, new_state: bool):
        self.checkbox.setChecked(new_state)

    def is_checked(self):
        return self.checkbox.isChecked()


@dataclass(kw_only=True)
class DisableBodiesDialog(QDialog):
    """
    Dialog for disabling bodies in the self collision matrix.
    """

    self_collision_matrix_interface: SelfCollisionMatrixInterface
    """
    Reference to a SelfCollisionMatrixInterface instance which is shares by other ui components.
    """

    def __post_init__(self):
        super().__init__()
        self.setWindowTitle("Disable Bodies")
        self.layout = QVBoxLayout(self)

        self.scrollArea = QScrollArea(self)
        self.scrollArea.setWidgetResizable(True)
        self.scrollAreaWidgetContents = QWidget()
        self.scrollArea.setWidget(self.scrollAreaWidgetContents)
        self.layout.addWidget(self.scrollArea)

        self.scrollLayout = QVBoxLayout(self.scrollAreaWidgetContents)

        self.checkbox_widgets = []
        for body in self.self_collision_matrix_interface.bodies:
            checkbox_widget = DisableBodyItem(
                body=body,
                self_collision_matrix_interface=self.self_collision_matrix_interface,
            )
            self.checkbox_widgets.append(checkbox_widget)
            self.scrollLayout.addWidget(checkbox_widget)
            checkbox_widget.set_checked(
                new_state=body
                not in self.self_collision_matrix_interface.enabled_bodies
            )

        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok)
        self.buttonBox.accepted.connect(self.accept)
        self.layout.addWidget(self.buttonBox)


class SphereColumn(StrEnum):
    """
    The columns of the table of spheres, in their order, by their headers.
    """

    LINK = "Link"
    """
    The name of the link.
    """

    SPHERE_COUNT = "Spheres"
    """
    The number of spheres.
    """

    UNCOVERED_DEPTH = "Uncovered [mm]"
    """
    :attr:`SphereFitAccuracy.uncovered_depth`.
    """

    PROTRUSION = "Sticks out [mm]"
    """
    :attr:`SphereFitAccuracy.protrusion`.
    """

    TARGET = "Fitted to"
    """
    :attr:`SphereFitOptions.target`.
    """

    FOCUS = "Focus"
    """
    :attr:`SphereFitOptions.focus`.
    """

    SELECTED_FIT = "Fit"
    """
    Which of the fits of the link is selected.
    """


@dataclass(kw_only=True, eq=False)
class SphereTable(QTableWidget):
    """
    Table of the links that are not disabled and their spheres.
    """

    self_collision_matrix_interface: SelfCollisionMatrixInterface
    """
    The interface shared with the other ui components.
    """

    shown_bodies: list[Body] = field(init=False, default_factory=list)
    """
    The link of each row.
    """

    def __post_init__(self) -> None:
        """
        Set up an empty table in which whole rows are selected.
        """
        super().__init__()
        self.setColumnCount(len(SphereColumn))
        self.setHorizontalHeaderLabels([str(column) for column in SphereColumn])
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)

    @property
    def selected_bodies(self) -> list[Body]:
        """
        The links of the selected rows.
        """
        return [
            self.shown_bodies[index.row()]
            for index in self.selectionModel().selectedRows()
        ]

    def synchronize(self) -> None:
        """
        Show the current spheres, and keep the selection while the links stay the same.
        """
        bodies = self.self_collision_matrix_interface.enabled_bodies
        if bodies != self.shown_bodies:
            self.clearSelection()
            self.shown_bodies = bodies
            self.setRowCount(len(bodies))
        for row, body in enumerate(bodies):
            texts = self._create_texts(body=body)
            for column_index, column in enumerate(SphereColumn):
                self.setItem(row, column_index, QTableWidgetItem(texts[column]))

    def _create_texts(self, *, body: Body) -> dict[SphereColumn, str]:
        """
        :param body: A link in this table.
        :return: The text of its row in each column.
        """
        texts = dict.fromkeys(SphereColumn, "")
        history = self.self_collision_matrix_interface.sphere_editor.histories[body]
        texts[SphereColumn.LINK] = body.name.name
        if not history.fitter.can_fit_spheres:
            texts[SphereColumn.TARGET] = "nothing, the mesh is flat"
        texts[SphereColumn.SELECTED_FIT] = (
            f"{history.selected_index + 1} of {len(history.fits)}"
        )
        fit = history.selected_fit
        if fit is None:
            texts[SphereColumn.SPHERE_COUNT] = "exact shape"
            return texts
        texts[SphereColumn.SPHERE_COUNT] = str(len(fit.spheres))
        texts[SphereColumn.UNCOVERED_DEPTH] = (
            f"{1000 * fit.accuracy.uncovered_depth:.1f}"
        )
        texts[SphereColumn.PROTRUSION] = f"{1000 * fit.accuracy.protrusion:.1f}"
        if fit.options is None:
            texts[SphereColumn.TARGET] = "loaded from srdf"
            return texts
        goal = fit.options.goal
        texts[SphereColumn.UNCOVERED_DEPTH] = self.create_distance_text(
            distance=fit.accuracy.uncovered_depth, target=goal.uncovered_depth
        )
        texts[SphereColumn.PROTRUSION] = self.create_distance_text(
            distance=fit.accuracy.protrusion, target=goal.protrusion
        )
        texts[SphereColumn.TARGET] = str(fit.options.target)
        if history.fitter.has_open_shape:
            texts[SphereColumn.TARGET] = f"{SphereFitTarget.CONVEX_HULL} (open mesh)"
        if fit.options.focus is None:
            texts[SphereColumn.FOCUS] = f"automatic ({fit.surface_share:.1%} surface)"
            return texts
        texts[SphereColumn.FOCUS] = fit.options.focus.name.lower()
        return texts

    @staticmethod
    def create_distance_text(*, distance: float, target: float) -> str:
        """
        :param distance: A distance of a fit in meters.
        :param target: The distance it should be at most, in meters.
        :return: The distance in millimeters, with the target if it is missed.
        """
        text = f"{1000 * distance:.1f}"
        if distance <= target:
            return text
        return f"{text} (target {1000 * target:.1f} missed)"


@dataclass(kw_only=True, eq=False)
class SphereFitOptionsBox(QWidget):
    """
    Lets the user choose how spheres are fitted.
    """

    has_maximum_radius: bool = field(init=False, default=False)
    """
    Whether the radius had an upper limit when that limit last changed.
    """

    def __post_init__(self) -> None:
        """
        Create the inputs with the default options.
        """
        super().__init__()
        default = SphereFitOptions()
        self.fewest_spheres = self._create_count_box(value=default.fewest_spheres)
        self.most_spheres = self._create_count_box(value=default.most_spheres)
        self.fewest_spheres.valueChanged.connect(
            lambda count: self.most_spheres.setValue(
                max(count, self.most_spheres.value())
            )
        )
        self.most_spheres.valueChanged.connect(
            lambda count: self.fewest_spheres.setValue(
                min(count, self.fewest_spheres.value())
            )
        )
        self.minimum_radius = self._create_distance_box(value=default.minimum_radius)
        self.maximum_radius = self._create_distance_box(value=0)
        for radius_box in (self.minimum_radius, self.maximum_radius):
            radius_box.setSpecialValueText("no limit")
        self.minimum_radius.setToolTip(
            "No sphere gets a smaller radius. A larger limit can make spheres stick out "
            "more. Set it to 0 for no limit."
        )
        self.maximum_radius.setToolTip(
            "No sphere gets a larger radius. A smaller limit can need more spheres. Set "
            "it to 0 for no limit."
        )
        self.minimum_radius.valueChanged.connect(self._minimum_radius_changed_callback)
        self.maximum_radius.valueChanged.connect(self._maximum_radius_changed_callback)
        self.attempts = self._create_count_box(value=default.attempts)
        self.attempts.setToolTip(
            "How many random starts to compare for each number of spheres, and for each "
            "focus the automatic one tries. More take longer and can find a better fit."
        )
        self.uncovered_depth = self._create_distance_box(
            value=default.goal.uncovered_depth
        )
        self.protrusion = self._create_distance_box(value=default.goal.protrusion)
        for target_box in (self.uncovered_depth, self.protrusion):
            target_box.setMinimum(0.1)
            target_box.setToolTip(
                "A target, not a limit. No more spheres are added once both targets are "
                "reached. If none reaches both, the fit whose worse distance is the "
                "fewest times its target is used. Automatic focus also changes how the "
                "spheres are fitted to get closer."
            )
        self.target = QComboBox()
        for target in SphereFitTarget:
            self.target.addItem(str(target), target)
        self.target.setToolTip(
            "The convex hull fills hollows. It is always used for open meshes."
        )
        self.focus = QComboBox()
        self.focus.addItem("automatic", None)
        for focus in SphereApproximationFocus:
            self.focus.addItem(focus.name.lower(), focus)
        self.focus.setToolTip(
            "Automatic: start with volume, and move towards surface while sticking out "
            "misses its target more than uncovered does. Volume: cover nearly "
            "everything and stick out more. Surface: stay inside and leave more "
            "uncovered. Balanced: in between."
        )
        self.include_same_shape = QCheckBox("Also fit links with the same shape")
        self.include_same_shape.setChecked(True)

        layout = QVBoxLayout()
        layout.addLayout(
            self._create_row(
                parts=[
                    "Spheres from",
                    self.fewest_spheres,
                    "to",
                    self.most_spheres,
                    "(set both the same to fix the number)",
                    "Radius from",
                    self.minimum_radius,
                    "to",
                    self.maximum_radius,
                ]
            )
        )
        layout.addLayout(
            self._create_row(
                parts=[
                    "Targets (can be missed): uncovered",
                    self.uncovered_depth,
                    "sticking out",
                    self.protrusion,
                ]
            )
        )
        layout.addLayout(
            self._create_row(
                parts=[
                    "Attempts",
                    self.attempts,
                    "Fit to",
                    self.target,
                    "Focus",
                    self.focus,
                    self.include_same_shape,
                ]
            )
        )
        self.setLayout(layout)

    @staticmethod
    def _create_count_box(*, value: int) -> QSpinBox:
        """
        :param value: The initial number.
        :return: An input for a number of at least 1.
        """
        box = QSpinBox()
        box.setKeyboardTracking(False)
        box.setRange(1, 100)
        box.setValue(value)
        return box

    @staticmethod
    def _create_distance_box(*, value: float) -> QDoubleSpinBox:
        """
        :param value: The initial distance in meters.
        :return: An input for a distance in millimeters.
        """
        box = QDoubleSpinBox()
        box.setKeyboardTracking(False)
        box.setRange(0, 1000)
        box.setDecimals(1)
        box.setSuffix(" mm")
        box.setValue(1000 * value)
        return box

    @staticmethod
    def _create_row(*, parts: list[str | QWidget]) -> QHBoxLayout:
        """
        :param parts: Texts and inputs from left to right.
        :return: A row of them.
        """
        row = QHBoxLayout()
        for part in parts:
            row.addWidget(QLabel(part) if isinstance(part, str) else part)
        row.addStretch()
        return row

    @called_positionally
    def _minimum_radius_changed_callback(self, radius: float) -> None:
        """
        Raise the upper limit of the radius to the lower one, if there is an upper one.

        :param radius: The new lower limit in millimeters.
        """
        if 0 < self.maximum_radius.value() < radius:
            self.maximum_radius.setValue(radius)

    @called_positionally
    def _maximum_radius_changed_callback(self, radius: float) -> None:
        """
        Reduce the lower limit of the radius to the upper one. If there was no upper
        limit before, raise the upper one instead, since it is stepped up from zero.

        :param radius: The new upper limit in millimeters, or 0 for none.
        """
        had_maximum_radius = self.has_maximum_radius
        self.has_maximum_radius = radius > 0
        if not 0 < radius < self.minimum_radius.value():
            return
        if had_maximum_radius:
            self.minimum_radius.setValue(radius)
            return
        self.maximum_radius.setValue(self.minimum_radius.value())

    def create_options(self) -> SphereFitOptions:
        """
        :return: The chosen options.
        """
        return SphereFitOptions(
            fewest_spheres=self.fewest_spheres.value(),
            most_spheres=self.most_spheres.value(),
            minimum_radius=self.minimum_radius.value() / 1000,
            maximum_radius=self.maximum_radius.value() / 1000 or math.inf,
            goal=SphereFitAccuracy(
                uncovered_depth=self.uncovered_depth.value() / 1000,
                protrusion=self.protrusion.value() / 1000,
            ),
            attempts=self.attempts.value(),
            target=self.target.currentData(),
            focus=self.focus.currentData(),
        )


@dataclass(kw_only=True, eq=False)
class SphereViewBox(QWidget):
    """
    Lets the user choose how RViz shows the collision meshes and the spheres.
    """

    on_change: Callable[[], None]
    """
    Called whenever the user changes how they are shown.
    """

    def __post_init__(self) -> None:
        """
        Create the inputs with the default view.
        """
        super().__init__()
        default = SphereView()
        self.mesh_opacity = self._create_slider(opacity=default.mesh_opacity)
        self.sphere_opacity = self._create_slider(opacity=default.sphere_opacity)
        self.only_selected = QCheckBox("Show only selected links")
        self.only_selected.stateChanged.connect(lambda state: self.on_change())
        layout = QHBoxLayout()
        layout.addWidget(QLabel("In RViz: mesh opacity"))
        layout.addWidget(self.mesh_opacity)
        layout.addWidget(QLabel("sphere opacity"))
        layout.addWidget(self.sphere_opacity)
        layout.addWidget(self.only_selected)
        self.setLayout(layout)

    def _create_slider(self, *, opacity: float) -> QSlider:
        """
        :param opacity: The initial opacity, from 0 to 1.
        :return: An input for an opacity in percent, which waits until it is released.
        """
        slider = QSlider(Qt.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(round(100 * opacity))
        slider.setTracking(False)
        slider.valueChanged.connect(lambda value: self.on_change())
        return slider

    def create_view(self) -> SphereView:
        """
        :return: The chosen way to show the collision meshes and the spheres.
        """
        return SphereView(
            mesh_opacity=self.mesh_opacity.value() / 100,
            sphere_opacity=self.sphere_opacity.value() / 100,
            only_selected=self.only_selected.isChecked(),
        )


@dataclass(kw_only=True, eq=False)
class SphereTab(QWidget):
    """
    Lets the user fit spheres to links, compare the fits and choose one for each link.
    """

    fitting_changed = pyqtSignal(bool)
    """
    Emitted with whether spheres are being fitted, when fitting starts and ends.
    """

    progress_changed = pyqtSignal(int, str)
    """
    Emitted with the progress of fitting in percent and a description of it.
    """

    self_collision_matrix_interface: SelfCollisionMatrixInterface
    """
    The interface shared with the other ui components.
    """

    is_fitting_canceled: bool = field(init=False, default=False)
    """
    Whether to stop fitting after the current link, or links of the same shape.
    """

    def __post_init__(self) -> None:
        """
        Create the table of spheres and everything that changes them.
        """
        super().__init__()
        self.summary = QLabel()
        self.table = SphereTable(
            self_collision_matrix_interface=self.self_collision_matrix_interface
        )
        self.table.itemSelectionChanged.connect(self.show_in_rviz)
        self.options_box = SphereFitOptionsBox()
        self.view_box = SphereViewBox(on_change=self.show_in_rviz)

        options_group = QGroupBox("How to fit")
        options_layout = QVBoxLayout()
        options_layout.addWidget(self.options_box)
        options_group.setLayout(options_layout)

        layout = QVBoxLayout()
        layout.addWidget(self.summary)
        layout.addWidget(self.table)
        layout.addWidget(options_group)
        layout.addLayout(self._create_buttons())
        layout.addWidget(self.view_box)
        self.setLayout(layout)

    def _create_buttons(self) -> QHBoxLayout:
        """
        :return: A row of the buttons that change spheres.
        """
        callbacks = {
            "Fit / resample selected": self.fit_selected,
            "Fit all": self.fit_all,
            "Previous fit": self.select_previous_fits,
            "Next fit": self.select_next_fits,
            "Use exact shape": self.remove_selected_spheres,
        }
        buttons = QHBoxLayout()
        for text, callback in callbacks.items():
            button = QPushButton(text)
            button.clicked.connect(lambda checked, callback=callback: callback())
            buttons.addWidget(button)
        return buttons

    def fit_selected(self) -> None:
        """
        Fit spheres to the selected links from new random starts.
        """
        self.fit_bodies(bodies=self.table.selected_bodies)

    def fit_all(self) -> None:
        """
        Fit spheres to all links that are not disabled from new random starts.
        """
        self.fit_bodies(bodies=self.table.shown_bodies)

    def fit_bodies(self, *, bodies: list[Body]) -> None:
        """
        Fit spheres until the user cancels, and keep those fitted until then.

        .. note:: This handles user input while it runs, so whoever receives
            :attr:`fitting_changed` has to block all input but canceling.

        :param bodies: The links to fit spheres to. Flat links are left out.
        """
        editor = self.self_collision_matrix_interface.sphere_editor
        options = self.options_box.create_options()
        bodies = [
            body for body in bodies if editor.histories[body].fitter.can_fit_spheres
        ]
        groups = [[body] for body in bodies]
        if self.options_box.include_same_shape.isChecked():
            groups = editor.group_by_shape(bodies=bodies)
        self.is_fitting_canceled = False
        self.fitting_changed.emit(True)
        fitted_bodies = []
        for index, group in enumerate(groups):
            show_progress = partial(
                self._show_fitting_progress,
                bodies=group,
                finished_group_count=index,
                group_count=len(groups),
            )
            show_progress(0.0)
            if self.is_fitting_canceled:
                break
            editor.fit_group(
                bodies=group, options=options, progress_callback=show_progress
            )
            fitted_bodies.extend(group)
        self.fitting_changed.emit(False)
        self.synchronize()
        if self.is_fitting_canceled:
            self.progress_changed.emit(
                0, f"Canceled after fitting {len(fitted_bodies)} links"
            )
            return
        missed_count = sum(
            editor.histories[body].selected_fit.misses_goal for body in fitted_bodies
        )
        self.progress_changed.emit(
            100,
            f"Fitted spheres to {len(fitted_bodies)} links, "
            f"{missed_count} of them miss a target",
        )

    @called_positionally
    def _show_fitting_progress(
        self,
        finished_fraction: float,
        *,
        bodies: list[Body],
        finished_group_count: int,
        group_count: int,
    ) -> None:
        """
        Report the progress of fitting, and handle user input such as canceling.

        :param finished_fraction: The finished fraction of the current fit.
        :param bodies: The links the current fit is for.
        :param finished_group_count: The number of fits that are finished.
        :param group_count: The number of all fits.
        """
        action = "Canceling after" if self.is_fitting_canceled else "Fitting"
        link_names = ", ".join(body.name.name for body in bodies)
        self.progress_changed.emit(
            int(100 * (finished_group_count + finished_fraction) / group_count),
            f"{action} {link_names} ({finished_group_count + 1} of {group_count})",
        )
        QApplication.processEvents()

    def cancel_fitting(self) -> None:
        """
        Stop fitting after the current link, or links of the same shape.
        """
        self.is_fitting_canceled = True

    def select_previous_fits(self) -> None:
        """
        Go back to the previous fit of each selected link.
        """
        for body in self.table.selected_bodies:
            histories = self.self_collision_matrix_interface.sphere_editor.histories
            histories[body].select_previous()
        self.synchronize()

    def select_next_fits(self) -> None:
        """
        Go on to the next fit of each selected link.
        """
        for body in self.table.selected_bodies:
            histories = self.self_collision_matrix_interface.sphere_editor.histories
            histories[body].select_next()
        self.synchronize()

    def remove_selected_spheres(self) -> None:
        """
        Go back to the exact shape of each selected link, and keep its fits.
        """
        for body in self.table.selected_bodies:
            histories = self.self_collision_matrix_interface.sphere_editor.histories
            histories[body].add_fit(fit=None)
        self.synchronize()

    def synchronize(self) -> None:
        """
        Show the current spheres in the table, and in RViz while this tab is open.
        """
        self.table.synchronize()
        spheres_of_bodies = self.self_collision_matrix_interface.spheres_of_bodies
        sphere_count = sum(len(spheres) for spheres in spheres_of_bodies.values())
        self.summary.setText(
            f"{sphere_count} spheres on {len(spheres_of_bodies)} of "
            f"{len(self.table.shown_bodies)} links. Orange: selected, blue: others."
        )
        self.show_in_rviz()

    def show_in_rviz(self) -> None:
        """
        Show the spheres and the collision meshes in RViz while this tab is open.
        """
        if not self.isVisible():
            return
        self.self_collision_matrix_interface.show_spheres(
            selected_bodies=self.table.selected_bodies,
            view=self.view_box.create_view(),
        )


@dataclass(kw_only=True)
class Application(QMainWindow):
    """
    The main application for the collision matrix tool.
    """

    self_collision_matrix_interface: SelfCollisionMatrixInterface = field(init=False)
    """
    Reference to a SelfCollisionMatrixInterface instance which is shares by other ui components.
    """
    timer: QTimer = field(init=False, default_factory=QTimer)
    """
    Timer used to update the ui periodically.
    """
    file_chooser: FileChooser = field(init=False)
    """
    Lets the user choose the files to load and save.
    """

    def __post_init__(self) -> None:
        """
        Create the window without a robot.
        """
        super().__init__()
        self.self_collision_matrix_interface = SelfCollisionMatrixInterface()
        self.file_chooser = FileChooser(parent=self)
        self.timer.start(1000)  # Time in milliseconds
        self.timer.timeout.connect(lambda: None)
        self.init_ui_components()

    def init_ui_components(self):
        """
        Initialize all ui components.
        """
        self.setWindowTitle("Self Collision Matrix Tool")
        self.setMinimumSize(800, 600)

        self.progress = ProgressBarWithText(self)

        self.table = CollisionMatrixTable(
            self_collision_matrix_interface=self.self_collision_matrix_interface
        )
        matrix_layout = QVBoxLayout()
        matrix_layout.addLayout(self._create_legend_box_layout())
        matrix_layout.addWidget(self.table)
        matrix_tab = QWidget()
        matrix_tab.setLayout(matrix_layout)

        self.sphere_tab = SphereTab(
            self_collision_matrix_interface=self.self_collision_matrix_interface
        )
        self.cancel_fitting_button = QPushButton("Cancel fitting")
        self.cancel_fitting_button.setToolTip(
            "Stops after the current link and keeps the fits that are finished."
        )
        self.cancel_fitting_button.setDisabled(True)
        self.cancel_fitting_button.clicked.connect(
            lambda checked: self.sphere_tab.cancel_fitting()
        )
        self.sphere_tab.progress_changed.connect(self.progress.set_progress)
        self.sphere_tab.fitting_changed.connect(self._fitting_changed_callback)
        progress_layout = QHBoxLayout()
        progress_layout.addWidget(self.progress)
        progress_layout.addWidget(self.cancel_fitting_button)
        self.tabs = QTabWidget()
        self.tabs.addTab(matrix_tab, "Self collision matrix")
        self.tabs.addTab(self.sphere_tab, "Collision spheres")
        self.tabs.setDisabled(True)
        self.tabs.currentChanged.connect(self._tab_changed_callback)

        layout = QVBoxLayout()
        layout.addLayout(self._create_urdf_box_layout())
        self.horizontalLine = QFrame()
        self.horizontalLine.setFrameShape(QFrame.HLine)
        self.horizontalLine.setFrameShadow(QFrame.Sunken)
        layout.addWidget(self.horizontalLine)
        layout.addLayout(self._create_srdf_box_layout())
        layout.addLayout(progress_layout)
        layout.addWidget(self.tabs)

        widget = QWidget()
        widget.setLayout(layout)
        self.setCentralWidget(widget)

        self.progress.set_progress(value=0, text="Load urdf")

    def synchronize(self) -> None:
        """
        Show the current matrix and spheres in both tabs.
        """
        self.table.synchronize()
        self.sphere_tab.synchronize()

    @called_positionally
    def _tab_changed_callback(self, index: int) -> None:
        """
        Show in RViz what belongs to the open tab.

        :param index: The index of the open tab.
        """
        if self.tabs.widget(index) is self.sphere_tab:
            self.sphere_tab.synchronize()
            return
        self.self_collision_matrix_interface.hide_spheres()

    @called_positionally
    def _fitting_changed_callback(self, is_fitting: bool) -> None:
        """
        Let the user do nothing but cancel while spheres are fitted.

        :param is_fitting: Whether spheres are being fitted.
        """
        self.load_urdf_file_button.setDisabled(is_fitting)
        self._disable_srdf_buttons(active=is_fitting)
        self.tabs.setDisabled(is_fitting)
        self.cancel_fitting_button.setEnabled(is_fitting)

    def closeEvent(self, event: QCloseEvent) -> None:
        """
        Cancel fitting, so the tool ends after the current link.

        :param event: The request to close the window.
        """
        self.sphere_tab.cancel_fitting()
        super().closeEvent(event)

    def _create_srdf_box_layout(self) -> QHBoxLayout:
        self.load_srdf_button = QPushButton("Load from srdf")
        self.load_srdf_button.clicked.connect(self._load_srdf_button_callback)
        self.compute_srdf_button = QPushButton("Compute self collision matrix")
        self.compute_srdf_button.clicked.connect(self._compute_srdf_button_callback)
        self.disable_bodies_button = QPushButton("Disable links")
        self.disable_bodies_button.clicked.connect(self._disable_bodies_button_callback)
        self.save_srdf_button = QPushButton("Save as srdf")
        self.save_srdf_button.clicked.connect(self._save_srdf_button_callback)
        srdf_bottoms = QHBoxLayout()
        srdf_bottoms.addWidget(self.compute_srdf_button)
        srdf_bottoms.addWidget(self.disable_bodies_button)
        srdf_bottoms.addWidget(self.load_srdf_button)
        srdf_bottoms.addWidget(self.save_srdf_button)
        self.disable_srdf_buttons()
        return srdf_bottoms

    def _create_urdf_box_layout(self) -> QHBoxLayout:
        self.load_urdf_file_button = QPushButton("Load urdf from file")
        self.load_urdf_file_button.clicked.connect(self._load_urdf_file_button_callback)
        self.urdf_progress = ProgressBarWithText(self)
        self.urdf_progress.set_progress(value=0, text="No urdf loaded")
        urdf_section = QHBoxLayout()
        urdf_section.addWidget(self.load_urdf_file_button)
        urdf_section.addWidget(self.urdf_progress)
        return urdf_section

    def _create_legend_box_layout(self) -> QHBoxLayout:
        """
        :return: A row with the color of each reason, explained by its tooltip.
        """
        legend = QHBoxLayout()

        for reason, color in reason_color_map.items():
            if reason is not None:
                label = QLabel(reason.name)
            else:
                label = QLabel("check collision")
            label.setStyleSheet(
                f"background-color: rgb{color}; color: rgb{get_readable_color(*color)};"
            )

            match reason:
                case DisableCollisionReason.Never:
                    tooltip = "These links are never in contact."
                case DisableCollisionReason.Unknown:
                    tooltip = "This link pair was disabled for an unknown reason."
                case DisableCollisionReason.Adjacent:
                    tooltip = (
                        "These links are parent and child, or only connected by "
                        "joints that cannot move."
                    )
                case DisableCollisionReason.Default:
                    tooltip = (
                        "This link pair is in collision in the robot's default state."
                    )
                case DisableCollisionReason.AlmostAlways:
                    tooltip = "This link pair is almost always in collision."
                case _:
                    tooltip = "Collisions will be computed."

            label.setToolTip(tooltip)
            legend.addWidget(label)
        return legend

    def _compute_srdf_button_callback(self):
        dialog = ComputeSelfCollisionMatrixParameterDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            parameters = dialog.get_parameter_map()
            self.self_collision_matrix_interface.compute_self_collision_matrix(
                progress_bar=self.progress.set_progress,
                **parameters,
            )
            self.table.synchronize()
            self.progress.set_progress(value=100, text="Done checking collisions")
        else:
            self.progress.set_progress(value=0, text="Canceled collision checking")

    def _disable_bodies_button_callback(self) -> None:
        """
        Let the user disable links, and update both tabs.
        """
        dialog = DisableBodiesDialog(
            self_collision_matrix_interface=self.self_collision_matrix_interface
        )
        dialog.exec_()
        self.synchronize()

    def disable_srdf_buttons(self):
        self._disable_srdf_buttons(active=True)

    def enable_srdf_buttons(self):
        self._disable_srdf_buttons(active=False)

    def _disable_srdf_buttons(self, *, active: bool):
        self.save_srdf_button.setDisabled(active)
        self.load_srdf_button.setDisabled(active)
        self.disable_bodies_button.setDisabled(active)
        self.compute_srdf_button.setDisabled(active)

    @contextmanager
    def _show_errors_in_dialog(self) -> Iterator[None]:
        """
        Show an error raised inside the block to the user, and keep the tool running.
        """
        try:
            yield
        except Exception as error:
            traceback.print_exc()
            QMessageBox.critical(self, "Error", str(error))

    def _load_srdf_button_callback(self) -> None:
        """
        Let the user choose an SRDF file, and show its matrix and spheres.
        """
        srdf_file = self.file_chooser.choose_file(
            file=RobotFile.SRDF, purpose=FilePurpose.LOAD
        )
        if srdf_file is None:
            return
        if not os.path.isfile(srdf_file):
            QMessageBox.critical(self, "Error", f"File does not exist: \n{srdf_file}")
            return
        with self._show_errors_in_dialog():
            self.self_collision_matrix_interface.load_srdf(srdf_path=srdf_file)
            self.synchronize()
            self.progress.set_progress(value=100, text=f"Loaded {srdf_file}")

    def _load_urdf_file_button_callback(self) -> None:
        """
        Let the user choose a URDF file, and show its robot in both tabs.
        """
        urdf_file = self.file_chooser.choose_file(
            file=RobotFile.URDF, purpose=FilePurpose.LOAD
        )
        if urdf_file is None:
            return
        if not os.path.isfile(urdf_file):
            QMessageBox.critical(self, "Error", f"File does not exist: \n{urdf_file}")
            return

        self.self_collision_matrix_interface.load_urdf(urdf_path=urdf_file)
        self.urdf_progress.set_progress(value=0, text=f"Loading {urdf_file}")
        self.urdf_progress.set_progress(value=10, text=f"Parsing {urdf_file}")
        self.urdf_progress.set_progress(
            value=50, text=f"Applying vhacd to concave meshes of {urdf_file}"
        )
        self.urdf_progress.set_progress(value=80, text=f"Updating table {urdf_file}")
        self.synchronize()
        self.enable_srdf_buttons()
        self.tabs.setDisabled(False)
        self.urdf_progress.set_progress(value=100, text=f"Loaded {urdf_file}")

    def _save_srdf_button_callback(self) -> None:
        """
        Let the user choose where to save the matrix and the spheres.
        """
        srdf_path = self.file_chooser.choose_file(
            file=RobotFile.SRDF, purpose=FilePurpose.SAVE
        )
        if srdf_path is None:
            return
        with self._show_errors_in_dialog():
            self.self_collision_matrix_interface.safe_srdf(file_path=srdf_path)
            self.progress.set_progress(value=100, text=f"Saved {srdf_path}")

    def die(self):
        if not rclpy.ok():
            QApplication.quit()


class StatusMessage(StrEnum):
    """
    Messages the tool logs about its own state, for whoever launched it to read.
    """

    READY = "Collision matrix tool is ready."
    """
    Logged once the event loop runs, from which point SIGINT closes the tool.
    """


quit_requested = False
"""
Set when SIGINT arrives, so a signal that lands before the event loop starts is not lost.
"""


def handle_sigint(sig, frame):
    """Handler for the SIGINT signal.

    Only records the request and asks the event loop to quit -- background_node.shutdown() joins
    the spinner thread and destroys the rclpy node, which is unsafe to run from a signal
    handler interrupting Qt's event loop. The single background_node.shutdown() call after
    app.exec_() returns handles it instead, whether the loop ended via this signal or a
    normal window close.

    Qt ignores a quit issued before ``exec_()`` starts, so the flag is what makes a
    signal arriving during start-up take effect: :func:`quit_when_requested` delivers it
    on the first tick of the running loop.
    """
    global quit_requested
    quit_requested = True
    QApplication.quit()


def announce_ready():
    """
    Log :attr:`StatusMessage.READY`, so whoever launched the tool knows SIGINT now closes it.
    """
    logger.info(StatusMessage.READY)


def quit_when_requested():
    """
    Quit the application if SIGINT was received, including before the loop was running.
    """
    if quit_requested:
        QApplication.quit()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    background_node.init_node("self_collision_matrix_updater")
    signal.signal(signal.SIGINT, handle_sigint)

    app = QApplication(sys.argv)
    # Qt's event loop blocks the interpreter, so it has to surface periodically for
    # Python to run signal handlers at all, and to pick up a SIGINT that preceded it.
    signal_timer = QTimer()
    signal_timer.timeout.connect(quit_when_requested)
    signal_timer.start(100)

    window = Application()
    window.show()
    # Fires on the first iteration of the running event loop.
    QTimer.singleShot(0, announce_ready)
    exit_code = app.exec_()
    background_node.shutdown()
    sys.exit(exit_code)
