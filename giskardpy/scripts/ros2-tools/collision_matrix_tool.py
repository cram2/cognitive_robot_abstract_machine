#!/usr/bin/env python
"""
A graphical tool to compute and edit the self-collision matrix of a robot, and to save
it as an SRDF file.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from pathlib import Path
from typing_extensions import Callable, Iterator

import rclpy
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QDoubleValidator, QIntValidator
from PyQt5.QtWidgets import (
    QApplication,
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
    QLabel,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QScrollArea,
)

from semantic_digital_twin.adapters.ros import background_node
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
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from krrood_image.color import Color
from semantic_digital_twin.world_description.world_entity import Body
from krrood.patterns.called_positionally import called_positionally

logger = logging.getLogger(__name__)


class DisableCollisionReason(Enum):
    """
    Enum for reasons why two bodies are disabled from colliding.
    """

    Unknown = -1
    Never = 1
    Adjacent = 2
    Default = 3
    AlmostAlways = 4


reason_color_map = {
    DisableCollisionReason.Never: (163, 177, 233),  # blue
    DisableCollisionReason.Adjacent: (233, 163, 163),  # red
    DisableCollisionReason.AlmostAlways: (233, 163, 231),  # purple
    DisableCollisionReason.Default: (233, 231, 163),  # yellow
    DisableCollisionReason.Unknown: (153, 76, 0),  # brown
    None: (100, 255, 100),
}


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
    robot: AbstractRobot = field(init=False)
    """
    MinimalRobot instance for computing self-collision matrix.
    """

    def __post_init__(self) -> None:
        """
        Start with a world that holds only a ``map`` body.
        """
        self.world = World()
        with self.world.modify_world():
            self.world.add_body(body=Body(name=PrefixedName(name="map")))

    def load_urdf(self, *, urdf_path: str) -> None:
        """
        Replace the robot, and forget the matrix and the spheres of the previous one.

        :param urdf_path: The URDF file of the robot.
        """
        robot_world = URDFParser.from_file(file_path=urdf_path).create_world()
        self.self_collision_matrix_rule = SelfCollisionMatrixRule()
        self._reset_reasons()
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
        VizMarkerPublisher(
            _world=self.world,
            node=background_node.get_node(),
            shape_source=ShapeSource.COLLISION_ONLY,
        )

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
        Replace the matrix by one computed from sampled configurations of the robot.

        :param progress_bar: Called with the progress in percent and a description.
        :param kwargs: The parameters of
            :meth:`SelfCollisionMatrixRule.compute_self_collision_matrix`.
        """
        self.self_collision_matrix_rule.compute_self_collision_matrix(
            robot=self.robot, progress_callback=progress_bar, **kwargs
        )
        self._reset_reasons()

    def load_srdf(self, *, srdf_path: str) -> None:
        """
        Load the matrix and the spheres of the robot. If one of them cannot be loaded,
        both stay as they were.

        :param srdf_path: The SRDF file that holds them.
        """
        collision_srdf = CollisionSRDF(srdf_file=Path(srdf_path))
        loaded_rule = collision_srdf.load_self_collision_matrix(world=self.world)
        with self.world.modify_world():
            collision_srdf.load_collision_spheres(bodies=self.robot.bodies)
        self.self_collision_matrix_rule = loaded_rule
        self._reset_reasons()

    def _reset_reasons(self) -> None:
        """
        Give exactly the pairs the matrix allows a reason, which is unknown.
        """
        self._reasons = {}
        for collision_check in self.self_collision_matrix_rule.allowed_collision_pairs:
            self.set_reason_for_pair(
                body_a=collision_check.body_a,
                body_b=collision_check.body_b,
                reason=DisableCollisionReason.Unknown,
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
            rule=self.self_collision_matrix_rule, robot_name=self.robot.name.name
        )
        collision_srdf.save_collision_spheres(bodies=self.robot.bodies)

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

    def __post_init__(self):
        super().__init__()
        self.self_collision_matrix_interface = SelfCollisionMatrixInterface()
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

        layout = QVBoxLayout()
        layout.addLayout(self._create_urdf_box_layout())
        self.horizontalLine = QFrame()
        self.horizontalLine.setFrameShape(QFrame.HLine)
        self.horizontalLine.setFrameShadow(QFrame.Sunken)
        layout.addWidget(self.horizontalLine)
        layout.addLayout(self._create_srdf_box_layout())
        layout.addWidget(self.progress)
        layout.addLayout(self._create_legend_box_layout())
        layout.addWidget(self.table)

        widget = QWidget()
        widget.setLayout(layout)
        self.setCentralWidget(widget)

        self.progress.set_progress(value=0, text="Load urdf")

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
                        "This link pair is only connected by joints that cannot move."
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

    def _disable_bodies_button_callback(self):
        dialog = DisableBodiesDialog(
            self_collision_matrix_interface=self.self_collision_matrix_interface
        )
        dialog.exec_()
        self.table.synchronize()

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
        Load the SRDF file the user selects.
        """
        srdf_file = self.popup_srdf_path_with_dialog(save=False)
        if srdf_file is None:
            return
        if not os.path.isfile(srdf_file):
            QMessageBox.critical(self, "Error", f"File does not exist: \n{srdf_file}")
            return
        with self._show_errors_in_dialog():
            self.self_collision_matrix_interface.load_srdf(srdf_path=srdf_file)
            self.table.synchronize()
            self.progress.set_progress(value=100, text=f"Loaded {srdf_file}")

    def _load_urdf_file_button_callback(self):
        options = QFileDialog.Options()
        options |= QFileDialog.ReadOnly
        urdf_file, _ = QFileDialog.getOpenFileName(
            self,
            "QFileDialog.getOpenFileName()",
            "",
            "urdf files (*.urdf);;All files (*)",
            options=options,
        )
        if urdf_file:
            if not os.path.isfile(urdf_file):
                QMessageBox.critical(
                    self, "Error", f"File does not exist: \n{urdf_file}"
                )
                return

            self.self_collision_matrix_interface.load_urdf(urdf_path=urdf_file)
            self.urdf_progress.set_progress(value=0, text=f"Loading {urdf_file}")
            self.urdf_progress.set_progress(value=10, text=f"Parsing {urdf_file}")
            self.urdf_progress.set_progress(
                value=50, text=f"Applying vhacd to concave meshes of {urdf_file}"
            )
            self.urdf_progress.set_progress(
                value=80, text=f"Updating table {urdf_file}"
            )
            self.table.synchronize()
            self.enable_srdf_buttons()
            self.urdf_progress.set_progress(value=100, text=f"Loaded {urdf_file}")

    def popup_srdf_path_with_dialog(self, *, save: bool) -> str | None:
        """
        Creates the popup dialog for selecting the path to the srdf file.
        :param save: whether to open a save file dialog or an open file dialog.
        :return: the selected file path
        """
        options = QFileDialog.Options()
        options |= QFileDialog.ReadOnly
        if save:
            srdf_file, _ = QFileDialog.getSaveFileName(
                self,
                "QFileDialog.getSaveFileName()",
                filter="srdf files (*.srdf);;All files (*)",
                options=options,
            )
        else:
            srdf_file, _ = QFileDialog.getOpenFileName(
                self,
                "QFileDialog.getOpenFileName()",
                filter="srdf files (*.srdf);;All files (*)",
                options=options,
            )

        return srdf_file or None

    def _save_srdf_button_callback(self) -> None:
        """
        Save to the SRDF file the user selects.
        """
        srdf_file = self.popup_srdf_path_with_dialog(save=True)
        if srdf_file is None:
            return
        with self._show_errors_in_dialog():
            self.self_collision_matrix_interface.safe_srdf(file_path=srdf_file)
            self.progress.set_progress(value=100, text=f"Saved {srdf_file}")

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
