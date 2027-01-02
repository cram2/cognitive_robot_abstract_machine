"""
The part shared by the pages of the model GUI that compute something given evidence.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field

from krrood.random_events.product_algebra import Event
from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from krrood.probabilistic_models.gui.controller import ModelController
from krrood.probabilistic_models.gui.variable_constraint_widget import (
    VariableConstraintWidget,
)

# %% page with evidence


@dataclass(kw_only=True)
class EvidencePage(QWidget):
    """
    A page with a section of constraints on the variables of the model, which together
    are the evidence.
    """

    controller: ModelController
    """
    The model controller.
    """

    parent: InitVar[QWidget | None] = None
    """
    The parent widget.
    """

    evidence_widgets: list[VariableConstraintWidget] = field(
        default_factory=list, init=False, repr=False, compare=False
    )
    """
    The constraints that are the evidence.
    """

    evidence_scroll_area: QScrollArea = field(init=False, repr=False, compare=False)
    """
    The scroll area around the rows of the evidence.
    """

    evidence_container: QWidget = field(init=False, repr=False, compare=False)
    """
    The widget that holds the rows of the evidence.
    """

    evidence_rows_layout: QVBoxLayout = field(init=False, repr=False, compare=False)
    """
    The layout of the rows of the evidence.
    """

    def __post_init__(self, parent: QWidget | None) -> None:
        super().__init__(parent)
        self.init_ui()

    def init_ui(self) -> None:
        """
        Create the widgets of the page.
        """

    def create_evidence_section(self) -> QWidget:
        """
        :return: The section of the evidence, with a first row if a model is loaded.
        """
        section = QWidget()
        layout = QVBoxLayout(section)

        header_layout = QHBoxLayout()
        header_label = QLabel("Evidence")
        header_label.setStyleSheet("font-size: 16pt; font-weight: bold;")
        header_layout.addWidget(header_label)

        add_button = QPushButton()
        add_button.setIcon(QIcon("icon:/primary/checklist.svg"))
        add_button.setFixedWidth(30)
        add_button.clicked.connect(self.add_evidence_row)
        header_layout.addWidget(add_button)
        layout.addLayout(header_layout)

        self.evidence_scroll_area = QScrollArea()
        self.evidence_scroll_area.setWidgetResizable(True)
        self.evidence_container = QWidget()
        self.evidence_rows_layout = QVBoxLayout(self.evidence_container)
        self.evidence_rows_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.evidence_scroll_area.setWidget(self.evidence_container)
        layout.addWidget(self.evidence_scroll_area)

        self.add_evidence_row()
        return section

    def add_evidence_row(self) -> None:
        """
        Add a row for one more evidence constraint, if a model is loaded.
        """
        if not self.controller.model:
            return

        constraint_widget = VariableConstraintWidget(
            variables=self.controller.model.variables, priors=self.controller.priors
        )
        constraint_widget.changed.connect(self.update_variable_options)
        constraint_widget.removed.connect(
            lambda: self.remove_evidence_row(
                row_widget=constraint_widget, var_widget=constraint_widget
            )
        )
        self.evidence_widgets.append(constraint_widget)
        self.evidence_rows_layout.addWidget(constraint_widget)
        self.update_variable_options()

    def remove_evidence_row(
        self, *, row_widget: QWidget, var_widget: VariableConstraintWidget
    ) -> None:
        """
        Remove a row of evidence.

        :param row_widget: The widget of the row.
        :param var_widget: The constraint of the row.
        """
        self.evidence_widgets.remove(var_widget)
        row_widget.deleteLater()
        self.update_variable_options()

    def clear_evidence_rows(self) -> None:
        """
        Remove every row of evidence.
        """
        for constraint_widget in self.evidence_widgets:
            constraint_widget.parentWidget().deleteLater()
        self.evidence_widgets.clear()

    def update_variable_options(self) -> None:
        """
        Offer every constraint only the variables no other constraint has.
        """
        selected_variables = {
            constraint_widget.variable_combo.currentData()
            for constraint_widget in self.evidence_widgets
            if constraint_widget.variable_combo.currentData() is not None
        }
        for constraint_widget in self.evidence_widgets:
            constraint_widget.update_available_variables(
                excluded_variables=selected_variables
            )

    def build_evidence_event(self) -> Event:
        """
        :return: The event of the evidence, which is empty without constraints.
        """
        return VariableConstraintWidget.event_of_constraints(
            widgets=self.evidence_widgets
        )
