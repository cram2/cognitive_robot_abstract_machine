"""
The page of the model GUI that computes posteriors given evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QFrame,
    QListWidget,
    QAbstractItemView,
)
from .plotting import ProbabilisticModelPlotWidget
from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon

from krrood.probabilistic_models.gui.evidence_page import EvidencePage
from krrood.probabilistic_models.probabilistic_model import ProbabilisticModel


@dataclass(kw_only=True)
class PosteriorWidget(EvidencePage):
    """
    The Posterior page widget of the GUI.

    Allows calculating and viewing posterior distributions given evidence.
    """

    current_posterior_model: ProbabilisticModel | None = field(
        default=None, init=False, repr=False, compare=False
    )
    """
    The current posterior model after calculation.
    """

    query_vars: list[str] = field(
        default_factory=list, init=False, repr=False, compare=False
    )
    """
    The list of selected variables to plot.
    """

    current_var_index: int = field(default=0, init=False, repr=False, compare=False)
    """
    The index of the currently plotted variable.
    """

    calculate_button: QPushButton = field(init=False, repr=False, compare=False)
    """
    The button to calculate the posterior.
    """

    query_vars_list: QListWidget = field(init=False, repr=False, compare=False)
    """
    The list widget to select query variables.
    """

    prev_button: QPushButton = field(init=False, repr=False, compare=False)
    """
    The button to show the previous plot.
    """

    next_button: QPushButton = field(init=False, repr=False, compare=False)
    """
    The button to show the next plot.
    """

    plot_container: QVBoxLayout = field(init=False, repr=False, compare=False)
    """
    The layout container for the plot and title.
    """

    plot_title: QLabel = field(init=False, repr=False, compare=False)
    """
    The label displaying the plot title.
    """

    plot_widget: ProbabilisticModelPlotWidget = field(
        init=False, repr=False, compare=False
    )
    """
    The widget that renders the distribution plots.
    """

    def init_ui(self):
        main_layout = QVBoxLayout(self)

        # Content Area
        content_layout = QHBoxLayout()

        # Query Variables Section
        query_vars_section = self.create_query_vars_section()
        content_layout.addWidget(query_vars_section, 1)

        # Vertical separator
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        content_layout.addWidget(line)

        # Evidence Section
        evidence_section = self.create_evidence_section()
        content_layout.addWidget(evidence_section, 1)

        main_layout.addLayout(content_layout)

        # Calculate Button
        self.calculate_button = QPushButton("Calculate Posterior")
        self.calculate_button.clicked.connect(self.on_calculate)
        main_layout.addWidget(self.calculate_button)

        # Result Area
        result_area = QHBoxLayout()

        # Navigation Buttons
        self.prev_button = QPushButton()
        self.prev_button.setIcon(QIcon("icon:/primary/leftarrow.svg"))
        self.prev_button.setFixedWidth(40)
        self.prev_button.clicked.connect(self.show_previous)
        self.prev_button.setEnabled(False)
        result_area.addWidget(self.prev_button)

        # Plot Area
        self.plot_container = QVBoxLayout()
        self.plot_title = QLabel("")
        self.plot_title.setStyleSheet("font-size: 16pt; font-weight: bold;")
        self.plot_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.plot_container.addWidget(self.plot_title)

        self.plot_widget = ProbabilisticModelPlotWidget()
        self.plot_widget.setMinimumHeight(400)
        self.plot_container.addWidget(self.plot_widget)

        result_area.addLayout(self.plot_container, 4)

        self.next_button = QPushButton()
        self.next_button.setIcon(QIcon("icon:/primary/rightarrow.svg"))
        self.next_button.setFixedWidth(40)
        self.next_button.clicked.connect(self.show_next)
        self.next_button.setEnabled(False)
        result_area.addWidget(self.next_button)

        main_layout.addLayout(result_area, 2)

    def create_query_vars_section(self) -> QWidget:
        section = QWidget()
        layout = QVBoxLayout(section)

        header_label = QLabel("Query Variables")
        header_label.setStyleSheet("font-size: 16pt; font-weight: bold;")
        layout.addWidget(header_label)

        self.query_vars_list = QListWidget()
        self.query_vars_list.setSelectionMode(
            QAbstractItemView.SelectionMode.MultiSelection
        )
        if self.controller.model:
            for var in sorted(self.controller.model.variables, key=lambda v: v.name):
                self.query_vars_list.addItem(var.name)

        layout.addWidget(self.query_vars_list)
        return section

    def on_calculate(self):
        """
        Compute the posterior under the evidence and plot the selected variables.
        """
        if not self.controller.model:
            return

        evidence_event = self.build_evidence_event()
        self.current_posterior_model = self.controller.calculate_posterior(
            evidence=evidence_event
        )

        selected_items = self.query_vars_list.selectedItems()
        self.query_vars = [item.text() for item in selected_items]

        if not self.query_vars:
            # Default to all if none selected? Or show nothing?
            # Original app seems to default to all if nothing selected in dropdown.
            pass

        self.current_var_index = 0
        self.update_plot()

    def update_plot(self):
        """
        Plot the marginal of the current query variable under the posterior.
        """
        if not self.current_posterior_model or not self.query_vars:
            self.plot_title.setText("")
            # Maybe show a placeholder or clear the chart
            self.prev_button.setEnabled(False)
            self.next_button.setEnabled(False)
            return

        var_name = self.query_vars[self.current_var_index]
        self.plot_title.setText(f"Posterior Distribution of {var_name}")

        variable = self.controller.variable_map[var_name]

        try:
            # Calculate marginal for the specific variable
            marginal = self.current_posterior_model.marginal(variables=[variable])
            self.plot_widget.set_model(model=marginal)

        except Exception as e:
            print(f"Error generating plot: {e}")
            import traceback

            traceback.print_exc()

        self.prev_button.setEnabled(self.current_var_index > 0)
        self.next_button.setEnabled(self.current_var_index < len(self.query_vars) - 1)

    def show_previous(self):
        if self.current_var_index > 0:
            self.current_var_index -= 1
            self.update_plot()

    def show_next(self):
        if self.current_var_index < len(self.query_vars) - 1:
            self.current_var_index += 1
            self.update_plot()

    def refresh(self) -> None:
        """
        Called when a new model is loaded.
        """
        if not self.controller.model:
            return

        # Refresh variable list
        self.query_vars_list.clear()
        for var in sorted(self.controller.model.variables, key=lambda v: v.name):
            self.query_vars_list.addItem(var.name)

        # Clear evidence rows
        self.clear_evidence_rows()
        self.add_evidence_row()

        self.current_posterior_model = None
        self.query_vars = []
        self.update_plot()
