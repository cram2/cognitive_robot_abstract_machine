"""
A window following the statecharts other processes run, which it learns of from their
announcements and follows on the statechart topic.

.. note:: Needs ROS and PyQt5, which only this tool uses.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
from dataclasses import dataclass

from PyQt5.QtCore import QMutex, QMutexLocker
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPainter, QKeySequence
from PyQt5.QtSvg import QGraphicsSvgItem, QSvgRenderer
from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QComboBox,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QLabel,
    QGraphicsView,
    QGraphicsScene,
    QShortcut,
)
from typing_extensions import Any

from cramph.plotters.graphviz import StatechartGraphviz
from cramph.ros.statechart_fetching import StatechartFetchClient
from cramph.ros.statechart_presence import StatechartPresence
from cramph.ros.statechart_topic import StatechartObserverOnTopic, StatechartTopic
from cramph.statechart import Statechart
from krrood.patterns.called_positionally import called_positionally
from krrood_synchronization.messages import Sender
from semantic_digital_twin.adapters.ros import background_node

# %% what was drawn


@dataclass(kw_only=True)
class DrawnChanges:
    """
    How much of a statechart a drawing of it shows.
    """

    history_length: int
    """
    The length of the state history of the statechart.
    """

    change_block_count: int
    """
    The number of change blocks its structure recorded.
    """

    @classmethod
    def from_statechart(cls, *, statechart: Statechart) -> DrawnChanges:
        """
        :return: What a drawing of `statechart` as it is now shows.
        """
        return cls(
            history_length=len(statechart.state_history),
            change_block_count=len(statechart.structure_change_recorder.change_blocks),
        )


# %% the window


class SvgGrahpicsView(QGraphicsView):
    def __init__(self, *args):
        QGraphicsView.__init__(self, *args)
        self.mutex = QMutex()  # Mutex for synchronizing access to the widget

        # Set up the graphics scene
        self.scene = QGraphicsScene()
        self.setScene(self.scene)
        self.svg_item = QGraphicsSvgItem()
        self.scene.addItem(self.svg_item)

        # Configure the view
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setRenderHint(QPainter.Antialiasing)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

    def wheelEvent(self, event):
        # Only zoom when Ctrl is pressed
        if event.modifiers() & Qt.ControlModifier:
            delta = 1.0 + event.angleDelta().y() / 1200
            transform = self.transform()
            transform.scale(delta, delta)
            self.setTransform(transform)
        elif event.modifiers() & Qt.ShiftModifier:
            # Horizontal scroll when Shift is pressed
            delta = event.angleDelta().y()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta
            )
        else:
            # Pass the event to parent if Ctrl or Shift is not pressed
            super().wheelEvent(event)

    def load(self, *, svg_path):
        with QMutexLocker(self.mutex):
            renderer = QSvgRenderer(svg_path)
            self.svg_item.setSharedRenderer(renderer)
            self.scene.setSceneRect(self.svg_item.boundingRect())
            self.fitInView(self.svg_item, Qt.KeepAspectRatio)


class DotGraphViewer(QWidget):
    """
    A window drawing a statechart another process runs at every update that changed it,
    letting the user step through the drawings of every statechart it followed.
    """

    statecharts: list[int]
    """
    The statecharts followed so far, numbered in the order they were joined.
    """

    graphs_by_statechart: dict[int, list[Any]]
    """
    The drawings of every followed statechart, one per update that changed it.
    """

    observer: StatechartObserverOnTopic
    """
    Follows the selected statechart on the statechart topic.
    """

    presence: StatechartPresence
    """
    Hears which statecharts the other processes run, announcing none itself.
    """

    drawn_statechart: Statechart | None
    """
    The copy drawn last, ``None`` before the first drawing.
    """

    drawn_changes: DrawnChanges
    """
    What the drawing of :attr:`drawn_statechart` made last shows.
    """

    def __init__(self) -> None:
        """
        Start following the announcements of the other processes on the background node,
        and open the window.
        """
        super().__init__()
        background_node.init_node("statechart_inspector")
        node = background_node.get_node()
        own_peer = Sender(node_name=node.get_name(), process_id=os.getpid())
        self.observer = StatechartObserverOnTopic(
            sender=own_peer,
            topic=StatechartTopic(node=node),
            fetch_client=StatechartFetchClient(node=node),
        )
        self.presence = StatechartPresence(node=node, peer=own_peer)
        self.drawn_statechart = None
        self.drawn_changes = DrawnChanges(history_length=0, change_block_count=0)

        self.setup_qt()

        self.graphs_by_statechart = {}
        self.statecharts = []
        self.current_statechart_index = -1
        self.current_update_index = -1

    def setup_qt(self) -> None:
        """
        Build the widgets and start the timers that refresh and draw.
        """
        self.setup_gui_components()
        self.add_keyboard_shortcuts()
        self.setup_layout()
        self.setup_statechart_refresh_timer()
        self.setup_drawing_timer()

    def setup_statechart_refresh_timer(self) -> None:
        """
        Offer the announced statecharts every second, see :meth:`refresh_statecharts`.
        """
        self.statechart_refresh_timer = QTimer(self)
        self.statechart_refresh_timer.timeout.connect(self.refresh_statecharts)
        self.statechart_refresh_timer.start(1000)

    def setup_drawing_timer(self) -> None:
        """
        Look for updates to draw ten times a second, see :meth:`draw_new_updates`.
        """
        self.drawing_timer = QTimer(self)
        self.drawing_timer.timeout.connect(self.draw_new_updates)
        self.drawing_timer.start(100)

    def setup_layout(self) -> None:
        """
        Arrange the selector above the drawing and the navigation below it.
        """
        # Layout for statechart selection
        top_layout = QHBoxLayout()
        top_layout.addWidget(self.statechart_selector)

        # Layout for navigation buttons and position label
        nav_layout = QHBoxLayout()
        nav_layout.addWidget(self.first_button)
        nav_layout.addWidget(self.previous_statechart_button)
        nav_layout.addWidget(self.prev_button)
        nav_layout.addWidget(self.position_label)
        nav_layout.addWidget(self.next_button)
        nav_layout.addWidget(self.next_statechart_button)
        nav_layout.addWidget(self.latest_button)

        # Main layout
        layout = QVBoxLayout()
        layout.addLayout(top_layout)
        layout.addWidget(self.svg_widget)
        layout.addLayout(nav_layout)
        self.setLayout(layout)

        self.setWindowTitle("Statechart Inspector")
        self.resize(800, 600)

    def setup_gui_components(self) -> None:
        """
        Create the drawing, the statechart selector and the navigation.
        """
        self.svg_widget = SvgGrahpicsView(self)
        self.svg_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.svg_widget.setMinimumSize(600, 400)

        self.statechart_selector = QComboBox(self)
        self.statechart_selector.activated.connect(self.on_statechart_selected)

        self.position_label = QLabel(self)
        self.setup_navigation_buttons()

    def setup_navigation_buttons(self) -> None:
        """
        Create the buttons stepping through the drawings and the statecharts.
        """
        self.first_button = QPushButton("First")
        self.first_button.clicked.connect(self.show_first_image)
        self.first_button.setToolTip("Home/(Shift + LeftArrow)")

        self.previous_statechart_button = QPushButton("Prev Statechart")
        self.previous_statechart_button.clicked.connect(self.show_previous_statechart)
        self.previous_statechart_button.setToolTip(
            "(Ctrl + PageDown)/(Ctrl + LeftArrow)"
        )

        self.prev_button = QPushButton("<")
        self.prev_button.clicked.connect(self.show_previous_image)
        self.prev_button.setToolTip("PageDown/LeftArrow")

        self.next_button = QPushButton(">")
        self.next_button.clicked.connect(self.show_next_image)
        self.next_button.setToolTip("PageUp/RightArrow")

        self.next_statechart_button = QPushButton("Next Statechart")
        self.next_statechart_button.clicked.connect(self.show_next_statechart)
        self.next_statechart_button.setToolTip("(Ctrl + PageUp)/(Ctrl + RightArrow)")

        self.latest_button = QPushButton("Last")
        self.latest_button.clicked.connect(self.show_latest_image)
        self.latest_button.setToolTip("End/(Shift + RightArrow)")

    def add_keyboard_shortcuts(self) -> None:
        """
        Bind the keys that step through the drawings and the statecharts.
        """
        self.left_shortcut = QShortcut(QKeySequence(Qt.Key_Left), self)
        self.left_shortcut.activated.connect(self.show_previous_image)
        self.right_shortcut = QShortcut(QKeySequence(Qt.Key_Right), self)
        self.right_shortcut.activated.connect(self.show_next_image)
        self.page_down_shortcut = QShortcut(QKeySequence(Qt.Key_PageDown), self)
        self.page_down_shortcut.activated.connect(self.show_previous_image)
        self.page_up_shortcut = QShortcut(QKeySequence(Qt.Key_PageUp), self)
        self.page_up_shortcut.activated.connect(self.show_next_image)

        self.control_left_shortcut = QShortcut(
            QKeySequence(Qt.CTRL + Qt.Key_Left), self
        )
        self.control_left_shortcut.activated.connect(self.show_previous_statechart)
        self.control_right_shortcut = QShortcut(
            QKeySequence(Qt.CTRL + Qt.Key_Right), self
        )
        self.control_right_shortcut.activated.connect(self.show_next_statechart)
        self.control_page_down_shortcut = QShortcut(
            QKeySequence(Qt.CTRL + Qt.Key_PageDown), self
        )
        self.control_page_down_shortcut.activated.connect(self.show_previous_statechart)
        self.control_page_up_shortcut = QShortcut(
            QKeySequence(Qt.CTRL + Qt.Key_PageUp), self
        )
        self.control_page_up_shortcut.activated.connect(self.show_next_statechart)

        self.shift_left_shortcut = QShortcut(QKeySequence(Qt.SHIFT + Qt.Key_Left), self)
        self.shift_left_shortcut.activated.connect(self.show_first_image)
        self.shift_right_shortcut = QShortcut(
            QKeySequence(Qt.SHIFT + Qt.Key_Right), self
        )
        self.shift_right_shortcut.activated.connect(self.show_latest_image)
        self.pos1_shortcut = QShortcut(QKeySequence(Qt.Key_Home), self)
        self.pos1_shortcut.activated.connect(self.show_first_image)
        self.end_shortcut = QShortcut(QKeySequence(Qt.Key_End), self)
        self.end_shortcut.activated.connect(self.show_latest_image)

    def refresh_statecharts(self) -> None:
        """
        Offer every statechart another process announces that it runs and that is not
        offered yet.
        """
        offered = {
            self.statechart_selector.itemData(index).statechart_id
            for index in range(self.statechart_selector.count())
        }
        for announcement in self.presence.current_announcements():
            if announcement.statechart_id in offered:
                continue
            offered.add(announcement.statechart_id)
            self.statechart_selector.addItem(
                f"{announcement.statechart_id} ({announcement.peer.node_name})",
                announcement,
            )

    @called_positionally
    def on_statechart_selected(self, index: int) -> None:
        """
        Join the statechart offered at `index`, on a thread of its own, since its peer
        answers only between two of its ticks; a peer that serves no snapshot leaves its
        error on that thread.

        :param index: The position of the statechart in the selector.
        """
        announcement = self.statechart_selector.itemData(index)
        threading.Thread(
            target=self.observer.join,
            kwargs={
                "peer": announcement.peer,
                "statechart_id": announcement.statechart_id,
            },
            daemon=True,
        ).start()

    def draw_new_updates(self) -> None:
        """
        Draw the followed statechart if an update changed it since it was drawn last,
        showing the drawing if the newest one was shown before.

        Runs in the Qt main thread.
        """
        with self.observer.holding_updates_back():
            statechart = self.observer.statechart
            if statechart is None:
                return
            changes = DrawnChanges.from_statechart(statechart=statechart)
            if statechart is self.drawn_statechart and changes == self.drawn_changes:
                return
            statechart.compiler.add_transitions()
            graph = StatechartGraphviz(statechart=statechart).to_dot_graph()

        at_last_update = not self.statecharts or (
            self.current_statechart_index == len(self.statecharts) - 1
            and self.current_update_index
            == len(self.graphs_by_statechart[self.statecharts[-1]]) - 1
        )
        if statechart is not self.drawn_statechart:
            self.statecharts.append(len(self.statecharts))
            self.graphs_by_statechart[self.statecharts[-1]] = []
        self.drawn_statechart = statechart
        self.drawn_changes = changes
        self.graphs_by_statechart[self.statecharts[-1]].append(graph)

        if at_last_update:
            self.current_statechart_index = len(self.statecharts) - 1
            self.current_update_index = (
                len(self.graphs_by_statechart[self.statecharts[-1]]) - 1
            )
            self.display_graph(
                statechart_index=self.current_statechart_index,
                update_index=self.current_update_index,
                update_position_label=False,
            )
        self.update_position_label()

    def display_graph(
        self,
        *,
        statechart_index: int,
        update_index: int,
        update_position_label: bool = True,
    ) -> None:
        """
        Show the drawing `update_index` of the statechart `statechart_index`.

        :param update_position_label: Whether to show the new position too.
        """
        graph = self.graphs_by_statechart[self.statecharts[statechart_index]][
            update_index
        ]
        if update_position_label:
            self.update_position_label()

        svg_path = "graph.svg"
        graph.write_svg(svg_path)
        graph.write_pdf("graph.pdf")
        self.svg_widget.load(svg_path=svg_path)

    def update_position_label(self) -> None:
        """
        Show which statechart and which of its drawings is shown.
        """
        statechart_count = len(self.statecharts)
        if statechart_count == 0:
            self.position_label.setText("statechart 0/0, update 0/0")
            return

        statechart_number = self.statecharts[self.current_statechart_index]
        update_count = len(self.graphs_by_statechart[statechart_number])
        position_text = f"statechart {self.current_statechart_index + 1}/{statechart_count}, update {self.current_update_index + 1}/{update_count}"
        self.position_label.setText(position_text)

    def show_first_image(self) -> None:
        """
        Show the first drawing of the first statechart.
        """
        if self.statecharts:
            self.current_statechart_index = 0
            self.current_update_index = 0
            self.display_graph(
                statechart_index=self.current_statechart_index,
                update_index=self.current_update_index,
            )

    def show_previous_image(self) -> None:
        """
        Show the drawing before the shown one, of the previous statechart if needed.
        """
        if self.statecharts:
            if self.current_update_index > 0:
                self.current_update_index -= 1
            else:
                if self.current_statechart_index > 0:
                    self.current_statechart_index -= 1
                    self.current_update_index = (
                        len(
                            self.graphs_by_statechart[
                                self.statecharts[self.current_statechart_index]
                            ]
                        )
                        - 1
                    )
            self.display_graph(
                statechart_index=self.current_statechart_index,
                update_index=self.current_update_index,
            )

    def show_next_image(self) -> None:
        """
        Show the drawing after the shown one, of the next statechart if needed.
        """
        if self.statecharts:
            if (
                self.current_update_index
                < len(
                    self.graphs_by_statechart[
                        self.statecharts[self.current_statechart_index]
                    ]
                )
                - 1
            ):
                self.current_update_index += 1
            else:
                if self.current_statechart_index < len(self.statecharts) - 1:
                    self.current_statechart_index += 1
                    self.current_update_index = 0
            self.display_graph(
                statechart_index=self.current_statechart_index,
                update_index=self.current_update_index,
            )

    def show_previous_statechart(self) -> None:
        """
        Show the first drawing of the previous statechart.
        """
        if self.statecharts and self.current_statechart_index > 0:
            self.current_statechart_index -= 1
            self.current_update_index = 0
            self.display_graph(
                statechart_index=self.current_statechart_index,
                update_index=self.current_update_index,
            )

    def show_next_statechart(self) -> None:
        """
        Show the first drawing of the next statechart.
        """
        if (
            self.statecharts
            and self.current_statechart_index < len(self.statecharts) - 1
        ):
            self.current_statechart_index += 1
            self.current_update_index = 0
            self.display_graph(
                statechart_index=self.current_statechart_index,
                update_index=self.current_update_index,
            )

    def show_latest_image(self) -> None:
        """
        Show the newest drawing of the newest statechart.
        """
        if self.statecharts:
            self.current_statechart_index = len(self.statecharts) - 1
            self.current_update_index = (
                len(
                    self.graphs_by_statechart[
                        self.statecharts[self.current_statechart_index]
                    ]
                )
                - 1
            )
            self.display_graph(
                statechart_index=self.current_statechart_index,
                update_index=self.current_update_index,
            )


# %% running the tool


def main() -> None:
    """
    Opens the inspector window and runs it until it is closed.
    """
    app = QApplication(sys.argv)

    signal.signal(signal.SIGINT, lambda *args: app.quit())

    viewer = DotGraphViewer()
    viewer.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
