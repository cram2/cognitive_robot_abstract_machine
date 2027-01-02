"""
Tests that the pages of the model GUI can be refreshed for a new model.
"""

from __future__ import annotations

import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QWidget

from krrood.probabilistic_models.gui.mode_widget import ModeWidget
from krrood.probabilistic_models.gui.posterior_widget import PosteriorWidget
from krrood.probabilistic_models.gui.query_widget import QueryWidget

# %% refreshed pages


def delete_if_marked(widget: QWidget) -> None:
    """
    Delete a widget if it is marked for deletion, as the event loop would.

    :param widget: The widget.
    """
    QCoreApplication.sendPostedEvents(widget, QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("page_type", [ModeWidget, PosteriorWidget])
def test_a_refreshed_page_has_one_new_evidence_row(controller, page_type):
    page = page_type(controller=controller)
    [old_row] = page.evidence_widgets
    container = old_row.parentWidget()

    page.refresh()
    delete_if_marked(old_row)
    delete_if_marked(container)

    [new_row] = page.evidence_widgets
    assert not shiboken6.isValid(old_row)
    assert shiboken6.isValid(container)
    assert new_row.parentWidget() is container


def test_a_refreshed_query_page_keeps_the_containers_of_its_rows(controller):
    page = QueryWidget(controller=controller)
    rows = [*page.query_widgets, *page.evidence_widgets]
    containers = [row.parentWidget() for row in rows]

    page.refresh()
    for widget in [*rows, *containers]:
        delete_if_marked(widget)

    assert not any(shiboken6.isValid(row) for row in rows)
    assert all(shiboken6.isValid(container) for container in containers)
