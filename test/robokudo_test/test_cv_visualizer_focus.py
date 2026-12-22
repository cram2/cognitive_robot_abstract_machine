"""
Tests that a key press reaches the visualizer whose window has the focus.
"""

from __future__ import annotations

# %% Imports
import os
from pathlib import Path

import pytest
from robokudo.annotators.testing import SlowAnnotator
from robokudo.pipeline import Pipeline
from robokudo.vis.cv_visualizer import CVVisualizer
from robokudo.vis.visualizer import Visualizer

# %% Focused window


@pytest.fixture
def focused_pipeline_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Let the window of the pipeline ``FocusedPipeline`` have the focus.
    """
    directory = Path(__file__).parent / "dataset" / "focused_window"
    monkeypatch.setenv("PATH", str(directory), prepend=os.pathsep)
    monkeypatch.setattr(Visualizer, "instances", [])


def test_key_press_is_handled_by_the_visualizer_of_the_focused_window(
    focused_pipeline_window: None,
) -> None:
    CVVisualizer.new_visualizer_instance(
        pipeline=Pipeline(name="OtherPipeline", children=[SlowAnnotator()]),
        shared_visualizer_state=Visualizer.SharedState(),
    )
    focused_visualizer = CVVisualizer.new_visualizer_instance(
        pipeline=Pipeline(name="FocusedPipeline", children=[SlowAnnotator()]),
        shared_visualizer_state=Visualizer.SharedState(),
    )

    assert CVVisualizer.get_gui_handler_for_detected_key() is focused_visualizer
