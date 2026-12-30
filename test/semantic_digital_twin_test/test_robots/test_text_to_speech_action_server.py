"""
Tests for the action server through which a robot speaks a sentence aloud.
"""

from __future__ import annotations

from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.tiago import Tiago, TiagoTextToSpeechActionServer

# %% text to speech action servers


def test_a_robot_without_text_to_speech_has_no_action_server() -> None:
    assert PR2.text_to_speech_action_server is None


def test_the_tiago_speaks_through_the_say_skill() -> None:
    assert Tiago.text_to_speech_action_server == TiagoTextToSpeechActionServer.SAY_SKILL
