"""
Tests for the topic a robot's speech recognition publishes the recognized sentences on.
"""

from __future__ import annotations

from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.tiago import Tiago, TiagoSpeechRecognitionTopic

# %% speech recognition topics


def test_a_robot_without_speech_recognition_has_no_topic() -> None:
    assert PR2.speech_recognition_topic is None


def test_the_tiago_hears_on_the_topic_of_any_voice() -> None:
    assert (
        Tiago.speech_recognition_topic == TiagoSpeechRecognitionTopic.ANONYMOUS_SPEAKER
    )
