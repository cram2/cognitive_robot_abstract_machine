"""
Reading the images RoboKudo's pipelines publish, in a ROS context the listener owns.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import pytest
from typing_extensions import List, Optional, Sequence

rclpy = pytest.importorskip("rclpy")

from rclpy.constants import S_TO_NS
from rclpy.context import Context
from rclpy.time import Time
from sensor_msgs.msg import Image

from cramera_bridge.live.perception_images import (
    PerceptionCamera,
    PerceptionImages,
    PngImage,
    RawImage,
    SeenImage,
)
from cramera_bridge.live.ros_perception_images import (
    RoboKudoImageListener,
    image_title,
)
from cramera_protocol.bundle.scene import PerceptionImageSource

TOPIC = "/cramera_test_pipeline/ClusterColorAnnotator/output_image"
"""
The topic the test publishes on, named as a RoboKudo visualizer names it.
"""

DELIVERY_TIMEOUT_SECONDS = 10.0
"""
How long the test waits for a published image to arrive.
"""

POLL_SECONDS = 0.05
"""
How often the test publishes and looks whether the image arrived.
"""

PERCEIVING_ROBOT = object()
"""
Stands in for the robot that perceived, which the listener does not read.
"""


def red_pixel(encoding: str) -> Image:
    """
    :param encoding: How the image is labelled.
    :return: An image of one red pixel, encoded blue first.
    """
    return Image(height=1, width=1, encoding=encoding, step=3, data=bytes([0, 0, 255]))


@pytest.mark.parametrize(
    "encoding",
    # 8UC3 is how cv_bridge labels an OpenCV image converted without an encoding.
    ["bgr8", "8UC3"],
)
def test_an_image_published_while_a_step_ran_is_one_of_its_images(encoding):
    listener = RoboKudoImageListener().start()
    sender_context = Context()
    rclpy.init(context=sender_context)
    node = rclpy.create_node("cramera_test_robokudo", context=sender_context)
    publisher = node.create_publisher(Image, TOPIC, 1)
    before = listener.images(None, None, [])
    listener.observe_started()
    deadline = time.monotonic() + DELIVERY_TIMEOUT_SECONDS
    waiting = threading.Event()
    seen = []
    while not seen and time.monotonic() < deadline:
        publisher.publish(red_pixel(encoding))
        waiting.wait(POLL_SECONDS)
        seen = listener.images(None, None, [])
    listener.observe_started()
    after_next_start = listener.images(None, None, [])
    thread = listener.thread
    listener.stop()
    node.destroy_node()
    sender_context.try_shutdown()
    assert before == []
    (image,) = seen
    assert (image.title, image.source) == (
        "Result: ClusterColorAnnotator",
        PerceptionImageSource.ROBOKUDO,
    )
    assert image.png.startswith(b"\x89PNG")
    assert after_next_start == []
    assert not thread.is_alive()
    assert listener.context.ok() is False


def test_a_subscription_has_room_for_more_than_one_waiting_image():
    sender_context = Context()
    rclpy.init(context=sender_context)
    node = rclpy.create_node("cramera_test_robokudo_room", context=sender_context)
    node.create_publisher(Image, TOPIC, 10)
    listener = RoboKudoImageListener().start()
    deadline = time.monotonic() + DELIVERY_TIMEOUT_SECONDS
    waiting = threading.Event()
    while TOPIC not in listener.subscriptions and time.monotonic() < deadline:
        waiting.wait(POLL_SECONDS)
    subscription = listener.subscriptions.get(TOPIC)
    listener.stop()
    node.destroy_node()
    sender_context.try_shutdown()
    assert subscription is not None
    # With room for one, Fast DDS drops the first image a new subscription gets on some
    # of RoboKudo's topics.
    assert subscription.qos_profile.depth > 1


def test_a_topic_created_while_the_listener_s_clock_stands_still_is_found():
    topic = "/cramera_test_pipeline/LaterAnnotator/output_image"
    listener = RoboKudoImageListener(clock=SetClock()).start()
    sender_context = Context()
    rclpy.init(context=sender_context)
    node = rclpy.create_node("cramera_test_robokudo_later", context=sender_context)
    node.create_publisher(Image, topic, 10)
    deadline = time.monotonic() + DELIVERY_TIMEOUT_SECONDS
    waiting = threading.Event()
    while topic not in listener.subscriptions and time.monotonic() < deadline:
        waiting.wait(POLL_SECONDS)
    found = topic in listener.subscriptions
    listener.stop()
    node.destroy_node()
    sender_context.try_shutdown()
    assert found


def test_an_image_is_titled_by_its_annotator_else_its_pipeline():
    assert image_title(TOPIC) == "ClusterColorAnnotator"
    assert image_title("/demo/output_image") == "demo"


# %% the step an image is one of


@dataclass(kw_only=True)
class SetClock:
    """
    Stands in for the wall clock, showing the time a test sets.
    """

    now: float = 0.0
    """
    The time shown, in seconds.
    """

    def __call__(self) -> float:
        """
        :return: The time shown.
        """
        return self.now


@dataclass(kw_only=True)
class ListenedSteps:
    """
    The perception steps of a plan, the images of which only a listener takes that was
    not started, so the test hands it every image, on a clock the test sets.
    """

    clock: SetClock = field(default_factory=SetClock)
    """
    The listener's clock.
    """

    listener: RoboKudoImageListener = field(init=False)
    """
    The listener.
    """

    perception_images: PerceptionImages = field(init=False)
    """
    The images of every step.
    """

    def __post_init__(self) -> None:
        self.listener = RoboKudoImageListener(clock=self.clock)
        self.perception_images = PerceptionImages(cameras=[self.listener])

    def start(self, *, at: float) -> None:
        """
        :param at: When the next step starts.
        """
        self.clock.now = at
        self.perception_images.observe_started()

    def end(self, *, identifier: str, at: float) -> None:
        """
        :param identifier: The identity of the step that ends.
        :param at: When it ends.
        """
        self.clock.now = at
        self.perception_images.observe_ended(identifier, None, PERCEIVING_ROBOT, [])

    def receive(
        self,
        *,
        image: Image,
        at: float,
        topic: str = TOPIC,
        published: Optional[float] = None,
    ) -> None:
        """
        :param image: An image.
        :param at: When it arrives.
        :param topic: The topic it is published on.
        :param published: When it was published; when it arrives if not given.
        """
        self.clock.now = at
        info = {
            "source_timestamp": int((at if published is None else published) * S_TO_NS)
        }
        self.listener.delivery(topic)(image, info)

    def images(self, *, identifier: str) -> List[bytes]:
        """
        :param identifier: A step's identity.
        :return: The PNG files of its images.
        """
        return [taken.image.png for taken in self.perception_images.of_step(identifier)]

    def titles(self, *, identifier: str) -> List[str]:
        """
        :param identifier: A step's identity.
        :return: The titles of its images.
        """
        return [
            taken.image.title for taken in self.perception_images.of_step(identifier)
        ]


@pytest.fixture
def steps() -> ListenedSteps:
    """
    :return: The perception steps of a plan, none started yet.
    """
    return ListenedSteps()


def dark_red_pixel() -> Image:
    """
    :return: An image of one dark red pixel, encoded blue first.
    """
    return Image(height=1, width=1, encoding="bgr8", step=3, data=bytes([0, 0, 128]))


def stamped(image: Image, stamp: float) -> Image:
    """
    :param image: An image.
    :param stamp: When the analysis it shows ran, in seconds.
    :return: The image, stamped with that time.
    """
    image.header.stamp = Time(seconds=stamp).to_msg()
    return image


def png(image: Image) -> bytes:
    """
    :param image: An image.
    :return: The image as a perception step keeps it.
    """
    pixels = RawImage(
        image.encoding, image.width, image.height, image.step, bytes(image.data)
    )
    return PngImage.of_rgb(pixels.rgb())


def test_a_stamped_image_arriving_after_its_step_ended_is_one_of_its_images(steps):
    steps.start(at=10.0)
    steps.end(identifier="step", at=11.0)
    image = stamped(red_pixel("bgr8"), 10.5)
    steps.receive(image=image, at=30.0)
    assert steps.images(identifier="step") == [png(image)]


def test_a_stamped_image_arriving_while_the_next_step_runs_is_the_earlier_step_s(
    steps,
):
    steps.start(at=10.0)
    steps.end(identifier="earlier", at=11.0)
    steps.start(at=12.0)
    image = stamped(red_pixel("bgr8"), 10.5)
    steps.receive(image=image, at=12.5)
    steps.end(identifier="next", at=13.0)
    assert (steps.images(identifier="earlier"), steps.images(identifier="next")) == (
        [png(image)],
        [],
    )


def test_an_image_stamped_while_no_step_ran_is_no_step_s(steps):
    steps.start(at=10.0)
    steps.end(identifier="step", at=11.0)
    steps.receive(
        image=stamped(red_pixel("bgr8"), 10.0 - 2 * steps.listener.stamp_tolerance),
        at=12.0,
    )
    steps.receive(
        image=stamped(red_pixel("bgr8"), 11.0 + 2 * steps.listener.stamp_tolerance),
        at=12.0,
    )
    assert steps.images(identifier="step") == []


def test_an_image_without_a_stamp_is_the_step_s_until_a_grace_after_it_ended(steps):
    steps.start(at=10.0)
    steps.end(identifier="step", at=11.0)
    image = red_pixel("bgr8")
    steps.receive(image=image, at=11.0 + steps.listener.unstamped_grace / 2)
    steps.receive(image=dark_red_pixel(), at=11.0 + 2 * steps.listener.unstamped_grace)
    assert steps.images(identifier="step") == [png(image)]


def test_an_image_without_a_stamp_arriving_once_the_next_step_started_is_its_image(
    steps,
):
    steps.start(at=10.0)
    steps.end(identifier="earlier", at=11.0)
    steps.start(at=12.0)
    image = red_pixel("bgr8")
    steps.receive(image=image, at=12.5)
    steps.end(identifier="next", at=13.0)
    assert (steps.images(identifier="earlier"), steps.images(identifier="next")) == (
        [],
        [png(image)],
    )


def test_a_step_keeps_the_newest_image_of_each_topic(steps):
    steps.start(at=10.0)
    steps.receive(image=stamped(red_pixel("bgr8"), 10.2), at=10.3)
    steps.end(identifier="step", at=11.0)
    newest = stamped(dark_red_pixel(), 10.4)
    steps.receive(image=newest, at=12.0)
    assert steps.images(identifier="step") == [png(newest)]


@dataclass(kw_only=True)
class BrokenCamera(PerceptionCamera):
    """
    Fails to take the images of every step.
    """

    def images(
        self, world: object, robot: object, perceived: Sequence[object]
    ) -> List[SeenImage]:
        raise RuntimeError("The camera is broken.")


def test_an_image_arriving_after_its_step_s_images_could_not_be_taken_is_dropped(
    steps,
):
    steps.perception_images.cameras.append(BrokenCamera())
    steps.start(at=10.0)
    with pytest.raises(RuntimeError):
        steps.end(identifier="step", at=11.0)
    steps.receive(image=stamped(red_pixel("bgr8"), 10.5), at=12.0)
    assert steps.images(identifier="step") == []


# %% the images a step shows


PIPELINE_TOPIC = "/cramera_test_pipeline/output_image"
"""
The topic the test's pipeline shows the image of its active annotator on.
"""


def annotator_topic(annotator: str) -> str:
    """
    :param annotator: An annotator of the test's pipeline.
    :return: The topic its images are published on.
    """
    return f"/cramera_test_pipeline/{annotator}/output_image"


def black_pixel() -> Image:
    """
    :return: An image of one black pixel, as an annotator that drew nothing publishes.
    """
    return Image(height=1, width=1, encoding="bgr8", step=3, data=bytes(3))


def test_a_step_shows_its_input_and_the_last_image_drawn_after_it(steps):
    steps.start(at=10.0)
    for at, annotator, image in (
        (10.1, "QueryAnnotator", red_pixel("bgr8")),
        (10.2, "ImagePreprocessor", red_pixel("bgr8")),
        (10.3, "ClusterColorAnnotator", dark_red_pixel()),
        (10.4, "GenerateQueryResult", black_pixel()),
    ):
        steps.receive(image=image, at=at, topic=annotator_topic(annotator))
    steps.end(identifier="step", at=11.0)
    assert steps.titles(identifier="step") == [
        "Input: ImagePreprocessor",
        "Result: ClusterColorAnnotator",
    ]


def test_the_result_is_the_image_published_last_not_the_one_arriving_last(steps):
    steps.start(at=10.0)
    steps.receive(
        image=red_pixel("bgr8"), at=10.1, topic=annotator_topic("ImagePreprocessor")
    )
    steps.receive(
        image=dark_red_pixel(),
        at=10.2,
        topic=annotator_topic("ClusterColorAnnotator"),
        published=10.15,
    )
    steps.receive(
        image=dark_red_pixel(),
        at=10.3,
        topic=annotator_topic("ImageClusterExtractor"),
        published=10.12,
    )
    steps.end(identifier="step", at=11.0)
    assert steps.titles(identifier="step") == [
        "Input: ImagePreprocessor",
        "Result: ClusterColorAnnotator",
    ]


def test_the_image_a_pipeline_shows_of_one_of_its_annotators_is_never_the_result(
    steps,
):
    steps.start(at=10.0)
    steps.receive(
        image=red_pixel("bgr8"), at=10.1, topic=annotator_topic("ImagePreprocessor")
    )
    steps.receive(
        image=dark_red_pixel(), at=10.2, topic=annotator_topic("ClusterColorAnnotator")
    )
    steps.receive(image=red_pixel("bgr8"), at=10.3, topic=PIPELINE_TOPIC)
    steps.end(identifier="step", at=11.0)
    assert steps.titles(identifier="step") == [
        "Input: ImagePreprocessor",
        "Result: ClusterColorAnnotator",
    ]
