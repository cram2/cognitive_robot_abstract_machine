"""
Reading the images RoboKudo's pipelines publish from ROS.

RoboKudo's visualizer publishes what each annotator drew on
``<pipeline>/<annotator>/output_image`` and the active one's on
``<pipeline>/output_image``. Imported only where ROS is installed; the listener runs in
a ROS context of its own, so it neither depends on nor shuts down a context the demo
owns.
"""

from __future__ import annotations

import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass, field, replace

import rclpy
from rclpy.constants import S_TO_NS
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.subscription import Subscription
from sensor_msgs.msg import Image
from typing_extensions import Callable, Collection, Dict, List, Optional, Sequence

from cramera_bridge.live.perception_images import (
    PerceptionCamera,
    PerceptionImages,
    PngImage,
    RawImage,
    SeenImage,
)
from cramera_protocol.bundle.scene import PerceptionImageSource
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

NODE_NAME = "cramera_perception_images"
"""
The name of the listener's ROS node.
"""

IMAGE_TYPE = "sensor_msgs/msg/Image"
"""
The ROS type name of an image.
"""

OUTPUT_IMAGE_SUFFIX = "/output_image"
"""
How the name of every topic a RoboKudo visualizer publishes an image on ends.
"""

QUEUE_DEPTH = 10
"""
How many images a subscription buffers.
"""

DISCOVERY_SECONDS = 2.0
"""
How often the listener looks for image topics a pipeline started.
"""

SPIN_TIMEOUT_SECONDS = 0.1
"""
How long one spin waits for a message, which bounds how long stopping takes.
"""

JOIN_TIMEOUT_SECONDS = 2.0
"""
How long stopping waits for the spin thread.
"""


def image_title(topic: str) -> str:
    """
    :param topic: A topic a RoboKudo visualizer publishes on.
    :return: What its images show: the annotator that drew them, else the pipeline.
    """
    return topic.removesuffix(OUTPUT_IMAGE_SUFFIX).rsplit("/", 1)[-1] or topic


def is_pipeline_topic(topic: str, topics: Collection[str]) -> bool:
    """
    :param topic: A topic a RoboKudo visualizer publishes on.
    :param topics: The topics RoboKudo's visualizers publish on.
    :return: Whether the topic is a pipeline's, which shows the image of one of the
        annotators publishing below it.
    """
    pipeline = topic.removesuffix(OUTPUT_IMAGE_SUFFIX) + "/"
    return any(
        other.removesuffix(OUTPUT_IMAGE_SUFFIX).startswith(pipeline) for other in topics
    )


@dataclass(kw_only=True)
class ListenedStep:
    """
    A perception step as the listener sees it: when it ran, and the newest image of each
    topic that is one of its images.
    """

    started: float
    """
    When the step started, on the listener's clock.
    """

    ended: Optional[float] = None
    """
    When the step ended, on the listener's clock; None while it runs.
    """

    identifier: Optional[str] = None
    """
    The step's identity, once its images were taken.
    """

    perception_images: Optional[PerceptionImages] = None
    """
    Keeps the step's images once they were taken, so that later images reach them.
    """

    images: Dict[str, SeenImage] = field(default_factory=dict)
    """
    The newest image of each topic that is one of the step's images, by topic.
    """

    published: Dict[str, int] = field(default_factory=dict)
    """
    When the newest image of each topic was published, in nanoseconds, by topic.
    """

    def seconds_outside(self, *, moment: float) -> float:
        """
        :param moment: A time on the listener's clock.
        :return: How long before the step started or after it ended the time lies, in
            seconds; zero while it ran.
        """
        if moment < self.started:
            return self.started - moment
        if self.ended is not None and moment > self.ended:
            return moment - self.ended
        return 0.0

    def select_input_and_result(self, *, input_annotator: str) -> List[SeenImage]:
        """
        :param input_annotator: The annotator whose image is the step's input.
        :return: The step's input, and its result: the image an annotator published
            last after the input.
        """
        annotator_topics = [
            topic for topic in self.images if not is_pipeline_topic(topic, self.images)
        ]
        input_topic = next(
            (
                topic
                for topic in annotator_topics
                if image_title(topic) == input_annotator
            ),
            None,
        )
        after = -1 if input_topic is None else self.published[input_topic]
        result_topic = max(
            (topic for topic in annotator_topics if self.published[topic] > after),
            key=self.published.__getitem__,
            default=None,
        )
        return [
            replace(self.images[topic], title=f"{role}: {self.images[topic].title}")
            for role, topic in (("Input", input_topic), ("Result", result_topic))
            if topic is not None
        ]


@dataclass
class RoboKudoImageListener(PerceptionCamera):
    """
    Subscribes to every image topic of RoboKudo's visualizers and keeps the newest image
    of each topic for the perception step it shows: the one that ran when its stamp says,
    else the one that started last, while it runs and shortly after. A step shows its
    input and its result.
    """

    clock: Callable[[], float] = time.time
    """
    The wall clock steps and arrivals are timed with, which RoboKudo stamps its images
    by.
    """

    stamp_tolerance: float = 0.5
    """
    How far outside the time a perception step ran, in seconds, the stamp of an image
    may lie and still be the step's.
    """

    unstamped_grace: float = 5.0
    """
    How long after a perception step ended, in seconds, an image without a stamp that
    arrives is still the step's, unless the next step started.
    """

    step_retention: float = 60.0
    """
    How long after a perception step ended, in seconds, the listener keeps it for the
    images stamped while it ran.
    """

    input_annotator: str = "ImagePreprocessor"
    """
    The annotator whose image is a perception step's input.
    """

    context: Context = field(default_factory=Context, init=False)
    """
    The ROS context the listener owns.
    """

    node: Optional[Node] = field(default=None, init=False)
    """
    The listener's node, while started.
    """

    executor: Optional[SingleThreadedExecutor] = field(default=None, init=False)
    """
    The executor delivering messages, while started.
    """

    thread: Optional[threading.Thread] = field(default=None, init=False)
    """
    The thread spinning the executor, while started.
    """

    stopping: threading.Event = field(default_factory=threading.Event, init=False)
    """
    Set when the spin thread is to end.
    """

    subscriptions: Dict[str, Subscription] = field(default_factory=dict, init=False)
    """
    The subscriptions by topic.
    """

    steps: List[ListenedStep] = field(default_factory=list, init=False)
    """
    The perception steps an image may still be one of, in the order they started.
    """

    lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    """
    Guards :attr:`subscriptions`, :attr:`steps` and the steps' images.
    """

    def start(self) -> RoboKudoImageListener:
        """
        Create the context and node, subscribe to the image topics there are and start
        spinning; a start that fails part-way releases what it created.

        :return: This listener.
        """
        rclpy.init(context=self.context)
        with ExitStack() as starting:
            starting.callback(self.stop)
            self.node = rclpy.create_node(NODE_NAME, context=self.context)
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(self.node)
            self.discover()
            self.thread = threading.Thread(
                target=self.spin, name=NODE_NAME, daemon=True
            )
            self.thread.start()
            starting.pop_all()
        return self

    def spin(self) -> None:
        """
        Deliver images, and look for new image topics now and then, until the listener
        stops.
        """
        discovered = time.monotonic()
        while not self.stopping.is_set() and self.context.ok():
            self.executor.spin_once(timeout_sec=SPIN_TIMEOUT_SECONDS)
            if time.monotonic() - discovered >= DISCOVERY_SECONDS:
                self.discover()
                discovered = time.monotonic()

    def image_topics(self) -> List[str]:
        """
        :return: Every topic a RoboKudo visualizer publishes images on.
        """
        return sorted(
            name
            for name, types in self.node.get_topic_names_and_types()
            if IMAGE_TYPE in types and name.endswith(OUTPUT_IMAGE_SUFFIX)
        )

    def discover(self) -> None:
        """
        Subscribe to the image topics not subscribed yet.
        """
        for topic in self.image_topics():
            with self.lock:
                if topic in self.subscriptions:
                    continue
                self.subscriptions[topic] = self.node.create_subscription(
                    Image, topic, self.delivery(topic), QoSProfile(depth=QUEUE_DEPTH)
                )

    def delivery(self, topic: str) -> Callable[[Image, Dict[str, int]], None]:
        """
        :param topic: A topic.
        :return: The callback keeping each of the topic's images that is not black as
            the newest of the topic for the step it shows, handed over when that step
            already ended.
        """

        def deliver(message: Image, info: Dict[str, int]) -> None:
            stamp = message.header.stamp
            with self.lock:
                step = self.find_shown_step(
                    stamp=stamp.sec + stamp.nanosec / S_TO_NS,
                    arrival=self.clock(),
                )
            if step is None:
                return
            pixels = RawImage(
                encoding=message.encoding,
                width=message.width,
                height=message.height,
                step=message.step,
                data=bytes(message.data),
            ).rgb()
            if pixels is None or not pixels.any():
                return
            image = SeenImage(
                image_title(topic),
                PerceptionImageSource.ROBOKUDO,
                PngImage.of_rgb(pixels),
            )
            with self.lock:
                step.images[topic] = image
                step.published[topic] = info["source_timestamp"]
                taken, identifier = step.perception_images, step.identifier
                images = step.select_input_and_result(
                    input_annotator=self.input_annotator
                )
            if taken is not None:
                taken.observe_arrived(identifier=identifier, camera=self, images=images)

        return deliver

    def find_shown_step(
        self, *, stamp: float, arrival: float
    ) -> Optional[ListenedStep]:
        """
        The step an image shows; the caller holds :attr:`lock`.

        :param stamp: When the analysis the image shows started, zero when unknown.
        :param arrival: When the image arrived.
        :return: The step that ran nearest the stamp, within :attr:`stamp_tolerance`;
            without a stamp, the step that started last, unless it ended more than
            :attr:`unstamped_grace` before the image arrived; None when the image shows
            no step.
        """
        if stamp > 0:
            nearest = min(
                self.steps,
                key=lambda step: step.seconds_outside(moment=stamp),
                default=None,
            )
            if (
                nearest is None
                or nearest.seconds_outside(moment=stamp) > self.stamp_tolerance
            ):
                return None
            return nearest
        if not self.steps:
            return None
        last = self.steps[-1]
        if last.ended is not None and arrival - last.ended > self.unstamped_grace:
            return None
        return last

    def observe_started(self) -> None:
        """
        Extends :meth:`PerceptionCamera.observe_started` by ending a step still running,
        and forgetting the steps that ended more than :attr:`step_retention` ago.
        """
        with self.lock:
            now = self.clock()
            if self.steps and self.steps[-1].ended is None:
                self.steps[-1].ended = now
            self.steps = [
                step for step in self.steps if now - step.ended <= self.step_retention
            ]
            self.steps.append(ListenedStep(started=now))

    def observe_ended(
        self, *, identifier: str, perception_images: PerceptionImages
    ) -> None:
        """
        Extends :meth:`PerceptionCamera.observe_ended` by noting when the step ended and
        where the images of it that arrive later are handed over.
        """
        with self.lock:
            if not self.steps:
                return
            step = self.steps[-1]
            step.ended = self.clock()
            step.identifier = identifier
            step.perception_images = perception_images

    def images(
        self, world: World, robot: AbstractRobot, perceived: Sequence[Body]
    ) -> List[SeenImage]:
        with self.lock:
            if not self.steps:
                return []
            return self.steps[-1].select_input_and_result(
                input_annotator=self.input_annotator
            )

    def stop(self) -> None:
        """
        Stop spinning, join the thread, destroy the subscriptions and the node, and shut
        down the listener's own context.
        """
        self.stopping.set()
        if self.thread is not None:
            self.thread.join(timeout=JOIN_TIMEOUT_SECONDS)
            self.thread = None
        with self.lock:
            subscriptions = list(self.subscriptions.values())
            self.subscriptions.clear()
        if self.node is not None:
            for subscription in subscriptions:
                self.node.destroy_subscription(subscription)
        if self.executor is not None:
            self.executor.shutdown()
            self.executor = None
        if self.node is not None:
            self.node.destroy_node()
            self.node = None
        self.context.try_shutdown()
