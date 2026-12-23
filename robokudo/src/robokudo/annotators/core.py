"""
Core annotator classes for RoboKudo.

This module provides base classes for implementing annotators in RoboKudo.

:Classes:
    * BaseAnnotator - Core functionality for CAS access, tree structure, and GUI result handling
    * ThreadedAnnotator - Extends BaseAnnotator for long-running operations that should not block the main thread

:Features:
    * Common Analysis Structure (CAS) access
    * Tree structure navigation
    * GUI result handling
    * Thread-safe operation
    * Variable publishing
    * Action client integration
"""

# %% Imports
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from py_trees.behaviour import Behaviour
from py_trees.blackboard import Blackboard
from py_trees.common import Status
from rclpy.time import Time
from semantic_digital_twin.world import World
from sensor_msgs.msg import JointState
from typing_extensions import Any, Callable, Generic, TypeVar, cast

import robokudo.pipeline  # Work around circular import
from robokudo.annotators.exceptions import EmptyAnalysisScope
from robokudo.annotators.outputs import (
    AnnotatorOutputs,
    AnnotatorOutputStruct,
)
from robokudo.cas import CAS, CASViews
from robokudo.datastructures.annotator_descriptor import (
    AnnotatorDescriptor,
    BaseAnnotatorDescriptor,
)
from robokudo.defs import PACKAGE_NAME
from robokudo.types.core import Annotation
from robokudo.utils.tree import find_parent_of_type

"""
This module contains superclasses for annotators.  the two main superclasses are Base- and ThreadedAnnotator.
The first superclass provides convenience methods to access the CAS, 
the tree structure as well as GUI result related functionality.
The threaded annotator provides functionality to call long-running annotators without blocking the main thread.
"""

logger = logging.getLogger(__name__)


# %% Annotator configuration types
DescriptorType = TypeVar("DescriptorType", bound=AnnotatorDescriptor)
"""Concrete descriptor carried by an annotator family member."""


# %% Base annotator
@dataclass(kw_only=True, eq=False)
class BaseAnnotator(Behaviour, Generic[DescriptorType], SubClassSafeGeneric):
    """
    Base class for all RoboKudo annotators.

    This class provides core functionality for CAS access, tree structure navigation,
    and GUI result handling. It serves as the foundation for implementing annotators in
    the RoboKudo framework.

    Annotators may obtain RoboKudo's shared ROS node at any point in their lifecycle,
    including while its executor is spinning, and may create and use ROS entities on it.
    The application owns that node; annotators must not destroy it or shut down its
    context.
    """

    name: str = field(default=cast(str, None))
    """Behaviour-tree label, defaulting to the concrete class's qualified name."""

    descriptor: DescriptorType = field(
        default=cast(DescriptorType, None), kw_only=True, repr=False
    )
    """Effective configuration, populated before initialization completes."""

    rk_logger: logging.Logger = field(init=False, repr=False)
    """Logger for annotator processing and lifecycle messages."""

    @classproperty
    def descriptor_type(cls) -> type[DescriptorType]:
        """Configuration constructor selected by the annotator's generic binding."""
        if all(
            isinstance(parameter, TypeVar)
            for parameter in cls.get_generic_type_parameters()
        ):
            return cast(type[DescriptorType], BaseAnnotatorDescriptor)
        return cls.get_type_of_generic_parameter(parameter=DescriptorType)

    def __post_init__(self) -> None:
        """Initialize behaviour-tree identity, effective configuration, and logging."""
        name = type(self).__qualname__ if self.name is None else self.name
        Behaviour.__init__(self, name=name)
        if self.descriptor is None:
            self.descriptor = self.descriptor_type()
        self.rk_logger = logging.getLogger(PACKAGE_NAME)

    def setup(self, **kwargs: Any) -> bool:
        """
        Perform delayed initialization.

        This method is called for initialization tasks after the constructor has been
        called. Setup may run after the shared ROS node's executor has started. An
        annotator may obtain that node with
        :meth:`semantic_digital_twin.adapters.ros.node_registry.ROSNodeRegistry.get`
        and create or use ROS entities on it. See :class:`BaseAnnotator` for its
        ownership contract.
        """
        logger.debug("%s.setup()" % self.__class__.__name__)
        return True

    def initialise(self) -> None:
        """
        Initialize the annotator state.

        Called when first tick is received and anytime status is not running.
        """
        logger.debug("%s.initialise()" % self.__class__.__name__)

    def update(self) -> Status:
        """
        Update the annotator state.

        Called every time the behavior is ticked.

        :return: Status of the behavior after update
        """
        return Status.SUCCESS

    @called_positionally
    def terminate(self, new_status: Status) -> None:
        """
        Handle annotator termination.

        Called whenever behavior switches to a non-RUNNING state.

        :param new_status: New status of the behavior (SUCCESS, FAILURE, or INVALID)
        """
        logger.debug(
            "%s.terminate()[%s->%s]"
            % (self.__class__.__name__, self.status, new_status)
        )

    def key_callback(self, *, key: int) -> None:
        """
        Handle keyboard input events.

        :param key: Key code of the pressed key
        """
        logger.debug("%s.keyCallback() got %i" % (self.__class__.__name__, key))

    def mouse_callback(
        self, *, event: int, x: int, y: int, flags: int, param: int
    ) -> None:
        """
        Handle mouse interaction events in the visualizer window.

        :param event: The event type (see cv2.EVENT_* constants)
        :param x: The x coordinate of the mouse click
        :param y: The y coordinate of the mouse click
        :param flags: Flags passed by OpenCV
        :param param: Parameters passed by OpenCV
        """
        logger.debug(
            "%s.mouseCallback() got %i at (%i,%i)"
            % (self.__class__.__name__, event, x, y)
        )

    def get_cas(self) -> CAS:
        """
        Get the CAS from the parent RoboKudo pipeline.

        :return: The Common Analysis Structure (CAS) instance or None if not found
        """
        return self.get_parent_pipeline().cas

    @property
    def world(self) -> World:
        """
        The world this annotator perceives into: the world of its pipeline.
        """
        return self.get_parent_pipeline().world

    def get_parent_pipeline(self) -> robokudo.pipeline.Pipeline | None:
        """
        Get the pipeline containing this annotator.

        :return: The parent pipeline instance or None if not found
        """
        return find_parent_of_type(self, robokudo.pipeline.Pipeline)

    def get_annotator_outputs(self) -> AnnotatorOutputs:
        """
        Get the outputs container for all annotators in the current pipeline.

        :return: Container for all annotator outputs in the pipeline
        :raises InvalidAnalysisData: If output container types are invalid
        """
        blackboard = Blackboard()
        annotator_output_pipeline_map_buffer = blackboard.get(
            "annotator_output_pipeline_map_buffer"
        )

        pipeline = self.get_parent_pipeline()
        annotator_outputs = annotator_output_pipeline_map_buffer.map[pipeline.name]

        return annotator_outputs

    def get_annotator_output_struct(
        self,
    ) -> AnnotatorOutputStruct:
        """
        Get the output structure for this specific annotator.

        Dynamically adds the annotator to the output structure if not already present.

        :return: Output structure for this annotator
        """
        annotator_outputs = self.get_annotator_outputs()
        # This check adds dynamically added annotators to the output struct that have
        # not been in the tree during the setup() of it.
        if self.name not in annotator_outputs.outputs:
            logger.debug(
                f"Annotator {self.name} was not in AnnotatorOutput structure. Adding it now."
            )
            self.add_self_to_annotator_output_struct()
        return self.get_annotator_outputs().outputs[self.name]

    def add_self_to_annotator_output_struct(self) -> None:
        """
        Add this annotator to the output structure.

        Called when the annotator is not yet present in the output structure.
        """
        blackboard = Blackboard()
        annotator_output_pipeline_map_buffer = blackboard.get(
            "annotator_output_pipeline_map_buffer"
        )
        annotator_output_pipeline_map_buffer.map[
            self.get_parent_pipeline().name
        ].init_annotator(annotator_name=self.name)

    @classmethod
    def get_class_name(cls) -> str:
        """
        :return: The name of this annotator's class, which annotations record as their
            source. Unlike :attr:`name`, it cannot be customized per instance.
        """
        return cls.__name__

    def get_data_from_analysis_scope(
        self, *, analysis_scope: list[str | type]
    ) -> dict[str | type, Any]:
        """
        Look up data to analyze based on a list of Types or String constants.

        Retrieves data from the CAS based on specified types or CASView constants.
        Can be used to analyze data at different levels (Scene, ObjectHypothesis, etc.)
        based on the current perception task context.

        Example::

            get_data_from_analysis_scope([CASViews.COLOR_IMAGE])
            =>
            {
                CASViews.COLOR_IMAGE : numpy.array([.. image data...])
            }

            get_data_from_analysis_scope([robokudo.types.scene.ObjectHypothesis])
            =>
            {
                robokudo.types.scene.ObjectHypothesis : [ObjectHypothesis1, ... ObjectHypothesisN]
            }

        :param analysis_scope: List of data types to target (CASView attributes or Annotation subclasses)
        :return: Dict mapping requested types to corresponding data
        :raises ValueError: If result would be empty
        """
        result: dict[str | type, Any] = {}

        for content in analysis_scope:
            # CASViews are string values
            if isinstance(content, str):
                if content not in CASViews:
                    logger.warning(
                        "You have passed a string that is not defining a valid CASView from robokudo.cas.CASViews"
                    )
                result[content] = self.get_cas().get(view_name=content)
            elif issubclass(content, Annotation):
                # We assume that typically only few annotations are requested here
                # Otherwise we should iterate over all annotations and filter once to save resources
                result[content] = self.get_cas().filter_annotations_by_type(
                    type_to_include=content
                )
            else:
                logger.error(f"Couldn't lookup data {content} - Unsupported type")

        if len(result) == 0:
            raise EmptyAnalysisScope(analysis_scope=analysis_scope)

        return result

    def init_time_recording(self) -> None:
        """
        Initialize the time recording dictionary for performance measurement.
        """
        if not hasattr(self, "_times"):
            setattr(self, "_times", defaultdict(list))

    def set_time_recording(self, *, value: float, func: str = "update") -> None:
        """
        Record timing information for a function.

        :param value: The timing value to record
        :param func: The function name to associate with the timing
        """
        timing_dict = self._times
        timing_dict[func] = value

    # %% Variable publishing

    def shall_publish_variables(self) -> bool:
        """
        Check if variables should be published based on descriptor settings.

        :return: True if variables should be published, False otherwise
        """
        return (
            hasattr(self.descriptor.parameters, "publish_variables")
            and self.descriptor.parameters.publish_variables
        )

    def setup_published_variables(self) -> None:
        """
        Setup the ROS Publisher and internal data structure if data shall be published.

        :return: None
        """
        if self.shall_publish_variables():
            # TODO Rewrite so that the pipeline name is also included and updated on-the-fly
            self.variable_publisher = self.create_publisher(
                f"~{self.name}/published_variables",
                JointState,
                queue_size=10,
            )
            self.published_variables: dict[str, float] = dict()

    def update_published_variable(self, *, name: str, value: float) -> None:
        """
        Store a value that shall be published whenever self.publish_variables() is
        called.

        :param name: Identifier of the variable
        :param value: The actual value (must be a float)
        """
        if self.setup_done_for_published_variables():
            self.published_variables[name] = value

    def setup_done_for_published_variables(self) -> bool:
        """
        Check if variable publishing setup is complete.

        :return: True if setup is complete, False otherwise
        """
        return hasattr(self, "published_variables") and isinstance(
            self.published_variables, dict
        )

    def publish_variables(self) -> None:
        """
        Publish all collected variable updates at once.

        Use this function as a decorator (i.e. @robokudo.utils.decorators.publish_variables) on your update or
        compute method to automatically publish variables whenever the method is returning.

        This method will only work if you've set self.publish_variables = True in the Descriptor of your Annotator
        """
        if self.shall_publish_variables():
            if not self.setup_done_for_published_variables():
                self.setup_published_variables()

            # Create a joint state message to have a common data structure for all values
            msg = JointState()
            timestamp_nanoseconds = (
                self.get_cas().require_camera_observation().timestamp_nanoseconds
            )
            msg.header.stamp = Time(nanoseconds=timestamp_nanoseconds).to_msg()

            # msg.header.stamp = rospy.Time(self.get_cas().timestamp) # This might be the current time!
            for key, value in self.published_variables.items():
                msg.name.append(key)
                msg.position.append(value)

            self.variable_publisher.publish(msg)


# This class is based on https://stackoverflow.com/a/32913813
class Worker(object):
    """
    Worker class for executing functions asynchronously.

    This class provides a way to run functions in a separate thread and optionally
    execute a callback when the function completes.
    """

    def __init__(self, function: Callable, arguments: tuple = ()) -> None:
        """
        Initialize the worker.

        :param function: The function to execute
        :param arguments: Arguments to pass to the function
        """
        self.future: Future = Future()
        self._function: Callable = function
        self._arguments: tuple = arguments
        self._callback: Callable | None = None

    def start(self, *, callback: Callable | None = None) -> threading.Thread:
        """
        Start executing the function in a separate thread.

        :param callback: Function to call when execution completes
        """
        self._callback = callback
        self.future.set_running_or_notify_cancel()
        thread = threading.Thread(target=self.run, args=())
        thread.start()
        return thread

    def run(self) -> None:
        """
        Execute the function and store its result in the future object.
        """
        try:
            self.future.set_result(self._function(*self._arguments))
        except BaseException as e:
            self.future.set_exception(e)

        if self._callback:
            self._callback(self.future.result())


# %% Threaded annotator
@dataclass(kw_only=True, eq=False)
class ThreadedAnnotator(BaseAnnotator[DescriptorType]):
    """
    Base class for annotators that perform long-running operations.

    This class extends BaseAnnotator to support operations that should not block the
    main thread. It provides functionality to run computations asynchronously and handle
    their results.
    """

    compute_worker: Worker | None = field(default=None, init=False, repr=False)
    """Computation scheduled for the current processing iteration."""

    compute_worker_started: bool = field(default=False, init=False, repr=False)
    """Whether the current computation has been started."""

    compute_worker_thread: ThreadPoolExecutor | None = field(
        default=None, init=False, repr=False
    )
    """
    The one thread every computation of this annotator runs in, as the GPU libraries
    prepare a network anew for each thread; ``None`` until it is first needed.
    """

    def setup(self, **kwargs: Any) -> bool:
        """
        Set the annotator up as :meth:`BaseAnnotator.setup` does, and warm it up.
        """
        is_set_up = super().setup(**kwargs)
        self.submit_to_compute_thread(function=self.warm_up).result()
        return is_set_up

    def warm_up(self) -> None:
        """
        Run once, in the thread of the computations, what only the first computation
        would otherwise take longer for.
        """

    def submit_to_compute_thread(self, *, function: Callable[[], Any]) -> Future:
        """
        :param function: What to run in the thread of the computations.
        :return: What the function returns, once it ran.
        """
        if self.compute_worker_thread is None:
            self.compute_worker_thread = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix=self.name
            )
        return self.compute_worker_thread.submit(function)

    def initialise(self) -> None:
        """
        Initialize the annotator state.

        Called when first tick is received and anytime status is not running.
        """
        logger.debug("%s.initialise()" % self.__class__.__name__)
        self.compute_worker = Worker(self.compute)

    def update(self) -> Status:
        """
        Update the annotator state.

        Manages the asynchronous computation and returns appropriate status:
        - RUNNING if computation is ongoing
        - SUCCESS/FAILURE based on computation result
        - INVALID if computation failed with an exception

        :return: Status of the behavior after update
        """
        logger.debug("%s.update()" % self.__class__.__name__)
        if self.compute_worker.future.running():
            return Status.RUNNING
        if not self.compute_worker_started:
            self.compute_worker = Worker(self.compute)
            self.compute_worker.future.set_running_or_notify_cancel()
            self.submit_to_compute_thread(function=self.compute_worker.run)
            self.compute_worker_started = True
            return Status.RUNNING

        self.compute_worker_started = False
        # exc = self.compute_worker.future.exception()
        result = self.compute_worker.future.result()

        if result is None:
            logger.error(
                "Your Annotator didn't return a Status. Please fix. Will return SUCCESS."
            )
            return Status.SUCCESS

        return result

    def compute(self) -> Status:
        """
        Perform the main computation of the annotator.

        This method should be overridden by subclasses to implement the actual
        computation logic.
        """
        logger.debug(
            "%s.compute(): Start doing the heavy stuff" % self.__class__.__name__
        )
        time.sleep(0.5)  # in seconds
        logger.debug(
            "%s.compute(): Stop doing the heavy stuff" % self.__class__.__name__
        )
        return Status.SUCCESS

    @called_positionally
    def terminate(self, new_status: Status) -> None:
        """
        Handle annotator termination.

        Called whenever behavior switches to !RUNNING state. new_status can be SUCCESS,
        FAILURE, or INVALID

        :param new_status: New status of the behavior (SUCCESS, FAILURE, or INVALID)
        """
        logger.debug(
            "%s.terminate()[%s->%s]"
            % (self.__class__.__name__, self.status, new_status)
        )
