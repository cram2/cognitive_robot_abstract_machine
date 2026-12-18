"""
Stepping through the queries a robot task asks: each query of the task's own is
published as a query step, and the run is held at it until the viewer's **Next** moves
it on.

A query is the task's own when it is asked on the run's thread by code outside the CRAM
workspace, such as a demo finding its robot, or when it grounds a part the task's plan
leaves open. The queries CRAM's packages ask for their own purposes, such as a robot
part finding its robot or the world reasoner's rules, are answered without a step.
"""

from __future__ import annotations

import copy
import importlib.util
import inspect
import linecache
import os
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import FrameType

from typing_extensions import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from coraplex.robot_plans.actions.base import Action
from cramera_bridge.live.publisher import LivePublisher
from cramera_bridge.live.query_steps import HeldQueries
from cramera_bridge.questions.verbalization import QueryVerbalizer
from cramera_protocol.query_steps import (
    CallSite,
    HeldStep,
    QueryStep,
    QuerySteps,
    SourceExcerpt,
    StepMoment,
    StepPhase,
)
from cramera_protocol.resolutions import BackendDescription, KnowledgeSource
from cramph.composites import StatementNode
from cramph.executor import Executor, StatechartExecutor, TickingExecutorExtension
from cramph.node import StatechartNode
from cramph.state_history import StateHistoryItem
from cramph.statechart import Statechart
from krrood.entity_query_language.backends import (
    EntityQueryLanguageBackend,
    QueryBackend,
)
from krrood.entity_query_language.core.base_expressions import HasExpression
from krrood.entity_query_language.evaluable import Evaluable
from krrood.entity_query_language.ground_term import TermReader
from krrood.entity_query_language.verbalization.vocabulary.english import Directive
from semantic_digital_twin.semantic_annotations.mixins import (
    HasRootKinematicStructureEntity,
)
from semantic_digital_twin.world_description.world_entity import WorldEntity

EXCERPT_CONTEXT = 4
"""
How many lines around the asking line a step's code shows.
"""

HIGHLIGHTED_ANSWERS = 12
"""
How many answers of one query the scene lights up.
"""

ANSWER_LENGTH = 120
"""
The longest an answer is written, in characters.
"""

# %% where a query is asked


class CramPackage(StrEnum):
    """
    The packages of the CRAM workspace, whose own queries are no steps of a task.
    """

    CORAPLEX = "coraplex"
    """
    Plans, actions and motions.
    """

    SEMANTIC_DIGITAL_TWIN = "semantic_digital_twin"
    """
    Worlds, bodies and their annotations.
    """

    GISKARDPY = "giskardpy"
    """
    Motion control.
    """

    CRAMPH = "cramph"
    """
    Statecharts, which plans and motions run as.
    """

    KRROOD = "krrood"
    """
    The entity query language.
    """

    KRROOD_SPATIAL_MATH = "krrood_spatial_math"
    """
    Points, vectors, rotations and transformations.
    """

    SEGMIND = "segmind"
    """
    Event detection.
    """

    ROBOKUDO = "robokudo"
    """
    Perception.
    """

    PHYSICS_SIMULATORS = "physics_simulators"
    """
    Physics simulation.
    """

    PROBABILISTIC_MODEL = "probabilistic_model"
    """
    Probabilistic models.
    """

    RANDOM_EVENTS = "random_events"
    """
    Random events.
    """


def package_directories(packages: Iterable[str]) -> Tuple[str, ...]:
    """
    :param packages: Names of top-level packages.
    :return: The directories of those that are installed, each ending in a separator,
        so a file's path starts with one exactly when the file belongs to its package.
    """
    specifications = [importlib.util.find_spec(package) for package in packages]
    return tuple(
        str(Path(location)) + os.sep
        for specification in specifications
        if specification is not None
        for location in specification.submodule_search_locations or ()
    )


STEPPING_FILE = __file__
"""
This module, whose frames answer a query rather than ask one.
"""

ANSWERING_FILES = package_directories([CramPackage.KRROOD]) + (
    contextmanager.__code__.co_filename,
)
"""
The files whose frames evaluate a query rather than ask it: krrood's own and contextlib.
"""

CRAM_FILES = package_directories(CramPackage)
"""
The files of the CRAM workspace, whose queries are no steps of a task.
"""


def first_frame_outside(
    frame: Optional[FrameType], files: Tuple[str, ...]
) -> Optional[FrameType]:
    """
    :param frame: A frame of a thread's stack.
    :param files: The files whose frames are passed over.
    :return: The frame or the innermost of its callers whose file is none of
        ``files``, or None where every frame's is.
    """
    while frame is not None and frame.f_code.co_filename.startswith(files):
        frame = frame.f_back
    return frame


# %% stepping


@dataclass
class SteppedBackend(QueryBackend):
    """
    Answers with another backend while the stepper publishes and holds each query asked
    on the run's thread.
    """

    inner: QueryBackend = field(kw_only=True)
    """
    The backend answering the queries.
    """

    stepper: QueryStepper = field(kw_only=True)
    """
    Publishes the queries and holds the run at them.
    """

    resolves: bool = field(kw_only=True, default=False)
    """
    Whether it answers the parts a plan leaves open, each a query of the task's own.
    """

    @property
    def reads_state(self) -> bool:
        """
        Whether the backend it answers with reads a given state.
        """
        return self.inner.reads_state

    def state_fields_to_generate(self, *, expression: HasExpression) -> None:
        self.inner.state_fields_to_generate(expression=expression)

    def evaluate(self, *, expression: Evaluable) -> Iterable[Any]:
        if threading.current_thread() is not self.stepper.thread:
            return self.inner.evaluate(expression=expression)
        return self.stepper.answer(expression, self.inner, self.resolves)

    def __deepcopy__(self, memo: Dict[int, Any]) -> QueryBackend:
        """
        A plan tries a candidate in a copy of its world, whose context answers with a
        copy of this backend; those trials are coraplex's own queries, so the copy
        answers without stepping.

        :param memo: The objects copied so far, by their identity.
        :return: A copy of the backend this one answers with.
        """
        return copy.deepcopy(self.inner, memo)


@dataclass
class QueryStepper:
    """
    Publishes each query a task asks of its own on one thread as a query step and holds
    the thread at it, while :meth:`watching`.
    """

    publisher: LivePublisher
    """
    The live publisher the steps are published through.
    """

    task: str
    """
    What the task does, said of the queries asked while no action is under way.
    """

    control: HeldQueries = field(default_factory=HeldQueries)
    """
    Holds the run at its queries.
    """

    phase: StepPhase = StepPhase.SETUP
    """
    What the run is doing.
    """

    statecharts: List[Statechart] = field(default_factory=list)
    """
    The statecharts of the plans whose progress the stepper follows.
    """

    running: List[StatechartNode] = field(default_factory=list)
    """
    The plan's nodes under way, in the order they started.
    """

    steps: List[QueryStep] = field(default_factory=list)
    """
    Every query asked so far.
    """

    asking: List[int] = field(default_factory=list)
    """
    The numbers of the queries being answered, outermost first.
    """

    verbalizer: QueryVerbalizer = field(default_factory=QueryVerbalizer)
    """
    Reads the queries back as English.
    """

    thread: Optional[threading.Thread] = None
    """
    The thread whose queries are stepped, while watching.
    """

    @contextmanager
    def watching(self) -> Iterator[None]:
        """
        Step each query of the task's own asked on this thread until the block ends,
        whichever backend answers it.
        """
        original = Evaluable.evaluate
        stepper = self

        def evaluate(
            expression: Evaluable,
            *,
            backend: Optional[QueryBackend] = None,
            state: Optional[TermReader] = None,
        ):
            if isinstance(backend, SteppedBackend) or not stepper.owns(
                sys._getframe(1)
            ):
                return original(expression, backend=backend, state=state)
            return original(
                expression,
                backend=SteppedBackend(
                    inner=backend or EntityQueryLanguageBackend(), stepper=stepper
                ),
                state=state,
            )

        self.thread = threading.current_thread()
        Evaluable.evaluate = evaluate
        self.publish()
        try:
            yield
        finally:
            Evaluable.evaluate = original
            self.thread = None
            self.control.release()
            self.publish()

    def owns(self, caller: Optional[FrameType]) -> bool:
        """
        :param caller: The frame that evaluates a query.
        :return: Whether the query is the task's own: asked on the watched thread by
            code outside the CRAM workspace, and not evaluated by krrood within
            answering another query.
        """
        if threading.current_thread() is not self.thread:
            return False
        frame = first_frame_outside(caller, ANSWERING_FILES)
        return frame is not None and not frame.f_code.co_filename.startswith(
            CRAM_FILES + (STEPPING_FILE,)
        )

    def resolving(self, inner: QueryBackend) -> QueryBackend:
        """
        :param inner: The backend a context answers its plans' open parts with.
        :return: The backend stepping through them.
        """
        return SteppedBackend(inner=inner, stepper=self, resolves=True)

    def progress(self) -> ActionProgress:
        """
        :return: The executor extension that follows the nodes under way of the plan
            the executor it is added to runs.
        """
        return ActionProgress(stepper=self)

    # %% answering

    def answer(
        self, expression: Evaluable, inner: QueryBackend, resolves: bool = False
    ) -> Iterator[Any]:
        """
        Publish the query, hold at it, answer it with the inner backend, publishing each
        answer as it is given, and hold at its answers once the answering ends: once
        every answer is given, or once the asker wants no further one, as a plan does
        when one of its candidates worked out.

        :param expression: The query.
        :param inner: The backend answering it.
        :param resolves: Whether it grounds a part a plan leaves open.
        :return: The answers, as the inner backend gives them.
        """
        step = self.ask(expression, inner, resolves)
        self.hold(step)
        started = time.perf_counter()
        answers = iter(inner.evaluate(expression=expression))
        about = []
        ended = False
        try:
            while True:
                self.asking.append(step.number)
                try:
                    answer = next(answers)
                except StopIteration:
                    break
                finally:
                    self.asking.pop()
                step.answers.append(self.word(answer))
                about.append(answer)
                self.show(step, about, started)
                self.publish()
                ended = True
                yield answer
                ended = False
            ended = True
        finally:
            step.moment = StepMoment.ANSWERED
            self.show(step, about, started)
            if ended and threading.current_thread() is self.thread:
                self.hold(step)
            else:
                self.publish()

    def ask(
        self, expression: Evaluable, inner: QueryBackend, resolves: bool
    ) -> QueryStep:
        """
        :param expression: The query.
        :param inner: The backend answering it.
        :param resolves: Whether it grounds a part a plan leaves open.
        :return: Its new step, asked and not yet answered.
        """
        frame = first_frame_outside(
            sys._getframe(1), ANSWERING_FILES + (STEPPING_FILE,)
        )
        information = (
            None
            if frame is None
            else inspect.getframeinfo(frame, context=0)._replace(
                function=frame.f_code.co_qualname
            )
        )
        step = QueryStep(
            number=len(self.steps),
            asker=self.asking[-1] if self.asking else None,
            depth=len(self.asking),
            phase=StepPhase.RESOLUTION if resolves else self.phase,
            during=self.during(expression if resolves else None),
            moment=StepMoment.ASKED,
            question=self.verbalizer.verbalize(expression, inner),
            code=None if information is None else self.excerpt(information),
            caller=None if information is None else self.call_site(information),
            backend=BackendDescription(
                name=type(inner).__name__, source=KnowledgeSource.WORKING_MEMORY
            ),
            generates=inner.opening_directive is Directive.GENERATE,
        )
        self.steps.append(step)
        return step

    def show(self, step: QueryStep, about: List[Any], started: float) -> None:
        """
        Let a step show its answers so far: how long they took and what they light up.

        :param step: The step being answered.
        :param about: Its answers so far.
        :param started: When its answering started, by :func:`time.perf_counter`.
        """
        step.milliseconds = (time.perf_counter() - started) * 1000
        shown = about[:HIGHLIGHTED_ANSWERS]
        step.highlight = self.publisher.scene_highlight(shown, framed=shown)

    def hold(self, step: QueryStep) -> None:
        """
        Publish the steps and, while stepping, wait until the viewer moves on.

        :param step: The step the run reached.
        """
        self.control.hold(
            HeldStep(number=step.number, moment=step.moment), step.depth, self.publish
        )
        self.publish()

    def publish(self) -> None:
        """
        Publish every step so far and where the run is held.
        """
        control = self.control
        self.publisher.query_steps.publish(
            QuerySteps(
                stepping=control.stepping,
                holds_nested=control.holds_nested,
                held=control.held,
                steps=copy.deepcopy(self.steps),
            ),
            control,
        )

    # %% describing

    def during(self, open_part: Optional[Evaluable] = None) -> str:
        """
        An action is found among the ancestors of a node, since the nodes started last
        are the motions an action is made of.

        :param open_part: The part a plan leaves open, while it is grounded.
        :return: The action under way: the innermost action enclosing the open part's
            node, else the one enclosing the plan node under way that started last; the
            task while no action is under way.
        """
        lines = [node.path for node in self.open_part_nodes(open_part)] + [
            [node, *node.path] for node in reversed(self.running)
        ]
        actions = [node for line in lines for node in line if isinstance(node, Action)]
        return type(actions[0]).__name__ if actions else self.task

    def open_part_nodes(self, open_part: Optional[Evaluable]) -> List[StatechartNode]:
        """
        :param open_part: A part a plan leaves open, or None.
        :return: The statement nodes of the followed plans standing for it.
        """
        return [
            node
            for statechart in self.statecharts
            for node in statechart.get_nodes_by_type(node_type=StatementNode)
            if node.statement is open_part
        ]

    @staticmethod
    def word(answer: Any) -> str:
        """
        :param answer: One answer.
        :return: It in words: a world entity's name, with its root's where the name
            only repeats its kind; anything else as it prints.
        """
        text = str(answer)
        if isinstance(answer, WorldEntity):
            text = str(answer.name)
            if text == type(answer).__name__ and isinstance(
                answer, HasRootKinematicStructureEntity
            ):
                text = f"{text} · {answer.root.name}"
        return text if len(text) <= ANSWER_LENGTH else text[: ANSWER_LENGTH - 1] + "…"

    @staticmethod
    def excerpt(frame: inspect.FrameInfo) -> Optional[SourceExcerpt]:
        """
        :param frame: The frame asking a query.
        :return: The lines around the asking line, or None where they cannot be read.
        """
        first = max(1, frame.lineno - EXCERPT_CONTEXT)
        lines = [
            linecache.getline(frame.filename, number).rstrip("\n")
            for number in range(first, frame.lineno + EXCERPT_CONTEXT + 1)
        ]
        if not any(lines):
            return None
        return SourceExcerpt(
            file=frame.filename,
            function=frame.function,
            first_line=first,
            lines=lines,
            focus_first_line=frame.lineno,
            focus_last_line=frame.lineno,
        )

    @staticmethod
    def call_site(frame: inspect.FrameInfo) -> CallSite:
        """
        :param frame: The frame asking a query.
        :return: Where it asks.
        """
        module = inspect.getmodulename(frame.filename) or frame.filename
        return CallSite(function=frame.function, module=module, line=frame.lineno)


@dataclass
class ActionProgress(TickingExecutorExtension):
    """
    Tells the stepper which nodes of the plan an executor runs are under way, so its
    steps name the action they are asked during.
    """

    stepper: QueryStepper = field(kw_only=True)
    """
    The stepper whose steps name the action.
    """

    followed: Optional[StateHistoryItem] = field(default=None, init=False)
    """
    The newest state of the statechart whose changes were followed.
    """

    def after_compile(self, *, executor: Executor) -> None:
        """
        Follow the plan the executor compiled, from the nodes its first tick started.
        """
        if executor.statechart not in self.stepper.statecharts:
            self.stepper.statecharts.append(executor.statechart)
        self.follow(executor)

    def after_recompile(self, *, executor: StatechartExecutor) -> None:
        """
        Follows nothing new: the statechart keeps the nodes it held.
        """

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        self.follow(executor)

    def follow(self, executor: Executor) -> None:
        """
        Note the nodes that started and ended since the state followed last.

        :param executor: The executor running the plan.
        """
        history = executor.statechart.state_history
        moment = history.latest_item
        if moment is None or moment is self.followed:
            return
        self.followed = moment
        ended = history.nodes_ended_in_latest_item()
        self.stepper.running = [
            node for node in self.stepper.running if node not in ended
        ] + [
            node for node in history.nodes_started_in_latest_item() if node not in ended
        ]
