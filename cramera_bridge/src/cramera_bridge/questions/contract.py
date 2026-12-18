"""What the question engine asks and answers: the contract of
:mod:`cramera_bridge.questions`.

The engine owns it. Whoever puts the engine behind a user interface,
such as a viewer's plugin, adapts to these documents and never the other
way round.
"""

from __future__ import annotations

from dataclasses import MISSING, dataclass, field, fields
from enum import Enum, StrEnum

from typing_extensions import Any, Mapping, Self

from cramera_bridge.questions.exceptions import MalformedQuestionDocument

# %% writing documents


def json_field(
    *, key: str | None = None, default: Any = MISSING, default_factory: Any = MISSING
) -> Any:
    """
    :param key: The JSON key the field is written under; by default the field's name.
    :param default: The value of the field when it is left out.
    :param default_factory: Builds the value of the field when it is left out.
    :return: The dataclass field of a :class:`ContractDocument`.
    """
    return field(
        default=default,
        default_factory=default_factory,
        metadata={"json_key": key},
    )


@dataclass(kw_only=True)
class ContractDocument:
    """A value of the contract that is written as a JSON object."""

    def to_json(self) -> dict[str, Any]:
        """
        :return: The JSON object of this document; fields holding None are left out.
        """
        written = {}
        for declared in fields(self):
            value = getattr(self, declared.name)
            if value is None:
                continue
            key = declared.metadata.get("json_key") or declared.name
            written[key] = self.write_value(value=value)
        return written

    @classmethod
    def write_value(cls, *, value: Any) -> Any:
        """
        :param value: A field's value.
        :return: Its JSON form.
        """
        if isinstance(value, ContractDocument):
            return value.to_json()
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, Mapping):
            return {key: cls.write_value(value=item) for key, item in value.items()}
        if isinstance(value, list):
            return [cls.write_value(value=item) for item in value]
        return value


# %% enumerations


class QueryScope(StrEnum):
    """The body of knowledge a query ranges over."""

    CURRENT_STATE = "current_state"
    """What a world holds at one moment."""

    DETECTED_EVENTS = "detected_events"
    """The events detected while a scene ran."""

    EPISODIC_MEMORY = "episodic_memory"
    """Everything recorded about a scene's run."""


class AnswerKind(StrEnum):
    """What the rows of an answer stand for."""

    ROWS = "rows"
    """Plain values."""

    ENTITIES = "entities"
    """Entities of the scene."""


class AnswerColumn(StrEnum):
    """The columns every row of an answer may carry besides the query's own."""

    ENTITY = "__entity__"
    """The entity the row stands for."""

    TYPE = "__type__"
    """The type of that entity."""

    VALUE = "value"
    """The value of a row of plain values."""


class VocabularyKind(StrEnum):
    """What a name a query may use refers to."""

    VARIABLE = "variable"
    ENTITY_TYPE = "entity_type"
    CLASS = "class"
    FACTORY = "factory"
    VALUE = "value"
    FIELD = "field"
    PROPERTY = "property"
    METHOD = "method"


class GraphViewName(StrEnum):
    """The views of a scene's knowledge graph."""

    KNOWLEDGE = "knowledge"
    PLAN = "plan"
    STATECHART = "chart"
    KINEMATICS = "kinematics"


class GraphLayout(StrEnum):
    """How the nodes of a graph view are arranged."""

    FREE = "free"
    HIERARCHY = "hier"
    HIERARCHY_LEFT_RIGHT = "hier-lr"


class GraphEdgeKind(StrEnum):
    """What an edge of a graph view says."""

    PROPERTY = "property"
    TYPE = "type"


# %% requests


@dataclass(kw_only=True)
class QueryRequest(ContractDocument):
    """A query to evaluate."""

    code: str
    """The query in the entity query language."""

    scope: QueryScope = QueryScope.CURRENT_STATE
    """The body of knowledge it ranges over."""

    scene: str | None = None
    """The scene it is about."""

    @classmethod
    def from_json(cls, *, data: Mapping[str, Any]) -> Self:
        """
        :param data: The decoded JSON object of a request.
        :return: The request it describes.
        :raises MalformedQuestionDocument: When the object has no code or an unknown scope.
        """
        if "code" not in data:
            raise MalformedQuestionDocument(document="query", missing="code")
        scope = data.get("scope", QueryScope.CURRENT_STATE.value)
        if scope not in {member.value for member in QueryScope}:
            raise MalformedQuestionDocument(document="query", missing="scope")
        return cls(code=data["code"], scope=QueryScope(scope), scene=data.get("scene"))


@dataclass(kw_only=True)
class QuestionRequest(ContractDocument):
    """A question asked in plain language."""

    text: str
    """The question."""

    scene: str | None = None
    """The scene it is about."""

    @classmethod
    def from_json(cls, *, data: Mapping[str, Any]) -> Self:
        """
        :param data: The decoded JSON object of a request.
        :return: The request it describes.
        :raises MalformedQuestionDocument: When the object has no text.
        """
        if "text" not in data:
            raise MalformedQuestionDocument(document="question", missing="text")
        return cls(text=data["text"], scene=data.get("scene"))


# %% answers to a query


@dataclass(kw_only=True)
class Verbalization(ContractDocument):
    """A query read back as English."""

    text: str
    """The plain text."""

    html: str
    """The same text with its words coloured by what they mean."""


@dataclass(kw_only=True)
class ReplayWindow(ContractDocument):
    """The stretch of a recording worth replaying for one answered moment."""

    first_frame: int
    """The first frame of the stretch."""

    last_frame: int
    """The last frame of the stretch."""


@dataclass(kw_only=True)
class QueryTranslation(ContractDocument):
    """A query translated into another query language."""

    language: str
    """The language's name."""

    statement: str
    """The query in that language."""


@dataclass(kw_only=True)
class QueryAnswer(ContractDocument):
    """The answer to a query, or why there is none."""

    ok: bool = True
    """Whether the query could be answered."""

    error: str | None = None
    """Why it could not."""

    kind: AnswerKind = AnswerKind.ROWS
    """What the rows stand for."""

    rows: list[dict[str, Any]] = json_field(default_factory=list)
    """The rows, as far as they are shown."""

    count: int = 0
    """How many rows the query has in all."""

    more: bool = False
    """Whether rows are left out."""

    highlight: list[str] = json_field(default_factory=list)
    """The keys of what the answer lights up in a viewer."""

    replay: list[ReplayWindow | None] = json_field(default_factory=list)
    """For each row the stretch of the recording to replay, or none."""

    verbalization: Verbalization | None = None
    """The query read back as English."""

    translation: QueryTranslation | None = None
    """The query in another language, where one is offered."""

# %% ready-made questions


@dataclass(kw_only=True)
class PresetDescription(ContractDocument):
    """One ready-made question."""

    text: str
    """The label of its button."""

    code: str
    """The query answering it."""

    requires_live: bool = False
    """Whether only a live world can answer it."""

    scope: QueryScope = QueryScope.CURRENT_STATE
    """The body of knowledge it ranges over."""

    verbalization: Verbalization | None = None
    """The query read back as English."""

@dataclass(kw_only=True)
class ScopeDescription(ContractDocument):
    """One body of knowledge a query may range over."""

    name: QueryScope
    """The scope."""

    label: str
    """What it is called for people."""

    variables: list[str] = json_field(default_factory=list)
    """The variables a query of this scope may use."""

@dataclass(kw_only=True)
class PresetCatalog(ContractDocument):
    """The ready-made questions of one scene."""
    ok: bool = True
    """Whether the catalog could be built."""
    error: str | None = None
    """Why it could not."""
    title: str = ""
    """What the catalog is called."""
    presets: list[PresetDescription] = json_field(default_factory=list)
    """The ready-made questions."""
    scopes: list[ScopeDescription] = json_field(default_factory=list)
    """The scopes the scene offers."""
@dataclass(kw_only=True)
class QuestionMatch(ContractDocument):
    """The ready-made question a plain-language question asks, or the reply
    that none does."""
    matched: bool
    """Whether a ready-made question matches."""
    similarity: float
    """How closely it matches."""
    ok: bool = True
    """Whether the question could be read."""
    reply: str | None = None
    """What to answer when none matches."""
    preset: PresetDescription | None = None
    """The question it matches."""
# %% vocabulary


@dataclass(kw_only=True)
class VocabularyEntry(ContractDocument):
    """A name a query may use."""

    name: str
    """The name."""

    kind: VocabularyKind
    """What it refers to."""

    detail: str = ""
    """A short description."""

    module: str = ""
    """The module it comes from."""

    type_name: str = json_field(key="type", default="")
    """Its type."""

    further_modules: int = 0
    """How many more modules offer the same name."""
@dataclass(kw_only=True)
class Vocabulary(ContractDocument):
    """The names a query of one scope may use."""

    entries: list[VocabularyEntry] = json_field(default_factory=list)
    """The names."""

    ok: bool = True
    """Whether the vocabulary could be built."""

    error: str | None = None
    """Why it could not."""
@dataclass(kw_only=True)
class Members(ContractDocument):
    """The members that may follow the dot of a name."""

    name: str = ""
    """The name the members belong to."""

    members: list[VocabularyEntry] = json_field(default_factory=list)
    """The members."""

    ok: bool = True
    """Whether the members could be found."""

    error: str | None = None
    """Why they could not."""
# %% graph views

@dataclass(kw_only=True)
class GraphNode(ContractDocument):
    """A node of a graph view."""

    identifier: str = json_field(key="id")
    """The node's identifier within its view."""

    label: str
    """What the node shows."""

    group: str
    """The legend group it belongs to."""

    title: str = ""
    """Its tooltip."""

    status: str | None = None
    """Its state, where it has one."""

    kind: str | None = None
    """What kind of node it is, where that matters."""

    parent: str | None = None
    """The node it sits in, where nodes nest."""
@dataclass(kw_only=True)
class GraphEdge(ContractDocument):
    """An edge of a graph view."""

    source: str = json_field(key="from")
    """The identifier of the node it starts at."""

    destination: str = json_field(key="to")
    """The identifier of the node it ends at."""

    kind: GraphEdgeKind
    """What it says."""

    label: str = ""
    """What it shows."""

@dataclass(kw_only=True)
class GraphDetail(ContractDocument):
    """What is shown about a selected node."""

    label: str
    """The node's name."""
    group: str
    """The legend group it belongs to."""
    lines: list[str] = json_field(default_factory=list)
    """The lines of detail."""

@dataclass(kw_only=True)
class LegendEntry(ContractDocument):
    """One group of a graph view's legend."""

    group: str
    """The group."""
    label: str
    """What it is called."""
@dataclass(kw_only=True)
class GraphView(ContractDocument):
    """One view of a scene's knowledge graph."""

    view: GraphViewName = json_field(key="key")
    """Which view this is."""

    ok: bool = True
    """Whether the view could be built."""

    error: str | None = None
    """Why it could not."""

    nodes: list[GraphNode] = json_field(default_factory=list)
    """Its nodes."""

    edges: list[GraphEdge] = json_field(default_factory=list)
    """Its edges."""

    details: dict[str, GraphDetail] = json_field(default_factory=dict)
    """What is shown about each node, by its identifier."""

    legend: list[LegendEntry] = json_field(default_factory=list)
    """The legend."""

    layout: GraphLayout = GraphLayout.FREE
    """How the nodes are arranged."""

    empty: str | None = None
    """Why the view shows nothing, where it does not."""

    recorded: dict[str, Any] | None = None
    """The scene's recorded statecharts as the recording holds them, where the
    view shows them."""

# %% recorded answers


class RecordedAnswersFormat(StrEnum):
    """The versions of the file that keeps a scene's recorded answers."""

    CURRENT = "1.0"
    """The version the engine writes."""
@dataclass(kw_only=True)
class RecordedAnswer(ContractDocument):
    """The answer to one ready-made question of a recorded scene."""

    code: str
    """The query that was answered."""

    scope: QueryScope
    """The body of knowledge it ranged over."""

    answer: QueryAnswer
    """Its answer."""
@dataclass(kw_only=True)
class RecordedAnswers(ContractDocument):
    """A scene's ready-made questions with their answers and its graph views,
    as the scene's bundle keeps them."""

    format_version: RecordedAnswersFormat = json_field(
        key="formatVersion", default=RecordedAnswersFormat.CURRENT
    )
    """The version of the file's format."""

    scene: str
    """The scene's name."""

    recorded_at: str = json_field(key="recordedAt")
    """When the answers were recorded, to the second, in UTC."""

    presets: PresetCatalog
    """The scene's ready-made questions."""

    answers: list[RecordedAnswer] = json_field(default_factory=list)
    """The answers to those that need no live world."""

    graphs: list[GraphView] = json_field(default_factory=list)
    """The scene's graph views."""

    def answer_to(self, *, code: str, scope: QueryScope) -> QueryAnswer | None:
        """
        :param code: A query.
        :param scope: The body of knowledge it asks.
        :return: The recorded answer, or None when the query was not recorded.
        """
        return next(
            (
                recorded.answer
                for recorded in self.answers
                if recorded.code == code and recorded.scope == scope
            ),
            None,
        )

    def graph(self, *, view: GraphViewName) -> GraphView | None:
        """
        :param view: A view's name.
        :return: The recorded view, or None when it was not recorded.
        """
        return next((graph for graph in self.graphs if graph.view == view), None)
