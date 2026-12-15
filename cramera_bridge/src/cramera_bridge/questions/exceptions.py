"""Errors the question engine raises.

Errors a request can cause derive from :class:`QuestionError`, which
tells the status the request is answered with.
"""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus

from typing_extensions import List

# %% base


@dataclass
class QuestionError(Exception):
    """A question that cannot be asked or answered."""

    def __post_init__(self) -> None:
        super().__init__(self.message())

    def message(self) -> str:
        """
        :return: The sentence a person reads when this error is raised.
        """
        return type(self).__name__

    def status(self) -> HTTPStatus:
        """
        :return: The HTTP status a request that raised this error is answered with.
        """
        return HTTPStatus.BAD_REQUEST


# %% bundles


@dataclass
class UnknownBundle(QuestionError):
    """A bundle name no scenes store holds."""

    name: str
    """
    The bundle name that was requested.
    """

    def status(self) -> HTTPStatus:
        return HTTPStatus.NOT_FOUND

    def message(self) -> str:
        return f"No scenes store holds a bundle named {self.name!r}."


@dataclass
class BundleFileMissing(QuestionError):
    """A file a bundle is asked for that it does not hold."""

    bundle: str
    """
    The bundle that was asked.
    """

    relative: str
    """The file's path relative to the bundle directory."""

    def status(self) -> HTTPStatus:
        return HTTPStatus.NOT_FOUND

    def message(self) -> str:
        return f"The bundle {self.bundle!r} holds no file {self.relative!r}."


@dataclass
class BundleFileOutsideBundle(QuestionError):
    """A path asked of a bundle that leads out of the bundle's directory."""

    bundle: str
    """
    The bundle that was asked.
    """

    relative: str
    """The path that was requested."""

    def message(self) -> str:
        return f"The path {self.relative!r} leads out of the bundle {self.bundle!r}."


# %% queries


@dataclass
class EmptyQuery(QuestionError):
    """A query whose source holds no statement."""

    def message(self) -> str:
        return "The query is empty."


@dataclass
class UnknownScope(QuestionError):
    """A body of knowledge that is not on offer."""

    scope: str
    """
    The scope that was asked.
    """

    offered: List[str]
    """The scopes on offer."""

    def status(self) -> HTTPStatus:
        return HTTPStatus.NOT_FOUND

    def message(self) -> str:
        return f"No knowledge of the scope {self.scope!r} is offered; ask one of {self.offered}."


@dataclass
class UnknownVocabularyName(QuestionError):
    """A name whose members were asked for although no type of that name is in
    reach."""

    name: str
    """
    The name that was asked for.
    """

    def status(self) -> HTTPStatus:
        return HTTPStatus.NOT_FOUND

    def message(self) -> str:
        return f"No type named {self.name!r} is in reach of a query."


# %% graph views


@dataclass
class UnknownGraphView(QuestionError):
    """A graph view no builder knows."""

    view: str
    """
    The view that was asked for.
    """

    def status(self) -> HTTPStatus:
        return HTTPStatus.NOT_FOUND

    def message(self) -> str:
        return f"There is no graph view named {self.view!r}."


# %% graphs


@dataclass
class DuplicateGraphNode(QuestionError):
    """A graph view that would hold two nodes of the same identity."""

    identifier: str
    """
    The identity both nodes carry.
    """

    def status(self) -> HTTPStatus:
        return HTTPStatus.INTERNAL_SERVER_ERROR

    def message(self) -> str:
        return f"The graph already holds a node {self.identifier!r}."


@dataclass
class MalformedQuestionDocument(QuestionError):
    """A request document that lacks what the engine needs or holds a value it
    does not know."""

    document: str
    """
    Which document it is.
    """

    missing: str
    """The field that is missing or holds an unknown value."""

    def message(self) -> str:
        return f"The {self.document} document has no valid {self.missing!r}."
