"""
The URI of a database of stored runs, as it may be shown: without the password it may
hold.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit, urlunsplit

HIDDEN_PASSWORD = "***"
"""
What a shown URI holds in place of a password, as SQLAlchemy renders a URL whose
password it hides.
"""

# %% URIs


@dataclass(frozen=True)
class DatabaseUri:
    """
    The URI of a database, such as ``postgresql://user:password@host/runs`` or
    ``sqlite:////work/runs.sqlite``, or a plain path; it is read without ever being
    refused, since a source may take any URI.
    """

    text: str
    """
    The URI as it was given.
    """

    def shown(self) -> str:
        """
        :return: The URI with its password, if it holds one, replaced by
            :data:`HIDDEN_PASSWORD`.
        """
        parts = urlsplit(self.text)
        if parts.password is None:
            return self.text
        user_information, _, address = parts.netloc.rpartition("@")
        user = user_information.partition(":")[0]
        return urlunsplit(parts._replace(netloc=f"{user}:{HIDDEN_PASSWORD}@{address}"))

    def hidden_in(self, text: str) -> str:
        """
        :param text: A text that may name the URI or its password, such as the message
            of an error a source raised while reading the database.
        :return: The text with the URI as :meth:`shown` shows it and its password, as
            written in the URI or decoded, replaced by :data:`HIDDEN_PASSWORD`.
        """
        hidden = text.replace(self.text, self.shown())
        password = urlsplit(self.text).password
        if password:
            for written in sorted({password, unquote(password)}, key=len, reverse=True):
                hidden = hidden.replace(written, HIDDEN_PASSWORD)
        return hidden

    def database_name(self) -> str:
        """
        :return: The name of the database without its directory, suffix, query or the
            address of its server, such as ``runs`` for both examples above; empty for
            a URI that names no database.
        """
        return PurePosixPath(urlsplit(self.text).path).stem
