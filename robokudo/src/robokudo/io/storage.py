"""
MongoDB storage interface for RoboKudo.

This module provides the core interface between RoboKudo and MongoDB for storing
and retrieving sensor data and annotations. It supports:

* Codec-driven serialization of CAS views
* KRROOD-backed annotation serialization
* Configurable view persistence boundaries
* Thread-safe database operations

The module handles:

* RGB-D camera data
* Camera calibration and transform objects
* Custom RoboKudo types
"""

from __future__ import annotations

# %% Imports
import os
from enum import StrEnum

from pymongo import MongoClient
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from typing_extensions import TYPE_CHECKING, Any

from robokudo.cas import CAS
from robokudo.io.cas_annotation_codecs import (
    deserialize_annotations,
    serialize_annotations,
)
from robokudo.io.cas_view_codecs import CASViewCodecRegistry
from robokudo.io.exceptions import (
    CASViewCodecMissing,
    RecordedViewMissing,
    RecordedViewNameMismatch,
    ViewStorageFailed,
)

if TYPE_CHECKING:
    from pymongo.results import InsertOneResult
    from pymongo.synchronous.database import Database
    from semantic_digital_twin.world import World


class StorageDocumentField(StrEnum):
    """
    Identify fields shared by recorded CAS documents.
    """

    WORLD = "world"
    """
    Full semantic-world snapshot at the recorded frame.
    """

    VIEW_IDS = "view_ids"
    """
    References to persisted CAS view documents.
    """

    VIEWS = "views"
    """
    Decoded CAS views attached during playback.
    """


class Storage:
    """
    Main interface between RoboKudo and MongoDB.

    This class holds the main interface code between RoboKudo and the MongoDB database.
    It stores sensor data and CAS views by converting specialized types (NumPy arrays,
    ROS messages, etc.) into a BSON‑encodable dictionary format.
    """

    BLACKLISTED_TYPES: tuple[type, ...] = (type(lambda x: x),)
    VIEW_COLLECTION_NAME: str = "cas_views"
    cas_view_codecs = CASViewCodecRegistry()

    @staticmethod
    def is_blacklisted(*, obj: Any) -> bool:
        """
        Check if an object is of a blacklisted type.

        :param obj: Object to check
        :return: True if object type is blacklisted, False otherwise
        """
        return isinstance(obj, Storage.BLACKLISTED_TYPES)

    @staticmethod
    def instantiate_mongo_client() -> MongoClient:
        """
        Create a MongoDB client instance.

        Uses environment variables RK_MONGO_HOST and RK_MONGO_PORT if set, otherwise
        defaults to localhost:27017.

        :return: MongoDB client instance
        """
        # Fetch environment variables which might have been used to configure
        # another MongoDB Host and Port
        # This was originally introduced to support unit tests.
        mongo_host = os.getenv("RK_MONGO_HOST", "localhost")
        mongo_port = int(os.getenv("RK_MONGO_PORT", 27017))

        return MongoClient(host=mongo_host, port=mongo_port)

    class ListReader:
        """
        List-based MongoDB reader.

        This class reads all matching records into a list for iteration, providing
        better compatibility across pymongo versions and simpler cursor management.
        """

        def __init__(self, database_name: str) -> None:
            """
            Initialize the list reader.

            :param database_name: Name of the MongoDB database
            """
            client = Storage.instantiate_mongo_client()

            self.db_reader = client[database_name]
            """
            MongoDB database instance.
            """
            self.index: int | None = None
            """
            Current position in data list.
            """
            self.data: list[dict[Any, Any]] = []
            """
            List of loaded documents.
            """
            self.reset_cursor()

        def reset_cursor(self) -> None:
            """
            Reset the reader state.

            Clears and reloads all documents from the database.
            """
            self.data.clear()
            for data in self.db_reader.cas.find():
                self.data.append(data)
            self.index = 0 if self.data else None

        def cursor_has_frames(self) -> bool:
            """
            Check if more frames are available.

            :return: True if more frames exist, False otherwise
            """
            return self.index is not None and self.index < len(self.data)

        def get_next_frame(self) -> dict[Any, Any] | None:
            """
            Get the next frame from the data list.

            :return: Next frame data or None if no more frames
            """
            if not self.cursor_has_frames():
                return None
            data = self.data[self.index]
            self.index += 1
            return data

    def __init__(self, database_name: str) -> None:
        """
        Initialize the storage interface.

        :param database_name: Name of the MongoDB database
        """
        self.database_name = database_name
        """
        Name of the MongoDB database.
        """
        self.client: MongoClient = Storage.instantiate_mongo_client()
        """
        MongoDB client connection.
        """
        self.database: Database = self.client[database_name]
        """
        MongoDB database instance.
        """

    def drop_database(self) -> None:
        """
        Drop the entire database.
        """
        self.client.drop_database(self.database_name)

    @staticmethod
    def encode_view_document(*, view_name: str, view_value: Any) -> dict[str, Any]:
        """
        Encode one CAS view value into a serializable view document.

        :param view_name: Name identifying the view in the stored document.
        :param view_value: View contents to serialize.
        :return: Encoded view document.
        :raises CASViewCodecMissing: If no codec accepts the view contents.
        """
        document = Storage.cas_view_codecs.encode_view(
            view_name=view_name,
            value=view_value,
            strict=True,
        )
        if document is None:
            raise CASViewCodecMissing(view_name=view_name, value_type=type(view_value))
        return document

    @staticmethod
    def decode_view_document(
        *, view_document: dict[str, Any], world: World
    ) -> tuple[str, Any]:
        """
        Decode one serialized view document into a CAS view value.

        :param view_document: The serialized view document.
        :param world: The world whose entities the view refers to.
        """
        return Storage.cas_view_codecs.decode_view(
            document=view_document,
            **WorldEntityWithIDKwargsTracker.from_world(world=world).create_kwargs(),
        )

    def store_views_in_mongo(self, *, cas_dict: dict[str, Any]) -> None:
        """
        Store CAS views in MongoDB.

        Persist CAS views in a dedicated view collection and store references to those
        view records in ``cas_dict["view_ids"]``.

        :param cas_dict: CAS as a dictionary to persist
        """
        for view_name, view_value in cas_dict["views"].items():
            view_document = Storage.encode_view_document(
                view_name=view_name,
                view_value=view_value,
            )
            result = self.database[Storage.VIEW_COLLECTION_NAME].insert_one(
                view_document
            )
            if not result.acknowledged:
                raise ViewStorageFailed(view_name=view_name)

            cas_dict["view_ids"][view_name] = result.inserted_id

    def load_views_from_mongo_in_cas(
        self,
        *,
        cas_document: dict[str, Any],
        world: World,
        excluded_view_names: set[str] | None = None,
        included_view_names: set[str] | None = None,
    ) -> None:
        """
        Load views from MongoDB into a CAS document.

        Retrieve and decode each persisted view referenced in
        ``view_ids``.

        :param cas_document: CAS document to update with loaded views
        :param world: The world whose entities the views refer to
        :param excluded_view_names: View names to leave undecoded for
            caller-specific handling.
        :param included_view_names: View names to decode when a reader
            selects inputs.
        """
        excluded_view_names = excluded_view_names or set()
        for expected_view_name, view_id in cas_document[
            StorageDocumentField.VIEW_IDS
        ].items():
            if expected_view_name in excluded_view_names:
                continue
            if (
                included_view_names is not None
                and expected_view_name not in included_view_names
            ):
                continue
            view_document = self.load_view_document(
                cas_document=cas_document, view_name=expected_view_name
            )
            decoded_view_name, decoded_view_value = Storage.decode_view_document(
                view_document=view_document, world=world
            )
            if decoded_view_name != expected_view_name:
                raise RecordedViewNameMismatch(
                    expected_name=expected_view_name, recorded_name=decoded_view_name
                )
            cas_document[StorageDocumentField.VIEWS][decoded_view_name] = (
                decoded_view_value
            )

    def load_view_document(
        self, *, cas_document: dict[str, Any], view_name: str
    ) -> dict[str, Any]:
        """
        Fetch one CAS view document referenced by a recorded frame.

        :param cas_document: Recorded frame containing references to stored views.
        :param view_name: Name of the view to retrieve.
        :return: Stored document referenced by the frame for the requested view.
        :raises RecordedViewMissing: If the referenced view document does not exist.
        """
        view_id = cas_document[StorageDocumentField.VIEW_IDS][view_name]
        document = self.database[Storage.VIEW_COLLECTION_NAME].find_one(
            {"_id": view_id}
        )
        if document is None:
            raise RecordedViewMissing(view_name=view_name, view_id=view_id)
        return document

    @staticmethod
    def load_annotations_from_mongo_in_cas(
        *, cas_document: dict[str, Any], cas: CAS, world: World
    ) -> None:
        """
        Load annotations from MongoDB into a CAS.

        Restore the annotations from the database and insert them into
        the CAS. If no (pickled) annotations are available, cas will be
        untouched.

        :param cas_document: A dict representing a frame of a CAS in the
            database
        :param cas: The 'robokudo.cas.CAS' instance where the
            annotations shall be inserted to
        :param world: The world whose entities the annotations refer to
        """
        if cas_document["annotations"]:
            cas.annotations = deserialize_annotations(
                cas_document["annotations"],
                **WorldEntityWithIDKwargsTracker.from_world(
                    world=world
                ).create_kwargs(),
            )

    @staticmethod
    def generate_dict_from_real_cas(*, cas: CAS) -> dict[str, Any]:
        """
        Convert a CAS instance to a MongoDB-compatible dictionary.

        Generate a dictionary representation from CAS that is ready for storage. All
        views are validated through the active view codec registry.

        :param cas: Input CAS that should be used to create a dict-representation of it.
        :return: A dict with references to parts of the input CAS.
        """
        serialized_annotations = serialize_annotations(cas.annotations)
        for view_name, view_value in cas.views.items():
            Storage.encode_view_document(view_name=view_name, view_value=view_value)

        result = {
            "timestamp": cas.timestamp,
            "timestamp_readable": cas.timestamp_readable,
            "annotations": serialized_annotations,
            "annotations_format": "krrood_v1",
            "views": dict(cas.views),
        }

        return result

    def store_cas_dict(self, *, cas_dict: dict[str, Any]) -> InsertOneResult:
        """
        Store a CAS dictionary in MongoDB.

        Stores the views and creates a CAS document in MongoDB that references them.

        :param cas_dict: Dictionary representation of a CAS
        :return: MongoDB ObjectId of the stored CAS document
        """
        return self.database.cas.insert_one(cas_dict)
