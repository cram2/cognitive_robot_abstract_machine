"""
The collision checks a recording went through, in the bundle's ``collision_checks.json``
form.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from typing_extensions import Dict, List, Optional, Sequence, Tuple

from cramera_bridge.live.recording import FrameRange
from cramera_protocol.bundle.collision_checks import (
    NO_COLLISION_CHECKS,
    CollisionCheck,
    CollisionPair,
    CollisionPairIdentity,
    RecordedCollisionChecks,
)
from cramera_protocol.live_messages import CollisionChecks

# %% collection


@dataclass
class RecordedCollisionCheckSets:
    """
    Collects each checked pair once, each result once, and which result every frame
    showed.
    """

    pairs: List[CollisionPair] = field(default_factory=list)
    """
    The pairs, each once.
    """

    sets: List[List[CollisionCheck]] = field(default_factory=list)
    """
    The results, each once, their pairs positions in :attr:`pairs`.
    """

    frames: List[int] = field(default_factory=list)
    """
    The result each frame showed.
    """

    pair_positions: Dict[CollisionPairIdentity, int] = field(default_factory=dict)
    """
    The position of each pair by its identity.
    """

    version_positions: Dict[int, int] = field(default_factory=dict)
    """
    The position of each result by its version.
    """

    content_positions: Dict[Tuple, int] = field(default_factory=dict)
    """
    The position of each result by its checks, so that a result equal to an earlier one,
    as a world at rest gives every check, is kept once.
    """

    @classmethod
    def of_frames(
        cls, results: Sequence[Optional[CollisionChecks]]
    ) -> RecordedCollisionCheckSets:
        """
        :param results: The newest result at every frame, or None for frames before
            collisions were first checked.
        :return: The collected results.
        """
        recorded = cls()
        for result in results:
            recorded.add(result)
        return recorded

    def add(self, result: Optional[CollisionChecks]) -> None:
        """
        :param result: The newest result at the next frame.
        """
        if result is None:
            self.frames.append(NO_COLLISION_CHECKS)
            return
        if result.version not in self.version_positions:
            self.version_positions[result.version] = self.set_position(
                [
                    replace(check, pair=self.pair_position(result.pairs[check.pair]))
                    for check in result.checks
                ]
            )
        self.frames.append(self.version_positions[result.version])

    def set_position(self, checks: List[CollisionCheck]) -> int:
        """
        :param checks: The checks of a result, their pairs positions in :attr:`pairs`.
        :return: The position of the result, added unless an equal one was.
        """
        content = tuple(
            (
                check.pair,
                check.distance,
                tuple(check.points),
                check.proximity,
            )
            for check in checks
        )
        if content not in self.content_positions:
            self.content_positions[content] = len(self.sets)
            self.sets.append(checks)
        return self.content_positions[content]

    def pair_position(self, pair: CollisionPair) -> int:
        """
        :param pair: A checked pair.
        :return: Its position, added on first sight.
        """
        identity = pair.identity()
        if identity not in self.pair_positions:
            self.pair_positions[identity] = len(self.pairs)
            self.pairs.append(pair)
        return self.pair_positions[identity]

    def is_empty(self) -> bool:
        """
        :return: Whether no frame showed a result.
        """
        return not self.sets

    def document(self) -> RecordedCollisionChecks:
        """
        :return: The collected results as ``collision_checks.json`` holds them.
        """
        return RecordedCollisionChecks(
            pairs=list(self.pairs), sets=list(self.sets), frames=list(self.frames)
        )


# %% trimming


@dataclass(frozen=True)
class CollisionCheckClipping:
    """
    Trims recorded collision checks to a stretch of the recording, keeping only the
    results and pairs its frames show.
    """

    frame_range: FrameRange
    """
    The frames kept.
    """

    def clip(self, recorded: RecordedCollisionChecks) -> RecordedCollisionChecks:
        """
        :param recorded: The collision checks of the whole recording.
        :return: Those of the kept frames.
        """
        kept = recorded.frames[self.frame_range.first : self.frame_range.last + 1]
        return RecordedCollisionCheckSets.of_frames(
            [
                (
                    None
                    if position == NO_COLLISION_CHECKS
                    else CollisionChecks(
                        version=position,
                        pairs=recorded.pairs,
                        checks=recorded.sets[position],
                    )
                )
                for position in kept
            ]
        ).document()
