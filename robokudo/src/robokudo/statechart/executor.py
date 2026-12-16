"""
The executor that ticks a RoboKudo perception statechart.
"""

from __future__ import annotations

# %% Imports

from contextlib import ExitStack
from dataclasses import dataclass
from sys import maxsize

from cramph.exceptions import DuplicateContextExtensionError
from cramph.executor import StatechartExecutor
from typing_extensions import TYPE_CHECKING

from robokudo.statechart.perception_context import PerceptionContext

if TYPE_CHECKING:
    from cramph.context import ContextExtension
    from cramph.statechart import Statechart

    from robokudo.io.camera_interface import CameraInterface

# %% Perception executor


@dataclass(kw_only=True)
class PerceptionExecutor(StatechartExecutor):
    """
    Ticks a perception statechart whose pipelines read :attr:`cameras` until the
    statechart ends.
    """

    cameras: dict[str, CameraInterface]
    """
    The interface of every camera the pipelines can read, under the camera's name.
    """

    def default_context_extensions(self) -> list[ContextExtension]:
        """
        Differs from
        :meth:`~cramph.executor.StatechartExecutor.default_context_extensions` in
        returning a :class:`.PerceptionContext` holding :attr:`cameras`.

        :raises DuplicateContextExtensionError: If :attr:`context` already holds a
            :class:`.PerceptionContext`, whose cameras would replace :attr:`cameras`.
        """
        if self.context.get_extension(extension_type=PerceptionContext) is not None:
            raise DuplicateContextExtensionError(extension_type=PerceptionContext)
        return [PerceptionContext(camera_interfaces=self.cameras)]

    def compile(self, *, statechart: Statechart) -> None:
        """
        Differs from :meth:`~cramph.executor.StatechartExecutor.compile` in telling the
        ticking extensions that the tick it runs happened, as after any other tick.
        """
        super().compile(statechart=statechart)
        with ExitStack() as failed_compilation:
            failed_compilation.callback(self.finish_run)
            for extension in self.ticking_extensions:
                extension.after_tick(executor=self)
            failed_compilation.pop_all()

    def execute(self) -> None:
        """
        Differs from :meth:`~cramph.executor.StatechartExecutor.execute` in ticking
        without a tick limit.
        """
        if self.statechart.is_ended():
            self.finish_run()
            return
        self.tick_until_end(timeout=maxsize)
