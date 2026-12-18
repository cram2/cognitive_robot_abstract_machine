"""
Onboarding a coraplex demo: run the demo file unchanged with the cramera visualization,
record everything it publishes and save the recording as a named scene bundle.

Nothing of the demo is patched: while it runs, every plan executor it creates for its
world is shown through a visualization this onboarding creates, which records the run.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field

from typing_extensions import List, Optional

from cramera.locations import DataLocations
from cramera_bridge.coraplex_backend import CoraplexBackendRegistration
from cramera_bridge.database.native_plans import NativePlans
from cramera_bridge.demo_script import DemoScript
from cramera_bridge.exceptions import DemoStartedNoWorld
from cramera_bridge.live.plan import PerformedPlan
from cramera_bridge.live.recording_storage import RecordingStorage
from cramera_bridge.visualization import LiveVisualization
from cramera_protocol.bundle.index import SceneName
from cramera_protocol.live_messages import (
    RecordingSaveRequest,
    SavedScene,
    SceneDestination,
)
from semantic_digital_twin.world import World

ONBOARDING_PORT = 0
"""
The port the onboarded run is published on: any free one, so onboarding never collides
with a live publisher on the default port.
"""

# %% onboarding


@dataclass
class DemoOnboarding:
    """
    Runs one demo file and saves what its visualization recorded as a scene bundle.
    """

    demo: DemoScript
    """
    The demo file and its arguments.
    """

    name: str
    """
    The bundle name the recording is saved under.
    """

    locations: DataLocations
    """
    Where cramera keeps its scenes.
    """

    destination: SceneDestination = SceneDestination.LOCAL
    """
    The scenes directory the bundle is saved into.
    """

    task: Optional[str] = None
    """
    What the demo does, as the scene picker labels it.
    """

    detect_events: bool = False
    """
    Whether segmind's detectors watch the run and the bundle lists what they saw.
    """

    adds_a_run: bool = False
    """
    Whether the run joins the runs of a bundle that already holds the name in the
    destination, replacing its files, instead of the name being refused.
    """

    visualizations: List[LiveVisualization] = field(default_factory=list, init=False)
    """
    The visualizations the demo started.
    """

    performed_plans: List[PerformedPlan] = field(default_factory=list, init=False)
    """
    The plans performed in the visualization stopped last, whose recording is the one
    saved; kept as it stops.
    """

    def visualization(self, world: World) -> LiveVisualization:
        """
        Create the visualization of the demo's world, recording into this onboarding's
        locations, with segmind's detectors watching its world when events are detected;
        it keeps the plans it published as it stops.

        :param world: The world the demo visualizes.
        :return: The visualization, not yet started.
        """
        visualization = LiveVisualization(
            world=world,
            port=ONBOARDING_PORT,
            locations=self.locations,
            read_ros_markers=False,
            read_robokudo_images=False,
            detect_events=self.detect_events,
        )
        self.visualizations.append(visualization)
        return visualization

    def keep_performed_plans(self, visualization: LiveVisualization) -> None:
        """
        :param visualization: A started visualization of the demo, which is about to
            stop.
        """
        self.performed_plans = visualization.publisher.plan.performed_plans()

    def run(self) -> SavedScene:
        """
        Run the demo and save the recording its last stopped visualization wrote.

        :return: The saved bundle.
        :raises InvalidSceneName: When the name is no bundle name.
        :raises SharedScenesUnavailable: For an unconfigured shared directory.
        :raises SceneNameTaken: When a scenes directory already holds the name, other
            than the destination for a run that :attr:`adds_a_run`; checked before the
            demo runs.
        :raises DemoStartedNoWorld: When the demo started no visualization.
        """
        storage = RecordingStorage(self.locations)
        name = SceneName(self.name).text
        storage.require_name_free(name, self.destination, self.adds_a_run)
        with ExitStack() as running:
            running.callback(self.stop_watching)
            registration = CoraplexBackendRegistration(factory=self.visualization)
            with registration:
                try:
                    self.demo.run()
                finally:
                    if registration.live is not None:
                        self.keep_performed_plans(registration.live)
        if not self.visualizations:
            raise DemoStartedNoWorld(self.demo.path)
        run = storage.save(
            RecordingSaveRequest(
                name=name,
                destination=self.destination,
                task=self.task,
                adds_a_run=self.adds_a_run,
            )
        )
        NativePlans(run).store(self.performed_plans)
        return SavedScene(scene=run.scene)

    def stop_watching(self) -> None:
        """
        Stop the demo's visualizations, which writes their recordings with what their
        detectors saw, keeping the plans performed in the last one; stopping what
        already stopped changes nothing.
        """
        for visualization in self.visualizations:
            if visualization.publisher is not None:
                self.keep_performed_plans(visualization)
            visualization.stop()
