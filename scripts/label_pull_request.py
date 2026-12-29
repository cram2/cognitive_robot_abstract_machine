"""
Give a pull request the labels of the frameworks its change matters most to, as
``.github/framework_labels.toml`` declares them, and take away the framework labels it
no longer earns.

Labels that name no framework stay as they are.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from cognitive_robot_abstract_machine.pull_request_labels import (
    FrameworkLabels,
    PullRequest,
)
from cognitive_robot_abstract_machine.repository_files import RepositoryFile


def main() -> None:
    """
    Replace the framework labels of the pull request the arguments name.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository", required=True, help="The repository, as owner/name."
    )
    parser.add_argument(
        "--pull-request", required=True, type=int, help="The pull request's number."
    )
    arguments = parser.parse_args()

    repository_root = Path(
        subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    framework_labels = FrameworkLabels.from_toml(
        text=(repository_root / RepositoryFile.FRAMEWORK_LABELS).read_text()
    )
    pull_request = PullRequest(
        repository=arguments.repository, number=arguments.pull_request
    )
    label_change = framework_labels.label_change(
        current_labels=pull_request.label_names(),
        changed_files=pull_request.changed_files(),
    )
    print(
        f"Adding {sorted(label_change.added_labels)}, "
        f"removing {sorted(label_change.removed_labels)}"
    )
    pull_request.apply(label_change=label_change)


if __name__ == "__main__":
    main()
