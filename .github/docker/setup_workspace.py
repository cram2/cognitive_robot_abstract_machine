"""
Sets up the CI image's ROS 2 workspace: installs the system packages and clones and
builds the ROS packages the workspace's tests need.
"""

from __future__ import annotations

import subprocess
import os
import shutil
from dataclasses import dataclass, field


class bcolors:
    HEADER = "\033[95m"
    OKBLUE = "\033[94m"
    OKCYAN = "\033[96m"
    OKGREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"


@dataclass(kw_only=True)
class FileEdit:
    """
    A literal replacement applied to a file of a cloned repository.

    Lets a dependency that does not build as published be adjusted in place, without
    maintaining a fork of it.
    """

    path: str
    """
    The path of the file, relative to the repository root.
    """

    original: str
    """
    The text to replace, which must occur in the file.
    """

    replacement: str
    """
    The text to put in its place.
    """

    def apply_to(self, *, repository_path: str) -> None:
        """
        Rewrite the file, leaving it untouched if the replacement is already in place.

        :param repository_path: The path of the checked out repository.
        :raises RuntimeError: If neither the original nor the replacement is present, as
            that means the file changed and the edit no longer describes it.
        """
        file_path = os.path.join(repository_path, self.path)
        with open(file_path) as file:
            content = file.read()

        if self.original not in content:
            if self.replacement in content:
                return
            raise RuntimeError(
                f"Cannot patch {file_path}: it contains neither "
                f"{self.original!r} nor {self.replacement!r}."
            )

        with open(file_path, "w") as file:
            file.write(content.replace(self.original, self.replacement))


@dataclass(kw_only=True)
class Repository:
    """
    Data representation of a Git repository to be included in the workspace.
    """

    url: str
    branch: str
    name: str
    cleanup_dirs: list[str] = field(default_factory=list)
    edits: list[FileEdit] = field(default_factory=list)
    """
    Changes applied to the checkout after cloning it.
    """


class SystemDependencyManager:
    """
    Handles installation of system-level dependencies using apt.
    """

    def __init__(self):
        self.is_root = os.geteuid() == 0

    def install_packages(self, *, packages: list[str]) -> None:
        """
        Installs a list of packages via apt.
        """
        command = ["apt", "update"]
        if not self.is_root:
            command = ["sudo"] + command

        subprocess.run(command, check=True)

        command = ["apt", "install", "-y"] + packages
        if not self.is_root:
            command = ["sudo"] + command

        subprocess.run(command, check=True)


class GitManager:
    """
    Manages Git operations like cloning and pulling for repositories.
    """

    def __init__(self, workspace_src_path: str):
        self.workspace_src_path = workspace_src_path

    def setup_repository(self, *, repo: Repository) -> None:
        """
        Clones a repository if it doesn't exist, or pulls updates if it does.
        """
        repo_path = os.path.join(self.workspace_src_path, repo.name)

        if os.path.exists(repo_path):
            print(f"{bcolors.OKGREEN}Updating {repo.name}...{bcolors.ENDC}")
            # Restore the files this script patched, so the pull cannot conflict with
            # them. They are re-applied below.
            for edit in repo.edits:
                subprocess.run(
                    ["git", "-C", repo_path, "checkout", "--", edit.path], check=True
                )
            on_a_branch = (
                subprocess.run(
                    ["git", "-C", repo_path, "symbolic-ref", "--quiet", "HEAD"],
                    stdout=subprocess.DEVNULL,
                ).returncode
                == 0
            )
            # A checkout of a tag stays at the tag; only a branch has anything to pull.
            if on_a_branch:
                subprocess.run(["git", "-C", repo_path, "pull"], check=True)
        else:
            print(f"{bcolors.OKGREEN}Cloning {repo.name}...{bcolors.ENDC}")
            subprocess.run(
                [
                    "git",
                    "clone",
                    "-b",
                    repo.branch,
                    "--single-branch",
                    repo.url,
                    repo_path,
                ],
                check=True,
            )

        for sub_dir in repo.cleanup_dirs:
            full_sub_path = os.path.join(repo_path, sub_dir)
            if os.path.exists(full_sub_path):
                print(
                    f"{bcolors.WARNING}Removing unwanted subdirectory: {full_sub_path}{bcolors.ENDC}"
                )
                shutil.rmtree(full_sub_path)

        for edit in repo.edits:
            print(f"{bcolors.WARNING}Patching {repo.name}/{edit.path}{bcolors.ENDC}")
            edit.apply_to(repository_path=repo_path)


class WorkspaceManager:
    """
    Coordinates the overall workspace setup process.
    """

    def __init__(self, workspace_path: str):
        self.workspace_path = workspace_path
        self.src_path = os.path.join(workspace_path, "src")
        self.dep_manager = SystemDependencyManager()
        self.git_manager = GitManager(self.src_path)

    def initialize_directories(self):
        """
        Creates the workspace directories if they do not exist.
        """
        os.makedirs(self.src_path, exist_ok=True)
        # Mark the workspace as safe for Git to avoid "dubious ownership" errors
        # which can cause setuptools_scm to fail during build.
        print(f"{bcolors.OKGREEN}Configuring Git safe directory...{bcolors.ENDC}")
        subprocess.run(
            ["git", "config", "--global", "--add", "safe.directory", "*"], check=True
        )

    def build_workspace(self):
        """
        Builds the ROS 2 workspace using colcon.
        """
        print(f"{bcolors.OKGREEN}Building workspace...{bcolors.ENDC}")
        # Source ROS Jazzy environment
        ros_setup = "/opt/ros/jazzy/setup.bash"
        command = f"source {ros_setup} && cd {self.workspace_path} && colcon build --merge-install"
        subprocess.run(["bash", "-c", command], check=True)

    def update_bashrc(self):
        """
        Adds the workspace sourcing to .bashrc if not already present.
        """
        setup_line = f"source {self.workspace_path}/install/setup.bash"
        bashrc_path = os.path.expanduser("~/.bashrc")

        with open(bashrc_path, "r") as f:
            content = f.read()

        if setup_line not in content:
            print(f"{bcolors.OKGREEN}Adding workspace to .bashrc...{bcolors.ENDC}")
            with open(bashrc_path, "a") as f:
                f.write(f"\n{setup_line}\n")


def main():
    """
    Main execution flow for setting up the ROS workspace.
    """
    workspace_path = os.environ.get("OVERLAY_WS", os.path.expanduser("~/ros2_ws"))
    manager = WorkspaceManager(workspace_path)

    # 1. System Dependencies
    packages = [
        "python3.12-venv",
        "ros-jazzy-xacro",
        "ros-jazzy-navigation2",
        "ros-jazzy-py-trees-ros",
        "python3-vcstool",
        "git",
        "nodejs",
        "ros-dev-tools",
        "default-jre",
        "graphviz",
        "graphviz-dev",
        "ros-jazzy-rclpy-message-converter",
        "pip",
        "python3-colcon-common-extensions",
        "ros-jazzy-compressed-image-transport",
        "ros-jazzy-image-transport",
        "ros-jazzy-image-transport-plugins",
        "git-lfs",
        "ros-jazzy-ament-cmake-auto",
        "ros-jazzy-ament-lint-auto",
        "ros-jazzy-ament-cmake-ros",
        "ros-jazzy-launch-testing-ament-cmake",
        "ros-jazzy-rviz2",
        "ros-jazzy-control-msgs",
        "ros-jazzy-ur-robot-driver",
        "ros-jazzy-ur-client-library",
        # robokudo_foundation_pose_tensorrt; its CUDA extension is skipped without CUDA.
        "python3-dev",
        "libeigen3-dev",
        "libassimp-dev",
        "libopencv-dev",
    ]
    manager.dep_manager.install_packages(packages=packages)

    # 2. Setup Directories
    manager.initialize_directories()

    # 3. Repositories
    repos = [
        Repository(
            url="https://github.com/code-iai/iai_maps.git",
            branch="ros-jazzy",
            name="iai_maps",
        ),
        Repository(
            url="https://github.com/code-iai/iai_robots.git",
            branch="ros-jazzy",
            name="iai_robots",
        ),
        Repository(
            url="https://github.com/code-iai/iai_pr2.git",
            branch="ros-jazzy-main",
            name="iai_pr2",
        ),
        Repository(
            url="https://github.com/code-iai/hsr_description.git",
            branch="ros2-jazzy",
            name="hsr_description",
        ),
        Repository(
            url="https://github.com/code-iai/iai_tracy.git",
            branch="ros2-jazzy",
            name="iai_tracy",
            cleanup_dirs=["iai_tracy_bringup", "iai_tracy_ur"],
        ),
        Repository(
            url="https://github.com/code-iai/ros2_robotiq_gripper.git",
            branch="iai_dualarm",
            name="ros2_robotiq_gripper",
            cleanup_dirs=[
                "robotiq_controllers",
                "robotiq_drivers",
                "robotiq_hardware_tests",
                "robotiq_driver",
            ],
        ),
        Repository(
            url="https://github.com/UniversalRobots/Universal_Robots_ROS2_Description.git",
            branch="jazzy",
            name="Universal_Robots_ROS2_Description",
        ),
        Repository(
            url="https://github.com/code-iai/stretch_ros2.git",
            branch="joint_velocity_interface",
            name="stretch_ros2",
            cleanup_dirs=["stretch_funmap"],
        ),
        Repository(
            url="https://github.com/realsenseai/realsense-ros.git",
            branch="ros2-master",
            name="realsense-ros",
            cleanup_dirs=[
                "realsense2_camera",
                "realsense2_camera_msgs",
                "realsense2_rgbd_plugin",
                "realsense2_ros_mqtt_bridge",
            ],
        ),
        Repository(
            url="https://github.com/code-iai/iai_tiago_description.git",
            branch="ros2-main",
            name="iai_tiago_description",
        ),
        Repository(
            url="https://github.com/geriatronics/garmi_description.git",
            branch="main",
            name="garmi_description",
        ),
        # Pinned to a release tag, so the link names the Mobile FR3 Duo's annotation
        # is anchored on stay as they are.
        Repository(
            url="https://github.com/frankarobotics/franka_description.git",
            branch="2.9.0",
            name="franka_description",
        ),
        # The Walker S2 with its dexterous hands, as UBTECH publishes it. Its URDF lies
        # outside the repository's only ROS package, which is made to install it, and
        # refers to its meshes by relative paths, which are made package URIs.
        Repository(
            url="https://github.com/UBTECH-Robot/WalkerS2-Model.git",
            branch="master",
            name="WalkerS2-Model",
            cleanup_dirs=["Collected_WalkerS2", "walker_s2_with_gripper_urdf"],
            edits=[
                FileEdit(
                    path="walker_s2_v1_world_description/CMakeLists.txt",
                    original="install(DIRECTORY config DESTINATION share/${PROJECT_NAME})\n",
                    replacement=(
                        "install(DIRECTORY config DESTINATION share/${PROJECT_NAME})\n"
                        "install(DIRECTORY ../walker_s2_urdf_with_hand3"
                        " DESTINATION share/${PROJECT_NAME})\n"
                    ),
                ),
                FileEdit(
                    path="walker_s2_urdf_with_hand3/walker_s2.urdf",
                    original='filename="meshes/',
                    replacement=(
                        'filename="package://walker_s2_v1_world_description/'
                        "walker_s2_urdf_with_hand3/meshes/"
                    ),
                ),
                # The robot is placed by the drive of its annotation's mobile base, so
                # the floating joint the URDF hangs it from is taken out.
                FileEdit(
                    path="walker_s2_urdf_with_hand3/walker_s2.urdf",
                    original=(
                        '  <link name="world">\n'
                        "    <inertial>\n"
                        '      <origin xyz="0 0 0" rpy="0 0 0" />\n'
                        '      <mass value="0" />\n'
                        '      <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0" />\n'
                        "    </inertial>\n"
                        "  </link>\n"
                    ),
                    replacement="",
                ),
                FileEdit(
                    path="walker_s2_urdf_with_hand3/walker_s2.urdf",
                    original=(
                        '  <joint name="world_joint" type="floating">\n'
                        '    <parent link="world" />\n'
                        '    <child link="base_link" />\n'
                        '    <origin xyz="0 0 0" rpy="0 0 0" />\n'
                        "  </joint>\n"
                    ),
                    replacement="",
                ),
                # The URDF states no velocity limits (0 for every joint), and a limit
                # can only be tightened, so each joint is given a ceiling that the
                # annotation tightens.
                FileEdit(
                    path="walker_s2_urdf_with_hand3/walker_s2.urdf",
                    original='velocity="0"',
                    replacement='velocity="10.0"',
                ),
            ],
        ),
        Repository(
            url="https://github.com/pal-robotics/pmb2_robot.git",
            branch="humble-devel",
            name="pmb2_robot",
            cleanup_dirs=["pmb2_bringup", "pmb2_controller_configuration"],
        ),
        Repository(
            url="https://github.com/pal-robotics/pal_gripper.git",
            branch="humble-devel",
            name="pal_gripper",
            cleanup_dirs=[
                "pal_grippper_controller_configuration",
                "pal_gripper_gazeboo",
                "pal_gripper_simulation",
                "pal_parallel_gripper_wrapper",
            ],
        ),
        Repository(
            url="https://gitlab.informatik.uni-bremen.de/robokudo/robokudo_msgs.git",
            branch="ros2_jazzy",
            name="robokudo_msgs",
        ),
        Repository(
            url="https://github.com/pr2-config-iai/pr2_controllers.git",
            branch="ros-jazzy-main",
            name="pr2_controllers",
            # exclude everything except pr2_controllers_msgs, the gripper action of the PR2
            cleanup_dirs=[
                "ethercat_trigger_controllers",
                "joint_trajectory_action",
                "pr2_calibration_controllers",
                "pr2_controllers",
                "pr2_gripper_action",
                "pr2_head_action",
                "pr2_mechanism_controllers",
                "robot_mechanism_controllers",
                "single_joint_position_action",
            ],
        ),
        Repository(
            url="https://github.com/cram2/cram_ros2_packages.git",
            branch="main",
            name="cram_ros2_packages",
        ),
        Repository(
            url="https://github.com/code-iai/iai_weiss_wpg_300-120-gripper.git",
            branch="main",
            name="iai_weiss_wpg_300-120-gripper",
            cleanup_dirs=["griplink/griplink"],
        ),
        Repository(
            url="https://github.com/aws-robotics/aws-robomaker-small-warehouse-world.git",
            branch="ros2",
            name="aws_robomaker_small_warehouse_world",
            edits=[
                # The package installs data files only and never uses gazebo_ros, yet
                # requires it. Gazebo Classic is end-of-life and has no Jazzy release, so
                # demanding it would leave the package unbuildable.
                FileEdit(
                    path="CMakeLists.txt",
                    original="find_package(gazebo_ros REQUIRED)",
                    replacement="find_package(gazebo_ros)",
                ),
            ],
        ),
    ]

    for repo in repos:
        manager.git_manager.setup_repository(repo=repo)

    # 4. Build and Source
    manager.build_workspace()
    manager.update_bashrc()


if __name__ == "__main__":
    main()
