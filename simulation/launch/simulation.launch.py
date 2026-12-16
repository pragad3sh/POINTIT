"""Launch the standalone PointIt Sim Gazebo simulation."""

import atexit
import os
from pathlib import Path
import sys

from ament_index_python.packages import (
    get_package_prefix,
    get_package_share_directory,
)
from launch import LaunchDescription
from launch.actions import (
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
)
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

from pointit.config import load_config
from pointit.ros.world_overlay import create_state_world_overlay


def _remove_world_overlay(context, world_overlay):
    del context
    world_overlay.unlink(missing_ok=True)
    return []


def generate_launch_description():
    gazebo_python = (
        Path(get_package_prefix("gazebo_ros")) / "local" / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "dist-packages"
    )
    if not (gazebo_python / "scripts" / "__init__.py").is_file():
        raise FileNotFoundError(
            f"Gazebo ROS Python helpers were not found in {gazebo_python}")
    sys.path.insert(0, str(gazebo_python))
    from scripts import GazeboRosPaths

    original_get_paths = GazeboRosPaths.get_paths
    gazebo_lib = str(Path(get_package_prefix("gazebo_ros")) / "lib")

    def pointit_gazebo_paths():
        model_path, plugin_path, media_path = original_get_paths()
        plugin_paths = [path for path in plugin_path.split(os.pathsep) if path]
        if gazebo_lib not in plugin_paths:
            plugin_paths.append(gazebo_lib)
        return model_path, os.pathsep.join(plugin_paths), media_path

    GazeboRosPaths.get_paths = staticmethod(pointit_gazebo_paths)
    pointit_share = get_package_share_directory("pointit")
    gazebo_share = get_package_share_directory("gazebo_ros")
    gazebo_lib = str(Path(get_package_prefix("gazebo_ros")) / "lib")
    plugin_paths = [path for path in (
        os.environ.get("GAZEBO_PLUGIN_PATH", ""), gazebo_lib) if path]
    os.environ["GAZEBO_PLUGIN_PATH"] = os.pathsep.join(plugin_paths)
    config_path = Path(pointit_share) / "config" / "simulation.yaml"
    config = load_config(config_path)
    gazebo_package = get_package_share_directory(config["world"]["package"])
    map_package = get_package_share_directory(config["map"]["package"])
    world_path = Path(gazebo_package) / config["world"]["path"]
    state_world_path = create_state_world_overlay(
        str(world_path), config["gazebo"]["state_update_rate_hz"],
        config["gazebo"]["state_namespace"],
        config["gazebo"]["set_entity_state_remap"])
    atexit.register(lambda: state_world_path.unlink(missing_ok=True))
    map_path = Path(map_package) / config["map"]["path"]
    config_file = str(config_path)
    server_launch = Path(gazebo_share) / "launch" / "gzserver.launch.py"
    client_launch = Path(gazebo_share) / "launch" / "gzclient.launch.py"
    gazebo_server = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(server_launch)),
        launch_arguments={
            "world": str(state_world_path),
            "verbose": "false",
        }.items(),
    )
    gazebo_client = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(client_launch)))

    actions = [
        RegisterEventHandler(OnShutdown(on_shutdown=[
            OpaqueFunction(
                function=lambda context: _remove_world_overlay(
                    context, state_world_path))
        ])),
        SetEnvironmentVariable("TURTLEBOT3_MODEL", "waffle"),
        gazebo_server,
        gazebo_client,
    ]
    mover_mode = config["mover"]["mode"].lower()
    if mover_mode == "nav2":
        tb3_share = get_package_share_directory("turtlebot3_gazebo")
        nav2_share = get_package_share_directory("nav2_bringup")
        navigation_share = get_package_share_directory("turtlebot3_navigation2")
        state_publisher = Path(tb3_share) / "launch" / "robot_state_publisher.launch.py"
        nav2_launch = Path(nav2_share) / "launch" / "bringup_launch.py"
        actions.extend([
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(state_publisher)),
                launch_arguments={"use_sim_time": "true"}.items(),
            ),
            Node(
                package="robot_localization",
                executable="ekf_node",
                name="ekf_filter_node",
                output="screen",
                parameters=[
                    str(Path(pointit_share) / "config" / "ekf.yaml"),
                    {"use_sim_time": True},
                ],
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(nav2_launch)),
                launch_arguments={
                    "map": str(map_path),
                    "params_file": str(
                        Path(navigation_share) / "param" / "waffle.yaml"),
                    "use_sim_time": "true",
                    "autostart": "true",
                    "use_rviz": "false",
                }.items(),
            ),
        ])
    elif mover_mode != "simple":
        raise ValueError(f"Unsupported PointIt Sim mover.mode: {mover_mode!r}")

    node_parameters = [{"config_file": config_file, "use_sim_time": True}]
    actions.extend([
        Node(
            package="pointit",
            executable="vector_manager",
            name="pointit_vector_manager",
            output="screen",
            parameters=node_parameters,
        ),
        Node(
            package="pointit",
            executable="mover",
            name="pointit_mover",
            output="screen",
            parameters=node_parameters,
        ),
        Node(
            package="pointit",
            executable="control_panel",
            name="pointit_control_panel",
            output="screen",
            parameters=node_parameters,
        ),
    ])
    return LaunchDescription(actions)
