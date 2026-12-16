"""Create a temporary stock-world overlay with Gazebo's ROS state plugin."""

import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def add_state_plugin(world_xml: str, update_rate_hz: float,
                     namespace: str = "/gazebo",
                     set_entity_state_remap: str = "/pointit_gazebo_state/set_entity_state") -> str:
    if update_rate_hz <= 0:
        raise ValueError("Gazebo state update rate must be positive")
    root = ET.fromstring(world_xml)
    world = root.find("world")
    if world is None:
        raise ValueError("Stock Gazebo world has no <world> element")
    if any(plugin.get("name") == "pointit_gazebo_state"
           for plugin in world.findall("plugin")):
        raise ValueError("PointIt Gazebo state plugin already exists in this world")
    plugin = ET.SubElement(
        world, "plugin",
        {"name": "pointit_gazebo_state", "filename": "libgazebo_ros_state.so"})
    ros = ET.SubElement(plugin, "ros")
    ET.SubElement(ros, "namespace").text = namespace
    ET.SubElement(ros, "remapping").text = (
        f"set_entity_state:={set_entity_state_remap}")
    ET.SubElement(plugin, "update_rate").text = f"{update_rate_hz:.6g}"
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def create_state_world_overlay(stock_world_path: str, update_rate_hz: float,
                               namespace: str = "/gazebo",
                               set_entity_state_remap: str =
                               "/pointit_gazebo_state/set_entity_state") -> Path:
    stock_path = Path(stock_world_path)
    overlay_xml = add_state_plugin(
        stock_path.read_text(encoding="utf-8"), update_rate_hz,
        namespace, set_entity_state_remap)
    descriptor, filename = tempfile.mkstemp(
        prefix="pointit_sim_world_", suffix=".world")
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(overlay_xml)
    return Path(filename)
