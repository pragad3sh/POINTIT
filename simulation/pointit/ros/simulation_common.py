"""Shared configuration loading for PointIt Sim ROS nodes."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory

from pointit.config import load_config
from pointit.core.simulation import CameraModel, VectorRules


def load_sim_config(config_path=""):
    if not config_path:
        config_path = str(
            Path(get_package_share_directory("pointit")) / "config" / "simulation.yaml")
    return load_config(config_path)


def camera_from_config(config):
    settings = config["camera"]
    return CameraModel(
        width=int(settings["width"]),
        height=int(settings["height"]),
        horizontal_fov_deg=float(settings["horizontal_fov_deg"]),
        camera_height_m=float(settings["camera_height_m"]),
        camera_x_m=float(settings["camera_x_m"]),
        camera_y_m=float(settings["camera_y_m"]),
        pitch_down_deg=float(settings["pitch_down_deg"]),
        image_margin_fraction=float(settings["image_margin_fraction"]),
    )


def vector_rules_from_config(config):
    settings = config["vector"]
    return VectorRules(
        min_range_m=float(settings["min_range_m"]),
        max_range_m=float(settings["max_range_m"]),
        min_clearance_m=float(config["map"]["clearance_m"]),
        min_origin_height_m=float(settings["min_origin_height_m"]),
        max_origin_height_m=float(settings["max_origin_height_m"]),
        min_down_angle_deg=float(settings["min_down_angle_deg"]),
        max_down_angle_deg=float(settings["max_down_angle_deg"]),
        arrow_length_m=float(settings["arrow_length_m"]),
        min_origin_camera_depth_m=float(settings["min_origin_camera_depth_m"]),
        max_origin_camera_depth_m=float(settings["max_origin_camera_depth_m"]),
        max_ray_length_m=float(settings["max_ray_length_m"]),
        max_attempts=int(settings["max_attempts"]),
    )
