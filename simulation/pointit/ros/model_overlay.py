"""Generate a TurtleBot3 Waffle SDF overlay without modifying installed models."""

import math
import re


ODOM_TF_ENABLED = "<publish_odom_tf>true</publish_odom_tf>"
ODOM_TF_DISABLED = "<publish_odom_tf>false</publish_odom_tf>"


def overlay_waffle_model(sdf_xml: str, camera_config=None) -> str:
    if sdf_xml.count(ODOM_TF_ENABLED) != 1:
        raise ValueError("Expected exactly one stock Waffle odometry TF setting")
    sdf_xml = sdf_xml.replace(ODOM_TF_ENABLED, ODOM_TF_DISABLED, 1)
    if camera_config is None:
        return sdf_xml

    link_start = sdf_xml.find('<link name="camera_rgb_frame">')
    if link_start < 0:
        raise ValueError("Stock Waffle camera_rgb_frame link was not found")
    link_end = sdf_xml.find("</link>", link_start)
    if link_end < 0:
        raise ValueError("Stock Waffle camera_rgb_frame link is malformed")
    link = sdf_xml[link_start:link_end]
    poses = list(re.finditer(r"<pose>([^<]+)</pose>", link))
    if len(poses) != 2:
        raise ValueError("Expected inertial and link poses for camera_rgb_frame")
    pose = poses[1]
    pose_values = (
        float(camera_config["camera_x_m"]),
        float(camera_config["camera_y_m"]),
        float(camera_config["camera_height_m"]),
        0.0,
        math.radians(float(camera_config["pitch_down_deg"])),
        0.0,
    )
    camera_pose = " ".join(f"{value:.8f}" for value in pose_values)
    link = (link[:pose.start()] + f"<pose>{camera_pose}</pose>"
            + link[pose.end():])
    return sdf_xml[:link_start] + link + sdf_xml[link_end:]
