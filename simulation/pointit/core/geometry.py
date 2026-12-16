"""Metric geometry for PointIt.

Frames: camera optical coordinates are x-right, y-down, z-forward. The robot
frame is x-forward, y-left, z-up with its origin on the floor beneath the
camera. Positive camera pitch tilts the optical axis down toward robot -z.
"""

from dataclasses import dataclass
from math import cos, radians, sin, tan
from typing import Optional, Tuple

import numpy as np


Array3 = np.ndarray


@dataclass(frozen=True)
class PlaneIntersection:
    point: Optional[Array3]
    reason: Optional[str]
    distance_m: Optional[float]


def camera_intrinsics(width: int, height: int, horizontal_fov_deg: float) -> np.ndarray:
    if width <= 0 or height <= 0 or not 0.0 < horizontal_fov_deg < 180.0:
        raise ValueError("Invalid image dimensions or horizontal field of view")
    fx = width / (2.0 * tan(radians(horizontal_fov_deg) / 2.0))
    return np.array([[fx, 0.0, (width - 1) / 2.0],
                     [0.0, fx, (height - 1) / 2.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def backproject(pixel: Tuple[float, float], depth_m: float, K: np.ndarray) -> Array3:
    if depth_m <= 0 or not np.isfinite(depth_m):
        raise ValueError("Depth must be finite and positive")
    u, v = pixel
    return np.array([(u - K[0, 2]) * depth_m / K[0, 0],
                     (v - K[1, 2]) * depth_m / K[1, 1],
                     depth_m], dtype=np.float64)


def optical_to_robot_transform(camera_height_m: float, pitch_deg: float) -> np.ndarray:
    pitch = radians(pitch_deg)
    c, s = cos(pitch), sin(pitch)
    T_robot_cam = np.eye(4, dtype=np.float64)
    T_robot_cam[:3, :3] = np.array([[0.0, s, c],
                                    [-1.0, 0.0, 0.0],
                                    [0.0, -c, s]])
    T_robot_cam[:3, 3] = [0.0, 0.0, camera_height_m]
    return T_robot_cam


def transform_point(T_robot_cam: np.ndarray, p_cam: Array3) -> Array3:
    return (T_robot_cam @ np.append(np.asarray(p_cam, dtype=np.float64), 1.0))[:3]


def transform_direction(T_robot_cam: np.ndarray, d_cam: Array3) -> Array3:
    return T_robot_cam[:3, :3] @ np.asarray(d_cam, dtype=np.float64)


def ray_from_points(p_origin: Array3, p_through: Array3) -> Tuple[Array3, Array3]:
    d = np.asarray(p_through, dtype=np.float64) - np.asarray(p_origin, dtype=np.float64)
    norm = float(np.linalg.norm(d))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Ray points must be distinct finite 3D points")
    return np.asarray(p_origin, dtype=np.float64), d / norm


def ray_plane_intersection(origin: Array3, direction: Array3, plane_z_m: float = 0.0,
                           min_angle_deg: float = 5.0, max_range_m: float = 5.0,
                           epsilon: float = 1e-9) -> PlaneIntersection:
    o = np.asarray(origin, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    if o.shape != (3,) or d.shape != (3,) or not np.all(np.isfinite(o)) or not np.all(np.isfinite(d)):
        return PlaneIntersection(None, "invalid ray", None)
    norm = np.linalg.norm(d)
    if norm < epsilon:
        return PlaneIntersection(None, "invalid ray direction", None)
    d = d / norm
    if d[2] >= -epsilon:
        return PlaneIntersection(None, "ray is at or above the horizon", None)
    angle_below_horizontal = np.degrees(np.arctan2(-d[2], np.hypot(d[0], d[1])))
    if angle_below_horizontal < min_angle_deg:
        return PlaneIntersection(None, "ray angle below minimum", None)
    t = (plane_z_m - o[2]) / d[2]
    if t <= 0:
        return PlaneIntersection(None, "floor is behind ray origin", float(t))
    if t > max_range_m:
        return PlaneIntersection(None, "floor hit exceeds maximum range", float(t))
    return PlaneIntersection(o + t * d, None, float(t))


def project_robot_point_to_image(p_robot: Array3, T_robot_cam: np.ndarray,
                                 K: np.ndarray) -> Optional[Tuple[float, float]]:
    p_cam = (np.linalg.inv(T_robot_cam) @ np.append(
        np.asarray(p_robot, dtype=np.float64), 1.0))[:3]
    if p_cam[2] <= 0 or not np.all(np.isfinite(p_cam)):
        return None
    uvw = K @ p_cam
    return float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2])


def project_ray_to_image(origin_robot: Array3, direction_robot: Array3,
                         T_robot_cam: np.ndarray, K: np.ndarray,
                         length_m: float = 3.0, samples: int = 20) -> list:
    if length_m <= 0 or samples < 2:
        raise ValueError("Ray projection requires positive length and at least two samples")
    points = []
    for distance in np.linspace(0.0, length_m, samples):
        uv = project_robot_point_to_image(
            np.asarray(origin_robot) + distance * np.asarray(direction_robot),
            T_robot_cam, K)
        if uv is not None:
            points.append(uv)
    return points


def target_in_map(p_robot: Array3, robot_x: float, robot_y: float,
                  robot_yaw: float) -> Array3:
    """Convert a capture-time base-frame target using the robot's current map pose."""
    c, s = cos(robot_yaw), sin(robot_yaw)
    x, y = p_robot[0], p_robot[1]
    return np.array([robot_x + c * x - s * y,
                     robot_y + s * x + c * y,
                     float(p_robot[2])], dtype=np.float64)


def facing_yaw(robot_x: float, robot_y: float, target_x: float, target_y: float) -> float:
    from math import atan2
    return atan2(target_y - robot_y, target_x - robot_x)


def costmap_rejection(target_x: float, target_y: float, origin_x: float, origin_y: float,
                      resolution: float, width: int, height: int, data,
                      occupied_threshold: int = 50) -> Optional[str]:
    """Return a reason when the target is outside or blocked in an OccupancyGrid."""
    if resolution <= 0 or width <= 0 or height <= 0:
        return "invalid costmap geometry"
    mx = int(np.floor((target_x - origin_x) / resolution))
    my = int(np.floor((target_y - origin_y) / resolution))
    if mx < 0 or my < 0 or mx >= width or my >= height:
        return "target is outside the costmap"
    index = my * width + mx
    value = int(data[index])
    if value < 0:
        return "target costmap cell is unknown"
    if value >= occupied_threshold:
        return "target costmap cell is occupied"
    return None