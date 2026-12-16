"""ROS-free geometry and state transitions for the PointIt Gazebo simulation."""

from dataclasses import dataclass, field
from enum import Enum
from math import atan2, cos, floor, hypot, pi, radians, sin, sqrt
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import yaml

from .geometry import (camera_intrinsics, optical_to_robot_transform,
                       project_robot_point_to_image,
                       ray_plane_intersection)


Point3 = Tuple[float, float, float]


class VectorGenerationError(RuntimeError):
    """Raised when bounded map-aware vector sampling finds no valid candidate."""


class SimulationState(str, Enum):
    VECTOR_SHOWN = "VECTOR_SHOWN"
    PROJECTED = "PROJECTED"
    MOVING = "MOVING"
    ARRIVED = "ARRIVED"
    FAILED = "FAILED"
    RESPAWNING = "RESPAWNING"


@dataclass(frozen=True)
class RobotPose:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class CameraModel:
    width: int
    height: int
    horizontal_fov_deg: float
    camera_height_m: float
    camera_x_m: float = 0.0
    camera_y_m: float = 0.0
    pitch_down_deg: float = 0.0
    image_margin_fraction: float = 0.03


@dataclass(frozen=True)
class VectorRules:
    min_range_m: float = 1.0
    max_range_m: float = 3.0
    min_clearance_m: float = 0.3
    min_origin_height_m: float = 0.8
    max_origin_height_m: float = 1.6
    min_down_angle_deg: float = 20.0
    max_down_angle_deg: float = 70.0
    arrow_length_m: float = 0.45
    min_origin_camera_depth_m: float = 0.5
    max_origin_camera_depth_m: float = 5.0
    max_ray_length_m: float = 5.0
    max_attempts: int = 10000


@dataclass(frozen=True)
class PointingVector:
    origin_world: Point3
    arrow_tip_world: Point3
    target_world: Point3
    direction_world: Point3
    target_range_m: float
    origin_pixel: Tuple[float, float]
    tip_pixel: Tuple[float, float]


@dataclass
class FreeSpaceMap:
    """Bottom-left-origin occupancy mask and its clearance-filtered cells."""

    free: np.ndarray
    resolution_m: float
    origin_x_m: float
    origin_y_m: float
    origin_yaw_rad: float = 0.0
    clearance_m: float = 0.3
    known: Optional[np.ndarray] = field(default=None, repr=False)
    safe: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.free = np.asarray(self.free, dtype=bool)
        if self.free.ndim != 2 or not self.free.size:
            raise ValueError("Map free-space mask must be a non-empty 2D array")
        if self.known is None:
            self.known = self.free.copy()
        else:
            self.known = np.asarray(self.known, dtype=bool)
            if self.known.shape != self.free.shape:
                raise ValueError("Map known-space mask must match free-space shape")
        if self.resolution_m <= 0 or self.clearance_m < 0:
            raise ValueError("Map resolution must be positive and clearance non-negative")
        radius_cells = int(np.ceil(
            (self.clearance_m + self.resolution_m * sqrt(2.0) / 2.0)
            / self.resolution_m))
        padding = radius_cells
        padded = np.pad(self.free, padding, mode="constant", constant_values=False)
        self.safe = self.free.copy()
        radius_sq = (self.clearance_m / self.resolution_m
                     + sqrt(2.0) / 2.0) ** 2
        height, width = self.free.shape
        for dy in range(-radius_cells, radius_cells + 1):
            for dx in range(-radius_cells, radius_cells + 1):
                if dx * dx + dy * dy > radius_sq:
                    continue
                y0, x0 = padding + dy, padding + dx
                self.safe &= padded[y0:y0 + height, x0:x0 + width]

    @classmethod
    def from_yaml(cls, yaml_path: str, clearance_m: float) -> "FreeSpaceMap":
        yaml_file = Path(yaml_path).expanduser().resolve()
        with yaml_file.open("r", encoding="utf-8") as stream:
            metadata = yaml.safe_load(stream)
        image_path = (yaml_file.parent / metadata["image"]).resolve()
        image, max_value = _read_pgm(image_path)
        negate = bool(metadata.get("negate", 0))
        occupancy = image.astype(np.float64) / float(max_value)
        if not negate:
            occupancy = 1.0 - occupancy
        free_threshold = float(metadata.get("free_thresh", 0.196))
        occupied_threshold = float(metadata.get("occupied_thresh", 0.65))
        free_top_down = occupancy < free_threshold
        known_top_down = ((occupancy < free_threshold)
                          | (occupancy > occupied_threshold))
        origin = metadata["origin"]
        return cls(np.flipud(free_top_down), float(metadata["resolution"]),
                   float(origin[0]), float(origin[1]),
                   float(origin[2]) if len(origin) > 2 else 0.0,
                   float(clearance_m), np.flipud(known_top_down))

    def world_to_cell(self, x_world: float, y_world: float):
        dx, dy = x_world - self.origin_x_m, y_world - self.origin_y_m
        c, s = cos(self.origin_yaw_rad), sin(self.origin_yaw_rad)
        local_x, local_y = c * dx + s * dy, -s * dx + c * dy
        col = floor(local_x / self.resolution_m)
        row = floor(local_y / self.resolution_m)
        if row < 0 or col < 0 or row >= self.free.shape[0] or col >= self.free.shape[1]:
            return None
        return row, col

    def is_safe(self, x_world: float, y_world: float) -> bool:
        cell = self.world_to_cell(x_world, y_world)
        return cell is not None and bool(self.safe[cell])

    def contains_world(self, x_world: float, y_world: float) -> bool:
        cell = self.world_to_cell(x_world, y_world)
        return cell is not None and bool(self.known[cell])

    def path_is_safe(self, x1_world: float, y1_world: float,
                     x2_world: float, y2_world: float) -> bool:
        distance = hypot(x2_world - x1_world, y2_world - y1_world)
        samples = max(1, int(np.ceil(
            distance / (self.resolution_m * 0.5))))
        return all(self.is_safe(
            x1_world + (x2_world - x1_world) * fraction / samples,
            y1_world + (y2_world - y1_world) * fraction / samples)
            for fraction in range(samples + 1))

    def cell_center_world(self, row: int, col: int):
        local_x = (col + 0.5) * self.resolution_m
        local_y = (row + 0.5) * self.resolution_m
        c, s = cos(self.origin_yaw_rad), sin(self.origin_yaw_rad)
        return (self.origin_x_m + c * local_x - s * local_y,
                self.origin_y_m + s * local_x + c * local_y)

    def sample_free_pose(self, rng: np.random.Generator) -> RobotPose:
        cells = np.argwhere(self.safe)
        if not len(cells):
            raise ValueError("Map has no free cell with the configured clearance")
        row, col = cells[int(rng.integers(len(cells)))]
        x_world, y_world = self.cell_center_world(int(row), int(col))
        return RobotPose(x_world, y_world, float(rng.uniform(-pi, pi)))


def _read_pgm(path: Path):
    data = path.read_bytes()
    cursor = 0

    def token():
        nonlocal cursor
        while cursor < len(data):
            if data[cursor] == ord("#"):
                end = data.find(b"\n", cursor)
                cursor = len(data) if end < 0 else end + 1
            elif data[cursor] in b" \t\r\n":
                cursor += 1
            else:
                break
        start = cursor
        while cursor < len(data) and data[cursor] not in b" \t\r\n#":
            cursor += 1
        if start == cursor:
            raise ValueError(f"Malformed PGM image: {path}")
        return data[start:cursor]

    magic = token()
    if magic not in (b"P5", b"P2"):
        raise ValueError(f"Expected P2/P5 PGM map image: {path}")
    width, height, max_value = int(token()), int(token()), int(token())
    if width <= 0 or height <= 0 or not 0 < max_value <= 65535:
        raise ValueError(f"Invalid PGM dimensions or maximum pixel value: {path}")
    if magic == b"P2":
        values = np.fromstring(data[cursor:].decode("ascii"), sep=" ", dtype=np.int64)
        if values.size != width * height:
            raise ValueError(f"PGM pixel count does not match dimensions: {path}")
        image = values.reshape((height, width))
    else:
        if cursor >= len(data) or data[cursor] not in b" \t\r\n":
            raise ValueError(f"Missing PGM pixel-data separator: {path}")
        if data[cursor:cursor + 2] == b"\r\n":
            cursor += 2
        else:
            cursor += 1
        dtype = np.uint8 if max_value < 256 else np.dtype(">u2")
        image = np.frombuffer(data, dtype=dtype, count=width * height, offset=cursor)
        if image.size != width * height:
            raise ValueError(f"PGM pixel count does not match dimensions: {path}")
        image = image.reshape((height, width))
    if np.any(image > max_value):
        raise ValueError(f"PGM pixel is above the declared maximum: {path}")
    return image, max_value


def _transforms(robot_pose: RobotPose, camera: CameraModel):
    T_robot_cam = optical_to_robot_transform(
        camera.camera_height_m, -camera.pitch_down_deg)
    T_robot_cam[:3, 3] = [camera.camera_x_m, camera.camera_y_m,
                          camera.camera_height_m]
    c, s = cos(robot_pose.yaw), sin(robot_pose.yaw)
    T_world_robot = np.array([
        [c, -s, 0.0, robot_pose.x],
        [s, c, 0.0, robot_pose.y],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    return T_robot_cam, T_world_robot


def _world_to_robot_point(robot_pose: RobotPose, point_world):
    dx, dy = point_world[0] - robot_pose.x, point_world[1] - robot_pose.y
    c, s = cos(robot_pose.yaw), sin(robot_pose.yaw)
    return np.array([c * dx + s * dy, -s * dx + c * dy, point_world[2]])


def _image_pixel(point_world, robot_pose, camera, T_robot_cam, K):
    p_robot = _world_to_robot_point(robot_pose, point_world)
    return project_robot_point_to_image(p_robot, T_robot_cam, K)


def _inside_image(pixel, camera):
    if pixel is None:
        return False
    margin_x = camera.width * camera.image_margin_fraction
    margin_y = camera.height * camera.image_margin_fraction
    return (margin_x <= pixel[0] <= camera.width - margin_x
            and margin_y <= pixel[1] <= camera.height - margin_y)


def generate_pointing_vector(robot_pose: RobotPose, occupancy_map: FreeSpaceMap,
                             camera: CameraModel, rules: VectorRules,
                             rng: np.random.Generator) -> PointingVector:
    """Sample a finite, camera-framed arrow whose extension safely hits the floor."""
    if not 0 < rules.min_range_m <= rules.max_range_m:
        raise ValueError("Target range bounds must be positive and ordered")
    if not 0 <= rules.min_origin_height_m <= rules.max_origin_height_m:
        raise ValueError("Origin height bounds must be non-negative and ordered")
    if not 0 <= rules.min_down_angle_deg <= rules.max_down_angle_deg < 90:
        raise ValueError("Down-angle bounds must be ordered within [0, 90)")
    if rules.arrow_length_m <= 0 or rules.max_ray_length_m <= 0:
        raise ValueError("Arrow and ground-ray lengths must be positive")
    if not (0 < rules.min_origin_camera_depth_m
            <= rules.max_origin_camera_depth_m):
        raise ValueError("Camera-depth bounds must be positive and ordered")
    if rules.min_clearance_m < 0:
        raise ValueError("Map clearance cannot be negative")
    if occupancy_map.clearance_m < rules.min_clearance_m:
        raise ValueError(
            "Loaded map clearance is below the vector rules' minimum clearance")
    if not (0 < camera.image_margin_fraction < 0.5):
        raise ValueError("Image margin must be between zero and one half")
    if rules.max_attempts <= 0:
        raise ValueError("Vector generation requires a positive attempt limit")
    T_robot_cam, T_world_robot = _transforms(robot_pose, camera)
    K = camera_intrinsics(camera.width, camera.height, camera.horizontal_fov_deg)
    inverse_T_robot_cam = np.linalg.inv(T_robot_cam)
    margin_x = camera.width * camera.image_margin_fraction
    margin_y = camera.height * camera.image_margin_fraction
    safe_cells = np.argwhere(occupancy_map.safe)
    if not len(safe_cells):
        raise VectorGenerationError("Map has no free cell with the configured clearance")
    last_rejection = "no candidate sampled"
    for _ in range(rules.max_attempts):
        target_row, target_col = safe_cells[int(rng.integers(len(safe_cells)))]
        target_x, target_y = occupancy_map.cell_center_world(
            int(target_row), int(target_col))
        target_world = np.array([target_x, target_y, 0.0], dtype=np.float64)
        target_range_m = hypot(target_x - robot_pose.x, target_y - robot_pose.y)
        if not rules.min_range_m <= target_range_m <= rules.max_range_m:
            last_rejection = "ground point is outside the configured robot range"
            continue
        if not occupancy_map.path_is_safe(
                robot_pose.x, robot_pose.y, target_x, target_y):
            last_rejection = "direct ground path lacks map clearance"
            continue

        origin_camera_depth = float(rng.uniform(
            rules.min_origin_camera_depth_m,
            rules.max_origin_camera_depth_m))
        origin_pixel = (
            float(rng.uniform(margin_x, camera.width - margin_x)),
            float(rng.uniform(margin_y, camera.height - margin_y)),
        )
        origin_cam = np.array([
            (origin_pixel[0] - K[0, 2]) * origin_camera_depth / K[0, 0],
            (origin_pixel[1] - K[1, 2]) * origin_camera_depth / K[1, 1],
            origin_camera_depth,
        ])
        origin_robot = (T_robot_cam @ np.append(origin_cam, 1.0))[:3]
        origin_world = (T_world_robot @ np.append(origin_robot, 1.0))[:3]
        if not (rules.min_origin_height_m <= origin_world[2]
                <= rules.max_origin_height_m):
            last_rejection = "hand point height is outside the configured range"
            continue
        if not occupancy_map.contains_world(origin_world[0], origin_world[1]):
            last_rejection = "hand point is outside the stock world boundary"
            continue

        direction_world = target_world - origin_world
        ray_length_m = float(np.linalg.norm(direction_world))
        if not 0 < ray_length_m <= rules.max_ray_length_m:
            last_rejection = "ground point exceeds the maximum pointing-ray length"
            continue
        direction_world /= ray_length_m
        angle_below_horizontal = np.degrees(atan2(
            -direction_world[2],
            hypot(direction_world[0], direction_world[1])))
        if not rules.min_down_angle_deg <= angle_below_horizontal <= (
                rules.max_down_angle_deg):
            last_rejection = "ground point is outside the configured down-angle range"
            continue

        arrow_tip_world = origin_world + rules.arrow_length_m * direction_world
        if arrow_tip_world[2] <= 0.0:
            last_rejection = "preview arrow tip intersects the ground"
            continue
        tip_robot = _world_to_robot_point(robot_pose, arrow_tip_world)
        tip_pixel = project_robot_point_to_image(tip_robot, T_robot_cam, K)
        if not _inside_image(origin_pixel, camera) or not _inside_image(
                tip_pixel, camera):
            last_rejection = "complete arrow does not fit inside the camera image"
            continue

        origin_world_np = np.asarray(origin_world, dtype=np.float64)
        arrow_tip_world_np = np.asarray(arrow_tip_world, dtype=np.float64)
        tip_cam = inverse_T_robot_cam @ np.append(tip_robot, 1.0)
        if origin_cam[2] <= 0 or tip_cam[2] <= 0:
            last_rejection = "complete arrow is not in front of the camera"
            continue

        ground_hit = ray_plane_intersection(
            origin_world_np, direction_world, plane_z_m=0.0,
            min_angle_deg=rules.min_down_angle_deg,
            max_range_m=rules.max_ray_length_m)
        if ground_hit.point is None:
            last_rejection = ground_hit.reason or "ground intersection rejected"
            continue
        if np.linalg.norm(ground_hit.point - target_world) > 0.01:
            last_rejection = "ray-plane intersection does not match the sampled ground point"
            continue
        return PointingVector(
            tuple(map(float, origin_world_np)),
            tuple(map(float, arrow_tip_world_np)),
            tuple(map(float, target_world)),
            tuple(map(float, direction_world)),
            float(target_range_m),
            (float(origin_pixel[0]), float(origin_pixel[1])),
            (float(tip_pixel[0]), float(tip_pixel[1])),
        )
    raise VectorGenerationError(
        f"No valid pointing vector after {rules.max_attempts} attempts; "
        f"last rejection: {last_rejection}")


def project_pointing_vector_to_ground(vector: PointingVector,
                                      rules: VectorRules) -> Point3:
    """Extend the visible finite arrow to its first floor intersection."""
    result = ray_plane_intersection(
        vector.origin_world, vector.direction_world, plane_z_m=0.0,
        min_angle_deg=rules.min_down_angle_deg,
        max_range_m=rules.max_ray_length_m)
    if result.point is None:
        raise VectorGenerationError(
            result.reason or "Pointing vector has no valid floor intersection")
    return tuple(map(float, result.point))


def sample_pose_and_vector(occupancy_map: FreeSpaceMap, camera: CameraModel,
                           rules: VectorRules, rng: np.random.Generator,
                           max_pose_attempts: int):
    """Keep respawning candidates until both the pose and its vector are valid."""
    if max_pose_attempts <= 0:
        raise ValueError("Pose sampling requires a positive attempt limit")
    last_error = "no candidate pose sampled"
    for _ in range(max_pose_attempts):
        robot_pose = occupancy_map.sample_free_pose(rng)
        try:
            vector = generate_pointing_vector(
                robot_pose, occupancy_map, camera, rules, rng)
            return robot_pose, vector
        except VectorGenerationError as exc:
            last_error = str(exc)
    raise VectorGenerationError(
        f"No robot pose with a valid camera vector after {max_pose_attempts} "
        f"pose attempts; last failure: {last_error}")


class SimulationStateMachine:
    """Strict, ROS-independent state machine for the four control-panel actions."""

    def __init__(self):
        self.state = SimulationState.VECTOR_SHOWN
        self.projected_point: Optional[Point3] = None

    def project(self, target_world: Point3):
        if self.state == SimulationState.MOVING:
            return False, "Cannot project while the robot is moving"
        self.projected_point = tuple(map(float, target_world))
        self.state = SimulationState.PROJECTED
        return True, f"Projected x={target_world[0]:.2f}, y={target_world[1]:.2f}"

    def go(self):
        if self.state != SimulationState.PROJECTED or self.projected_point is None:
            return False, "Project the vector before pressing GO"
        self.state = SimulationState.MOVING
        return True, "moving"

    def mover_status(self, status: str):
        if self.state != SimulationState.MOVING:
            return False, f"Ignored mover status {status!r} while {self.state.value}"
        normalized = status.strip().lower()
        if normalized == "arrived":
            self.state = SimulationState.ARRIVED
            return True, "arrived"
        if normalized == "failed":
            self.state = SimulationState.FAILED
            return True, "failed"
        if normalized == "moving":
            return True, "moving"
        return False, f"Unknown mover status {status!r}"

    def new_vector(self):
        self.projected_point = None
        self.state = SimulationState.VECTOR_SHOWN
        return True, "New vector shown"

    def begin_respawn(self):
        self.projected_point = None
        self.state = SimulationState.RESPAWNING
        return True, "Respawning"


BUTTONS = {
    "project": "project",
    "go": "go",
    "new_vector": "new_vector",
    "respawn": "respawn",
}


def panel_button_request(button: str, state: SimulationState):
    """Pure guard used by the Tk handler before calling its ROS service client."""
    if button not in BUTTONS:
        return False, f"Unknown button {button!r}"
    if button == "go" and state != SimulationState.PROJECTED:
        return False, "GO is enabled only after PROJECT"
    return True, BUTTONS[button]


class PanelButtonHandler:
    """Dispatch a validated control-panel action through an injected ROS client."""

    def __init__(self, service_call):
        self.service_call = service_call

    def click(self, button: str, state: SimulationState):
        allowed, action_or_reason = panel_button_request(button, state)
        if not allowed:
            return False, action_or_reason
        return True, self.service_call(action_or_reason)


def quaternion_for_yaw(yaw: float):
    return 0.0, 0.0, sin(yaw / 2.0), cos(yaw / 2.0)


def quaternion_from_z_axis(direction):
    """Return a quaternion rotating a model's local +Z axis along direction."""
    vector = np.asarray(direction, dtype=np.float64)
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length < 1e-12:
        raise ValueError("Cannot orient a visual along a zero-length vector")
    vector /= length
    dot = float(vector[2])
    if dot < -1.0 + 1e-10:
        return 1.0, 0.0, 0.0, 0.0
    cross = np.array([-vector[1], vector[0], 0.0])
    quaternion = np.array([cross[0], cross[1], cross[2], 1.0 + dot])
    quaternion /= np.linalg.norm(quaternion)
    return tuple(map(float, quaternion))


def arrow_component_poses(origin_world: Point3, tip_world: Point3,
                          head_length_m: float):
    line = np.asarray(tip_world, dtype=float) - np.asarray(origin_world, dtype=float)
    arrow_length_m = float(np.linalg.norm(line))
    if not 0 < head_length_m < arrow_length_m:
        raise ValueError("Arrow head must be shorter than the arrow")
    direction = line / arrow_length_m
    shaft_length_m = arrow_length_m - head_length_m
    shaft_center = np.asarray(origin_world) + direction * shaft_length_m / 2.0
    head_center = np.asarray(origin_world) + direction * (
        shaft_length_m + head_length_m / 2.0)
    quaternion = quaternion_from_z_axis(direction)
    return (tuple(map(float, shaft_center)), tuple(map(float, head_center)),
            quaternion)
