"""ROS-free pixel, depth, and camera-coordinate helpers."""

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import numpy as np


Pixel = Tuple[int, int]
Point3 = Tuple[float, float, float]


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class ArmPixels:
    elbow: Pixel
    wrist: Pixel


@dataclass(frozen=True)
class ArmCameraPoints:
    elbow: Point3
    wrist: Point3


def normalized_landmark_to_pixel(
    landmark: object,
    width: int,
    height: int,
    min_visibility: float = 0.5,
) -> Optional[Pixel]:
    """Convert a visible normalized landmark to an in-frame integer pixel."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    if not 0.0 <= min_visibility <= 1.0:
        raise ValueError("min_visibility must be between 0 and 1")
    visibility = float(getattr(landmark, "visibility", 1.0))
    presence = float(getattr(landmark, "presence", 1.0))
    x = float(getattr(landmark, "x", math.nan))
    y = float(getattr(landmark, "y", math.nan))
    if (
        not all(math.isfinite(value) for value in (x, y, visibility, presence))
        or visibility < min_visibility
        or presence < min_visibility
        or not 0.0 <= x < 1.0
        or not 0.0 <= y < 1.0
    ):
        return None
    return min(int(x * width), width - 1), min(int(y * height), height - 1)


def right_arm_pixels(
    landmarks: Sequence[object],
    width: int,
    height: int,
    min_visibility: float = 0.5,
) -> Optional[ArmPixels]:
    """Return MediaPipe Pose's anatomical right elbow (14) and wrist (16)."""
    if len(landmarks) <= 16:
        return None
    elbow = normalized_landmark_to_pixel(
        landmarks[14], width, height, min_visibility)
    wrist = normalized_landmark_to_pixel(
        landmarks[16], width, height, min_visibility)
    if elbow is None or wrist is None:
        return None
    return ArmPixels(elbow, wrist)


def camera_intrinsics_from_hfov(
    width: int,
    height: int,
    horizontal_fov_deg: float,
) -> CameraIntrinsics:
    """Pinhole intrinsics assuming square pixels and a centered principal point."""
    if width <= 0 or height <= 0 or not 0.0 < horizontal_fov_deg < 180.0:
        raise ValueError("Invalid image dimensions or horizontal FOV")
    fx = width / (2.0 * math.tan(math.radians(horizontal_fov_deg) / 2.0))
    return CameraIntrinsics(fx, fx, (width - 1) / 2.0, (height - 1) / 2.0)


def sample_depth_m(
    depth_map_m: np.ndarray,
    pixel: Pixel,
    patch_radius_px: int = 2,
) -> Optional[float]:
    """Return the median finite positive depth around a landmark pixel."""
    depth = np.asarray(depth_map_m, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("Depth map must be a 2D array")
    if patch_radius_px < 0:
        raise ValueError("patch_radius_px cannot be negative")
    u, v = pixel
    if not 0 <= u < depth.shape[1] or not 0 <= v < depth.shape[0]:
        return None
    x0 = max(0, u - patch_radius_px)
    x1 = min(depth.shape[1], u + patch_radius_px + 1)
    y0 = max(0, v - patch_radius_px)
    y1 = min(depth.shape[0], v + patch_radius_px + 1)
    patch = depth[y0:y1, x0:x1]
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def pixel_depth_to_camera(
    pixel: Pixel,
    depth_m: float,
    intrinsics: CameraIntrinsics,
) -> Point3:
    """Back-project a pixel into optical camera coordinates (right, down, forward)."""
    u, v = pixel
    if not math.isfinite(depth_m) or depth_m <= 0.0:
        raise ValueError("Depth must be finite and positive")
    if intrinsics.fx <= 0.0 or intrinsics.fy <= 0.0:
        raise ValueError("Focal lengths must be positive")
    return (
        (u - intrinsics.cx) * depth_m / intrinsics.fx,
        (v - intrinsics.cy) * depth_m / intrinsics.fy,
        depth_m,
    )


def reconstruct_right_arm(
    depth_map_m: np.ndarray,
    pixels: ArmPixels,
    intrinsics: CameraIntrinsics,
    patch_radius_px: int = 2,
) -> Optional[ArmCameraPoints]:
    """Back-project the elbow and wrist using depths sampled at their image pixels."""
    elbow_depth = sample_depth_m(depth_map_m, pixels.elbow, patch_radius_px)
    wrist_depth = sample_depth_m(depth_map_m, pixels.wrist, patch_radius_px)
    if elbow_depth is None or wrist_depth is None:
        return None
    return ArmCameraPoints(
        pixel_depth_to_camera(pixels.elbow, elbow_depth, intrinsics),
        pixel_depth_to_camera(pixels.wrist, wrist_depth, intrinsics),
    )
