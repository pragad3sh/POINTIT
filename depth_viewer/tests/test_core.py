from types import SimpleNamespace

import numpy as np
import pytest

from depth_viewer.core import (
    ArmPixels,
    CameraIntrinsics,
    camera_intrinsics_from_hfov,
    normalized_landmark_to_pixel,
    pixel_depth_to_camera,
    reconstruct_right_arm,
    right_arm_pixels,
    sample_depth_m,
)


def test_pose_landmarks_map_to_the_same_frame_pixels():
    landmarks = [SimpleNamespace(x=0.0, y=0.0, visibility=1.0)] * 17
    landmarks[14] = SimpleNamespace(x=0.25, y=0.5, visibility=0.9)
    landmarks[16] = SimpleNamespace(x=0.75, y=0.8, visibility=0.8)

    assert right_arm_pixels(landmarks, 640, 480) == ArmPixels(
        elbow=(160, 240), wrist=(480, 384))


def test_unseen_or_out_of_frame_landmark_is_rejected():
    hidden = SimpleNamespace(x=0.5, y=0.5, visibility=0.1)
    outside = SimpleNamespace(x=1.0, y=0.5, visibility=1.0)
    assert normalized_landmark_to_pixel(hidden, 640, 480) is None
    assert normalized_landmark_to_pixel(outside, 640, 480) is None
    assert right_arm_pixels([hidden] * 17, 640, 480) is None


def test_horizontal_fov_intrinsics_and_camera_backprojection():
    intrinsics = camera_intrinsics_from_hfov(640, 480, 90.0)
    assert intrinsics.fx == pytest.approx(320.0)
    assert intrinsics.fy == pytest.approx(320.0)
    assert intrinsics.cx == pytest.approx(319.5)
    assert intrinsics.cy == pytest.approx(239.5)
    point = pixel_depth_to_camera((319.5, 239.5), 2.0, intrinsics)
    assert point == pytest.approx((0.0, 0.0, 2.0))


def test_depth_patch_uses_finite_positive_median_at_image_edges():
    depth = np.array([[1.0, np.nan], [3.0, 0.0]])
    assert sample_depth_m(depth, (0, 0), patch_radius_px=1) == 2.0
    assert sample_depth_m(np.zeros((2, 2)), (1, 1)) is None
    assert sample_depth_m(depth, (2, 1)) is None


def test_reconstruct_arm_samples_each_landmark_depth():
    intrinsics = CameraIntrinsics(fx=100.0, fy=100.0, cx=1.0, cy=1.0)
    depth = np.array([
        [2.0, 2.0, 2.0],
        [2.0, 2.0, 2.0],
        [4.0, 4.0, 4.0],
    ])
    arm = ArmPixels(elbow=(0, 0), wrist=(2, 2))
    result = reconstruct_right_arm(depth, arm, intrinsics, patch_radius_px=0)

    assert result is not None
    assert result.elbow == pytest.approx((-0.02, -0.02, 2.0))
    assert result.wrist == pytest.approx((0.04, 0.04, 4.0))
    assert reconstruct_right_arm(
        np.zeros_like(depth), arm, intrinsics, patch_radius_px=0) is None
