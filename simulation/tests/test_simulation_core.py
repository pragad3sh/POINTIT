import math
from unittest.mock import Mock

import numpy as np
import pytest

from pointit.core.geometry import (
    camera_intrinsics,
    optical_to_robot_transform,
    project_robot_point_to_image,
    ray_plane_intersection,
)
from pointit.core.simulation import (
    CameraModel,
    SimulationState,
    FreeSpaceMap,
    PanelButtonHandler,
    RobotPose,
    SimulationStateMachine,
    VectorGenerationError,
    VectorRules,
    arrow_component_poses,
    generate_pointing_vector,
    panel_button_request,
    project_pointing_vector_to_ground,
    quaternion_from_z_axis,
    sample_pose_and_vector,
)


def make_open_map(clearance=0.3, origin=(-10.0, -10.0)):
    return FreeSpaceMap(
        np.ones((400, 400), dtype=bool), 0.05,
        origin[0], origin[1], clearance_m=clearance)


def test_generation_satisfies_every_rule_for_1000_random_poses_and_maps():
    rng = np.random.default_rng(81425)
    camera = CameraModel(
        1920, 1080, 58.99, 0.107, 0.069, -0.047,
        pitch_down_deg=-8.0, image_margin_fraction=0.05)
    rules = VectorRules(max_attempts=10000)

    for _ in range(1000):
        free = np.ones((200, 200), dtype=bool)
        # Each trial gets a different map with occupied cells outside a clear
        # neighborhood around the sampled robot pose.
        map_origin = (-10.0, -10.0)
        pose = RobotPose(
            float(rng.uniform(-6.0, 6.0)),
            float(rng.uniform(-6.0, 6.0)),
            float(rng.uniform(-math.pi, math.pi)))
        for _ in range(12):
            obstacle_range = float(rng.uniform(0.7, 3.8))
            obstacle_bearing = pose.yaw + float(rng.uniform(math.pi / 2, 3 * math.pi / 2))
            obstacle_x = pose.x + obstacle_range * math.cos(obstacle_bearing)
            obstacle_y = pose.y + obstacle_range * math.sin(obstacle_bearing)
            col = int((obstacle_x - map_origin[0]) / 0.1)
            row = int((obstacle_y - map_origin[1]) / 0.1)
            if 0 <= row < 200 and 0 <= col < 200:
                free[row, col] = False
        occupancy_map = FreeSpaceMap(
            free, 0.1, *map_origin, clearance_m=0.3)
        vector = generate_pointing_vector(
            pose, occupancy_map, camera, rules, rng)

        origin_world = np.asarray(vector.origin_world)
        arrow_tip_world = np.asarray(vector.arrow_tip_world)
        target_world = np.asarray(vector.target_world)
        distance = math.hypot(target_world[0] - pose.x, target_world[1] - pose.y)
        assert rules.min_range_m <= distance <= rules.max_range_m
        assert vector.target_range_m == pytest.approx(distance)
        assert rules.min_origin_height_m <= origin_world[2] <= rules.max_origin_height_m
        assert arrow_tip_world[2] > 0.0
        assert np.linalg.norm(arrow_tip_world - origin_world) == pytest.approx(
            rules.arrow_length_m)
        assert occupancy_map.is_safe(target_world[0], target_world[1])
        assert occupancy_map.path_is_safe(
            pose.x, pose.y, target_world[0], target_world[1])
        assert occupancy_map.contains_world(origin_world[0], origin_world[1])
        direction = np.asarray(vector.direction_world)
        angle = math.degrees(math.atan2(
            -direction[2], math.hypot(direction[0], direction[1])))
        assert rules.min_down_angle_deg <= angle <= rules.max_down_angle_deg

        T_robot_cam = optical_to_robot_transform(
            camera.camera_height_m, -camera.pitch_down_deg)
        T_robot_cam[:3, 3] = [
            camera.camera_x_m, camera.camera_y_m, camera.camera_height_m]
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        inverse_T_robot_cam = np.linalg.inv(T_robot_cam)
        K = camera_intrinsics(
            camera.width, camera.height, camera.horizontal_fov_deg)
        origin_robot = np.array([
            c * (origin_world[0] - pose.x) + s * (origin_world[1] - pose.y),
            -s * (origin_world[0] - pose.x) + c * (origin_world[1] - pose.y),
            origin_world[2],
        ])
        tip_robot = np.array([
            c * (arrow_tip_world[0] - pose.x)
            + s * (arrow_tip_world[1] - pose.y),
            -s * (arrow_tip_world[0] - pose.x)
            + c * (arrow_tip_world[1] - pose.y),
            arrow_tip_world[2],
        ])
        assert vector.origin_pixel == pytest.approx(
            project_robot_point_to_image(origin_robot, T_robot_cam, K))
        assert vector.tip_pixel == pytest.approx(
            project_robot_point_to_image(tip_robot, T_robot_cam, K))
        for fraction in np.linspace(0.0, 1.0, 11):
            point_world = origin_world + fraction * (
                arrow_tip_world - origin_world)
            dx, dy = point_world[0] - pose.x, point_world[1] - pose.y
            point_robot = np.array([
                c * dx + s * dy, -s * dx + c * dy, point_world[2]])
            point_cam = inverse_T_robot_cam @ np.append(point_robot, 1.0)
            assert point_cam[2] > 0.0
            pixel = project_robot_point_to_image(point_robot, T_robot_cam, K)
            assert pixel is not None
            margin_x = camera.width * camera.image_margin_fraction
            margin_y = camera.height * camera.image_margin_fraction
            assert margin_x <= pixel[0] <= camera.width - margin_x
            assert margin_y <= pixel[1] <= camera.height - margin_y
        hit = ray_plane_intersection(
            vector.origin_world, direction, plane_z_m=0.0,
            min_angle_deg=rules.min_down_angle_deg,
            max_range_m=rules.max_ray_length_m)
        assert hit.point is not None
        assert np.linalg.norm(hit.point - target_world) <= 0.01
        assert project_pointing_vector_to_ground(
            vector, rules) == pytest.approx(target_world, abs=0.01)


def test_preview_arrow_has_a_finite_length_and_a_cone_head_pose():
    origin = (0.0, 0.0, 1.0)
    tip = (0.3, 0.0, 0.7)
    shaft_center, head_center, quaternion = arrow_component_poses(
        origin, tip, 0.1)
    direction = np.asarray(tip) - np.asarray(origin)
    direction /= np.linalg.norm(direction)
    assert np.dot(np.asarray(head_center) - shaft_center, direction) > 0.0
    assert sum(value * value for value in quaternion) == pytest.approx(1.0)


def test_preview_arrow_and_tip_stay_inside_camera_frustum():
    occupancy_map = make_open_map()
    camera = CameraModel(
        1920, 1080, 58.99, 0.107, 0.069, -0.047,
        pitch_down_deg=-8.0, image_margin_fraction=0.05)
    rules = VectorRules(max_attempts=10000)
    rng = np.random.default_rng(173)
    for _ in range(100):
        vector = generate_pointing_vector(
            RobotPose(0.0, 0.0, 0.0), occupancy_map, camera, rules, rng)
        assert rules.min_range_m <= vector.target_range_m <= rules.max_range_m
        assert vector.origin_pixel is not None
        assert vector.tip_pixel is not None
        assert vector.target_world[2] == pytest.approx(0.0, abs=0.01)


def test_camera_framed_arrow_can_point_to_a_target_behind_the_robot():
    occupancy_map = make_open_map()
    camera = CameraModel(
        1920, 1080, 58.99, 0.107, 0.069, -0.047,
        pitch_down_deg=-8.0, image_margin_fraction=0.05)
    rules = VectorRules(max_attempts=10000)
    rng = np.random.default_rng(81425)

    vectors = [
        generate_pointing_vector(
            RobotPose(0.0, 0.0, 0.0), occupancy_map, camera, rules, rng)
        for _ in range(100)
    ]

    assert any(vector.target_world[0] < 0.0 for vector in vectors)


def test_generator_fails_with_reason_when_map_has_no_clear_ground():
    occupancy_map = FreeSpaceMap(
        np.zeros((40, 40), dtype=bool), 0.05, -1.0, -1.0,
        clearance_m=0.3)
    with pytest.raises(VectorGenerationError, match="no free cell"):
        generate_pointing_vector(
            RobotPose(0.0, 0.0, 0.0), occupancy_map,
            CameraModel(1920, 1080, 58.99, 0.107),
            VectorRules(max_attempts=5), np.random.default_rng(4))


def test_pgm_map_reader_preserves_bottom_left_origin_and_clearance(tmp_path):
    width = height = 12
    pixels = bytearray([254] * (width * height))
    pixels[0] = 0
    pixels[1] = 205
    (tmp_path / "map.pgm").write_bytes(
        f"P5\n{width} {height}\n255\n".encode("ascii") + pixels)
    (tmp_path / "map.yaml").write_text(
        "image: map.pgm\nresolution: 0.1\norigin: [-1.0, -1.0, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n",
        encoding="utf-8")
    occupancy_map = FreeSpaceMap.from_yaml(
        str(tmp_path / "map.yaml"), clearance_m=0.0)
    assert occupancy_map.free.shape == (height, width)
    assert not occupancy_map.free[-1, 0]
    assert occupancy_map.is_safe(-0.45, -0.45)
    assert not occupancy_map.is_safe(-0.95, 0.15)
    assert not occupancy_map.contains_world(-0.85, 0.15)


def test_pose_sampling_retries_until_camera_vector_is_valid():
    occupancy_map = make_open_map()
    camera = CameraModel(1920, 1080, 58.99, 0.107)
    rules = VectorRules(max_attempts=10000)
    pose, vector = sample_pose_and_vector(
        occupancy_map, camera, rules,
        np.random.default_rng(81), max_pose_attempts=10)
    assert occupancy_map.is_safe(pose.x, pose.y)
    assert vector.target_range_m <= rules.max_range_m


def test_state_machine_handles_out_of_order_and_repeated_actions():
    machine = SimulationStateMachine()
    assert machine.go() == (False, "Project the vector before pressing GO")
    assert panel_button_request("go", machine.state) == (
        False, "GO is enabled only after PROJECT")

    assert machine.project((1.0, 2.0, 0.0))[0]
    assert machine.project((1.0, 2.0, 0.0))[0]
    assert machine.go() == (True, "moving")
    assert machine.go()[0] is False
    assert machine.project((2.0, 3.0, 0.0))[0] is False
    assert machine.mover_status("arrived") == (True, "arrived")
    assert machine.mover_status("arrived")[0] is False

    assert machine.new_vector() == (True, "New vector shown")
    assert machine.state == SimulationState.VECTOR_SHOWN
    assert machine.projected_point is None
    assert panel_button_request("new_vector", machine.state) == (
        True, "new_vector")
    assert panel_button_request("respawn", machine.state) == (
        True, "respawn")
    assert panel_button_request("typo", machine.state)[0] is False


def test_panel_button_handler_uses_mocked_ros_service_dispatch():
    service_call = Mock(return_value="future")
    handler = PanelButtonHandler(service_call)

    accepted, message = handler.click("go", SimulationState.VECTOR_SHOWN)
    assert not accepted
    assert message == "GO is enabled only after PROJECT"
    service_call.assert_not_called()

    accepted, future = handler.click("project", SimulationState.VECTOR_SHOWN)
    assert accepted and future == "future"
    service_call.assert_called_once_with("project")
    accepted, _ = handler.click("respawn", SimulationState.MOVING)
    assert accepted
    service_call.assert_called_with("respawn")


@pytest.mark.parametrize("direction", [
    (0.0, 0.0, 1.0),
    (0.0, 0.0, -1.0),
    (1e-12, 0.0, 0.0),
])
def test_visual_axis_quaternion_is_normalized(direction):
    quaternion = quaternion_from_z_axis(direction)
    assert sum(value * value for value in quaternion) == pytest.approx(1.0)
