"""Opt-in live Gazebo check: POINTIT_RUN_GAZEBO_SMOKE=1 pytest this file."""

import math
import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(
    os.environ.get("POINTIT_RUN_GAZEBO_SMOKE") != "1",
    reason="requires a live Gazebo GUI; set POINTIT_RUN_GAZEBO_SMOKE=1")


def test_gazebo_controls_projection_and_five_respawns():
    if not os.environ.get("DISPLAY"):
        pytest.fail("The requested Gazebo GUI smoke test requires DISPLAY")
    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from gazebo_msgs.msg import ModelStates
    from gazebo_msgs.srv import GetEntityState
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from std_srvs.srv import Trigger
    from std_msgs.msg import String
    from pointit.core.simulation import FreeSpaceMap
    from pointit.ros.simulation_common import load_sim_config

    output = tempfile.TemporaryFile(mode="w+t")
    launch = subprocess.Popen(
        ["ros2", "launch", "pointit", "simulation.launch.py"],
        stdout=output, stderr=subprocess.STDOUT, text=True,
        start_new_session=True)
    node = None
    executor = None
    try:
        rclpy.init()
        node = Node("pointit_simulation_smoke_test")
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        config = load_sim_config()
        map_path = (
            Path(get_package_share_directory(config["map"]["package"]))
            / config["map"]["path"])
        occupancy_map = FreeSpaceMap.from_yaml(
            str(map_path), float(config["map"]["clearance_m"]))
        status = {"text": ""}
        model_states = {"message": None}
        node.create_subscription(
            String, "/pointit/sim/status",
            lambda message: status.update(text=message.data), 10)
        node.create_subscription(
            ModelStates, "/gazebo/model_states",
            lambda message: model_states.update(message=message), 10)
        trigger_clients = {
            "project": node.create_client(Trigger, "/pointit/sim/project"),
            "go": node.create_client(Trigger, "/pointit/sim/go"),
            "new_vector": node.create_client(Trigger, "/pointit/sim/new_vector"),
            "respawn": node.create_client(Trigger, "/pointit/sim/respawn"),
        }
        get_state = node.create_client(
            GetEntityState, "/gazebo/get_entity_state")

        def query_entity(name):
            request = GetEntityState.Request()
            request.name = name
            request.reference_frame = "world"
            future = get_state.call_async(request)
            executor.spin_until_future_complete(future, timeout_sec=10)
            assert future.done(), f"GetEntityState timed out for {name}"
            response = future.result()
            assert response.success, response
            return response.state.pose

        def wait_until(predicate, timeout, message):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if launch.poll() is not None:
                    output.flush()
                    output.seek(0)
                    pytest.fail(
                        f"simulation.launch.py exited early:\n{output.read()[-8000:]}")
                executor.spin_once(timeout_sec=0.1)
                if predicate():
                    return
            output.flush()
            output.seek(0)
            pytest.fail(f"{message}\nGazebo launch log:\n{output.read()[-8000:]}")

        for client in trigger_clients.values():
            wait_until(client.service_is_ready, 60, "Button service did not appear")
        wait_until(get_state.service_is_ready, 60, "Gazebo get-entity-state unavailable")
        wait_until(
            lambda: status["text"].startswith("VECTOR_SHOWN")
            and model_states["message"] is not None,
            90, "Robot/vector were not ready")
        wait_until(
            lambda: (
                query_entity("pointit_sim_arrow_shaft").position.z > 0.0
                and query_entity("pointit_sim_arrow_head").position.z > 0.0),
            60, "The Gazebo arrow visuals were not positioned")

        def call_trigger(name):
            future = trigger_clients[name].call_async(Trigger.Request())
            executor.spin_until_future_complete(future, timeout_sec=20)
            assert future.done(), f"{name} service timed out"
            response = future.result()
            return response.success, response.message

        def robot_xy_yaw():
            message = model_states["message"]
            if message is None or "turtlebot3_waffle" not in message.name:
                return None
            index = message.name.index("turtlebot3_waffle")
            pose = message.pose[index]
            q = pose.orientation
            yaw = math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            return pose.position.x, pose.position.y, yaw

        def target_disc_at(target):
            disc = query_entity("pointit_sim_target_disc")
            return (abs(disc.position.x - target[0]) <= 0.01
                    and abs(disc.position.y - target[1]) <= 0.01
                    and disc.position.z > 0.0)

        def project_and_check_circle():
            success, message = call_trigger("project")
            assert success, message
            coordinates = re.search(
                r"x=(-?\d+\.\d+), y=(-?\d+\.\d+)", message)
            assert coordinates, message
            target_x, target_y = map(float, coordinates.groups())
            assert occupancy_map.is_safe(target_x, target_y)
            wait_until(
                lambda: target_disc_at((target_x, target_y)),
                10, "PROJECT did not move the target disc to the floor point")
            disc = query_entity("pointit_sim_target_disc")
            assert abs(disc.position.x - target_x) <= 0.01
            assert abs(disc.position.y - target_y) <= 0.01
            assert disc.position.z > 0.0
            return target_x, target_y

        def go_and_check_arrival(target):
            success, message = call_trigger("go")
            assert success, message
            wait_until(lambda: status["text"].startswith("ARRIVED"), 90,
                       "Robot did not report arrival")
            pose = robot_xy_yaw()
            assert pose is not None
            distance = math.hypot(target[0] - pose[0], target[1] - pose[1])
            assert distance <= 0.15, f"Robot stopped {distance:.3f} m from target"

        initial_pose = robot_xy_yaw()
        assert initial_pose is not None
        assert occupancy_map.is_safe(*initial_pose[:2])
        wait_until(
            lambda: (
                0.8 <= query_entity("pointit_sim_origin").position.z <= 1.6
                and query_entity("pointit_sim_arrow_shaft").position.z > 0.0
                and query_entity("pointit_sim_arrow_head").position.z > 0.0),
            10, "The finite arrow visuals were not positioned in the camera frustum")
        wait_until(
            lambda: query_entity("pointit_sim_target_disc").position.z < -50.0,
            10, "The target circle appeared before PROJECT")
        assert call_trigger("go")[0] is False
        first_target = project_and_check_circle()
        go_and_check_arrival(first_target)

        success, message = call_trigger("new_vector")
        assert success, message
        wait_until(lambda: status["text"].startswith("VECTOR_SHOWN"), 30,
                   "NEW VECTOR did not finish")
        wait_until(
            lambda: query_entity("pointit_sim_target_disc").position.z < -50.0,
            10, "NEW VECTOR did not hide the old target circle")

        target = project_and_check_circle()
        go_and_check_arrival(target)
        previous_pose = robot_xy_yaw()
        arrow_shaft_pose = query_entity("pointit_sim_arrow_shaft")
        arrow_head_pose = query_entity("pointit_sim_arrow_head")
        assert arrow_shaft_pose.position.z > 0.0
        assert arrow_head_pose.position.z > 0.0

        for _ in range(5):
            success, message = call_trigger("respawn")
            assert success, message
            wait_until(
                lambda: status["text"].startswith("VECTOR_SHOWN"),
                45, "RESPAWN did not generate a vector after settling")
            new_pose = robot_xy_yaw()
            assert new_pose is not None
            assert occupancy_map.is_safe(*new_pose[:2])
            moved = math.hypot(new_pose[0] - previous_pose[0],
                               new_pose[1] - previous_pose[1])
            turned = abs(math.atan2(
                math.sin(new_pose[2] - previous_pose[2]),
                math.cos(new_pose[2] - previous_pose[2])))
            assert moved > 0.1 or turned > 0.1, "Respawn did not change robot pose"
            wait_until(
                lambda: query_entity("pointit_sim_target_disc").position.z < -50.0,
                10, "RESPAWN did not hide the old target circle")
            target = project_and_check_circle()
            go_and_check_arrival(target)
            previous_pose = robot_xy_yaw()
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if executor is not None:
            executor.shutdown()
        if launch.poll() is None:
            launch.send_signal(signal.SIGINT)
            try:
                launch.wait(timeout=30)
            except subprocess.TimeoutExpired:
                launch.terminate()
                try:
                    launch.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    launch.kill()
                    launch.wait()
        output.close()
