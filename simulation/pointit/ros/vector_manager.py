"""PointIt Sim vector generation, Gazebo visuals and button state machine."""

import math
from pathlib import Path
import time

import numpy as np
from ament_index_python.packages import get_package_share_directory
from gazebo_msgs.msg import EntityState, ModelStates
from gazebo_msgs.srv import SetEntityState, SpawnEntity
from geometry_msgs.msg import PointStamped, PoseWithCovarianceStamped
from pointit.core.simulation import (
    SimulationState,
    FreeSpaceMap,
    RobotPose,
    SimulationStateMachine,
    VectorGenerationError,
    arrow_component_poses,
    generate_pointing_vector,
    quaternion_from_z_axis,
    quaternion_for_yaw,
    project_pointing_vector_to_ground,
    sample_pose_and_vector,
)
import rclpy
from rclpy.node import Node
from std_msgs.msg import Empty, String
from std_srvs.srv import Trigger

from .simulation_common import camera_from_config, load_sim_config, vector_rules_from_config


def _yaw_from_quaternion(quaternion):
    return math.atan2(
        2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y),
        1.0 - 2.0 * (quaternion.y * quaternion.y + quaternion.z * quaternion.z),
    )


def _sdf_visual_model(name, geometry, color):
    rgba = (f"{color['red']:.3f} {color['green']:.3f} "
            f"{color['blue']:.3f} {color['alpha']:.3f}")
    return (
        "<?xml version='1.0'?>"
        "<sdf version='1.6'><model name='" + name + "'>"
        "<link name='visual_link'><gravity>false</gravity><kinematic>true</kinematic>"
        "<visual name='visual'><geometry>" + geometry +
        "</geometry><material><ambient>" + rgba + "</ambient><diffuse>" + rgba +
        "</diffuse></material></visual></link></model></sdf>"
    )


class GazeboVisuals:
    """Fixed-size visual-only entities updated through Gazebo entity-state calls."""

    def __init__(self, node):
        self.node = node
        self.config = node.config["visuals"]
        self.ros = node.config["ros"]
        self.spawn = node.create_client(SpawnEntity, self.ros["spawn_entity_service"])
        self.set_state = node.create_client(
            SetEntityState, self.ros["set_entity_state_service"])
        self.hidden_z = float(self.config["hidden_z_m"])
        self.arrowhead_length_m = float(self.config["arrowhead_length_m"])
        if not 0 < self.arrowhead_length_m < node.rules.arrow_length_m:
            raise ValueError("Arrowhead length must be shorter than the preview arrow")
        self.shaft_length_m = node.rules.arrow_length_m - self.arrowhead_length_m
        projection_limit = node.rules.max_ray_length_m
        self.projection_count = int(math.ceil(
            projection_limit / self.config["projection_segment_length_m"])) + 1
        self.models = {}
        self.pending = set()
        self.spawned = set()
        self.desired = {}
        self.state_versions = {}
        self.state_queue = []
        self.queued_states = set()
        self.state_inflight = None
        self.retry_after = {}
        self.warned_services = False
        self._declare_model(
            "pointit_sim_origin",
            f"<sphere><radius>{self.config['origin_sphere_radius_m']:.4f}</radius></sphere>")
        self._declare_model(
            "pointit_sim_target_disc",
            f"<cylinder><radius>{self.config['target_radius_m']:.4f}</radius>"
            f"<length>{self.config['target_thickness_m']:.4f}</length></cylinder>")
        self._declare_model(
            "pointit_sim_arrow_shaft",
            f"<cylinder><radius>{self.config['arrow_shaft_radius_m']:.4f}</radius>"
            f"<length>{self.shaft_length_m:.4f}</length></cylinder>")
        self._declare_model(
            "pointit_sim_arrow_head",
            f"<cone><radius>{self.config['arrowhead_radius_m']:.4f}</radius>"
            f"<length>{self.arrowhead_length_m:.4f}</length></cone>")
        for index in range(self.projection_count):
            self._declare_model(
                f"pointit_sim_projection_{index:02d}",
                f"<cylinder><radius>{self.config['projection_segment_radius_m']:.4f}</radius>"
                f"<length>{self.config['projection_segment_length_m'] * 1.03:.4f}</length></cylinder>")
        self.hide_projection()

    def _declare_model(self, name, geometry):
        self.models[name] = _sdf_visual_model(
            name, geometry, self.config["color"])
        self.desired[name] = ((0.0, 0.0, self.hidden_z), (0.0, 0.0, 0.0, 1.0))
        self.state_versions[name] = 0

    def ensure(self):
        spawn_ready = self.spawn.service_is_ready()
        set_state_ready = self.set_state.service_is_ready()
        if not spawn_ready or not set_state_ready:
            if not self.warned_services:
                self.node.get_logger().warning(
                    "Waiting for Gazebo visual services "
                    f"(spawn={spawn_ready}, set_entity_state={set_state_ready})")
                self.warned_services = True
            return
        if self.warned_services:
            self.node.get_logger().info("Gazebo visual services are ready")
        self.warned_services = False
        self._send_next_state()
        for name, xml in self.models.items():
            if (name in self.pending or name in self.spawned
                    or time.monotonic() < self.retry_after.get(name, 0.0)):
                continue
            request = SpawnEntity.Request()
            request.name = name
            request.xml = xml
            request.robot_namespace = ""
            request.reference_frame = self.ros["gazebo_reference_frame"]
            request.initial_pose.position.z = self.hidden_z
            request.initial_pose.orientation.w = 1.0
            self.pending.add(name)
            future = self.spawn.call_async(request)
            future.add_done_callback(
                lambda result, model_name=name: self._spawn_complete(result, model_name))
            return

    def _spawn_complete(self, future, name):
        self.pending.discard(name)
        error = future.exception()
        if error is not None:
            self.node.get_logger().error(
                f"Failed to spawn visual model {name}: {error}")
            self.retry_after[name] = (
                time.monotonic() + self.node.config["robot"]["spawn_retry_period_s"])
            return
        response = future.result()
        if not response.success:
            self.node.get_logger().error(
                f"Gazebo rejected visual model {name}: {response.status_message}")
            self.retry_after[name] = (
                time.monotonic() + self.node.config["robot"]["spawn_retry_period_s"])
            return
        self.spawned.add(name)
        self._apply(name)

    def _set_pose(self, name, xyz, quaternion):
        pose = (tuple(map(float, xyz)), tuple(map(float, quaternion)))
        if self.desired[name] == pose:
            return
        self.desired[name] = pose
        self.state_versions[name] += 1
        if name in self.spawned:
            self._apply(name)

    def _apply(self, name):
        if (name == (self.state_inflight or (None, None))[0]
                or name in self.queued_states):
            return
        self.state_queue.append(name)
        self.queued_states.add(name)
        self._send_next_state()

    def _send_next_state(self):
        if (self.state_inflight is not None or not self.state_queue
                or not self.set_state.service_is_ready()):
            return
        name = self.state_queue.pop(0)
        self.queued_states.discard(name)
        version = self.state_versions[name]
        xyz, quaternion = self.desired[name]
        request = SetEntityState.Request()
        request.state.name = name
        request.state.reference_frame = self.ros["gazebo_reference_frame"]
        request.state.pose.position.x = xyz[0]
        request.state.pose.position.y = xyz[1]
        request.state.pose.position.z = xyz[2]
        (request.state.pose.orientation.x, request.state.pose.orientation.y,
         request.state.pose.orientation.z, request.state.pose.orientation.w) = quaternion
        self.state_inflight = (name, version)
        future = self.set_state.call_async(request)
        future.add_done_callback(
            lambda result, model_name=name, pose_version=version:
            self._state_complete(result, model_name, pose_version))

    def _state_complete(self, future, name, version):
        self.state_inflight = None
        error = future.exception()
        if error is not None:
            self.node.get_logger().error(
                f"Failed to move visual model {name}: {error}")
        else:
            response = future.result()
            if not response.success:
                self.node.get_logger().error(
                    f"Gazebo failed to move visual model {name}")
        if self.state_versions[name] != version:
            self._apply(name)
        self._send_next_state()

    def _set_segment_line(self, prefix, count, segment_length_m, start, end):
        start_np, end_np = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        line = end_np - start_np
        length = float(np.linalg.norm(line))
        if length < 1e-5:
            self._hide_segments(prefix, count)
            return
        direction = line / length
        quaternion = quaternion_from_z_axis(direction)
        actual_count = min(count, int(math.ceil(length / segment_length_m)))
        step = length / actual_count
        for index in range(count):
            name = f"{prefix}{index:02d}"
            if index >= actual_count:
                self._hide(name)
                continue
            center = start_np + (index + 0.5) * step * direction
            self._set_pose(name, center, quaternion)

    def _hide(self, name):
        self._set_pose(name, (0.0, 0.0, self.hidden_z), (0.0, 0.0, 0.0, 1.0))

    def _hide_segments(self, prefix, count):
        for index in range(count):
            self._hide(f"{prefix}{index:02d}")

    def show_vector(self, vector):
        shaft_center, head_center, quaternion = arrow_component_poses(
            vector.origin_world, vector.arrow_tip_world,
            self.arrowhead_length_m)
        self._set_pose("pointit_sim_origin", vector.origin_world, (0.0, 0.0, 0.0, 1.0))
        self._set_pose("pointit_sim_arrow_shaft", shaft_center, quaternion)
        self._set_pose("pointit_sim_arrow_head", head_center, quaternion)
        self.hide_projection()

    def show_projection(self, vector, target_world):
        ground_offset = float(self.config["ground_offset_m"])
        center_z = ground_offset + self.config["target_thickness_m"] / 2.0
        self._set_pose(
            "pointit_sim_target_disc",
            (target_world[0], target_world[1], center_z),
            (0.0, 0.0, 0.0, 1.0))
        self._set_segment_line(
            "pointit_sim_projection_", self.projection_count,
            self.config["projection_segment_length_m"],
            (vector.origin_world[0], vector.origin_world[1], ground_offset),
            (target_world[0], target_world[1], ground_offset))

    def hide_projection(self):
        self._hide("pointit_sim_target_disc")
        self._hide_segments("pointit_sim_projection_", self.projection_count)


class VectorManager(Node):
    def __init__(self):
        super().__init__("pointit_vector_manager")
        self.declare_parameter("config_file", "")
        self.config = load_sim_config(self.get_parameter("config_file").value)
        self.ros_config = self.config["ros"]
        self.camera = camera_from_config(self.config)
        self.rules = vector_rules_from_config(self.config)
        map_root = Path(get_package_share_directory(self.config["map"]["package"]))
        self.map_path = map_root / self.config["map"]["path"]
        self.occupancy_map = FreeSpaceMap.from_yaml(
            str(self.map_path), self.config["map"]["clearance_m"])
        self.rng = np.random.default_rng(self.config["robot"]["random_seed"])
        self.state = SimulationStateMachine()
        self.state.begin_respawn()
        self.robot_pose = None
        self.vector = None
        self._model_speed = float("inf")
        self._robot_spawned = False
        self._spawn_inflight = False
        self._busy = True
        self._pending_pose = None
        self._settled_since = None
        self._spawn_retry_at = 0.0
        self._last_status = ""
        self.spawn_client = self.create_client(
            SpawnEntity, self.ros_config["spawn_entity_service"])
        self.set_state_client = self.create_client(
            SetEntityState, self.ros_config["set_entity_state_service"])
        self.initial_pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, self.ros_config["initial_pose_topic"], 10)
        self.goal_pub = self.create_publisher(
            PointStamped, self.ros_config["goal_topic"], 10)
        self.cancel_pub = self.create_publisher(
            Empty, self.ros_config["cancel_topic"], 10)
        self.status_pub = self.create_publisher(
            String, self.ros_config["status_topic"], 10)
        self.create_subscription(
            ModelStates, self.ros_config["model_states_topic"],
            self._model_states_callback, 10)
        self.create_subscription(
            String, self.ros_config["mover_status_topic"],
            self._mover_status_callback, 10)
        self.create_service(
            Trigger, self.ros_config["project_service"], self._project_callback)
        self.create_service(
            Trigger, self.ros_config["go_service"], self._go_callback)
        self.create_service(
            Trigger, self.ros_config["new_vector_service"], self._new_vector_callback)
        self.create_service(
            Trigger, self.ros_config["respawn_service"], self._respawn_callback)
        self.visuals = GazeboVisuals(self)
        self.create_timer(1.0 / self.ros_config["manager_rate_hz"], self._tick)
        self._publish_status("Waiting for Gazebo robot spawn")

    @property
    def nav2_enabled(self):
        return self.config["mover"]["mode"].lower() == "nav2"

    def _publish_status(self, text):
        message = String()
        message.data = f"{self.state.state.value}: {text}"
        self.status_pub.publish(message)
        self._last_status = message.data

    def _model_states_callback(self, message):
        try:
            index = message.name.index(self.config["robot"]["model_name"])
        except ValueError:
            self.robot_pose = None
            self._model_speed = float("inf")
            return
        pose = message.pose[index]
        twist = message.twist[index]
        self.robot_pose = RobotPose(
            float(pose.position.x), float(pose.position.y),
            _yaw_from_quaternion(pose.orientation))
        self._model_speed = math.hypot(
            float(twist.linear.x), float(twist.linear.y))

    def _tick(self):
        self.visuals.ensure()
        if not self._robot_spawned:
            self._try_spawn_robot()
            return
        if self._pending_pose is None or self.robot_pose is None:
            return
        if self._model_speed > self.config["robot"]["settle_speed_mps"]:
            self._settled_since = None
            return
        if self._settled_since is None:
            self._settled_since = self.get_clock().now().nanoseconds / 1e9
            return
        now = self.get_clock().now().nanoseconds / 1e9
        if now - self._settled_since < self.config["robot"]["settle_duration_s"]:
            return
        if self.nav2_enabled and not self._publish_initial_pose():
            self._publish_status("Waiting for Nav2 initial-pose subscriber")
            return
        try:
            self.vector = generate_pointing_vector(
                self.robot_pose, self.occupancy_map, self.camera,
                self.rules, self.rng)
        except VectorGenerationError as exc:
            self.get_logger().warning(
                f"Settled pose has no valid vector; selecting another pose: {exc}")
            self._respawn_to_valid_pose()
            return
        self._pending_pose = None
        self._settled_since = None
        self._busy = False
        self.state.new_vector()
        self.visuals.show_vector(self.vector)
        self._publish_status(
            f"Vector shown; target range {self.vector.target_range_m:.2f} m")

    def _sample_valid_pose(self):
        return sample_pose_and_vector(
            self.occupancy_map, self.camera, self.rules, self.rng,
            int(self.config["robot"]["random_pose_attempts"]))

    def _try_spawn_robot(self):
        if (self._spawn_inflight or time.monotonic() < self._spawn_retry_at
                or not self.spawn_client.service_is_ready()):
            return
        try:
            pose, vector = self._sample_valid_pose()
        except (VectorGenerationError, ValueError) as exc:
            self.get_logger().error(f"Cannot choose valid startup pose: {exc}")
            self._publish_status("failed: unable to sample a valid robot pose")
            self._spawn_retry_at = (
                time.monotonic() + self.config["robot"]["spawn_retry_period_s"])
            return
        model_path = Path(get_package_share_directory(
            self.config["robot"]["sdf_package"])) / self.config["robot"]["sdf_path"]
        from .model_overlay import overlay_waffle_model
        request = SpawnEntity.Request()
        request.name = self.config["robot"]["model_name"]
        request.xml = overlay_waffle_model(
            model_path.read_text(encoding="utf-8"), self.config["camera"])
        request.robot_namespace = ""
        request.reference_frame = self.ros_config["gazebo_reference_frame"]
        request.initial_pose.position.x = pose.x
        request.initial_pose.position.y = pose.y
        request.initial_pose.position.z = self.config["robot"]["base_height_m"]
        qx, qy, qz, qw = quaternion_for_yaw(pose.yaw)
        request.initial_pose.orientation.x = qx
        request.initial_pose.orientation.y = qy
        request.initial_pose.orientation.z = qz
        request.initial_pose.orientation.w = qw
        self._pending_pose = pose
        self._spawn_inflight = True
        future = self.spawn_client.call_async(request)
        future.add_done_callback(
            lambda result, sampled_pose=pose: self._spawn_complete(
                result, sampled_pose))

    def _spawn_complete(self, future, sampled_pose):
        self._spawn_inflight = False
        error = future.exception()
        if error is not None:
            self._pending_pose = None
            self.get_logger().error(f"Gazebo robot spawn call failed: {error}")
            self._publish_status("failed: Gazebo robot spawn service error")
            self._spawn_retry_at = (
                time.monotonic() + self.config["robot"]["spawn_retry_period_s"])
            return
        response = future.result()
        if not response.success:
            self._pending_pose = None
            self.get_logger().error(f"Gazebo refused robot spawn: {response.status_message}")
            self._publish_status(f"failed: {response.status_message}")
            self._spawn_retry_at = (
                time.monotonic() + self.config["robot"]["spawn_retry_period_s"])
            return
        self._robot_spawned = True
        self._pending_pose = sampled_pose
        self._settled_since = None
        self.get_logger().info(
            f"Spawned {self.config['robot']['model_name']} at "
            f"x={sampled_pose.x:.2f}, y={sampled_pose.y:.2f}")

    def _publish_initial_pose(self):
        if self.initial_pose_pub.get_subscription_count() == 0:
            return False
        message = PoseWithCovarianceStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.ros_config["map_frame"]
        message.pose.pose.position.x = self.robot_pose.x
        message.pose.pose.position.y = self.robot_pose.y
        qx, qy, qz, qw = quaternion_for_yaw(self.robot_pose.yaw)
        message.pose.pose.orientation.x = qx
        message.pose.pose.orientation.y = qy
        message.pose.pose.orientation.z = qz
        message.pose.pose.orientation.w = qw
        message.pose.covariance[0] = self.ros_config["initial_pose_variance_xy"]
        message.pose.covariance[7] = self.ros_config["initial_pose_variance_xy"]
        message.pose.covariance[35] = self.ros_config["initial_pose_variance_yaw"]
        self.initial_pose_pub.publish(message)
        return True

    def _schedule_set_pose(self, pose, vector):
        request = SetEntityState.Request()
        request.state.name = self.config["robot"]["model_name"]
        request.state.reference_frame = self.ros_config["gazebo_reference_frame"]
        request.state.pose.position.x = pose.x
        request.state.pose.position.y = pose.y
        request.state.pose.position.z = self.config["robot"]["base_height_m"]
        qx, qy, qz, qw = quaternion_for_yaw(pose.yaw)
        request.state.pose.orientation.x = qx
        request.state.pose.orientation.y = qy
        request.state.pose.orientation.z = qz
        request.state.pose.orientation.w = qw
        request.state.twist.linear.x = 0.0
        request.state.twist.linear.y = 0.0
        request.state.twist.linear.z = 0.0
        request.state.twist.angular.x = 0.0
        request.state.twist.angular.y = 0.0
        request.state.twist.angular.z = 0.0
        self._pending_pose = pose
        self._settled_since = None
        self._busy = True
        future = self.set_state_client.call_async(request)
        future.add_done_callback(
            lambda result, target=pose, candidate=vector:
            self._robot_state_complete(result, target, candidate))

    def _robot_state_complete(self, future, pose, vector):
        error = future.exception()
        if error is not None:
            self._pending_pose = None
            self._busy = False
            self.get_logger().error(f"Gazebo robot teleport failed: {error}")
            self._publish_status("failed: Gazebo teleport service error")
            return
        response = future.result()
        if not response.success:
            self._pending_pose = None
            self._busy = False
            self.get_logger().error("Gazebo rejected robot teleport")
            self._publish_status("failed: Gazebo rejected robot teleport")
            return
        self._pending_pose = pose
        self.vector = vector
        self._settled_since = None
        self.get_logger().info(
            f"Teleported robot to x={pose.x:.2f}, y={pose.y:.2f}; waiting for settle")

    def _respawn_to_valid_pose(self):
        if not self.set_state_client.service_is_ready():
            self._pending_pose = None
            self._busy = False
            self._publish_status("failed: Gazebo set-entity-state unavailable")
            return
        try:
            pose, vector = self._sample_valid_pose()
        except (VectorGenerationError, ValueError) as exc:
            self._pending_pose = None
            self._busy = False
            self.get_logger().error(f"Cannot find a valid respawn pose: {exc}")
            self._publish_status(f"failed: {exc}")
            return
        self.state.begin_respawn()
        self.vector = None
        self.visuals.hide_projection()
        self._schedule_set_pose(pose, vector)

    def _project_callback(self, _request, response):
        if self._busy or self.vector is None:
            response.success = False
            response.message = "Robot is not settled with a current vector"
            return response
        try:
            target_world = project_pointing_vector_to_ground(
                self.vector, self.rules)
        except VectorGenerationError as exc:
            response.success = False
            response.message = str(exc)
            self.get_logger().error(response.message)
            return response
        if not self.occupancy_map.is_safe(target_world[0], target_world[1]):
            response.success = False
            response.message = "Pointing ray intersects outside free maze floor"
            return response
        success, message = self.state.project(target_world)
        if not success:
            response.success = False
            response.message = message
            return response
        self.visuals.show_projection(self.vector, target_world)
        target_x, target_y = target_world[:2]
        response.success = True
        response.message = f"Projected x={target_x:.6f}, y={target_y:.6f}"
        self._publish_status(
            f"Projected x={target_x:.2f}, y={target_y:.2f}")
        return response

    def _go_callback(self, _request, response):
        success, message = self.state.go()
        if not success:
            response.success = False
            response.message = message
            return response
        if self.goal_pub.get_subscription_count() == 0:
            self.state.mover_status("failed")
            response.success = False
            response.message = "Mover is not subscribed to the goal topic"
            self._publish_status(f"failed: {response.message}")
            return response
        goal = PointStamped()
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.header.frame_id = self.ros_config["map_frame"]
        goal.point.x, goal.point.y, goal.point.z = self.state.projected_point
        self.goal_pub.publish(goal)
        response.success = True
        response.message = (
            f"Moving to x={goal.point.x:.2f}, y={goal.point.y:.2f}")
        self._publish_status(response.message)
        return response

    def _new_vector_callback(self, _request, response):
        if self._busy or self.robot_pose is None:
            response.success = False
            response.message = "Robot is not settled"
            return response
        try:
            vector = generate_pointing_vector(
                self.robot_pose, self.occupancy_map, self.camera,
                self.rules, self.rng)
        except VectorGenerationError as exc:
            response.success = False
            response.message = str(exc)
            self.get_logger().error(response.message)
            return response
        self.cancel_pub.publish(Empty())
        self.state.new_vector()
        self.vector = vector
        self.visuals.show_vector(vector)
        response.success = True
        response.message = "Generated a new vector and removed the projected circle"
        self._publish_status("New vector shown")
        return response

    def _respawn_callback(self, _request, response):
        if self._busy:
            response.success = False
            response.message = "Robot is already spawning or settling"
            return response
        if not self.set_state_client.service_is_ready():
            response.success = False
            response.message = "Gazebo set-entity-state service is unavailable"
            return response
        try:
            pose, vector = self._sample_valid_pose()
        except (VectorGenerationError, ValueError) as exc:
            response.success = False
            response.message = str(exc)
            self.get_logger().error(f"Respawn sampling failed: {exc}")
            self._publish_status(f"failed: {exc}")
            return response
        self.cancel_pub.publish(Empty())
        self.state.begin_respawn()
        self.vector = None
        self.visuals.hide_projection()
        self._schedule_set_pose(pose, vector)
        response.success = True
        response.message = (
            f"Respawning at x={pose.x:.2f}, y={pose.y:.2f}")
        self._publish_status(response.message)
        return response

    def _mover_status_callback(self, message):
        raw_status, _, details = message.data.partition(":")
        accepted, state_message = self.state.mover_status(raw_status)
        if not accepted:
            return
        if raw_status.strip().lower() == "arrived":
            self._publish_status("arrived")
        elif raw_status.strip().lower() == "failed":
            self._publish_status(f"failed: {details.strip() or state_message}")
        else:
            self._publish_status(details.strip() or state_message)


def main(args=None):
    rclpy.init(args=args)
    node = VectorManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
