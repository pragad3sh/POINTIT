"""Ground-truth point-to-point mover for PointIt Sim."""

import math
import time

from action_msgs.msg import GoalStatus
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty, String

from pointit.core.simulation import RobotPose, quaternion_for_yaw

from .simulation_common import load_sim_config
from .vector_manager import _yaw_from_quaternion


def _wrapped_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class Mover(Node):
    def __init__(self):
        super().__init__("pointit_mover")
        self.declare_parameter("config_file", "")
        self.config = load_sim_config(self.get_parameter("config_file").value)
        self.ros = self.config["ros"]
        self.settings = self.config["mover"]
        self.robot_pose = None
        self.scan_ranges = None
        self.scan_angle_min = 0.0
        self.scan_angle_increment = 0.0
        self.scan_received_at = None
        self.goal = None
        self.goal_started_at = None
        self.nav2_goal_handle = None
        self._nav2_generation = 0
        self._status_pub = self.create_publisher(
            String, self.ros["mover_status_topic"], 10)
        self._cmd_pub = self.create_publisher(
            Twist, self.ros["cmd_vel_topic"], 10)
        self.create_subscription(
            ModelStates, self.ros["model_states_topic"],
            self._model_states_callback, 10)
        self.create_subscription(
            LaserScan, self.ros["scan_topic"], self._scan_callback, 10)
        self.create_subscription(
            PointStamped, self.ros["goal_topic"], self._goal_callback, 10)
        self.create_subscription(
            Empty, self.ros["cancel_topic"], self._cancel_callback, 10)
        self.nav2_client = None
        if self.settings["mode"].lower() == "nav2":
            self.nav2_client = ActionClient(
                self, NavigateToPose, self.settings["nav2_action_name"])
        self.create_timer(1.0 / float(self.settings["control_rate_hz"]), self._tick)
        self.get_logger().info(
            f"PointIt mover ready in {self.settings['mode']} mode")

    def _model_states_callback(self, message):
        try:
            index = message.name.index(self.config["robot"]["model_name"])
        except ValueError:
            self.robot_pose = None
            return
        pose = message.pose[index]
        self.robot_pose = RobotPose(
            float(pose.position.x), float(pose.position.y),
            _yaw_from_quaternion(pose.orientation))

    def _scan_callback(self, message):
        self.scan_ranges = tuple(message.ranges)
        self.scan_angle_min = float(message.angle_min)
        self.scan_angle_increment = float(message.angle_increment)
        self.scan_range_min = float(message.range_min)
        self.scan_range_max = float(message.range_max)
        self.scan_received_at = time.monotonic()

    def _goal_callback(self, message):
        if message.header.frame_id != self.ros["map_frame"]:
            self.get_logger().error(
                f"Rejected goal in unexpected frame {message.header.frame_id!r}")
            self._publish_status("failed: unexpected goal frame")
            return
        values = (message.point.x, message.point.y)
        if not all(math.isfinite(value) for value in values):
            self._publish_status("failed: goal coordinates are not finite")
            return
        self.goal = (float(values[0]), float(values[1]))
        self.goal_started_at = time.monotonic()
        self._publish_status("moving")
        if self.nav2_client is not None:
            self._send_nav2_goal()

    def _send_nav2_goal(self):
        if not self.nav2_client.server_is_ready():
            self._finish("failed", "Nav2 action server is unavailable")
            return
        yaw = 0.0
        if self.robot_pose is not None:
            yaw = math.atan2(
                self.goal[1] - self.robot_pose.y,
                self.goal[0] - self.robot_pose.x)
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = self.ros["map_frame"]
        pose.pose.position.x, pose.pose.position.y = self.goal
        qx, qy, qz, qw = quaternion_for_yaw(yaw)
        pose.pose.orientation.x, pose.pose.orientation.y = qx, qy
        pose.pose.orientation.z, pose.pose.orientation.w = qz, qw
        request = NavigateToPose.Goal()
        request.pose = pose
        self._nav2_generation += 1
        generation = self._nav2_generation
        future = self.nav2_client.send_goal_async(request)
        future.add_done_callback(
            lambda result, token=generation: self._nav2_goal_response(result, token))

    def _nav2_goal_response(self, future, generation):
        if generation != self._nav2_generation or self.goal is None:
            return
        error = future.exception()
        if error is not None:
            self._finish("failed", f"Nav2 goal request failed: {error}")
            return
        handle = future.result()
        if not handle.accepted:
            self._finish("failed", "Nav2 rejected the goal")
            return
        self.nav2_goal_handle = handle
        result = handle.get_result_async()
        result.add_done_callback(
            lambda completed, token=generation: self._nav2_result(completed, token))

    def _nav2_result(self, future, generation):
        if generation != self._nav2_generation or self.goal is None:
            return
        error = future.exception()
        if error is not None:
            self._finish("failed", f"Nav2 result failed: {error}")
            return
        result = future.result()
        if result.status != GoalStatus.STATUS_SUCCEEDED:
            self._finish("failed", f"Nav2 ended with status {result.status}")
            return
        if self.robot_pose is None:
            self._finish("failed", "Ground-truth robot pose unavailable at Nav2 arrival")
            return
        distance = math.hypot(
            self.goal[0] - self.robot_pose.x, self.goal[1] - self.robot_pose.y)
        if distance > self.settings["goal_tolerance_m"]:
            self._finish(
                "failed", f"Nav2 stopped {distance:.2f} m from target")
        else:
            self._finish("arrived", f"arrived {distance:.2f} m from target")

    def _cancel_callback(self, _message):
        if self.nav2_goal_handle is not None:
            self.nav2_goal_handle.cancel_goal_async()
        self._nav2_generation += 1
        self.nav2_goal_handle = None
        self.goal = None
        self.goal_started_at = None
        self._publish_zero_velocity()

    def _tick(self):
        if self.goal is None or self.nav2_client is not None:
            return
        now = time.monotonic()
        if self.goal_started_at is not None and (
                now - self.goal_started_at > self.settings["goal_timeout_s"]):
            self._finish("failed", "goal timed out")
            return
        if self.robot_pose is None:
            if self.goal_started_at is not None and (
                    now - self.goal_started_at > self.settings["scan_timeout_s"]):
                self._finish("failed", "Gazebo ground-truth pose is unavailable")
            return
        if self.scan_received_at is None or (
                now - self.scan_received_at > self.settings["scan_timeout_s"]):
            self._finish("failed", "LiDAR scan is unavailable or stale")
            return
        if self._front_obstacle_distance() < self.settings["obstacle_stop_distance_m"]:
            self._finish("failed", "LiDAR obstacle within stop distance")
            return

        dx, dy = self.goal[0] - self.robot_pose.x, self.goal[1] - self.robot_pose.y
        distance = math.hypot(dx, dy)
        if distance <= self.settings["goal_tolerance_m"]:
            self._finish("arrived", f"arrived {distance:.2f} m from target")
            return
        heading_error = _wrapped_angle(
            math.atan2(dy, dx) - self.robot_pose.yaw)
        command = Twist()
        if abs(heading_error) > self.settings["align_threshold_rad"]:
            command.angular.z = max(
                -self.settings["angular_speed_rps"],
                min(self.settings["angular_speed_rps"],
                    self.settings["turn_gain"] * heading_error))
        else:
            command.linear.x = min(
                self.settings["linear_speed_mps"], distance * 0.8)
            command.angular.z = max(
                -self.settings["angular_speed_rps"],
                min(self.settings["angular_speed_rps"],
                    self.settings["turn_gain"] * heading_error))
        self._cmd_pub.publish(command)

    def _front_obstacle_distance(self):
        front_half_angle = math.radians(self.settings["front_scan_angle_deg"])
        distances = []
        for index, distance in enumerate(self.scan_ranges or ()):
            angle = self.scan_angle_min + index * self.scan_angle_increment
            if abs(_wrapped_angle(angle)) > front_half_angle:
                continue
            if (math.isfinite(distance) and self.scan_range_min <= distance
                    <= self.scan_range_max):
                distances.append(distance)
        return min(distances, default=float("inf"))

    def _publish_zero_velocity(self):
        self._cmd_pub.publish(Twist())

    def _publish_status(self, status):
        message = String()
        message.data = status
        self._status_pub.publish(message)

    def _finish(self, status, details):
        self._publish_zero_velocity()
        self._publish_status(f"{status}: {details}")
        self.goal = None
        self.goal_started_at = None
        self.nav2_goal_handle = None
        self._nav2_generation += 1
        self.get_logger().info(f"PointIt goal {status}: {details}")


def main(args=None):
    rclpy.init(args=args)
    node = Mover()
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
