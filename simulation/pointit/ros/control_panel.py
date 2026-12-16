"""Tk control panel backed by PointIt Sim Trigger services."""

import queue
import threading

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_srvs.srv import Trigger
from std_msgs.msg import String

from pointit.core.simulation import SimulationState, PanelButtonHandler

from .simulation_common import load_sim_config


class ControlPanelNode(Node):
    def __init__(self):
        super().__init__("pointit_control_panel")
        self.declare_parameter("config_file", "")
        self.config = load_sim_config(self.get_parameter("config_file").value)
        self.ros = self.config["ros"]
        self.events = queue.Queue()
        self.state = SimulationState.RESPAWNING
        self.service_clients = {
            "project": self.create_client(Trigger, self.ros["project_service"]),
            "go": self.create_client(Trigger, self.ros["go_service"]),
            "new_vector": self.create_client(Trigger, self.ros["new_vector_service"]),
            "respawn": self.create_client(Trigger, self.ros["respawn_service"]),
        }
        self.handler = PanelButtonHandler(self._send_request)
        self.create_subscription(
            String, self.ros["status_topic"], self._status_callback, 10)

    def _send_request(self, action):
        client = self.service_clients[action]
        if not client.service_is_ready():
            return None
        request = Trigger.Request()
        future = client.call_async(request)
        future.add_done_callback(
            lambda result, button=action: self._response_callback(result, button))
        return future

    def _response_callback(self, future, action):
        error = future.exception()
        if error is not None:
            self.get_logger().error(
                f"Button {action} service call failed: {error}")
            self.events.put(("message", f"{action}: service error: {error}"))
            return
        response = future.result()
        self.events.put((
            "message",
            f"{action}: {response.message}" if response.success
            else f"{action} rejected: {response.message}",
        ))

    def _status_callback(self, message):
        state_name, _, text = message.data.partition(":")
        try:
            self.state = SimulationState(state_name.strip())
        except ValueError:
            self.get_logger().warning(
                f"Unknown vector-manager state in status {message.data!r}")
            return
        self.events.put(("status", self.state, text.strip()))

    def click(self, button):
        allowed, result = self.handler.click(button, self.state)
        if not allowed:
            self.events.put(("message", result))
            return
        if result is None:
            self.events.put(("message", f"{button}: service is not ready"))


class PointItSimPanel:
    def __init__(self, node):
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.node = node
        self.root = tk.Tk()
        self.root.title(self.node.config["panel"]["window_title"])
        self.root.resizable(False, False)
        self.status = tk.StringVar(value="Waiting for Gazebo")
        ttk.Label(self.root, textvariable=self.status, wraplength=320).grid(
            row=0, column=0, columnspan=2, padx=10, pady=10, sticky="w")
        buttons = (
            ("1  PROJECT", "project"),
            ("2  GO", "go"),
            ("3  NEW VECTOR", "new_vector"),
            ("4  RESPAWN", "respawn"),
        )
        self.go_button = None
        for index, (label, action) in enumerate(buttons):
            button = ttk.Button(
                self.root, text=label,
                command=lambda selected=action: self.node.click(selected))
            button.grid(row=1 + index // 2, column=index % 2, padx=8, pady=6,
                        sticky="ew")
            if action == "go":
                self.go_button = button
        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=1)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(
            int(self.node.config["panel"]["status_poll_ms"]), self._poll_events)

    def _poll_events(self):
        while True:
            try:
                event = self.node.events.get_nowait()
            except queue.Empty:
                break
            if event[0] == "status":
                _, state, text = event
                self.status.set(f"{state.value}: {text}")
                self.go_button.configure(
                    state="normal" if state == SimulationState.PROJECTED else "disabled")
            else:
                self.status.set(event[1])
        self.root.after(
            int(self.node.config["panel"]["status_poll_ms"]), self._poll_events)

    def close(self):
        self.root.quit()

    def run(self):
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            self.root.quit()
        finally:
            self.root.destroy()


def main(args=None):
    rclpy.init(args=args)
    node = ControlPanelNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin_ros():
        from rclpy.executors import ExternalShutdownException
        try:
            executor.spin()
        except ExternalShutdownException:
            return

    ros_thread = threading.Thread(target=spin_ros, daemon=True)
    ros_thread.start()
    panel = None
    try:
        panel = PointItSimPanel(node)
        panel.run()
    except KeyboardInterrupt:
        if panel is not None:
            panel.close()
    finally:
        executor.shutdown()
        ros_thread.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
