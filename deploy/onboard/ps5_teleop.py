#!/usr/bin/env python3
"""DualSense teleop from local /joy or PC1 joystick datagrams."""
import argparse
import json
import socket
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import Float32

PROFILES = {
    "sdl2": dict(l1=9, r1=10, create=4, options=6, cross=0, circle=1, triangle=3, square=2, dpad_up=11, dpad_down=12),
    "evdev": dict(l1=4, r1=5, create=8, options=9, cross=0, circle=1, triangle=2, square=3, dpad_up=-1, dpad_down=-1),
}
# Rising button, required modifier, topic. First match wins.
ACTIONS = (
    ("options", "l1", "switch_mode"),
    ("options", None, "start_control"),
    ("cross", "l1", "walk_mode"),
    ("triangle", "l1", "dreamwaq_mode"),
    ("square", "l1", "duet_mode"),
    ("circle", "r1", "duet_arm_extend"),
    ("circle", None, "position_control"),
)
ESTOP = {"l1", "r1", "create"}
HEIGHT_TOPICS = ("duet_height", "duet_body_height")  # DuetState subscribes to the wired name.


class PS5TeleopNode(Node):
    def __init__(self, *, profile="sdl2", source="local", udp_port=19855, print_joy=False):
        super().__init__("ps5_teleop")
        self.print_joy = print_joy
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if source == "udp" else None
        self.buttons = {key: self.declare_parameter(f"btn_{key}", i).value for key, i in PROFILES[profile].items()}
        if self.sock:
            self.sock.bind(("", udp_port))
            self.sock.setblocking(False)
            self.create_timer(0.01, self._poll)
        else:
            self.create_subscription(Joy, "/joy", self._on_joy, 10)
        if print_joy:
            self.get_logger().info(f"PS5 {source} {profile} READ-ONLY")
            return

        defaults = dict(axis_vx=1, axis_vy=0, axis_wz=2 if profile == "sdl2" else 3, axis_dpad_y=7,
                        vx_scale=0.8, vy_scale=0.30, wz_scale=1.0, stick_deadzone=0.08,
                        joy_timeout_s=0.5, mode_debounce_s=0.08, duet_height_min=0.42,
                        duet_height_max=0.65, duet_height_default=0.65, duet_height_step=0.02)
        for key, value in defaults.items():
            setattr(self, key, self.declare_parameter(key, value).value)
        topics = {topic for _, _, topic in ACTIONS} | {"emergency_stop", *HEIGHT_TOPICS}
        self.pub = {topic: self.create_publisher(Float32, "/" + topic, 10) for topic in topics}
        self.velocity = self.create_publisher(Twist, "/cmd_vel", 1)
        self.joy = self.create_publisher(Joy, "/joy", 10) if self.sock else None
        self.last_joy_time = -float("inf")
        self.last_trigger = {}
        self.last_mode = None
        self.has_first_frame = False
        self.held = set()
        self.needs_rearm = True
        self.motion = None
        self.height, self.extended = self.duet_height_default, False
        self.create_timer(0.05, self._on_timer)
        self.get_logger().info(
            f"PS5 {source}/{profile} | Options=Default/Lie L1+Options=Lie/Stand Create or L1+R1+Create=E-STOP "
            "L1+X/Triangle/Square=Walk/DreamWaQ/DUET Circle=Stand R1+Circle=Arm D-pad=Height L1+sticks=Move")

    def _poll(self):
        for _ in range(64):  # Preserve short button edges without starving the watchdog.
            try:
                packet = json.loads(self.sock.recv(4096))
                axes, buttons = packet["axes"], packet["buttons"]
                if not isinstance(axes, list) or not isinstance(buttons, list):
                    continue
                if not all(type(x) in (float, int) and -1 <= x <= 1 for x in axes):
                    continue
                if not all(type(b) is int and b in (0, 1) for b in buttons):
                    continue
                msg = Joy(axes=list(map(float, axes)), buttons=buttons)
            except BlockingIOError:
                return
            except (ValueError, TypeError, KeyError, RecursionError):
                continue
            self._on_joy(msg)

    def _stop(self):
        if self.motion is not None:
            self.velocity.publish(Twist())
            self.motion = None

    def _watchdog(self, now):
        if now - self.last_joy_time > self.joy_timeout_s:
            self.needs_rearm = True
            self.has_first_frame = False
            self._stop()

    def _on_timer(self):
        self._watchdog(time.monotonic())
        if self.motion is not None:
            self.velocity.publish(self.motion)

    def _action(self, topic, now):
        if now - self.last_trigger.get(topic, -float("inf")) < self.mode_debounce_s:
            return
        self.last_trigger[topic] = now
        if topic == "duet_arm_extend":
            self.pub[topic].publish(Float32(data=float(not self.extended)))
            self.extended = not self.extended
        else:
            # RLControllerBase latches on positive and clears on zero (both QoS depths 10).
            self.pub[topic].publish(Float32(data=1.0))
            self.pub[topic].publish(Float32(data=0.0))
            if topic == "duet_mode" and self.last_mode != topic:
                self.height, self.extended = self.duet_height_default, False
            self.last_mode = topic
        self.get_logger().info(f"PS5 /{topic}")

    def _on_joy(self, msg):
        if self.print_joy:
            pressed = [i for i, b in enumerate(msg.buttons) if b]
            self.get_logger().info(f"buttons={pressed} axes={[round(x, 2) for x in msg.axes]}")
            return
        complete = all(self.buttons[k] < len(msg.buttons) for k in ESTOP) and len(msg.axes) > max(self.axis_vx, self.axis_vy, self.axis_wz)
        now = time.monotonic()
        self._watchdog(now)
        if complete:
            self.last_joy_time = now
            if self.joy:
                msg.header.stamp = self.get_clock().now().to_msg()
                self.joy.publish(msg)

        def axis(i):
            value = msg.axes[i] if 0 <= i < len(msg.axes) else 0.0
            return value if self.stick_deadzone <= abs(value) <= 1 else 0.0

        held = {key for key, i in self.buttons.items() if 0 <= i < len(msg.buttons) and msg.buttons[i]}
        if abs(axis(self.axis_dpad_y)) > 0.5:
            held.add("dpad_up" if axis(self.axis_dpad_y) > 0 else "dpad_down")
        previous, self.held = self.held, held
        rising = held - previous if self.has_first_frame else set()
        self.has_first_frame = complete
        if not complete or "create" in held:
            self.needs_rearm = True
            self._stop()
            if "create" in held - previous or (ESTOP <= held and not ESTOP <= previous):
                self.pub["emergency_stop"].publish(Float32(data=1.0))
                self.get_logger().warn("PS5 E-STOP -> DAMPING")
            return
        if "l1" not in held:
            self.needs_rearm = False
        if self.needs_rearm:
            return
        if "l1" in held and "r1" not in held:
            self.motion = Twist()
            self.motion.linear.x = axis(self.axis_vx) * self.vx_scale
            self.motion.linear.y = axis(self.axis_vy) * self.vy_scale
            self.motion.angular.z = axis(self.axis_wz) * self.wz_scale
            self.velocity.publish(self.motion)
        else:
            self._stop()
        for button, modifier, topic in ACTIONS:
            if button in rising and (modifier is None or modifier in held):
                self._action(topic, now)
                break
        step = ("dpad_up" in rising) - ("dpad_down" in rising)
        if step:
            height = round(self.height + step * self.duet_height_step, 3)
            self.height = max(self.duet_height_min, min(self.duet_height_max, height))
            for topic in HEIGHT_TOPICS:
                self.pub[topic].publish(Float32(data=self.height))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="sdl2")
    parser.add_argument("--source", choices=("udp", "local"), default="local")
    parser.add_argument("--udp-port", type=int, default=19855)
    parser.add_argument("--print-joy", action="store_true")
    args, ros_args = parser.parse_known_args(argv)
    rclpy.init(args=ros_args)
    node = PS5TeleopNode(**vars(args))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok() and not node.print_joy:
            node.velocity.publish(Twist())
        if node.sock:
            node.sock.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
