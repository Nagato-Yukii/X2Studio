#!/usr/bin/env python3
"""Lightweight ROS 2 GUI teleop for X2Studio FSM + velocity commands (Sim2Sim & Sim2Real)."""

from __future__ import annotations

import math
import signal
import sys
import tkinter as tk

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import Float32

POLICY_LIMITS = {
    "Walk": (1.0, 0.8, 0.30, 1.0),      # (vx_fwd, vx_back, vy, wz)
    "DreamWaQ": (0.8, 0.5, 0.35, 1.0),  # conservative deploy clamps from deploy_manifest.yaml
    "DUET": (0.8, 0.6, 0.30, 0.8),      # conservative deploy clamps from models/duet/deploy_manifest.yaml
}


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


class JoyInterface(Node):
    def __init__(self) -> None:
        super().__init__("x2studio_joy_interface")

        self.joy_pub = self.create_publisher(Joy, "joy", 10)
        self.cmd_vel_pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.start_control_pub = self.create_publisher(Float32, "start_control", 10)
        self.switch_mode_pub = self.create_publisher(Float32, "switch_mode", 10)
        self.walk_mode_pub = self.create_publisher(Float32, "walk_mode", 10)
        self.dreamwaq_mode_pub = self.create_publisher(Float32, "dreamwaq_mode", 10)
        self.duet_mode_pub = self.create_publisher(Float32, "duet_mode", 10)
        self.duet_height_pub = self.create_publisher(Float32, "duet_body_height", 10)
        self.duet_arm_extend_pub = self.create_publisher(Float32, "duet_arm_extend", 10)
        self.position_control_pub = self.create_publisher(Float32, "position_control", 10)
        self.emergency_stop_pub = self.create_publisher(Float32, "emergency_stop", 10)
        self.active_policy = "Walk"
        self.duet_arm_extended = False

        self.joy_msg = Joy()
        self.joy_msg.header.frame_id = "x2studio_joy_interface"
        self.joy_msg.axes = [0.0] * 8
        self.joy_msg.buttons = [0] * 8

        self.cmd_vel_msg = Twist()
        self.pressed_keys: set[str] = set()
        self.drag_vx = 0.0
        self.drag_vy = 0.0
        self.btn_wz = 0.0
        self.joystick_canvas = None
        self.joystick_handle = None
        self.joystick_center_x = 75
        self.joystick_center_y = 75
        self.joystick_radius = 60
        self.joystick_handle_size = 15

        self.setup_gui()
        self.create_timer(0.1, self.publish_joy)
        self.create_timer(0.05, self.publish_current_cmd_vel)
        signal.signal(signal.SIGINT, self.signal_handler)
        self.get_logger().info("X2Studio Joy interface started")

    def setup_gui(self) -> None:
        self.root = tk.Tk()
        self.root.title("X2Studio Control Interface")
        self.root.geometry("860x560")
        self.root.minsize(800, 520)
        self.root.configure(bg="#f4f6f8")

        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        tk.Label(
            self.root,
            text="X2Studio ROS 2 Control Interface",
            font=("Arial", 18, "bold"),
            bg="#f4f6f8",
            fg="#1e293b",
        ).grid(row=0, column=0, pady=16, sticky="ew")

        main_frame = tk.Frame(self.root, bg="#f4f6f8")
        main_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=10)
        main_frame.grid_rowconfigure(0, weight=1)
        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=1)

        left_frame = tk.Frame(main_frame, bg="#f4f6f8")
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        self.create_joystick(left_frame)

        right_frame = tk.Frame(main_frame, bg="#f4f6f8")
        right_frame.grid(row=0, column=1, sticky="nsew")
        self.create_buttons(right_frame)

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.bind_all("<KeyPress>", self.on_key_press)
        self.root.bind_all("<KeyRelease>", self.on_key_release)
        self.root.bind("<FocusOut>", self.on_focus_out)
        self.root.focus_set()

    def create_joystick(self, parent: tk.Frame) -> None:
        frame = tk.Frame(parent, bg="#f4f6f8")
        frame.pack(fill="both", expand=True, pady=10)

        tk.Label(frame, text="Velocity Command", font=("Arial", 13, "bold"), bg="#f4f6f8", fg="#1e293b").pack()

        canvas_size = 150
        canvas = tk.Canvas(frame, width=canvas_size, height=canvas_size, bg="white", relief="raised", bd=2)
        canvas.pack(pady=10)

        cx = cy = canvas_size // 2
        r = self.joystick_radius
        hs = self.joystick_handle_size
        canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill="#f5f5f5", outline="#cbd5e1")
        self.joystick_handle = canvas.create_oval(cx - hs, cy - hs, cx + hs, cy + hs, fill="#4CAF50", outline="#1e293b")
        self.joystick_canvas = canvas

        canvas.bind("<Button-1>", self.on_joystick_drag)
        canvas.bind("<B1-Motion>", self.on_joystick_drag)
        canvas.bind("<ButtonRelease-1>", self.on_joystick_release)

        tk.Label(
            frame,
            text="Keys: W/S vx  |  A/D strafe vy  |  Q/E turn wz  |  Space stop",
            bg="#f4f6f8",
            fg="#2563eb",
            font=("Arial", 10, "bold"),
        ).pack(pady=(4, 2))
        tk.Label(
            frame,
            text="Mouse Drag: Up/Down vx  |  Left/Right strafe vy",
            bg="#f4f6f8",
            fg="#475569",
            font=("Arial", 9),
        ).pack(pady=(0, 8))

        tk.Label(frame, text="Yaw Turn (wz):", bg="#f4f6f8", fg="#475569").pack()
        btn_row = tk.Frame(frame, bg="#f4f6f8")
        btn_row.pack(pady=4)
        tk.Button(btn_row, text="Turn L (+wz)", command=lambda: self.set_yaw(1.0), bg="#FF9800", fg="white", width=11).pack(side="left", padx=4)
        tk.Button(btn_row, text="Zero", command=lambda: self.set_yaw(0.0), bg="#64748b", fg="white", width=7).pack(side="left", padx=4)
        tk.Button(btn_row, text="Turn R (-wz)", command=lambda: self.set_yaw(-1.0), bg="#FF9800", fg="white", width=11).pack(side="left", padx=4)

        self.cmd_label = tk.Label(
            frame,
            text="Scale[Walk] vx: +0.00  vy: +0.00  wz: +0.00",
            font=("Courier", 11),
            bg="#f4f6f8",
            fg="#0f172a",
        )
        self.cmd_label.pack(pady=12)

    def create_buttons(self, parent: tk.Frame) -> None:
        frame = tk.Frame(parent, bg="#f4f6f8")
        frame.pack(fill="both", expand=True, pady=10)

        tk.Label(frame, text="FSM Controls", font=("Arial", 13, "bold"), bg="#f4f6f8", fg="#1e293b").pack(pady=(0, 10))

        buttons = [
            ("[1] Start / Stop Control\n(DEFAULT ↔ LIE)", 7, "#2e7d32"),
            ("[2] Mode Switch\n(LIE ↔ STAND)", 0, "#ef6c00"),
            ("[3] Enter Walk Mode\n(STAND / Hot-Switch)", 2, "#1565c0"),
            ("[4] Enter DreamWaQ\n(STAND / Hot-Switch)", 1, "#00838f"),
            ("[5] Enter DUET Mode\n(STAND / Hot-Switch)", 10, "#0277bd"),
            ("[6] Position Control\n(POLICY → STAND)", 3, "#6a1b9a"),
        ]

        grid = tk.Frame(frame, bg="#f4f6f8")
        grid.pack(fill="x", padx=8)
        grid.grid_columnconfigure(0, weight=1, uniform="col")
        grid.grid_columnconfigure(1, weight=1, uniform="col")

        for idx, (label, bid, color) in enumerate(buttons):
            btn = tk.Button(
                grid,
                text=label,
                bg=color,
                fg="white",
                font=("Arial", 10, "bold"),
                height=3,
                relief="raised",
                bd=2,
                command=lambda b=bid: self.pulse_button(b),
            )
            if idx == len(buttons) - 1 and len(buttons) % 2 == 1:
                btn.grid(row=idx // 2, column=0, columnspan=2, padx=8, pady=8, sticky="ew")
            else:
                btn.grid(row=idx // 2, column=idx % 2, padx=8, pady=8, sticky="ew")

        duet_frame = tk.LabelFrame(
            frame,
            text="DUET Upper-Body & Height Controls",
            font=("Arial", 10, "bold"),
            bg="#f4f6f8",
            fg="#1e293b",
            padx=8,
            pady=6,
        )
        duet_frame.pack(fill="x", padx=12, pady=(8, 4))

        self.duet_height_var = tk.DoubleVar(value=0.65)
        tk.Label(
            duet_frame,
            text="Body Height [R/F] (Stand 0.42–0.65 m | Walk 0.50–0.60 m):",
            bg="#f4f6f8",
            fg="#475569",
            font=("Arial", 9),
        ).pack(anchor="w")
        tk.Scale(
            duet_frame,
            from_=0.42,
            to=0.65,
            resolution=0.01,
            orient="horizontal",
            variable=self.duet_height_var,
            command=self.on_duet_height_change,
            bg="#f4f6f8",
            highlightthickness=0,
        ).pack(fill="x", pady=(0, 6))

        self.arm_extend_btn = tk.Button(
            duet_frame,
            text="[T] Extend Arms Flat (把手伸平): OFF",
            bg="#455a64",
            fg="white",
            font=("Arial", 10, "bold"),
            command=self.toggle_duet_arm_extend,
        )
        self.arm_extend_btn.pack(fill="x")

        tk.Button(
            frame,
            text="[Esc] EMERGENCY STOP (DAMPING)",
            bg="#c62828",
            fg="white",
            font=("Arial", 11, "bold"),
            height=2,
            command=self.trigger_emergency_stop,
        ).pack(fill="x", padx=16, pady=(12, 4))

    def on_duet_height_change(self, value: str) -> None:
        h = clamp(float(value), 0.42, 0.65)
        self.duet_height_pub.publish(Float32(data=h))

    def nudge_duet_height(self, delta: float) -> None:
        h = round(clamp(self.duet_height_var.get() + delta, 0.42, 0.65), 2)
        self.duet_height_var.set(h)
        self.duet_height_pub.publish(Float32(data=h))

    def toggle_duet_arm_extend(self) -> None:
        self.duet_arm_extended = not self.duet_arm_extended
        self.duet_arm_extend_pub.publish(Float32(data=1.0 if self.duet_arm_extended else 0.0))
        if self.duet_arm_extended:
            self.arm_extend_btn.config(text="[T] Extend Arms Flat (把手伸平): ON", bg="#2e7d32")
        else:
            self.arm_extend_btn.config(text="[T] Extend Arms Flat (把手伸平): OFF", bg="#455a64")
        self.get_logger().info(f"DUET arm extend -> {'ON' if self.duet_arm_extended else 'OFF'}")

    def pulse_button(self, button_id: int) -> None:
        pub_map = {
            7: ("/start_control", self.start_control_pub),
            0: ("/switch_mode", self.switch_mode_pub),
            2: ("/walk_mode", self.walk_mode_pub),
            1: ("/dreamwaq_mode", self.dreamwaq_mode_pub),
            10: ("/duet_mode", self.duet_mode_pub),
            3: ("/position_control", self.position_control_pub),
        }
        if button_id == 2:
            self.active_policy = "Walk"
            self.update_cmd_vel()
        elif button_id == 1:
            self.active_policy = "DreamWaQ"
            self.update_cmd_vel()
        elif button_id == 10:
            self.active_policy = "DUET"
            self.duet_arm_extended = False
            self.arm_extend_btn.config(text="[T] Extend Arms Flat (把手伸平): OFF", bg="#455a64")
            self.duet_height_var.set(0.65)
            self.update_cmd_vel()
        topic, pub = pub_map[button_id]
        pub.publish(Float32(data=1.0))
        pub.publish(Float32(data=0.0))
        self.get_logger().info(f"Triggered {topic}")

    def trigger_emergency_stop(self) -> None:
        self.stop_movement()
        self.emergency_stop_pub.publish(Float32(data=1.0))
        self.get_logger().warn("Triggered /emergency_stop")

    def set_yaw(self, value: float) -> None:
        self.btn_wz = clamp(value, -1.0, 1.0)
        self._sync_axes()

    def _sync_axes(self) -> None:
        key_vx = (1.0 if "w" in self.pressed_keys else 0.0) - (1.0 if "s" in self.pressed_keys else 0.0)
        key_vy = (1.0 if "a" in self.pressed_keys else 0.0) - (1.0 if "d" in self.pressed_keys else 0.0)
        key_wz = (1.0 if "q" in self.pressed_keys else 0.0) - (1.0 if "e" in self.pressed_keys else 0.0)
        self.joy_msg.axes[1] = clamp(key_vx + self.drag_vx, -1.0, 1.0)  # vx
        self.joy_msg.axes[3] = clamp(key_vy + self.drag_vy, -1.0, 1.0)  # vy (strafe)
        self.joy_msg.axes[0] = clamp(key_wz + self.btn_wz, -1.0, 1.0)   # wz (yaw)
        self.update_cmd_vel()

    def on_joystick_drag(self, event: tk.Event) -> None:
        dx = event.x - self.joystick_center_x
        dy = event.y - self.joystick_center_y
        dist = math.hypot(dx, dy)
        if dist > self.joystick_radius:
            dx = dx * self.joystick_radius / dist
            dy = dy * self.joystick_radius / dist
        hs = self.joystick_handle_size
        self.joystick_canvas.coords(
            self.joystick_handle,
            self.joystick_center_x + dx - hs,
            self.joystick_center_y + dy - hs,
            self.joystick_center_x + dx + hs,
            self.joystick_center_y + dy + hs,
        )
        self.drag_vx = -dy / self.joystick_radius  # up=+vx, down=-vx
        self.drag_vy = -dx / self.joystick_radius  # left=+vy, right=-vy
        self._sync_axes()

    def on_joystick_release(self, _event: tk.Event) -> None:
        self.drag_vx = 0.0
        self.drag_vy = 0.0
        hs = self.joystick_handle_size
        self.joystick_canvas.coords(
            self.joystick_handle,
            self.joystick_center_x - hs,
            self.joystick_center_y - hs,
            self.joystick_center_x + hs,
            self.joystick_center_y + hs,
        )
        self._sync_axes()

    def on_key_press(self, event: tk.Event) -> None:
        key = event.keysym.lower()
        if key == "space":
            self.stop_movement()
            return
        if key == "escape":
            self.trigger_emergency_stop()
            return
        if key in ("w", "a", "s", "d", "q", "e"):
            self.pressed_keys.add(key)
            self._sync_axes()
            return
        fsm_keys = {"1": 7, "2": 0, "3": 2, "4": 1, "5": 10, "6": 3}
        if key in fsm_keys:
            self.pulse_button(fsm_keys[key])
        elif key == "r":
            self.nudge_duet_height(0.02)
        elif key == "f":
            self.nudge_duet_height(-0.02)
        elif key == "t":
            self.toggle_duet_arm_extend()

    def on_key_release(self, event: tk.Event) -> None:
        key = event.keysym.lower()
        if key in self.pressed_keys:
            self.pressed_keys.discard(key)
            self._sync_axes()

    def on_focus_out(self, event: tk.Event) -> None:
        if event.widget is self.root and (
            self.pressed_keys or self.drag_vx != 0.0 or self.drag_vy != 0.0 or self.btn_wz != 0.0
        ):
            self.stop_movement()

    def stop_movement(self) -> None:
        self.pressed_keys.clear()
        self.drag_vx = 0.0
        self.drag_vy = 0.0
        self.btn_wz = 0.0
        if self.joystick_canvas is not None and self.joystick_handle is not None:
            hs = self.joystick_handle_size
            self.joystick_canvas.coords(
                self.joystick_handle,
                self.joystick_center_x - hs,
                self.joystick_center_y - hs,
                self.joystick_center_x + hs,
                self.joystick_center_y + hs,
            )
        self.joy_msg.axes[0] = 0.0
        self.joy_msg.axes[1] = 0.0
        self.joy_msg.axes[3] = 0.0
        self.update_cmd_vel()

    def update_cmd_vel(self) -> None:
        max_vx_fwd, max_vx_back, max_vy, max_wz = POLICY_LIMITS[self.active_policy]
        ax_vx = self.joy_msg.axes[1]
        vx = ax_vx * max_vx_fwd if ax_vx >= 0.0 else ax_vx * max_vx_back
        vy = clamp(self.joy_msg.axes[3] * max_vy, -max_vy, max_vy)
        wz = clamp(self.joy_msg.axes[0] * max_wz, -max_wz, max_wz)
        self.cmd_vel_msg.linear.x = vx
        self.cmd_vel_msg.linear.y = vy
        self.cmd_vel_msg.angular.z = wz
        self.cmd_vel_pub.publish(self.cmd_vel_msg)
        self.cmd_label.config(text=f"Scale[{self.active_policy}] vx: {vx:+.2f}  vy: {vy:+.2f}  wz: {wz:+.2f}")

    def publish_current_cmd_vel(self) -> None:
        if any(abs(self.joy_msg.axes[i]) > 1e-6 for i in (0, 1, 3)):
            self.update_cmd_vel()

    def publish_joy(self) -> None:
        self.joy_msg.header.stamp = self.get_clock().now().to_msg()
        self.joy_pub.publish(self.joy_msg)

    def signal_handler(self, _sig, _frame) -> None:
        self.on_closing()
        sys.exit(0)

    def on_closing(self) -> None:
        if rclpy.ok():
            self.cmd_vel_pub.publish(Twist())
        if self.root.winfo_exists():
            self.root.quit()
            self.root.destroy()
        if rclpy.ok():
            rclpy.shutdown()

    def run(self) -> None:
        def spin_ros() -> None:
            if rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.01)
            if self.root.winfo_exists():
                self.root.after(10, spin_ros)

        self.root.after(10, spin_ros)
        self.root.mainloop()


def main() -> None:
    rclpy.init()
    node = JoyInterface()
    try:
        node.run()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
