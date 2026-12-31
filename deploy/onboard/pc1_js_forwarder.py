#!/usr/bin/env python3
"""Forward Linux joystick events and idle heartbeats from PC1 to PC2."""
import argparse
import fcntl
import json
import select
import socket
import struct
import time
from contextlib import suppress
from itertools import groupby


def forward(js, sock, args):
    # JSIOCGAXES / JSIOCGBUTTONS from linux/joystick.h
    axes = [0.0] * max(8, fcntl.ioctl(js, 0x80016A11, b"\0")[0])
    buttons = [0] * max(16, fcntl.ioctl(js, 0x80016A12, b"\0")[0])
    period = 1 / max(1, args.rate)

    def send():
        packet = json.dumps({"axes": axes, "buttons": buttons}).encode()
        sock.sendto(packet, (args.target_ip, args.target_port))

    print(f"[PC1] {args.device} -> {args.target_ip}:{args.target_port}", flush=True)
    while True:
        if not select.select([js], [], [], period)[0]:
            send()
            continue
        data = js.read(4096)
        if not data or len(data) % 8:
            raise OSError("joystick disconnected")
        # Apply simultaneous modifiers before sending the button they qualify.
        for _, frame in groupby(struct.iter_unpack("<IhBB", data), key=lambda event: event[0]):
            for _, value, kind, index in frame:
                if kind & 0x7F == 1:
                    buttons[index] = int(bool(value))
                elif kind & 0x7F == 2:
                    axes[index] = min(1.0, -value / 32767.0)  # ROS left/up positive
            send()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="/dev/input/js0")
    parser.add_argument("--target-ip", default="10.0.1.41")
    parser.add_argument("--target-port", type=int, default=19855)
    parser.add_argument("--rate", type=float, default=20.0)
    args = parser.parse_args()
    with suppress(KeyboardInterrupt), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        while True:
            try:
                with open(args.device, "rb", buffering=0) as js:
                    forward(js, sock, args)
            except OSError:
                time.sleep(1)


if __name__ == "__main__":
    main()
