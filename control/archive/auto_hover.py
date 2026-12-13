# -*- coding: utf-8 -*-
"""实验用：给定两台相机像素，三角化 -> 悬停 -> LED 复核 -> 返回。

不需要鼠标点选，用于自动验证映射/到位精度。
"""

import argparse
import json
import os
import time

import numpy as np

from pymycobot.mycobot280 import MyCobot280

from calibration import CameraModel, detect_led_center
from serial_port import find_arm_port
from stereo import triangulate


HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def read_coords(mc):
    c = mc.get_coords()
    if isinstance(c, (list, tuple)) and len(c) == 6 and c[0] != -1:
        return [float(v) for v in c]
    return None


def read_angles(mc):
    a = mc.get_angles()
    if isinstance(a, (list, tuple)) and len(a) == 6 and a[0] != -1:
        return [float(v) for v in a]
    return None


def wait_angles(mc, target, tol=3.0, timeout=20.0, poll=0.25):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        a = read_angles(mc)
        if a is not None:
            last = a
            if max(abs(a[i] - target[i]) for i in range(6)) <= tol:
                return True, last
        time.sleep(poll)
    return False, last


def open_camera(index, width, height):
    import cv2
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(20):
        cap.read()
        time.sleep(0.02)
    return cap


def scaled_min_area(width, height):
    scale = min(float(width) / 1280.0, float(height) / 720.0)
    return max(150, int(round(2500.0 * scale * scale)))


def measure_led(cam0, cam1, width, height, model0, model1):
    min_area = scaled_min_area(width, height)
    leds = []
    for idx in (cam0, cam1):
        cap = open_camera(idx, width, height)
        if cap is None:
            return None
        led = None
        for _ in range(3):
            cap.read()
            time.sleep(0.01)
            ok, f = cap.read()
            if ok and f is not None:
                led = detect_led_center(f, min_area=min_area)
            if led is not None:
                break
            time.sleep(0.1)
        cap.release()
        leds.append(led)
    if leds[0] is None or leds[1] is None:
        return None
    return triangulate(model0, (leds[0]["u"], leds[0]["v"]),
                       model1, (leds[1]["u"], leds[1]["v"]))


def main():
    parser = argparse.ArgumentParser(description="自动悬停实验")
    parser.add_argument("--pixels", type=float, nargs=4, required=True,
                        metavar=("U0", "V0", "U1", "V1"))
    parser.add_argument("--model0", default=os.path.join(DATA_DIR, "dual_cam0.json"))
    parser.add_argument("--model1", default=os.path.join(DATA_DIR, "dual_cam1.json"))
    parser.add_argument("--port", default=find_arm_port() or "COM7")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--hover-z", type=float, default=180.0)
    parser.add_argument("--tool-dx", type=float, default=None)
    parser.add_argument("--tool-dy", type=float, default=None)
    parser.add_argument("--tool-xy", default=os.path.join(DATA_DIR, "tool_xy.json"))
    parser.add_argument("--no-led-check", action="store_true")
    parser.add_argument("--no-return", action="store_true")
    args = parser.parse_args()

    model0 = CameraModel.load(args.model0)
    model1 = CameraModel.load(args.model1)
    cam0 = model0.camera_index
    cam1 = model1.camera_index
    width = int(model0.image_width)
    height = int(model0.image_height)
    if cam0 is None or cam1 is None:
        print("[X] 模型里没有相机 index")
        return 2

    p0 = (args.pixels[0], args.pixels[1])
    p1 = (args.pixels[2], args.pixels[3])
    q, gap, angle = triangulate(model0, p0, model1, p1)
    ori = model0.orientation
    if ori is None:
        print("[X] 模型没有标定姿态")
        return 2
    ori = [float(v) for v in ori]
    tool_dx, tool_dy = 0.0, 0.0
    if args.tool_dx is not None:
        tool_dx = float(args.tool_dx)
    if args.tool_dy is not None:
        tool_dy = float(args.tool_dy)
    if args.tool_dx is None and args.tool_dy is None and os.path.exists(args.tool_xy):
        try:
            with open(args.tool_xy, encoding="utf-8") as f:
                td = json.load(f)
            tool_dx = float(td.get("dx", 0.0))
            tool_dy = float(td.get("dy", 0.0))
            tool_ori = td.get("orientation")
            if isinstance(tool_ori, (list, tuple)) and len(tool_ori) == 3:
                ori = [float(v) for v in tool_ori]
        except Exception as e:
            print(f"[!] 读取 tool_xy 失败: {e}")
    target = [float(q[0]) - tool_dx, float(q[1]) - tool_dy,
              float(args.hover_z)] + [float(v) for v in ori]

    print(f"pixels: cam0={p0} cam1={p1}")
    print(f"Q=({q[0]:.2f},{q[1]:.2f},{q[2]:.2f}) gap={gap:.2f} angle={angle:.1f}")
    print(f"target: {[round(v, 1) for v in target]}")

    mc = MyCobot280(args.port, args.baud, timeout=0.5)
    time.sleep(0.5)
    try:
        start_angles = read_angles(mc)
        cur = read_coords(mc)
        if start_angles is None or cur is None:
            print("[X] 读不到机械臂状态")
            return 2
        print("start coords:", [round(v, 1) for v in cur])
        try:
            mc.set_color(0, 0, 255)
            time.sleep(0.3)
        except Exception:
            pass

        ik = mc.solve_inv_kinematics(target, start_angles)
        if (not isinstance(ik, (list, tuple)) or len(ik) != 6
                or any(float(v) == -1 for v in ik)):
            print(f"[X] IK 无解: {ik!r}")
            return 3
        ik = [float(v) for v in ik]
        print("ik:", [round(v, 1) for v in ik])
        mc.send_angles(ik, 15, _async=True)
        ok, _ = wait_angles(mc, ik, timeout=20.0)
        actual = read_coords(mc)
        print(f"reached={ok} actual={None if actual is None else [round(v,1) for v in actual]}")

        if not args.no_led_check:
            measured = measure_led(cam0, cam1, width, height, model0, model1)
            if measured is None:
                print("[!] 悬停后 LED 不可见")
            else:
                q_led, led_gap, led_angle = measured
                ex = q_led[0] - target[0]
                ey = q_led[1] - target[1]
                print(f"LED actual=({q_led[0]:.2f},{q_led[1]:.2f},{q_led[2]:.2f}) "
                      f"err=({ex:+.2f},{ey:+.2f})mm gap={led_gap:.2f} angle={led_angle:.1f}")
                if abs(ex) > 2.0 or abs(ey) > 2.0:
                    target[0] -= ex
                    target[1] -= ey
                    a2 = read_angles(mc)
                    ik2 = mc.solve_inv_kinematics(target, a2) if a2 else None
                    if (isinstance(ik2, (list, tuple)) and len(ik2) == 6
                            and all(float(v) != -1 for v in ik2)):
                        before = read_coords(mc)
                        mc.send_angles([float(v) for v in ik2], 15, _async=True)
                        wait_angles(mc, [float(v) for v in ik2], tol=0.5,
                                    timeout=15.0)
                        time.sleep(0.8)
                        after = read_coords(mc)
                        print("correction move: "
                              f"{None if before is None else [round(v,1) for v in before[:2]]}"
                              " -> "
                              f"{None if after is None else [round(v,1) for v in after[:2]]}")
                        print("corrected target:", [round(v, 1) for v in target])
                        measured2 = measure_led(cam0, cam1, width, height,
                                                model0, model1)
                        if measured2 is not None:
                            q2, g2, a2v = measured2
                            print(f"LED after correction: ({q2[0]:.2f},{q2[1]:.2f}) "
                                  f"err=({q2[0]-target[0]:+.2f},{q2[1]-target[1]:+.2f}) "
                                  f"gap={g2:.2f} angle={a2v:.1f}")

        if not args.no_return:
            print("returning to start angles ...")
            mc.send_angles(start_angles, 15, _async=True)
            wait_angles(mc, start_angles, timeout=20.0)
            print("returned:", read_coords(mc))
    finally:
        mc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
