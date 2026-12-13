# -*- coding: utf-8 -*-
"""工具偏移标定：从人工对准位算出 tool = 参照点 Q - 法兰XY，写入 data/tool_xy.json。

原理
----
相机三角化已经知道参照点在世界里的位置 Q；人工对准提供的是“吸盘尖此刻在
法兰的哪一侧”。两者相减就得到尖端相对法兰的横向偏移 tool。换臂/换泵/改腕部
姿态后重做一次即可，平时抓取不需要手动对准。

使用流程
--------
1. 先运行 keyboard_teleop.py：
   - 默认（--ref aruco）：把吸盘尖对到板子上 ArUco 标记的中心；
   - 或 --ref cube：把吸盘尖对到红色物块中心；
   末端尽量竖直，保持不动后关闭键盘控制窗口（释放串口）。
2. 运行 python calibrate_tool.py            # 默认 ArUco 参照
   或   python calibrate_tool.py --ref cube   # 用红块参照

脚本做的事
----------
1. 等机械臂停稳，记录当前法兰位姿（即人工对准位姿）和两台相机里 LED 的位置；
2. 竖直抬起，再横移到一个两台相机都能看到参照点的位置；
3. 三角化参照点 Q，计算 tool = Q - 法兰；
4. 写入 dx/dy/orientation/led_xy，停在横移位置（可直接接着跑 e2e_pick_test.py）。

注意
----
偏移和姿态绑定：换臂、重装泵、改变腕部姿态后都要重做。
竖直方向的接触常数 K 由 e2e_pick_test.py 每次接触时打印，不在本脚本里。
"""

import argparse
import json
import os
import time

import cv2

from pymycobot.mycobot280 import MyCobot280

from calibration import CameraModel, detect_aruco_markers, detect_led_center
from red_block import detect_red_block
from serial_port import find_arm_port
from stereo import triangulate

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
TOOL_PATH = os.path.join(DATA_DIR, "tool_xy.json")

# 横移停放候选点：都为实测两台相机能看到板子中心区域的位置
PARK_CANDIDATES = [
    (200.0, -120.0, 160.0),
    (150.0, -80.0, 160.0),
    (260.0, -100.0, 170.0),
    (150.0, 60.0, 160.0),
    (270.0, 50.0, 180.0),
]


def read_coords(mc):
    c = mc.get_coords()
    if isinstance(c, (list, tuple)) and len(c) == 6 and c[0] != -1:
        return [float(v) for v in c]
    return None


def read_stable_coords(mc, settle=0.6, tol=0.5, tries=8):
    """等机械臂停稳再读位姿（关闭键盘窗口时可能还有残余运动）。"""
    last = None
    for _ in range(tries):
        c = read_coords(mc)
        if c is not None:
            if last is not None and max(abs(c[i] - last[i]) for i in range(3)) <= tol:
                return c
            last = c
        time.sleep(settle)
    return last


def read_angles(mc):
    a = mc.get_angles()
    if isinstance(a, (list, tuple)) and len(a) == 6 and a[0] != -1:
        return [float(v) for v in a]
    return None


def wait_angles(mc, target, tol=1.0, timeout=20.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        a = read_angles(mc)
        if a is not None and max(abs(a[i] - target[i]) for i in range(6)) <= tol:
            return True
        time.sleep(0.2)
    return False


def open_camera(index, width, height):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(15):
        cap.read()
        time.sleep(0.02)
    return cap


def grab_pair(model0, model1):
    """两台相机各抓一帧，返回 [frame0, frame1] 或 None。"""
    frames = []
    for m in (model0, model1):
        cap = open_camera(m.camera_index, int(m.image_width), int(m.image_height))
        if cap is None:
            return None
        frame = None
        for _ in range(4):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
                break
            time.sleep(0.1)
        cap.release()
        if frame is None:
            return None
        frames.append(frame)
    return frames


def measure_reference(ref, model0, model1, frames, near_xy):
    """在两张图里找参照点并三角化，返回 (Q, gap, 描述) 或 None。

    aruco 模式：两台相机都看到的标记里，选离人工对准法兰最近的那个（按 ID 配对）。
    cube  模式：两台相机各取最大红块中心。
    """
    f0, f1 = frames
    if ref == "cube":
        r0 = detect_red_block(f0)
        r1 = detect_red_block(f1)
        if r0 is None or r1 is None:
            return None
        q, gap, _ = triangulate(model0, (r0["u"], r0["v"]),
                                model1, (r1["u"], r1["v"]))
        return q, gap, f"红块 area={r0['area']}/{r1['area']}"

    m0 = {m["id"]: m["center"] for m in detect_aruco_markers(f0)}
    m1 = {m["id"]: m["center"] for m in detect_aruco_markers(f1)}
    common = sorted(set(m0) & set(m1))
    if not common:
        return None
    best = None
    for mid in common:
        q, gap, _ = triangulate(model0, m0[mid], model1, m1[mid])
        d = ((q[0] - near_xy[0]) ** 2 + (q[1] - near_xy[1]) ** 2) ** 0.5
        if best is None or d < best[0]:
            best = (d, mid, q, gap)
    _, mid, q, gap = best
    return q, gap, f"ArUco id={mid}"


def move_to(mc, xyz, ori, speed=15, timeout=20.0):
    angles = read_angles(mc)
    if angles is None:
        return None
    target = [float(xyz[0]), float(xyz[1]), float(xyz[2])] + [float(v) for v in ori]
    ik = mc.solve_inv_kinematics(target, angles)
    if (not isinstance(ik, (list, tuple)) or len(ik) != 6
            or any(float(v) == -1 for v in ik)):
        return None
    ik = [float(v) for v in ik]
    mc.send_angles(ik, speed, _async=True)
    wait_angles(mc, ik, tol=1.0, timeout=timeout)
    return read_coords(mc)


def main():
    parser = argparse.ArgumentParser(description="工具偏移标定")
    parser.add_argument("--ref", choices=["aruco", "cube"], default="aruco",
                        help="参照物：aruco=板子上的标记（默认，推荐）；cube=红色物块")
    args = parser.parse_args()

    model0 = CameraModel.load(os.path.join(DATA_DIR, "dual_cam0.json"))
    model1 = CameraModel.load(os.path.join(DATA_DIR, "dual_cam1.json"))

    mc = MyCobot280(find_arm_port() or "COM7", 115200, timeout=0.5)
    time.sleep(0.5)
    try:
        coords = read_stable_coords(mc)
    finally:
        mc.close()
    if coords is None:
        print("[X] 读不到机械臂位姿（串口被占用？先关闭键盘控制窗口）")
        return 2
    flange = [float(v) for v in coords]
    ori = flange[3:6]
    print("人工对准法兰:", [round(v, 2) for v in flange])
    print(f"参照物: {'ArUco 标记' if args.ref == 'aruco' else '红色物块'}")

    frames = grab_pair(model0, model1)
    if frames is None:
        print("[X] 打不开相机")
        return 2
    led0 = detect_led_center(frames[0], min_area=625)
    led1 = detect_led_center(frames[1], min_area=625)
    if led0 is None or led1 is None:
        print("[X] 两台相机没有同时检测到 LED，检查相机和机械臂上电状态")
        return 2
    q_led, led_gap, _ = triangulate(model0, (led0["u"], led0["v"]),
                                    model1, (led1["u"], led1["v"]))
    print(f"LED: ({q_led[0]:.2f},{q_led[1]:.2f},{q_led[2]:.2f}) gap={led_gap:.2f}")

    # 抬起来、横移出视野，再测参照点
    mc = MyCobot280(find_arm_port() or "COM7", 115200, timeout=0.5)
    time.sleep(0.5)
    found = None
    try:
        up = move_to(mc, [flange[0], flange[1], 250.0], ori)
        if up is None:
            up = move_to(mc, [flange[0], flange[1], 220.0], ori)
        print("抬起:", None if up is None else [round(v, 1) for v in up])
        if up is None:
            print("[X] 竖直抬升 IK 无解，先手动把臂调高一点再试")
            return 3
        for tgt in PARK_CANDIDATES:
            moved = move_to(mc, tgt, ori)
            if moved is None:
                print(f"  {tgt} IK 无解，换下一个")
                continue
            time.sleep(0.5)
            frames = grab_pair(model0, model1)
            if frames is None:
                continue
            measured = measure_reference(args.ref, model0, model1, frames,
                                         (flange[0], flange[1]))
            print(f"  停放{[round(v, 1) for v in moved]}: "
                  f"{'看得到参照点' if measured else '看不到参照点'}")
            if measured is not None:
                found = measured
                break
        if found is None:
            print("[X] 找不到两台相机都能看到参照点的停放位置")
            return 3
        q_ref, ref_gap, desc = found
        print(f"参照点 {desc}: ({q_ref[0]:.2f},{q_ref[1]:.2f},{q_ref[2]:.2f}) "
              f"gap={ref_gap:.2f}")
    finally:
        mc.close()

    tool_dx = q_ref[0] - flange[0]
    tool_dy = q_ref[1] - flange[1]
    print(f"tool = Q - 法兰 = ({tool_dx:+.2f}, {tool_dy:+.2f})mm")
    print(f"姿态 orientation = {[round(v, 2) for v in ori]}")

    data = {
        "dx": round(float(tool_dx), 2),
        "dy": round(float(tool_dy), 2),
        "orientation": [round(float(v), 2) for v in ori],
        "led_xy": [round(float(q_led[0]), 2), round(float(q_led[1]), 2)],
        "ref": args.ref,
        "note": (f"{time.strftime('%Y-%m-%d %H:%M')} calibrate_tool.py --ref {args.ref}："
                 f"法兰({flange[0]:.1f},{flange[1]:.1f},{flange[2]:.1f})，"
                 f"参照点({q_ref[0]:.1f},{q_ref[1]:.1f})，tool=Q-flange；"
                 f"orientation 为对准姿态，必须配套使用。"),
    }
    with open(TOOL_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"已写入 {TOOL_PATH}")
    print("接着运行: python e2e_pick_test.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
