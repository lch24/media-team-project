# -*- coding: utf-8 -*-
"""双相机三角化定位：输入两台相机的同一个目标像素，输出法兰目标位姿。

用法:
    # 只看预测，不动机械臂
    python locate3d.py --pixels 684.2 445.7 531.4 513.7

    # 悬停到目标上方 100mm
    python locate3d.py --pixels ... --move --hover 100 --yes

    # 下探到目标点（软吸盘可以再给 -2 压紧）
    python locate3d.py --pixels ... --move --hover 0 --speed 8 --yes
    python locate3d.py --pixels ... --move --hover -2 --speed 8 --yes
"""

import argparse
import json
import os
import time

import cv2
import numpy as np

from pymycobot.mycobot280 import MyCobot280

from calibration import CameraModel, detect_aruco_markers
from stereo import apply_delta, triangulate


HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def wait_angles(mc, target, tol=3.0, timeout=20.0, poll=0.25):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        a = mc.get_angles()
        if isinstance(a, (list, tuple)) and len(a) == 6 and a[0] != -1:
            last = [float(v) for v in a]
            if max(abs(last[i] - target[i]) for i in range(6)) <= tol:
                return True, last
        time.sleep(poll)
    return False, last


def detect_marker_pair(cam0, cam1, width, height, marker_id):
    """两台相机各检测同一个 ArUco，返回 (p0, p1) 或 None。"""
    results = []
    for idx in (cam0, cam1):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(20):
            cap.read()
            time.sleep(0.02)
        found = None
        for _ in range(3):
            ok, f = cap.read()
            if ok and f is not None:
                for m in detect_aruco_markers(f):
                    if m["id"] == marker_id:
                        found = (float(m["center"][0]), float(m["center"][1]))
                        break
            if found is not None:
                break
            time.sleep(0.1)
        cap.release()
        results.append(found)
    if results[0] is None or results[1] is None:
        return None
    return results


def main():
    parser = argparse.ArgumentParser(description="双相机三角化定位")
    parser.add_argument("--model0", default=os.path.join(DATA_DIR, "dual_cam0.json"))
    parser.add_argument("--model1", default=os.path.join(DATA_DIR, "dual_cam1.json"))
    parser.add_argument("--offset", default=os.path.join(DATA_DIR, "tool_offset.json"))
    parser.add_argument("--pixels", type=float, nargs=4, default=None,
                        metavar=("U0", "V0", "U1", "V1"),
                        help="两台相机的目标像素；与 --marker-id 二选一")
    parser.add_argument("--marker-id", type=int, default=None,
                        help="用两台相机检测同一个 ArUco 的中心；"
                             "与 --pixels 二选一")
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--move", action="store_true", help="实际移动机械臂")
    parser.add_argument("--hover", type=float, default=100.0,
                        help="目标点上方高度；0=贴到目标点，负数=再压下去")
    parser.add_argument("--speed", type=int, default=15)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--hold", type=float, default=5.0)
    parser.add_argument("--stay", action="store_true", help="到位后不回起始位姿")
    parser.add_argument("--force", action="store_true",
                        help="姿态不一致时仍然移动（不推荐）")
    parser.add_argument("--yes", action="store_true", help="跳过移动确认")
    args = parser.parse_args()

    model0 = CameraModel.load(args.model0)
    model1 = CameraModel.load(args.model1)
    with open(args.offset, "r", encoding="utf-8") as f:
        off = json.load(f)
    delta = np.array(off["delta"], dtype=float)

    if args.pixels is not None:
        p0 = (args.pixels[0], args.pixels[1])
        p1 = (args.pixels[2], args.pixels[3])
        source = "manual pixels"
    elif args.marker_id is not None:
        cam0 = model0.camera_index
        cam1 = model1.camera_index
        if cam0 is None or cam1 is None:
            print("[X] 模型里没有相机 index，无法自动检测 ArUco")
            return 2
        width = int(model0.image_width)
        height = int(model0.image_height)
        if (int(model1.image_width), int(model1.image_height)) != (width, height):
            print("[X] 两台相机的标定分辨率不一致")
            return 2
        pair = detect_marker_pair(cam0, cam1, width, height, args.marker_id)
        if pair is None:
            print(f"[X] ArUco {args.marker_id} 没有在两台相机里同时检测到")
            return 2
        p0, p1 = pair
        source = f"aruco {args.marker_id}"
    else:
        print("[X] 必须给 --pixels 或 --marker-id")
        return 2

    q, gap, angle = triangulate(model0, p0, model1, p1)
    f_cmd = apply_delta(q, delta)

    print("=" * 64)
    print(" 双相机三角化定位")
    print("=" * 64)
    print(f"目标: {source}")
    print(f"像素: cam0=({p0[0]:.2f},{p0[1]:.2f})  "
          f"cam1=({p1[0]:.2f},{p1[1]:.2f})")
    print(f"三角化 Q = ({q[0]:.2f}, {q[1]:.2f}, {q[2]:.2f})  "
          f"gap={gap:.2f}mm  angle={angle:.1f}deg")
    print(f"delta    = ({delta[0]:.2f}, {delta[1]:.2f}, {delta[2]:.2f})")
    print(f"法兰目标 = Q - delta = "
          f"({f_cmd[0]:.2f}, {f_cmd[1]:.2f}, {f_cmd[2]:.2f})")

    touch = off.get("flange_touch")
    if touch:
        d = float(np.linalg.norm(f_cmd - np.array(touch[:3], dtype=float)))
        print(f"与触碰标定时的法兰位置相差 {d:.2f} mm（同一个目标应接近 0）")

    if gap > 10.0:
        print("[!] gap 偏大，三角化结果不可靠")
    if angle < 8.0:
        print(f"[!] 射线夹角 {angle:.1f}° < 8°，高度方向误差会被放大")

    if not args.move:
        print()
        print("[dry-run] 没有动机械臂。加 --move --hover 100 做悬停验证。")
        return 0

    mc = MyCobot280(args.port, args.baud, timeout=0.4)
    time.sleep(0.5)
    try:
        start_coords = mc.get_coords()
        start_angles = mc.get_angles()
        if (not isinstance(start_coords, (list, tuple)) or len(start_coords) < 6
                or not isinstance(start_angles, (list, tuple))
                or len(start_angles) != 6):
            print("[X] 读不到机械臂状态")
            return 2
        start_coords = [float(v) for v in start_coords]
        start_angles = [float(v) for v in start_angles]

        ref_ori = off.get("orientation") or model0.orientation
        if ref_ori is not None:
            ref = [float(v) for v in ref_ori]
            diff = max(abs(start_coords[3 + i] - ref[i]) for i in range(3))
            print(f"当前姿态与触碰姿态最大差 {diff:.1f}deg")
            if diff > 8.0 and not args.force:
                print("[X] 姿态不一致，delta 不适用。")
                print("    先用遥操作保持触碰姿态，或加 --force（不推荐）。")
                return 3
            target_ori = ref
        else:
            target_ori = [float(v) for v in start_coords[3:6]]

        target = [float(f_cmd[0]), float(f_cmd[1]),
                  float(f_cmd[2] + args.hover)] + target_ori
        print(f"目标法兰位姿: {[round(v, 2) for v in target]}")
        if not args.yes:
            try:
                input("确认安全后按回车移动（Ctrl+C 取消）: ")
            except EOFError:
                print("已取消")
                return 1

        angles = mc.solve_inv_kinematics(target, start_angles)
        if (not isinstance(angles, (list, tuple)) or len(angles) != 6
                or any(float(v) == -1 for v in angles)):
            print(f"[X] IK 无解: {angles!r}")
            print("    目标可能超出工作空间，或姿态不可达。")
            return 4
        angles = [float(v) for v in angles]
        print(f"IK 角度: {[round(v, 1) for v in angles]}")

        mc.send_angles(angles, args.speed, _async=True)
        ok, cur = wait_angles(mc, angles, timeout=args.timeout)
        print(f"到位: {ok}  "
              f"{None if cur is None else [round(v, 1) for v in cur]}")

        if args.hold > 0:
            time.sleep(args.hold)

        if not args.stay:
            print("[..] 返回起始位姿")
            mc.send_angles(start_angles, args.speed, _async=True)
            wait_angles(mc, start_angles, timeout=args.timeout)
    finally:
        mc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
