# -*- coding: utf-8 -*-
"""手动触碰标定 Δ。

流程:
    1. 记录当前法兰位姿（此时吸盘尖端就在物块顶面中心）-> data/touch_pose.json
    2. 垂直抬起 --lift mm（先不横移，避免拖动物块）
    3. 移到 --away 指定的安全位（默认 213.6,-63.1,151.4），让相机看到物块
    4. 两台相机检测红色物块中心，三角化 Q
    5. Δ = Q - F_touch，保存 data/tool_offset.json

用法:
    python touch_delta.py
    python touch_delta.py --pixels 694.4 464.3 542.7 534.3
"""

import argparse
import json
import math
import os
import time

import cv2
import numpy as np

from pymycobot.mycobot280 import MyCobot280

from calibration import CameraModel, detect_aruco_markers
from stereo import triangulate


HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def read_coords(mc):
    c = mc.get_coords()
    if isinstance(c, (list, tuple)) and len(c) == 6 and c[0] != -1:
        return [float(v) for v in c]
    return None


def wait_stable(mc, timeout=12.0, settle=1.0, eps=2.5):
    """等机械臂停下来（连续 settle 秒位移 < eps），返回最后位姿。"""
    t0 = time.time()
    last = None
    stable_since = None
    while time.time() - t0 < timeout:
        c = read_coords(mc)
        if c is not None:
            if last is not None and max(abs(c[i] - last[i]) for i in range(3)) <= eps:
                if stable_since is None:
                    stable_since = time.time()
                elif time.time() - stable_since >= settle:
                    return c
            else:
                stable_since = None
            last = c
        time.sleep(0.3)
    return last


def save_png(path, frame):
    """Windows 中文路径下 cv2.imwrite 会静默失败，用 imencode + tofile。"""
    ok, buf = cv2.imencode(".png", frame)
    if ok:
        buf.tofile(path)


def detect_red(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 120, 80), (8, 255, 255)),
        cv2.inRange(hsv, (172, 120, 80), (180, 255, 255)),
    )
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < 500:
            continue
        if best is None or area > best[0]:
            best = (area, x, y, w, h, float(cents[i][0]), float(cents[i][1]))
    if best is None:
        return None
    area, x, y, w, h, cx, cy = best
    return {"u": cx, "v": cy, "area": area, "bbox": [x, y, w, h]}


def main():
    parser = argparse.ArgumentParser(description="手动触碰标定 Δ")
    parser.add_argument("--model0", default=os.path.join(DATA_DIR, "dual_cam0.json"))
    parser.add_argument("--model1", default=os.path.join(DATA_DIR, "dual_cam1.json"))
    parser.add_argument("--offset", default=os.path.join(DATA_DIR, "tool_offset.json"))
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--cam0", type=int, default=None)
    parser.add_argument("--cam1", type=int, default=None)
    parser.add_argument("--lift", type=float, default=120.0,
                        help="先垂直抬起的高度，默认 120mm")
    parser.add_argument("--away", type=float, nargs=3, default=[213.6, -63.1, 151.4],
                        metavar=("X", "Y", "Z"), help="抬起后移开的安全位")
    parser.add_argument("--pixels", type=float, nargs=4, default=None,
                        metavar=("U0", "V0", "U1", "V1"),
                        help="手动给目标中心像素；给了就不再自动检测")
    parser.add_argument("--marker-id", type=int, default=None,
                        help="物块顶面 ArUco 的 id；给了就用 ArUco 中心，"
                             "而不是红色质心")
    parser.add_argument("--force", action="store_true",
                        help="gap/夹角不合格时仍然保存（不推荐）")
    args = parser.parse_args()

    model0 = CameraModel.load(args.model0)
    model1 = CameraModel.load(args.model1)
    cam0 = args.cam0 if args.cam0 is not None else model0.camera_index
    cam1 = args.cam1 if args.cam1 is not None else model1.camera_index
    width = int(model0.image_width)
    height = int(model0.image_height)
    if (int(model1.image_width), int(model1.image_height)) != (width, height):
        print("[X] 两台相机的标定分辨率不一致")
        return 2

    mc = MyCobot280(args.port, args.baud, timeout=0.4)
    time.sleep(0.5)
    try:
        f_touch = read_coords(mc)
        if f_touch is None:
            print("[X] 读不到机械臂位姿")
            return 2
        print("触碰位姿 F_touch =", [round(v, 2) for v in f_touch])
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(os.path.join(DATA_DIR, "touch_pose.json"), "w",
                  encoding="utf-8") as fp:
            json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "flange": f_touch,
                       "error": mc.get_error_information()},
                      fp, ensure_ascii=False, indent=2)

        # 1) 先垂直抬起，等它停稳，避免横向拖动物块
        ori = f_touch[3:6]
        lift_target = [f_touch[0], f_touch[1], f_touch[2] + args.lift] + ori
        print("垂直抬起 ->", [round(v, 1) for v in lift_target])
        mc.send_coords(lift_target, 10, 0)
        last = wait_stable(mc, timeout=12.0)
        print("抬起后:", None if last is None else [round(v, 1) for v in last])
        if last is None or last[2] < f_touch[2] + 0.4 * args.lift:
            print("[X] 没有抬起来，取消横移，避免拖动物块。请手动抬起后重试。")
            return 3

        # 2) 移到安全位，等它停稳，并确认真的离开了触碰点
        away = [float(args.away[0]), float(args.away[1]), float(args.away[2])] + ori
        print("移开 ->", [round(v, 1) for v in away])
        mc.send_coords(away, 15, 0)
        last2 = wait_stable(mc, timeout=12.0)
        print("移开后:", None if last2 is None else [round(v, 1) for v in last2])
        if last2 is None:
            print("[X] 读不到移开后的位姿，不采集。")
            return 3
        d_touch = math.hypot(last2[0] - f_touch[0], last2[1] - f_touch[1])
        if d_touch < 40.0:
            print(f"[X] 机械臂没有移开（距触碰点仅 {d_touch:.1f}mm），"
                  "红色物块可能被挡住；不采集。")
            print("    可以手动移开机械臂后，用 --pixels 手动给红色中心。")
            return 3
    finally:
        mc.close()

    # 3) 看目标中心：ArUco 优先，其次红色质心
    if args.pixels is not None:
        p0 = (args.pixels[0], args.pixels[1])
        p1 = (args.pixels[2], args.pixels[3])
        detection = "manual pixels"
    else:
        targets = []
        for idx in (cam0, cam1):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            frame = None
            for _ in range(30):
                ok, f = cap.read()
                if ok and f is not None and float(f.mean()) > 5:
                    frame = f
                time.sleep(0.03)
            cap.release()
            if frame is None:
                print(f"[X] 相机 {idx} 读不到画面")
                return 2
            probe_dir = os.path.join(DATA_DIR, "probe")
            os.makedirs(probe_dir, exist_ok=True)
            path = os.path.join(probe_dir, f"touch_cam{idx}.png")
            save_png(path, frame)

            if args.marker_id is not None:
                tgt = None
                for m in detect_aruco_markers(frame):
                    if m["id"] == args.marker_id:
                        tgt = {"u": float(m["center"][0]),
                               "v": float(m["center"][1])}
                        break
                print(f"cam{idx} ArUco {args.marker_id}:", tgt, "saved", path)
            else:
                tgt = detect_red(frame)
                print(f"cam{idx} 红色:", tgt, "saved", path)
            targets.append(tgt)

        if targets[0] is None or targets[1] is None:
            what = (f"ArUco {args.marker_id}" if args.marker_id is not None
                    else "红色物块")
            print(f"[X] {what} 没有在两台相机里同时检测到；"
                  "可以用 --pixels 手动给中心。")
            return 2
        p0 = (targets[0]["u"], targets[0]["v"])
        p1 = (targets[1]["u"], targets[1]["v"])
        detection = (f"aruco {args.marker_id}" if args.marker_id is not None
                     else "red auto")

    q, gap, angle = triangulate(model0, p0, model1, p1)
    delta = q - np.array(f_touch[:3], dtype=float)

    print()
    print(f"目标像素 ({detection}): cam0=({p0[0]:.2f},{p0[1]:.2f})  "
          f"cam1=({p1[0]:.2f},{p1[1]:.2f})")
    print(f"三角化 Q = ({q[0]:.2f}, {q[1]:.2f}, {q[2]:.2f})  "
          f"gap={gap:.2f}mm  angle={angle:.1f}deg")
    print(f"Δ = Q - F_touch = ({delta[0]:.2f}, {delta[1]:.2f}, {delta[2]:.2f})  "
          f"|Δ|={float(np.linalg.norm(delta)):.1f}mm")

    if gap > 10.0:
        if not args.force:
            print(f"[X] gap={gap:.2f}mm > 10mm，三角化不可靠，拒绝保存。")
            print("    确认机械臂已经移开、红色中心没有被遮挡；"
                  "或确认后用 --force 保存。")
            return 4
        print(f"[!] gap={gap:.2f}mm，--force 保存，结果不可靠。")
    if angle < 8.0:
        if not args.force:
            print(f"[X] 夹角 {angle:.1f}° < 8°，拒绝保存；确认位置后加 --force。")
            return 4
        print(f"[!] 夹角 {angle:.1f}°，--force 保存")

    out = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "delta": [float(v) for v in delta],
        "flange_touch": [float(v) for v in f_touch],
        "orientation": [float(v) for v in f_touch[3:6]],
        "marker_id": None,
        "marker_pixels": {
            "cam0": [float(p0[0]), float(p0[1])],
            "cam1": [float(p1[0]), float(p1[1])],
        },
        "triangulated": [float(v) for v in q],
        "gap_mm": float(gap),
        "angle_deg": float(angle),
        "cameras": {"cam0": int(cam0), "cam1": int(cam1)},
        "image_width": width,
        "image_height": height,
        "note": "manual touch; red cube top center",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.offset)) or ".", exist_ok=True)
    with open(args.offset, "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=2)
    print(f"[OK] 保存 {os.path.abspath(args.offset)}")
    print("下一步: python locate3d.py --pixels "
          f"{p0[0]:.1f} {p0[1]:.1f} {p1[0]:.1f} {p1[1]:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
