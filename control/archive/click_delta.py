# -*- coding: utf-8 -*-
"""手动点击标定 Δ。

流程:
    1. 用遥操作把吸盘尖端放到物块顶面中心（压紧一点），保持不动；
    2. 关闭 teleop，运行本脚本；
    3. 脚本记录当前法兰位姿，并弹出两台相机的画面；
    4. 在两张画面里分别点击同一个物理点（尖端刚才压住的物块中心）；
    5. 按 Enter 确认（r 重选，Esc 取消）；
    6. 三角化 Q，Δ = Q - F_touch，保存 data/tool_offset.json。

用法:
    python click_delta.py
    python click_delta.py --cam0 0 --cam1 1
"""

import argparse
import json
import math
import os
import time

import cv2
import numpy as np

from pymycobot.mycobot280 import MyCobot280

from calibration import CameraModel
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


def open_camera(index, width, height):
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


def main():
    parser = argparse.ArgumentParser(description="手动点击标定 Δ")
    parser.add_argument("--model0", default=os.path.join(DATA_DIR, "dual_cam0.json"))
    parser.add_argument("--model1", default=os.path.join(DATA_DIR, "dual_cam1.json"))
    parser.add_argument("--offset", default=os.path.join(DATA_DIR, "tool_offset.json"))
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--cam0", type=int, default=None)
    parser.add_argument("--cam1", type=int, default=None)
    parser.add_argument("--lift", type=float, default=120.0,
                        help="记录触碰位姿后先垂直抬起的高度，默认 120mm")
    parser.add_argument("--away", type=float, nargs=3,
                        default=[213.6, -63.1, 151.4],
                        metavar=("X", "Y", "Z"),
                        help="抬起后移开的安全位")
    args = parser.parse_args()

    model0 = CameraModel.load(args.model0)
    model1 = CameraModel.load(args.model1)
    cam0 = args.cam0 if args.cam0 is not None else model0.camera_index
    cam1 = args.cam1 if args.cam1 is not None else model1.camera_index
    width = int(model0.image_width)
    height = int(model0.image_height)
    if cam0 is None or cam1 is None:
        print("[X] 模型里没有相机 index，请用 --cam0/--cam1 指定")
        return 2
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
                       "flange": f_touch}, fp, ensure_ascii=False, indent=2)

        # 先垂直抬起，露出物块
        ori = f_touch[3:6]
        lift_target = [f_touch[0], f_touch[1], f_touch[2] + args.lift] + ori
        print("垂直抬起 ->", [round(v, 1) for v in lift_target])
        mc.send_coords(lift_target, 10, 0)
        last = wait_stable(mc, timeout=12.0)
        print("抬起后:", None if last is None else [round(v, 1) for v in last])
        if last is None or last[2] < f_touch[2] + 0.4 * args.lift:
            print("[X] 没有抬起来，物块会被挡住；请手动抬起后重试。")
            return 3

        # 再移到安全位，等停稳
        away = [float(args.away[0]), float(args.away[1]),
                float(args.away[2])] + ori
        print("移开 ->", [round(v, 1) for v in away])
        mc.send_coords(away, 15, 0)
        last2 = wait_stable(mc, timeout=12.0)
        print("移开后:", None if last2 is None else [round(v, 1) for v in last2])
        if last2 is None:
            print("[X] 读不到移开后的位姿，不弹窗。")
            return 3
        d_touch = math.hypot(last2[0] - f_touch[0], last2[1] - f_touch[1])
        if d_touch < 40.0:
            print(f"[X] 机械臂没有移开（距触碰点仅 {d_touch:.1f}mm），"
                  "物块可能被挡住；请手动移开后重试。")
            return 3
    finally:
        mc.close()

    cap0 = open_camera(cam0, width, height)
    if cap0 is None:
        print(f"[X] 打不开相机 index={cam0}")
        return 2
    cap1 = open_camera(cam1, width, height)
    if cap1 is None:
        print(f"[X] 打不开相机 index={cam1}")
        cap0.release()
        return 2

    points = {0: None, 1: None}

    def make_cb(idx):
        def cb(event, x, y, *_):
            if event == cv2.EVENT_LBUTTONDOWN:
                points[idx] = (float(x), float(y))
        return cb

    win0 = f"cam0 (index {cam0}) - click the touched point"
    win1 = f"cam1 (index {cam1}) - click the touched point"
    cv2.namedWindow(win0, cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow(win1, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win0, make_cb(0))
    cv2.setMouseCallback(win1, make_cb(1))
    cv2.moveWindow(win0, 0, 0)
    cv2.moveWindow(win1, 60, 60)

    print("在两张画面里点击同一个物块中心点；Enter 确认，r 重选，Esc 取消。")
    confirmed = False
    try:
        while True:
            ok0, frame0 = cap0.read()
            ok1, frame1 = cap1.read()
            if not ok0 or frame0 is None:
                frame0 = np.zeros((height, width, 3), np.uint8)
            if not ok1 or frame1 is None:
                frame1 = np.zeros((height, width, 3), np.uint8)

            for idx, frame in ((0, frame0), (1, frame1)):
                p = points[idx]
                if p is not None:
                    cv2.drawMarker(frame, (int(p[0]), int(p[1])),
                                   (0, 255, 0), cv2.MARKER_CROSS, 30, 2)
                    cv2.putText(frame, f"({p[0]:.1f},{p[1]:.1f})",
                                (int(p[0]) + 12, int(p[1]) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "click", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            cv2.imshow(win0, frame0)
            cv2.imshow(win1, frame1)

            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord('q')):
                print("已取消")
                return 1
            if key == ord('r'):
                points[0] = None
                points[1] = None
                print("已重选")
            if key in (13, 32):
                if points[0] is None or points[1] is None:
                    print("[!] 两张图都还没点")
                    continue
                confirmed = True
                break
    finally:
        cv2.destroyAllWindows()
        cap0.release()
        cap1.release()

    if not confirmed:
        return 1

    p0 = points[0]
    p1 = points[1]
    q, gap, angle = triangulate(model0, p0, model1, p1)
    delta = q - np.array(f_touch[:3], dtype=float)

    print()
    print(f"点击像素: cam0=({p0[0]:.2f},{p0[1]:.2f})  "
          f"cam1=({p1[0]:.2f},{p1[1]:.2f})")
    print(f"三角化 Q = ({q[0]:.2f}, {q[1]:.2f}, {q[2]:.2f})  "
          f"gap={gap:.2f}mm  angle={angle:.1f}deg")
    print(f"Δ = Q - F_touch = ({delta[0]:.2f}, {delta[1]:.2f}, {delta[2]:.2f})  "
          f"|Δ|={float(np.linalg.norm(delta)):.1f}mm")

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
        "note": "manual click on the touched object point",
    }
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(args.offset, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(DATA_DIR, "touch_pose.json"), "w",
              encoding="utf-8") as f:
        json.dump({"created": out["created"], "flange": f_touch},
                  f, ensure_ascii=False, indent=2)

    print(f"[OK] 保存 {os.path.abspath(args.offset)}")
    print(f"下一步: python locate3d.py --pixels "
          f"{p0[0]:.1f} {p0[1]:.1f} {p1[0]:.1f} {p1[1]:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
