# -*- coding: utf-8 -*-
"""一键双相机标定：采点 + 拟合 + 自检 + 保存。

目标：11 个点，30~60 秒内跑完。

用法:
    python calibrate.py --yes

输出:
    data/dual_points.json
    data/dual_cam0.json
    data/dual_cam1.json

注意:
    - 标定前把物块/障碍物移出工作区（机械臂会以 z≈110~165mm 扫过）。
    - 标定和抓取保持同一腕部姿态；脚本会记录当前姿态。
    - 每次重新标定后，旧的 data/tool_offset.json 失效，需要重新跑
      python touch_delta.py 标定吸盘尖端的 Δ。
"""

import argparse
import json
import os
import time

import cv2
import numpy as np

from pymycobot.mycobot280 import MyCobot280

from calibration import CameraModel, detect_led_center, fit_camera_model
from stereo import baseline, camera_center, triangulate


HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


# 覆盖两台相机共同视野的下半区；z 110~165，避免下部关节被逼到极限。
GRID = [
    (175, -130, 110),
    (145, -150, 130),
    (175, -150, 130),
    (205, -150, 130),
    (145, -110, 130),
    (205, -110, 130),
    (175, -110, 130),
    (145, -130, 130),
    (205, -130, 130),
    (175, -130, 140),
    (175, -130, 165),
]


def read_coords(mc):
    c = mc.get_coords()
    if isinstance(c, (list, tuple)) and len(c) == 6 and c[0] != -1:
        return [float(v) for v in c]
    return None


def wait_coords(mc, target, tol=10.0, timeout=5.0, poll=0.2):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        c = read_coords(mc)
        if c is not None:
            last = c
            if max(abs(c[i] - target[i]) for i in range(3)) <= tol:
                return True, c
        time.sleep(poll)
    return False, last


def read_angles(mc):
    a = mc.get_angles()
    if isinstance(a, (list, tuple)) and len(a) == 6 and a[0] != -1:
        return [float(v) for v in a]
    return None


def wait_angles(mc, target, tol=3.0, timeout=10.0, poll=0.25):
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


def ang_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def ensure_power(mc):
    try:
        status = mc.is_power_on()
    except Exception:
        status = None
    if status == 1:
        return True
    try:
        mc.power_on()
        time.sleep(2.0)
        return mc.is_power_on() == 1
    except Exception:
        return False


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


def save_png(path, frame):
    """Windows 中文路径下 cv2.imwrite 会静默失败，用 imencode + tofile。"""
    ok, buf = cv2.imencode(".png", frame)
    if ok:
        buf.tofile(path)


def grab_detect(cap, min_area=2500, tries=2):
    frame = None
    led = None
    for _ in range(tries):
        cap.read()
        time.sleep(0.01)
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            led = detect_led_center(f, min_area=min_area)
            if led is not None:
                break
        time.sleep(0.05)
    return led, frame


def camera_points(poses, slot):
    pts = []
    for p in poses:
        m = p.get(slot)
        a = p.get("actual")
        if not m or not a:
            continue
        pts.append({"x": a[0], "y": a[1], "z": a[2], "u": m["u"], "v": m["v"]})
    return pts


def fmt_marker(m):
    return "MISS" if m is None else f"({m['u']:.0f},{m['v']:.0f})"


def main():
    parser = argparse.ArgumentParser(description="一键双相机标定")
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--cam0", type=int, default=0)
    parser.add_argument("--cam1", type=int, default=1)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--speed", type=int, default=20)
    parser.add_argument("--settle", type=float, default=0.15)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--out-dir", default=DATA_DIR)
    parser.add_argument("--min-area", type=int, default=2500)
    parser.add_argument("--ori-tol", type=float, default=5.0,
                        help="每个点实际姿态相对标定姿态的最大允许偏差（度），"
                             "默认 5（机械臂关节执行精度约 3-4.6°）")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print("=" * 64)
    print(" 一键双相机标定（11 点）")
    print("=" * 64)
    print(f"相机: cam0={args.cam0} cam1={args.cam1}  {args.width}x{args.height}")
    print(f"速度: {args.speed}  单点等待: {args.timeout:g}s")
    print("请先把物块/障碍物移出工作区，机械臂会以 z≈110~165mm 扫过。")
    print()

    if not args.yes:
        try:
            input("确认工作区已清空，按回车开始（Ctrl+C 取消）: ")
        except EOFError:
            print("已取消")
            return 1

    t_start = time.time()
    mc = MyCobot280(args.port, args.baud, timeout=0.3)
    time.sleep(0.4)
    if not ensure_power(mc):
        print("[X] 机械臂未上电")
        mc.close()
        return 1
    try:
        mc.set_color(0, 0, 255)
        time.sleep(0.4)
    except Exception:
        pass

    start = read_coords(mc)
    if start is None:
        print("[X] 读不到机械臂坐标，确认 USB UART 模式")
        mc.close()
        return 1
    orientation = start[3:6]
    print(f"起始位姿: {[round(v, 1) for v in start]}")
    print(f"标定姿态: {[round(v, 1) for v in orientation]}")
    print()

    cap0 = open_camera(args.cam0, args.width, args.height)
    if cap0 is None:
        print(f"[X] 打不开相机 index={args.cam0}")
        mc.close()
        return 1
    cap1 = open_camera(args.cam1, args.width, args.height)
    if cap1 is None:
        print(f"[X] 打不开相机 index={args.cam1}")
        cap0.release()
        mc.close()
        return 1

    poses = []
    try:
        # 先到第一个点，确认两台相机都能看到 LED
        x0, y0, z0 = GRID[0]
        first = [x0, y0, z0] + orientation
        cur_angles = read_angles(mc)
        if cur_angles is None:
            print("[X] 读不到关节角")
            return 2
        ik = mc.solve_inv_kinematics(first, cur_angles)
        if (not isinstance(ik, (list, tuple)) or len(ik) != 6
                or any(float(v) == -1 for v in ik)):
            print(f"[X] 第一个点 IK 无解: {ik!r}")
            return 3
        ik = [float(v) for v in ik]
        mc.send_angles(ik, args.speed, _async=True)
        wait_angles(mc, ik, timeout=max(8.0, args.timeout))
        time.sleep(args.settle)
        m0, f0 = grab_detect(cap0, args.min_area)
        m1, f1 = grab_detect(cap1, args.min_area)
        if m0 is None or m1 is None:
            os.makedirs(os.path.join(args.out_dir, "debug"), exist_ok=True)
            if f0 is not None:
                save_png(os.path.join(args.out_dir, "debug", "check_cam0.png"), f0)
            if f1 is not None:
                save_png(os.path.join(args.out_dir, "debug", "check_cam1.png"), f1)
            print(f"[X] 第一个点 LED 不可见: cam0={'OK' if m0 else 'MISS'} "
                  f"cam1={'OK' if m1 else 'MISS'}")
            print("    检查相机视野、LED 颜色和 --min-area；调试图在 data/debug/")
            return 3
        print(f"[检查] 两台相机都能看到 LED: "
              f"cam0=({m0['u']:.0f},{m0['v']:.0f}) "
              f"cam1=({m1['u']:.0f},{m1['v']:.0f})")
        print()

        for i, (x, y, z) in enumerate(GRID, 1):
            target = [x, y, z] + orientation
            cur_angles = read_angles(mc)
            if cur_angles is None:
                print(f"[{i:2d}/{len(GRID)}] 读不到关节角，跳过")
                continue
            ik = mc.solve_inv_kinematics(target, cur_angles)
            if (not isinstance(ik, (list, tuple)) or len(ik) != 6
                    or any(float(v) == -1 for v in ik)):
                print(f"[{i:2d}/{len(GRID)}] ({x},{y},{z}) IK 无解，跳过")
                continue
            ik = [float(v) for v in ik]
            mc.send_angles(ik, args.speed, _async=True)
            reached, _ = wait_angles(mc, ik, timeout=max(8.0, args.timeout))
            time.sleep(args.settle)
            actual = read_coords(mc)
            err = mc.get_error_information()
            if actual is None:
                print(f"[{i:2d}/{len(GRID)}] ({x},{y},{z}) 读不到坐标，跳过")
                continue
            if err in (1, 2, 3, 4, 5, 6, 16, 17, 18, 19):
                print(f"[{i:2d}/{len(GRID)}] 碰撞/限位错误 {err}，停止")
                break

            drift = max(ang_diff(actual[3 + j], orientation[j]) for j in range(3))
            if drift > args.ori_tol:
                print(f"[{i:2d}/{len(GRID)}] ({x},{y},{z}) 实际姿态漂 "
                      f"{drift:.1f}°，跳过")
                continue

            m0, _ = grab_detect(cap0, args.min_area)
            m1, _ = grab_detect(cap1, args.min_area)
            poses.append({
                "target": [x, y, z],
                "actual": actual,
                "reached": bool(reached),
                "error": int(err) if isinstance(err, int) else err,
                "cam0": m0,
                "cam1": m1,
            })
            print(f"[{i:2d}/{len(GRID)}] ({x},{y},{z}) "
                  f"实际=({actual[0]:.0f},{actual[1]:.0f},{actual[2]:.0f})  "
                  f"cam0={fmt_marker(m0)}  cam1={fmt_marker(m1)}")
    except KeyboardInterrupt:
        print("\n[!] 中断，保存已采集的点")
    finally:
        print("\n[..] 回到起始位姿")
        try:
            mc.send_coords(start, 15, 0)
            wait_coords(mc, start, tol=10.0, timeout=8.0)
        except Exception:
            pass
        cap0.release()
        cap1.release()
        mc.close()

    if len(poses) < 6:
        print(f"[X] 只有 {len(poses)} 个位姿，少于 6 个，无法拟合")
        return 2

    n0 = sum(1 for p in poses if p["cam0"])
    n1 = sum(1 for p in poses if p["cam1"])
    print(f"\n有效点: cam0={n0}  cam1={n1}")
    if n0 < 6 or n1 < 6:
        print("[X] 至少一台相机的有效点少于 6 个")
        return 2

    models = []
    for ci, cam_index in enumerate((args.cam0, args.cam1)):
        pts = camera_points(poses, f"cam{ci}")
        print(f"\ncam{ci} 拟合 ({len(pts)} 点) ...")
        try:
            md = fit_camera_model(pts, image_width=args.width,
                                  image_height=args.height, verbose=True,
                                  h_range=(200.0, 450.0))
        except Exception as e:
            print(f"[X] cam{ci} 拟合失败: {type(e).__name__}: {e}")
            return 2
        md.update({
            "camera_index": cam_index,
            "orientation": orientation,
            "marker": {"mode": "led", "min_area": args.min_area},
            "source_points": os.path.abspath(os.path.join(args.out_dir,
                                                          "dual_points.json")),
            "notes": "fast 11-point dual calibration",
        })
        model = CameraModel.from_dict(md)
        path = os.path.join(args.out_dir, f"dual_cam{ci}.json")
        model.save(path)
        print(f"[OK] {path}")
        models.append(model)

    data = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "port": args.port,
        "baud": args.baud,
        "cameras": [
            {"slot": "cam0", "index": args.cam0,
             "width": args.width, "height": args.height},
            {"slot": "cam1", "index": args.cam1,
             "width": args.width, "height": args.height},
        ],
        "marker": {"mode": "led", "min_area": args.min_area},
        "orientation": orientation,
        "start_pose": start,
        "grid": [list(p) for p in GRID],
        "poses": poses,
    }
    with open(os.path.join(args.out_dir, "dual_points.json"), "w",
              encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print()
    print("=" * 64)
    print(" 三角化自检")
    print("=" * 64)
    errs = []
    angles = []
    for i, p in enumerate(poses, 1):
        m0 = p.get("cam0")
        m1 = p.get("cam1")
        if not m0 or not m1:
            continue
        q, gap, angle = triangulate(
            models[0], (m0["u"], m0["v"]),
            models[1], (m1["u"], m1["v"]))
        real = np.array(p["actual"][:3], dtype=float)
        err = float(np.linalg.norm(q - real))
        errs.append(err)
        angles.append(angle)
        print(f"  {i:2d}: err={err:5.2f}mm  gap={gap:5.2f}mm  "
              f"angle={angle:5.1f}deg")

    if not errs:
        print("[X] 没有两台相机同时检测到的点，无法自检")
        return 2

    print()
    print(f"三角化误差: mean={np.mean(errs):.2f}mm  max={np.max(errs):.2f}mm")
    print(f"射线夹角:   mean={np.mean(angles):.1f}deg  min={np.min(angles):.1f}deg")
    print(f"基线 ≈ {baseline(models[0], models[1]):.1f}mm")
    print(f"cam0 光心 = {np.round(camera_center(models[0]), 1)}")
    print(f"cam1 光心 = {np.round(camera_center(models[1]), 1)}")
    print(f"\n标定总耗时: {time.time() - t_start:.1f}s")

    stale = os.path.join(args.out_dir, "tool_offset.json")
    if os.path.exists(stale):
        os.replace(stale, os.path.join(args.out_dir, "tool_offset_stale.json"))
        print("[!] 旧 tool_offset.json 已失效，已重命名为 tool_offset_stale.json")

    print("下一步: 把物块放回目标位置，jog 吸盘尖端到顶面中心，"
          "运行 python touch_delta.py 重标 Δ。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
