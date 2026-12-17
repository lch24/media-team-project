# -*- coding: utf-8 -*-
"""联合标定脚本：人工对准 ArUco + 自动宽范围采点 + 综合工具偏移。

一条命令完成：
    1. 人工对准：弹出键盘窗口，把吸盘尖对到 ArUco 中心，记录法兰位姿 F；
    2. 自动采点：提示清空工作台，用蓝色 LED 在覆盖四个 bin 的宽网格上
       自动采点并拟合相机模型；同一批画面里检测 ArUco，用新模型三角化 Q；
    3. 综合：tool = Q - F，写入 data/tool_xy.json。

不需要任何命令行参数。
"""

import argparse
import json
import math
import os
import shutil
import time

import cv2
import numpy as np

from pymycobot.mycobot280 import MyCobot280

import arm_util as au
from calibration import (CameraModel, detect_aruco_markers, detect_led_center,
                         fit_camera_model)
from serial_port import find_arm_port
from stereo import baseline, camera_center, triangulate

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
TOOL_PATH = os.path.join(DATA_DIR, "tool_xy.json")

# Camera Zone 黄色木板中心（当前场地实测，机械臂坐标 mm）。
# bin 是硬编码的，不参与相机标定；相机模型只覆盖黄色取物区。
BOARD_CX = 183.0
BOARD_CY = 3.0
BOARD_SPAN = 75.0
BOARD_Z = 140.0

PARK_CANDIDATES = [
    (200.0, -120.0, 160.0),
    (150.0, -80.0, 160.0),
    (260.0, -100.0, 170.0),
    (150.0, 60.0, 160.0),
    (270.0, 50.0, 180.0),
]


# ==================================================================
# 相机模型标定（--full 或模型缺失时运行）
# ==================================================================
def make_grid(start, span, z_span, z_down=0.0):
    """以当前位姿为原点的相对网格：中心 + 8 个 xy 偏移 + 2~3 个 z 偏移。"""
    x0, y0, z0 = float(start[0]), float(start[1]), float(start[2])
    pts = [(x0, y0, z0)]
    for dy in (-span, 0.0, span):
        for dx in (-span, 0.0, span):
            if dx == 0.0 and dy == 0.0:
                continue
            pts.append((x0 + dx, y0 + dy, z0))
    if z_down > 0:
        pts.append((x0, y0, z0 - z_down))
    pts.append((x0, y0, z0 + z_span / 2.0))
    pts.append((x0, y0, z0 + z_span))
    return pts


def make_wide_grid(start, z_span=60.0, nx=5, ny=5):
    """在 Camera Zone 黄色木板上做密集采样。

    不读取 bins.json：bin 是硬编码的，相机模型只需要覆盖取物区。
    以 BOARD_CX/BOARD_CY 为中心，xy 各 ±BOARD_SPAN，5×5 点；
    中心再加两个 z 采样，四角再加一组 z+40，帮助拟合高度。
    IK 不可达的点会被跳过。
    """
    x0, y0 = BOARD_CX, BOARD_CY
    z0 = max(float(start[2]), BOARD_Z)
    x_min, x_max = x0 - BOARD_SPAN, x0 + BOARD_SPAN
    y_min, y_max = y0 - BOARD_SPAN, y0 + BOARD_SPAN

    grid_x = np.linspace(x_min, x_max, nx)
    grid_y = np.linspace(y_min, y_max, ny)
    pts = [(float(x), float(y), z0) for y in grid_y for x in grid_x]
    pts.append((x0, y0, z0 + z_span / 2.0))
    pts.append((x0, y0, z0 + z_span))
    for x in (float(grid_x[0]), float(grid_x[-1])):
        for y in (float(grid_y[0]), float(grid_y[-1])):
            pts.append((x, y, z0 + 40.0))
    seen = set()
    unique = []
    for p in pts:
        key = tuple(round(v, 2) for v in p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    # 从黄板中心向外采，先拿到中心附近的有效点；边缘点失败也不影响拟合
    unique.sort(key=lambda p: ((p[0] - BOARD_CX) ** 2
                               + (p[1] - BOARD_CY) ** 2, p[2]))
    return unique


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


def scaled_min_area(width, height):
    scale = min(float(width) / 1280.0, float(height) / 720.0)
    return max(150, int(round(2500.0 * scale * scale)))


def grab_detect(cap, min_area=2500, tries=10, need=4):
    """连续抓几帧 LED 并取平均，降低单帧像素噪声。"""
    frame = None
    pts = []
    for _ in range(tries):
        cap.read()
        time.sleep(0.01)
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            led = detect_led_center(f, min_area=min_area)
            if led is not None:
                pts.append((led["u"], led["v"]))
                if len(pts) >= need:
                    break
        time.sleep(0.03)
    if not pts:
        return None, frame
    u = sum(p[0] for p in pts) / len(pts)
    v = sum(p[1] for p in pts) / len(pts)
    return {"u": u, "v": v, "n": len(pts)}, frame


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


def aruco_centers(frame):
    if frame is None:
        return {}
    return {int(m["id"]): [float(v) for v in m["center"]]
            for m in detect_aruco_markers(frame)}


def collect_aruco_refs(poses, models, max_gap=10.0):
    """用采点过程中顺带看到的 ArUco，三角化出各个标记的位置。"""
    buckets = {}
    for p in poses:
        a0 = p.get("aruco0") or {}
        a1 = p.get("aruco1") or {}
        for mid in set(a0) & set(a1):
            q, gap, _ = triangulate(models[0], a0[mid], models[1], a1[mid])
            if gap <= max_gap:
                buckets.setdefault(int(mid), []).append((q, gap))
    refs = {}
    for mid, samples in buckets.items():
        qs = np.array([s[0] for s in samples], dtype=float)
        q = np.median(qs, axis=0)
        refs[str(mid)] = {
            "q": [round(float(v), 2) for v in q],
            "gap": round(float(min(s[1] for s in samples)), 2),
            "n": len(samples),
        }
    return refs


def camera_calibration(args, min_area):
    os.makedirs(args.out_dir, exist_ok=True)
    backup_dir = os.path.join(
        args.out_dir, "backup_" + time.strftime("%Y%m%d_%H%M%S"))
    old_files = [name for name in
                 ("dual_cam0.json", "dual_cam1.json", "dual_points.json")
                 if os.path.exists(os.path.join(args.out_dir, name))]
    if old_files:
        os.makedirs(backup_dir, exist_ok=True)
        for name in old_files:
            shutil.copy2(os.path.join(args.out_dir, name),
                         os.path.join(backup_dir, name))
        print(f"[备份] 旧标定文件 -> {backup_dir}")
    mode = "宽范围自动采点" if args.wide else "11 点"
    print("=" * 64)
    print(f" 相机模型标定（{mode}）")
    print("=" * 64)
    print(f"相机: cam0={args.cam0} cam1={args.cam1}  {args.width}x{args.height}")
    print(f"速度: {args.speed}  单点等待: {args.timeout:g}s  "
          f"LED min_area: {min_area}")
    print("请先把物块/障碍物移出工作区，机械臂会以 z≈140~200mm 扫过。")
    if args.wide:
        print(f"宽范围模式以 Camera Zone 黄色木板中心 "
              f"({BOARD_CX:.0f},{BOARD_CY:.0f}) 为中心，"
              f"xy ±{BOARD_SPAN:.0f}mm 密集采点；bin 不参与相机标定。")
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
    if args.wide:
        # 相机采点用 LED 朝向相机的专门姿态，和抓取/放 bin 的竖直姿态分开
        orientation = list(au.SWEEP_ORI)
    else:
        orientation = start[3:6]
    if args.wide:
        # 宽范围采点先移到黄色木板中心上方，保证 z 基准和网格一致
        center = [BOARD_CX, BOARD_CY, BOARD_Z] + orientation
        angles = read_angles(mc)
        ik = (mc.solve_inv_kinematics(center, angles)
              if angles is not None else None)
        if (isinstance(ik, (list, tuple)) and len(ik) == 6
                and all(float(v) != -1 for v in ik)):
            print(f"[宽范围] 先移到黄板中心 "
                  f"({BOARD_CX:.1f},{BOARD_CY:.1f},{BOARD_Z:.0f}) ...")
            mc.send_angles([float(v) for v in ik], args.speed, _async=True)
            wait_angles(mc, [float(v) for v in ik],
                        timeout=max(8.0, args.timeout))
            moved_start = read_coords(mc)
            if moved_start is not None:
                start = moved_start
        else:
            print("[宽范围] 中心点 IK 无解，仍把采点 z 提到 140")
            start = list(start)
            start[2] = max(float(start[2]), BOARD_Z)
        grid = make_wide_grid(start, z_span=args.z_span)
        xs = [p[0] for p in grid]
        ys = [p[1] for p in grid]
        print(f"起始位姿: {[round(v, 1) for v in start]}")
        print(f"标定姿态: {[round(v, 1) for v in orientation]}")
        print(f"宽范围网格: x {min(xs):.0f}~{max(xs):.0f}  "
              f"y {min(ys):.0f}~{max(ys):.0f}，共 {len(grid)} 点"
              f"（含中心 z+{args.z_span / 2:g}/{args.z_span:g} 和四角 z+40）")
    else:
        grid = make_grid(start, args.span, args.z_span, args.z_down)
        print(f"起始位姿: {[round(v, 1) for v in start]}")
        print(f"标定姿态: {[round(v, 1) for v in orientation]}")
        print(f"相对网格: 起点 + ±{args.span:g}mm xy，"
              f"+0/{args.z_span / 2:g}/{args.z_span:g}mm z"
              f"{('，-' + format(args.z_down, 'g') + 'mm z') if args.z_down > 0 else ''}"
              f"，共 {len(grid)} 点")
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
    failed = 0
    try:
        for i, (x, y, z) in enumerate(grid, 1):
            target = [x, y, z] + orientation
            cur_angles = read_angles(mc)
            if cur_angles is None:
                print(f"[{i:2d}/{len(grid)}] 读不到关节角，跳过")
                continue
            ik = mc.solve_inv_kinematics(target, cur_angles)
            if (not isinstance(ik, (list, tuple)) or len(ik) != 6
                    or any(float(v) == -1 for v in ik)):
                print(f"[{i:2d}/{len(grid)}] ({x},{y},{z}) IK 无解，跳过")
                continue
            ik = [float(v) for v in ik]
            mc.send_angles(ik, args.speed, _async=True)
            reached, _ = wait_angles(mc, ik, timeout=max(8.0, args.timeout))
            time.sleep(args.settle)
            actual = read_coords(mc)
            err = mc.get_error_information()
            if actual is None:
                print(f"[{i:2d}/{len(grid)}] ({x},{y},{z}) 读不到坐标，跳过")
                continue
            if err in (1, 2, 3, 4, 5, 6, 16, 17, 18, 19, 32, 33):
                failed += 1
                print(f"[{i:2d}/{len(grid)}] ({x},{y},{z}) 错误码 {err}，"
                      f"跳过该点（连续失败 {failed}）")
                try:
                    mc.stop()
                except Exception:
                    pass
                try:
                    mc.clear_error_information()
                except Exception:
                    pass
                try:
                    mc.clear_queue()
                except Exception:
                    pass
                # 回到黄板中心上方，别停在限位附近；失败也继续下一个点
                try:
                    safe = [BOARD_CX, BOARD_CY, BOARD_Z + 60.0] + orientation
                    a = read_angles(mc)
                    ik2 = (mc.solve_inv_kinematics(safe, a)
                           if a is not None else None)
                    if (isinstance(ik2, (list, tuple)) and len(ik2) == 6
                            and all(float(v) != -1 for v in ik2)):
                        mc.send_angles([float(v) for v in ik2],
                                       args.speed, _async=True)
                        wait_angles(mc, [float(v) for v in ik2],
                                    timeout=max(8.0, args.timeout))
                        time.sleep(0.3)
                except Exception:
                    pass
                if failed >= 5:
                    print("[X] 连续 5 个点报错，停止采点")
                    break
                continue
            failed = 0

            drift = max(ang_diff(actual[3 + j], orientation[j]) for j in range(3))
            if drift > args.ori_tol:
                print(f"[{i:2d}/{len(grid)}] ({x},{y},{z}) 实际姿态漂 "
                      f"{drift:.1f}°，跳过")
                continue

            m0, f0 = grab_detect(cap0, min_area)
            m1, f1 = grab_detect(cap1, min_area)
            poses.append({
                "target": [x, y, z],
                "actual": actual,
                "reached": bool(reached),
                "error": int(err) if isinstance(err, int) else err,
                "cam0": m0,
                "cam1": m1,
                "aruco0": aruco_centers(f0),
                "aruco1": aruco_centers(f1),
            })
            print(f"[{i:2d}/{len(grid)}] ({x},{y},{z}) "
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
            "marker": {"mode": "led", "min_area": min_area},
            "source_points": os.path.abspath(os.path.join(args.out_dir,
                                                          "dual_points.json")),
            "notes": (f"wide grid {len(grid)} points" if args.wide
                      else "fast 11-point dual calibration"),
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
        "marker": {"mode": "led", "min_area": min_area},
        "orientation": orientation,
        "start_pose": start,
        "grid": [list(p) for p in grid],
        "poses": poses,
    }
    with open(os.path.join(args.out_dir, "dual_points.json"), "w",
              encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    refs = collect_aruco_refs(poses, models)
    refs_path = os.path.join(args.out_dir, "aruco_refs.json")
    with open(refs_path, "w", encoding="utf-8") as f:
        json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "markers": refs}, f, ensure_ascii=False, indent=2)
    print(f"\n[ArUco 参考] 自动采点中看到 {len(refs)} 个标记：")
    for mid in sorted(refs, key=lambda s: int(s)):
        info = refs[mid]
        q = info["q"]
        print(f"  id={mid} Q=({q[0]:.1f},{q[1]:.1f},{q[2]:.1f})  "
              f"n={info['n']} 最小gap={info['gap']:.2f}mm")
    if not refs:
        print("  [!] 采点过程中两台相机没有共同看到 ArUco，"
              "工具综合步骤会失败；检查标记是否被挡/光照。")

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
    print(f"\n相机标定耗时: {time.time() - t_start:.1f}s")
    return 0


# ==================================================================
# 人工对准 + 工具偏移标定
# ==================================================================
def jog_until_close(mc):
    """弹出一个键盘控制窗口，关闭窗口后返回。"""
    au.jog_window(mc, title="对准 ArUco 标记中心",
                  hint="W/S 肩部   A/D 底座   ↑/↓ 肘部   ←/→ 腕俯仰\n"
                       "Q/E J4 腕转   Z/C J6 末端转\n"
                       "先按 V 把腕姿摆成固定竖直姿态，再用 W/S/A/D/↑↓ 对 XY\n"
                       "把吸盘尖对到 ArUco 中心，调好后关闭本窗口",
                  snap_ori=au.PICK_ORI)


def measure_aruco(frames, model0, model1, near_xy, prefer_id=None,
                  max_dist=15.0, debug=False):
    """找两台相机共同看到的 ArUco。

    优先用上次记录的 ID；否则选离 near_xy（人工对准的法兰位置）最近的，
    且距离必须 <= max_dist——工具偏移物理上不会太大，太远说明那不是
    你对准的标记（很可能是被挡住后误选了另一个）。
    """
    m0 = {m["id"]: m["center"] for m in detect_aruco_markers(frames[0])}
    m1 = {m["id"]: m["center"] for m in detect_aruco_markers(frames[1])}
    common = sorted(set(m0) & set(m1))
    if debug:
        print(f"    cam0 看到 id={sorted(m0)}  cam1 看到 id={sorted(m1)}  "
              f"共同 id={common}")
    if not common:
        return None
    candidates = []
    for mid in common:
        q, gap, _ = triangulate(model0, m0[mid], model1, m1[mid])
        d = ((q[0] - near_xy[0]) ** 2 + (q[1] - near_xy[1]) ** 2) ** 0.5
        candidates.append((d, mid, q, gap))
    if debug:
        for d, mid, q, gap in sorted(candidates, key=lambda c: c[0]):
            print(f"    ArUco id={mid} Q=({q[0]:.1f},{q[1]:.1f})  "
                  f"距法兰 {d:.1f}mm  gap={gap:.2f}")
    # 上次用的 ID 只是优先，仍然必须离法兰够近——否则会量到另一个标记
    valid = [c for c in candidates if c[0] <= max_dist]
    if not valid:
        return None
    if prefer_id is not None:
        for d, mid, q, gap in valid:
            if mid == prefer_id:
                return mid, q, gap
    valid.sort(key=lambda c: c[0])
    d, mid, q, gap = valid[0]
    return mid, q, gap


def tool_calibration(args):
    model0 = CameraModel.load(os.path.join(args.out_dir, "dual_cam0.json"))
    model1 = CameraModel.load(os.path.join(args.out_dir, "dual_cam1.json"))
    width, height = int(model0.image_width), int(model0.image_height)
    prefer_id = None
    try:
        with open(TOOL_PATH, encoding="utf-8") as f:
            prefer_id = json.load(f).get("marker_id")
    except Exception:
        pass
    if prefer_id is not None:
        print(f"上次用的 ArUco id={prefer_id}，本次优先用它")

    print()
    print("=" * 64)
    print(" 工具偏移标定（人工对准 ArUco）")
    print("=" * 64)
    print("会弹出键盘控制窗口：把吸盘尖对到板子上 ArUco 标记的中心，")
    print("末端尽量竖直；调好后直接关闭窗口，脚本继续。")
    print()

    mc = MyCobot280(args.port, args.baud, timeout=0.5)
    time.sleep(0.5)
    if not ensure_power(mc):
        print("[X] 机械臂未上电")
        mc.close()
        return 1
    try:
        jog_until_close(mc)
        flange = au.read_stable_coords(mc)
    finally:
        mc.close()
    if flange is None:
        print("[X] 读不到机械臂位姿")
        return 2
    ori = flange[3:6]
    print("人工对准法兰:", [round(v, 2) for v in flange])

    from camera_select import resolve_camera_indices
    c0_idx, c1_idx = resolve_camera_indices(
        fallback=(int(model0.camera_index or 0), int(model1.camera_index or 1)),
        log=print,
    )
    cap0 = au.open_camera(c0_idx, width, height)
    cap1 = au.open_camera(c1_idx, width, height)
    if cap0 is None or cap1 is None:
        print("[X] 打不开相机")
        return 2
    caps = [cap0, cap1]
    try:
        frames = au.fresh_frames(caps)
        led = au.led_triangulate(model0, model1, frames)
        if led is None:
            print("[X] 两台相机没有同时检测到 LED，检查相机和机械臂上电状态")
            return 2
        q_led, led_gap = led
        print(f"LED: ({q_led[0]:.2f},{q_led[1]:.2f},{q_led[2]:.2f}) gap={led_gap:.2f}")

        mc = MyCobot280(args.port, args.baud, timeout=0.5)
        time.sleep(0.5)
        found = None
        try:
            up = au.move_to(mc, [flange[0], flange[1], 250.0], ori)
            if up is None:
                up = au.move_to(mc, [flange[0], flange[1], 220.0], ori)
            print("抬起:", None if up is None else [round(v, 1) for v in up])
            if up is None:
                print("[X] 竖直抬升 IK 无解，先手动把臂调高一点再试")
                return 3
            for tgt in PARK_CANDIDATES:
                moved = au.move_to(mc, tgt, ori)
                if moved is None:
                    print(f"  {tgt} IK 无解，换下一个")
                    continue
                time.sleep(0.4)
                frames = au.fresh_frames(caps)
                measured = measure_aruco(frames, model0, model1,
                                         (flange[0], flange[1]),
                                         prefer_id=prefer_id,
                                         max_dist=45.0, debug=True)
                print(f"  停放{[round(v, 1) for v in moved]}: "
                      f"{'找到 ArUco' if measured else '没有可用的 ArUco（被挡或太远）'}")
                if measured is not None:
                    found = measured
                    break
            if found is None:
                print("[X] 找不到两台相机都能看到 ArUco 的停放位置")
                return 3
            mid, q_ref, ref_gap = found
            print(f"ArUco id={mid}: ({q_ref[0]:.2f},{q_ref[1]:.2f},{q_ref[2]:.2f}) "
                  f"gap={ref_gap:.2f}")
        finally:
            mc.close()
    finally:
        cap0.release()
        cap1.release()

    tool_dx = q_ref[0] - flange[0]
    tool_dy = q_ref[1] - flange[1]
    tool_len = (tool_dx ** 2 + tool_dy ** 2) ** 0.5
    print(f"tool = Q - 法兰 = ({tool_dx:+.2f}, {tool_dy:+.2f})mm  "
          f"长度 {tool_len:.2f}mm")
    print(f"姿态 orientation = {[round(v, 2) for v in ori]}")
    if tool_len > 20.0:
        print(f"[!] 工具偏移 {tool_len:.1f}mm 偏大，请确认对准的是同一块 ArUco。")
    if tool_len > 50.0:
        print("[X] 工具偏移超过 50mm，疑似选错 ArUco（或吸嘴没有真的对准）。"
              "本次不写入 tool_xy.json，请检查对准的标记后重试。")
        return 2

    data = {
        "dx": round(float(tool_dx), 2),
        "dy": round(float(tool_dy), 2),
        "orientation": [round(float(v), 2) for v in ori],
        "led_xy": [round(float(q_led[0]), 2), round(float(q_led[1]), 2)],
        "ref": "aruco",
        "marker_id": int(mid),
        "note": (f"{time.strftime('%Y-%m-%d %H:%M')} calibrate.py："
                 f"法兰({flange[0]:.1f},{flange[1]:.1f},{flange[2]:.1f})，"
                 f"ArUco({q_ref[0]:.1f},{q_ref[1]:.1f})，tool=Q-flange；"
                 f"orientation 为对准姿态，必须配套使用。"),
    }
    if os.path.exists(TOOL_PATH):
        shutil.copy2(TOOL_PATH, TOOL_PATH + ".bak")
    with open(TOOL_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"已写入 {TOOL_PATH}（旧值备份为 tool_xy.json.bak）")
    print("下一步: python pick_place.py")
    return 0


# ==================================================================
# 联合标定：人工对准 -> 自动宽范围采点 -> 综合
# ==================================================================
def manual_align(args):
    """弹出遥操窗口，记录人工对准 ArUco 时的法兰位姿。"""
    print("=" * 64)
    print(" 第一步：人工对准 ArUco")
    print("=" * 64)
    print("会弹出键盘控制窗口：先按 V 把腕姿摆成固定竖直姿态，")
    print("再用 W/S/A/D/↑↓ 把吸盘尖对到 ArUco 中心；调好后关闭窗口。")
    print()
    mc = MyCobot280(args.port, args.baud, timeout=0.5)
    time.sleep(0.5)
    if not ensure_power(mc):
        print("[X] 机械臂未上电")
        mc.close()
        return None
    try:
        jog_until_close(mc)
        flange = au.read_stable_coords(mc)
    finally:
        mc.close()
    return flange


def load_aruco_refs(out_dir):
    path = os.path.join(out_dir, "aruco_refs.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("markers", {})
    except Exception:
        return {}


def write_tool_from_refs(args, flange):
    """用自动相机模型下的 ArUco 位置和人工对准法兰，综合出工具偏移。"""
    refs = load_aruco_refs(args.out_dir)
    near = (float(flange[0]), float(flange[1]))
    print()
    print("=" * 64)
    print(" 第三步：综合人工对准 + 自动相机模型")
    print("=" * 64)
    print(f"人工对准法兰: ({flange[0]:.2f},{flange[1]:.2f},{flange[2]:.2f})  "
          f"姿态=({flange[3]:.2f},{flange[4]:.2f},{flange[5]:.2f})")
    if not refs:
        print("[X] 自动采点没有生成 ArUco 参考，工具偏移未更新。")
        return 2
    candidates = []
    for mid, info in refs.items():
        q = info["q"]
        d = math.hypot(q[0] - near[0], q[1] - near[1])
        candidates.append((d, int(mid), q, info))
    candidates.sort(key=lambda c: c[0])
    print("自动相机模型下看到的 ArUco：")
    for d, mid, q, info in candidates:
        print(f"  id={mid} Q=({q[0]:.1f},{q[1]:.1f})  "
              f"距法兰 {d:.1f}mm  样本={info['n']}  gap={info['gap']:.2f}mm")
    d, mid, q, info = candidates[0]
    dx = q[0] - flange[0]
    dy = q[1] - flange[1]
    ori = [float(v) for v in flange[3:6]]
    tool_len = math.hypot(dx, dy)
    print(f"选中 ArUco id={mid}（距法兰 {d:.1f}mm）")
    print(f"tool = Q - 法兰 = ({dx:+.2f},{dy:+.2f})mm  长度 {tool_len:.2f}mm")

    data = {
        "dx": round(float(dx), 2),
        "dy": round(float(dy), 2),
        "orientation": [round(v, 2) for v in ori],
        "ref": "aruco+auto",
        "marker_id": int(mid),
        "note": (f"{time.strftime('%Y-%m-%d %H:%M')} 联合标定："
                 f"人工法兰({flange[0]:.1f},{flange[1]:.1f},{flange[2]:.1f})，"
                 f"自动相机模型下 ArUco id={mid} "
                 f"Q=({q[0]:.1f},{q[1]:.1f})，tool=Q-flange；"
                 f"orientation 为人工对准姿态，必须配套使用。"),
    }
    if os.path.exists(TOOL_PATH):
        shutil.copy2(TOOL_PATH, TOOL_PATH + ".bak")
    with open(TOOL_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[完成] 相机模型 + 工具偏移已更新；旧工具备份为 tool_xy.json.bak")
    print(f"       工具文件: {TOOL_PATH}")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="联合标定：先人工对准 ArUco，再自动宽范围采点，最后综合")
    parser.add_argument("--port", default=find_arm_port() or "COM6")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--cam0", type=int, default=None)
    parser.add_argument("--cam1", type=int, default=None)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--span", type=float, default=20.0)
    parser.add_argument("--z-span", type=float, default=60.0)
    parser.add_argument("--z-down", type=float, default=0.0)
    parser.add_argument("--speed", type=int, default=20)
    parser.add_argument("--settle", type=float, default=0.15)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--out-dir", default=DATA_DIR)
    parser.add_argument("--min-area", type=int, default=None)
    parser.add_argument("--ori-tol", type=float, default=5.0)
    args = parser.parse_args()

    from camera_select import resolve_camera_indices
    args.cam0, args.cam1 = resolve_camera_indices(
        args.cam0, args.cam1, fallback=(0, 1), log=print)

    min_area = (args.min_area if args.min_area is not None
                else scaled_min_area(args.width, args.height))

    print("=" * 64)
    print(" 联合标定：人工对准 -> 自动采点 -> 综合")
    print("=" * 64)
    print("第一步不需要清空工作台；第二步会移动机械臂，需要清空。")
    print()

    flange = manual_align(args)
    if flange is None:
        print("[X] 人工对准失败")
        return 2

    refs_path = os.path.join(args.out_dir, "aruco_refs.json")
    if os.path.exists(refs_path):
        print()
        print("[i] 已有自动采点结果 data/aruco_refs.json，"
              "本次跳过重复相机采点，直接用它和刚才的人工对准综合。")
        print("    相机/底座动过、需要重采时，删除 data/aruco_refs.json 再运行。")
        return write_tool_from_refs(args, flange)

    try:
        input("请把物块/障碍物移出工作区，按回车开始自动相机标定"
              "（Ctrl+C 取消）: ")
    except (EOFError, KeyboardInterrupt):
        print("\n已取消自动标定；工具偏移未更新。")
        return 1

    args.wide = True
    args.full = True
    args.yes = True
    rc = camera_calibration(args, min_area)
    if rc != 0:
        return rc

    return write_tool_from_refs(args, flange)


if __name__ == "__main__":
    raise SystemExit(main())
