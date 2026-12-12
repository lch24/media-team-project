# -*- coding: utf-8 -*-
"""双相机采点：机械臂走一组位姿，两台相机同时检测同一个末端标记。

用法:
    python dual_collect.py --cam0 0 --cam1 1 --width 640 --height 480 --yes
    python dual_collect.py --marker aruco --aruco-id 7 --cam0 0 --cam1 1 --yes

保存:
    data/dual_points.json

说明:
    - 记录的是“法兰位姿 + 两台相机的像素”，不是物块坐标。
    - 标定和抓取必须保持同一末端姿态（orientation 会被记录）。
    - 末端标记默认是蓝色 LED；如果只有一台相机能看到 LED，
      在泵背面贴一个小 ArUco，用 --marker aruco --aruco-id 指定。
    - 两台相机在采点前必须都能看到这个标记，否则直接退出。
"""

import argparse
import json
import os
import time

import cv2

from pymycobot.mycobot280 import MyCobot280

from calibration import detect_aruco_markers, detect_led_center
from collect_points import (DEFAULT_GRID, ensure_power, grab_frame,
                            read_coords, wait_coords)


def scaled_min_area(width, height):
    """按分辨率缩放 LED 的最小面积阈值（1280x720 时为 2500）。"""
    scale = min(float(width) / 1280.0, float(height) / 720.0)
    return max(150, int(round(2500.0 * scale * scale)))


def open_camera(index, width, height):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(25):
        cap.read()
        time.sleep(0.02)
    return cap


def detect_marker(frame, mode, aruco_id, min_area):
    if frame is None:
        return None
    if mode == "led":
        led = detect_led_center(frame, min_area=min_area)
        if led is None:
            return None
        return {"u": float(led["u"]), "v": float(led["v"]),
                "area": int(led["area"]), "vmean": float(led["vmean"])}
    for m in detect_aruco_markers(frame):
        if m["id"] == aruco_id:
            return {"u": float(m["center"][0]), "v": float(m["center"][1])}
    return None


def grab_detect(cap, mode, aruco_id, min_area, tries=2):
    """抓一帧并检测；失败时再试一次（自动曝光可能还没稳定）。"""
    frame = None
    marker = None
    for _ in range(tries):
        frame = grab_frame(cap)
        marker = detect_marker(frame, mode, aruco_id, min_area)
        if marker is not None:
            break
        time.sleep(0.2)
    return marker, frame


def save_debug(path, frame):
    if frame is not None:
        cv2.imwrite(path, frame)


def main():
    parser = argparse.ArgumentParser(description="双相机采点（末端标记）")
    parser.add_argument("--port", default="COM5", help="机械臂串口，默认 COM5")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--cam0", type=int, default=0, help="第一台相机索引，默认 0")
    parser.add_argument("--cam1", type=int, default=1, help="第二台相机索引，默认 1")
    parser.add_argument("--width", type=int, default=640, help="采集宽度，默认 640")
    parser.add_argument("--height", type=int, default=480, help="采集高度，默认 480")
    parser.add_argument("--marker", choices=("led", "aruco"), default="led",
                        help="末端标记类型，默认 led")
    parser.add_argument("--aruco-id", type=int, default=None,
                        help="末端 ArUco 的 id（--marker aruco 时必填）")
    parser.add_argument("--min-area", type=int, default=None,
                        help="LED 最小面积，默认按分辨率缩放")
    parser.add_argument("--out", default="data/dual_points.json")
    parser.add_argument("--debug-dir", default="data/debug_dual")
    parser.add_argument("--grid-json", default=None,
                        help="自定义点位 JSON：[[x,y,z], ...] 或 {\"grid\": [...]}")
    parser.add_argument("--speed", type=int, default=15, help="移动速度，默认 15")
    parser.add_argument("--settle", type=float, default=0.3, help="到位后等待秒数")
    parser.add_argument("--save-all", action="store_true", help="保存每一张调试图")
    parser.add_argument("--yes", action="store_true", help="跳过确认")
    args = parser.parse_args()

    if args.marker == "aruco" and args.aruco_id is None:
        parser.error("--marker aruco 时必须指定 --aruco-id")

    min_area = (args.min_area if args.min_area is not None
                else scaled_min_area(args.width, args.height))

    grid = [tuple(float(v) for v in p) for p in DEFAULT_GRID]
    if args.grid_json:
        with open(args.grid_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            raw = raw.get("grid", [])
        grid = [tuple(float(v) for v in p) for p in raw]
        if len(grid) < 6:
            parser.error("自定义网格至少需要 6 个点")
        print(f"自定义网格: {len(grid)} 个点，来自 {args.grid_json}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    os.makedirs(args.debug_dir, exist_ok=True)

    print("=" * 64)
    print(" 双相机采点（末端标记）")
    print("=" * 64)
    print(f"机械臂: {args.port} @ {args.baud}")
    print(f"相机: cam0={args.cam0}, cam1={args.cam1}, "
          f"{args.width}x{args.height}")
    print(f"末端标记: {args.marker}" +
          (f" id={args.aruco_id}" if args.marker == "aruco" else
           f" min_area={min_area}"))
    print()
    print("安全提示:")
    print("  1. 清空机械臂周围和桌面上的物品")
    print("  2. 手离开机械臂运动范围，随时准备切断电源")
    print("  3. 本脚本只在 z=140~200mm 高度移动")
    print()
    print("注意: 标定姿态会被记录下来，抓取时必须保持同一姿态。")
    print()

    if not args.yes:
        try:
            input("确认安全后按回车开始（Ctrl+C 取消）: ")
        except EOFError:
            print("已取消")
            return 1

    mc = MyCobot280(args.port, args.baud, timeout=0.3)
    time.sleep(0.5)
    if not ensure_power(mc):
        print("[X] 机械臂未上电，退出。")
        mc.close()
        return 1

    if args.marker == "led":
        # 末端 LED 默认会变色（蓝/绿/…），固定成蓝色再检测
        try:
            mc.set_color(0, 0, 255)
            time.sleep(0.5)
            print("已把末端 LED 固定为蓝色")
        except Exception as e:
            print(f"[!] set_color 失败，继续尝试检测: {e}")

    start = read_coords(mc)
    if start is None:
        print("[X] 读不到机械臂坐标，确认 USB UART 模式。")
        mc.close()
        return 1
    orientation = start[3:6]
    print(f"起始位姿: {[round(v, 1) for v in start]}")
    print(f"标定姿态: {[round(v, 1) for v in orientation]}")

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
        # 先到第一个点确认两台相机都能看到标记，避免白跑 13 个点
        x0, y0, z0 = grid[0]
        first = [x0, y0, z0] + orientation
        print(f"\n[检查] 移动到第一个点 ({x0}, {y0}, {z0})，"
              "确认两台相机都能看到末端标记 ...")
        mc.send_coords(first, args.speed, 0)
        reached, actual = wait_coords(mc, first, tol=8.0, timeout=8.0)
        print(f"    到位: {reached}  "
              f"实际: {None if actual is None else [round(v, 1) for v in actual[:3]]}")
        time.sleep(args.settle)
        m0, f0 = grab_detect(cap0, args.marker, args.aruco_id, min_area)
        m1, f1 = grab_detect(cap1, args.marker, args.aruco_id, min_area)
        if m0 is None or m1 is None:
            save_debug(os.path.join(args.debug_dir, "check_cam0.png"), f0)
            save_debug(os.path.join(args.debug_dir, "check_cam1.png"), f1)
            print(f"[X] 标记不可见: cam0={'OK' if m0 else 'MISS'}, "
                  f"cam1={'OK' if m1 else 'MISS'}")
            print(f"    调试图保存在: {os.path.abspath(args.debug_dir)}")
            print("    - 一台能看到、另一台看不到: 在泵背面贴小 ArUco，"
                  "用 --marker aruco --aruco-id 重试")
            print("    - 都看不到 LED: 检查 --min-area 或相机曝光")
            print("    - 两台相机必须看到同一个末端标记")
            return 3
        print(f"[OK] cam0=({m0['u']:.1f},{m0['v']:.1f})  "
              f"cam1=({m1['u']:.1f},{m1['v']:.1f})")

        for i, (x, y, z) in enumerate(grid, 1):
            target = [x, y, z] + orientation
            print(f"\n[{i}/{len(grid)}] -> ({x}, {y}, {z})")
            try:
                mc.send_coords(target, args.speed, 0)
                reached, actual = wait_coords(mc, target, tol=8.0, timeout=8.0)
                err = mc.get_error_information()
                print(f"    到位: {reached}  实际: "
                      f"{None if actual is None else [round(v, 1) for v in actual[:3]]}"
                      f"  error: {err}")
            except Exception as e:
                print(f"    [X] 移动失败: {e}")
                break

            if actual is None:
                print("    [--] 读不到坐标，跳过")
                continue
            if err in (1, 2, 3, 4, 5, 6, 16, 17, 18, 19):
                print(f"    [X] 碰撞/限位错误 {err}，停止采集")
                break

            time.sleep(args.settle)
            m0, f0 = grab_detect(cap0, args.marker, args.aruco_id, min_area)
            m1, f1 = grab_detect(cap1, args.marker, args.aruco_id, min_area)

            pose = {
                "target": [x, y, z],
                "actual": [float(v) for v in actual],
                "reached": bool(reached),
                "error": int(err) if isinstance(err, int) else err,
                "cam0": m0,
                "cam1": m1,
            }
            poses.append(pose)
            print(f"    cam0={None if m0 is None else (round(m0['u'], 1), round(m0['v'], 1))}"
                  f"  cam1={None if m1 is None else (round(m1['u'], 1), round(m1['v'], 1))}")

            if args.save_all or m0 is None or m1 is None:
                save_debug(os.path.join(args.debug_dir, f"pose_{i:02d}_cam0.png"), f0)
                save_debug(os.path.join(args.debug_dir, f"pose_{i:02d}_cam1.png"), f1)

    except KeyboardInterrupt:
        print("\n[!] 用户中断，保存已采集的点")
    finally:
        print("\n[..] 回到起始位姿 ...")
        try:
            mc.send_coords(start, 10, 0)
            ok, cur = wait_coords(mc, start, tol=8.0, timeout=15.0)
            print(f"    返回: {ok}  "
                  f"{None if cur is None else [round(v, 1) for v in cur[:3]]}")
        except Exception as e:
            print(f"    [X] 返回失败: {e}")
        cap0.release()
        cap1.release()
        mc.close()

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
        "marker": {"mode": args.marker, "aruco_id": args.aruco_id,
                   "min_area": min_area},
        "orientation": orientation,
        "start_pose": start,
        "grid": [list(p) for p in grid],
        "poses": poses,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    n0 = sum(1 for p in poses if p.get("cam0"))
    n1 = sum(1 for p in poses if p.get("cam1"))
    both = sum(1 for p in poses if p.get("cam0") and p.get("cam1"))
    print()
    print(f"[OK] 采集完成: 共 {len(poses)} 个位姿，"
          f"cam0 有效 {n0}，cam1 有效 {n1}，两台同时有效 {both}")
    print(f"     保存到: {os.path.abspath(args.out)}")
    if n0 < 6 or n1 < 6:
        print("[!] 至少一台相机的有效点少于 6 个，无法拟合。")
        return 2
    print("     下一步: python solve_dual.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
