# -*- coding: utf-8 -*-
"""自动采集标定点：机械臂走一组安全位姿，相机检测末端 LED，保存坐标对。

用法:
    python collect_points.py --camera 1 --yes
    python collect_points.py --port COM5 --camera 0 --yes
    python collect_points.py --out data/points_20261210.json

安全:
    - 默认只在 z=140~200mm 高度移动，高于桌面物块
    - 速度 8，逐点等待到位
    - Ctrl+C 或出错时都会尝试回到起始位姿

注意:
    - 机械臂必须已上电并处于 USB UART 模式
    - 相机索引可能随插拔变化；今天（2026-12-10）索引 0/1 都是场景相机
"""

import argparse
import json
import os
import time

import cv2

from pymycobot.mycobot280 import MyCobot280

from calibration import detect_led_center, detect_aruco_markers


# 绝对坐标 (x, y, z)，单位 mm。
# 这些点覆盖 x=160~200、y=-20~60、z=140~200，保证 LED 在相机视野内且有高度差。
DEFAULT_GRID = [
    (160, -20, 150),
    (180, -20, 150),
    (200, -20, 140),
    (160, 0, 150),
    (180, 0, 150),
    (200, 0, 140),
    (170, 0, 170),
    (170, 0, 200),
    (160, 20, 150),
    (180, 20, 150),
    (200, 20, 140),
    (170, 40, 150),
    (170, 60, 150),
]


def read_coords(mc):
    c = mc.get_coords()
    if isinstance(c, (list, tuple)) and len(c) == 6:
        return [float(v) for v in c]
    return None


def wait_coords(mc, target, tol=4.0, timeout=25.0, poll=0.2):
    start = time.time()
    last = None
    while time.time() - start < timeout:
        c = read_coords(mc)
        if c is not None:
            last = c
            if max(abs(c[i] - target[i]) for i in range(3)) <= tol:
                return True, c
        time.sleep(poll)
    return False, last


def grab_frame(cap, discard=6, delay=0.03):
    for _ in range(discard):
        cap.read()
        time.sleep(delay)
    ok, frame = cap.read()
    return frame if ok else None


def ensure_power(mc):
    try:
        status = mc.is_power_on()
    except Exception:
        status = None
    if status == 1:
        return True
    print(f"[..] is_power_on={status!r}，尝试 power_on()")
    try:
        mc.power_on()
        time.sleep(2.0)
        status = mc.is_power_on()
    except Exception as e:
        print(f"[X] power_on 失败: {e}")
        return False
    return status == 1


def main():
    parser = argparse.ArgumentParser(description="自动采集像素-机械臂坐标标定点")
    parser.add_argument("--port", default="COM5", help="机械臂串口，默认 COM5")
    parser.add_argument("--baud", type=int, default=115200, help="波特率，默认 115200")
    parser.add_argument("--camera", type=int, default=1, help="相机索引，默认 1")
    parser.add_argument("--width", type=int, default=1280, help="图像宽度，默认 1280")
    parser.add_argument("--height", type=int, default=720, help="图像高度，默认 720")
    parser.add_argument("--out", default="data/calibration_points.json",
                        help="保存的标定点 JSON")
    parser.add_argument("--debug-dir", default="data/debug",
                        help="调试图保存目录")
    parser.add_argument("--speed", type=int, default=8, help="移动速度 1-100，默认 8")
    parser.add_argument("--yes", action="store_true", help="跳过开始前确认")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    os.makedirs(args.debug_dir, exist_ok=True)

    print("=" * 64)
    print(" myCobot 280 M5 标定数据采集")
    print("=" * 64)
    print(f"机械臂: {args.port} @ {args.baud}")
    print(f"相机: index={args.camera}, {args.width}x{args.height}")
    print()
    print("安全提示:")
    print("  1. 清空机械臂周围和桌面上的物品")
    print("  2. 手离开机械臂运动范围，随时准备切断电源")
    print("  3. 本脚本只在 z=140~200mm 高度移动")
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

    start = read_coords(mc)
    if start is None:
        print("[X] 读不到机械臂坐标。请确认机械臂处于 USB UART 模式。")
        mc.close()
        return 1
    print(f"起始坐标: {[round(v, 1) for v in start]}")
    orientation = start[3:6]

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        print(f"[X] 打不开相机 index={args.camera}")
        mc.close()
        return 1
    for _ in range(25):
        cap.read()
        time.sleep(0.02)

    reference = grab_frame(cap, discard=10)
    if reference is None:
        print("[X] 相机读不到画面")
        cap.release()
        mc.close()
        return 1
    ref_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "reference.png")
    cv2.imwrite(ref_path, reference)
    markers = detect_aruco_markers(reference)
    print(f"参考图: {ref_path}")
    print(f"检测到 ArUco: {[(m['id'], [round(x,1) for x in m['center']]) for m in markers]}")

    points = []
    skipped = []
    try:
        for i, (x, y, z) in enumerate(DEFAULT_GRID, 1):
            target = [x, y, z] + orientation
            print(f"\n[{i}/{len(DEFAULT_GRID)}] -> ({x}, {y}, {z})")
            try:
                mc.send_coords(target, args.speed, 0)  # 0 = 关节插值
                reached, actual = wait_coords(mc, target)
                err = mc.get_error_information()
                print(f"    到位: {reached}  实际: "
                      f"{None if actual is None else [round(v,1) for v in actual[:3]]}  error: {err}")
            except Exception as e:
                print(f"    [X] 移动失败: {e}")
                skipped.append({"target": [x, y, z], "reason": str(e)})
                break

            if actual is None:
                skipped.append({"target": [x, y, z], "reason": "no coords"})
                continue
            if err in (1, 2, 3, 4, 5, 6, 16, 17, 18, 19):
                print(f"    [X] 碰撞/限位错误 {err}，停止采集")
                skipped.append({"target": [x, y, z], "reason": f"error {err}"})
                break

            time.sleep(0.5)
            frame = grab_frame(cap)
            led = detect_led_center(frame) if frame is not None else None
            if led is None and frame is not None:
                time.sleep(0.5)
                frame = grab_frame(cap)
                led = detect_led_center(frame)

            if led is None:
                print("    [--] 未检测到完整 LED，跳过")
                skipped.append({"target": [x, y, z], "reason": "LED not detected"})
                if frame is not None:
                    cv2.imwrite(os.path.join(args.debug_dir, f"skip_{i}.png"), frame)
                continue

            point = {
                "x": float(actual[0]),
                "y": float(actual[1]),
                "z": float(actual[2]),
                "u": float(led["u"]),
                "v": float(led["v"]),
                "led_area": int(led["area"]),
                "led_vmean": float(led["vmean"]),
                "reached": bool(reached),
                "error": int(err) if isinstance(err, int) else err,
            }
            points.append(point)
            print(f"    [OK] LED=({led['u']:.1f},{led['v']:.1f}) area={led['area']}")

            if frame is not None:
                dbg = frame.copy()
                cv2.circle(dbg, (int(led["u"]), int(led["v"])), 8, (0, 255, 0), 2)
                cv2.putText(dbg, f"({actual[0]:.0f},{actual[1]:.0f},{actual[2]:.0f})",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imwrite(os.path.join(args.debug_dir, f"point_{i:02d}.png"), dbg)

    except KeyboardInterrupt:
        print("\n[!] 用户中断，准备回起始位姿")
    finally:
        print("\n[..] 回到起始位姿 ...")
        try:
            mc.send_coords(start, 10, 0)
            ok, cur = wait_coords(mc, start, tol=5.0, timeout=30.0)
            print(f"    返回: {ok}  {None if cur is None else [round(v,1) for v in cur[:3]]}")
        except Exception as e:
            print(f"    [X] 返回失败: {e}")
        cap.release()
        mc.close()

    data = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "port": args.port,
        "baud": args.baud,
        "camera": {"index": args.camera, "width": args.width, "height": args.height},
        "orientation": orientation,
        "start_pose": start,
        "points": points,
        "skipped": skipped,
        "markers": markers,
        "reference_image": os.path.abspath(ref_path),
        "grid": DEFAULT_GRID,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print()
    print(f"[OK] 采集完成: {len(points)} 个有效点，跳过 {len(skipped)} 个")
    print(f"     保存到: {os.path.abspath(args.out)}")
    if len(points) < 6:
        print("[!] 有效点少于 6 个，无法拟合。请检查机械臂/相机视野后重试。")
        return 2
    print("     下一步: python solve_calibration.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
