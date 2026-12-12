# -*- coding: utf-8 -*-
"""验证标定：把 ArUco 标记的像素坐标映射为机械臂坐标，可选移动到标记上方。

用法:
    python validate_mapping.py                          # 只打印标记的映射结果
    python validate_mapping.py --marker-id 2
    python validate_mapping.py --marker-id 2 --move     # 移动到标记上方 z=150
    python validate_mapping.py --u 385.5 --v 369.8 --z 0 --move

注意:
    - --move 会真正移动机械臂，请确认周围安全
    - 相机画面里的标记可能被裁掉；以实际检测到的 id 为准
    - 当前姿态与标定时不同时，夹爪偏移会变化，结果可能变差
"""

import argparse
import json
import os
import time

import cv2

from pymycobot.mycobot280 import MyCobot280

from calibration import CameraModel, detect_aruco_markers


def load_calibration(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return CameraModel.from_dict(data), data


def read_coords(mc):
    c = mc.get_coords()
    if isinstance(c, (list, tuple)) and len(c) == 6:
        return [float(v) for v in c]
    return None


def wait_coords(mc, target, tol=4.0, timeout=30.0):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        c = read_coords(mc)
        if c is not None:
            last = c
            if max(abs(c[i] - target[i]) for i in range(3)) <= tol:
                return True, c
        time.sleep(0.2)
    return False, last


def grab_frame(cap, discard=8):
    for _ in range(discard):
        cap.read()
        time.sleep(0.03)
    ok, frame = cap.read()
    return frame if ok else None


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


def main():
    parser = argparse.ArgumentParser(description="验证像素 -> 机械臂坐标映射")
    parser.add_argument("--calib", default="data/calibration.json", help="标定文件")
    parser.add_argument("--camera", type=int, default=None, help="覆盖相机索引")
    parser.add_argument("--marker-id", type=int, default=None,
                        help="要用哪个 ArUco id；默认取第一个检测到的")
    parser.add_argument("--u", type=float, default=None, help="手动指定像素 u")
    parser.add_argument("--v", type=float, default=None, help="手动指定像素 v")
    parser.add_argument("--z", type=float, default=None,
                        help="目标像素所在平面高度(mm)，默认用标定文件的 board_z")
    parser.add_argument("--port", default="COM5", help="机械臂串口")
    parser.add_argument("--baud", type=int, default=115200, help="波特率")
    parser.add_argument("--move", action="store_true", help="移动到映射点上方的 hover_z")
    parser.add_argument("--hover-z", type=float, default=150.0, help="悬停高度(mm)")
    parser.add_argument("--speed", type=int, default=8, help="移动速度")
    parser.add_argument("--hold", type=float, default=4.0, help="悬停秒数")
    parser.add_argument("--yes", action="store_true", help="跳过确认")
    args = parser.parse_args()

    model, data = load_calibration(args.calib)
    z_target = args.z if args.z is not None else float(data.get("board_z", 0.0))
    camera_index = args.camera if args.camera is not None else model.camera_index
    if camera_index is None:
        camera_index = 1

    print("=" * 64)
    print(" 验证像素 -> 机械臂坐标映射")
    print("=" * 64)
    print(f"标定文件: {os.path.abspath(args.calib)}")
    print(f"模型: c=({model.cx:.1f},{model.cy:.1f}) H={model.H:.1f}mm "
          f"z_ref={model.z_ref:.1f}mm")
    print(f"标定姿态: {data.get('orientation')}")
    print(f"目标平面 z={z_target:.1f}mm  相机 index={camera_index}")
    print()

    pixel = None
    marker = None

    if args.u is not None and args.v is not None:
        pixel = (args.u, args.v)
        print(f"手动像素: ({args.u:.1f}, {args.v:.1f})")
    else:
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, model.image_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, model.image_height)
        if not cap.isOpened():
            print(f"[X] 打不开相机 index={camera_index}")
            return 1
        for _ in range(25):
            cap.read()
            time.sleep(0.02)
        frame = grab_frame(cap, discard=10)
        cap.release()
        if frame is None:
            print("[X] 相机读不到画面")
            return 1

        markers = detect_aruco_markers(frame)
        print(f"检测到 {len(markers)} 个 ArUco:")
        for m in markers:
            print(f"  id={m['id']}  center=({m['center'][0]:.1f},{m['center'][1]:.1f})")
        if not markers:
            print("[X] 没有检测到 ArUco 标记。检查相机画面/光照/字典。")
            return 1
        if args.marker_id is not None:
            marker = next((m for m in markers if m["id"] == args.marker_id), None)
            if marker is None:
                print(f"[X] 没有找到 id={args.marker_id}")
                return 1
        else:
            marker = markers[0]
        pixel = tuple(marker["center"])
        print(f"使用 marker id={marker['id']} pixel=({pixel[0]:.1f},{pixel[1]:.1f})")

    x, y = model.map_pixel(pixel[0], pixel[1], z_target=z_target)
    print()
    print(f"[OK] 像素 {pixel} @ z={z_target:.1f}mm -> 机械臂 XY = ({x:.2f}, {y:.2f}) mm")
    print(f"     距底座半径 = {(x*x+y*y)**0.5:.1f} mm")

    if not args.move:
        print("\n未移动机械臂。确认坐标合理后，加 --move 可悬停到该点上方。")
        return 0

    rx, ry, rz = data.get("orientation") or [0, 0, 0]
    target = [x, y, args.hover_z, rx, ry, rz]
    print()
    print("安全提示: 机械臂将移动到标记上方，请清空周围并保持距离。")
    if not args.yes:
        try:
            input("按回车开始移动（Ctrl+C 取消）: ")
        except EOFError:
            print("已取消")
            return 1

    mc = MyCobot280(args.port, args.baud, timeout=0.3)
    time.sleep(0.5)
    if not ensure_power(mc):
        print("[X] 机械臂未上电")
        mc.close()
        return 1
    start = read_coords(mc)
    if start is None:
        print("[X] 读不到机械臂坐标")
        mc.close()
        return 1
    print(f"起始坐标: {[round(v,1) for v in start]}")
    print(f"悬停目标: {[round(v,1) for v in target]}")

    cap = None
    try:
        mc.send_coords(target, args.speed, 0)
        reached, cur = wait_coords(mc, target)
        err = mc.get_error_information()
        print(f"到位: {reached}  实际: "
              f"{None if cur is None else [round(v,1) for v in cur[:3]]}  error: {err}")
        if err == 33:
            print("    提示: error 33 是逆解/线性相邻解警告，本次仍可能到达；不是碰撞。")
        elif err not in (0, None):
            print(f"    [!] 错误码 {err}")

        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, model.image_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, model.image_height)
        if cap.isOpened():
            frame = grab_frame(cap, discard=10)
            if frame is not None:
                os.makedirs("data/validation", exist_ok=True)
                p = os.path.join("data/validation",
                                 time.strftime("hover_%Y%m%d_%H%M%S.png"))
                cv2.imwrite(p, frame)
                print(f"    悬停画面: {os.path.abspath(p)}")
        print(f"    保持 {args.hold:g} 秒 ...")
        time.sleep(max(0.1, args.hold))
    except KeyboardInterrupt:
        print("\n[!] 中断")
    finally:
        print("回到起始位姿 ...")
        try:
            mc.send_coords(start, 10, 0)
            ok, cur = wait_coords(mc, start, tol=5.0, timeout=30.0)
            print(f"  返回: {ok}  {None if cur is None else [round(v,1) for v in cur[:3]]}")
        except Exception as e:
            print(f"  [X] 返回失败: {e}")
        if cap is not None:
            cap.release()
        mc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
