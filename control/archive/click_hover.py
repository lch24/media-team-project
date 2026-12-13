# -*- coding: utf-8 -*-
"""点击目标 → 悬停 → 可选竖直下压 + 反馈停止。

流程:
    1. 脚本先把机械臂移到安全位（不挡相机）；
    2. 弹出两台相机画面，你在两张图里点击同一个目标点；
    3. 三角化该点，机械臂移到该点上方 --hover-z 处；
    4. 终端 Enter：先快下到估计接触点上方，再 1mm 步进慢下；
    5. 错误码/姿态漂/z 不跟随就停；可选关阀开泵。

用法:
    python click_hover.py
    python click_hover.py --pump-on-stop
"""

import argparse
import json
import os
import time

import cv2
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


def wait_stable(mc, timeout=12.0, settle=1.0, eps=2.5):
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


def wait_angles(mc, target, tol=3.0, timeout=20.0, poll=0.25):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        a = read_angles(mc)
        if a is not None:
            last = a
            if max(abs(a[i] - target[i]) for i in range(6)) <= tol:
                return True, a
        time.sleep(poll)
    return False, last


def ang_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def hold_current(mc, ori):
    """把目标锁到当前实际位姿，取消最后一条继续下压的指令。"""
    c = read_coords(mc)
    a = read_angles(mc)
    if c is None or a is None:
        return
    target = [c[0], c[1], c[2]] + [float(v) for v in ori]
    ik = mc.solve_inv_kinematics(target, a)
    if (isinstance(ik, (list, tuple)) and len(ik) == 6
            and all(float(v) != -1 for v in ik)):
        mc.send_angles([float(v) for v in ik], 10, _async=True)
        print("已锁定当前实际位姿，取消残余下压目标")


def descend(mc, xy, z_start, ori, args, q_z):
    """先快下到估计接触点上方 fast_margin，再慢速步进直到反馈停止。"""
    ori = [float(v) for v in ori]

    # 1) 快下：双目估的深度 + 法兰到尖端的有效偏移，一次 IK 多关节同时走
    contact_est = float(q_z) + args.tool_offset
    pre = contact_est + args.fast_margin
    pre = min(pre, z_start - 10.0)
    pre = max(pre, args.z_min + 5.0)
    print(f"估算接触法兰 z≈{contact_est:.1f}mm，快下到 {pre:.1f}mm ...")
    fast_ok = False
    angles = read_angles(mc)
    if angles is not None:
        target = [float(xy[0]), float(xy[1]), pre] + ori
        ik = mc.solve_inv_kinematics(target, angles)
        if (isinstance(ik, (list, tuple)) and len(ik) == 6
                and all(float(v) != -1 for v in ik)):
            mc.send_angles([float(v) for v in ik], args.fast_speed, _async=True)
            time.sleep(args.fast_settle)
            fast_actual = read_coords(mc)
            print("快下后:", None if fast_actual is None
                  else [round(v, 1) for v in fast_actual])
            if fast_actual is not None:
                z_start = fast_actual[2]
                fast_ok = True
        else:
            print("快下 IK 无解，直接从悬停慢下")
    if not fast_ok:
        print("快下未执行，直接从悬停慢下")

    z = float(z_start)
    stall = 0
    steps = max(1, int(round(args.press_max / args.press_step)))
    print(f"慢下: 步长 {args.press_step}mm，最大 {args.press_max}mm，"
          f"z 下限 {args.z_min}mm")
    for i in range(1, steps + 1):
        z -= args.press_step
        if z < args.z_min:
            print(f"[停止] 到达 z 下限 {args.z_min}mm")
            break
        target = [float(xy[0]), float(xy[1]), z] + ori
        angles = read_angles(mc)
        if angles is None:
            print("[停止] 读不到关节角")
            break
        ik = mc.solve_inv_kinematics(target, angles)
        if (not isinstance(ik, (list, tuple)) or len(ik) != 6
                or any(float(v) == -1 for v in ik)):
            print(f"[停止] 下压 IK 无解: {ik!r}")
            break
        mc.send_angles([float(v) for v in ik], args.press_speed, _async=True)
        time.sleep(args.press_settle)
        actual = read_coords(mc)
        err = mc.get_error_information()
        if actual is None:
            print("[停止] 读不到实际位姿")
            break
        drift = max(ang_diff(actual[3 + j], ori[j]) for j in range(3))

        if err in (1, 2, 3, 4, 5, 6, 16, 17, 18, 19):
            print(f"[反馈] 错误码 {err}（限位/碰撞），停止")
            break
        if err in (32, 33):
            print(f"[反馈] 错误码 {err}（IK/线性无解），停止")
            break
        if drift > args.press_ori_tol:
            print(f"[反馈] 姿态漂 {drift:.1f}° > {args.press_ori_tol}°，停止")
            break
        if actual[2] > z + args.press_stall_mm:
            stall += 1
            if stall >= args.stall_steps:
                print(f"[反馈] 实际 z 不跟随（目标 {z:.1f}，实际 {actual[2]:.1f}），停止")
                break
        else:
            stall = 0

        if i % 5 == 0:
            print(f"  下压 {i * args.press_step:5.1f}mm  "
                  f"目标 z={z:7.1f}  实际 z={actual[2]:7.1f}  "
                  f"误差={err}  姿态漂={drift:.1f}°")

    hold_current(mc, ori)
    final = read_coords(mc)
    print(f"[停止] 最终实际 z≈{None if final is None else round(final[2], 1)}mm")
    if args.pump_on_stop:
        try:
            # 吸的时候关阀，避免泄压阀漏气
            mc.set_basic_output(args.valve_pin, 1)
            time.sleep(0.2)
            mc.set_basic_output(args.pump_pin, 0)
            print("泵已开启（关阀吸，--pump-on-stop）")
        except Exception as e:
            print(f"[!] 开泵失败: {e}")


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


def measure_led(cam0, cam1, width, height, model0, model1):
    """当前位姿下检测两台相机的 LED，三角化出实际法兰位置。"""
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
    parser = argparse.ArgumentParser(description="点击目标上方悬停")
    parser.add_argument("--model0", default=os.path.join(DATA_DIR, "dual_cam0.json"))
    parser.add_argument("--model1", default=os.path.join(DATA_DIR, "dual_cam1.json"))
    parser.add_argument("--port", default=find_arm_port() or "COM6")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--cam0", type=int, default=None)
    parser.add_argument("--cam1", type=int, default=None)
    parser.add_argument("--away", type=float, nargs=3,
                        default=[213.6, -63.1, 151.4],
                        metavar=("X", "Y", "Z"),
                        help="先移开的安全位")
    parser.add_argument("--hover-z", type=float, default=180.0,
                        help="悬停的法兰 z，默认 180mm")
    parser.add_argument("--speed", type=int, default=15)
    parser.add_argument("--tool-offset", type=float, default=151.6,
                        help="竖直接触常数 K：接触法兰 z = 物块顶面 Q.z + K，"
                             "2026-12-13 实测 151.6mm（旧默认 50 已作废）")
    parser.add_argument("--fast-margin", type=float, default=20.0,
                        help="快下停在估计接触点上方多少 mm，默认 20")
    parser.add_argument("--fast-speed", type=int, default=30,
                        help="快下速度，默认 30")
    parser.add_argument("--fast-settle", type=float, default=1.2,
                        help="快下后等待秒数，默认 1.2")
    parser.add_argument("--press-step", type=float, default=1.0,
                        help="慢下步长 mm，默认 1")
    parser.add_argument("--press-speed", type=int, default=6,
                        help="下压速度，默认 6")
    parser.add_argument("--press-settle", type=float, default=0.4,
                        help="每步等待秒数，默认 0.4")
    parser.add_argument("--press-max", type=float, default=100.0,
                        help="最大下压量 mm，默认 100")
    parser.add_argument("--z-min", type=float, default=60.0,
                        help="法兰 z 下限，默认 60mm")
    parser.add_argument("--press-ori-tol", type=float, default=6.0,
                        help="下压时允许的姿态漂移（度），默认 6")
    parser.add_argument("--press-stall-mm", type=float, default=2.0,
                        help="实际 z 落后目标超过该值算一次受阻，默认 2")
    parser.add_argument("--stall-steps", type=int, default=2,
                        help="连续受阻多少步后停止，默认 2（避免压太深触发碰撞回退）")
    parser.add_argument("--pump-on-stop", action="store_true",
                        help="停止时开泵")
    parser.add_argument("--pump-pin", type=int, default=5)
    parser.add_argument("--valve-pin", type=int, default=2)
    parser.add_argument("--tool-dx", type=float, default=None,
                        help="工具横向偏移 dx（尖端相对 LED），默认读 data/tool_xy.json")
    parser.add_argument("--tool-dy", type=float, default=None,
                        help="工具横向偏移 dy（尖端相对 LED）")
    parser.add_argument("--tool-xy", default=os.path.join(DATA_DIR, "tool_xy.json"),
                        help="工具偏移文件，默认 data/tool_xy.json")
    parser.add_argument("--no-led-check", action="store_true",
                        help="不做悬停后的 LED 视觉复核")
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
        try:
            mc.set_color(0, 0, 255)
            time.sleep(0.3)
        except Exception:
            pass
        cur = read_coords(mc)
        angles = read_angles(mc)
        if cur is None or angles is None:
            print("[X] 读不到机械臂状态")
            return 2

        # 先把机械臂移到安全位，别挡相机
        away = [float(args.away[0]), float(args.away[1]),
                float(args.away[2])] + [float(v) for v in cur[3:6]]
        print(f"先移到安全位 {[round(v, 1) for v in away[:3]]} ...")
        mc.send_coords(away, 15, 0)
        last = wait_stable(mc, timeout=12.0)
        print("移开后:", None if last is None else [round(v, 1) for v in last])
        angles = read_angles(mc)
        if angles is None:
            print("[X] 读不到移开后的关节角")
            return 2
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

    win0 = f"cam0 (index {cam0}) - click the target"
    win1 = f"cam1 (index {cam1}) - click the target"
    cv2.namedWindow(win0, cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow(win1, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win0, make_cb(0))
    cv2.setMouseCallback(win1, make_cb(1))
    cv2.moveWindow(win0, 0, 0)
    cv2.moveWindow(win1, 60, 60)

    print("在两张画面里点击同一个目标点；Enter 确认，r 重选，Esc 取消。")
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
    ori = model0.orientation
    if ori is None:
        print("[X] 模型里没有记录标定姿态")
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
                print(f"使用 tool_xy 里配套姿态: {[round(v, 1) for v in ori]}")
        except Exception as e:
            print(f"[!] 读取 tool_xy 失败: {e}")
    target_xy = [float(q[0]) - tool_dx, float(q[1]) - tool_dy]
    target = [target_xy[0], target_xy[1], float(args.hover_z)] + [float(v) for v in ori]

    print()
    print(f"工具偏移: dx={tool_dx:.1f}mm dy={tool_dy:.1f}mm  "
          f"（目标 = Q − tool）")
    print(f"点击像素: cam0=({p0[0]:.2f},{p0[1]:.2f})  "
          f"cam1=({p1[0]:.2f},{p1[1]:.2f})")
    print(f"三角化 Q = ({q[0]:.2f}, {q[1]:.2f}, {q[2]:.2f})  "
          f"gap={gap:.2f}mm  angle={angle:.1f}deg")
    print(f"悬停目标: {[round(v, 2) for v in target]}")
    print("泵姿态 = 标定姿态（朝下）")

    mc = MyCobot280(args.port, args.baud, timeout=0.4)
    time.sleep(0.5)
    try:
        angles = read_angles(mc)
        if angles is None:
            print("[X] 读不到机械臂状态")
            return 2
        ik = mc.solve_inv_kinematics(target, angles)
        if (not isinstance(ik, (list, tuple)) or len(ik) != 6
                or any(float(v) == -1 for v in ik)):
            print(f"[X] IK 无解: {ik!r}")
            print("    可以换一个 --hover-z 再试。")
            return 4
        ik = [float(v) for v in ik]
        print(f"IK 角度: {[round(v, 1) for v in ik]}")
        mc.send_angles(ik, args.speed, _async=True)
        ok, cur = wait_angles(mc, ik, timeout=20.0)
        print(f"到位: {ok}  {None if cur is None else [round(v, 1) for v in cur]}")
        actual = read_coords(mc)
        if actual is not None:
            drift = max(ang_diff(actual[3 + i], target[3 + i])
                        for i in range(3))
            print(f"实际姿态与目标偏差 {drift:.1f}deg")
            if drift > 5.0:
                print("[!] 泵可能不够竖直；用键盘遥操作微调。")

        actual = read_coords(mc)
        if actual is not None:
            ex = actual[0] - target_xy[0]
            ey = actual[1] - target_xy[1]
            print(f"到位检查: 实际=({actual[0]:.2f},{actual[1]:.2f}) "
                  f"误差=({ex:+.2f},{ey:+.2f})mm")

        z0 = actual[2] if actual is not None else args.hover_z
        try:
            ans = input("按 Enter 开始竖直下压，输入 n 只悬停: ")
        except EOFError:
            ans = "n"
        if ans.strip().lower() != "n":
            descend(mc, (target_xy[0], target_xy[1]), z0, ori, args, q[2])
        else:
            print("只悬停，结束")
    finally:
        mc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
