# -*- coding: utf-8 -*-
"""端到端吸附测试：检测红块 -> 安全接近 -> 慢下压 -> 开泵 -> 抬起验证 -> 放回。

关键点:
    1. 接近路径先竖直抬到 260mm 再横移到物块上方，避免摆臂时把物块碰跑
       （直接走关节插值路径会从物块旁边扫过，实测把红块碰歪过 7~20mm）；
    2. 下压用 1.2mm 步进，连续两步实际 z 都不动才算接触；
       到下限还没接触就放弃、不开泵，避免把“物块被碰跑”误判成吸住；
    3. 吸住后抬起、横移 40mm，再拍两台相机：原像素位置还有红块 => 没吸住；
    4. 吸住就降回接触点放回原位、泄压，最后回起始关节角。
"""

import json
import os
import time

import cv2
import numpy as np

from pymycobot.mycobot280 import MyCobot280

from calibration import CameraModel, detect_led_center
from red_block import detect_red_block
from serial_port import find_arm_port
from stereo import triangulate

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

# 竖直接触常数 K（mm）：接触法兰 z = 物块顶面三角化 z + K。
# 2026-12-13 在本工具+对准姿态下实测 K=151.6（法兰 z=112.9，物块顶面 z=-38.7）。
# 它由工具物理长度和模型 z 基准偏移共同决定，同构工具可复用；脚本仍会打印实测值。
TIP_DZ = 151.6
APPROACH_Z = 240.0   # 抬升/横移的安全高度（260 在新标定姿态下停放位 IK 无解）
SIDE_DX = 40.0       # 吸附验证时的横移距离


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


def wait_angles(mc, target, tol=1.0, timeout=20.0, poll=0.2):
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


def grab_both(cam0, cam1, width, height):
    """依次打开两台相机各抓一帧，返回 [(red, frame), (red, frame)]。"""
    out = []
    for idx in (cam0, cam1):
        cap = open_camera(idx, width, height)
        if cap is None:
            print(f"[X] 打不开相机 index={idx}")
            return None
        red = None
        frame = None
        for _ in range(4):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
                red = detect_red_block(f)
            if red is not None:
                break
            time.sleep(0.1)
        cap.release()
        out.append((red, frame))
    return out


def set_pump(mc, on):
    if on:
        mc.set_basic_output(2, 1)   # 关阀
        time.sleep(0.2)
        mc.set_basic_output(5, 0)   # 开泵
    else:
        mc.set_basic_output(5, 1)   # 停泵
        time.sleep(0.2)
        mc.set_basic_output(2, 0)   # 开阀泄压
        time.sleep(0.4)
        mc.set_basic_output(2, 1)   # 关阀


def move_to(mc, xyz, ori, speed, timeout=20.0):
    """IK + send_angles 到目标位姿，返回到位后的实际坐标。"""
    angles = read_angles(mc)
    if angles is None:
        return None
    target = [float(xyz[0]), float(xyz[1]), float(xyz[2])] + [float(v) for v in ori]
    ik = mc.solve_inv_kinematics(target, angles)
    if (not isinstance(ik, (list, tuple)) or len(ik) != 6
            or any(float(v) == -1 for v in ik)):
        print(f"[X] IK 无解: {[round(v, 1) for v in target[:3]]}")
        return None
    ik = [float(v) for v in ik]
    mc.send_angles(ik, speed, _async=True)
    wait_angles(mc, ik, tol=1.0, timeout=timeout)
    return read_coords(mc)


def hold_current(mc, ori):
    """把目标锁到当前实际位姿，取消残余下压指令。"""
    c = read_coords(mc)
    a = read_angles(mc)
    if c is None or a is None:
        return
    ik = mc.solve_inv_kinematics([c[0], c[1], c[2]] + [float(v) for v in ori], a)
    if (isinstance(ik, (list, tuple)) and len(ik) == 6
            and all(float(v) != -1 for v in ik)):
        mc.send_angles([float(v) for v in ik], 10, _async=True)
        time.sleep(0.4)


def descend_to_contact(mc, xy, ori, z_start, z_floor,
                       step=1.2, speed=8, settle=0.18, lag_mm=2.5):
    """慢速步进下压。实际 z 落后目标超过 lag_mm 连续两步 => 接触。

    空中实测该速度下跟随误差约 ±1.5mm；一碰物块滞后会持续变大，
    所以用绝对滞后而不是“两步都不动”判断，能更早停、少压、少横漂。
    调用前应先开泵：接触瞬间就吸住，不需要靠下压密封。

    返回 (实际坐标, contact)；contact=False 表示走到下限都没碰到东西。
    """
    z = float(z_start)
    prev = read_coords(mc)
    if prev is None:
        return None, False
    lag_hits = 0
    n = max(1, int(round((z_start - z_floor) / step)))
    for i in range(n):
        z -= step
        target = [float(xy[0]), float(xy[1]), z] + [float(v) for v in ori]
        a = read_angles(mc)
        if a is None:
            break
        ik = mc.solve_inv_kinematics(target, a)
        if (not isinstance(ik, (list, tuple)) or len(ik) != 6
                or any(float(v) == -1 for v in ik)):
            print(f"[停止] IK 无解 z={z:.1f}")
            break
        mc.send_angles([float(v) for v in ik], speed, _async=True)
        time.sleep(settle)
        c = read_coords(mc)
        err = mc.get_error_information()
        if c is None:
            print("[停止] 读不到实际位姿")
            break
        drift = max(ang_diff(c[3 + j], ori[j]) for j in range(3))
        if err in (1, 2, 3, 4, 5, 6, 16, 17, 18, 19, 32, 33):
            print(f"[停止] 错误码 {err}")
            break
        if drift > 8.0:
            print(f"[停止] 姿态漂 {drift:.1f}°")
            break
        lag = c[2] - z
        prev = c
        if i >= 3 and lag > lag_mm:
            lag_hits += 1
            if lag_hits >= 2:
                print(f"[接触] 目标 z={z:.1f}，实际 z={c[2]:.1f}，滞后 {lag:.1f}mm")
                hold_current(mc, ori)
                return read_coords(mc), True
        else:
            lag_hits = 0
        if i % 10 == 0:
            print(f"  下 z={z:.1f} 实际 z={c[2]:.1f} 滞后 {lag:+.1f}")
    hold_current(mc, ori)
    print("[未接触] 已到下限，放弃")
    return read_coords(mc), False


def align_xy(mc, want_xy, ori, speed=10, tol=0.8, rounds=2):
    """闭环把实际法兰 XY 修到 want_xy，消除手臂在该姿态下的系统偏差。"""
    for _ in range(rounds):
        c = read_coords(mc)
        if c is None:
            return None
        ex, ey = want_xy[0] - c[0], want_xy[1] - c[1]
        if abs(ex) <= tol and abs(ey) <= tol:
            print(f"XY 已对齐: 误差 ({ex:+.2f},{ey:+.2f})mm")
            return c
        c = move_to(mc, [c[0] + ex, c[1] + ey, c[2]], ori, speed)
        if c is None:
            return None
        print(f"XY 修正: 实际=({c[0]:.2f},{c[1]:.2f}) "
              f"误差=({c[0] - want_xy[0]:+.2f},{c[1] - want_xy[1]:+.2f})mm")
    return read_coords(mc)


def find_side_target(mc, xy, ori):
    """找一个 IK 可达的侧移目标，返回 (目标, 读数) 或 (None, None)。"""
    candidates = [
        (SIDE_DX, 0.0, APPROACH_Z), (-SIDE_DX, 0.0, APPROACH_Z),
        (0.0, SIDE_DX, APPROACH_Z), (0.0, -SIDE_DX, APPROACH_Z),
        (0.0, 60.0, APPROACH_Z), (60.0, 0.0, 230.0),
        (0.0, 60.0, 230.0), (-60.0, 0.0, 230.0),
    ]
    angles = read_angles(mc)
    if angles is None:
        return None
    for dx, dy, z in candidates:
        target = [float(xy[0] + dx), float(xy[1] + dy), float(z)]
        ik = mc.solve_inv_kinematics(target + [float(v) for v in ori], angles)
        if (isinstance(ik, (list, tuple)) and len(ik) == 6
                and all(float(v) != -1 for v in ik)):
            return target, ik
    return None, None


def red_near(red, uv, max_px=15.0):
    if red is None or uv is None:
        return False
    return ((red["u"] - uv[0]) ** 2 + (red["v"] - uv[1]) ** 2) <= max_px ** 2


def load_tool_xy():
    """读工具偏移、配套姿态和人工对准时的 LED 参考位置。"""
    try:
        with open(os.path.join(DATA_DIR, "tool_xy.json"), encoding="utf-8") as f:
            d = json.load(f)
        ori = d.get("orientation")
        if isinstance(ori, (list, tuple)) and len(ori) == 3:
            ori = [float(v) for v in ori]
        else:
            ori = None
        led_xy = d.get("led_xy")
        if isinstance(led_xy, (list, tuple)) and len(led_xy) == 2:
            led_xy = [float(v) for v in led_xy]
        else:
            led_xy = None
        return float(d.get("dx", 0.0)), float(d.get("dy", 0.0)), ori, led_xy
    except Exception:
        return 0.0, 0.0, None, None


def grab_led(cam0, cam1, width, height):
    """两台相机抓图并检测 LED 点阵中心，返回 [(u,v), (u,v)] 或 None。"""
    out = []
    for idx in (cam0, cam1):
        cap = open_camera(idx, width, height)
        if cap is None:
            return None
        led = None
        for _ in range(4):
            ok, f = cap.read()
            if ok and f is not None:
                led = detect_led_center(f, min_area=625)
            if led is not None:
                break
            time.sleep(0.1)
        cap.release()
        out.append(None if led is None else (led["u"], led["v"]))
    return out


def main():
    model0 = CameraModel.load(os.path.join(DATA_DIR, "dual_cam0.json"))
    model1 = CameraModel.load(os.path.join(DATA_DIR, "dual_cam1.json"))
    cam0, cam1 = model0.camera_index, model1.camera_index
    width, height = int(model0.image_width), int(model0.image_height)
    tool_dx, tool_dy, tool_ori, led_ref = load_tool_xy()
    ori = tool_ori if tool_ori is not None else [float(v) for v in model0.orientation]
    print(f"tool=({tool_dx:+.1f},{tool_dy:+.1f}) ori={[round(v, 1) for v in ori]}")

    shots = grab_both(cam0, cam1, width, height)
    if shots is None:
        return 2
    red0, red1 = shots[0][0], shots[1][0]
    print("before red:", red0, red1)
    if red0 is None or red1 is None:
        print("[X] 两台相机没有同时检测到红色物块")
        return 2
    q, gap, angle = triangulate(model0, (red0["u"], red0["v"]),
                                model1, (red1["u"], red1["v"]))
    target_xy = [q[0] - tool_dx, q[1] - tool_dy]
    print(f"Q=({q[0]:.1f},{q[1]:.1f},{q[2]:.1f}) gap={gap:.2f} angle={angle:.1f}")
    print(f"target_xy={np.round(target_xy, 1)}")

    z_contact_est = q[2] + TIP_DZ
    z_fast = z_contact_est + 25.0
    z_floor = z_contact_est - 25.0
    print(f"估计接触法兰 z≈{z_contact_est:.1f}，快下到 {z_fast:.1f}，下限 {z_floor:.1f}")

    mc = MyCobot280(find_arm_port() or "COM7", 115200, timeout=0.5)
    time.sleep(0.5)
    start_angles = read_angles(mc)
    if start_angles is None:
        print("[X] 读不到机械臂状态")
        mc.close()
        return 2
    picked = False
    returned = False
    try:
        mc.set_color(0, 0, 255)
        time.sleep(0.3)

        # 1) 安全接近：先竖直抬到 APPROACH_Z，再横移到目标上方
        cur = read_coords(mc)
        if cur is None:
            print("[X] 读不到当前位姿")
            return 3
        up = move_to(mc, [cur[0], cur[1], APPROACH_Z], ori, 15)
        print("raised:", None if up is None else [round(v, 1) for v in up])
        if up is None:
            return 3
        above = move_to(mc, [target_xy[0], target_xy[1], APPROACH_Z], ori, 15)
        print("above target:", None if above is None else [round(v, 1) for v in above])
        if above is None:
            return 3
        hover_xy = [above[0], above[1]]

        # 2) 快下 + 闭环校 XY + 慢下到接触
        fast = move_to(mc, [hover_xy[0], hover_xy[1], z_fast], ori, 18)
        print("fast-down actual:", None if fast is None else [round(v, 1) for v in fast])
        if fast is None:
            return 3
        aligned = align_xy(mc, target_xy, ori)
        if aligned is None:
            print("[X] XY 修正失败")
            return 3
        hover_xy = [aligned[0], aligned[1]]
        tip_x = aligned[0] + tool_dx
        tip_y = aligned[1] + tool_dy
        print(f"吸盘尖对物块: 尖=({tip_x:.2f},{tip_y:.2f}) "
              f"块=({q[0]:.2f},{q[1]:.2f}) "
              f"误差=({tip_x - q[0]:+.2f},{tip_y - q[1]:+.2f})mm")

        # 非循环验证：重测 LED，和人工对准时的 LED 世界坐标对比。
        # 一致说明机械臂精确复现了人工对准位姿（位置+姿态）。
        if led_ref is not None:
            leds = grab_led(cam0, cam1, width, height)
            if leds and leds[0] and leds[1]:
                q_led, lg, _ = triangulate(model0, leds[0], model1, leds[1])
                ex, ey = q_led[0] - led_ref[0], q_led[1] - led_ref[1]
                print(f"LED 复核: ({q_led[0]:.2f},{q_led[1]:.2f}) "
                      f"相对人工对准 ({ex:+.2f},{ey:+.2f})mm gap={lg:.2f}")
                if abs(ex) > 4.0 or abs(ey) > 4.0:
                    print("[X] 没有复现人工对准位姿，放弃")
                    move_to(mc, [hover_xy[0], hover_xy[1], APPROACH_Z], ori, 15)
                    return 4
            else:
                print("[!] LED 复核未检测到，继续")

        # 先开泵再慢下：一碰到物块就被吸住，不靠下压密封，避免压弯手臂拖走物块
        set_pump(mc, True)
        print("pump on（下压前）, slow descent ...")
        time.sleep(0.8)
        contact, touched = descend_to_contact(mc, hover_xy, ori, aligned[2], z_floor)
        print("contact actual:", None if contact is None else [round(v, 1) for v in contact])
        if contact is None or not touched:
            print("[放弃] 没有接触物块，关泵")
            set_pump(mc, False)
            if contact is not None:
                move_to(mc, [hover_xy[0], hover_xy[1], APPROACH_Z], ori, 15)
            return 1
        z_contact = contact[2]
        print(f"实测接触常数 K = {z_contact - q[2]:.1f}mm "
              f"(接触法兰 z {z_contact:.1f} - 物块顶面 z {q[2]:.1f})")

        # 3) 保持泵开启，抬起、横移后验证
        time.sleep(1.2)
        lift = move_to(mc, [hover_xy[0], hover_xy[1], APPROACH_Z], ori, 12)
        print("lifted actual:", None if lift is None else [round(v, 1) for v in lift])
        side_target, side_ik = find_side_target(mc, hover_xy, ori)
        side = None
        if side_target is not None:
            mc.send_angles([float(v) for v in side_ik], 15, _async=True)
            wait_angles(mc, [float(v) for v in side_ik], tol=1.0, timeout=20.0)
            side = read_coords(mc)
            print(f"side target={[round(v, 1) for v in side_target]} "
                  f"actual={[round(v, 1) for v in side]}")
        else:
            print("[!] 找不到可达的侧移点")
        aside_ok = (side is not None
                    and np.hypot(side[0] - hover_xy[0], side[1] - hover_xy[1]) >= 25.0)

        after = grab_both(cam0, cam1, width, height)
        if after is None:
            print("[X] 验证拍照失败")
            return 3
        a0, a1 = after[0][0], after[1][0]
        print("after red:", a0, a1)
        still0 = red_near(a0, (red0["u"], red0["v"]))
        still1 = red_near(a1, (red1["u"], red1["v"]))
        if not aside_ok:
            print("[!] 没有成功侧移，视觉验证不可靠")
            picked = False
        else:
            picked = not (still0 or still1)
        print(f"原位置残留: cam0={still0} cam1={still1}  =>  "
              f"{'吸住了' if picked else '没吸住'}")

        # 4) 吸住就放回原位再泄压
        if picked:
            move_to(mc, [target_xy[0], target_xy[1], APPROACH_Z], ori, 15)
            placed = move_to(mc, [target_xy[0], target_xy[1], z_contact + 2.0],
                             ori, 8, timeout=15.0)
            print("placed actual:", None if placed is None else [round(v, 1) for v in placed])
            set_pump(mc, False)
            time.sleep(0.4)
            move_to(mc, [target_xy[0], target_xy[1], APPROACH_Z], ori, 15)
            print("released")
        else:
            set_pump(mc, False)

        # 5) 回起始关节角
        mc.send_angles([float(v) for v in start_angles], 20, _async=True)
        wait_angles(mc, [float(v) for v in start_angles], timeout=20.0)
        returned = True
        print("RESULT:", "PICKED" if picked else "NOT PICKED")
    finally:
        try:
            set_pump(mc, False)
        except Exception:
            pass
        try:
            if not returned and start_angles is not None:
                mc.send_angles([float(v) for v in start_angles], 20, _async=True)
                wait_angles(mc, [float(v) for v in start_angles], timeout=15.0)
        except Exception:
            pass
        mc.close()
    return 0 if picked else 1


if __name__ == "__main__":
    raise SystemExit(main())
