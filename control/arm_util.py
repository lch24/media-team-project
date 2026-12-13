# -*- coding: utf-8 -*-
"""机械臂运动、吸泵、接触检测、LED 复核的公共函数。"""

import time

import cv2

from calibration import detect_led_center
from stereo import triangulate

PUMP_PIN = 5
VALVE_PIN = 2


def read_coords(mc):
    c = mc.get_coords()
    if isinstance(c, (list, tuple)) and len(c) == 6 and c[0] != -1:
        return [float(v) for v in c]
    return None


def read_stable_coords(mc, settle=0.5, tol=0.5, tries=10):
    last = None
    for _ in range(tries):
        c = read_coords(mc)
        if c is not None:
            if last is not None and max(abs(c[i] - last[i]) for i in range(3)) <= tol:
                return c
            last = c
        time.sleep(settle)
    return last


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


def open_camera(index, width, height, warmup=15):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(warmup):
        cap.read()
        time.sleep(0.02)
    return cap


def fresh_frames(caps, flush=3):
    frames = []
    for cap in caps:
        f = None
        for _ in range(flush):
            ok, f = cap.read()
        frames.append(f)
    return frames


def set_pump(mc, on):
    """开：关阀再开泵；关：停泵、短暂开阀泄压、再关阀。"""
    if on:
        mc.set_basic_output(VALVE_PIN, 1)
        time.sleep(0.2)
        mc.set_basic_output(PUMP_PIN, 0)
    else:
        mc.set_basic_output(PUMP_PIN, 1)
        time.sleep(0.2)
        mc.set_basic_output(VALVE_PIN, 0)
        time.sleep(0.4)
        mc.set_basic_output(VALVE_PIN, 1)


def wait_settled(mc, settle=2, eps=0.3, timeout=10.0, poll=0.15):
    """等机械臂停稳：连续 settle 次读数变化 < eps mm 就返回。

    比等关节角容差可靠——有些姿态机械臂只能到附近，永远等不到 1°。
    先确认机械臂动过（避免刚发指令还没起步就误判为停稳）；
    位移很小或超过 1.2s 仍没动，也允许返回。
    """
    t0 = time.time()
    start = None
    last = None
    stable = 0
    moved = False
    while time.time() - t0 < timeout:
        c = read_coords(mc)
        if c is not None:
            if start is None:
                start = c
            if not moved and max(abs(c[i] - start[i]) for i in range(3)) > 0.5:
                moved = True
            if last is not None and max(abs(c[i] - last[i]) for i in range(3)) <= eps:
                stable += 1
                if stable >= settle and (moved or time.time() - t0 > 1.2):
                    return c
            else:
                stable = 0
            last = c
        time.sleep(poll)
    return last


def move_to(mc, xyz, ori, speed=15, timeout=10.0):
    angles = read_angles(mc)
    if angles is None:
        return None
    target = [float(xyz[0]), float(xyz[1]), float(xyz[2])] + [float(v) for v in ori]
    ik = mc.solve_inv_kinematics(target, angles)
    if (not isinstance(ik, (list, tuple)) or len(ik) != 6
            or any(float(v) == -1 for v in ik)):
        return None
    ik = [float(v) for v in ik]
    mc.send_angles(ik, speed, _async=True)
    wait_settled(mc, timeout=timeout)
    return read_coords(mc)


def hold_current(mc, ori):
    c = read_coords(mc)
    a = read_angles(mc)
    if c is None or a is None:
        return
    ik = mc.solve_inv_kinematics([c[0], c[1], c[2]] + [float(v) for v in ori], a)
    if (isinstance(ik, (list, tuple)) and len(ik) == 6
            and all(float(v) != -1 for v in ik)):
        mc.send_angles([float(v) for v in ik], 10, _async=True)
        time.sleep(0.4)


def approach_z(mc, xy, ori, candidates=(260.0, 250.0, 240.0, 230.0, 220.0)):
    """返回 xy 上方第一个 IK 可达的安全高度。"""
    angles = read_angles(mc)
    if angles is None:
        return None
    for z in candidates:
        ik = mc.solve_inv_kinematics([float(xy[0]), float(xy[1]), float(z)]
                                     + [float(v) for v in ori], angles)
        if (isinstance(ik, (list, tuple)) and len(ik) == 6
                and all(float(v) != -1 for v in ik)):
            return float(z)
    return None


def align_xy(mc, want_xy, ori, speed=10, tol=0.8, rounds=2):
    """闭环把实际法兰 XY 修到 want_xy。"""
    for _ in range(rounds):
        c = read_coords(mc)
        if c is None:
            return None
        ex, ey = want_xy[0] - c[0], want_xy[1] - c[1]
        if abs(ex) <= tol and abs(ey) <= tol:
            return c
        c = move_to(mc, [c[0] + ex, c[1] + ey, c[2]], ori, speed)
        if c is None:
            return None
    return read_coords(mc)


def align_z(mc, xy, ori, z_target, tol=2.0, rounds=3, speed=10):
    """闭环把实际法兰 z 修到 z_target。

    从目标上方 15mm 开始逐步逼近，避免一开始就压到目标下面；
    低处 IK 跟踪有时会让实际 z 比命令低十几毫米，闭环会按实际误差修正。
    """
    z_cmd = float(z_target) + 15.0
    actual = None
    for _ in range(rounds):
        moved = move_to(mc, [float(xy[0]), float(xy[1]), z_cmd], ori,
                        speed, timeout=12.0)
        if moved is None:
            return None
        actual = read_coords(mc)
        if actual is None:
            return None
        err = actual[2] - float(z_target)
        if abs(err) <= tol:
            return actual
        z_cmd -= err * 0.8
    return actual


def descend_to_contact_ex(mc, xy, ori, z_start, z_floor,
                          step=1.2, speed=8, settle=0.18,
                          lag_mm=2.5, stall_mm=0.35):
    """开泵慢速下压，返回 (实际坐标, 状态)。

    状态:
      contact_lag    实际 z 滞后目标超过 lag_mm，明确接触；
      contact_stall  实际 z 连续两步基本不动，明确碰到东西；
      blocked_error  中途出现碰撞/限位错误码，可能已经接触；
      blocked_drift  中途姿态漂，可能已经接触；
      no_ik          中途 IK 无解，可能已经接触；
      floor          到下限仍没有接触；
      read_fail      读不到坐标/关节。
    """
    z = float(z_start)
    if read_coords(mc) is None:
        return None, "read_fail"
    lag_hits = 0
    stall_hits = 0
    last_z = None
    n = max(1, int(round((z_start - z_floor) / step)))
    for i in range(n):
        z -= step
        target = [float(xy[0]), float(xy[1]), z] + [float(v) for v in ori]
        a = read_angles(mc)
        if a is None:
            return read_coords(mc), "read_fail"
        ik = mc.solve_inv_kinematics(target, a)
        if (not isinstance(ik, (list, tuple)) or len(ik) != 6
                or any(float(v) == -1 for v in ik)):
            print(f"  [停止] IK 无解 z={z:.1f}")
            return read_coords(mc), "no_ik"
        mc.send_angles([float(v) for v in ik], speed, _async=True)
        time.sleep(settle)
        c = read_coords(mc)
        err = mc.get_error_information()
        if c is None:
            return None, "read_fail"
        drift = max(ang_diff(c[3 + j], ori[j]) for j in range(3))
        if err in (1, 2, 3, 4, 5, 6, 16, 17, 18, 19, 32, 33):
            print(f"  [停止] 错误码 {err}，当前 z={c[2]:.1f}")
            return c, "blocked_error"
        if drift > 8.0:
            print(f"  [停止] 姿态漂 {drift:.1f}°，当前 z={c[2]:.1f}")
            return c, "blocked_drift"

        lag = c[2] - z
        if i >= 3 and lag > lag_mm:
            lag_hits += 1
            if lag_hits >= 2:
                print(f"  [接触] 滞后判据：目标 z={z:.1f}，"
                      f"实际 z={c[2]:.1f}，滞后 {lag:.1f}mm")
                hold_current(mc, ori)
                return read_coords(mc), "contact_lag"
        else:
            lag_hits = 0

        # 实际 z 停住（不是单纯滞后）：软物体或被挡住时滞后可能很小
        if last_z is not None and i >= 4:
            if abs(c[2] - last_z) < stall_mm:
                stall_hits += 1
                if stall_hits >= 2:
                    print(f"  [接触] 停顿判据：实际 z 连续停在 "
                          f"{c[2]:.1f}，目标 z={z:.1f}")
                    hold_current(mc, ori)
                    return read_coords(mc), "contact_stall"
            else:
                stall_hits = 0
        last_z = c[2]
    hold_current(mc, ori)
    print("  [到下限] 未检测到明确接触（继续交给调用方判断）")
    return read_coords(mc), "floor"


def probable_contact(status, coords, z_floor, z_start=None,
                     min_progress=0.0, margin=3.0):
    """把下降结束状态换算成“是否应保留泵”的判断。"""
    if status in ("contact_lag", "contact_stall"):
        return True
    if status in ("blocked_error", "blocked_drift", "no_ik"):
        if coords is None or float(coords[2]) <= float(z_floor) + margin:
            return False
        if z_start is not None and float(z_start) - float(coords[2]) < min_progress:
            return False
        return True
    return False


def descend_to_contact(mc, xy, ori, z_start, z_floor,
                       step=1.2, speed=8, settle=0.18, lag_mm=2.5):
    """兼容旧调用：只返回是否明确/大概率接触。"""
    coords, status = descend_to_contact_ex(
        mc, xy, ori, z_start, z_floor, step=step, speed=speed,
        settle=settle, lag_mm=lag_mm)
    return coords, probable_contact(status, coords, z_floor, z_start)


def led_triangulate(model0, model1, frames, min_area=625):
    """两张画面里的 LED 三角化，返回 (q, gap) 或 None。"""
    leds = [detect_led_center(f, min_area=min_area) for f in frames]
    if leds[0] is None or leds[1] is None:
        return None
    q, gap, _ = triangulate(model0, (leds[0]["u"], leds[0]["v"]),
                            model1, (leds[1]["u"], leds[1]["v"]))
    return q, gap


DEFAULT_JOG_HINT = (
    "W/S 肩部   A/D 底座   ↑/↓ 肘部   ←/→ 腕俯仰\n"
    "Q/E J4 腕转   Z/C J6 末端转\n"
    "调好后直接关闭本窗口")

# 吸嘴竖直朝下的固定姿态（rx≈-180, ry≈0），工具标定/抓取/放 bin 都用它。
PICK_ORI = [-179.65, 0.85, 67.06]
# 相机 LED 采点姿态（这个腕姿下末端 LED 朝向两台相机）；和 PICK_ORI 分开。
SWEEP_ORI = [178.3, 9.0, 86.4]


def jog_window(mc, title="键盘遥操", hint=None, record_keys=None,
               on_record=None, command_queue=None, snap_ori=None):
    """Tkinter 键盘遥操，关闭窗口后返回。

    snap_ori: 固定腕姿；按 V 把当前 xyz 用这个姿态重解，之后只微调位置。
    record_keys: {"1": "binA", ...}，窗口内按这些键会调用 on_record(label)；
    on_record(label) 在 Tk 主线程执行，返回的字符串显示在窗口状态栏；
    command_queue: queue.Queue，从终端线程 put(label) 记录，put("QUIT") 关闭窗口。
    """
    import queue as queue_mod
    import tkinter as tk

    target = [float(v) for v in mc.get_angles()]
    pressed = set()
    record_pressed = set()
    keymap = {
        "w": (1, +1), "s": (1, -1),
        "a": (0, +1), "d": (0, -1),
        "up": (2, +1), "down": (2, -1),
        "left": (4, -1), "right": (4, +1),
        "q": (3, -1), "e": (3, +1),
        "z": (5, -1), "c": (5, +1),
    }
    record_keys = record_keys or {}
    snap_ori = ([float(v) for v in snap_ori]
                if snap_ori is not None else None)

    root = tk.Tk()
    root.title(title)
    root.geometry("680x280")
    root.attributes("-topmost", True)
    tk.Label(root, text=hint or DEFAULT_JOG_HINT,
             font=("Microsoft YaHei", 11), justify="center").pack(expand=True)
    coord_text = tk.StringVar(value="")
    tk.Label(root, textvariable=coord_text, fg="#333333",
             font=("Consolas", 10)).pack()
    status = tk.StringVar(value="")
    tk.Label(root, textvariable=status, fg="#1a56db",
             font=("Microsoft YaHei", 11)).pack(pady=(0, 10))

    def do_record(label):
        if on_record is None:
            return
        status.set(f"正在记录 {label} ...")
        try:
            message = on_record(label)
        except Exception as exc:
            message = f"记录失败: {exc}"
        status.set(message or f"已记录 {label}")

    def on_press(event):
        key = event.keysym.lower()
        if key == "v" and snap_ori is not None:
            try:
                c = read_coords(mc)
                a = read_angles(mc)
                if c is not None and a is not None:
                    ik = mc.solve_inv_kinematics(
                        [c[0], c[1], c[2]] + snap_ori, a)
                    if (isinstance(ik, (list, tuple)) and len(ik) == 6
                            and all(float(v) != -1 for v in ik)):
                        target[:] = [float(v) for v in ik]
                        mc.send_angles(target, 20, _async=True)
                        status.set("已切成固定竖直腕姿；"
                                   "再用 W/S/A/D/↑↓ 微调位置")
                    else:
                        status.set("该点固定腕姿 IK 无解，先移动一点再按 V")
            except Exception as exc:
                status.set(f"摆正失败: {exc}")
            return
        if key in record_keys:
            if key not in record_pressed:
                record_pressed.add(key)
                do_record(record_keys[key])
        elif key in keymap:
            pressed.add(key)

    def on_release(event):
        key = event.keysym.lower()
        pressed.discard(key)
        record_pressed.discard(key)

    def on_focus_out(*_):
        pressed.clear()

    tick_count = 0

    def tick():
        nonlocal tick_count
        if command_queue is not None:
            try:
                item = command_queue.get_nowait()
            except queue_mod.Empty:
                item = None
            if item == "QUIT":
                root.destroy()
                return
            if item:
                do_record(item)
        if pressed:
            new = list(target)
            for key in pressed:
                idx, sign = keymap[key]
                new[idx] = max(-168.0, min(168.0, new[idx] + sign * 1.5))
            if any(abs(new[i] - target[i]) > 1e-6 for i in range(6)):
                target[:] = new
                try:
                    mc.send_angles(target, 20, _async=True)
                except Exception:
                    pass
        tick_count += 1
        if snap_ori is not None and tick_count % 5 == 0:
            try:
                c = read_coords(mc)
                if c is not None:
                    coord_text.set(
                        f"x={c[0]:7.1f} y={c[1]:7.1f} z={c[2]:6.1f} | "
                        f"rx={c[3]:7.1f} ry={c[4]:6.1f} rz={c[5]:6.1f}")
            except Exception:
                pass
        root.after(100, tick)

    root.bind("<KeyPress>", on_press)
    root.bind("<KeyRelease>", on_release)
    root.bind("<FocusOut>", on_focus_out)
    root.focus_force()
    root.after(0, tick)
    root.mainloop()
