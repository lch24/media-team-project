# -*- coding: utf-8 -*-
"""吸泵抓取验证：在当前位置开泵 -> 抬升 -> 停留 -> 放回 -> 关泵。

前提: 机械臂尖端已经停在物块顶面中心（例如用 locate3d.py --hover 0 下探过）。

用法:
    python pick_test.py
    python pick_test.py --lift 100 --hold 3 --speed 8
    python pick_test.py --pump-pin 5 --valve-pin 2 --active 0
"""

import argparse
import time

from pymycobot.mycobot280 import MyCobot280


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


def wait_angles(mc, target, tol=3.0, timeout=20.0, poll=0.2):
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


def set_pump(mc, pump_pin, valve_pin, on):
    """on=True: 阀打开 + 泵启动（低电平有效）；on=False: 全部关闭。"""
    value = 0 if on else 1
    if on:
        mc.set_basic_output(valve_pin, value)
        time.sleep(0.3)
        mc.set_basic_output(pump_pin, value)
    else:
        mc.set_basic_output(pump_pin, value)
        time.sleep(0.3)
        mc.set_basic_output(valve_pin, value)


def main():
    parser = argparse.ArgumentParser(description="吸泵抓取验证")
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--pump-pin", type=int, default=5)
    parser.add_argument("--valve-pin", type=int, default=2)
    parser.add_argument("--lift", type=float, default=100.0, help="抬升高度 mm")
    parser.add_argument("--hold", type=float, default=3.0, help="抬起后停留秒数")
    parser.add_argument("--speed", type=int, default=8)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    mc = MyCobot280(args.port, args.baud, timeout=0.4)
    time.sleep(0.5)
    start_angles = None
    try:
        coords = read_coords(mc)
        start_angles = read_angles(mc)
        if coords is None or start_angles is None:
            print("[X] 读不到机械臂状态")
            return 2

        print("=" * 60)
        print(" 吸泵抓取验证")
        print("=" * 60)
        print(f"当前位置: {[round(v, 1) for v in coords[:3]]}")
        print(f"当前姿态: {[round(v, 1) for v in coords[3:6]]}")
        print(f"泵 pin={args.pump_pin}  阀 pin={args.valve_pin}  抬升={args.lift:g}mm")
        print()
        print("请确认吸盘尖端就在物块顶面中心，周围没有障碍。")

        if not args.yes:
            try:
                input("确认后按回车开始（Ctrl+C 取消）: ")
            except EOFError:
                print("已取消")
                return 0

        print("[..] 开阀 + 开泵")
        set_pump(mc, args.pump_pin, args.valve_pin, True)
        time.sleep(1.0)

        target = [coords[0], coords[1], coords[2] + args.lift] + coords[3:6]
        ik = mc.solve_inv_kinematics(target, start_angles)
        if (not isinstance(ik, (list, tuple)) or len(ik) != 6
                or any(float(v) == -1 for v in ik)):
            print(f"[X] 抬升 IK 无解: {ik!r}")
            return 3
        ik = [float(v) for v in ik]
        print(f"[..] 抬升到 {[round(v, 1) for v in target[:3]]}")
        mc.send_angles(ik, args.speed, _async=True)
        ok, cur = wait_angles(mc, ik, timeout=20.0)
        print(f"    到位: {ok}  {None if cur is None else [round(v, 1) for v in cur]}")
        if args.hold > 0:
            print(f"[..] 保持 {args.hold:g}s")
            time.sleep(args.hold)

        print("[..] 放回起始位姿")
        mc.send_angles(start_angles, args.speed, _async=True)
        wait_angles(mc, start_angles, timeout=20.0)

        print("[..] 关泵 + 关阀")
        set_pump(mc, args.pump_pin, args.valve_pin, False)
        print("[OK] 完成")
        return 0
    finally:
        try:
            set_pump(mc, args.pump_pin, args.valve_pin, False)
        except Exception:
            pass
        try:
            mc.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
