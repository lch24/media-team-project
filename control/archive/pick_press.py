# -*- coding: utf-8 -*-
"""压紧吸盘后抓取：当前位置（已压住物块）-> 开泵 -> 抬升 -> 停留 -> 放回 -> 关泵。

适用场景:
    软吸盘吸力弱，必须压紧物块才能密封，仅接触不行。
    运行前把吸盘尖端压在物块顶面中心（可以用 locate3d.py --hover -3 下压）。

用法:
    python pick_press.py
    python pick_press.py --press 2 --hold 3
    python pick_press.py --lift-angles -15.4 -5.0 -75.9 -17.3 0.3 -18.5

说明:
    --lift-angles 默认是这台机械臂在当前物块位姿下验证过的悬停关节角。
    如果物块位置变了，先用 locate3d.py --hover 100 悬停，记下它的 IK 角度，
    再传进来；或者用 --cartesian 让脚本用 send_coords 抬升（可能横向漂移）。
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


def set_pump(mc, pump_pin, valve_pin, on, valve_on=True):
    value = 0 if on else 1
    valve_value = value if valve_on else 1 - value
    if on:
        mc.set_basic_output(valve_pin, valve_value)
        time.sleep(0.3)
        mc.set_basic_output(pump_pin, value)
    else:
        mc.set_basic_output(pump_pin, value)
        time.sleep(0.3)
        mc.set_basic_output(valve_pin, value)


def main():
    parser = argparse.ArgumentParser(description="压紧吸盘后抓取验证")
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--pump-pin", type=int, default=5)
    parser.add_argument("--valve-pin", type=int, default=2)
    parser.add_argument("--valve", choices=["on", "off"], default="on",
                        help="开泵时阀是否通电，默认 on")
    parser.add_argument("--press", type=float, default=0.0,
                        help="再下压多少 mm（当前已在压紧位时可设 0）")
    parser.add_argument("--lift-angles", type=float, nargs=6,
                        default=[-15.4, -5.0, -75.9, -17.3, 0.3, -18.5],
                        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
                        help="抬升到的悬停关节角")
    parser.add_argument("--cartesian", action="store_true",
                        help="改用 send_coords 抬升 100mm（可能横向漂移）")
    parser.add_argument("--lift", type=float, default=100.0,
                        help="--cartesian 时的抬升高度")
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
        print(" 压紧吸盘抓取验证")
        print("=" * 60)
        print(f"当前位置: {[round(v, 1) for v in coords[:3]]}")
        print(f"当前姿态: {[round(v, 1) for v in coords[3:6]]}")
        print(f"泵 pin={args.pump_pin}  阀 pin={args.valve_pin}  阀={args.valve}")
        print(f"抬升: {'send_coords' if args.cartesian else 'send_angles'}")

        if not args.yes:
            try:
                input("确认吸盘已经压紧物块后按回车（Ctrl+C 取消）: ")
            except EOFError:
                print("已取消")
                return 0

        if args.press > 0:
            press_target = [coords[0], coords[1], coords[2] - args.press] + coords[3:6]
            print(f"[..] 再下压 {args.press:g}mm -> {[round(v, 1) for v in press_target[:3]]}")
            mc.send_coords(press_target, args.speed, 0)
            time.sleep(1.5)
            print("    现在:", [round(v, 1) for v in (read_coords(mc) or coords)[:3]])

        print("[..] 开阀 + 开泵")
        set_pump(mc, args.pump_pin, args.valve_pin, True, args.valve == "on")
        time.sleep(1.2)

        if args.cartesian:
            lift_target = [coords[0], coords[1], coords[2] + args.lift] + coords[3:6]
            print(f"[..] 抬升 -> {[round(v, 1) for v in lift_target[:3]]}")
            mc.send_coords(lift_target, args.speed, 0)
            time.sleep(4.0)
        else:
            lift_angles = [float(v) for v in args.lift_angles]
            print(f"[..] 抬升到悬停关节角 {[round(v, 1) for v in lift_angles]}")
            mc.send_angles(lift_angles, args.speed, _async=True)
            ok, cur = wait_angles(mc, lift_angles, timeout=20.0)
            print(f"    到位: {ok}  {None if cur is None else [round(v, 1) for v in cur]}")

        print(f"[..] 保持 {args.hold:g}s")
        time.sleep(max(0.1, args.hold))

        print("[..] 放回起始位姿")
        mc.send_angles(start_angles, args.speed, _async=True)
        wait_angles(mc, start_angles, timeout=20.0)

        print("[..] 关泵 + 关阀")
        set_pump(mc, args.pump_pin, args.valve_pin, False, args.valve == "on")
        print("[OK] 完成")
        return 0
    finally:
        try:
            set_pump(mc, args.pump_pin, args.valve_pin, False, args.valve == "on")
        except Exception:
            pass
        try:
            mc.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
