# -*- coding: utf-8 -*-
"""复位到关节零位（home pose）。

设计目的
--------
之前的 send_angles(..., speed, _async=False) 会等待固件回复；
如果固件不回复（模式不对/Atom 异常/运动被拒绝），脚本会一直卡住。
本脚本改用 _async=True 发送，不等待回复，然后轮询角度并超时退出，
这样即使机械臂不动，脚本也会在 timeout 后正常结束并打印诊断信息。

用法
----
    python reset_home.py
    python reset_home.py --speed 20 --timeout 30
    python reset_home.py --read-only
    python reset_home.py --port COM5 --baud 115200

注意
----
    - 零位是六个关节角 = 0，不是 send_coords 的 (0,0,0) 坐标原点。
    - 运行前请确认机械臂周围没有障碍物；断电时注意扶住机械臂。
    - 如果脚本报告“没有检测到任何运动”，请检查屏幕模式（USB UART）
      和末端 Atom 状态，而不是反复重发指令。
"""

import argparse
import time

from pymycobot.mycobot280 import MyCobot280

from serial_port import find_arm_port


def read_angles(mc):
    a = mc.get_angles()
    if isinstance(a, (list, tuple)) and len(a) == 6:
        try:
            return [float(v) for v in a]
        except (TypeError, ValueError):
            return None
    return None


def main():
    parser = argparse.ArgumentParser(description="复位到关节零位（home）")
    parser.add_argument("--port", default=find_arm_port() or "COM6",
                        help="机械臂串口，默认自动识别")
    parser.add_argument("--baud", type=int, default=115200, help="波特率，默认 115200")
    parser.add_argument("--speed", type=int, default=20, help="速度 1-100，默认 20")
    parser.add_argument("--timeout", type=float, default=30.0, help="等待秒数，默认 30")
    parser.add_argument("--poll", type=float, default=0.5, help="轮询间隔，默认 0.5s")
    parser.add_argument("--tol", type=float, default=2.0, help="到位容差（度），默认 2")
    parser.add_argument("--read-only", action="store_true", help="只读状态，不发送运动指令")
    parser.add_argument("--yes", action="store_true", help="跳过确认")
    args = parser.parse_args()

    print("=" * 60)
    print(" 机械臂复位到关节零位")
    print("=" * 60)
    print(f"串口: {args.port} @ {args.baud}")
    print(f"速度: {args.speed}  超时: {args.timeout:g}s  容差: {args.tol:g}deg")
    print()

    mc = MyCobot280(args.port, args.baud, timeout=0.4)
    time.sleep(0.5)

    try:
        power = mc.is_power_on()
        print(f"is_power_on = {power!r}")
        if power != 1:
            print("[X] 机械臂未上电，退出。")
            return 1

        initial = read_angles(mc)
        coords = mc.get_coords()
        print(f"当前角度: {initial}")
        print(f"当前坐标: {coords}")
        print(f"错误码: {mc.get_error_information()}")

        if args.read_only:
            print("\n--read-only，不发送运动指令。")
            return 0

        if initial is None:
            print("[X] 读不到角度，无法判断运动，退出。")
            return 1

        print()
        print("将发送: send_angles([0,0,0,0,0,0], %d, _async=True)" % args.speed)
        print("如果机械臂没有反应，脚本会在超时后退出，不会卡死。")
        if not args.yes:
            try:
                input("确认安全后按回车开始（Ctrl+C 取消）: ")
            except EOFError:
                print("已取消")
                return 1

        try:
            mc.send_angles([0, 0, 0, 0, 0, 0], args.speed, _async=True)
        except Exception as e:
            print(f"[X] 发送零位指令失败: {type(e).__name__}: {e}")
            return 2

        start = time.time()
        last_print = 0.0
        moved = False
        last_angles = initial
        while time.time() - start < args.timeout:
            a = read_angles(mc)
            now = time.time()
            if a is not None:
                last_angles = a
                delta = max(abs(a[i] - initial[i]) for i in range(6))
                zero_err = max(abs(v) for v in a)
                if delta > 0.5:
                    moved = True
                if moved and (now - last_print >= 2.0):
                    print(f"  [{now - start:5.1f}s] 角度: "
                          f"{[round(v,1) for v in a]}  最大零位误差: {zero_err:.1f}deg")
                    last_print = now
                if zero_err <= args.tol:
                    print()
                    print(f"[OK] 已到达零位，用时 {now - start:.1f}s")
                    print(f"     最终角度: {[round(v,1) for v in a]}")
                    return 0
            time.sleep(args.poll)

        print()
        print(f"[!] {args.timeout:g}s 内未到达零位。")
        print(f"    最后角度: {last_angles}")
        try:
            print(f"    错误码: {mc.get_error_information()}")
        except Exception:
            pass
        if not moved:
            print("    没有检测到任何运动。可能原因:")
            print("      - 屏幕不在 USB UART 模式（Transponder 页面下运动指令不会执行）")
            print("      - 末端 Atom 状态异常（屏幕显示 Atom: no）")
            print("      - 固件处于保护/异常状态，需要重启或 MyStudio 检查")
        else:
            print("    检测到运动但未到零位，可能被碰撞保护/限位阻止。")
        return 2

    except KeyboardInterrupt:
        print("\n[!] 用户中断。未发送额外运动指令。")
        return 130
    finally:
        try:
            mc.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
