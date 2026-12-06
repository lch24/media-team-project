# -*- coding: utf-8 -*-
"""05 吸泵 IO 测试（只控制泵和泄压阀，不运动机械臂）。

用法:
    python 05_pump_test.py                 # M5 底部 IO: 泵 G5, 阀 G2, 0=开
    python 05_pump_test.py --hold 5
    python 05_pump_test.py --driver atom   # 末端 Atom IO: 泵 33, 阀 23
    python 05_pump_test.py --pump-pin 5 --valve-pin 2 --active 0
    python 05_pump_test.py --no-valve      # 没有泄压阀时只开泵

注意:
    - 不同套件的接线可能不同，先看泵/阀接在哪个 IO 口
    - 官方 M5 示例: 泵接 Basic-G5，泄压阀接 Basic-G2，低电平(0)有效
    - 新固件/AR 版末端 IO: 泵 33，阀 23
    - 如果泵不动作，试试 --active 1 或 --driver atom
    - 不要长时间空转泵
"""

import argparse
import time

from common import add_connection_args, connect, confirm, safe_call, safe_close


def set_output(mc, driver, pin, value):
    if driver == "atom":
        return mc.set_digital_output(pin, value)
    return mc.set_basic_output(pin, value)


def main():
    parser = argparse.ArgumentParser(description="吸泵 IO 测试（机械臂不运动）")
    add_connection_args(parser)
    parser.add_argument("--driver", choices=["basic", "atom"], default="basic",
                        help="basic=M5 底部 IO（默认），atom=末端 IO")
    parser.add_argument("--pump-pin", type=int, default=None,
                        help="泵引脚；basic 默认 5，atom 默认 33")
    parser.add_argument("--valve-pin", type=int, default=None,
                        help="泄压阀引脚；basic 默认 2，atom 默认 23")
    parser.add_argument("--no-valve", action="store_true", help="不使用泄压阀")
    parser.add_argument("--active", type=int, choices=[0, 1], default=0,
                        help="有效电平，0=开（默认，官方 M5 示例），1=开（反相）")
    parser.add_argument("--hold", type=float, default=3.0, help="吸住时长（秒），默认 3")
    parser.add_argument("--yes", action="store_true", help="跳过开始前确认")
    args = parser.parse_args()

    pump_pin = args.pump_pin if args.pump_pin is not None else (33 if args.driver == "atom" else 5)
    valve_pin = args.valve_pin if args.valve_pin is not None else (23 if args.driver == "atom" else 2)
    active = args.active
    idle = 1 - active

    print("=" * 60)
    print(" myCobot 280 M5 测试 05: 吸泵 IO")
    print("=" * 60)
    print(f"驱动方式: {args.driver}   泵引脚: {pump_pin}   有效电平: {active}")
    if args.no_valve:
        print("泄压阀: 不使用")
    else:
        print(f"泄压阀引脚: {valve_pin}")
    print()
    print("测试时会听到泵的声音。可以在吸嘴下放一个轻物块观察是否吸住。")
    print("如果泵不动作，先检查接线，再尝试 --active 1 或 --driver atom。")
    print()

    mc = connect(port=args.port, baud=args.baud)
    if mc is None:
        print()
        print("[X] 连接失败。先运行 python 02_connect_test.py。")
        return 1

    try:
        power = safe_call(mc.is_power_on)
        print(f"当前 is_power_on = {power!r}（泵由 Basic IO 供电，通常不影响）")
        print()

        if not confirm("按回车开始吸泵测试（Ctrl+C 可中止）: ", args.yes):
            print("已取消。")
            return 0

        try:
            if not args.no_valve:
                print(f"[..] 打开泄压阀: pin {valve_pin} <- {active}", flush=True)
                set_output(mc, args.driver, valve_pin, active)
                time.sleep(0.3)

            print(f"[..] 打开吸泵: pin {pump_pin} <- {active}", flush=True)
            set_output(mc, args.driver, pump_pin, active)
            print(f"    保持 {args.hold:g} 秒 ...", flush=True)
            time.sleep(max(0.1, args.hold))

            print("[..] 关闭吸泵 ...", flush=True)
            set_output(mc, args.driver, pump_pin, idle)
            time.sleep(0.3)

            if not args.no_valve:
                print("[..] 关闭泄压阀 ...", flush=True)
                set_output(mc, args.driver, valve_pin, idle)

            print()
            print("[OK] 吸泵测试指令已发送完毕。")
            return 0
        except Exception as e:
            print(f"[X] 吸泵控制失败: {type(e).__name__}: {e}")
            print("    请检查引脚编号、驱动方式(--driver)和有效电平(--active)。")
            return 2
        finally:
            # 无论成功失败，都尝试把泵和阀关掉
            try:
                set_output(mc, args.driver, pump_pin, idle)
            except Exception:
                pass
            if not args.no_valve:
                try:
                    set_output(mc, args.driver, valve_pin, idle)
                except Exception:
                    pass
    finally:
        safe_close(mc)


if __name__ == "__main__":
    raise SystemExit(main())
