# -*- coding: utf-8 -*-
"""持续开泵，直到 Ctrl+C。只控制泵/阀，不移动机械臂。

用法:
    python pump_hold.py                 # 泵 G5 + 阀 G2 都通电（和 05_pump_test.py 一致）
    python pump_hold.py --valve off     # 泵开、阀不通电（如果阀是泄压阀，吸力可能更强）
    python pump_hold.py --no-valve      # 只开泵，完全不碰阀
    python pump_hold.py --driver atom   # 末端 IO：泵 33、阀 23
    python pump_hold.py --active 1      # 反相（低电平关、高电平开）

停止:
    Ctrl+C。脚本退出前会把泵和阀都关掉。
    如果脚本被强制结束（直接关终端/任务管理器），泵可能保持开启；
    必要时断电，或运行 05_pump_test.py 让脚本把 IO 复位。
"""

import argparse
import time

from pymycobot.mycobot280 import MyCobot280


def set_output(mc, driver, pin, value):
    if driver == "atom":
        return mc.set_digital_output(pin, value)
    return mc.set_basic_output(pin, value)


def main():
    parser = argparse.ArgumentParser(description="持续开泵，Ctrl+C 停止")
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--driver", choices=["basic", "atom"], default="basic",
                        help="basic=M5 底部 IO（默认），atom=末端 IO")
    parser.add_argument("--pump-pin", type=int, default=None,
                        help="泵引脚；basic 默认 5，atom 默认 33")
    parser.add_argument("--valve-pin", type=int, default=None,
                        help="阀引脚；basic 默认 2，atom 默认 23")
    parser.add_argument("--valve", choices=["on", "off"], default="on",
                        help="开泵时阀的状态：on=也通电（默认），off=不通电")
    parser.add_argument("--no-valve", action="store_true", help="完全不操作阀")
    parser.add_argument("--active", type=int, choices=[0, 1], default=0,
                        help="有效电平：0=低电平开（默认）")
    parser.add_argument("--reassert", type=float, default=1.0,
                        help="每隔多少秒重发一次开泵指令，默认 1s")
    args = parser.parse_args()

    pump_pin = args.pump_pin if args.pump_pin is not None else (
        33 if args.driver == "atom" else 5)
    valve_pin = args.valve_pin if args.valve_pin is not None else (
        23 if args.driver == "atom" else 2)
    active = args.active
    idle = 1 - active
    valve_value = active if args.valve == "on" else idle

    mc = MyCobot280(args.port, args.baud, timeout=0.4)
    time.sleep(0.5)
    try:
        print("=" * 60)
        print(" 持续开泵（Ctrl+C 停止）")
        print("=" * 60)
        print(f"驱动={args.driver}  泵 pin={pump_pin}  有效电平={active}")
        if args.no_valve:
            print("阀: 不操作")
        else:
            print(f"阀 pin={valve_pin}  状态={args.valve}（值={valve_value}）")
        print()
        print("开始前确认吸盘已经贴住物块。Ctrl+C 退出。")
        print()

        if not args.no_valve:
            set_output(mc, args.driver, valve_pin, valve_value)
            time.sleep(0.3)
        set_output(mc, args.driver, pump_pin, active)
        print("泵已开启，持续运行 ...", flush=True)

        t0 = time.time()
        last_print = 0.0
        while True:
            # 定期重发，防止固件/IO 状态被重置
            if not args.no_valve:
                set_output(mc, args.driver, valve_pin, valve_value)
            set_output(mc, args.driver, pump_pin, active)
            now = time.time()
            if now - last_print >= 5.0:
                print(f"  运行中 {now - t0:.0f}s ...", flush=True)
                last_print = now
            time.sleep(max(0.2, args.reassert))
    except KeyboardInterrupt:
        print("\n[..] Ctrl+C，正在关闭泵/阀 ...", flush=True)
    finally:
        try:
            set_output(mc, args.driver, pump_pin, idle)
        except Exception:
            pass
        if not args.no_valve:
            try:
                set_output(mc, args.driver, valve_pin, idle)
            except Exception:
                pass
        try:
            mc.close()
        except Exception:
            pass
        print("[OK] 已关闭")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
