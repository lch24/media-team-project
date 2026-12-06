# -*- coding: utf-8 -*-
"""02 连接与状态读取（不会让机械臂运动）。

用法:
    python 02_connect_test.py                  # 自动探测串口
    python 02_connect_test.py --port COM5      # 指定串口
    python 02_connect_test.py --led            # 额外做一次 LED 亮灭

只做:
    - 建立连接
    - 读取 is_power_on / 角度 / 坐标 / 系统版本 / 错误码
    - 可选: 控制顶部 LED 变色一次
"""

import argparse
import time

from common import add_connection_args, connect, print_state, safe_close


def main():
    parser = argparse.ArgumentParser(description="连接机械臂并读取状态（不会运动）")
    add_connection_args(parser)
    parser.add_argument("--led", action="store_true", help="额外做一次 LED 亮灭测试")
    args = parser.parse_args()

    print("=" * 60)
    print(" myCobot 280 M5 测试 02: 连接与状态读取")
    print("=" * 60)
    print("本脚本不会发送任何运动指令。")
    print()

    mc = connect(port=args.port, baud=args.baud)
    if mc is None:
        print()
        print("[X] 连接失败。先运行 python 01_list_ports.py 检查端口。")
        return 1

    try:
        print()
        print("[OK] 连接成功，当前状态:")
        state = print_state(mc)

        if args.led:
            print()
            print("[..] LED 测试: 绿色亮 1 秒")
            try:
                mc.set_color(0, 255, 0)
                time.sleep(1.0)
                mc.set_color(0, 0, 0)
                print("[OK] LED 指令已发送（如果灯没亮，可能是固件差异，不影响运动控制）")
            except Exception as e:
                print(f"[!] LED 测试失败: {e}")

        print()
        if state["angles"] is None:
            print("[!] 读不到角度，说明通信可能不完整。请检查:")
            print("    - 是否选错端口（Basic 与 Atom 两个口）")
            print("    - 机械臂是否处于 USB UART 模式")
            print("    - 波特率是否为 115200（M5）")
            return 1

        print("[OK] 读取测试通过，通信正常。")
        print("     下一步:")
        print("       python 02_connect_test.py --led   # 先验证 LED")
        print("       python 03_joint_motion_test.py    # 再做小幅关节运动")
        return 0
    finally:
        safe_close(mc)


if __name__ == "__main__":
    raise SystemExit(main())
