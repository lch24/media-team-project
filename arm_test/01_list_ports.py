# -*- coding: utf-8 -*-
"""01 环境与串口检查（不会连接或控制机械臂）。

用法:
    python 01_list_ports.py
"""

import sys

import pymycobot

from common import describe_ports, is_bluetooth, likely_arm_ports, ROBOT_CLASS_NAME


def main():
    print("=" * 60)
    print(" myCobot 280 M5 测试 01: 环境与串口检查")
    print("=" * 60)
    print(f"Python    : {sys.version.split()[0]}   ({sys.executable})")
    print(f"pymycobot : {getattr(pymycobot, '__version__', 'unknown')}   "
          f"使用类: {ROBOT_CLASS_NAME}")
    print()

    ports = describe_ports()
    if not ports:
        print("[X] 系统没有枚举到任何串口。")
    else:
        print(f"共发现 {len(ports)} 个串口:")
        for i, p in enumerate(ports, 1):
            if is_bluetooth(p):
                tag = "蓝牙 (自动探测会跳过)"
            elif p["device"] in likely_arm_ports():
                tag = "可能是机械臂"
            else:
                tag = ""
            print(f"  {i}. {p['device']:<8} {p['description']}  {tag}")
            print(f"     HWID: {p['hwid']}")
    print()

    candidates = likely_arm_ports()
    if candidates:
        print(f"[OK] 可能的机械臂端口: {', '.join(candidates)}")
        print(f"     建议下一步: python 02_connect_test.py --port {candidates[0]}")
    else:
        print("[!] 没有识别到明显的机械臂串口。请确认:")
        print("    1. 机械臂已上电，屏幕进入 USB UART 模式")
        print("    2. Type-C 线接在底部 Basic 口")
        print("    3. 已安装 CP210x 或 CH9102 驱动")
        print("    4. 没有其它程序占用串口（如 MyStudio）")
        print("    也可以直接运行: python 02_connect_test.py （自动探测所有非蓝牙串口）")
    print()
    print("提示: 测试过程中请关闭 MyStudio、VSCode 串口监视器等占用串口的程序。")


if __name__ == "__main__":
    main()
