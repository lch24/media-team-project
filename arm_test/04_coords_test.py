# -*- coding: utf-8 -*-
"""04 笛卡尔坐标小幅移动测试：沿世界坐标 x/y/z 移动后返回。

用法:
    python 04_coords_test.py                       # 默认沿 x 方向 +10mm
    python 04_coords_test.py --axis z --delta 15
    python 04_coords_test.py --axis y --delta 10 --speed 15

说明:
    - 位移是在当前坐标基础上做增量，再回到原坐标
    - 使用线性模式（mode=1），默认速度 15
    - 单次位移限制 30mm；如需更大请加 --force
"""

import argparse
import time

from common import (
    add_connection_args, connect, confirm, ensure_power_on, format_vec,
    safe_call, safe_close, safe_restore_angles, safe_restore_coords,
    valid_coords, wait_coords,
)

AXES = {"x": 0, "y": 1, "z": 2}


def main():
    parser = argparse.ArgumentParser(description="笛卡尔坐标小幅移动测试")
    add_connection_args(parser)
    parser.add_argument("--axis", choices=list(AXES), default="x",
                        help="移动方向: x/y/z，默认 x")
    parser.add_argument("--delta", type=float, default=10.0,
                        help="位移量（毫米），默认 10，建议 5-30")
    parser.add_argument("--speed", type=int, default=15, help="速度 1-100，默认 15")
    parser.add_argument("--force", action="store_true",
                        help="允许超过 30mm 的位移（不推荐）")
    parser.add_argument("--yes", action="store_true", help="跳过开始前确认")
    args = parser.parse_args()

    if not (1 <= args.speed <= 100):
        print("[X] --speed 必须在 1-100 之间")
        return 1
    if abs(args.delta) < 0.1:
        print("[X] --delta 太小")
        return 1
    if abs(args.delta) > 30 and not args.force:
        print("[X] --delta 超过 30mm。确认安全后可加 --force")
        return 1

    print("=" * 60)
    print(" myCobot 280 M5 测试 04: 笛卡尔坐标小幅移动")
    print("=" * 60)
    print(f"方向: {args.axis}   位移: {args.delta:+.1f} mm   速度: {args.speed}")
    print()
    print("安全提示:")
    print("  1. 确认机械臂当前姿态附近没有障碍物")
    print("  2. 手离开机械臂运动范围，随时准备切断电源")
    print("  3. 如果报 32/33 错误，说明该方向逆解失败，换方向或减小位移")
    print()

    mc = connect(port=args.port, baud=args.baud)
    if mc is None:
        print()
        print("[X] 连接失败。先运行 python 02_connect_test.py。")
        return 1

    initial_coords = None
    initial_angles = None
    try:
        if not ensure_power_on(mc):
            print("[X] 机械臂未上电，无法运动。")
            return 1

        initial_coords = safe_call(mc.get_coords)
        initial_angles = safe_call(mc.get_angles)
        if not valid_coords(initial_coords):
            print("[X] 无法读取初始坐标，测试中止。")
            return 1

        idx = AXES[args.axis]
        target = list(initial_coords)
        target[idx] = initial_coords[idx] + args.delta

        print(f"初始坐标: {format_vec(initial_coords)}")
        print(f"目标坐标: {format_vec(target)}")
        print()

        if not confirm("按回车开始测试（Ctrl+C 可中止）: ", args.yes):
            print("已取消。")
            return 0

        print("[..] 发送线性移动指令 ...", flush=True)
        try:
            mc.send_coords(target, args.speed, 1)
            reached, current = wait_coords(mc, target, tol=3.0, timeout=15.0)
        except Exception as e:
            print(f"[X] 移动指令失败: {e}")
            reached, current = False, safe_call(mc.get_coords)

        print(f"    到达: {'是' if reached else '超时/失败'}")
        print(f"    当前坐标: {format_vec(current)}")

        error = safe_call(mc.get_error_information)
        if error not in (0, None):
            print(f"[!] 机械臂错误码: {error!r}（32=逆解无解, 33/34=线性无相邻解）")

        print()
        print("[..] 返回初始坐标 ...", flush=True)
        try:
            mc.send_coords(initial_coords, args.speed, 1)
            back_ok, current2 = wait_coords(mc, initial_coords, tol=4.0, timeout=15.0)
        except Exception as e:
            print(f"[X] 返回指令失败: {e}")
            back_ok, current2 = False, safe_call(mc.get_coords)
        print(f"    回到初始: {'是' if back_ok else '超时/失败'}")
        print(f"    当前坐标: {format_vec(current2)}")
        print()

        if reached and back_ok:
            print("[OK] 坐标控制测试通过。")
            return 0
        print("[!] 坐标测试未完全通过。可尝试:")
        print("    - 减小 --delta 或改用 --axis y/z")
        print("    - 先确认当前姿态不在工作空间边缘")
        return 2

    except KeyboardInterrupt:
        print("\n[!] 用户中断，准备恢复初始位姿 ...")
        return 130
    finally:
        restored = False
        if initial_coords is not None:
            restored = safe_restore_coords(mc, initial_coords)
        if not restored and initial_angles is not None:
            safe_restore_angles(mc, initial_angles)
        safe_close(mc)


if __name__ == "__main__":
    raise SystemExit(main())
