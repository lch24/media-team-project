# -*- coding: utf-8 -*-
"""03 关节运动测试：每个关节小幅摆动一次，再回到初始位姿。

用法:
    python 03_joint_motion_test.py                  # 全部关节, 幅度 8 度, 速度 20
    python 03_joint_motion_test.py --delta 5 --speed 15
    python 03_joint_motion_test.py --joints 1,2,3   # 只测前三个关节
    python 03_joint_motion_test.py --yes            # 跳过开始前确认

安全设计:
    - 只做单关节小角度摆动，幅度默认 8 度
    - 每个关节动完立即回初始角度
    - Ctrl+C 中止时也会尝试回到初始角度
"""

import argparse
import time

from common import (
    add_connection_args, connect, confirm, ensure_power_on, format_vec,
    safe_call, safe_close, safe_restore_angles, valid_angles, wait_angles,
)

LIMIT = 165.0  # 关节软件限位保守值（度）


def parse_joints(text):
    try:
        joints = [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        return None
    if not joints or any(j < 1 or j > 6 for j in joints):
        return None
    return joints


def choose_delta(current, delta):
    """让目标角度不越过保守限位。"""
    d = delta
    if current + d > LIMIT or current + d < -LIMIT:
        d = -d
    if current + d > LIMIT or current + d < -LIMIT:
        return None
    return d


def main():
    parser = argparse.ArgumentParser(description="关节小幅运动测试")
    add_connection_args(parser)
    parser.add_argument("--delta", type=float, default=8.0,
                        help="每个关节摆动幅度（度），默认 8，建议 5-15")
    parser.add_argument("--speed", type=int, default=20, help="速度 1-100，默认 20")
    parser.add_argument("--joints", default="1,2,3,4,5,6",
                        help="要测试的关节，逗号分隔，默认全部")
    parser.add_argument("--yes", action="store_true", help="跳过开始前确认")
    args = parser.parse_args()

    joints = parse_joints(args.joints)
    if joints is None:
        print("[X] --joints 格式错误，示例: --joints 1,2,3")
        return 1
    if not (1 <= args.speed <= 100):
        print("[X] --speed 必须在 1-100 之间")
        return 1
    delta = abs(args.delta)
    if delta == 0:
        print("[X] --delta 不能为 0")
        return 1
    if delta > 20:
        print("[!] --delta 偏大，建议不超过 15 度")

    print("=" * 60)
    print(" myCobot 280 M5 测试 03: 关节小幅运动")
    print("=" * 60)
    print(f"测试关节: {joints}   幅度: ±{delta:g} 度   速度: {args.speed}")
    print()
    print("安全提示:")
    print("  1. 清空机械臂周围和桌面上的物品")
    print("  2. 手离开机械臂运动范围，随时准备切断电源")
    print("  3. 第一次运行建议先只测 J1: --joints 1 --delta 5 --speed 15")
    print()

    mc = connect(port=args.port, baud=args.baud)
    if mc is None:
        print()
        print("[X] 连接失败。先运行 python 02_connect_test.py。")
        return 1

    initial = None
    try:
        if not ensure_power_on(mc):
            print("[X] 机械臂未上电，无法运动。")
            return 1

        initial = safe_call(mc.get_angles)
        if not valid_angles(initial):
            print("[X] 无法读取初始角度，测试中止。")
            return 1
        print(f"初始角度: {format_vec(initial, ' deg')}")
        print()

        if not confirm("按回车开始测试（Ctrl+C 可中止）: ", args.yes):
            print("已取消。")
            return 0

        results = []
        for jid in joints:
            idx = jid - 1
            d = choose_delta(initial[idx], delta)
            if d is None:
                print(f"[!] J{jid} 初始角度 {initial[idx]:.1f} 接近限位，跳过。")
                results.append((jid, False, True, "接近限位"))
                continue

            target = list(initial)
            target[idx] = initial[idx] + d
            print(f"[..] J{jid}: {initial[idx]:+.1f} -> {target[idx]:+.1f} "
                  f"(速度 {args.speed})", flush=True)
            try:
                mc.send_angles(target, args.speed)
                reached, current = wait_angles(mc, target, tol=1.5, timeout=12.0)
            except Exception as e:
                print(f"[X] J{jid} 运动指令失败: {e}")
                results.append((jid, False, False, "指令失败"))
                break

            print(f"    到达: {'是' if reached else '超时'}   当前: "
                  f"{format_vec(current, ' deg')}")
            time.sleep(0.3)

            print(f"[..] J{jid}: 返回初始角度", flush=True)
            try:
                mc.send_angles(initial, args.speed)
                back_ok, current2 = wait_angles(mc, initial, tol=1.5, timeout=12.0)
            except Exception as e:
                print(f"[X] J{jid} 返回失败: {e}")
                results.append((jid, reached, False, "返回失败"))
                break

            print(f"    回到初始: {'是' if back_ok else '超时'}   当前: "
                  f"{format_vec(current2, ' deg')}")
            results.append((jid, reached, back_ok, ""))
            print()

        print("---------- 测试结果 ----------")
        all_ok = True
        for jid, moved, restored, note in results:
            ok = moved and restored
            all_ok = all_ok and ok
            print(f"  J{jid}: 运动 {'OK' if moved else 'FAIL'} / "
                  f"复位 {'OK' if restored else 'FAIL'} {note}")
        print()
        if all_ok:
            print("[OK] 关节控制测试通过。")
        else:
            print("[!] 有项目未通过，请查看上面的提示。")
        return 0 if all_ok else 2

    except KeyboardInterrupt:
        print("\n[!] 用户中断，准备恢复初始角度 ...")
        return 130
    finally:
        if initial is not None:
            safe_restore_angles(mc, initial)
        safe_close(mc)


if __name__ == "__main__":
    raise SystemExit(main())
