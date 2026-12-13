# -*- coding: utf-8 -*-
"""终端输入 A/B/C/D，机械臂移动到 data/bins.json 记录的对应位置。

用法（在 control 目录下）:
    python goto_bin.py

命令:
    A/B/C/D（或 binA..binD） -> 移动到对应 bin
    p -> 打印当前位姿
    q -> 退出

移动路径：先在当前点保持当前姿态抬到安全高度（不超过 195mm），
平移到目标上方，再下降到记录位姿；避免从桌面/物块上直接横穿。
"""

import time

from pymycobot.mycobot280 import MyCobot280

import arm_util as au
from bins import BIN_KEYS, load_bins
from serial_port import find_arm_port

TRANSIT_CAP = 190.0
HOVER_Z = 175.0
TRANSIT_CANDIDATES = tuple(float(z) for z in range(int(TRANSIT_CAP), 99, -5))


def connect():
    port = find_arm_port()
    if port is None:
        raise RuntimeError("没有找到机械臂串口")
    mc = MyCobot280(port, 115200, timeout=0.5)
    time.sleep(0.5)
    return mc


def show_bins(bins):
    if not bins:
        print("（bins.json 里还没有记录，先运行 record_bins.py）")
        return
    for key in BIN_KEYS:
        pose = bins.get(key)
        if pose is not None:
            print(f"  {key}: x={pose['x']:.1f}  y={pose['y']:.1f}  "
                  f"z={pose['z']:.1f}")


def parse_key(text):
    key = text.strip().upper().replace(" ", "")
    if key.startswith("BIN") and len(key) == 4:
        key = key[3]
    return key


def goto(mc, name, pose):
    """先抬到安全高度，再平移，最后下降到记录位姿。"""
    target_xy = (float(pose["x"]), float(pose["y"]))
    target_z = float(pose["z"])
    ori = [float(pose["rx"]), float(pose["ry"]), float(pose["rz"])]

    cur = au.read_coords(mc)
    if cur is None:
        print("[X] 读不到当前位姿")
        return False

    cur_high = au.approach_z(mc, (cur[0], cur[1]), cur[3:6],
                             candidates=TRANSIT_CANDIDATES)
    dst_high = au.approach_z(mc, target_xy, ori,
                             candidates=TRANSIT_CANDIDATES)
    highs = [z for z in (cur_high, dst_high) if z is not None]
    if highs:
        transit = min([TRANSIT_CAP] + highs)
    else:
        print("[!] 没有找到安全高度，直接尝试目标位姿")
        transit = max(cur[2], target_z)
    transit = max(transit, cur[2], target_z)

    if transit > cur[2] + 1.0:
        print(f"  抬到安全高度 z≈{transit:.0f} ...")
        moved = au.move_to(mc, [cur[0], cur[1], transit], cur[3:6], 15)
        if moved is None:
            print("[X] 当前点上方不可达，取消")
            return False

    print(f"  平移到 {name} 上方 (z≈{transit:.0f}) ...")
    moved = au.move_to(mc, [target_xy[0], target_xy[1], transit], ori, 15)
    if moved is None:
        print("[X] 目标上方 IK 无解，取消")
        return False

    hover_z = max(HOVER_Z, target_z + 20.0)
    print(f"  下降到 bin 上方悬停 z≈{hover_z:.0f}"
          f"（记录 z={target_z:.1f}）...")
    actual = au.align_z(mc, target_xy, ori, hover_z, tol=3.0, rounds=3)
    if actual is None:
        print("[X] 目标位置 IK 无解")
        return False

    au.align_xy(mc, target_xy, ori, speed=8, tol=0.8, rounds=2)
    actual = au.read_coords(mc)
    if actual is not None:
        print(f"  实际 ({actual[0]:.1f},{actual[1]:.1f},{actual[2]:.1f})  "
              f"XY误差 ({actual[0] - target_xy[0]:+.1f},"
              f"{actual[1] - target_xy[1]:+.1f}) mm  "
              f"z 比悬停目标 {actual[2] - hover_z:+.1f} mm")
        # 悬停位仍被跟踪低太多（低处 IK 限制），抬回目标上方
        if actual[2] < hover_z - 10.0:
            safe_z = hover_z + 10.0
            print(f"  [!] 实际比悬停目标低 {hover_z - actual[2]:.1f}mm，"
                  f"抬回 z≈{safe_z:.0f}")
            lifted = au.move_to(mc, [target_xy[0], target_xy[1], safe_z],
                                ori, 10)
            if lifted is not None:
                print(f"  实际 ({lifted[0]:.1f},{lifted[1]:.1f},"
                      f"{lifted[2]:.1f})")
    print(f"  已到 {name} 上方（XY 对齐记录位置）")
    return True


def main():
    bins = load_bins()
    print("当前记录的 bin:")
    show_bins(bins)
    try:
        mc = connect()
    except Exception as exc:
        print(f"[X] 连接机械臂失败: {exc}")
        return 2

    print("\n输入 A/B/C/D 移动，p 查看当前位姿，q 退出。")
    try:
        while True:
            try:
                text = input("bin> ").strip()
            except EOFError:
                break
            if not text:
                continue
            key = parse_key(text)
            if key in ("Q", "QUIT", "EXIT"):
                break
            if key == "P":
                cur = au.read_coords(mc)
                if cur is None:
                    print("[X] 读不到当前位姿")
                else:
                    print(f"当前 ({cur[0]:.1f},{cur[1]:.1f},{cur[2]:.1f})  "
                          f"姿态 ({cur[3]:.1f},{cur[4]:.1f},{cur[5]:.1f})")
                continue
            if key not in ("A", "B", "C", "D"):
                print("请输入 A/B/C/D（或 binA..binD），p 查看位姿，q 退出")
                continue
            name = f"bin{key}"
            pose = bins.get(name)
            if pose is None:
                print(f"[!] {name} 还没有记录")
                continue
            print(f"[{name}] 前往 x={pose['x']:.1f} y={pose['y']:.1f} "
                  f"z={pose['z']:.1f}")
            try:
                goto(mc, name, pose)
            except Exception as exc:
                print(f"[X] 移动失败: {exc}")
    finally:
        try:
            mc.close()
        except Exception:
            pass
    print("已退出。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
