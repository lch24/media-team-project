# -*- coding: utf-8 -*-
"""遥操记录 binA/binB/binC/binD 的放置位置。

用法（在 control 目录下）:
    python record_bins.py

会弹出键盘遥操窗口：
    W/S 肩部   A/D 底座   ↑/↓ 肘部   ←/→ 腕俯仰
    Q/E J4 腕转   Z/C J6 末端转

把吸嘴尖对准某个 bin 的中心后：
    - 在遥操窗口里按 1/2/3/4 直接记录 binA/binB/binC/binD；
    - 或者切到本终端输入 A/B/C/D 回车记录（窗口会失去焦点，遥操自动停）。
重复记录同一个 bin 会覆盖。关闭窗口或输入 q 退出。

记录的是**法兰**位姿，不是吸嘴尖端。放置时使用其中的 x、y；
吸嘴相对法兰的偏移已经在 calibrate.py 里测过，所以只要把吸嘴对准
bin 中心，记录的法兰 x、y 就是 pick_place 需要的 dest_xy。
z 只作参考，实际释放高度仍由抓取时的接触高度决定。
"""

import queue
import threading
import time

from pymycobot.mycobot280 import MyCobot280

import arm_util as au
from bins import BIN_KEYS, DEFAULT_PATH, load_bins, save_bin
from serial_port import find_arm_port


def connect():
    port = find_arm_port()
    if port is None:
        raise RuntimeError("没有找到机械臂串口")
    mc = MyCobot280(port, 115200, timeout=0.5)
    time.sleep(0.5)
    return mc


def pose_from_coords(c):
    return {
        "x": round(float(c[0]), 2),
        "y": round(float(c[1]), 2),
        "z": round(float(c[2]), 2),
        "rx": round(float(c[3]), 2),
        "ry": round(float(c[4]), 2),
        "rz": round(float(c[5]), 2),
        "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def show_bins(bins):
    if not bins:
        print("（还没有记录任何 bin）")
        return
    for key in BIN_KEYS:
        pose = bins.get(key)
        if pose is not None:
            print(f"  {key}: x={pose['x']:.1f}  y={pose['y']:.1f}  "
                  f"z={pose['z']:.1f}  姿态=({pose['rx']:.1f},"
                  f"{pose['ry']:.1f},{pose['rz']:.1f})  "
                  f"{pose.get('recorded', '')}")


def read_commands(commands):
    """终端线程：把 A/B/C/D 变成 binA..binD，q 关闭遥操窗口。"""
    while True:
        try:
            line = input()
        except EOFError:
            commands.put("QUIT")
            return
        text = line.strip()
        if not text:
            continue
        if text.lower() in ("q", "quit", "exit"):
            commands.put("QUIT")
            return
        key = text.upper().replace(" ", "")
        if key.startswith("BIN") and len(key) == 4:
            key = key[3]
        if key in ("A", "B", "C", "D"):
            commands.put(f"bin{key}")
        else:
            print("请输入 A/B/C/D（或 binA..binD），q 退出")


def main():
    print(f"记录文件: {DEFAULT_PATH}")
    print("当前已记录:")
    show_bins(load_bins())

    try:
        mc = connect()
    except Exception as exc:
        print(f"[X] 连接机械臂失败: {exc}")
        return 2

    commands = queue.Queue()
    recorded = load_bins()

    def on_record(name):
        nonlocal recorded
        c = au.read_stable_coords(mc, settle=0.3, tol=0.5, tries=8)
        if c is None:
            return "读不到机械臂坐标"
        pose = pose_from_coords(c)
        recorded = save_bin(name, pose)
        print(f"[已记录] {name}: x={pose['x']:.2f}  y={pose['y']:.2f}  "
              f"z={pose['z']:.2f}  姿态=({pose['rx']:.1f},"
              f"{pose['ry']:.1f},{pose['rz']:.1f})")
        return f"已记录 {name}: x={pose['x']:.2f}, y={pose['y']:.2f}"

    threading.Thread(target=read_commands, args=(commands,),
                     daemon=True).start()

    print("\n遥操窗口已打开：WASD/方向键/QE/ZC 移动机械臂。")
    print("对准 bin 中心后按 1/2/3/4 记录 binA-D；"
          "也可以切到本终端输入 A/B/C/D 回车。")
    print("关闭遥操窗口或输入 q 结束。")

    try:
        au.jog_window(
            mc,
            title="bin 位置记录（键盘遥操）",
            hint="先按 V 把腕姿摆成固定竖直姿态，再用 W/S/A/D/↑↓ 对位置\n"
                 "Q/E J4 腕转   Z/C J6 末端转（一般不需要再转）\n"
                 "吸嘴尖对准 bin 中心后：按 1/2/3/4 记录 binA-D\n"
                 "也可切到终端输入 A/B/C/D；关闭窗口结束",
            record_keys={"1": "binA", "2": "binB",
                         "3": "binC", "4": "binD"},
            on_record=on_record,
            command_queue=commands,
            snap_ori=au.PICK_ORI,
        )
    finally:
        try:
            mc.close()
        except Exception:
            pass

    print("\n最终记录:")
    show_bins(load_bins())
    print("已退出。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
