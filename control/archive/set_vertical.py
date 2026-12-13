# -*- coding: utf-8 -*-
"""把末端姿态调到竖直朝下（泵轴向下，LED 尽量水平），位置保持不变。

用法:
    python set_vertical.py                  # rx=-180, ry=0, rz=当前
    python set_vertical.py --rx -178 --ry 1 # 微调
    python set_vertical.py --rz -90         # 指定 roll

脚本只转腕部，不改 x/y/z；调好后用键盘遥操作微调，或者直接跑
calibrate.py（它会记录当前姿态）。
"""

import argparse
import time

from pymycobot.mycobot280 import MyCobot280

from serial_port import find_arm_port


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


def wait_angles(mc, target, tol=2.0, timeout=20.0, poll=0.25):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        a = read_angles(mc)
        if a is not None:
            last = a
            if max(abs(a[i] - target[i]) for i in range(6)) <= tol:
                return True, last
        time.sleep(poll)
    return False, last


def main():
    parser = argparse.ArgumentParser(description="把末端姿态调到竖直朝下")
    parser.add_argument("--port", default=find_arm_port() or "COM6")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--rx", type=float, default=-180.0)
    parser.add_argument("--ry", type=float, default=0.0)
    parser.add_argument("--rz", type=float, default=None,
                        help="不填则保持当前 roll")
    parser.add_argument("--speed", type=int, default=10)
    args = parser.parse_args()

    mc = MyCobot280(args.port, args.baud, timeout=0.4)
    time.sleep(0.5)
    try:
        cur = read_coords(mc)
        angles = read_angles(mc)
        if cur is None or angles is None:
            print("[X] 读不到机械臂状态")
            return 2
        rz = args.rz if args.rz is not None else cur[5]
        target = [cur[0], cur[1], cur[2], args.rx, args.ry, rz]
        print("当前位姿:", [round(v, 1) for v in cur])
        print("目标位姿:", [round(v, 1) for v in target])
        ik = mc.solve_inv_kinematics(target, angles)
        if (not isinstance(ik, (list, tuple)) or len(ik) != 6
                or any(float(v) == -1 for v in ik)):
            print(f"[X] IK 无解: {ik!r}")
            print("    试一下 --rx -170 --ry 2 之类的小偏移。")
            return 3
        ik = [float(v) for v in ik]
        print("IK 角度:", [round(v, 1) for v in ik])
        mc.send_angles(ik, args.speed, _async=True)
        ok, last = wait_angles(mc, ik, timeout=20.0)
        print(f"到位: {ok}  {None if last is None else [round(v, 1) for v in last]}")
        print("读数:", read_coords(mc))
        print("看泵是否竖直、LED 是否水平；不水平就用 --rx/--ry 微调。")
    finally:
        mc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
