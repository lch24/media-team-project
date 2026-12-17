# -*- coding: utf-8 -*-
"""吸取搬运：在双相机画面点两下，吸起物块；再点两下，送到投放点放下。

用法:
    python pick_place.py

流程:
    1. 弹出两台相机画面，在两张图里点击**同一个物理点**（物块顶面中心），
       Enter 确认；
    2. 机械臂移到物块上方 → 快下 → 闭环校 XY → 姿态复核
       → 开泵后慢下压，一碰就停；
    3. **吸住后机械臂保持不动**（不抬起，避免泵挡住相机），
       两台画面提示点击**投放点**（两张图点同一个地面位置），Enter 确认；
    4. 确认后才抬起、送到投放点上方，降到同一高度附近，
       关泵泄压放下物块，回起始位姿。

依赖:
    data/dual_cam0.json、data/dual_cam1.json（python calibrate.py）
    data/tool_xy.json（python calibrate.py）
"""

import json
import os
import time

import cv2
import numpy as np

from pymycobot.mycobot280 import MyCobot280

import arm_util as au
from calibration import CameraModel
from serial_port import find_arm_port
from stereo import triangulate

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
TOOL_PATH = os.path.join(DATA_DIR, "tool_xy.json")

# 竖直接触常数：接触法兰 z = 物块顶面三角化 z + TIP_K。
# 2026-12-13 实测 151.6mm；每次接触后脚本会打印实测值，换泵后偏差大就更新这里。
TIP_K = 151.6
# 自动/点击三角化的 z 都有几毫米到几十毫米的噪声；快下和下限用固定值，
# 不再让 z_est 决定。物块顶面接触约 140~150，120 仍在台面上方。
FAST_Z = 180.0
PICK_FLOOR_Z = 120.0


def connect():
    mc = MyCobot280(find_arm_port() or "COM7", 115200, timeout=0.5)
    time.sleep(0.5)
    return mc


def load_tool():
    with open(TOOL_PATH, encoding="utf-8") as f:
        d = json.load(f)
    ori = d.get("orientation")
    if not isinstance(ori, (list, tuple)) or len(ori) != 3:
        raise ValueError("tool_xy.json 缺少 orientation，先运行 python calibrate.py")
    return float(d["dx"]), float(d["dy"]), [float(v) for v in ori]


def click_phase(caps, wins, points, height, width, hint):
    """显示两台相机画面，等用户在两边各点一个点。返回 (p0,p1) 或 None。"""
    points[0] = None
    points[1] = None
    print(hint)
    print("在两张画面里点击同一个物理点；Enter 确认，r 重选，Esc 取消。")
    while True:
        frames = []
        for cap in caps:
            ok, f = cap.read()
            if not ok or f is None:
                f = np.zeros((height, width, 3), np.uint8)
            frames.append(f)
        for i, f in enumerate(frames):
            p = points[i]
            if p is not None:
                cv2.drawMarker(f, (int(p[0]), int(p[1])), (0, 255, 0),
                               cv2.MARKER_CROSS, 30, 2)
                cv2.putText(f, f"({p[0]:.1f},{p[1]:.1f})",
                            (int(p[0]) + 12, int(p[1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(f, "click here", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            cv2.imshow(wins[i], f)
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord('q')):
            print("已取消")
            return None
        if key == ord('r'):
            points[0] = None
            points[1] = None
            print("已重选")
        if key in (13, 32):
            if points[0] is None or points[1] is None:
                print("[!] 两张图都还没点")
                continue
            return points[0], points[1]


def release_here(mc, xy, ori, z_release, az):
    """降到 z_release，闭环修 XY（抵消边缘姿态的跟踪误差），关泵泄压，再抬起。"""
    placed = au.move_to(mc, [xy[0], xy[1], z_release], ori, 8, timeout=15.0)
    if placed is not None:
        au.align_xy(mc, xy, ori, speed=6, tol=0.8, rounds=2)
        c = au.read_coords(mc)
        if c is not None:
            drift = max(au.ang_diff(c[3 + i], ori[i]) for i in range(3))
            print(f"  放下位姿 ({c[0]:.1f},{c[1]:.1f},{c[2]:.1f})  "
                  f"XY误差 ({c[0] - xy[0]:+.1f},{c[1] - xy[1]:+.1f})mm  "
                  f"z 比目标高 {c[2] - z_release:+.1f}mm  "
                  f"姿态差 {drift:.1f}°")
    au.set_pump(mc, False)
    time.sleep(0.5)
    au.move_to(mc, [xy[0], xy[1], az], ori, 15)


def main():
    dx, dy, ori = load_tool()
    model0 = CameraModel.load(os.path.join(DATA_DIR, "dual_cam0.json"))
    model1 = CameraModel.load(os.path.join(DATA_DIR, "dual_cam1.json"))
    width, height = int(model0.image_width), int(model0.image_height)

    from camera_select import resolve_camera_indices
    c0_idx, c1_idx = resolve_camera_indices(
        fallback=(int(model0.camera_index or 0), int(model1.camera_index or 1)),
        log=print,
    )
    cap0 = au.open_camera(c0_idx, width, height)
    cap1 = au.open_camera(c1_idx, width, height)
    if cap0 is None or cap1 is None:
        print("[X] 打不开两台相机")
        return 2
    caps = [cap0, cap1]
    wins = [f"cam0 (index {c0_idx})",
            f"cam1 (index {c1_idx})"]
    cv2.namedWindow(wins[0], cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow(wins[1], cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(wins[0], 0, 0)
    cv2.moveWindow(wins[1], 60, 60)
    points = [None, None]

    def make_cb(i):
        def cb(event, x, y, *_):
            if event == cv2.EVENT_LBUTTONDOWN:
                points[i] = (float(x), float(y))
        return cb

    cv2.setMouseCallback(wins[0], make_cb(0))
    cv2.setMouseCallback(wins[1], make_cb(1))

    mc = connect()
    start_angles = au.read_angles(mc)
    if start_angles is None:
        print("[X] 读不到机械臂状态")
        cap0.release()
        cap1.release()
        mc.close()
        return 2
    returned = False
    holding = False
    pick_xy = None
    z_contact = None
    az = 240.0
    try:
        # ---------- 第一步：点目标 ----------
        clicked = click_phase(caps, wins, points, height, width,
                              "【第一步】点击要抓取的物块上的同一个点")
        if clicked is None:
            return 1
        q, gap, _ = triangulate(model0, clicked[0], model1, clicked[1])
        target_xy = [q[0] - dx, q[1] - dy]
        print(f"目标 Q=({q[0]:.1f},{q[1]:.1f},{q[2]:.1f}) gap={gap:.2f}  "
              f"法兰目标=({target_xy[0]:.1f},{target_xy[1]:.1f})")

        cur = au.read_coords(mc)
        if cur is None:
            print("[X] 读不到当前位姿")
            return 3
        z_est = q[2] + TIP_K
        # 目标上方的悬停高度：按目标位置找可达高度（工作区边缘要降低）
        az = au.approach_z(
            mc, target_xy, ori,
            candidates=(270.0, 260.0, 250.0, 240.0, 230.0, 220.0,
                        210.0, 200.0, 190.0, 180.0)) or 240.0
        fast_z = min(FAST_Z, az - 10.0)
        print(f"移到目标上方（z≈{az:.0f}）...")
        above = au.move_to(mc, [target_xy[0], target_xy[1], az], ori, 15)
        print("已到目标上方:", None if above is None
              else [round(v, 1) for v in above])
        if above is None:
            return 3

        print(f"快下到 z≈{fast_z:.0f} ...")
        fast = au.move_to(mc, [target_xy[0], target_xy[1], fast_z], ori, 18)
        print("快下到位:", None if fast is None else [round(v, 1) for v in fast])
        if fast is None:
            return 3
        aligned = au.align_xy(mc, target_xy, ori)
        if aligned is None:
            print("[X] XY 修正失败")
            return 3

        # 姿态复核：工具偏移和姿态绑定，实际腕部姿态必须和标定时一致。
        # 注意不能拿 LED 的绝对位置比（抓取点和标定点本来就不在一处），
        # 直接读机械臂反馈的 (rx,ry,rz) 最可靠。
        c_act = au.read_coords(mc)
        if c_act is not None:
            drift = max(au.ang_diff(c_act[3 + i], ori[i]) for i in range(3))
            print(f"姿态复核: 实际=({c_act[3]:.1f},{c_act[4]:.1f},{c_act[5]:.1f}) "
                  f"与标定最大差 {drift:.1f}°")
            if drift > 10.0:
                print("[X] 腕部姿态与标定不一致，放弃（先重新运行 calibrate.py）")
                au.move_to(mc, [aligned[0], aligned[1], az], ori, 15)
                return 4

        au.set_pump(mc, True)
        print("开泵，慢下压 ...")
        floor = PICK_FLOOR_Z
        contact, status = au.descend_to_contact_ex(
            mc, (aligned[0], aligned[1]), ori, aligned[2], floor)
        print("接触:", None if contact is None
              else [round(v, 1) for v in contact])
        if contact is None:
            print(f"[放弃] 下降读不到坐标（{status}），关泵")
            au.set_pump(mc, False)
            au.move_to(mc, [aligned[0], aligned[1], az], ori, 15)
            return 1
        if status == "floor":
            print("[!] 到下限仍未检测到明确接触；可能已经碰到物块。"
                  "不关泵，按已吸住继续。")
        elif status not in ("contact_lag", "contact_stall"):
            print(f"[!] 下降被 {status} 中断，实际 z={contact[2]:.1f}，"
                  f"不关泵，按已吸住继续")
        z_contact = contact[2]
        pick_xy = [aligned[0], aligned[1]]
        holding = True
        print(f"实测接触常数 K = {z_contact - q[2]:.1f}mm")
        # 不抬起：保持在低处，避免泵挡住相机视线，等用户点完投放点再动
        print("已吸住，机械臂保持不动 —— 请在画面里点投放点")

        # ---------- 第二步：点投放点 ----------
        clicked2 = click_phase(caps, wins, points, height, width,
                               "【第二步】点击投放点（两张图点同一个地面位置）")
        if clicked2 is None:
            print("[!] 已取消投放，把物块放回原处")
            release_here(mc, pick_xy, ori, z_contact, az)
            holding = False
            return 1
        qd, gapd, _ = triangulate(model0, clicked2[0], model1, clicked2[1])
        dest_xy = [qd[0] - dx, qd[1] - dy]
        print(f"投放点 Q=({qd[0]:.1f},{qd[1]:.1f},{qd[2]:.1f}) gap={gapd:.2f}  "
              f"法兰目标=({dest_xy[0]:.1f},{dest_xy[1]:.1f})")

        # 投放点在边缘时 260 高度够不到：按投放点位置重新选可达的搬运高度
        dest_az = au.approach_z(
            mc, (dest_xy[0], dest_xy[1]), ori,
            candidates=(240.0, 230.0, 220.0, 210.0, 200.0, 190.0,
                        180.0, 170.0, 160.0, 150.0))
        if dest_az is None:
            print("[!] 投放点超出机械臂可达范围，请点近一点；把物块放回原处")
            release_here(mc, pick_xy, ori, z_contact, az)
            holding = False
            return 3

        print(f"搬运高度 z≈{dest_az:.0f}；抬起 ...")
        lift = au.move_to(mc, [pick_xy[0], pick_xy[1], az], ori, 12)
        print("已抬起:", None if lift is None else [round(v, 1) for v in lift])
        print(f"移到投放点上方（z≈{dest_az:.0f}）...")
        moved = au.move_to(mc, [dest_xy[0], dest_xy[1], dest_az], ori, 15)
        print("已到投放点上方:", None if moved is None
              else [round(v, 1) for v in moved])
        if moved is None:
            print("[!] 投放点 IK 无解，把物块放回原处")
            release_here(mc, pick_xy, ori, z_contact, az)
            holding = False
            return 3
        print("下降放下 ...")
        release_here(mc, dest_xy, ori, z_contact + 5.0, dest_az)
        holding = False
        print("已放下")

        mc.send_angles([float(v) for v in start_angles], 20, _async=True)
        au.wait_angles(mc, [float(v) for v in start_angles], timeout=20.0)
        returned = True
        print("完成，已回起始位姿")
    finally:
        try:
            if holding and pick_xy is not None and z_contact is not None:
                release_here(mc, pick_xy, ori, z_contact, az)
        except Exception:
            pass
        try:
            au.set_pump(mc, False)
        except Exception:
            pass
        try:
            if not returned and start_angles is not None:
                mc.send_angles([float(v) for v in start_angles], 20, _async=True)
                au.wait_angles(mc, [float(v) for v in start_angles], timeout=15.0)
        except Exception:
            pass
        mc.close()
        cap0.release()
        cap1.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
