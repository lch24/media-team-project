# -*- coding: utf-8 -*-
"""完整流程：双相机抓拍 -> 分割 -> CLIP 选目标 -> 吸起 -> 放到 bin。

用法（在 team 目录下）:
    conda activate media-cog
    python main/run_all.py

流程:
    1. 启动后抓拍两路画面，做分割并显示所有候选；
    2. 终端输入指令，例如 put the dog into binA；
    3. CLIP 在两路分别选中目标，三角化出坐标；画面显示选中的物块；
    4. 在终端直接回车（或在画面窗口按 Enter）确认抓取；
    5. 机械臂吸取物块，移动到 data/bins.json 记录的 bin 位置放下，
       回到起始位姿，然后重新抓拍等待下一条指令。

指令里的 bin 必须先用 record_bins.py 记录；物块描述交给 CLIP。
"""

import queue
import sys
import threading
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
CONTROL_DIR = ROOT / "control"
for _path in (str(ROOT), str(CONTROL_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import arm_util as au
import pick_place as pp
import run_pipeline as fe

FAST_Z = 180.0        # 固定快下高度：Q.z 噪声大，不再用它决定快下位置
PICK_FLOOR_Z = 120.0  # 固定下降下限：物块顶面接触约 140~150，120 仍在台面上方


def release_at_bin(mc, xy, ori, z_release, az):
    """在 bin 上放下：z 闭环逼近释放高度，偏低就抬一点再放。"""
    print(f"  下降放下 z≈{z_release:.1f} ...")
    au.align_z(mc, xy, ori, z_release, tol=3.0, rounds=3, speed=6)
    au.align_xy(mc, xy, ori, speed=6, tol=0.5, rounds=3)
    actual = au.read_coords(mc)
    if actual is not None:
        print(f"  放下位姿 ({actual[0]:.1f},{actual[1]:.1f},{actual[2]:.1f})  "
              f"XY误差 ({actual[0] - xy[0]:+.1f},"
              f"{actual[1] - xy[1]:+.1f})mm  "
              f"z 差 {actual[2] - z_release:+.1f}mm")
        if actual[2] < z_release - 5.0:
            safe_z = z_release + 10.0
            print(f"  [!] 实际比释放目标低 {z_release - actual[2]:.1f}mm，"
                  f"抬到 z≈{safe_z:.0f} 再放")
            au.move_to(mc, [xy[0], xy[1], safe_z], ori, 8)
    au.set_pump(mc, False)
    time.sleep(0.5)
    au.move_to(mc, [xy[0], xy[1], az], ori, 15)


def pick_and_place(app, mc, start_angles, dx, dy, ori):
    """用当前 CLIP 结果和 active_bin 执行一次完整的吸取+投放。"""
    p0 = [int(v) for v in app.results[0]["center_px"]]
    p1 = [int(v) for v in app.results[1]["center_px"]]
    try:
        q, gap, _ = fe.triangulate(fe.MODELS[0], p0, fe.MODELS[1], p1)
    except ValueError as exc:
        print(f"[X] 三角化失败: {exc}")
        return False
    if gap > float(app.cfg["max_ray_gap_mm"]):
        print(f"[X] 两路射线间隔 {gap:.1f}mm 过大，可能不是同一物块，取消")
        return False
    target_xy = [q[0] - dx, q[1] - dy]
    z_est = q[2] + pp.TIP_K
    print(f"[抓取] 像素 cam0={tuple(p0)} cam1={tuple(p1)}  "
          f"Q=({q[0]:.1f},{q[1]:.1f},{q[2]:.1f}) gap={gap:.2f}")
    print(f"[抓取] 法兰目标=({target_xy[0]:.1f},{target_xy[1]:.1f})  "
          f"z_est={z_est:.1f}（仅参考，下降用固定 180/120，不依赖 z）")

    name, bin_pose = app.active_bin
    dest_xy = [float(bin_pose["x"]), float(bin_pose["y"])]
    dest_ori = [float(bin_pose["rx"]), float(bin_pose["ry"]),
                float(bin_pose["rz"])]
    print(f"[投放] {name} 记录法兰=({dest_xy[0]:.1f},{dest_xy[1]:.1f})  "
          f"姿态=({dest_ori[0]:.1f},{dest_ori[1]:.1f},{dest_ori[2]:.1f})")

    holding = False
    returned = False
    pick_xy = None
    z_contact = None
    az = 240.0
    try:
        # ---------- 吸取 ----------
        az = au.approach_z(
            mc, target_xy, ori,
            candidates=(270.0, 260.0, 250.0, 240.0, 230.0, 220.0,
                        210.0, 200.0, 190.0, 180.0))
        if az is None:
            print("[X] 目标上方没有可达高度")
            return False
        fast_z = min(FAST_Z, az - 10.0)
        print(f"[抓取] 移到目标上方 z≈{az:.0f} ...")
        if au.move_to(mc, [target_xy[0], target_xy[1], az], ori, 15) is None:
            print("[X] 目标上方 IK 无解")
            return False
        print(f"[抓取] 快下到 z≈{fast_z:.0f} ...")
        fast = au.move_to(mc, [target_xy[0], target_xy[1], fast_z], ori, 18)
        print("       快下到位:",
              None if fast is None else [round(v, 1) for v in fast])
        if fast is None:
            return False
        aligned = au.align_xy(mc, target_xy, ori, speed=8,
                              tol=0.6, rounds=3)
        if aligned is None:
            print("[X] XY 修正失败")
            return False
        drift = max(au.ang_diff(aligned[3 + i], ori[i]) for i in range(3))
        print(f"       姿态复核: 与标定最大差 {drift:.1f}°")
        if drift > 10.0:
            print("[X] 腕部姿态与标定不一致，取消（先重新运行 calibrate.py）")
            return False

        au.set_pump(mc, True)
        print("[抓取] 开泵，慢下压找接触 ...")
        floor = PICK_FLOOR_Z
        contact, status = au.descend_to_contact_ex(
            mc, (aligned[0], aligned[1]), ori, aligned[2], floor)
        if contact is None:
            print(f"[放弃] 下降读不到坐标（{status}），关泵")
            au.set_pump(mc, False)
            au.move_to(mc, [aligned[0], aligned[1], az], ori, 15)
            return False
        if status == "floor":
            print("[!] 到下限仍未检测到明确接触；可能已经碰到物块。"
                  "不关泵，按已吸住继续。")
        elif status not in ("contact_lag", "contact_stall"):
            print(f"[!] 下降被 {status} 中断，实际 z={contact[2]:.1f}，"
                  f"不关泵，按已吸住继续")
        z_contact = contact[2]
        pick_xy = [aligned[0], aligned[1]]
        holding = True
        print(f"[抓取] 已吸住，接触 z={z_contact:.1f}  "
              f"实测 K={z_contact - q[2]:.1f}")

        # ---------- 投放 ----------
        dest_az = au.approach_z(
            mc, dest_xy, dest_ori,
            candidates=(240.0, 230.0, 220.0, 210.0, 200.0, 190.0,
                        180.0, 170.0, 160.0, 150.0))
        if dest_az is None:
            print(f"[!] {name} 超出可达范围，把物块放回原处")
            pp.release_here(mc, pick_xy, ori, z_contact + 5.0, az)
            holding = False
            return False
        print(f"[投放] 抬起，搬运高度 z≈{dest_az:.0f} ...")
        au.move_to(mc, [pick_xy[0], pick_xy[1], az], ori, 12)
        moved = au.move_to(mc, [dest_xy[0], dest_xy[1], dest_az],
                           dest_ori, 15)
        print("       已到 bin 上方:",
              None if moved is None else [round(v, 1) for v in moved])
        if moved is None:
            print("[!] bin 上方 IK 无解，把物块放回原处")
            pp.release_here(mc, pick_xy, ori, z_contact + 5.0, az)
            holding = False
            return False

        release_at_bin(mc, dest_xy, dest_ori, z_contact + 5.0, dest_az)
        holding = False
        print(f"[完成] 已放入 {name}")

        if start_angles is not None:
            mc.send_angles([float(v) for v in start_angles], 20, _async=True)
            au.wait_angles(mc, [float(v) for v in start_angles], timeout=20.0)
        returned = True
        return True
    finally:
        try:
            if holding and pick_xy is not None and z_contact is not None:
                print("[清理] 把物块放回抓取点")
                pp.release_here(mc, pick_xy, ori, z_contact + 5.0, az)
        except Exception:
            pass
        try:
            au.set_pump(mc, False)
        except Exception:
            pass
        try:
            if not returned and start_angles is not None:
                mc.send_angles([float(v) for v in start_angles],
                               20, _async=True)
                au.wait_angles(mc, [float(v) for v in start_angles],
                               timeout=15.0)
        except Exception:
            pass


def park_out_of_view(mc):
    """先抬到安全高度，再停到 binD 上方；返回停稳后的关节角。"""
    pose = fe.load_bins().get("binD")
    # 停放姿态固定竖直，不沿用 binD 录制时的旧腕姿
    park_ori = [float(v) for v in au.PICK_ORI]
    if pose is None:
        target_xy = (150.0, -170.0)
        base_z = 170.0
        name = "备用停放点"
    else:
        target_xy = (float(pose["x"]), float(pose["y"]))
        base_z = float(pose["z"])
        name = "binD"

    cur = au.read_coords(mc)
    if cur is not None:
        high = au.approach_z(
            mc, (cur[0], cur[1]), cur[3:6],
            candidates=(260.0, 250.0, 240.0, 230.0, 220.0,
                        210.0, 200.0, 190.0, 180.0))
        if high is not None and high > cur[2] + 1.0:
            print(f"[启动] 先抬到 z≈{high:.0f} ...")
            au.move_to(mc, [cur[0], cur[1], high], cur[3:6], 15)

    park_high = au.approach_z(
        mc, target_xy, park_ori,
        candidates=(240.0, 230.0, 220.0, 210.0, 200.0, 190.0,
                    180.0, 170.0, 160.0))
    if park_high is None:
        print("[!] 停放点上方 IK 无解，保持当前位姿")
        return au.read_angles(mc)
    hover = min(park_high, max(170.0, base_z + 30.0))
    print(f"[启动] 移到 {name} 上方（z≈{hover:.0f}），不挡相机 ...")
    au.move_to(mc, [target_xy[0], target_xy[1], park_high], park_ori, 15)
    if park_high - hover > 1.0:
        au.move_to(mc, [target_xy[0], target_xy[1], hover], park_ori, 10)
    stopped = au.read_coords(mc)
    print("停放位姿:", None if stopped is None
          else [round(v, 1) for v in stopped])
    return au.read_angles(mc)


def main():
    cfg = fe.load_config()
    try:
        mc = pp.connect()
        dx, dy, ori = pp.load_tool()
    except Exception as exc:
        print(f"[X] 连接机械臂失败: {exc}")
        return 2
    print(f"机械臂已连接；工具偏移=({dx:.2f},{dy:.2f})  "
          f"姿态=({ori[0]:.1f},{ori[1]:.1f},{ori[2]:.1f})")

    start_angles = park_out_of_view(mc)
    if start_angles is None:
        print("[X] 停放时读不到关节角")
        mc.close()
        return 3

    app = fe.App(cfg)
    try:
        app.open_cameras()
    except Exception as exc:
        print(f"[X] 打开相机失败: {exc}")
        mc.close()
        return 2
    app.capture()

    print("正在加载 CLIP 模型（首次运行会下载约 338 MiB 权重）...")
    try:
        matcher = fe.ClipMatcher(config=fe.HERE / cfg["clip_config"])
        matcher.warmup()
    except Exception as exc:
        print(f"[X] CLIP 模型加载失败: {exc}")
        for cap in app.caps:
            cap.release()
        mc.close()
        return 2
    print(f"CLIP 就绪，设备 {matcher.encoder.device}")

    cv2.namedWindow(fe.WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(fe.WINDOW, 1290, 530)
    threading.Thread(target=fe.read_commands, args=(app.commands,),
                     daemon=True).start()

    state = "idle"
    print("\n输入指令，例如: put the dog into binA")
    print("选出目标后在终端直接回车确认抓取；r 取消/重选；q 退出。")
    try:
        while True:
            cv2.imshow(fe.WINDOW, app.render())
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                break

            if state == "confirm":
                try:
                    line = app.commands.get_nowait().strip().lower()
                except queue.Empty:
                    line = None
                if line is not None:
                    if line in ("", "go", "g", "y", "yes"):
                        key = 13
                    elif line in ("r", "cancel", "n", "no"):
                        key = ord("r")
                    elif line in ("q", "quit", "exit"):
                        break
                if key in (13, 32):
                    try:
                        ok = pick_and_place(app, mc, start_angles,
                                            dx, dy, ori)
                    except Exception as exc:
                        print(f"[X] 抓取过程异常: {exc}")
                        ok = False
                    print("重新抓拍 ...")
                    app.capture()
                    app.status = ("pick & place done" if ok
                                  else "pick & place failed")
                    print("\n输入下一条指令，例如: put the dog into binA")
                    state = "idle"
                elif key == ord("r"):
                    print("已取消本条指令")
                    app.status = "cancelled; input a new command"
                    state = "idle"
                continue

            # idle：等终端指令
            try:
                text = app.commands.get_nowait().strip()
            except queue.Empty:
                continue
            if text.lower() in ("q", "quit", "exit"):
                break
            if not text:
                continue
            if text.lower() in ("r", "recapture"):
                app.capture()
                continue
            app.handle_command(text, matcher)
            if not all(r is not None and r["matched"] for r in app.results):
                state = "idle"
                continue
            if app.active_bin is None:
                print("[!] 指令里没有目标 bin，例如: put the dog into binA")
                app.status = "no bin in command"
                continue
            name, pose = app.active_bin
            if pose is None:
                print(f"[!] {name} 还没有记录位置（先运行 record_bins.py）")
                app.status = f"{name} not recorded"
                continue
            state = "confirm"
            app.status = (f"{app.results[0]['label']} -> {name}  "
                          f"Enter confirm, r cancel")
            print(f"\n已选中 {app.results[0]['label']}，目标 {name}。"
                  f"回车确认抓取，r 取消。")
    finally:
        cv2.destroyAllWindows()
        for cap in app.caps:
            cap.release()
        try:
            mc.close()
        except Exception:
            pass
    print("\n已退出。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
