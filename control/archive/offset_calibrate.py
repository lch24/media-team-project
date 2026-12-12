# -*- coding: utf-8 -*-
"""标定吸盘尖端相对末端标记的固定偏移 delta。

使用前:
    1. 用 keyboard_teleop.py 把吸盘尖端移到桌面 ArUco 标记中心
       （从两个方向看，尽量对中；只动平移关节，不要改腕部姿态）
    2. 关闭 teleop 窗口（机械臂会保持位置）
    3. 运行本脚本；它只读位姿，不会移动机械臂

结果:
    data/tool_offset.json
        delta = Q_marker - F_touch
        F_cmd = Q_obj - delta

原理:
    三角化给出的是“末端标记坐标系”里的点 Q，触碰位姿是“吸盘尖端
    坐标系”里的同位姿 F。两者之差就是尖端相对标记的固定 3D 偏移。
    固定抓取姿态下它是一个常数。
"""

import argparse
import json
import os
import time

import numpy as np

from pymycobot.mycobot280 import MyCobot280

from calibration import CameraModel
from dual_collect import grab_detect, open_camera
from stereo import triangulate


def main():
    parser = argparse.ArgumentParser(
        description="标定吸盘尖端相对末端标记的固定偏移 delta")
    parser.add_argument("--model0", default="data/dual_cam0.json")
    parser.add_argument("--model1", default="data/dual_cam1.json")
    parser.add_argument("--offset", default="data/tool_offset.json")
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--cam0", type=int, default=None,
                        help="默认用模型里记录的相机索引")
    parser.add_argument("--cam1", type=int, default=None)
    parser.add_argument("--marker-id", type=int, default=None,
                        help="物块顶面 ArUco 的 id（与 --pixels 二选一）")
    parser.add_argument("--pixels", type=float, nargs=4, default=None,
                        metavar=("U0", "V0", "U1", "V1"),
                        help="手动给两台相机的目标像素（例如红色立方体中心）")
    parser.add_argument("--orientation-tol", type=float, default=8.0,
                        help="姿态允许误差（度），默认 8")
    parser.add_argument("--force", action="store_true",
                        help="姿态不一致时仍然保存（不推荐）")
    parser.add_argument("--yes", action="store_true", help="跳过确认")
    args = parser.parse_args()

    if args.pixels is None and args.marker_id is None:
        parser.error("必须给 --marker-id 或 --pixels")

    model0 = CameraModel.load(args.model0)
    model1 = CameraModel.load(args.model1)

    cam0 = args.cam0 if args.cam0 is not None else model0.camera_index
    cam1 = args.cam1 if args.cam1 is not None else model1.camera_index
    if cam0 is None or cam1 is None:
        print("[X] 模型里没有相机 index，请用 --cam0/--cam1 指定")
        return 2

    width = int(model0.image_width)
    height = int(model0.image_height)
    if (int(model1.image_width), int(model1.image_height)) != (width, height):
        print("[X] 两台相机的标定分辨率不一致，检查模型文件")
        return 2

    print("=" * 64)
    print(" 工具偏移标定 delta")
    print("=" * 64)
    print(f"相机: cam0={cam0}, cam1={cam1}, {width}x{height}")
    if args.pixels is not None:
        print(f"手动像素: cam0=({args.pixels[0]:.1f},{args.pixels[1]:.1f})  "
              f"cam1=({args.pixels[2]:.1f},{args.pixels[3]:.1f})")
    else:
        print(f"物块顶面 ArUco id: {args.marker_id}")
    print()
    print("请确认: 吸盘尖端已经对准该 ArUco 标记中心，")
    print("        并且末端姿态与双相机标定时一致（不要改腕部姿态）。")
    print("重要: 标记应贴在**物块顶面**（或与抓取高度相同的块）上，")
    print("      不要贴在桌面。桌面离相机太远、两相机夹角太小时，")
    print("      三角化的 z 会被放大成很大的误差。")
    print("本脚本只读位姿，不会移动机械臂。")
    print()

    if not args.yes:
        try:
            input("确认后按回车继续（Ctrl+C 取消）: ")
        except EOFError:
            print("已取消")
            return 1

    if args.pixels is not None:
        m0 = {"u": float(args.pixels[0]), "v": float(args.pixels[1])}
        m1 = {"u": float(args.pixels[2]), "v": float(args.pixels[3])}
    else:
        cap0 = open_camera(cam0, width, height)
        if cap0 is None:
            print(f"[X] 打不开相机 index={cam0}")
            return 2
        cap1 = open_camera(cam1, width, height)
        if cap1 is None:
            print(f"[X] 打不开相机 index={cam1}")
            cap0.release()
            return 2

        try:
            m0, _ = grab_detect(cap0, "aruco", args.marker_id, 0)
            m1, _ = grab_detect(cap1, "aruco", args.marker_id, 0)
        finally:
            cap0.release()
            cap1.release()

        if m0 is None or m1 is None:
            print(f"[X] ArUco {args.marker_id} 不可见: "
                  f"cam0={'OK' if m0 else 'MISS'}, cam1={'OK' if m1 else 'MISS'}")
            print("    两台相机都要看到同一个物块顶面标记；"
                  "检查曝光、遮挡和 --marker-id。")
            return 2

    mc = MyCobot280(args.port, args.baud, timeout=0.4)
    time.sleep(0.5)
    try:
        coords = mc.get_coords()
        if not isinstance(coords, (list, tuple)) or len(coords) < 6:
            print(f"[X] 读不到机械臂位姿: {coords!r}")
            return 2
        coords = [float(v) for v in coords]

        if model0.orientation is not None:
            ref = [float(v) for v in model0.orientation]
            cur = coords[3:6]
            diff = max(abs(cur[i] - ref[i]) for i in range(3))
            print(f"当前姿态: {[round(v, 1) for v in cur]}")
            print(f"标定姿态: {[round(v, 1) for v in ref]}  "
                  f"最大差 {diff:.1f}deg")
            if diff > args.orientation_tol:
                print("[X] 姿态差太大，delta 不成立。")
                print("    请用遥操作保持双相机标定时的末端姿态，"
                      "或加 --force 强行保存（不推荐）。")
                if not args.force:
                    return 3
    finally:
        mc.close()

    try:
        q, gap, angle = triangulate(
            model0, (m0["u"], m0["v"]),
            model1, (m1["u"], m1["v"]),
        )
    except ValueError as e:
        print(f"[X] 三角化失败: {e}")
        return 2

    f_touch = np.array(coords[:3], dtype=float)
    delta = q - f_touch

    print()
    print(f"标记像素: cam0=({m0['u']:.2f},{m0['v']:.2f})  "
          f"cam1=({m1['u']:.2f},{m1['v']:.2f})")
    print(f"三角化 Q = ({q[0]:.2f}, {q[1]:.2f}, {q[2]:.2f})  "
          f"gap={gap:.2f}mm  angle={angle:.1f}deg")
    print(f"法兰位姿 F = ({f_touch[0]:.2f}, {f_touch[1]:.2f}, {f_touch[2]:.2f})")
    print(f"delta = Q - F = ({delta[0]:.2f}, {delta[1]:.2f}, {delta[2]:.2f})  "
          f"|delta|={float(np.linalg.norm(delta)):.1f}mm")

    if gap > 10.0:
        print("[!] gap 偏大：两台相机的模型不一致，先回到 solve_dual.py 检查。")
    if angle < 8.0:
        if not args.force:
            print(f"[X] 射线夹角只有 {angle:.1f}°（<8°），三角化高度不可靠，拒绝保存。")
            print("    桌面上的标记离相机太远/基线太短时，z 会被放大成很大的误差。")
            print("    请把 ArUco 贴在物块顶面（或与抓取高度相同的块）上，")
            print("    把吸盘尖端对准它再运行；或加 --force 强行保存（不推荐）。")
            return 4
        print(f"[!] 射线夹角只有 {angle:.1f}°，--force 强行保存，结果不可靠。")
    if float(np.linalg.norm(delta)) > 300.0:
        print("[!] |delta| 超过 300mm，确认吸盘尖端真的在标记上。")

    out = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "delta": [float(v) for v in delta],
        "flange_touch": [float(v) for v in coords],
        "marker_id": int(args.marker_id) if args.marker_id is not None else None,
        "marker_pixels": {
            "cam0": [float(m0["u"]), float(m0["v"])],
            "cam1": [float(m1["u"]), float(m1["v"])],
        },
        "triangulated": [float(v) for v in q],
        "gap_mm": float(gap),
        "angle_deg": float(angle),
        "cameras": {"cam0": int(cam0), "cam1": int(cam1)},
        "image_width": width,
        "image_height": height,
        "orientation": [float(v) for v in coords[3:6]],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.offset)) or ".", exist_ok=True)
    with open(args.offset, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print()
    print(f"[OK] 保存 {os.path.abspath(args.offset)}")
    print(f"     下一步: python locate3d.py --marker-id {args.marker_id}")
    print("     （先 dry-run 看预测位姿，再加 --move 悬停验证）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
