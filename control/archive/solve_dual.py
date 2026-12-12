# -*- coding: utf-8 -*-
"""拟合两台相机的射线模型，并做三角化自检。

用法:
    python solve_dual.py
    python solve_dual.py --points data/dual_points.json --out-dir data

输出:
    data/dual_cam0.json
    data/dual_cam1.json

自检原理:
    模型是用“法兰位姿 + 末端标记像素”拟合的，所以对每个标定位姿，
    两台相机的两条射线应该都穿过当时记录的法兰位姿。三角化结果与
    记录位姿的 3D 距离，就是两台相机模型的一致性好坏。
"""

import argparse
import json
import os

import numpy as np

from calibration import CameraModel, fit_camera_model
from stereo import baseline, camera_center, triangulate


def camera_points(poses, slot):
    pts = []
    for p in poses:
        m = p.get(slot)
        a = p.get("actual")
        if not m or not a or len(a) < 3:
            continue
        pts.append({
            "x": float(a[0]), "y": float(a[1]), "z": float(a[2]),
            "u": float(m["u"]), "v": float(m["v"]),
        })
    return pts


def main():
    parser = argparse.ArgumentParser(description="拟合双相机射线模型")
    parser.add_argument("--points", default="data/dual_points.json")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--prefix", default="dual_")
    args = parser.parse_args()

    with open(args.points, "r", encoding="utf-8") as f:
        data = json.load(f)

    cams = data.get("cameras", [])
    poses = data.get("poses", [])
    if len(cams) != 2:
        print("[X] 数据里不是两台相机")
        return 2
    if not poses:
        print("[X] 没有采集到任何位姿")
        return 2

    os.makedirs(args.out_dir, exist_ok=True)
    models = []
    for ci, cam in enumerate(cams):
        pts = camera_points(poses, f"cam{ci}")
        print(f"\ncam{ci} (index={cam['index']}): {len(pts)} 个有效点")
        if len(pts) < 6:
            print("[X] 有效点少于 6 个，无法拟合。重采或检查标记可见性。")
            return 2
        try:
            md = fit_camera_model(
                pts,
                image_width=int(cam["width"]),
                image_height=int(cam["height"]),
                verbose=True,
            )
        except Exception as e:
            print(f"[X] cam{ci} 拟合失败: {type(e).__name__}: {e}")
            return 2

        md.update({
            "camera_index": int(cam["index"]),
            "slot": f"cam{ci}",
            "orientation": data.get("orientation"),
            "marker": data.get("marker"),
            "source_points": os.path.abspath(args.points),
            "notes": "dual-camera ray model; two rays intersect to 3D",
        })
        model = CameraModel.from_dict(md)
        path = os.path.join(args.out_dir, f"{args.prefix}cam{ci}.json")
        model.save(path)
        print(f"[OK] 保存 {os.path.abspath(path)}")
        models.append(model)

    print()
    print("=" * 64)
    print(" 三角化自检（末端标记应回到记录的法兰位姿）")
    print("=" * 64)

    errs = []
    angles = []
    for i, p in enumerate(poses, 1):
        m0 = p.get("cam0")
        m1 = p.get("cam1")
        if not m0 or not m1:
            print(f"  {i:2d}: 跳过（至少一台相机没检测到）")
            continue
        try:
            q, gap, angle = triangulate(
                models[0], (m0["u"], m0["v"]),
                models[1], (m1["u"], m1["v"]),
            )
        except ValueError as e:
            print(f"  {i:2d}: 三角化失败: {e}")
            continue

        real = np.array(p["actual"][:3], dtype=float)
        err = float(np.linalg.norm(q - real))
        errs.append(err)
        angles.append(angle)
        print(f"  {i:2d}: err={err:6.2f}mm gap={gap:6.2f}mm "
              f"angle={angle:5.1f}deg  "
              f"Q=({q[0]:7.2f},{q[1]:7.2f},{q[2]:7.2f})  "
              f"F=({real[0]:7.2f},{real[1]:7.2f},{real[2]:7.2f})")

    if not errs:
        print("[X] 没有一组两台相机同时检测到的点，无法自检。")
        return 2

    print()
    print(f"三角化误差: mean={np.mean(errs):.2f}mm  "
          f"max={np.max(errs):.2f}mm  n={len(errs)}")
    print(f"射线夹角:   mean={np.mean(angles):.1f}deg  "
          f"min={np.min(angles):.1f}deg")
    print(f"基线 ≈ {baseline(models[0], models[1]):.1f} mm")
    print(f"cam0 光心 = {np.round(camera_center(models[0]), 1)}")
    print(f"cam1 光心 = {np.round(camera_center(models[1]), 1)}")

    print("\n注意: 标定体积之外的三角化（尤其桌面 z≈0）会变差；")
    print("      Δ 标定请把标记放在物块顶面，不要贴在桌面。")

    if float(np.mean(errs)) > 10.0:
        print("[!] 平均误差偏大：检查两台相机的模型、标定姿态，"
              "以及采点过程中相机是否被碰动。")
    if float(np.min(angles)) < 3.0:
        print("[!] 射线夹角太小，三角化高度方向会很不稳；"
              "尽量拉开两台相机的基线。")

    print()
    print("下一步: 用 keyboard_teleop.py 把吸盘尖端对准桌面 ArUco 中心，"
          "关闭窗口后运行 python offset_calibrate.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
