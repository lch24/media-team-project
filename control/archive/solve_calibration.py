# -*- coding: utf-8 -*-
"""根据采集到的标定点拟合像素 -> 机械臂坐标模型。

用法:
    python solve_calibration.py
    python solve_calibration.py --points data/calibration_points.json --out data/calibration.json

输出:
    data/calibration.json，后续 validate_mapping.py / 检测模块直接加载。
"""

import argparse
import json
import os

from calibration import fit_camera_model, CameraModel


def main():
    parser = argparse.ArgumentParser(description="拟合像素到机械臂坐标的标定模型")
    parser.add_argument("--points", default="data/calibration_points.json",
                        help="collect_points.py 采集的点")
    parser.add_argument("--out", default="data/calibration.json",
                        help="输出的标定文件")
    parser.add_argument("--z-ref", type=float, default=None,
                        help="参考平面高度(mm)，默认取标定点 z 的中位数")
    parser.add_argument("--board-z", type=float, default=0.0,
                        help="桌面/ArUco 标记所在高度(mm)，默认 0")
    parser.add_argument("--max-residual", type=float, default=5.0,
                        help="平均残差超过该值时给出警告，默认 5mm")
    args = parser.parse_args()

    with open(args.points, "r", encoding="utf-8") as f:
        data = json.load(f)

    points = data.get("points", [])
    camera = data.get("camera", {})
    width = int(camera.get("width", 1280))
    height = int(camera.get("height", 720))

    print("=" * 64)
    print(" 拟合像素 -> 机械臂坐标模型")
    print("=" * 64)
    print(f"标定点: {len(points)}")
    print(f"图像: {width}x{height}  相机 index={camera.get('index')}")
    print(f"标定姿态: {data.get('orientation')}")
    print()

    model_data = fit_camera_model(
        points,
        image_width=width,
        image_height=height,
        z_ref=args.z_ref,
        search=True,
        verbose=True,
    )

    model_data.update({
        "orientation": data.get("orientation"),
        "camera_index": camera.get("index"),
        "source_points": os.path.abspath(args.points),
        "board_z": float(args.board_z),
        "markers": data.get("markers", []),
        "skipped": data.get("skipped", []),
        "notes": "height-corrected homography; LED center as end-effector marker",
    })

    print("\n各点残差:")
    model = CameraModel.from_dict(model_data)
    for i, p in enumerate(points):
        try:
            x, y = model.map_pixel(p["u"], p["v"], z_target=p["z"])
            err = ((x - p["x"]) ** 2 + (y - p["y"]) ** 2) ** 0.5
            flag = " (outlier)" if i in model_data.get("outlier_indices", []) else ""
            print(f"  {i+1:2d}: z={p['z']:6.1f}  pred=({x:7.2f},{y:7.2f})  "
                  f"real=({p['x']:7.2f},{p['y']:7.2f})  err={err:5.2f}mm{flag}")
        except Exception as e:
            print(f"  {i+1:2d}: map failed: {e}")

    markers = data.get("markers", [])
    if markers:
        print("\nArUco 标记映射（板面 z=%.1fmm）:" % args.board_z)
        for m in markers:
            try:
                x, y = model.map_pixel(m["center"][0], m["center"][1], z_target=args.board_z)
                print(f"  id={m['id']}  pixel=({m['center'][0]:.1f},{m['center'][1]:.1f})"
                      f"  -> robot=({x:.2f},{y:.2f})")
            except Exception as e:
                print(f"  id={m['id']} 映射失败: {e}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    model.save(args.out)
    print(f"\n[OK] 已保存: {os.path.abspath(args.out)}")

    mean = model_data["residual_mean_mm"]
    loo = model_data["loo_max_mm"]
    if mean > args.max_residual:
        print(f"[!] 平均残差 {mean:.2f}mm 超过 {args.max_residual}mm，"
              "建议检查 LED 检测或重新采集。")
    if loo > 15.0:
        print(f"[!] 留一法最大误差 {loo:.2f}mm 偏大，标定外推可能不稳定。")
    print("下一步: python validate_mapping.py --marker-id 2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
