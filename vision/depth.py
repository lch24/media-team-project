"""离线回放双目标定点，或对已匹配的两路原始像素计算法兰坐标。"""
import argparse
import json
from pathlib import Path

import numpy as np
from control.calibration import CameraModel
from control.stereo import triangulate

DATA = Path(__file__).resolve().parents[1] / "control" / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cam0", nargs=2, type=float, metavar=("U", "V"))
    parser.add_argument("--cam1", nargs=2, type=float, metavar=("U", "V"))
    args = parser.parse_args()
    models = [CameraModel.load(DATA / f"dual_cam{i}.json") for i in (0, 1)]

    def locate(pixel0, pixel1):
        for model, (u, v) in zip(models, [pixel0, pixel1]):
            if not (0 <= u < model.image_width and 0 <= v < model.image_height):
                parser.error("坐标超出标定画幅")
        return triangulate(models[0], pixel0, models[1], pixel1)

    if args.cam0 is not None or args.cam1 is not None:
        if args.cam0 is None or args.cam1 is None:
            parser.error("需要同一物理点在 cam0 和 cam1 标定画幅中的坐标")
        point, gap, angle = locate(args.cam0, args.cam1)
        print("flange_xyz_mm", point, "ray_gap_mm", gap, "angle_deg", angle)
        return

    errors = []
    for pose in json.loads((DATA / "dual_points.json").read_text())["poses"]:
        if not all(pose.get(key) for key in ("reached", "actual", "cam0", "cam1")):
            continue
        pixels = [(pose[key]["u"], pose[key]["v"]) for key in ("cam0", "cam1")]
        point, gap, angle = locate(*pixels)
        actual = pose["actual"][2]
        errors.append(abs(point[2] - actual))
        print(f"Z={point[2]:.2f} mm   reference={actual:.2f}   gap={gap:.2f}   angle={angle:.1f} deg")
    print(f"calibration replay n={len(errors)}  Z MAE={np.mean(errors):.2f} mm")


if __name__ == "__main__":
    main()
