# -*- coding: utf-8 -*-
"""离线自检：用合成的两台相机模型验证射线三角化。

不需要机械臂，也不需要相机。直接运行：
    python test_stereo_offline.py

它构造两台“光轴竖直、像平面可能有旋转”的理想相机，把若干已知 3D
点投影成像素，再用 stereo.triangulate() 反算，检查误差是否接近 0。
"""

import numpy as np

from calibration import CameraModel
from stereo import apply_delta, baseline, camera_center, triangulate


def make_true_camera(cx, cy, H, f, Xc, Yc, rot_deg):
    return {"cx": cx, "cy": cy, "H": H, "f": f,
            "Xc": Xc, "Yc": Yc, "rot": rot_deg}


def make_model(cam, z_ref=150.0, width=640, height=480):
    """把真实相机参数写成 calibration.CameraModel 需要的单应矩阵。"""
    theta = np.radians(cam["rot"])
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta), np.cos(theta)]])
    s = (cam["H"] - z_ref) / cam["f"]          # 参考平面处 mm/px
    A = s * R
    t = np.array([cam["Xc"], cam["Yc"]]) - A @ np.array([cam["cx"], cam["cy"]])
    M = np.array([[A[0, 0], A[0, 1], t[0]],
                  [A[1, 0], A[1, 1], t[1]],
                  [0.0, 0.0, 1.0]])
    return CameraModel({
        "cx": cam["cx"], "cy": cam["cy"], "H": cam["H"], "z_ref": z_ref,
        "homography": M.tolist(),
        "image_width": width, "image_height": height,
    })


def project_true(cam, P):
    """真实相机的投影：3D 点 -> 像素。"""
    theta = np.radians(cam["rot"])
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta), np.cos(theta)]])
    d = R.T @ (cam["f"] * (np.asarray(P[:2], float) - np.array([cam["Xc"], cam["Yc"]]))
               / (cam["H"] - float(P[2])))
    return np.array([cam["cx"], cam["cy"]], float) + d


def main():
    # 两台相机：基线 51mm，第二台像平面旋转 25 度
    cam0 = make_true_camera(cx=320, cy=240, H=320, f=520, Xc=200, Yc=0, rot_deg=0)
    cam1 = make_true_camera(cx=320, cy=240, H=320, f=520, Xc=150, Yc=10, rot_deg=25)
    m0 = make_model(cam0)
    m1 = make_model(cam1)

    print(f"基线 = {baseline(m0, m1):.3f} mm")
    print(f"cam0 光心 = {np.round(camera_center(m0), 3)}")
    print(f"cam1 光心 = {np.round(camera_center(m1), 3)}")
    print()

    points = [
        (180, -20, 0), (200, 20, 0), (160, 40, 0),
        (180, -20, 40), (200, 20, 40), (160, 40, 40),
        (180, -20, 80), (200, 20, 80), (160, 40, 80),
        (170, 10, 120),
    ]

    worst = 0.0
    for P in points:
        p0 = project_true(cam0, P)
        p1 = project_true(cam1, P)
        Q, gap, angle = triangulate(m0, p0, m1, p1)
        err = float(np.linalg.norm(Q - np.array(P, float)))
        worst = max(worst, err)
        print(f"P={P}  p0=({p0[0]:7.2f},{p0[1]:7.2f})  p1=({p1[0]:7.2f},{p1[1]:7.2f})  "
              f"Q=({Q[0]:7.3f},{Q[1]:7.3f},{Q[2]:7.3f})  "
              f"err={err:.6f}mm  angle={angle:4.1f}deg  gap={gap:.6f}mm")

    print()
    print(f"最大误差 = {worst:.6f} mm")
    if worst > 1e-6:
        print("[X] 三角化自检失败")
        return 1

    # Δ 换算检查：F_cmd = Q - delta 应满足 F_cmd + delta = Q
    delta = np.array([10.0, -5.0, 30.0])
    Q = np.array([190.0, 15.0, 40.0])
    F = apply_delta(Q, delta)
    if not np.allclose(F + delta, Q):
        print("[X] delta 换算检查失败")
        return 1

    print("[OK] 三角化自检通过（误差仅为浮点误差）")
    print("[OK] delta 换算检查通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
