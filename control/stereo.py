# -*- coding: utf-8 -*-
"""双相机射线三角化。

每个相机先用机械臂标定出一个 CameraModel（见 calibration.py）。
对任意像素，把它在 z=0 和 z=z1 两个高度的映射点连起来，就得到
该像素在“法兰坐标系”中的一条射线。两台相机的两条射线求最近点，
就是该物理点在法兰坐标系中的 3D 位置。

注意：
    模型标定时记录的是法兰位姿，所以三角化结果是“法兰坐标系”下的点。
    要变成“吸盘尖端应该到达的位置”，再减去一次标定的工具偏移 delta
    （见 offset_calibrate.py 和 apply_delta）。
"""

import math

import numpy as np


def ray(model, u, v):
    """返回像素 (u, v) 对应射线上的两个点 P0, P1（法兰坐标系，mm）。

    P0 在 z=0，P1 在 z=min(100, H/2)。两点确定一条射线。
    """
    h = float(model.H)
    z0 = 0.0
    z1 = min(100.0, 0.5 * (h - 1.0))
    if z1 <= z0 + 1.0:
        z1 = 0.5 * (h - 1.0)
    if z1 <= z0:
        raise ValueError("模型高度 H 太小，无法构造射线")

    x0, y0 = model.map_pixel(u, v, z0)
    x1, y1 = model.map_pixel(u, v, z1)
    return (np.array([x0, y0, z0], dtype=float),
            np.array([x1, y1, z1], dtype=float))


def triangulate(model_a, pixel_a, model_b, pixel_b):
    """两条射线求最近点。

    参数:
        model_a, model_b: CameraModel
        pixel_a: (u, v)
        pixel_b: (u, v)

    返回:
        point   两条射线最近点的中点，法兰坐标系 (x, y, z)，单位 mm
        gap_mm  两条射线最近点之间的距离，越小越可信
        angle_deg 两条射线的夹角，越小三角化越病态
    """
    a0, a1 = ray(model_a, float(pixel_a[0]), float(pixel_a[1]))
    b0, b1 = ray(model_b, float(pixel_b[0]), float(pixel_b[1]))

    da = a1 - a0
    db = b1 - b0
    na = float(np.linalg.norm(da))
    nb = float(np.linalg.norm(db))
    if na < 1e-9 or nb < 1e-9:
        raise ValueError("射线退化")

    cosang = abs(float(da @ db)) / (na * nb)
    angle = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))

    # 最小化 |(a0 + t*da) - (b0 + s*db)|^2
    w = a0 - b0
    mat = np.array([[da @ da, -(da @ db)],
                    [da @ db, -(db @ db)]], dtype=float)
    rhs = np.array([-(da @ w), -(db @ w)], dtype=float)
    try:
        t, s = np.linalg.solve(mat, rhs)
    except np.linalg.LinAlgError as exc:
        raise ValueError("两条射线平行，无法三角化") from exc

    pa = a0 + t * da
    pb = b0 + s * db
    point = 0.5 * (pa + pb)
    gap = float(np.linalg.norm(pa - pb))
    return point, gap, angle


def camera_center(model):
    """模型对应的相机光心（法兰坐标系近似值）。

    主点 c 在任意 z 上都映射到同一个 XY，因此 XY 用 z=0 求，
    z 直接用模型拟合出的相机高度 H。
    """
    x, y = model.map_pixel(float(model.cx), float(model.cy), 0.0)
    return np.array([x, y, float(model.H)], dtype=float)


def baseline(model_a, model_b):
    """两台相机光心之间的距离（mm）。"""
    return float(np.linalg.norm(camera_center(model_a) - camera_center(model_b)))


def apply_delta(point, delta):
    """把三角化点换算成法兰目标位姿：F_cmd = Q - delta。"""
    return np.asarray(point, dtype=float) - np.asarray(delta, dtype=float)
