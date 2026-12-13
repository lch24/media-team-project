# -*- coding: utf-8 -*-
"""红色物块的像素中心检测。

对最大红色连通域做距离变换，取最大内切圆的圆心作为物块中心像素。
竖直放置的立方体外轮廓近似中心对称的六边形，轮廓最大内切圆圆心
就是立方体 3D 中心在两台相机里的投影；两个视角对应同一个物理点，
三角化不会像“取顶面质心”那样因为两台相机看到的侧面比例不同而偏。

两台相机实测：内切圆心与双视角视觉外壳（visual hull）最深点完全一致，
比旧的顶面质心稳定（旧方法在两台相机间差 7mm 左右）。
"""

import cv2
import numpy as np

HSV_LO_1 = (0, 120, 80)
HSV_HI_1 = (8, 255, 255)
HSV_LO_2 = (172, 120, 80)
HSV_HI_2 = (180, 255, 255)
MIN_AREA = 300


def red_component_mask(frame):
    """返回最大红色连通域的 0/255 掩膜；没有则返回 None。"""
    if frame is None:
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(
        cv2.inRange(hsv, HSV_LO_1, HSV_HI_1),
        cv2.inRange(hsv, HSV_LO_2, HSV_HI_2),
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_AREA:
            continue
        if best is None or area > int(stats[best, cv2.CC_STAT_AREA]):
            best = i
    if best is None:
        return None
    return (labels == best).astype(np.uint8) * 255


def detect_red_block(frame):
    """检测红色物块，返回 {u, v, radius, area, bbox}；找不到返回 None。

    (u, v) 是轮廓最大内切圆的圆心，radius 是内切圆半径（像素）。
    """
    mask = red_component_mask(frame)
    if mask is None:
        return None
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    v, u = np.unravel_index(np.argmax(dist), dist.shape)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return {
        "u": float(u),
        "v": float(v),
        "radius": float(dist[v, u]),
        "area": int(len(xs)),
        "bbox": [int(xs.min()), int(ys.min()),
                 int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
    }
