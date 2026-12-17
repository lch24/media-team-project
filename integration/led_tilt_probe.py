# -*- coding: utf-8 -*-
"""双目 5x5 LED 点阵倾角估算与相机 MJPG/720p 实测工具。

原理：
  1. myCobot 280 M5 顶部 5x5 LED 点阵与末端吸盘支架刚性相连，25 颗灯珠在画面中颗粒分明；
  2. 连拍多帧（默认 10 帧，30fps 下仅需 ~0.35s）时间平均降噪，再在左右两路画面中提取全部 25 颗灯珠的亚像素质心；
  3. 自动在 4 种 90° 旋转对称中选出射线残差最小、3D 最共面的唯一对应，将 25 颗灯珠三角化到 3D 空间；
  4. 对 25 个 3D 点做 SVD 平面拟合，直接求出末端平面的三维法向量、总倾角与 X/Y 分量倾角，
     并同步对比“4 角点拟合”与“25 点全阵拟合”的稳定性差异。

明日实验室按顺序执行的 4 条命令（仓库根目录执行）：
  1. 先标定真实桌面平面法向量（平放 2~4 个 ArUco 码，推荐 3~4 个组成大三角形/矩形）：
       python -m integration.led_tilt_probe --calibrate-table --live --frames 8

  2. 探测两台相机开 MJPG 压缩后能否同时跑 720p（以及实测帧率）：
       python -m integration.led_tilt_probe --probe-mjpg

  3. 用中亮度绿灯 (0, 140, 0) 连拍 10 帧测相对桌面的真实 LED 倾角，并同步记录 J1~J6 关节角：
       python -m integration.led_tilt_probe --live --color green --set-led 0 140 0 --frames 10

  4. 视觉闭环自动调平（自动对齐已标定的桌面法向量 n_table，直到相对桌面倾角 < 1°）：
       python -m integration.led_tilt_probe --auto-level --color green --set-led 0 140 0 --frames 8

  5. 离线用仓库实拍图验证算法（无需连任何硬件）：
       python -m integration.led_tilt_probe --calibrate-table --img0 control/archive/debug_dual/check_cam0.png --img1 control/archive/debug_dual/check_cam1.png --model0 control/archive/dual_cam0_v1.json --model1 control/archive/dual_cam1_v1.json
       python -m integration.led_tilt_probe --img0 control/archive/probe/cat_hover_cam0.png --img1 control/archive/probe/cat_hover_cam1.png --model0 control/archive/dual_cam0_v1.json --model1 control/archive/dual_cam1_v1.json --color blue
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import cv2
import numpy as np

from control.calibration import ARUCO_DICT, CameraModel, detect_aruco_markers
from control.stereo import triangulate

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TABLE_PLANE = REPO_ROOT / "integration" / "outputs" / "led_tilt" / "table_plane.json"


# ------------------------------------------------------------------ 1. LED 区域与 25 点亚像素提取
def _color_response(frame_bgr: np.ndarray, color: str) -> tuple[np.ndarray, np.ndarray]:
    """返回指定颜色的粗掩膜与突出该颜色灯珠的浮点响应图。"""
    b, g, r = cv2.split(frame_bgr.astype(np.float32))
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    if color == "green":
        mask = cv2.inRange(hsv, (35, 80, 90), (95, 255, 255))
        resp = np.clip(g - 0.5 * (r + b), 0.0, 255.0)
    elif color == "red":
        m1 = cv2.inRange(hsv, (0, 80, 90), (12, 255, 255))
        m2 = cv2.inRange(hsv, (168, 80, 90), (180, 255, 255))
        mask = cv2.bitwise_or(m1, m2)
        resp = np.clip(r - 0.5 * (g + b), 0.0, 255.0)
    else:  # blue
        mask = cv2.inRange(hsv, (85, 95, 110), (145, 255, 255))
        resp = np.clip(b - 0.5 * (r + g), 0.0, 255.0)
    return mask, resp


def find_led_roi(frame_bgr: np.ndarray, color: str = "blue") -> Optional[Tuple[int, int, int, int]]:
    """定位机械臂顶部 5x5 LED 面板的近似方形外接框 (x0, y0, x1, y1)，排除蓝色收纳筐。"""
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask, _ = _color_response(frame_bgr, color)
    k = max(5, int(round(w / 90.0)) | 1)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    min_area = 350 if w <= 700 else 1400
    max_side = int(round(w * 0.26))
    min_vmean = 110.0 if color == "blue" else 75.0
    min_vp95 = 205.0 if color == "blue" else 210.0
    min_vp99 = 232.0

    best = None
    for i in range(1, n):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if area < min_area or max(bw, bh) > max_side:
            continue
        if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
            continue
        ratio = bw / max(bh, 1)
        if not (0.55 <= ratio <= 1.75):
            continue
        v_vals = hsv[:, :, 2][labels == i]
        if not v_vals.size:
            continue
        vmean = float(v_vals.mean())
        vp95 = float(np.percentile(v_vals, 95))
        vp99 = float(np.percentile(v_vals, 99))
        # 真 LED 灯珠核心必然高光发白 (vp99>=232, vp95>=210)，彻底排除哑光绿木块/红蓝塑料箱误检！
        if vmean < min_vmean or vp95 < min_vp95 or vp99 < min_vp99:
            continue
        squareness = 1.0 - abs(1.0 - ratio)
        # 优先灯珠峰值高、形状方正的 LED 面板（避开较暗的塑料筐，同时不惩罚“无光晕黑底清晰灯珠”）
        score = area * squareness * ((vp95 / 255.0) ** 2) * (vmean / 255.0)
        if best is None or score > best[0]:
            pad = max(6, int(round(max(bw, bh) * 0.14)))
            best = (score, (max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)))
    return None if best is None else best[1]


def extract_led_grid_5x5(
    frame_bgr: np.ndarray,
    color: str = "blue",
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]], str]:
    """在单张图像里提取 5x5 LED 点阵的 25 个亚像素圆心，返回 (grid[5,5,2], roi, note)。"""
    roi = find_led_roi(frame_bgr, color=color)
    if roi is None:
        return None, None, f"未检测到 {color} LED 区域"
    x0, y0, x1, y1 = roi
    patch = frame_bgr[y0:y1, x0:x1]

    # 用高饱和度掩膜严格锁定 LED 发光区内部，彻底排除灰色/白色外壳上的微弱蓝色反光
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    if color == "green":
        cm_strict = cv2.inRange(hsv, (35, 85, 80), (95, 255, 255))
    elif color == "red":
        cm_strict = cv2.bitwise_or(
            cv2.inRange(hsv, (0, 85, 80), (14, 255, 255)),
            cv2.inRange(hsv, (166, 85, 80), (180, 255, 255)),
        )
    else:
        cm_strict = cv2.inRange(hsv, (88, 95, 95), (145, 255, 255))

    # 只保留最大连通块（LED 面板主体），并做闭运算把过曝发白的灯芯包进去、同时轻微腐蚀掉外壳边缘杂光
    k_close = max(9, int(round(min(patch.shape[:2]) / 10.0)) | 1)
    cm_panel = cv2.morphologyEx(cm_strict, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
    n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(cm_panel, 8)
    if n_c <= 1:
        return None, roi, "高饱和度 LED 面板掩膜为空"
    main_idx = 1 + int(np.argmax(st_c[1:, cv2.CC_STAT_AREA]))
    cm = (lbl_c == main_idx).astype(np.uint8) * 255

    # 构造在每颗灯珠正中心呈实心单峰的信号图（面板外已被 cm 严格置零，彻底避免塑料外壳干扰）：
    # 注意：不能仅用 g - 0.5*(r+b)，因为灯珠中心过曝发白 (255,255,255) 时色差会归零形成“甜甜圈空心”，导致质心偏到绿晕边缘！
    b_ch, g_ch, r_ch = cv2.split(patch.astype(np.float32))
    if color == "green":
        sig = g_ch
    elif color == "red":
        sig = r_ch
    else:
        sig = 0.5 * (b_ch + g_ch)

    # 优先轻微向内腐蚀 1px 避开塑料内边框反光；若边界角灯珠被削掉导致不足 25 颗，则自动回退到未腐蚀的 cm
    cm_eroded = cv2.erode(cm, np.ones((3, 3), np.uint8))
    mask_candidates = [cm_eroded, cm] if int(np.count_nonzero(cm_eroded)) >= 50 else [cm]

    side_est = math.sqrt(float(st_c[main_idx, cv2.CC_STAT_AREA]))
    dot_pitch = max(5.5, side_est / 5.4)
    s_small = max(0.9, dot_pitch * 0.14)
    s_large = max(2.0, dot_pitch * 0.38)
    win = max(5, int(round(dot_pitch * 0.48)) | 1)
    min_sep = max(3.5, dot_pitch * 0.52)

    selected = []
    dog = None
    bg_fill = 0.0
    for cm_use in mask_candidates:
        in_vals = sig[cm_use > 0]
        bg_fill = float(np.percentile(in_vals, 15)) if in_vals.size else 0.0
        filled = np.where(cm_use > 0, sig, bg_fill)
        dog = cv2.GaussianBlur(filled, (0, 0), s_small) - cv2.GaussianBlur(filled, (0, 0), s_large)
        dog = np.clip(dog, 0.0, None) * (cm_use > 0).astype(np.float32)
        if float(dog.max()) < 3.0:
            continue
        dilated = cv2.dilate(dog, np.ones((win, win), np.uint8))
        peak_thr = float(dog.max()) * 0.10
        ys, xs = np.where((dog >= peak_thr) & (dog == dilated))
        raw_peaks = sorted(zip(dog[ys, xs].tolist(), xs.tolist(), ys.tolist()), reverse=True)
        cand = []
        for val, px, py in raw_peaks:
            if any(math.hypot(px - sx, py - sy) < min_sep for _, sx, sy in cand):
                continue
            cand.append((val, float(px), float(py)))
            if len(cand) >= 25:
                break
        if len(cand) > len(selected):
            selected = cand
        if len(selected) >= 25:
            break

    if dog is None or float(dog.max()) < 12.0:
        return None, roi, "LED 点阵峰值对比度过低（排除哑光色块误检）"

    if len(selected) < 25:
        return None, roi, f"只检测到 {len(selected)} 颗灯珠（需要 25 颗），可尝试调低 LED 亮度或换绿灯"

    # 对每颗灯珠在局部半径内用实心亮度（去掉局部低亮度光晕）加权求亚像素质心，居中极稳
    r_cent = max(2, int(round(dot_pitch * 0.30)))
    ph, pw = sig.shape
    pts = []
    for _, px, py in selected:
        ix, iy = int(round(px)), int(round(py))
        cx0, cx1 = max(0, ix - r_cent), min(pw, ix + r_cent + 1)
        cy0, cy1 = max(0, iy - r_cent), min(ph, iy + r_cent + 1)
        sub_sig = np.clip(sig[cy0:cy1, cx0:cx1] - bg_fill, 0.0, None)
        smax = float(sub_sig.max())
        w_sub = np.where(sub_sig >= smax * 0.45, sub_sig, 0.0) ** 1.5 if smax > 1e-3 else np.clip(dog[cy0:cy1, cx0:cx1], 0.0, None)
        s = float(w_sub.sum())
        if s > 1e-6:
            gy, gx = np.mgrid[cy0:cy1, cx0:cx1]
            ux = float((w_sub * gx).sum() / s) + x0
            uy = float((w_sub * gy).sum() / s) + y0
        else:
            ux, uy = px + x0, py + y0
        pts.append([ux, uy])

    pts_arr = np.asarray(pts, dtype=np.float64)
    grid = _sort_points_to_5x5(pts_arr)
    if grid is None:
        return None, roi, "25 颗灯珠排成 5x5 网格失败"
    return grid, roi, "ok"


def _sort_points_to_5x5(pts: np.ndarray) -> Optional[np.ndarray]:
    """把 25 个 2D 点按最小外接矩形的两个正交主轴排成 (5, 5, 2) 规则网格。"""
    if pts.shape != (25, 2):
        return None
    rect = cv2.minAreaRect(pts.astype(np.float32))
    box = cv2.boxPoints(rect).astype(np.float64)
    # 两条相邻边定义网格主轴 e1, e2（保证右手系 e1 x e2 > 0）
    e1 = box[1] - box[0]
    e2 = box[3] - box[0]
    n1, n2 = np.linalg.norm(e1), np.linalg.norm(e2)
    if n1 < 5.0 or n2 < 5.0:
        return None
    e1 /= n1
    e2 /= n2
    if e1[0] * e2[1] - e1[1] * e2[0] < 0:
        e2 = -e2

    center = pts.mean(axis=0)
    rel = pts - center
    u_proj = rel @ e1
    v_proj = rel @ e2

    # 先按 v_proj 分成 5 行，再每行内按 u_proj 排序
    order_v = np.argsort(v_proj)
    grid = np.zeros((5, 5, 2), dtype=np.float64)
    for r in range(5):
        row_idx = order_v[r * 5:(r + 1) * 5]
        row_sorted = row_idx[np.argsort(u_proj[row_idx])]
        grid[r] = pts[row_sorted]
    return grid


# ------------------------------------------------------------------ 2. 双目自动配对与 3D 平面倾角拟合
def _scale_grid_to_model(grid: np.ndarray, frame_wh: Tuple[int, int], model: CameraModel) -> np.ndarray:
    """将采集分辨率下的像素坐标精确映射到标定模型分辨率（支持 16:9 720p <-> 4:3 480p 等比居中裁剪）。"""
    fw, fh = float(frame_wh[0]), float(frame_wh[1])
    mw, mh = float(model.image_width), float(model.image_height)
    if abs(fw - mw) < 1e-3 and abs(fh - mh) < 1e-3:
        return grid.copy()
    out = grid.astype(np.float64).copy()
    aspect_f = fw / max(1.0, fh)
    aspect_m = mw / max(1.0, mh)
    if abs(aspect_f - aspect_m) < 0.02:
        out[:, :, 0] *= mw / max(1.0, fw)
        out[:, :, 1] *= mh / max(1.0, fh)
    elif aspect_f > aspect_m:
        # 采集画幅更宽（例如 1280x720 16:9 映射到 640x480 4:3）：纵向等比缩放 + 横向居中裁剪
        scale = mh / max(1.0, fh)
        crop_x = 0.5 * (fw - mw / scale)
        out[:, :, 0] = (out[:, :, 0] - crop_x) * scale
        out[:, :, 1] = out[:, :, 1] * scale
    else:
        scale = mw / max(1.0, fw)
        crop_y = 0.5 * (fh - mh / scale)
        out[:, :, 0] = out[:, :, 0] * scale
        out[:, :, 1] = (out[:, :, 1] - crop_y) * scale
    return out


def _relative_tilt_against_ref(normal: np.ndarray, ref_normal: np.ndarray) -> dict[str, float]:
    """计算 LED 法向量 normal 相对于参考桌面法向量 ref_normal 的夹角与 X/Y 分量（度）。

    当 ref_normal = (0, 0, 1) 时退化为相对世界 Z 轴的倾角；
    当 ref_normal = n_table 时，整体双目/底座微倾会被严格抵消。
    """
    n = np.asarray(normal, dtype=np.float64)
    n /= max(1e-12, float(np.linalg.norm(n)))
    r = np.asarray(ref_normal, dtype=np.float64)
    r /= max(1e-12, float(np.linalg.norm(r)))
    if r[2] < 0:
        r = -r
    if float(n @ r) < 0:
        n = -n

    # 构造以 ref_normal 为局部 Z 轴的右手正交基 (ex, ey, r)，尽量与世界 X/Y 方向一致
    wx = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    ex = wx - float(wx @ r) * r
    ex /= max(1e-12, float(np.linalg.norm(ex)))
    ey = np.cross(r, ex)
    ey /= max(1e-12, float(np.linalg.norm(ey)))

    nx = float(n @ ex)
    ny = float(n @ ey)
    nz = float(n @ r)
    total = math.degrees(math.acos(max(-1.0, min(1.0, nz))))
    tx = math.degrees(math.atan2(nx, nz))
    ty = math.degrees(math.atan2(ny, nz))
    return {
        "tilt_total_deg": round(total, 2),
        "tilt_x_deg": round(tx, 2),
        "tilt_y_deg": round(ty, 2),
    }


def load_table_normal(path: Optional[str | Path]) -> tuple[np.ndarray, Optional[dict[str, Any]]]:
    """读取桌面标定法向量；不存在或倾角异常（>15°）时安全回退到世界竖直轴 (0, 0, 1)。"""
    if path is not None and Path(path).exists():
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if float(data.get("table_tilt_from_world_z_deg", 0.0)) > 15.0 or data.get("trusted") is False:
            print(f"[!] 忽略不可信的桌面标定文件 {path}（倾角 {data.get('table_tilt_from_world_z_deg')}° > 15°），安全回退到世界 Z 轴")
            return np.array([0.0, 0.0, 1.0], dtype=np.float64), None
        vec = np.asarray(data["table_normal"], dtype=np.float64)
        vec /= max(1e-12, float(np.linalg.norm(vec)))
        return vec, data
    return np.array([0.0, 0.0, 1.0], dtype=np.float64), None


def calibrate_table_plane_from_frames(
    f0: np.ndarray,
    f1: np.ndarray,
    model0: CameraModel,
    model1: CameraModel,
    out_dir: Path,
    dict_name: str = ARUCO_DICT,
) -> dict[str, Any]:
    """用桌面平放的多枚 ArUco 码全部角点三角化并 SVD 拟合真实桌面法向量 n_table。"""
    m0_list = detect_aruco_markers(f0, dict_name=dict_name)
    m1_list = detect_aruco_markers(f1, dict_name=dict_name)
    by_id0 = {m["id"]: m for m in m0_list}
    by_id1 = {m["id"]: m for m in m1_list}
    common_ids = sorted(set(by_id0) & set(by_id1))
    if not common_ids:
        raise RuntimeError(f"两路画面没有共同检测到的 ArUco 码（cam0={list(by_id0)}, cam1={list(by_id1)}）")

    h0, w0 = f0.shape[:2]
    h1, w1 = f1.shape[:2]
    sx0, sy0 = int(model0.image_width) / max(1, w0), int(model0.image_height) / max(1, h0)
    sx1, sy1 = int(model1.image_width) / max(1, w1), int(model1.image_height) / max(1, h1)

    pts_3d = []
    gaps = []
    marker_centers_3d = []
    for mid in common_ids:
        c0s = by_id0[mid]["corners"]
        c1s = by_id1[mid]["corners"]
        m_pts = []
        for p0, p1 in zip(c0s, c1s):
            q, gap, _ = triangulate(model0, (p0[0] * sx0, p0[1] * sy0), model1, (p1[0] * sx1, p1[1] * sy1))
            pts_3d.append(q)
            m_pts.append(q)
            gaps.append(gap)
        marker_centers_3d.append(np.mean(m_pts, axis=0))

    pts_arr = np.asarray(pts_3d, dtype=np.float64)
    plane = _fit_plane_stats(pts_arr)
    # 检验点云在桌面两个主方向上的跨度，判断是否存在“仅 2 枚共线导致窄基线”风险
    centered = pts_arr - pts_arr.mean(axis=0)
    _, svals, _ = np.linalg.svd(centered, full_matrices=False)
    span_ratio = float(svals[1] / max(1e-6, svals[0]))
    warning = None
    if len(common_ids) < 3 or span_ratio < 0.25:
        warning = (
            f"当前仅检测到 {len(common_ids)} 枚共同 ArUco 码（正交跨度比={span_ratio:.2f}），"
            "垂直于码连线方向的平面倾角可能略受限于单码宽度；建议在黄板另一角临时多平放 1~2 枚 ArUco 码形成大三角形。"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    # 保存标注预览图
    vis0, vis1 = f0.copy(), f1.copy()
    for mid in common_ids:
        for vis, by_id in ((vis0, by_id0), (vis1, by_id1)):
            pts = np.rint(np.asarray(by_id[mid]["corners"])).astype(np.int32)
            cv2.polylines(vis, [pts], True, (0, 255, 0), 2, cv2.LINE_AA)
            ctr = tuple(np.rint(by_id[mid]["center"]).astype(int).tolist())
            cv2.putText(vis, f"ID:{mid}", (ctr[0] - 20, ctr[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    tw = 640
    th0 = max(1, int(round(h0 * tw / max(1, w0))))
    th1 = max(1, int(round(h1 * tw / max(1, w1))))
    th = min(th0, th1)
    panel = cv2.hconcat([cv2.resize(vis0, (tw, th)), cv2.resize(vis1, (tw, th))])
    vis_path = out_dir / "table_plane_aruco.png"
    cv2.imwrite(str(vis_path), panel)

    trusted = (len(common_ids) >= 2) and (plane["tilt_total_deg"] <= 15.0) and (plane["plane_rmse_mm"] <= 5.0)
    if not trusted:
        extra = (
            f"检测到异常桌面倾角 {plane['tilt_total_deg']}° 或有效码不足（仅 {len(common_ids)} 枚），"
            "已标记 trusted=False，未写入生效基准（请确保两路共同看到 ≥3 枚平放桌面的 ArUco 码且使用匹配的相机标定文件）。"
        )
        warning = f"{extra} {warning}" if warning else extra

    result = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "trusted": trusted,
        "marker_ids": common_ids,
        "n_corners": len(pts_3d),
        "span_ratio": round(span_ratio, 3),
        "mean_ray_gap_mm": round(float(np.mean(gaps)), 3),
        "table_center_xyz_mm": plane["center_xyz_mm"],
        "table_normal": plane["normal"],
        "table_tilt_from_world_z_deg": plane["tilt_total_deg"],
        "table_tilt_x_deg": plane["tilt_x_deg"],
        "table_tilt_y_deg": plane["tilt_y_deg"],
        "plane_rmse_mm": plane["plane_rmse_mm"],
        "warning": warning,
        "vis_path": str(vis_path),
    }
    if trusted:
        json_path = out_dir / "table_plane.json"
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        result["saved_path"] = str(json_path)
    else:
        result["saved_path"] = None
    return result


def _fit_plane_stats(pts_3d: np.ndarray, ref_normal: Optional[np.ndarray] = None) -> dict[str, Any]:
    mean_pt = pts_3d.mean(axis=0)
    centered = pts_3d - mean_pt
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1].astype(np.float64)
    if normal[2] < 0:
        normal = -normal
    normal /= max(1e-12, float(np.linalg.norm(normal)))

    dists = centered @ normal
    rmse = float(np.sqrt(np.mean(dists ** 2)))
    vs_z = _relative_tilt_against_ref(normal, np.array([0.0, 0.0, 1.0]))
    out = {
        "center_xyz_mm": [round(float(v), 2) for v in mean_pt],
        "normal": [round(float(v), 5) for v in normal],
        "tilt_total_deg": vs_z["tilt_total_deg"],
        "tilt_x_deg": vs_z["tilt_x_deg"],
        "tilt_y_deg": vs_z["tilt_y_deg"],
        "plane_rmse_mm": round(rmse, 3),
    }
    if ref_normal is not None:
        vs_ref = _relative_tilt_against_ref(normal, ref_normal)
        out["vs_table"] = vs_ref
    return out


def _scale_grid_to_dims(
    grid: np.ndarray,
    frame_size: Tuple[int, int],
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """将检测帧坐标映射回目标标定分辨率（与 _scale_grid_to_model 同源，支持 1280x720 16:9 -> 640x480 4:3 居中裁剪）。"""
    fw, fh = float(frame_size[0]), float(frame_size[1])
    mw, mh = float(target_w), float(target_h)
    if abs(fw - mw) < 1e-3 and abs(fh - mh) < 1e-3:
        return grid.copy()
    out = grid.astype(np.float64).copy()
    aspect_f = fw / max(1.0, fh)
    aspect_m = mw / max(1.0, mh)
    if abs(aspect_f - aspect_m) < 0.02:
        out[:, :, 0] *= mw / max(1.0, fw)
        out[:, :, 1] *= mh / max(1.0, fh)
    elif aspect_f > aspect_m:
        scale = mh / max(1.0, fh)
        crop_x = 0.5 * (fw - mw / scale)
        out[:, :, 0] = (out[:, :, 0] - crop_x) * scale
        out[:, :, 1] = out[:, :, 1] * scale
    else:
        scale = mw / max(1.0, fw)
        crop_y = 0.5 * (fh - mh / scale)
        out[:, :, 0] = out[:, :, 0] * scale
        out[:, :, 1] = (out[:, :, 1] - crop_y) * scale
    return out


def solve_stereo_led_tilt(
    grid0: np.ndarray,
    grid1: np.ndarray,
    size0: Tuple[int, int],
    size1: Tuple[int, int],
    model0: CameraModel,
    model1: CameraModel,
    ref_normal: Optional[np.ndarray] = None,
    auto_stereo=None,
) -> dict[str, Any]:
    """自动解决 5x5 四向对称配对，三角化 25 颗灯珠并拟合 3D 倾角（支持免手拖 DLT (P0,P1) 直算！）。"""
    if auto_stereo is not None:
        g0 = _scale_grid_to_dims(grid0, size0, int(auto_stereo.image_width), int(auto_stereo.image_height))
        g1_base = _scale_grid_to_dims(grid1, size1, int(auto_stereo.image_width), int(auto_stereo.image_height))
    else:
        g0 = _scale_grid_to_model(grid0, size0, model0)
        g1_base = _scale_grid_to_model(grid1, size1, model1)

    best = None
    for rot_k in range(4):
        g1 = np.rot90(g1_base, k=rot_k, axes=(0, 1))
        pts = []
        gaps = []
        angs = []
        ok = True
        for r in range(5):
            for c in range(5):
                try:
                    if auto_stereo is not None:
                        p, gap, ang = auto_stereo.triangulate(g0[r, c], g1[r, c])
                    else:
                        p, gap, ang = triangulate(model0, g0[r, c], model1, g1[r, c])
                except Exception:
                    ok = False
                    break
                pts.append(p)
                gaps.append(gap)
                angs.append(ang)
            if not ok:
                break
        if not ok:
            continue
        pts_arr = np.asarray(pts, dtype=np.float64)
        pts_grid = pts_arr.reshape(5, 5, 3)
        plane_all = _fit_plane_stats(pts_arr, ref_normal=ref_normal)
        mean_gap = float(np.mean(gaps))

        # 物理边长一致性：相邻灯珠间距应相近、四个外边长应接近正方形
        e_top = float(np.linalg.norm(pts_grid[0, 4] - pts_grid[0, 0]))
        e_bot = float(np.linalg.norm(pts_grid[4, 4] - pts_grid[4, 0]))
        e_left = float(np.linalg.norm(pts_grid[4, 0] - pts_grid[0, 0]))
        e_right = float(np.linalg.norm(pts_grid[4, 4] - pts_grid[0, 4]))
        side_mean = 0.25 * (e_top + e_bot + e_left + e_right)
        side_std = float(np.std([e_top, e_bot, e_left, e_right]))

        # 正确旋转对应应同时具有最小射线残差、最小共面误差和最接近刚性正方形
        cost = mean_gap + 2.0 * plane_all["plane_rmse_mm"] + 0.5 * side_std
        if best is None or cost < best[0]:
            corners_3d = np.array([pts_grid[0, 0], pts_grid[0, 4], pts_grid[4, 4], pts_grid[4, 0]])
            plane_4 = _fit_plane_stats(corners_3d, ref_normal=ref_normal)
            swap_suspected = (mean_gap > 15.0) or (side_mean > 40.0) or (side_mean < 5.0)
            swap_hint = (
                f"检测到几何异常（射线 gap={mean_gap:.1f}mm，5x5 边长={side_mean:.1f}mm，正常约 10~20mm），"
                "左右相机编号 (cam0/cam1) 极可能反了！请先点「⇄ 交换左右相机」或传 --cam0 1 --cam1 0。"
                if swap_suspected
                else None
            )
            best = (
                cost,
                rot_k,
                np.rot90(grid1, k=rot_k, axes=(0, 1)),
                {
                    "rot_k": rot_k,
                    "mean_ray_gap_mm": round(mean_gap, 3),
                    "max_ray_gap_mm": round(float(np.max(gaps)), 3),
                    "mean_angle_deg": round(float(np.mean(angs)), 1),
                    "grid_side_mm": round(side_mean, 2),
                    "grid_side_std_mm": round(side_std, 2),
                    "swap_suspected": swap_suspected,
                    "swap_hint": swap_hint,
                    "fit_25dots": plane_all,
                    "fit_4corners": plane_4,
                },
            )

    if best is None:
        raise RuntimeError("双目三角化 25 颗灯珠失败")
    return {"matched_grid1": best[2], "result": best[3]}


def detect_camera_order_from_frames(
    fa: np.ndarray,
    fb: np.ndarray,
    model0: CameraModel,
    model1: CameraModel,
    color: str = "green",
) -> dict[str, Any]:
    """根据画面中的 5x5 LED 或桌面 ArUco 码自动判断 (fa, fb) 与 (model0, model1) 是否需要交换。"""
    sa = (fa.shape[1], fa.shape[0])
    sb = (fb.shape[1], fb.shape[0])

    # 1) 优先利用桌面共同 ArUco 码校验左右眼（带编码校验，绝不会被红箱子/色块误认成 LED！）
    ma = {m["id"]: m for m in detect_aruco_markers(fa)}
    mb = {m["id"]: m for m in detect_aruco_markers(fb)}
    common = sorted(set(ma) & set(mb))
    if common:
        def _eval_aruco(m_left, m_right, sl, sr):
            gaps, zs = [], []
            sxl, syl = int(model0.image_width) / max(1, sl[0]), int(model0.image_height) / max(1, sl[1])
            sxr, syr = int(model1.image_width) / max(1, sr[0]), int(model1.image_height) / max(1, sr[1])
            for mid in common:
                p0 = m_left[mid]["center"]
                p1 = m_right[mid]["center"]
                q, gap, _ = triangulate(model0, (p0[0] * sxl, p0[1] * syl), model1, (p1[0] * sxr, p1[1] * syr))
                gaps.append(float(gap))
                zs.append(float(q[2]))
            mean_gap = float(np.mean(gaps))
            # 桌面 ArUco 正常 Z 在 [-60, +120] mm 内；左右眼反了会飞到 -300mm 以下
            z_pen = float(np.mean([max(0.0, -60.0 - z) + max(0.0, z - 120.0) for z in zs]))
            return mean_gap, float(np.mean(zs)), mean_gap + 0.5 * z_pen

        gn, zn, cn = _eval_aruco(ma, mb, sa, sb)
        gs, zs, cs = _eval_aruco(mb, ma, sb, sa)
        swapped = cs < cn
        return {
            "ok": True,
            "method": f"aruco_{common}",
            "swapped": swapped,
            "normal_gap_mm": round(gn, 2),
            "swapped_gap_mm": round(gs, 2),
            "normal_z_mm": round(zn, 1),
            "swapped_z_mm": round(zs, 1),
            "reason": (
                f"基于 ArUco{common}：当前配对 gap={gn:.1f}mm/Z={zn:.0f}mm，"
                f"交换后 gap={gs:.1f}mm/Z={zs:.0f}mm"
            ),
        }

    # 2) 回退：桌面无共同 ArUco 时再用 5x5 LED（加严格物理边长与 gap 校验，防止红色背景误触发）
    for try_color in (color, "green", "blue", "red"):
        ga, _, _ = extract_led_grid_5x5(fa, color=try_color)
        gb, _, _ = extract_led_grid_5x5(fb, color=try_color)
        if ga is not None and gb is not None:
            try:
                rn = solve_stereo_led_tilt(ga, gb, sa, sb, model0, model1)["result"]
                rs = solve_stereo_led_tilt(gb, ga, sb, sa, model0, model1)["result"]
                cn = rn["mean_ray_gap_mm"] + 0.3 * abs(rn["grid_side_mm"] - 15.5) + rn["fit_25dots"]["plane_rmse_mm"]
                cs = rs["mean_ray_gap_mm"] + 0.3 * abs(rs["grid_side_mm"] - 15.5) + rs["fit_25dots"]["plane_rmse_mm"]
                best = rs if cs < cn else rn
                # 仅当较优一方确实符合真实 5x5 LED 物理尺度（边长 10~24mm、射线误差 <= 6mm）才采信
                if best["mean_ray_gap_mm"] > 6.0 or not (10.0 <= best["grid_side_mm"] <= 24.0):
                    continue
                swapped = cs < cn
                return {
                    "ok": True,
                    "method": f"led_{try_color}",
                    "swapped": swapped,
                    "normal_gap_mm": rn["mean_ray_gap_mm"],
                    "swapped_gap_mm": rs["mean_ray_gap_mm"],
                    "normal_side_mm": rn["grid_side_mm"],
                    "swapped_side_mm": rs["grid_side_mm"],
                    "reason": (
                        f"基于 {try_color} LED：当前配对 gap={rn['mean_ray_gap_mm']}mm/边长={rn['grid_side_mm']}mm，"
                        f"交换后 gap={rs['mean_ray_gap_mm']}mm/边长={rs['grid_side_mm']}mm"
                    ),
                }
            except Exception:
                pass
        if try_color == color and ga is None and gb is None:
            continue

    return {
        "ok": False,
        "method": "none",
        "swapped": False,
        "reason": "两路画面既未看到 25 颗 LED 也未看到共同 ArUco 码，无法自动判别左右眼",
    }


# ------------------------------------------------------------------ 3. 可视化与相机 MJPG 探测
def draw_led_overlay(frame_bgr: np.ndarray, grid: np.ndarray, roi: Tuple[int, int, int, int], title: str) -> np.ndarray:
    x0, y0, x1, y1 = roi
    h, w = frame_bgr.shape[:2]
    pad = max(25, int(round(max(x1 - x0, y1 - y0) * 0.4)))
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)

    crop = frame_bgr[cy0:cy1, cx0:cx1].copy()
    target = 420
    sx = target / max(1, crop.shape[1])
    sy = target / max(1, crop.shape[0])
    vis = cv2.resize(crop, (target, target), interpolation=cv2.INTER_NEAREST)

    def _pt(r, c):
        return (int(round((grid[r, c, 0] - cx0) * sx)), int(round((grid[r, c, 1] - cy0) * sy)))

    # 画 5x5 网格连线
    for r in range(5):
        for c in range(4):
            cv2.line(vis, _pt(r, c), _pt(r, c + 1), (0, 220, 220), 1, cv2.LINE_AA)
    for c in range(5):
        for r in range(4):
            cv2.line(vis, _pt(r, c), _pt(r + 1, c), (0, 220, 220), 1, cv2.LINE_AA)

    # 画 25 颗圆心与 4 个角点编号（角点用不同颜色标识，肉眼核对左右眼是否严格一致）
    corner_colors = {(0, 0): (0, 0, 255), (0, 4): (0, 255, 0), (4, 4): (255, 255, 0), (4, 0): (255, 0, 255)}
    for r in range(5):
        for c in range(5):
            p = _pt(r, c)
            col = corner_colors.get((r, c), (255, 255, 255))
            cv2.circle(vis, p, 5 if (r, c) in corner_colors else 3, col, -1)
            if (r, c) in corner_colors:
                cv2.putText(vis, f"{r},{c}", (p[0] + 5, p[1] - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    cv2.rectangle(vis, (0, 0), (target, 28), (20, 20, 25), -1)
    cv2.putText(vis, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
    return vis


def _open_cam(index: int, width: int, height: int, use_mjpg: bool = False):
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    if use_mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    ok_any = False
    for _ in range(10):
        ok, f = cap.read()
        if ok and f is not None and f.mean() > 1.0:
            ok_any = True
        time.sleep(0.02)
    if not ok_any:
        cap.release()
        return None
    return cap


def probe_dual_mjpg(cam0_idx: int, cam1_idx: int) -> int:
    """测试两台相机在默认格式 vs MJPG 下能否同时跑 640x480 / 1280x720，并测真实帧率。"""
    tests = [
        ("640x480 默认", 640, 480, False),
        ("640x480 MJPG", 640, 480, True),
        ("1280x720 默认", 1280, 720, False),
        ("1280x720 MJPG", 1280, 720, True),
    ]
    print(f"开始探测双目相机 (cam0={cam0_idx}, cam1={cam1_idx}) 的同时分辨率与帧率：\n")
    for label, w, h, mjpg in tests:
        c0 = _open_cam(cam0_idx, w, h, use_mjpg=mjpg)
        c1 = _open_cam(cam1_idx, w, h, use_mjpg=mjpg) if c0 is not None else None
        if c0 is None or c1 is None:
            print(f"  [X] {label:<16s} -> 打开失败 (cam0={'OK' if c0 else 'FAIL'}, cam1={'OK' if c1 else 'FAIL'})")
            if c0 is not None:
                c0.release()
            if c1 is not None:
                c1.release()
            continue
        try:
            t0 = time.perf_counter()
            n = 0
            f0 = f1 = None
            while time.perf_counter() - t0 < 1.2:
                ok0, t_f0 = c0.read()
                ok1, t_f1 = c1.read()
                if ok0 and ok1 and t_f0 is not None and t_f1 is not None:
                    f0, f1 = t_f0, t_f1
                    n += 1
            fps = n / max(1e-3, time.perf_counter() - t0)
            s0 = f"{f0.shape[1]}x{f0.shape[0]}" if f0 is not None else "?"
            s1 = f"{f1.shape[1]}x{f1.shape[0]}" if f1 is not None else "?"
            print(f"  [OK] {label:<16s} -> 实际画幅 cam0={s0}, cam1={s1}, 同步帧率≈{fps:.1f} fps")
        finally:
            c0.release()
            c1.release()
    return 0


# ------------------------------------------------------------------ 4. 视觉闭环自动调平（在线雅可比微扰法）
def solve_damped_level_step(
    tilt_xy: Sequence[float],
    jac: np.ndarray,
    damping: float = 0.7,
    max_step_deg: float = 5.0,
) -> Optional[Tuple[float, float]]:
    """根据实测 2x2 雅可比 J = d(tilt_x, tilt_y)/d(rx, ry)，计算安全的阻尼修正步长 (drx, dry)。"""
    det = float(np.linalg.det(jac))
    if not math.isfinite(det) or abs(det) < 0.08:
        return None
    t_vec = np.asarray([float(tilt_xy[0]), float(tilt_xy[1])], dtype=np.float64)
    delta = -float(damping) * np.linalg.solve(jac, t_vec)
    drx, dry = float(delta[0]), float(delta[1])
    # 按比例缩放限幅，保持修正方向不变
    peak = max(abs(drx), abs(dry))
    if peak > max_step_deg:
        scale = max_step_deg / peak
        drx *= scale
        dry *= scale
    return drx, dry


def _wrap_deg(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0


def _move_arm_ori(mc, xyz: Sequence[float], ori: Sequence[float], speed: int = 20) -> Optional[list[float]]:
    """保持当前 (x, y, z) 不变，安全调整腕部姿态 (rx, ry, rz)，并严格等待机械臂完全停稳。"""
    a = mc.get_angles()
    if not isinstance(a, (list, tuple)) or len(a) != 6 or a[0] == -1:
        return None
    cur_a = [float(v) for v in a]
    target = [float(xyz[0]), float(xyz[1]), float(xyz[2]),
              _wrap_deg(float(ori[0])), _wrap_deg(float(ori[1])), _wrap_deg(float(ori[2]))]
    ik = mc.solve_inv_kinematics(target, cur_a)
    if not isinstance(ik, (list, tuple)) or len(ik) != 6 or any(float(v) == -1 for v in ik):
        return None
    ik_f = [float(v) for v in ik]
    # 安全护栏：单步小幅调平不允许任意关节跳变 > 30°（防 IK 换支路翻转）
    if max(abs(ik_f[i] - cur_a[i]) for i in range(6)) > 30.0:
        return None
    mc.send_angles(ik_f, int(speed), _async=True)
    time.sleep(0.35)
    t_start = time.perf_counter()
    while time.perf_counter() - t_start < 2.8:
        try:
            if mc.is_moving() == 0:
                break
        except Exception:
            break
        time.sleep(0.1)
    # 停稳后再留 0.5s 消除机械微颤，防止多帧平均出现重影
    time.sleep(0.5)
    c = mc.get_coords()
    if isinstance(c, (list, tuple)) and len(c) == 6 and c[0] != -1:
        return [float(v) for v in c]
    return None


def _joint_summary(angles: Optional[Sequence[float]]) -> Optional[dict[str, Any]]:
    if not isinstance(angles, (list, tuple)) or len(angles) != 6:
        return None
    a = [round(float(v), 2) for v in angles]
    margins = [round(165.0 - abs(v), 1) for v in a]
    return {
        "angles_deg": a,
        "j4_j5_j6": a[3:6],
        "min_margin_to_limit_deg": min(margins),
        "j4_j5_margins_deg": margins[3:5],
    }


def _append_sample_log(out_dir: Path, record: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "tilt_samples.jsonl"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return log_path


def _measure_avg_tilt(
    cap0, cap1, model0: CameraModel, model1: CameraModel,
    color: str, n_frames: int, out_dir: Path, tag: str,
    ref_normal: Optional[np.ndarray] = None,
) -> Optional[dict[str, Any]]:
    # 充分清空相机硬件缓冲（macOS AVFoundation 可能缓存 6~10 帧旧运动画面）
    for _ in range(12):
        cap0.read()
        cap1.read()
    f0s, f1s = [], []
    for _ in range(max(1, n_frames)):
        ok0, f0 = cap0.read()
        ok1, f1 = cap1.read()
        if ok0 and ok1 and f0 is not None and f1 is not None:
            f0s.append(f0)
            f1s.append(f1)
    if not f0s:
        return None
    avg0 = np.clip(np.mean([f.astype(np.float32) for f in f0s], axis=0), 0, 255).astype(np.uint8)
    avg1 = np.clip(np.mean([f.astype(np.float32) for f in f1s], axis=0), 0, 255).astype(np.uint8)
    res = run_on_frames(avg0, avg1, model0, model1, color, out_dir, tag=tag, ref_normal=ref_normal)
    if res is not None:
        return res
    # 若多帧平均因轻微余振失败，自动用最后一帧（最静止）补救一次
    res_last = run_on_frames(f0s[-1], f1s[-1], model0, model1, color, out_dir, tag=tag, ref_normal=ref_normal)
    if res_last is not None:
        return res_last
    # 仍失败时保存现场图，方便立刻定位原因
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"failed_{tag}.png"), cv2.hconcat([f0s[-1], f1s[-1]]))
    except Exception:
        pass
    return None


def _active_tilt_dict(fit_25: dict[str, Any]) -> dict[str, float]:
    """若有桌面基准则优先使用相对桌面倾角 vs_table，否则使用相对世界 Z 轴倾角。"""
    return fit_25["vs_table"] if "vs_table" in fit_25 else fit_25


def _rz_bucket_key(rz_deg: float) -> str:
    """将 rz 归一化到 [-180, 180) 并按 15° 分桶，用于持久化复用雅可比矩阵。"""
    w = _wrap_deg(float(rz_deg))
    b = int(round(w / 15.0) * 15)
    if b == 180:
        b = -180
    return f"rz_{b:+04d}"


def _load_jacobian_cache(cache_path: Path) -> dict[str, Any]:
    if not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_jacobian_cache(cache_path: Path, data: dict[str, Any]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _fast_move_ori(mc, xyz: Sequence[float], ori: Sequence[float], speed: int = 28, settle_s: float = 0.28) -> Optional[list[float]]:
    """快速且安全的腕部小幅调平移动（含物理包络防戳地/防撞相机立柱校核 + 等待停稳）。"""
    from .arm_wrapper import SAFE_FLANGE_Z_MAX, check_joint_path_envelope_safety

    if not (96.0 <= float(xyz[2]) <= SAFE_FLANGE_Z_MAX):
        return None
    a = mc.get_angles()
    if not isinstance(a, (list, tuple)) or len(a) != 6 or a[0] == -1:
        return None
    cur_a = [float(v) for v in a]
    target = [float(xyz[0]), float(xyz[1]), float(xyz[2]),
              _wrap_deg(float(ori[0])), _wrap_deg(float(ori[1])), _wrap_deg(float(ori[2]))]
    ik = mc.solve_inv_kinematics(target, cur_a)
    if not isinstance(ik, (list, tuple)) or len(ik) != 6 or any(float(v) == -1 for v in ik):
        return None
    ik_f = [float(v) for v in ik]
    if max(abs(ik_f[i] - cur_a[i]) for i in range(6)) > 30.0:
        return None
    ok_env, _ = check_joint_path_envelope_safety(
        cur_a, ik_f, min_flange_z=94.0, max_flange_z=SAFE_FLANGE_Z_MAX, min_tip_z=12.0
    )
    if not ok_env:
        return None
    mc.send_angles(ik_f, int(speed), _async=True)
    time.sleep(0.22)
    t_start = time.perf_counter()
    while time.perf_counter() - t_start < 2.2:
        try:
            if mc.is_moving() == 0:
                break
        except Exception:
            break
        time.sleep(0.06)
    time.sleep(float(settle_s))
    c = mc.get_coords()
    if isinstance(c, (list, tuple)) and len(c) == 6 and c[0] != -1:
        return [float(v) for v in c]
    return None


def _save_leveled_ori_cache(out_p: Path, rz_deg: float, leveled_ori: Sequence[float], normal: Sequence[float]) -> None:
    cache_p = out_p / "leveled_ori_cache.json"
    data = _load_jacobian_cache(cache_p)
    key = _rz_bucket_key(rz_deg)
    data[key] = {
        "leveled_ori": [round(float(v), 3) for v in leveled_ori],
        "normal": [round(float(v), 5) for v in normal],
        "rz": round(float(rz_deg), 1),
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _save_jacobian_cache(cache_p, data)


def _load_leveled_ori_cache(out_p: Path, rz_deg: float) -> Optional[dict[str, Any]]:
    cache_p = out_p / "leveled_ori_cache.json"
    data = _load_jacobian_cache(cache_p)
    entry = data.get(_rz_bucket_key(rz_deg))
    if isinstance(entry, dict) and isinstance(entry.get("leveled_ori"), list) and len(entry["leveled_ori"]) == 3:
        return entry
    return None


HIGH_Z_REF_FILENAME = "high_z_tilt_ref.json"


def load_high_z_tilt_ref(out_dir: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """读取已标定的 z=166mm 高空视觉调平零点基准（消除 dual_cam0/1 在 166mm 处的固定外推假倾角）。"""
    out_p = Path(out_dir) if out_dir is not None else (REPO_ROOT / "integration" / "outputs" / "led_tilt")
    p = out_p / HIGH_Z_REF_FILENAME
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        rn = data.get("ref_normal_166")
        if isinstance(rn, list) and len(rn) == 3:
            v = np.asarray(rn, dtype=np.float64)
            if float(np.linalg.norm(v)) > 0.5:
                data["ref_normal_166"] = (v / float(np.linalg.norm(v))).tolist()
                return data
    except Exception:
        pass
    return None


def _transit_arm_pose(mc, xyz: Sequence[float], ori: Sequence[float], speed: int = 18) -> Optional[list[float]]:
    """常规大跨度安全转移（如从 binD 停放位飞往桌面中央），严守关节限位与防戳地/防撞相机立柱包络。"""
    from .arm_wrapper import SAFE_FLANGE_Z_MAX, check_joint_path_envelope_safety

    if not (96.0 <= float(xyz[2]) <= SAFE_FLANGE_Z_MAX):
        return None
    a = mc.get_angles()
    if not isinstance(a, (list, tuple)) or len(a) != 6 or a[0] == -1:
        return None
    cur_a = [float(v) for v in a]
    target = [float(xyz[0]), float(xyz[1]), float(xyz[2]),
              _wrap_deg(float(ori[0])), _wrap_deg(float(ori[1])), _wrap_deg(float(ori[2]))]
    ik = mc.solve_inv_kinematics(target, cur_a)
    if not isinstance(ik, (list, tuple)) or len(ik) != 6 or any(float(v) == -1 for v in ik):
        return None
    ik_f = [float(v) for v in ik]
    lims = [(-166.0, 166.0), (-139.0, 139.0), (-149.5, 149.5), (-149.5, 149.5), (-154.0, 159.0), (-175.0, 175.0)]
    if any(not (lo <= ik_f[i] <= hi) for i, (lo, hi) in enumerate(lims)):
        return None
    # 防 J6 跨 ±180° 反向甩管
    if abs(ik_f[5] - cur_a[5]) > 140.0:
        alt = ik_f[5] - 360.0 if ik_f[5] > cur_a[5] else ik_f[5] + 360.0
        ik_f[5] = max(-170.0, min(170.0, alt))
    ok_env, _ = check_joint_path_envelope_safety(
        cur_a, ik_f, min_flange_z=94.0, max_flange_z=SAFE_FLANGE_Z_MAX, min_tip_z=12.0
    )
    if not ok_env:
        return None
    mc.send_angles(ik_f, int(speed), _async=True)
    time.sleep(0.45)
    t_start = time.perf_counter()
    while time.perf_counter() - t_start < 6.0:
        try:
            if mc.is_moving() == 0:
                break
        except Exception:
            break
        time.sleep(0.1)
    time.sleep(0.4)
    c = mc.get_coords()
    if isinstance(c, (list, tuple)) and len(c) == 6 and c[0] != -1:
        return [float(v) for v in c]
    return None


def calibrate_high_z_tilt_ref(
    mc,
    grab_pair_fn,
    model0: CameraModel,
    model1: CameraModel,
    *,
    center_xy: Sequence[float] = (182.0, -10.0),
    z_low: float = 143.0,
    z_high: float = 166.0,
    ref_ori: Optional[Sequence[float]] = None,
    color: str = "green",
    led_rgb: Tuple[int, int, int] = (0, 140, 0),
    out_dir: Optional[Path] = None,
    move_fn=None,
    log_cb=None,
) -> dict[str, Any]:
    """10 秒一键标定 z=166mm 高空调平零点：
    1) 在桌面中央 z=143mm（标定甜区）视觉闭环把吸嘴调至绝对笔直 (<=1.0°)；
    2) 锁死笔直姿态纯垂直抬升 23mm 到 z=166mm，采集 10 帧 25 点 LED 记录此时相机看到的高空参考法向量；
    3) 保存后，抓取单块和两层叠块均可直接在 z=166mm 安全高空先彻底摆正、再一口气轻触下压！
    """
    out_p = Path(out_dir) if out_dir is not None else (REPO_ROOT / "integration" / "outputs" / "led_tilt")
    out_p.mkdir(parents=True, exist_ok=True)

    def emit(msg: str) -> None:
        if callable(log_cb):
            try:
                log_cb(msg)
            except Exception:
                pass

    def _go(xyz: Sequence[float], ori: Sequence[float], spd: int = 18) -> Optional[list[float]]:
        if callable(move_fn):
            return move_fn(mc, xyz, ori, spd)
        return _transit_arm_pose(mc, xyz, ori, speed=spd)

    cx, cy = float(center_xy[0]), float(center_xy[1])
    cur = mc.get_coords()
    if ref_ori is not None and len(ref_ori) >= 3:
        rz_use = float(ref_ori[2])
    elif isinstance(cur, (list, tuple)) and len(cur) == 6 and cur[0] != -1:
        rz_use = float(cur[5])
    else:
        rz_use = 136.0
    init_ori = [179.0, 0.0, rz_use]

    emit(f"[标定z=166零点] 1/3 移至中央甜区 ({cx:.0f},{cy:.0f}, z={z_low:.0f}mm) ...")
    # 先抬安全高度再水平移动，避免碰桌边/箱子或撞相机天花板
    if isinstance(cur, (list, tuple)) and len(cur) == 6 and cur[0] != -1 and float(cur[2]) < 195.0:
        _go([float(cur[0]), float(cur[1]), 202.0], [float(cur[3]), float(cur[4]), float(cur[5])], 18)
    m_hi = _go([cx, cy, 202.0], init_ori, 18)
    if m_hi is None:
        raise RuntimeError(f"无法移到中央高空 ({cx:.0f},{cy:.0f},202)")
    init_ori[2] = float(m_hi[5])
    m_lo = _go([cx, cy, z_low], init_ori, 15)
    if m_lo is None:
        raise RuntimeError(f"无法降到 z={z_low:.0f}mm 甜区")
    # 同步实际到达的 rz，防止防 J6 甩管钳位后与原 rz 相差 >30° 导致调平与抬升被 _move_arm_ori 拦截！
    init_ori[2] = float(m_lo[5])

    emit(f"[标定z=166零点] 2/3 在 z={z_low:.0f}mm 执行高精度视觉调平（目标 <= 1.0°）...")
    lvl = fast_visual_level_arm(
        mc, grab_pair_fn, model0, model1, [cx, cy, z_low], init_ori,
        color=color, led_rgb=led_rgb, target_deg=1.0,
        n_frames=8, flush_frames=12, max_iters=5, max_total_shift_deg=8.0,
        out_dir=out_p, allow_edge_rescue=False, log_cb=emit,
    )
    if not lvl.get("ok") or lvl.get("final_tilt_deg") is None or float(lvl["final_tilt_deg"]) > 1.8:
        raise RuntimeError(f"z={z_low:.0f}mm 视觉调平未达标：{lvl.get('message')}")
    straight_ori = [float(v) for v in lvl["leveled_ori"]]

    emit(f"[标定z=166零点] 3/3 锁死笔直姿态 {straight_ori[:2]} 纯垂直抬升至 z={z_high:.0f}mm 采样 10 帧...")
    z_mid = 0.5 * (float(z_low) + float(z_high))
    if _move_arm_ori(mc, [cx, cy, z_mid], straight_ori, speed=15) is None:
        raise RuntimeError(f"锁姿态抬升到 z={z_mid:.0f}mm 失败")
    if _move_arm_ori(mc, [cx, cy, z_high], straight_ori, speed=15) is None:
        raise RuntimeError(f"锁姿态抬升到 z={z_high:.0f}mm 失败")
    time.sleep(0.5)
    for _ in range(12):
        grab_pair_fn()
    f0s, f1s = [], []
    for _ in range(10):
        p = grab_pair_fn()
        if p is not None and p[0] is not None and p[1] is not None:
            f0s.append(p[0])
            f1s.append(p[1])
    if not f0s:
        raise RuntimeError("z=166mm 未采集到双目图像")
    avg0 = np.clip(np.mean([x.astype(np.float32) for x in f0s], axis=0), 0, 255).astype(np.uint8)
    avg1 = np.clip(np.mean([x.astype(np.float32) for x in f1s], axis=0), 0, 255).astype(np.uint8)
    m_hi = run_on_frames(avg0, avg1, model0, model1, color, out_p, tag=f"high_z_ref_{time.strftime('%H%M%S')}")
    if m_hi is None or m_hi.get("swap_suspected"):
        raise RuntimeError("z=166mm 未检测到完整 25 颗 LED")

    f25 = m_hi["fit_25dots"]
    payload = {
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "center_xy": [cx, cy],
        "z_low_mm": float(z_low),
        "z_high_mm": float(z_high),
        "straight_ori_at_low": [round(v, 3) for v in straight_ori],
        "low_final_tilt_deg": round(float(lvl["final_tilt_deg"]), 3),
        "ref_normal_166": [round(float(v), 5) for v in f25["normal"]],
        "apparent_bias_total_deg": round(float(f25["tilt_total_deg"]), 2),
        "apparent_bias_x_deg": round(float(f25["tilt_x_deg"]), 2),
        "apparent_bias_y_deg": round(float(f25["tilt_y_deg"]), 2),
        "side_166_mm": round(float(m_hi["grid_side_mm"]), 2),
        "ray_gap_166_mm": round(float(m_hi["mean_ray_gap_mm"]), 3),
        "vis_path": m_hi.get("vis_path"),
    }
    save_path = out_p / HIGH_Z_REF_FILENAME
    save_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    emit(
        f"[标定z=166零点成功！] 实测 z={z_high:.0f}mm 处双目固有假倾角={payload['apparent_bias_total_deg']}° "
        f"(X={payload['apparent_bias_x_deg']:+.2f}°, Y={payload['apparent_bias_y_deg']:+.2f}°, "
        f"side={payload['side_166_mm']}mm, gap={payload['ray_gap_166_mm']}mm) -> 已写入 {save_path.name}！"
    )
    return payload


def _ori_off_vertical_deg(ori: Sequence[float]) -> float:
    """计算末端欧拉姿态 (rx, ry, rz) 相对严格竖直 (180°, 0°) 的总偏离角（度）。"""
    drx = _wrap_deg(float(ori[0]) - 180.0)
    dry = _wrap_deg(float(ori[1]))
    return math.hypot(drx, dry)


def fast_visual_level_arm(
    mc,
    grab_pair_fn,
    model0: CameraModel,
    model1: CameraModel,
    base_xyz: Sequence[float],
    base_ori: Sequence[float],
    *,
    color: str = "green",
    led_rgb: Tuple[int, int, int] = (0, 140, 0),
    target_deg: float = 1.0,
    n_frames: int = 8,
    flush_frames: int = 12,
    max_iters: int = 5,
    damping: float = 0.7,
    max_step_deg: float = 5.0,
    max_total_shift_deg: float = 15.0,
    out_dir: Optional[Path] = None,
    allow_edge_rescue: bool = True,
    log_cb=None,
) -> dict[str, Any]:
    """稳定版视觉闭环调平（含 1280x720 宽视野兼容 + 边缘自动内移/缓存兜底，确保黄板边缘也能竖直）。"""
    t_start = time.perf_counter()
    out_p = Path(out_dir) if out_dir is not None else (REPO_ROOT / "integration" / "outputs" / "led_tilt")
    out_p.mkdir(parents=True, exist_ok=True)

    def emit(msg: str) -> None:
        if callable(log_cb):
            try:
                log_cb(msg)
            except Exception:
                pass

    orig_ori = [float(v) for v in base_ori]
    work_xyz = [float(base_xyz[0]), float(base_xyz[1]), float(base_xyz[2])]
    rescued_from_edge = False
    stamp = time.strftime("%H%M%S")

    # 优先接入免手拖 3D 双目 DLT (P0, P1)：任意镜头机位、高空 z=168mm 均零假倾角，直接相对物理桌面法向量调平！
    from .auto_stereo import AutoStereoDLT

    auto_dlt = AutoStereoDLT.load_default()
    active_ref_normal: Optional[np.ndarray] = None
    gap_limit = 0.90
    side_lo, side_hi = 15.2, 16.5
    using_high_z_ref = False
    if auto_dlt is not None:
        active_ref_normal = np.asarray(auto_dlt.table_normal, dtype=np.float64)
        gap_limit = 2.6
        side_lo, side_hi = 13.0, 18.5
        using_high_z_ref = True
        emit(
            f"[DLT 25点LED视觉准直] z={work_xyz[2]:.0f}mm 直接使用最新 3D 双目 DLT 矩阵 + 真实桌面法向量闭环调平..."
        )
    elif float(work_xyz[2]) > 152.0:
        hz_ref = load_high_z_tilt_ref(out_p)
        z_ref_hi = float(hz_ref.get("z_high_mm", 166.0)) if hz_ref is not None else 166.0
        if hz_ref is not None and abs(float(work_xyz[2]) - z_ref_hi) <= 8.0:
            active_ref_normal = np.asarray(hz_ref["ref_normal_166"], dtype=np.float64)
            s_ref = float(hz_ref.get("side_166_mm", 16.4))
            g_ref = float(hz_ref.get("ray_gap_166_mm", 1.1))
            side_lo, side_hi = s_ref - 1.1, s_ref + 1.1
            gap_limit = max(1.85, g_ref + 0.65)
            using_high_z_ref = True
            emit(
                f"[高空零点调平] z={work_xyz[2]:.0f}mm 已加载高空基准（已扣假倾角 {hz_ref.get('apparent_bias_total_deg', '?')}°），"
                "先在叠块上方精确摆正再下压！"
            )
        else:
            reason = f"当前高度 z={work_xyz[2]:.0f}mm 偏离标定高空基准 z={z_ref_hi:.0f}±8mm（保持原竖直姿态继续）"
            emit(f"[视觉调平跳过] {reason}")
            return {
                "ok": False, "leveled_ori": orig_ori, "init_tilt_deg": None, "final_tilt_deg": None,
                "iters": 0, "used_cached_j": False, "elapsed_s": round(time.perf_counter() - t_start, 2),
                "vis_path": None, "message": reason,
            }

    def _measure(tag: str) -> Optional[dict[str, Any]]:
        for _ in range(max(1, int(flush_frames))):
            grab_pair_fn()
        f0s, f1s = [], []
        for _ in range(max(1, int(n_frames))):
            p = grab_pair_fn()
            if p is not None and p[0] is not None and p[1] is not None:
                f0s.append(p[0])
                f1s.append(p[1])
        if not f0s:
            return None
        avg0 = np.clip(np.mean([x.astype(np.float32) for x in f0s], axis=0), 0, 255).astype(np.uint8)
        avg1 = np.clip(np.mean([x.astype(np.float32) for x in f1s], axis=0), 0, 255).astype(np.uint8)
        res = run_on_frames(avg0, avg1, model0, model1, color, out_p, tag=tag, ref_normal=active_ref_normal, auto_stereo=auto_dlt)
        if res is not None:
            return res
        return run_on_frames(f0s[-1], f1s[-1], model0, model1, color, out_p, tag=tag, ref_normal=active_ref_normal, auto_stereo=auto_dlt)

    try:
        mc.set_color(*led_rgb)
        time.sleep(0.25)
    except Exception:
        pass

    m0 = _measure(f"lvl_{stamp}_init")
    if m0 is not None and not m0.get("swap_suspected"):
        g0 = float(m0.get("mean_ray_gap_mm", 9.9))
        s0 = float(m0.get("grid_side_mm", 0.0))
        if g0 > gap_limit or not (side_lo <= s0 <= side_hi):
            emit(
                f"[视觉调平跳过] 当前位置处于双目外推畸变区（gap={g0:.2f}mm, 5x5边长={s0:.1f}mm，正常应 {side_lo:.1f}~{side_hi:.1f}mm），"
                "拒绝用失真倾角掰歪机械臂，保持原竖直姿态继续"
            )
            m0 = None

    if m0 is None or m0.get("swap_suspected"):
        if isinstance(m0, dict) and m0.get("swap_suspected"):
            reason = str(m0.get("swap_hint"))
            emit(f"[视觉调平跳过] {reason}")
            return {
                "ok": False, "leveled_ori": orig_ori, "init_tilt_deg": None, "final_tilt_deg": None,
                "iters": 0, "used_cached_j": False, "elapsed_s": round(time.perf_counter() - t_start, 2),
                "vis_path": m0.get("vis_path"), "message": reason,
            }

        # 边缘自动救援（仅当调用方显式允许低空内移时启用）
        if allow_edge_rescue:
            cx, cy = 182.0, -12.0
            vx, vy = cx - work_xyz[0], cy - work_xyz[1]
            dist = math.hypot(vx, vy)
            if dist > 8.0:
                step_in = min(dist, max(35.0, dist * 0.55))
                inward_xyz = [work_xyz[0] + vx * (step_in / dist), work_xyz[1] + vy * (step_in / dist), work_xyz[2]]
                emit(
                    f"[边缘调平救援] 边缘位置未双目检全 25 颗 LED，在 z={work_xyz[2]:.0f}mm 临时内移 {step_in:.0f}mm 至视野中心 "
                    f"({inward_xyz[0]:.1f},{inward_xyz[1]:.1f}) 完成双目调平后带回原位..."
                )
                if _move_arm_ori(mc, inward_xyz, orig_ori, speed=20) is not None:
                    m_in = _measure(f"lvl_{stamp}_edge_in")
                    if (
                        m_in is not None
                        and not m_in.get("swap_suspected")
                        and float(m_in.get("mean_ray_gap_mm", 9.9)) <= gap_limit
                        and (side_lo <= float(m_in.get("grid_side_mm", 0.0)) <= side_hi)
                    ):
                        m0 = m_in
                        work_xyz = inward_xyz
                        rescued_from_edge = True
                    else:
                        _move_arm_ori(mc, base_xyz, orig_ori, speed=20)

        # 若当前位置未检全 25 颗 LED，直接保持原竖直姿态继续（严禁套用其他坐标处缓存的歪姿态导致 J3 撞限位！）
        if m0 is None:
            reason = "悬停位置未清晰检全 25 颗 LED，安全保持原竖直姿态继续"
            emit(f"[视觉调平跳过] {reason}")
            return {
                "ok": False, "leveled_ori": orig_ori, "init_tilt_deg": None, "final_tilt_deg": None,
                "iters": 0, "used_cached_j": False, "elapsed_s": round(time.perf_counter() - t_start, 2),
                "vis_path": None, "message": reason,
            }

    t0 = _active_tilt_dict(m0["fit_25dots"])
    init_tilt = float(t0["tilt_total_deg"])
    init_normal = list(m0["fit_25dots"]["normal"])
    init_led_xyz = list(m0["fit_25dots"]["center_xyz_mm"])
    emit(f"[视觉调平] 初始倾角={init_tilt:.2f}° (X={t0['tilt_x_deg']:+.2f}°, Y={t0['tilt_y_deg']:+.2f}°), gap={m0['mean_ray_gap_mm']}mm")
    if init_tilt <= float(target_deg):
        _save_leveled_ori_cache(out_p, orig_ori[2], orig_ori, init_normal)
        if rescued_from_edge:
            _move_arm_ori(mc, base_xyz, orig_ori, speed=20)
        el = round(time.perf_counter() - t_start, 2)
        emit(f"[视觉调平] 已经足够竖直 (<= {target_deg}°)，无需调整（{el}s）")
        return {
            "ok": True, "leveled_ori": orig_ori, "init_tilt_deg": init_tilt, "final_tilt_deg": init_tilt,
            "init_normal": init_normal, "final_normal": init_normal,
            "final_led_xyz": None if rescued_from_edge else init_led_xyz,
            "iters": 0, "used_cached_j": False, "elapsed_s": el,
            "vis_path": m0.get("vis_path"), "message": f"已竖直({init_tilt:.2f}°)",
        }

    # 安全复用经停稳实测验证过的同 rz 雅可比（跳过每次“晃两下”；若首步未变直自动回退并重测！）
    cache_path = out_p / "jacobian_verified_cache.json"
    bucket = _rz_bucket_key(orig_ori[2])
    j_cache = _load_jacobian_cache(cache_path)
    jac: Optional[np.ndarray] = None
    used_cached_j = False
    if bucket in j_cache and isinstance(j_cache[bucket].get("J"), list):
        try:
            jt = np.asarray(j_cache[bucket]["J"], dtype=np.float64)
            det_t = abs(float(np.linalg.det(jt)))
            if jt.shape == (2, 2) and 0.12 <= det_t <= 5.0:
                jac = jt
                used_cached_j = True
                emit(f"[视觉调平] 复用已验证的 {bucket} 雅可比（跳过试探晃动）J={np.round(jac, 3).tolist()}")
        except Exception:
            jac = None

    def _probe_verified_j(ori_ref: Sequence[float], t_ref: dict[str, float], s_tag: str) -> Optional[np.ndarray]:
        probe = 2.0
        emit(f"[视觉调平] 在线辨识 {bucket} 雅可比（仅首次）：轻试 rx/ry +{probe}° ...")
        if _move_arm_ori(mc, work_xyz, [ori_ref[0] + probe, ori_ref[1], ori_ref[2]], speed=20) is None:
            return None
        m_rx = _measure(f"lvl_{s_tag}_prx")
        if m_rx is None:
            _move_arm_ori(mc, work_xyz, ori_ref, speed=20)
            return None
        t_rx = _active_tilt_dict(m_rx["fit_25dots"])
        j1 = np.array([(t_rx["tilt_x_deg"] - t_ref["tilt_x_deg"]) / probe,
                       (t_rx["tilt_y_deg"] - t_ref["tilt_y_deg"]) / probe], dtype=np.float64)

        if _move_arm_ori(mc, work_xyz, [ori_ref[0], ori_ref[1] + probe, ori_ref[2]], speed=20) is None:
            _move_arm_ori(mc, work_xyz, ori_ref, speed=20)
            return None
        m_ry = _measure(f"lvl_{s_tag}_pry")
        if m_ry is None:
            _move_arm_ori(mc, work_xyz, ori_ref, speed=20)
            return None
        t_ry = _active_tilt_dict(m_ry["fit_25dots"])
        j2 = np.array([(t_ry["tilt_x_deg"] - t_ref["tilt_x_deg"]) / probe,
                       (t_ry["tilt_y_deg"] - t_ref["tilt_y_deg"]) / probe], dtype=np.float64)
        _move_arm_ori(mc, work_xyz, ori_ref, speed=20)
        j_mat = np.column_stack([j1, j2])
        emit(f"[视觉调平] 雅可比 J={np.round(j_mat, 3).tolist()}")
        return j_mat

    if jac is None:
        jac = _probe_verified_j(orig_ori, t0, stamp)
        if jac is None:
            if rescued_from_edge:
                _move_arm_ori(mc, base_xyz, orig_ori, speed=20)
            emit("[视觉调平跳过] 雅可比辨识未完成，安全保留原姿态")
            return {
                "ok": False, "leveled_ori": orig_ori, "init_tilt_deg": init_tilt, "final_tilt_deg": init_tilt,
                "iters": 0, "used_cached_j": False, "elapsed_s": round(time.perf_counter() - t_start, 2),
                "vis_path": m0.get("vis_path"), "message": "雅可比辨识跳过",
            }

    best_ori = list(orig_ori)
    best_tilt = init_tilt
    best_normal = list(init_normal)
    best_led_xyz = list(init_led_xyz)
    cur_ori = list(orig_ori)
    cur_t = t0
    last_vis = m0.get("vis_path")
    iters_done = 0
    reprobed = False

    for step in range(1, max_iters + 1):
        sol = solve_damped_level_step((cur_t["tilt_x_deg"], cur_t["tilt_y_deg"]), jac, damping=damping, max_step_deg=max_step_deg)
        if sol is None:
            emit("[视觉调平] 雅可比奇异，保持当前最优姿态")
            break
        drx, dry = sol
        cand_ori = [_wrap_deg(cur_ori[0] + drx), _wrap_deg(cur_ori[1] + dry), cur_ori[2]]
        off_vert = _ori_off_vertical_deg(cand_ori)
        if off_vert > 6.0:
            emit(f"[防掰歪拦截] 候选姿态 {cand_ori[:2]} 偏离竖直 {off_vert:.1f}° > 6.0°（疑为视觉外推畸变），拒绝继续掰歪！")
            break
        total_shift = max(abs(_wrap_deg(cand_ori[0] - orig_ori[0])), abs(_wrap_deg(cand_ori[1] - orig_ori[1])))
        if total_shift > max_total_shift_deg:
            emit(f"[视觉调平] 累计修正 {total_shift:.1f}° 达上限 {max_total_shift_deg}°，保持当前最优 {best_tilt:.2f}°")
            break
        if _move_arm_ori(mc, work_xyz, cand_ori, speed=20) is None:
            emit("[视觉调平] 目标姿态 IK 超限，保持当前最优")
            break
        m_now = _measure(f"lvl_{stamp}_i{step}")
        if m_now is None:
            _move_arm_ori(mc, work_xyz, best_ori, speed=20)
            break
        iters_done += 1
        last_vis = m_now.get("vis_path")
        t_now = _active_tilt_dict(m_now["fit_25dots"])
        new_tilt = float(t_now["tilt_total_deg"])
        emit(f"  [调平步{step}] drx={drx:+.2f}°, dry={dry:+.2f}° -> {new_tilt:.2f}° (X={t_now['tilt_x_deg']:+.2f}°, Y={t_now['tilt_y_deg']:+.2f}°)")
        if new_tilt < best_tilt:
            best_tilt, best_ori, cur_ori, cur_t = new_tilt, list(cand_ori), list(cand_ori), t_now
            best_normal = list(m_now["fit_25dots"]["normal"])
            best_led_xyz = list(m_now["fit_25dots"]["center_xyz_mm"])
            # 只有实测确实让倾角单调下降且行列式健康时才持久化缓存，杜绝坏缓存！
            det_ok = 0.12 <= abs(float(np.linalg.det(jac))) <= 5.0
            if (not used_cached_j) and det_ok:
                j_cache[bucket] = {"J": np.round(jac, 4).tolist(), "rz": round(orig_ori[2], 1), "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
                _save_jacobian_cache(cache_path, j_cache)
            if best_tilt <= float(target_deg):
                break
        else:
            _move_arm_ori(mc, work_xyz, best_ori, speed=20)
            if used_cached_j and not reprobed:
                reprobed = True
                used_cached_j = False
                emit("[视觉调平] 缓存雅可比不匹配当前姿态，自动回退并重新辨识一次...")
                j_new = _probe_verified_j(best_ori, cur_t, f"{stamp}_re")
                if j_new is not None:
                    jac = j_new
                    continue
            emit(f"[视觉调平] 本步未变直，已回退到最优 {best_tilt:.2f}°")
            break

    if best_tilt <= 1.8 and _ori_off_vertical_deg(best_ori) <= 5.5:
        _save_leveled_ori_cache(out_p, orig_ori[2], best_ori, best_normal)

    if rescued_from_edge:
        emit(f"[边缘调平救援] 已调平至 {best_tilt:.2f}°，携竖直姿态回到目标上方 ({base_xyz[0]:.1f},{base_xyz[1]:.1f})...")
        _move_arm_ori(mc, base_xyz, best_ori, speed=18)

    el = round(time.perf_counter() - t_start, 2)
    tag_edge = "[边缘内移救援] " if rescued_from_edge else ""
    emit(f"[视觉调平完成] {tag_edge}{init_tilt:.2f}° -> {best_tilt:.2f}°（{iters_done}步, 耗时 {el}s）")
    return {
        "ok": True,
        "leveled_ori": best_ori,
        "init_tilt_deg": init_tilt,
        "final_tilt_deg": best_tilt,
        "init_normal": init_normal,
        "final_normal": best_normal,
        "final_led_xyz": None if rescued_from_edge else best_led_xyz,
        "iters": iters_done,
        "used_cached_j": False,
        "elapsed_s": el,
        "vis_path": last_vis,
        "message": f"{'边缘救援' if rescued_from_edge else ''}{init_tilt:.2f}°->{best_tilt:.2f}°({el}s)",
    }


def run_auto_level(
    args: argparse.Namespace,
    model0: CameraModel,
    model1: CameraModel,
    c0_idx: int,
    c1_idx: int,
    out_dir: Path,
    ref_normal: np.ndarray,
    table_meta: Optional[dict[str, Any]],
) -> int:
    """用双目 25 点 LED 反馈在线辨识雅可比并闭环调平机械臂腕部姿态（对齐真实桌面法向量）。"""
    sys.path.insert(0, str(REPO_ROOT / "control"))
    from pymycobot.mycobot280 import MyCobot280
    from serial_port import find_arm_port

    port = args.port or find_arm_port()
    if not port:
        print("[X] 未找到机械臂串口，请用 --port 指定")
        return 2

    w = args.width or int(model0.image_width)
    h = args.height or int(model0.image_height)
    cap0 = _open_cam(c0_idx, w, h, use_mjpg=args.mjpg)
    cap1 = _open_cam(c1_idx, w, h, use_mjpg=args.mjpg) if cap0 is not None else None
    if cap0 is None or cap1 is None:
        print(f"[X] 打不开双目相机 cam0={c0_idx}, cam1={c1_idx} @ {w}x{h}")
        if cap0 is not None:
            cap0.release()
        return 2

    ref_name = "真实桌面法向量 n_table" if table_meta is not None else "世界竖直轴 (0,0,1)（尚未运行 --calibrate-table）"
    print(f"[基准] 调平目标基准 = {ref_name}  ref={[round(float(v), 4) for v in ref_normal]}")

    mc = MyCobot280(port, 115200, timeout=0.5)
    time.sleep(0.5)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    try:
        if args.set_led is not None:
            mc.set_color(int(args.set_led[0]), int(args.set_led[1]), int(args.set_led[2]))
            time.sleep(0.3)

        cur = mc.get_coords()
        init_angles = mc.get_angles()
        if not isinstance(cur, (list, tuple)) or len(cur) != 6 or cur[0] == -1:
            print("[X] 读不到机械臂当前位姿")
            return 2
        cur = [float(v) for v in cur]
        base_xyz = cur[:3]
        base_ori = cur[3:6]
        jinfo_init = _joint_summary(init_angles)
        print(f"[初始] 位姿: xyz={[round(v, 1) for v in base_xyz]}  ori={[round(v, 2) for v in base_ori]}")
        if jinfo_init:
            print(f"[初始关节] J1~J6={jinfo_init['angles_deg']}  J4/J5距限位余量={jinfo_init['j4_j5_margins_deg']}°")

        m0 = _measure_avg_tilt(cap0, cap1, model0, model1, args.color, args.frames, out_dir, f"level_{stamp}_init", ref_normal)
        if m0 is None:
            print("[X] 初始画面未能提取 25 颗 LED，请确认机械臂在双目共同视野内且颜色设置正确")
            return 2
        t0 = _active_tilt_dict(m0["fit_25dots"])
        print(
            f"[初始视觉] 相对基准倾角 total={t0['tilt_total_deg']:.2f}°  "
            f"(X={t0['tilt_x_deg']:+.2f}°, Y={t0['tilt_y_deg']:+.2f}°)  "
            f"rmse={m0['fit_25dots']['plane_rmse_mm']:.3f}mm"
        )
        if m0.get("swap_suspected") or t0["tilt_total_deg"] > 45.0:
            msg = m0.get("swap_hint") or f"初始倾角异常 ({t0['tilt_total_deg']:.2f}° > 45°)"
            print(f"[安全拦截] {msg}")
            print("           已中止自动调平，请先核对/交换 --cam0 与 --cam1 编号！")
            return 2

        if t0["tilt_total_deg"] <= args.target_deg:
            print(f"[OK] 初始倾角已经 <= {args.target_deg}°，无需调整！")
            _append_sample_log(out_dir, {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "mode": "auto_level_already_ok",
                "note": args.note,
                "hose_exit_deg": args.hose_exit_deg,
                "init_coords": cur,
                "init_joints": jinfo_init,
                "init_tilt": t0,
                "final_ori": base_ori,
                "final_tilt_deg": t0["tilt_total_deg"],
                "used_table_plane": table_meta is not None,
            })
            return 0

        print("\n安全提示：即将保持当前位置不动，先轻摆 rx/ry 各 2.5° 自动辨识方向，再最多迭代 5 轮调平。")
        print("         单步限幅 5°，总调整限幅 15°，若变歪会自动回退。")
        if not args.yes:
            try:
                ans = input("确认机械臂周围安全后按回车开始（输入 n 取消）: ")
            except EOFError:
                ans = "n"
            if ans.strip().lower() == "n":
                print("已取消。")
                return 0

        # 第 1 步：在线微扰辨识 2x2 雅可比矩阵（自动适配任意 rz 和欧拉角正负号）
        probe_deg = 2.5
        print(f"\n[辨识 1/2] 轻试 rx +{probe_deg}° ...")
        if _move_arm_ori(mc, base_xyz, [base_ori[0] + probe_deg, base_ori[1], base_ori[2]]) is None:
            print("[X] rx 微扰 IK 无解，中止")
            return 2
        m_rx = _measure_avg_tilt(cap0, cap1, model0, model1, args.color, args.frames, out_dir, f"level_{stamp}_prx", ref_normal)
        if m_rx is None:
            _move_arm_ori(mc, base_xyz, base_ori)
            return 2
        t_rx = _active_tilt_dict(m_rx["fit_25dots"])
        j1 = np.array([(t_rx["tilt_x_deg"] - t0["tilt_x_deg"]) / probe_deg,
                       (t_rx["tilt_y_deg"] - t0["tilt_y_deg"]) / probe_deg])

        print(f"[辨识 2/2] 轻试 ry +{probe_deg}° ...")
        if _move_arm_ori(mc, base_xyz, [base_ori[0], base_ori[1] + probe_deg, base_ori[2]]) is None:
            _move_arm_ori(mc, base_xyz, base_ori)
            print("[X] ry 微扰 IK 无解，已恢复")
            return 2
        m_ry = _measure_avg_tilt(cap0, cap1, model0, model1, args.color, args.frames, out_dir, f"level_{stamp}_pry", ref_normal)
        if m_ry is None:
            _move_arm_ori(mc, base_xyz, base_ori)
            return 2
        t_ry = _active_tilt_dict(m_ry["fit_25dots"])
        j2 = np.array([(t_ry["tilt_x_deg"] - t0["tilt_x_deg"]) / probe_deg,
                       (t_ry["tilt_y_deg"] - t0["tilt_y_deg"]) / probe_deg])

        jac = np.column_stack([j1, j2])
        print(f"[雅可比] d(tilt_x,tilt_y)/d(rx,ry) =\n{np.round(jac, 3)}")

        # 回到初始姿态开始正式闭环迭代
        _move_arm_ori(mc, base_xyz, base_ori)
        best_ori = list(base_ori)
        best_tilt = float(t0["tilt_total_deg"])
        cur_ori = list(base_ori)
        cur_t = t0

        # 第 2 步：阻尼闭环迭代调平
        for step in range(1, args.max_iters + 1):
            sol = solve_damped_level_step(
                (cur_t["tilt_x_deg"], cur_t["tilt_y_deg"]),
                jac,
                damping=0.7,
                max_step_deg=5.0,
            )
            if sol is None:
                print("[!] 雅可比矩阵奇异，停止调平以保安全")
                break
            drx, dry = sol
            cand_ori = [_wrap_deg(cur_ori[0] + drx), _wrap_deg(cur_ori[1] + dry), cur_ori[2]]
            total_shift = max(abs(_wrap_deg(cand_ori[0] - base_ori[0])), abs(_wrap_deg(cand_ori[1] - base_ori[1])))
            if total_shift > 15.0:
                print(f"[!] 累计姿态调整超过安全上限 15°（{total_shift:.1f}°），停止")
                break

            print(f"\n[迭代 {step}/{args.max_iters}] 修正 drx={drx:+.2f}°, dry={dry:+.2f}° -> ori={[round(v, 2) for v in cand_ori]}")
            if _move_arm_ori(mc, base_xyz, cand_ori) is None:
                print("[!] 该姿态 IK 无解，保持上一最优姿态")
                break
            m_now = _measure_avg_tilt(cap0, cap1, model0, model1, args.color, args.frames, out_dir, f"level_{stamp}_iter{step}", ref_normal)
            if m_now is None:
                print("[!] 本轮未检测到 25 颗 LED，回退到最优姿态")
                _move_arm_ori(mc, base_xyz, best_ori)
                break

            t_now = _active_tilt_dict(m_now["fit_25dots"])
            j_now = _joint_summary(mc.get_angles())
            print(
                f"  实测相对倾角: total={t_now['tilt_total_deg']:.2f}°  "
                f"(X={t_now['tilt_x_deg']:+.2f}°, Y={t_now['tilt_y_deg']:+.2f}°)  "
                f"rmse={m_now['fit_25dots']['plane_rmse_mm']:.3f}mm"
            )
            if j_now:
                print(f"  当前 J4/J5/J6={j_now['j4_j5_j6']}  J4/J5余量={j_now['j4_j5_margins_deg']}°")
            if t_now["tilt_total_deg"] < best_tilt:
                best_tilt = float(t_now["tilt_total_deg"])
                best_ori = list(cand_ori)
                cur_ori = list(cand_ori)
                cur_t = t_now
            else:
                print(f"[!] 本步未改善（{t_now['tilt_total_deg']:.2f}° >= {best_tilt:.2f}°），自动回退到最优姿态并停止")
                _move_arm_ori(mc, base_xyz, best_ori)
                break

            if best_tilt <= args.target_deg:
                print(f"\n[OK] 视觉自动调平成功！残余倾角 {best_tilt:.2f}° <= {args.target_deg}°")
                break

        final_coords = mc.get_coords()
        final_joints = _joint_summary(mc.get_angles())
        log_file = _append_sample_log(out_dir, {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": "auto_level",
            "note": args.note,
            "hose_exit_deg": args.hose_exit_deg,
            "used_table_plane": table_meta is not None,
            "init_coords": cur,
            "init_joints": jinfo_init,
            "init_tilt": t0,
            "jacobian": np.round(jac, 4).tolist(),
            "final_ori_cmd": [round(v, 3) for v in best_ori],
            "final_coords": final_coords,
            "final_joints": final_joints,
            "final_tilt_deg": best_tilt,
        })
        print("\n========== 视觉自动调平汇总 ==========")
        print(f"  调平前: 相对基准倾角={t0['tilt_total_deg']:.2f}°  自报 ori={[round(v, 2) for v in base_ori]}")
        print(f"  调平后: 相对基准倾角={best_tilt:.2f}°  目标 ori={[round(v, 2) for v in best_ori]}")
        print(f"  机械臂最终自报 coords={final_coords}")
        if final_joints:
            print(f"  最终关节 J1~J6={final_joints['angles_deg']}  J4/J5余量={final_joints['j4_j5_margins_deg']}°")
        print(f"  采样记录已追加到: {log_file}")
        print(f"  对比图已保存至: {out_dir}")
        return 0
    finally:
        cap0.release()
        cap1.release()
        try:
            mc.close()
        except Exception:
            pass


# ------------------------------------------------------------------ 5. 主入口（离线验证 & 现场连拍）
def run_on_frames(
    f0: np.ndarray,
    f1: np.ndarray,
    model0: CameraModel,
    model1: CameraModel,
    color: str,
    out_dir: Path,
    tag: str,
    ref_normal: Optional[np.ndarray] = None,
    auto_stereo=None,
) -> Optional[dict[str, Any]]:
    g0, roi0, msg0 = extract_led_grid_5x5(f0, color=color)
    g1, roi1, msg1 = extract_led_grid_5x5(f1, color=color)
    if g0 is None or g1 is None:
        print(f"[X] 提取 5x5 LED 失败: cam0={msg0} | cam1={msg1}")
        return None

    h0, w0 = f0.shape[:2]
    h1, w1 = f1.shape[:2]
    solved = solve_stereo_led_tilt(
        g0, g1, (w0, h0), (w1, h1), model0, model1, ref_normal=ref_normal, auto_stereo=auto_stereo
    )
    res = solved["result"]

    out_dir.mkdir(parents=True, exist_ok=True)
    v0 = draw_led_overlay(f0, g0, roi0, f"CAM0 ({w0}x{h0}) 25-dot LED")
    v1 = draw_led_overlay(f1, solved["matched_grid1"], roi1, f"CAM1 ({w1}x{h1}) matched rot={res['rot_k']}")
    panel = cv2.hconcat([v0, v1])
    bar = np.full((72, panel.shape[1], 3), (22, 24, 30), dtype=np.uint8)
    f25 = res["fit_25dots"]
    active = _active_tilt_dict(f25)
    ref_tag = "vs TABLE" if "vs_table" in f25 else "vs Z"
    line1 = (
        f"25-dot Tilt ({ref_tag}): total={active['tilt_total_deg']:.2f} deg  "
        f"(X={active['tilt_x_deg']:+.2f}, Y={active['tilt_y_deg']:+.2f})  "
        f"rmse={f25['plane_rmse_mm']:.3f} mm  side={res['grid_side_mm']:.1f} mm"
    )
    line2 = (
        f"vs World-Z: {f25['tilt_total_deg']:.2f} deg  |  "
        f"ray_gap={res['mean_ray_gap_mm']:.2f} mm  |  center={f25['center_xyz_mm']}"
    )
    cv2.putText(bar, line1, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (80, 240, 120), 1, cv2.LINE_AA)
    cv2.putText(bar, line2, (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 225, 255), 1, cv2.LINE_AA)
    save_path = out_dir / f"led_tilt_{tag}.png"
    cv2.imwrite(str(save_path), cv2.vconcat([panel, bar]))
    res["vis_path"] = str(save_path)
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="双目桌面法向量校准、25 点 LED 倾角估算与视觉闭环调平工具")
    parser.add_argument("--calibrate-table", action="store_true", help="用桌面平放的多枚 ArUco 码校准真实桌面法向量 n_table")
    parser.add_argument("--probe-mjpg", action="store_true", help="探测双目相机在 MJPG 下能否同时跑 720p 并测帧率")
    parser.add_argument("--live", action="store_true", help="连接现场双目相机连拍多帧测倾角或标桌面")
    parser.add_argument("--auto-level", action="store_true", help="视觉闭环自动调平机械臂腕部姿态（对齐桌面法向量）")
    parser.add_argument("--table-plane", default=None, help="桌面法向量 JSON 路径（默认自动加载输出目录下的 table_plane.json）")
    parser.add_argument("--target-deg", type=float, default=1.0, help="auto-level 目标倾角阈值（度），默认 1.0")
    parser.add_argument("--max-iters", type=int, default=5, help="auto-level 最大迭代步数，默认 5")
    parser.add_argument("--yes", action="store_true", help="auto-level 跳过安全确认提示")
    parser.add_argument("--cam0", type=int, default=None)
    parser.add_argument("--cam1", type=int, default=None)
    parser.add_argument("--mjpg", action="store_true", help="live 模式下启用 MJPG")
    parser.add_argument("--width", type=int, default=None, help="live 宽度，默认跟随标定模型")
    parser.add_argument("--height", type=int, default=None, help="live 高度，默认跟随标定模型")
    parser.add_argument("--frames", type=int, default=10, help="多帧平均帧数，默认 10 帧（约 0.35s）")
    parser.add_argument("--color", choices=["blue", "green", "red"], default="green", help="LED 颜色，默认 green（光晕最小）")
    parser.add_argument("--set-led", type=int, nargs=3, metavar=("R", "G", "B"), default=None,
                        help="通过串口设置机械臂 LED 颜色和亮度，例如 --set-led 0 140 0")
    parser.add_argument("--hose-exit-deg", type=float, default=None, help="可选：记录当前出管方向相对法兰的平面角度（度）")
    parser.add_argument("--note", default="", help="可选：本次采样备注（如 left / center / right）")
    parser.add_argument("--port", default=None, help="机械臂串口（不填自动探测）")
    parser.add_argument("--img0", default=None, help="离线图片 cam0")
    parser.add_argument("--img1", default=None, help="离线图片 cam1")
    parser.add_argument("--model0", default=str(REPO_ROOT / "control/data/dual_cam0.json"))
    parser.add_argument("--model1", default=str(REPO_ROOT / "control/data/dual_cam1.json"))
    parser.add_argument("--out", default=str(REPO_ROOT / "integration/outputs/led_tilt"))
    args = parser.parse_args()

    model0 = CameraModel.load(args.model0)
    model1 = CameraModel.load(args.model1)
    from control.camera_select import resolve_camera_indices

    c0_idx, c1_idx = resolve_camera_indices(
        args.cam0,
        args.cam1,
        fallback=(int(model0.camera_index or 0), int(model1.camera_index or 1)),
        log=print,
    )

    if args.probe_mjpg:
        return probe_dual_mjpg(c0_idx, c1_idx)

    out_dir = Path(args.out)

    # 1. 多 ArUco 桌面法向量校准（支持离线图片或现场相机）
    if args.calibrate_table:
        if args.live:
            w = args.width or int(model0.image_width)
            h = args.height or int(model0.image_height)
            cap0 = _open_cam(c0_idx, w, h, use_mjpg=args.mjpg)
            cap1 = _open_cam(c1_idx, w, h, use_mjpg=args.mjpg) if cap0 is not None else None
            if cap0 is None or cap1 is None:
                print(f"[X] 打不开双目相机 cam0={c0_idx}, cam1={c1_idx} @ {w}x{h}")
                if cap0 is not None:
                    cap0.release()
                return 2
            f0s, f1s = [], []
            try:
                for _ in range(max(1, args.frames)):
                    ok0, t0 = cap0.read()
                    ok1, t1 = cap1.read()
                    if ok0 and ok1 and t0 is not None and t1 is not None:
                        f0s.append(t0)
                        f1s.append(t1)
            finally:
                cap0.release()
                cap1.release()
            if not f0s:
                print("[X] 未采集到有效帧")
                return 2
            f0 = np.clip(np.mean([x.astype(np.float32) for x in f0s], axis=0), 0, 255).astype(np.uint8)
            f1 = np.clip(np.mean([x.astype(np.float32) for x in f1s], axis=0), 0, 255).astype(np.uint8)
        else:
            if not args.img0 or not args.img1:
                parser.error("--calibrate-table 需要加 --live，或指定 --img0 与 --img1")
            f0 = cv2.imread(args.img0)
            f1 = cv2.imread(args.img1)
            if f0 is None or f1 is None:
                print(f"[X] 无法读取图像: {args.img0} / {args.img1}")
                return 1
        res = calibrate_table_plane_from_frames(f0, f1, model0, model1, out_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if res.get("warning"):
            print(f"\n[提示] {res['warning']}")
        return 0

    # 自动加载已标定的桌面法向量（若存在）
    table_path = Path(args.table_plane) if args.table_plane else (out_dir / "table_plane.json")
    ref_normal, table_meta = load_table_normal(table_path if table_path.exists() else None)
    if table_meta is not None:
        print(f"[基准] 已加载真实桌面法向量: {table_path}  (桌面相对Z轴倾角={table_meta['table_tilt_from_world_z_deg']}°)")

    if args.auto_level:
        return run_auto_level(args, model0, model1, c0_idx, c1_idx, out_dir, ref_normal, table_meta)

    # 离线图片模式
    if not args.live:
        if not args.img0 or not args.img1:
            parser.error("离线模式请指定 --img0 和 --img1，或加 --live / --calibrate-table / --probe-mjpg")
        f0 = cv2.imread(args.img0)
        f1 = cv2.imread(args.img1)
        if f0 is None or f1 is None:
            print(f"[X] 无法读取图像: {args.img0} / {args.img1}")
            return 1
        res = run_on_frames(f0, f1, model0, model1, args.color, out_dir, tag=Path(args.img0).stem, ref_normal=ref_normal if table_meta else None)
        if res is None:
            return 2
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    # 现场连拍模式：可选控灯并读取机械臂当前自报姿态与 J1~J6 关节角
    arm_coords = None
    arm_angles = None
    try:
        sys.path.insert(0, str(REPO_ROOT / "control"))
        from pymycobot.mycobot280 import MyCobot280
        from serial_port import find_arm_port

        port = args.port or find_arm_port()
        if port:
            mc = MyCobot280(port, 115200, timeout=0.5)
            time.sleep(0.4)
            try:
                if args.set_led is not None:
                    mc.set_color(int(args.set_led[0]), int(args.set_led[1]), int(args.set_led[2]))
                    time.sleep(0.25)
                arm_coords = mc.get_coords()
                arm_angles = mc.get_angles()
                print(f"[OK] 机械臂自报 coords={arm_coords}  angles={arm_angles}")
            finally:
                mc.close()
    except Exception as exc:
        print(f"[!] 机械臂串口读取跳过（{exc}），继续拍照检测")

    w = args.width or int(model0.image_width)
    h = args.height or int(model0.image_height)
    cap0 = _open_cam(c0_idx, w, h, use_mjpg=args.mjpg)
    cap1 = _open_cam(c1_idx, w, h, use_mjpg=args.mjpg) if cap0 is not None else None
    if cap0 is None or cap1 is None:
        print(f"[X] 打不开双目相机 cam0={c0_idx}, cam1={c1_idx} @ {w}x{h}")
        if cap0 is not None:
            cap0.release()
        return 2

    frames0, frames1 = [], []
    t_cap = time.perf_counter()
    try:
        for _ in range(max(1, args.frames)):
            ok0, f0 = cap0.read()
            ok1, f1 = cap1.read()
            if ok0 and ok1 and f0 is not None and f1 is not None:
                frames0.append(f0)
                frames1.append(f1)
    finally:
        cap0.release()
        cap1.release()
    cap_ms = (time.perf_counter() - t_cap) * 1000.0
    if not frames0:
        print("[X] 未采集到有效帧")
        return 2

    # 1) 多帧像素时间平均后直接拟合
    avg0 = np.clip(np.mean([f.astype(np.float32) for f in frames0], axis=0), 0, 255).astype(np.uint8)
    avg1 = np.clip(np.mean([f.astype(np.float32) for f in frames1], axis=0), 0, 255).astype(np.uint8)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    res = run_on_frames(
        avg0, avg1, model0, model1, args.color, out_dir, tag=f"live_{stamp}",
        ref_normal=ref_normal if table_meta else None,
    )
    if res is None:
        return 2

    # 2) 逐帧计算倾角标准差，量化噪声水平
    per_frame_tilts = []
    for f0, f1 in zip(frames0, frames1):
        g0, _, _ = extract_led_grid_5x5(f0, color=args.color)
        g1, _, _ = extract_led_grid_5x5(f1, color=args.color)
        if g0 is not None and g1 is not None:
            try:
                s = solve_stereo_led_tilt(
                    g0, g1, (f0.shape[1], f0.shape[0]), (f1.shape[1], f1.shape[0]),
                    model0, model1, ref_normal=ref_normal if table_meta else None,
                )
                per_frame_tilts.append(_active_tilt_dict(s["result"]["fit_25dots"])["tilt_total_deg"])
            except Exception:
                pass

    jinfo = _joint_summary(arm_angles)
    res["capture"] = {
        "n_frames": len(frames0),
        "capture_ms": round(cap_ms, 1),
        "single_frame_tilt_std_deg": round(float(np.std(per_frame_tilts)), 3) if len(per_frame_tilts) >= 2 else None,
        "valid_single_frames": len(per_frame_tilts),
    }
    if arm_coords is not None:
        res["arm_reported"] = {"coords": arm_coords, "joints": jinfo}

    _append_sample_log(out_dir, {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "live_probe",
        "note": args.note,
        "hose_exit_deg": args.hose_exit_deg,
        "used_table_plane": table_meta is not None,
        "arm_coords": arm_coords,
        "joints": jinfo,
        "tilt": _active_tilt_dict(res["fit_25dots"]),
        "tilt_vs_z": {k: res["fit_25dots"][k] for k in ("tilt_total_deg", "tilt_x_deg", "tilt_y_deg")},
        "plane_rmse_mm": res["fit_25dots"]["plane_rmse_mm"],
        "single_frame_std_deg": res["capture"]["single_frame_tilt_std_deg"],
    })
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
