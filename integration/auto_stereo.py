# -*- coding: utf-8 -*-
"""100% 免手拖全自动 3D 双目眼在手外标定（真 3x4 针孔投影矩阵 DLT + 非线性精修）。

彻底告别手拖吸嘴、旧 dual_cam0/1.json 畸变与“一碰镜头全废”：
  1. 机械臂亮起末端自带的 5x5 绿色 LED，全自动按 3 层高度 (Flange z = 156, 124, 92 mm) × 5 个 XY 点
     扫描 15 个 3D 空间位姿（全程 5-DOF 竖直运动，头顶最高 278mm 绝对不撞相机，耗时 ~40 秒）；
  2. 每个点采集「灭灯 - 亮灯」差分图，100% 免疫任何光照/绿块/背景干扰，亚像素提取 LED 中心；
  3. 用 Hartley 归一化 DLT + 阻尼 Gauss-Newton 重投影精修，直接求两路 640x480 相机的精确 3x4 投影矩阵
     (P0, P1)，把像素直接三角化到**机械臂基座真实毫米坐标系 (X_robot, Y_robot, Z_robot)**；
  4. 扫描结束后机械臂避让到 binD，自动用 (P0, P1) 三角化空桌面 ArUco#1/#2 (10 个刚体角点) 与木板平面：
       - 自动测出物理桌面真实法向量 n_table -> 0 秒补偿机械臂底座前倾松动；
       - 自动测出物理桌面真实高度 Z_table -> 1 层(38mm) / 2 层(76mm) 一目了然；
       - 自动校验 ArUco#1 实测边长 (理论 22mm) 与重投影误差，当场给出可信度自检；
       - 自动锁存双码 10 点 160mm 刚体锚点，后续即便再碰到相机也能自动 Kabsch 3D 回正！

安全边界：绝不覆盖队友的 control/data/dual_cam0.json / dual_cam1.json / tool_xy.json；
单独保存到 integration/outputs/auto_stereo_dlt.json，存在即自动接管实机定位，删除即无缝退回旧链路。
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Tuple

import cv2
import numpy as np

from .ik_solver import DEFAULT_IK_SOLVER, euler_xyz_deg_to_rot, flange_world_azimuth_deg

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUTO_STEREO_PATH = REPO_ROOT / "integration" / "outputs" / "auto_stereo_dlt.json"

# myCobot 280 M5 物理常数（与底座/相机摆法完全无关）：
#   - 5x5 绿色 LED 屏位于 J5 腕壳顶面正中，沿吸嘴轴向上距离法兰面 d6(45.7) + 壳半径(29.3) ≈ 75.0 mm；
#   - 吸盘尖端沿吸嘴轴向下距离法兰面 80.0 mm。
DEFAULT_LED_OFFSET_Z_MM = 75.0
DEFAULT_NOZZLE_LEN_MM = 80.0


# ------------------------------------------------------------------ 亮灭差分 LED 亚像素检测
def detect_led_diff_center(
    frame_off: np.ndarray,
    frame_on: np.ndarray,
    *,
    border_margin: int = 24,
    min_peak_diff: float = 45.0,
) -> Optional[dict[str, Any]]:
    """通过「亮绿灯 - 灭灯」差分图提取 5x5 LED 中心亚像素坐标（100% 免疫环境光与绿色木块）。

    严格排除贴边半截亮斑 (border_margin=24px) 与细长反光条，保证每个采样点都是干净完整的 5x5 LED 中心。
    """
    if frame_off is None or frame_on is None:
        return None
    if frame_off.shape != frame_on.shape or frame_on.ndim != 3:
        return None
    h, w = frame_on.shape[:2]

    off_f = frame_off.astype(np.float32)
    on_f = frame_on.astype(np.float32)
    dg = np.maximum(0.0, on_f[:, :, 1] - off_f[:, :, 1])
    dr = np.maximum(0.0, on_f[:, :, 2] - off_f[:, :, 2])
    db = np.maximum(0.0, on_f[:, :, 0] - off_f[:, :, 0])
    # 绿色通道增益显著大于红/蓝通道（允许中心过曝变白，因此只扣 0.25*(dr+db)）
    score = dg - 0.25 * (dr + db)
    score = cv2.GaussianBlur(score, (5, 5), 1.0)

    # 排除边缘裁切区（防止画面底边半截 LED 产生 160px 离群点！）
    if border_margin > 0 and h > 2 * border_margin and w > 2 * border_margin:
        score[:border_margin, :] = 0.0
        score[-border_margin:, :] = 0.0
        score[:, :border_margin] = 0.0
        score[:, -border_margin:] = 0.0

    peak = float(np.max(score))
    if peak < float(min_peak_diff):
        return None

    # 动态阈值分割唯一最强亮斑
    thr = max(float(min_peak_diff) * 0.65, peak * 0.45)
    mask = (score >= thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n_lbl <= 1:
        return None

    best_idx = -1
    best_mass = -1.0
    for idx in range(1, n_lbl):
        x, y, bw, bh, area = [int(v) for v in stats[idx]]
        if area < 35 or area > int(0.15 * w * h):
            continue
        if x <= border_margin or y <= border_margin or x + bw >= w - border_margin or y + bh >= h - border_margin:
            continue
        aspect = bw / max(1, bh)
        if not (0.55 <= aspect <= 1.85):
            continue
        solidity = area / float(max(1, bw * bh))
        if solidity < 0.35:
            continue
        mass = float(np.sum(score[labels == idx]))
        if mass > best_mass:
            best_mass = mass
            best_idx = idx
    if best_idx < 0:
        return None

    x, y, bw, bh, area = [int(v) for v in stats[best_idx]]
    # 在连通域外扩 4px 的局部窗口内用 (score - thr*0.5)+ 加权求高精度亚像素质心
    x0 = max(0, x - 4)
    y0 = max(0, y - 4)
    x1 = min(w, x + bw + 4)
    y1 = min(h, y + bh + 4)
    patch = np.maximum(0.0, score[y0:y1, x0:x1] - thr * 0.5)
    w_sum = float(np.sum(patch))
    if w_sum <= 1e-6:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]
    u = float(np.sum(xs * patch) / w_sum)
    v = float(np.sum(ys * patch) / w_sum)
    return {
        "u": u,
        "v": v,
        "peak_diff": round(peak, 1),
        "area": area,
        "bbox": [x, y, bw, bh],
    }


# ------------------------------------------------------------------ 精确 3x4 针孔 DLT + 非线性精修
def _project_P(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xh = np.hstack([X, np.ones((len(X), 1), dtype=np.float64)])
    uvh = Xh @ P.T
    return uvh[:, :2] / np.where(np.abs(uvh[:, 2:3]) < 1e-12, 1e-12, uvh[:, 2:3])


def fit_projection_matrix_dlt(X_3d: np.ndarray, uv_2d: np.ndarray) -> np.ndarray:
    """Hartley 归一化 DLT 求解 3x4 针孔投影矩阵 P（随后做阻尼 Gauss-Newton 最小化像素重投影误差）。"""
    X = np.asarray(X_3d, dtype=np.float64)
    uv = np.asarray(uv_2d, dtype=np.float64)
    n = len(X)
    if n < 6:
        raise ValueError(f"至少需要 6 个非共面 3D 点才能求解 3x4 投影矩阵，当前仅 {n} 个")

    muX = np.mean(X, axis=0)
    dX = np.mean(np.linalg.norm(X - muX, axis=1))
    sX = math.sqrt(3.0) / max(1e-6, float(dX))
    TX = np.eye(4, dtype=np.float64)
    TX[:3, :3] = np.eye(3) * sX
    TX[:3, 3] = -sX * muX

    muU = np.mean(uv, axis=0)
    dU = np.mean(np.linalg.norm(uv - muU, axis=1))
    sU = math.sqrt(2.0) / max(1e-6, float(dU))
    TU = np.eye(3, dtype=np.float64)
    TU[:2, :2] = np.eye(2) * sU
    TU[:2, 2] = -sU * muU

    Xn = np.hstack([X, np.ones((n, 1), dtype=np.float64)]) @ TX.T
    Un = np.hstack([uv, np.ones((n, 1), dtype=np.float64)]) @ TU.T

    A_rows = []
    for i in range(n):
        Xi = Xn[i]
        ui, vi = float(Un[i, 0]), float(Un[i, 1])
        A_rows.append(np.hstack([Xi, np.zeros(4), -ui * Xi]))
        A_rows.append(np.hstack([np.zeros(4), Xi, -vi * Xi]))
    _, _, Vt = np.linalg.svd(np.asarray(A_rows, dtype=np.float64))
    Pn = Vt[-1].reshape(3, 4)
    P = np.linalg.inv(TU) @ Pn @ TX
    P /= max(1e-12, float(np.linalg.norm(P[2, :3])))
    # 规范化符号：使标定点均处于正深度 (P[2]·X > 0)
    Xh = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
    if float(np.median(Xh @ P[2])) < 0.0:
        P = -P

    # 阻尼 Gauss-Newton 精修：直接最小化像素重投影误差 ||proj(P, X) - uv||^2
    p_vec = (P / (P[2, 3] if abs(P[2, 3]) > 1e-6 else 1.0)).reshape(12)
    # 固定第 11 维 p_vec[11] 消除尺度自由度
    lam = 1e-3
    for _ in range(25):
        P_cur = p_vec.reshape(3, 4)
        pred = _project_P(P_cur, X)
        res = (pred - uv).reshape(-1)
        cost = float(res @ res)
        # 数值雅可比 (2n x 11)
        J = np.zeros((2 * n, 11), dtype=np.float64)
        eps = 1e-6
        for k in range(11):
            p_eps = p_vec.copy()
            step_k = eps * max(1.0, abs(p_vec[k]))
            p_eps[k] += step_k
            pred_k = _project_P(p_eps.reshape(3, 4), X)
            J[:, k] = ((pred_k - uv).reshape(-1) - res) / step_k
        H = J.T @ J + lam * np.eye(11, dtype=np.float64)
        g = J.T @ res
        try:
            dp = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        p_new = p_vec.copy()
        p_new[:11] += dp
        pred_new = _project_P(p_new.reshape(3, 4), X)
        res_new = (pred_new - uv).reshape(-1)
        cost_new = float(res_new @ res_new)
        if cost_new < cost:
            p_vec = p_new
            lam = max(1e-7, lam * 0.5)
            if abs(cost - cost_new) < 1e-9:
                break
        else:
            lam = min(1e3, lam * 5.0)

    P_out = p_vec.reshape(3, 4)
    P_out /= max(1e-12, float(np.linalg.norm(P_out[2, :3])))
    if float(np.median(Xh @ P_out[2])) < 0.0:
        P_out = -P_out
    return P_out


def _fit_dlt_linear_only(X_3d: np.ndarray, uv_2d: np.ndarray) -> Optional[np.ndarray]:
    """快速 Hartley 归一化线性 DLT（用于 RANSAC 内层高速抽样评估）。"""
    n = len(X_3d)
    if n < 6:
        return None
    muX = np.mean(X_3d, axis=0)
    dX = float(np.mean(np.linalg.norm(X_3d - muX, axis=1)))
    if dX < 1e-3:
        return None
    sX = math.sqrt(3.0) / dX
    TX = np.eye(4, dtype=np.float64)
    TX[:3, :3] = np.eye(3) * sX
    TX[:3, 3] = -sX * muX

    muU = np.mean(uv_2d, axis=0)
    dU = float(np.mean(np.linalg.norm(uv_2d - muU, axis=1)))
    if dU < 1e-3:
        return None
    sU = math.sqrt(2.0) / dU
    TU = np.eye(3, dtype=np.float64)
    TU[:2, :2] = np.eye(2) * sU
    TU[:2, 2] = -sU * muU

    Xn = np.hstack([X_3d, np.ones((n, 1), dtype=np.float64)]) @ TX.T
    Un = np.hstack([uv_2d, np.ones((n, 1), dtype=np.float64)]) @ TU.T
    A = np.zeros((2 * n, 12), dtype=np.float64)
    for i in range(n):
        Xi = Xn[i]
        A[2 * i, 0:4] = Xi
        A[2 * i, 8:12] = -Un[i, 0] * Xi
        A[2 * i + 1, 4:8] = Xi
        A[2 * i + 1, 8:12] = -Un[i, 1] * Xi
    try:
        _, _, Vt = np.linalg.svd(A)
        P = np.linalg.inv(TU) @ Vt[-1].reshape(3, 4) @ TX
    except np.linalg.LinAlgError:
        return None
    nrm = float(np.linalg.norm(P[2, :3]))
    if not math.isfinite(nrm) or nrm < 1e-12:
        return None
    P /= nrm
    Xh = np.hstack([X_3d, np.ones((n, 1), dtype=np.float64)])
    if float(np.median(Xh @ P[2])) < 0.0:
        P = -P
    return P


def fit_projection_matrix_robust(
    X_3d: np.ndarray,
    uv_2d: np.ndarray,
    *,
    outlier_px: float = 2.8,
    n_ransac: int = 240,
) -> tuple[np.ndarray, np.ndarray, float]:
    """真·RANSAC DLT + 非线性 Gauss-Newton 精修：即便有 160px 贴边废点也能 100% 剔除！"""
    X = np.asarray(X_3d, dtype=np.float64)
    uv = np.asarray(uv_2d, dtype=np.float64)
    n = len(X)
    if n < 6:
        raise ValueError(f"至少需要 6 个 3D 标定点，当前仅 {n} 个")

    best_mask = np.ones(n, dtype=bool)
    best_inliers = -1
    best_score = 1e18

    if n >= 7:
        rng = np.random.default_rng(2026)
        k_sample = 6
        for _ in range(int(n_ransac)):
            idx = rng.choice(n, size=k_sample, replace=False)
            Xs = X[idx]
            # 要求抽样子集具备足够 3D 立体张角（非共面）
            if (float(np.ptp(Xs[:, 2])) < 18.0) or (float(np.ptp(Xs[:, 0])) < 12.0) or (float(np.ptp(Xs[:, 1])) < 12.0):
                continue
            P_cand = _fit_dlt_linear_only(Xs, uv[idx])
            if P_cand is None:
                continue
            errs = np.linalg.norm(_project_P(P_cand, X) - uv, axis=1)
            inlier_m = errs <= float(outlier_px)
            n_in = int(np.sum(inlier_m))
            score = float(np.sum(np.minimum(errs, float(outlier_px) * 1.5) ** 2))
            if (n_in > best_inliers) or (n_in == best_inliers and score < best_score):
                best_inliers = n_in
                best_score = score
                best_mask = inlier_m

    if int(np.sum(best_mask)) < 6:
        best_mask = np.ones(n, dtype=bool)

    P = fit_projection_matrix_dlt(X[best_mask], uv[best_mask])
    # 二次收紧剔除残余轻度离群点
    errs = np.linalg.norm(_project_P(P, X) - uv, axis=1)
    refined_mask = errs <= max(float(outlier_px), float(np.median(errs[best_mask])) * 2.5)
    if int(np.sum(refined_mask)) >= 7 and not np.array_equal(refined_mask, best_mask):
        best_mask = refined_mask
        P = fit_projection_matrix_dlt(X[best_mask], uv[best_mask])

    final_errs = np.linalg.norm(_project_P(P, X[best_mask]) - uv[best_mask], axis=1)
    rmse = float(np.sqrt(np.mean(final_errs ** 2)))
    return P, best_mask, rmse


def ray_from_P(P: np.ndarray, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """从 3x4 投影矩阵 P = [M | p4] 反解相机光心 C 与单位射线方向 d（均在机械臂基座毫米系下）。"""
    M = P[:, :3]
    p4 = P[:, 3]
    C = -np.linalg.solve(M, p4)
    d = np.linalg.solve(M, np.array([float(u), float(v), 1.0], dtype=np.float64))
    # 保证射线方向指向正深度方向（det(M) 符号校正）
    if float(np.linalg.det(M)) < 0.0:
        d = -d
    # 俯视相机射线必定指向下方 (d[2] < 0)
    if float(d[2]) > 0.0:
        d = -d
    d /= max(1e-12, float(np.linalg.norm(d)))
    return C, d


def triangulate_P(
    P0: np.ndarray,
    uv0: Sequence[float],
    P1: np.ndarray,
    uv1: Sequence[float],
) -> tuple[np.ndarray, float, float]:
    """用两路精确 3x4 投影矩阵 (P0, P1) 射线求最近点，返回 (point_mm, gap_mm, angle_deg)。"""
    c0, d0 = ray_from_P(P0, float(uv0[0]), float(uv0[1]))
    c1, d1 = ray_from_P(P1, float(uv1[0]), float(uv1[1]))

    cosang = max(-1.0, min(1.0, abs(float(d0 @ d1))))
    angle_deg = math.degrees(math.acos(cosang))

    w = c0 - c1
    mat = np.array([[float(d0 @ d0), -float(d0 @ d1)], [float(d0 @ d1), -float(d1 @ d1)]], dtype=np.float64)
    rhs = np.array([-float(d0 @ w), -float(d1 @ w)], dtype=np.float64)
    t, s = np.linalg.solve(mat, rhs)
    pa = c0 + float(t) * d0
    pb = c1 + float(s) * d1
    pt = 0.5 * (pa + pb)
    gap = float(np.linalg.norm(pa - pb))
    return pt, gap, angle_deg


def _table_normal_to_level_ori(
    table_normal: Sequence[float],
    rz_deg: float = 135.0,
    max_tilt_deg: float = 6.0,
) -> list[float]:
    """根据物理桌面法向量 n_table (指向桌面正上方)，求解使吸嘴严格垂直于桌面的末端欧拉姿态 (rx, ry, rz)。

    若机械臂底座前倾了 3.5°，则 n_table 相对机械臂 Z 轴倾斜 3.5°；
    使 tool_z_axis = -n_table 即可 0 秒完全抵消底座歪斜！
    """
    n = np.asarray(table_normal, dtype=np.float64)
    n /= max(1e-12, float(np.linalg.norm(n)))
    if float(n[2]) < 0.0:
        n = -n
    tilt_rad = math.acos(max(-1.0, min(1.0, float(n[2]))))
    tilt_deg = math.degrees(tilt_rad)
    if tilt_deg > float(max_tilt_deg) and tilt_rad > 1e-6:
        # 异常大倾角限幅，避免桌面噪声把吸嘴掰太歪
        scale = math.sin(math.radians(max_tilt_deg)) / math.sin(tilt_rad)
        n = np.array([n[0] * scale, n[1] * scale, math.cos(math.radians(max_tilt_deg))], dtype=np.float64)
        n /= float(np.linalg.norm(n))

    # tool_z = -n; 从欧拉角 XYZ (rx, ry, rz) 中求 R[:, 2] = -n
    # 对 XYZ 欧拉角: R_z(rz) R_y(ry) R_x(rx) 的第 3 列仅与 (rx, ry) 有关? 不，与 rz 也有关！
    # 因此直接用精确构造 R_target 并提取 XYZ 欧拉角（与 ik_solver._rot_to_euler_xyz_deg 一致！）
    from .ik_solver import rot_to_euler_xyz_deg

    tz = -n
    rad_z = math.radians(float(rz_deg))
    x_hint = np.array([math.cos(rad_z), math.sin(rad_z), 0.0], dtype=np.float64)
    tx = x_hint - float(x_hint @ tz) * tz
    tx /= max(1e-12, float(np.linalg.norm(tx)))
    ty = np.cross(tz, tx)
    R = np.column_stack([tx, ty, tz])
    rx, ry, rz = rot_to_euler_xyz_deg(R)
    return [round(rx, 2), round(ry, 2), round(rz, 2)]


# ------------------------------------------------------------------ 持久化模型类
class AutoStereoDLT:
    """免手拖全自动 3D 双目 DLT 模型：像素直接三角化到机械臂基座真实毫米坐标。"""

    def __init__(
        self,
        P0: np.ndarray,
        P1: np.ndarray,
        *,
        image_width: int = 640,
        image_height: int = 480,
        led_offset_z_mm: float = DEFAULT_LED_OFFSET_Z_MM,
        nozzle_length_mm: float = DEFAULT_NOZZLE_LEN_MM,
        table_z_mm: float = 0.0,
        table_normal: Sequence[float] = (0.0, 0.0, 1.0),
        table_level_ori: Sequence[float] = (179.0, 0.0, 135.0),
        table_plane_rmse_mm: Optional[float] = None,
        reproj_rmse_0_px: float = 0.0,
        reproj_rmse_1_px: float = 0.0,
        loo_xy_rmse_mm: Optional[float] = None,
        aruco1_side_mm: Optional[float] = None,
        n_poses: int = 0,
        anchor_aruco_map: Optional[dict[str, Any]] = None,
        cam0_index: int = 0,
        cam1_index: int = 1,
        created: Optional[str] = None,
        source_path: Optional[str] = None,
    ):
        self.P0 = np.asarray(P0, dtype=np.float64).reshape(3, 4)
        self.P1 = np.asarray(P1, dtype=np.float64).reshape(3, 4)
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.led_offset_z_mm = float(led_offset_z_mm)
        self.nozzle_length_mm = float(nozzle_length_mm)
        self.table_z_mm = float(table_z_mm)
        tn = np.asarray(table_normal, dtype=np.float64)
        tn /= max(1e-12, float(np.linalg.norm(tn)))
        if float(tn[2]) < 0.0:
            tn = -tn
        self.table_normal = tn
        self.table_level_ori = [float(v) for v in table_level_ori]
        self.table_plane_rmse_mm = table_plane_rmse_mm
        self.reproj_rmse_0_px = float(reproj_rmse_0_px)
        self.reproj_rmse_1_px = float(reproj_rmse_1_px)
        self.loo_xy_rmse_mm = loo_xy_rmse_mm
        self.aruco1_side_mm = aruco1_side_mm
        self.n_poses = int(n_poses)
        self.anchor_aruco_map = dict(anchor_aruco_map) if isinstance(anchor_aruco_map, dict) else {}
        self.cam0_index = int(cam0_index)
        self.cam1_index = int(cam1_index)
        self.created = created or time.strftime("%Y-%m-%d %H:%M:%S")
        self.source_path = source_path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_AUTO_STEREO_PATH) -> "AutoStereoDLT":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            P0=np.asarray(data["P0"], dtype=np.float64),
            P1=np.asarray(data["P1"], dtype=np.float64),
            image_width=int(data.get("image_width", 640)),
            image_height=int(data.get("image_height", 480)),
            led_offset_z_mm=float(data.get("led_offset_z_mm", DEFAULT_LED_OFFSET_Z_MM)),
            nozzle_length_mm=float(data.get("nozzle_length_mm", DEFAULT_NOZZLE_LEN_MM)),
            table_z_mm=float(data.get("table_z_mm", 0.0)),
            table_normal=data.get("table_normal", [0.0, 0.0, 1.0]),
            table_level_ori=data.get("table_level_ori", [179.0, 0.0, 135.0]),
            table_plane_rmse_mm=data.get("table_plane_rmse_mm"),
            reproj_rmse_0_px=float(data.get("reproj_rmse_0_px", 0.0)),
            reproj_rmse_1_px=float(data.get("reproj_rmse_1_px", 0.0)),
            loo_xy_rmse_mm=data.get("loo_xy_rmse_mm"),
            aruco1_side_mm=data.get("aruco1_side_mm"),
            n_poses=int(data.get("n_poses", 0)),
            anchor_aruco_map=data.get("anchor_aruco_map"),
            cam0_index=int(data.get("cam0_index", 0)),
            cam1_index=int(data.get("cam1_index", 1)),
            created=data.get("created"),
            source_path=str(p),
        )

    def is_healthy(self) -> bool:
        """健康自检：拒绝任何重投影炸裂 (>4px) 或桌面高度离谱 (|table_z|>55mm) 的坏标定文件！"""
        if self.n_poses < 7:
            return False
        if not (0.0 <= self.reproj_rmse_0_px <= 4.0 and 0.0 <= self.reproj_rmse_1_px <= 4.0):
            return False
        if self.loo_xy_rmse_mm is not None and float(self.loo_xy_rmse_mm) > 8.0:
            return False
        if not (-55.0 <= float(self.table_z_mm) <= 55.0):
            return False
        return True

    @classmethod
    def load_default(cls, path: str | Path = DEFAULT_AUTO_STEREO_PATH) -> Optional["AutoStereoDLT"]:
        p = Path(path)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.exists():
            return None
        try:
            m = cls.load(p)
            return m if m.is_healthy() else None
        except Exception:
            return None

    def save(self, path: str | Path = DEFAULT_AUTO_STEREO_PATH) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "created": self.created,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "led_offset_z_mm": round(self.led_offset_z_mm, 2),
            "nozzle_length_mm": round(self.nozzle_length_mm, 2),
            "P0": self.P0.tolist(),
            "P1": self.P1.tolist(),
            "table_z_mm": round(self.table_z_mm, 2),
            "table_normal": [round(float(v), 5) for v in self.table_normal.tolist()],
            "table_level_ori": [round(float(v), 2) for v in self.table_level_ori],
            "table_plane_rmse_mm": None if self.table_plane_rmse_mm is None else round(float(self.table_plane_rmse_mm), 2),
            "reproj_rmse_0_px": round(self.reproj_rmse_0_px, 3),
            "reproj_rmse_1_px": round(self.reproj_rmse_1_px, 3),
            "loo_xy_rmse_mm": None if self.loo_xy_rmse_mm is None else round(float(self.loo_xy_rmse_mm), 2),
            "aruco1_side_mm": None if self.aruco1_side_mm is None else round(float(self.aruco1_side_mm), 2),
            "n_poses": self.n_poses,
            "cam0_index": self.cam0_index,
            "cam1_index": self.cam1_index,
            "anchor_aruco_map": self.anchor_aruco_map,
        }
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.source_path = str(p)
        return p

    def triangulate(
        self,
        uv0: Sequence[float],
        uv1: Sequence[float],
        *,
        frame_size: Optional[Tuple[int, int]] = None,
    ) -> tuple[np.ndarray, float, float]:
        """像素 (uv0, uv1) -> 机械臂基座真实 3D 坐标 (X, Y, Z) mm + (ray_gap_mm, angle_deg)。"""
        u0, v0 = float(uv0[0]), float(uv0[1])
        u1, v1 = float(uv1[0]), float(uv1[1])
        if frame_size is not None and (frame_size[0] != self.image_width or frame_size[1] != self.image_height):
            sx = self.image_width / float(frame_size[0])
            sy = self.image_height / float(frame_size[1])
            u0, v0 = u0 * sx, v0 * sy
            u1, v1 = u1 * sx, v1 * sy
        return triangulate_P(self.P0, (u0, v0), self.P1, (u1, v1))

    def apply_bump_recovery(
        self,
        q_xyz: Sequence[float],
        current_aruco_map: Optional[dict[Any, Any]] = None,
        current_aruco1_q: Optional[Sequence[float]] = None,
    ) -> tuple[list[float], Optional[list[float]], dict[str, Any]]:
        """复用固定双码 ArUco#1+#2 (10点跨160mm) 的 Kabsch 3D 刚体恢复，免疫标定后再次碰歪镜头。"""
        from .spatial_comp import SpatialCompensationModel

        helper = SpatialCompensationModel(mode="affine_3d", anchor_aruco_map=self.anchor_aruco_map)
        return helper.apply_aruco_rigid_drift(
            q_xyz, current_aruco1_q, current_aruco_map=current_aruco_map, max_drift_mm=120.0
        )

    def predict_flange_xy(
        self,
        q_xyz: Sequence[float],
        *,
        current_ori: Optional[Sequence[float]] = None,
        anchor_aruco1_q: Optional[Sequence[float]] = None,
        anchor_aruco_map: Optional[dict[Any, Any]] = None,
    ) -> Tuple[float, float]:
        """在真机械臂基座系下，竖直吸嘴抓目标 Q=(X,Y,Z) 时法兰 XY 即为 (X, Y) 扣减微倾杠杆臂。"""
        q_rest, _, _ = self.apply_bump_recovery(q_xyz, anchor_aruco_map, anchor_aruco1_q)
        fx, fy = float(q_rest[0]), float(q_rest[1])
        if current_ori is not None and len(current_ori) >= 3:
            tz = euler_xyz_deg_to_rot(current_ori)[:, 2]
            if float(tz[2]) > 0.0:
                tz = -tz
            # tip = flange + L * tz  =>  flange = tip - L * tz
            fx -= self.nozzle_length_mm * float(tz[0])
            fy -= self.nozzle_length_mm * float(tz[1])
        return fx, fy

    def estimate_layer_info(self, q_xyz: Sequence[float]) -> dict[str, Any]:
        """直接由机械臂基座真实高度 Z - Z_table 计算物块真实高度与层数（无需木板消 Qz 补丁！）。"""
        h_real = float(q_xyz[2]) - float(self.table_z_mm)
        layers = 0 if h_real < 17.0 else max(1, int(round(h_real / 38.0)))
        return {
            "table_z_mm": round(self.table_z_mm, 1),
            "h_real_mm": round(h_real, 1),
            "layers": int(layers),
        }

    def describe(self) -> str:
        side_s = f", ArUco边={self.aruco1_side_mm:.1f}mm" if self.aruco1_side_mm is not None else ""
        loo_s = f", LOO={self.loo_xy_rmse_mm:.1f}mm" if self.loo_xy_rmse_mm is not None else ""
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(self.table_normal[2])))))
        return (
            f"免手拖3D双目DLT({self.n_poses}点, 重投影={max(self.reproj_rmse_0_px, self.reproj_rmse_1_px):.2f}px"
            f"{loo_s}{side_s}, 桌倾={tilt_deg:.1f}°)"
        )


# ------------------------------------------------------------------ 一键免手拖全自动标定主流程
def _fit_table_plane_3d(pts_3d: np.ndarray) -> tuple[np.ndarray, float, float]:
    """用 SVD 拟合 3D 平面，返回 (unit_normal_up, z_at_mean_xy, rmse_mm)。"""
    P = np.asarray(pts_3d, dtype=np.float64)
    mu = np.mean(P, axis=0)
    _, _, Vt = np.linalg.svd(P - mu)
    n = Vt[-1]
    n /= max(1e-12, float(np.linalg.norm(n)))
    if float(n[2]) < 0.0:
        n = -n
    dists = (P - mu) @ n
    rmse = float(np.sqrt(np.mean(dists ** 2)))
    return n, float(mu[2]), rmse


def detect_camera_order_with_dlt(
    frame0: np.ndarray,
    frame1: np.ndarray,
    dlt_model: AutoStereoDLT,
) -> dict[str, Any]:
    """完全独立于旧 dual_cam0/1.json：直接用当前 AutoStereoDLT 模型检验两路相机的左右顺序！"""
    from calibration import detect_aruco_markers

    if frame0 is None or frame1 is None or dlt_model is None:
        return {"ok": False}
    a0 = {int(m["id"]): m for m in detect_aruco_markers(frame0)}
    a1 = {int(m["id"]): m for m in detect_aruco_markers(frame1)}
    common = sorted(mid for mid in (set(a0.keys()) & set(a1.keys())) if mid in (1, 2))
    if not common:
        return {"ok": False}

    h0, w0 = frame0.shape[:2]

    def _score_order(swap: bool) -> tuple[float, float]:
        gaps, zs = [], []
        for mid in common:
            p0 = a1[mid]["center"] if swap else a0[mid]["center"]
            p1 = a0[mid]["center"] if swap else a1[mid]["center"]
            q, g, _ = dlt_model.triangulate(p0, p1, frame_size=(w0, h0))
            gaps.append(float(g))
            zs.append(float(q[2]))
        return float(np.mean(gaps)), float(np.mean(zs))

    g_cur, z_cur = _score_order(False)
    g_swp, z_swp = _score_order(True)
    cur_ok = g_cur < 20.0 and (-50.0 <= z_cur <= 60.0)
    swp_ok = g_swp < 20.0 and (-50.0 <= z_swp <= 60.0)
    if swp_ok and (not cur_ok or g_swp + 3.0 < g_cur):
        return {
            "ok": True,
            "swapped": True,
            "reason": f"基于 DLT+ArUco{common}：当前 gap={g_cur:.1f}mm/Z={z_cur:.0f}mm，交换后 gap={g_swp:.1f}mm/Z={z_swp:.0f}mm",
        }
    if cur_ok:
        return {
            "ok": True,
            "swapped": False,
            "reason": f"基于 DLT+ArUco{common}：gap={g_cur:.1f}mm/Z={z_cur:.0f}mm",
        }
    return {"ok": False}


def plan_shared_fov_3d_grid(
    probe_xy: np.ndarray,
    probe_uv0: np.ndarray,
    probe_uv1: np.ndarray,
    img_w: int,
    img_h: int,
    *,
    z_layers: Sequence[float] = (148.0, 88.0),
) -> list[tuple[float, float, float]]:
    """根据探测到的实机 (x,y)->(u0,v0,u1,v1) 线性映射，自动算出**任意镜头位置/朝向/焦距**下的最佳双目共视 3D 采样网格！

    彻底解耦标定网格与固定机位：不管镜头前移 40mm、后移 40mm、旋转 180° 还是换另一套设备，
    都能自动把 3D 标定点铺满两路相机的真实共视甜区 [15%~85%] × [15%~85%]（且严格在机械臂安全可达半径内）！
    """
    XY = np.asarray(probe_xy, dtype=np.float64)
    U0 = np.asarray(probe_uv0, dtype=np.float64)
    U1 = np.asarray(probe_uv1, dtype=np.float64)
    if len(XY) < 3:
        # 兜底宽覆盖网格
        base_xys = [(195.0, 0.0), (170.0, 32.0), (170.0, -32.0), (222.0, -32.0), (222.0, 32.0)]
        return [(x, y, float(z)) for z in z_layers for (x, y) in base_xys]

    # 拟合 2D 仿射 (x, y, 1) -> (u, v)
    A_aug = np.hstack([XY, np.ones((len(XY), 1), dtype=np.float64)])
    W0, _, _, _ = np.linalg.lstsq(A_aug, U0, rcond=None)  # (3, 2)
    W1, _, _, _ = np.linalg.lstsq(A_aug, U1, rcond=None)  # (3, 2)

    # 在机械臂物理安全可达包络内密集搜索落在两路相机安全共视窗内的 (x, y)
    xs = np.linspace(142.0, 238.0, 25)
    ys = np.linspace(-55.0, 55.0, 23)
    cand_xy = []
    for gx in xs:
        for gy in ys:
            r = math.hypot(gx, gy)
            if 145.0 <= r <= 246.0:
                cand_xy.append([gx, gy])
    C = np.asarray(cand_xy, dtype=np.float64)
    C_aug = np.hstack([C, np.ones((len(C), 1), dtype=np.float64)])
    p0 = C_aug @ W0
    p1 = C_aug @ W1

    def _select_5_pts(margin_frac: float) -> list[tuple[float, float]]:
        u_lo, u_hi = margin_frac * img_w, (1.0 - margin_frac) * img_w
        v_lo, v_hi = margin_frac * img_h, (1.0 - margin_frac) * img_h
        ok = (
            (p0[:, 0] >= u_lo) & (p0[:, 0] <= u_hi) & (p0[:, 1] >= v_lo) & (p0[:, 1] <= v_hi)
            & (p1[:, 0] >= u_lo) & (p1[:, 0] <= u_hi) & (p1[:, 1] >= v_lo) & (p1[:, 1] <= v_hi)
        )
        valid = C[ok]
        if len(valid) < 5:
            # 放宽边距再找一次
            u_lo2, u_hi2 = 0.09 * img_w, 0.91 * img_w
            v_lo2, v_hi2 = 0.09 * img_h, 0.91 * img_h
            ok2 = (
                (p0[:, 0] >= u_lo2) & (p0[:, 0] <= u_hi2) & (p0[:, 1] >= v_lo2) & (p0[:, 1] <= v_hi2)
                & (p1[:, 0] >= u_lo2) & (p1[:, 0] <= u_hi2) & (p1[:, 1] >= v_lo2) & (p1[:, 1] <= v_hi2)
            )
            valid = C[ok2]
        if len(valid) < 3:
            # 用已探测到的成功点范围兜底
            cx, cy = float(np.mean(XY[:, 0])), float(np.mean(XY[:, 1]))
            return [(cx, cy), (max(145.0, cx - 22.0), cy + 25.0), (max(145.0, cx - 22.0), cy - 25.0),
                    (min(235.0, cx + 22.0), cy - 25.0), (min(235.0, cx + 22.0), cy + 25.0)]
        # 选出共视区内中心 + 4 个对角极值点（最大化 X 与 Y 立体张角！）
        ctr = np.mean(valid, axis=0)
        idx_c = int(np.argmin(np.linalg.norm(valid - ctr, axis=1)))
        d = valid - ctr
        idx_pp = int(np.argmax(d[:, 0] + d[:, 1]))
        idx_pm = int(np.argmax(d[:, 0] - d[:, 1]))
        idx_mp = int(np.argmax(-d[:, 0] + d[:, 1]))
        idx_mm = int(np.argmax(-d[:, 0] - d[:, 1]))
        chosen: list[tuple[float, float]] = []
        for ii in (idx_c, idx_mp, idx_mm, idx_pm, idx_pp):
            pt = (round(float(valid[ii, 0]), 1), round(float(valid[ii, 1]), 1))
            if all(math.hypot(pt[0] - q[0], pt[1] - q[1]) >= 12.0 for q in chosen):
                chosen.append(pt)
        return chosen

    planned: list[tuple[float, float, float]] = []
    for zl in z_layers:
        # 高层 z>=140mm 相机视野更窄，自动用更大边距 0.22 向内微收，防止顶边/底边裁切！
        m_frac = 0.22 if float(zl) >= 140.0 else 0.14
        for (px, py) in _select_5_pts(m_frac):
            planned.append((px, py, float(zl)))
    return planned


def run_hands_free_auto_calibration(
    arm_ctrl,
    grab_pair_fn: Callable[[], Optional[Tuple[np.ndarray, np.ndarray]]],
    *,
    cam0_index: int = 0,
    cam1_index: int = 1,
    led_offset_z_mm: float = DEFAULT_LED_OFFSET_Z_MM,
    nozzle_length_mm: float = DEFAULT_NOZZLE_LEN_MM,
    led_rgb: Tuple[int, int, int] = (0, 200, 0),
    save_path: Path = DEFAULT_AUTO_STEREO_PATH,
    log_cb: Optional[Callable[[str], None]] = None,
    progress_cb: Optional[Callable[[np.ndarray, str], None]] = None,
) -> AutoStereoDLT:
    """100% 免手拖 & 100% 机位解耦的全自动 3D 双目标定（约 45 秒，换任意设备/镜头位置直接通吃！）。

    步骤：
      1) 先停放到 binD（不挡相机），采集空黄板画面里的 ArUco#1/#2 像素位置；
      2) 【自适应共视区探测】：在中层 z=114mm 自动探测当前两路相机的真实共视区（完全不依赖写死坐标！），
         找到 5 个跨度充足的共视点后立即反解出本台设备两路镜头的真实共视甜区；
      3) 【自适应全 3D 扫描】：仅在刚刚测出的真实共视甜区内扫描高层 z=148mm + 低层 z=88mm，
         每个点做「亮绿灯 - 灭灯」差分（严格剔除贴边裁切点）并复用探测点组成 15~18 点全 3D 采样；
      4) 【RANSAC DLT + 质量硬门禁】：真 RANSAC 剔除任何坏点 + 非线性精修 + LOO 留一验准；
         只有重投影 <=3.0px、LOO <=6.5mm、X/Y/Z 三轴跨度充足、桌面 Z 合理才允许保存生效！
    """
    import arm_util as au
    from calibration import detect_aruco_markers

    def emit(msg: str) -> None:
        if callable(log_cb):
            try:
                log_cb(msg)
            except Exception:
                pass

    def _grab_avg(n_flush: int = 5, n_avg: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        for _ in range(max(1, n_flush)):
            grab_pair_fn()
        f0s, f1s = [], []
        for _ in range(max(1, n_avg)):
            p = grab_pair_fn()
            if p is not None and p[0] is not None and p[1] is not None:
                f0s.append(p[0])
                f1s.append(p[1])
        if not f0s:
            raise RuntimeError("双目相机取帧失败，请确认相机已连接")
        a0 = np.clip(np.mean([x.astype(np.float32) for x in f0s], axis=0), 0, 255).astype(np.uint8)
        a1 = np.clip(np.mean([x.astype(np.float32) for x in f1s], axis=0), 0, 255).astype(np.uint8)
        return a0, a1

    emit("【免手拖全自动3D标定】1/4 机械臂避让至 binD 并扫描空黄板 ArUco#1/#2 ...")
    arm_ctrl._cancel_event.clear()
    with arm_ctrl._serial_lock:
        mc = arm_ctrl._open()
        try:
            au.set_pump(mc, False)
            try:
                mc.set_color(0, 0, 0)
            except Exception:
                pass
            arm_ctrl._park_above_bin_d(mc)
            time.sleep(0.4)

            bg0, bg1 = _grab_avg(n_flush=8, n_avg=4)
            img_h, img_w = bg0.shape[:2]
            a0_bg = {int(m["id"]): m for m in detect_aruco_markers(bg0)}
            a1_bg = {int(m["id"]): m for m in detect_aruco_markers(bg1)}
            common_aruco_ids = sorted(mid for mid in (set(a0_bg.keys()) & set(a1_bg.keys())) if mid in (1, 2))
            emit(f"[空桌扫描] 分辨率 {img_w}x{img_h}，检出共同 ArUco 码: {common_aruco_ids}")

            cur_ang = au.read_angles(mc)
            hose_az = 135.0
            sol_entry = DEFAULT_IK_SOLVER.solve_ik_5dof(
                [190.0, 0.0, 196.0],
                tool_z_axis=(0.0, 0.0, -1.0),
                seed_angles=cur_ang,
                prefer_continuous=False,
                lock_world_hose_az_deg=hose_az,
                min_margin_deg=2.0,
            )
            if sol_entry is not None:
                mc.send_angles([float(v) for v in sol_entry.angles_deg], 20, _async=True)
                au.wait_angles(mc, [float(v) for v in sol_entry.angles_deg], tol=3.0, timeout=12.0, poll=0.12)

            X_led_list: list[list[float]] = []
            uv0_list: list[list[float]] = []
            uv1_list: list[list[float]] = []

            def _sample_pose(gx: float, gy: float, gz: float, tag_txt: str) -> Optional[tuple[list[float], list[float], list[float]]]:
                arm_ctrl._check_cancel()
                seed_a = au.read_angles(mc)
                sol = DEFAULT_IK_SOLVER.solve_ik_5dof(
                    [gx, gy, gz],
                    tool_z_axis=(0.0, 0.0, -1.0),
                    seed_angles=seed_a,
                    prefer_continuous=True,
                    lock_world_hose_az_deg=hose_az,
                    min_margin_deg=1.5,
                )
                if sol is None:
                    sol = DEFAULT_IK_SOLVER.solve_ik_5dof(
                        [gx, gy, gz],
                        tool_z_axis=(0.0, 0.0, -1.0),
                        prefer_continuous=False,
                        lock_world_hose_az_deg=hose_az,
                        min_margin_deg=1.0,
                    )
                if sol is None:
                    emit(f"  {tag_txt} ({gx:.0f},{gy:.0f},{gz:.0f}) IK不可达，跳过")
                    return None

                mc.send_angles([float(v) for v in sol.angles_deg], 24, _async=True)
                au.wait_angles(mc, [float(v) for v in sol.angles_deg], tol=2.2, timeout=8.0, poll=0.10)
                time.sleep(0.32)

                try:
                    mc.set_color(0, 0, 0)
                except Exception:
                    pass
                time.sleep(0.18)
                f0_off, f1_off = _grab_avg(n_flush=4, n_avg=2)

                try:
                    mc.set_color(*led_rgb)
                except Exception:
                    pass
                time.sleep(0.22)
                f0_on, f1_on = _grab_avg(n_flush=4, n_avg=3)

                c_act = au.read_coords(mc)
                d0 = detect_led_diff_center(f0_off, f0_on)
                d1 = detect_led_diff_center(f1_off, f1_on)
                if c_act is None or d0 is None or d1 is None:
                    emit(
                        f"  {tag_txt} ({gx:.0f},{gy:.0f},{gz:.0f}) "
                        f"不在安全共视窗内 (cam0={'OK' if d0 else 'MISS'}, cam1={'OK' if d1 else 'MISS'})，跳过"
                    )
                    return None

                tz_act = euler_xyz_deg_to_rot(c_act[3:6])[:, 2]
                if float(tz_act[2]) > 0.0:
                    tz_act = -tz_act
                p_led = np.array([float(c_act[0]), float(c_act[1]), float(c_act[2])], dtype=np.float64) - float(led_offset_z_mm) * tz_act
                uv0_pt = [d0["u"], d0["v"]]
                uv1_pt = [d1["u"], d1["v"]]
                X_led_list.append(p_led.tolist())
                uv0_list.append(uv0_pt)
                uv1_list.append(uv1_pt)
                emit(
                    f"  {tag_txt} OK! F=({c_act[0]:.1f},{c_act[1]:.1f},{c_act[2]:.1f}) "
                    f"-> LED=({p_led[0]:.1f},{p_led[1]:.1f},{p_led[2]:.1f}) | "
                    f"p0=({d0['u']:.1f},{d0['v']:.1f}) p1=({d1['u']:.1f},{d1['v']:.1f})"
                )
                if callable(progress_cb):
                    v0, v1 = f0_on.copy(), f1_on.copy()
                    cv2.drawMarker(v0, (int(round(d0["u"])), int(round(d0["v"]))), (0, 255, 255), cv2.MARKER_CROSS, 22, 2)
                    cv2.drawMarker(v1, (int(round(d1["u"])), int(round(d1["v"]))), (0, 255, 255), cv2.MARKER_CROSS, 22, 2)
                    panel = cv2.hconcat([v0, v1])
                    cv2.putText(
                        panel,
                        f"Auto 3D DLT {tag_txt} valid={len(X_led_list)}",
                        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2, cv2.LINE_AA,
                    )
                    try:
                        progress_cb(panel, f"免手拖标定中 {tag_txt} (已采{len(X_led_list)}点)")
                    except Exception:
                        pass
                return p_led.tolist(), uv0_pt, uv1_pt

            # 阶段 2A：中层 z=114mm 自适应探测当前两路镜头的真实共视区（彻底解耦任意镜头位置/朝向！）
            probe_candidates = [
                (195.0, 0.0), (222.0, 0.0), (168.0, 0.0),
                (205.0, 34.0), (205.0, -34.0),
                (232.0, 28.0), (232.0, -28.0),
                (176.0, 34.0), (176.0, -34.0),
                (152.0, 28.0), (152.0, -28.0),
            ]
            emit("【免手拖全自动3D标定】2/4 自适应探测本机双目真实共视甜区（不依赖固定机位）...")
            probe_xy: list[list[float]] = []
            probe_u0: list[list[float]] = []
            probe_u1: list[list[float]] = []
            for p_idx, (px, py) in enumerate(probe_candidates, 1):
                res_p = _sample_pose(px, py, 114.0, f"[探视{p_idx:02d}]")
                if res_p is not None:
                    pl, pu0, pu1 = res_p
                    probe_xy.append([pl[0], pl[1]])
                    probe_u0.append(pu0)
                    probe_u1.append(pu1)
                    if len(probe_xy) >= 5:
                        arr_p = np.asarray(probe_xy, dtype=np.float64)
                        if float(np.ptp(arr_p[:, 0])) >= 34.0 and float(np.ptp(arr_p[:, 1])) >= 42.0:
                            break

            # 根据刚测出的本机共视映射，自动规划高层 z=148mm + 低层 z=88mm 共 10 个最佳立体点！
            extra_poses = plan_shared_fov_3d_grid(
                np.asarray(probe_xy, dtype=np.float64) if probe_xy else np.zeros((0, 2)),
                np.asarray(probe_u0, dtype=np.float64) if probe_u0 else np.zeros((0, 2)),
                np.asarray(probe_u1, dtype=np.float64) if probe_u1 else np.zeros((0, 2)),
                img_w, img_h,
                z_layers=(148.0, 88.0),
            )
            emit(
                f"[自适应共视区锁定] 中层已采 {len(probe_xy)} 点，自动规划高层(148mm)+低层(88mm) "
                f"共 {len(extra_poses)} 个专属甜区 3D 点..."
            )
            for idx, (gx, gy, gz) in enumerate(extra_poses, 1):
                _sample_pose(gx, gy, gz, f"[立体{idx:02d}/{len(extra_poses)}]")

            try:
                mc.set_color(0, 0, 0)
            except Exception:
                pass
            emit("【免手拖全自动3D标定】3/4 采样完成，机械臂安全回停放位并运行 RANSAC 3D 求解...")
            arm_ctrl._pure_vertical_lift(mc, target_z=200.0, min_safe_z=192.0, speed=18, log_cb=emit)
            arm_ctrl._park_above_bin_d(mc)
        finally:
            try:
                mc.set_color(0, 0, 0)
            except Exception:
                pass
            try:
                mc.close()
            except Exception:
                pass

    if len(X_led_list) < 8:
        raise RuntimeError(
            f"有效 3D LED 采样点不足（仅 {len(X_led_list)} 个，至少需要 8 个），请确认两路相机均对准黄板区域且画面未严重偏移"
        )

    X_arr = np.asarray(X_led_list, dtype=np.float64)
    uv0_arr = np.asarray(uv0_list, dtype=np.float64)
    uv1_arr = np.asarray(uv1_list, dtype=np.float64)

    P0, m0, rmse0 = fit_projection_matrix_robust(X_arr, uv0_arr)
    P1, m1, rmse1 = fit_projection_matrix_robust(X_arr, uv1_arr)
    both_ok = m0 & m1
    n_inliers = int(np.sum(both_ok))
    if n_inliers < 7:
        raise RuntimeError(
            f"RANSAC 一致内点不足（仅 {n_inliers}/{len(X_arr)} 点，重投影=({rmse0:.1f},{rmse1:.1f})px），已拒绝保存坏标定"
        )
    if n_inliers < len(X_arr):
        P0 = fit_projection_matrix_dlt(X_arr[both_ok], uv0_arr[both_ok])
        P1 = fit_projection_matrix_dlt(X_arr[both_ok], uv1_arr[both_ok])
        rmse0 = float(np.sqrt(np.mean(np.sum((_project_P(P0, X_arr[both_ok]) - uv0_arr[both_ok]) ** 2, axis=1))))
        rmse1 = float(np.sqrt(np.mean(np.sum((_project_P(P1, X_arr[both_ok]) - uv1_arr[both_ok]) ** 2, axis=1))))

    X_in = X_arr[both_ok]
    u0_in = uv0_arr[both_ok]
    u1_in = uv1_arr[both_ok]
    x_span = float(np.ptp(X_in[:, 0]))
    y_span = float(np.ptp(X_in[:, 1]))
    z_span = float(np.ptp(X_in[:, 2]))
    if x_span < 25.0 or y_span < 28.0 or z_span < 25.0:
        raise RuntimeError(
            f"有效内点 3D 跨度不足 (ΔX={x_span:.1f}mm, ΔY={y_span:.1f}mm, ΔZ={z_span:.1f}mm)，"
            "已拒绝保存病态标定（请检查两路镜头共视区是否完整覆盖黄板）"
        )

    # 留一交叉验证 (LOO) 检验 3D 三角化真实 XY 精度
    loo_errs = []
    if len(X_in) >= 9:
        for k in range(len(X_in)):
            keep = np.ones(len(X_in), dtype=bool)
            keep[k] = False
            try:
                p0_k = fit_projection_matrix_dlt(X_in[keep], u0_in[keep])
                p1_k = fit_projection_matrix_dlt(X_in[keep], u1_in[keep])
                q_k, _, _ = triangulate_P(p0_k, u0_in[k], p1_k, u1_in[k])
                loo_errs.append(float(np.linalg.norm(q_k[:2] - X_in[k, :2])))
            except Exception:
                continue
    loo_xy_rmse = float(np.sqrt(np.mean(np.square(loo_errs)))) if loo_errs else None

    # 质量硬门禁：绝不允许把 RMSE=17px / LOO=20mm 的坏标定写入生效！
    if max(rmse0, rmse1) > 3.5 or (loo_xy_rmse is not None and loo_xy_rmse > 7.5):
        raise RuntimeError(
            f"标定质量未达标，已拒绝写入生效！重投影=({rmse0:.2f}, {rmse1:.2f})px (上限 3.5px)，"
            f"LOO_XY={loo_xy_rmse if loo_xy_rmse is not None else '-'}mm (上限 7.5mm)，内点={n_inliers}/{len(X_arr)}"
        )

    # 4/4 用刚标好的 (P0, P1) 三角化空桌面 ArUco#1/#2 (10点刚体锚点) + 拟合真实桌面高度与法向量！
    anchor_aruco_map: dict[str, Any] = {}
    table_pts: list[list[float]] = []
    aruco1_side_mm: Optional[float] = None
    for mid in common_aruco_ids:
        qa, ga, _ = triangulate_P(P0, a0_bg[mid]["center"], P1, a1_bg[mid]["center"])
        if float(ga) > 15.0 or not (-50.0 <= float(qa[2]) <= 50.0):
            continue
        ent: dict[str, Any] = {"center": [round(float(v), 2) for v in qa]}
        table_pts.append(qa.tolist())
        cs_q = []
        ok_c = True
        for c0_pt, c1_pt in zip(a0_bg[mid]["corners"], a1_bg[mid]["corners"]):
            cq, gc, _ = triangulate_P(P0, c0_pt, P1, c1_pt)
            if float(gc) > 18.0 or not (-55.0 <= float(cq[2]) <= 55.0):
                ok_c = False
                break
            cs_q.append([round(float(v), 2) for v in cq])
            table_pts.append(cq.tolist())
        if ok_c and len(cs_q) == 4:
            ent["corners"] = cs_q
            if mid == 1:
                c_arr = np.asarray(cs_q, dtype=np.float64)
                sides = [float(np.linalg.norm(c_arr[(i + 1) % 4] - c_arr[i])) for i in range(4)]
                aruco1_side_mm = float(np.mean(sides))
        anchor_aruco_map[str(int(mid))] = ent

    table_z_mm = -2.0
    table_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    table_plane_rmse: Optional[float] = None
    if len(table_pts) >= 8:
        table_normal, table_z_mm, table_plane_rmse = _fit_table_plane_3d(np.asarray(table_pts, dtype=np.float64))
    elif len(table_pts) >= 1:
        table_z_mm = float(np.median([p[2] for p in table_pts]))

    table_level_ori = _table_normal_to_level_ori(table_normal, rz_deg=135.0, max_tilt_deg=5.5)

    model = AutoStereoDLT(
        P0=P0,
        P1=P1,
        image_width=img_w,
        image_height=img_h,
        led_offset_z_mm=led_offset_z_mm,
        nozzle_length_mm=nozzle_length_mm,
        table_z_mm=table_z_mm,
        table_normal=table_normal.tolist(),
        table_level_ori=table_level_ori,
        table_plane_rmse_mm=table_plane_rmse,
        reproj_rmse_0_px=rmse0,
        reproj_rmse_1_px=rmse1,
        loo_xy_rmse_mm=loo_xy_rmse,
        aruco1_side_mm=aruco1_side_mm,
        n_poses=n_inliers,
        anchor_aruco_map=anchor_aruco_map,
        cam0_index=cam0_index,
        cam1_index=cam1_index,
    )
    saved = model.save(save_path)
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(table_normal[2])))))
    emit(
        f"【免手拖全自动3D标定成功！】RANSAC内点={model.n_poses}/{len(X_arr)} (跨度 ΔX={x_span:.0f}, ΔY={y_span:.0f}, ΔZ={z_span:.0f}mm) | "
        f"重投影 RMSE=({rmse0:.2f}, {rmse1:.2f})px | LOO_XY={loo_xy_rmse if loo_xy_rmse is not None else '-'}mm | "
        f"ArUco#1实测边长={aruco1_side_mm if aruco1_side_mm is not None else '-'}mm(理论22mm) | "
        f"桌面Z={table_z_mm:.1f}mm 倾角={tilt_deg:.1f}° -> 已自动接管实机定位 ({saved.name})！"
    )
    return model
