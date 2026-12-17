# -*- coding: utf-8 -*-
"""全空间三维/二维坐标与末端倾角偏心联合补偿模块 + 交互式 4 点标定 GUI。

解决真机抓取中三个核心几何误差源：
  1. 双目模型外推畸变（dual_cam0/1.json 在 z_ref≈136.5mm 标定，外推到桌面/物块 z≈0~40mm 时存在随 (x,y,z) 变化的系统偏移）；
  2. 吸嘴偏心与 3D 腕部倾角杠杆臂误差（法兰到吸嘴尖端长 L≈55mm，调平改倾角 Δn 时吸嘴尖端水平位移 -L·Δn）；
  3. 关节旷量 / 软管牵拉导致的开环 XY 残差（若标定样本记录了悬停 25 点 LED 的真实 3D 中心，则可在视觉调平后顺带完成闭环 XY 微调）。

独立运行方式（也可直接从演示 GUI 顶部按钮打开）：
    python -m integration.spatial_comp --cam0 1 --cam1 0
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from control.calibration import CameraModel, detect_aruco_markers
from control.stereo import triangulate
from vision.blocks import detect as detect_blocks, load_profile

from .led_tilt_probe import (
    REPO_ROOT,
    _open_cam,
    _wrap_deg,
    calibrate_high_z_tilt_ref,
    detect_camera_order_from_frames,
    fast_visual_level_arm,
    load_high_z_tilt_ref,
)

DEFAULT_COMP_PATH = REPO_ROOT / "integration" / "outputs" / "spatial_comp.json"
DEFAULT_TOOL_PATH = REPO_ROOT / "control" / "data" / "tool_xy.json"


# ------------------------------------------------------------------ 1. 数学模型
def _nozzle_tip_offset_xy(ori: Optional[Sequence[float]], nozzle_length_mm: float) -> np.ndarray:
    """给定法兰欧拉姿态 ori=(rx,ry,rz) 与吸嘴长度 L，计算吸嘴尖端相对法兰中心的水平偏移 L*R(ori)[:2,2]。"""
    if ori is None or len(ori) < 3 or abs(float(nozzle_length_mm)) < 1e-6:
        return np.zeros(2, dtype=np.float64)
    from .ik_solver import euler_xyz_deg_to_rot

    R = euler_xyz_deg_to_rot(ori)
    return float(nozzle_length_mm) * R[:2, 2].astype(np.float64)


class SpatialCompensationModel:
    """全空间坐标补偿模型：支持单点 tool_xy、平面 2D 仿射、多高度 3D 仿射 + 3D 倾角杠杆臂 + LED 闭环 XY 目标。"""

    def __init__(
        self,
        *,
        mode: str = "tool_xy_fallback",
        A: Optional[np.ndarray] = None,
        b: Optional[np.ndarray] = None,
        led_A: Optional[np.ndarray] = None,
        led_b: Optional[np.ndarray] = None,
        ref_ori: Optional[Sequence[float]] = None,
        ref_normal: Optional[Sequence[float]] = None,
        nozzle_length_mm: float = 80.0,
        tip_space: bool = False,
        tool_dx: float = 0.0,
        tool_dy: float = 0.0,
        samples: Optional[list[dict[str, Any]]] = None,
        loo_mean_mm: Optional[float] = None,
        loo_max_mm: Optional[float] = None,
        train_rmse_mm: Optional[float] = None,
        board_z_model: Optional[dict[str, Any]] = None,
        tilt_ff_model: Optional[dict[str, Any]] = None,
        anchor_aruco_map: Optional[dict[str, Any]] = None,
        source_path: Optional[str] = None,
    ):
        self.mode = mode  # "affine_3d" | "affine_2d" | "tool_xy_fallback"
        self.A = None if A is None else np.asarray(A, dtype=np.float64)
        self.b = None if b is None else np.asarray(b, dtype=np.float64)
        self.led_A = None if led_A is None else np.asarray(led_A, dtype=np.float64)
        self.led_b = None if led_b is None else np.asarray(led_b, dtype=np.float64)
        self.ref_ori = [float(v) for v in (ref_ori or [177.55, -3.17, 149.67])]
        rn = np.asarray(ref_normal if ref_normal is not None else [0.0, 0.0, 1.0], dtype=np.float64)
        rn /= max(1e-12, float(np.linalg.norm(rn)))
        self.ref_normal = rn
        self.nozzle_length_mm = float(nozzle_length_mm)
        self.tip_space = bool(tip_space)
        self.tool_dx = float(tool_dx)
        self.tool_dy = float(tool_dy)
        self.samples = list(samples or [])
        self.loo_mean_mm = loo_mean_mm
        self.loo_max_mm = loo_max_mm
        self.train_rmse_mm = train_rmse_mm
        self.board_z_model = dict(board_z_model) if isinstance(board_z_model, dict) else None
        self.tilt_ff_model = dict(tilt_ff_model) if isinstance(tilt_ff_model, dict) else None
        self.anchor_aruco_map = dict(anchor_aruco_map) if isinstance(anchor_aruco_map, dict) else None
        self.source_path = source_path

    # ---- 加载 / 保存 ----
    @classmethod
    def load_default(
        cls,
        comp_path: str | Path = DEFAULT_COMP_PATH,
        tool_path: str | Path = DEFAULT_TOOL_PATH,
    ) -> "SpatialCompensationModel":
        cp = Path(comp_path)
        if not cp.is_absolute():
            cp = REPO_ROOT / cp
        if cp.exists():
            try:
                return cls.load(cp)
            except Exception:
                pass
        return cls.from_tool_xy(tool_path)

    @classmethod
    def from_tool_xy(cls, tool_path: str | Path = DEFAULT_TOOL_PATH) -> "SpatialCompensationModel":
        tp = Path(tool_path)
        if not tp.is_absolute():
            tp = REPO_ROOT / tp
        dx, dy, ori = 0.0, 0.0, [177.55, -3.17, 149.67]
        if tp.exists():
            data = json.loads(tp.read_text(encoding="utf-8"))
            dx = float(data.get("dx", 0.0))
            dy = float(data.get("dy", 0.0))
            ori = [float(v) for v in (data.get("orientation") or ori)]
        return cls(
            mode="tool_xy_fallback",
            A=np.eye(2, dtype=np.float64),
            b=np.array([-dx, -dy], dtype=np.float64),
            ref_ori=ori,
            ref_normal=[0.0, 0.0, 1.0],
            nozzle_length_mm=55.0,
            tool_dx=dx,
            tool_dy=dy,
            source_path=str(tp),
        )

    @classmethod
    def load(cls, path: str | Path) -> "SpatialCompensationModel":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            mode=str(data.get("mode", "affine_2d")),
            A=np.asarray(data["A"], dtype=np.float64) if data.get("A") is not None else None,
            b=np.asarray(data["b"], dtype=np.float64) if data.get("b") is not None else None,
            led_A=np.asarray(data["led_A"], dtype=np.float64) if data.get("led_A") is not None else None,
            led_b=np.asarray(data["led_b"], dtype=np.float64) if data.get("led_b") is not None else None,
            ref_ori=data.get("ref_ori"),
            ref_normal=data.get("ref_normal"),
            nozzle_length_mm=float(data.get("nozzle_length_mm", 80.0)),
            tip_space=bool(data.get("tip_space", False)),
            tool_dx=float(data.get("tool_dx", 0.0)),
            tool_dy=float(data.get("tool_dy", 0.0)),
            samples=data.get("samples", []),
            loo_mean_mm=data.get("loo_mean_mm"),
            loo_max_mm=data.get("loo_max_mm"),
            train_rmse_mm=data.get("train_rmse_mm"),
            board_z_model=data.get("board_z_model"),
            tilt_ff_model=data.get("tilt_ff_model"),
            anchor_aruco_map=data.get("anchor_aruco_map"),
            source_path=str(p),
        )

    def save(self, path: str | Path = DEFAULT_COMP_PATH) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": self.mode,
            "A": self.A.tolist() if self.A is not None else None,
            "b": self.b.tolist() if self.b is not None else None,
            "led_A": self.led_A.tolist() if self.led_A is not None else None,
            "led_b": self.led_b.tolist() if self.led_b is not None else None,
            "ref_ori": [round(float(v), 3) for v in self.ref_ori],
            "ref_normal": [round(float(v), 5) for v in self.ref_normal.tolist()],
            "nozzle_length_mm": round(self.nozzle_length_mm, 2),
            "tip_space": bool(self.tip_space),
            "tool_dx": round(self.tool_dx, 3),
            "tool_dy": round(self.tool_dy, 3),
            "n_samples": len(self.samples),
            "loo_mean_mm": None if self.loo_mean_mm is None else round(float(self.loo_mean_mm), 3),
            "loo_max_mm": None if self.loo_max_mm is None else round(float(self.loo_max_mm), 3),
            "train_rmse_mm": None if self.train_rmse_mm is None else round(float(self.train_rmse_mm), 3),
            "board_z_model": self.board_z_model,
            "tilt_ff_model": self.tilt_ff_model,
            "anchor_aruco_map": self.anchor_aruco_map,
            "samples": self.samples,
        }
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.source_path = str(p)
        return p

    # ---- 拟合 ----
    @staticmethod
    def _solve_affine(X: np.ndarray, Y: np.ndarray, ridge_last: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """最小二乘求解 Y = X @ A.T + b（支持对 Z 列加轻微岭正则防过拟合）。"""
        n, d = X.shape
        X_aug = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
        reg = np.zeros((d + 1, d + 1), dtype=np.float64)
        if ridge_last > 0.0 and d >= 3:
            reg[2, 2] = float(ridge_last)
        # 微小数值稳定项（不惩罚截距）
        for i in range(d):
            reg[i, i] += 1e-6
        W = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ Y)  # (d+1, 2)
        A = W[:d, :].T  # (2, d)
        b = W[d, :]     # (2,)
        return A, b

    @classmethod
    def fit_from_samples(
        cls,
        samples: list[dict[str, Any]],
        *,
        nozzle_length_mm: float = 80.0,
        allow_3d: bool = True,
        use_tip_space: bool = True,
    ) -> "SpatialCompensationModel":
        """根据多点标定样本拟合全空间 2D/3D 仿射补偿模型 + 留一交叉验证误差。

        当 use_tip_space=True 时（默认）：自动用吸嘴长 L 与每条样本手拖时的真实姿态 ori
        把法兰坐标换算为真实吸嘴尖端落点 p_tip = flange_xy + L * R(ori)[:2, 2]，
        彻底消除标定手拖时腕部偏斜引入的“系统性右前方偏置”！
        """
        n = len(samples)
        if n < 1:
            raise ValueError("至少需要 1 个标定样本")

        Q = np.asarray([s["q_xyz"][:3] for s in samples], dtype=np.float64)
        F_raw = np.asarray([s["flange_xy"][:2] for s in samples], dtype=np.float64)
        if use_tip_space:
            F = np.asarray(
                [F_raw[i] + _nozzle_tip_offset_xy(samples[i].get("ori"), nozzle_length_mm) for i in range(n)],
                dtype=np.float64,
            )
        else:
            F = F_raw

        oris = [s["ori"] for s in samples if s.get("ori") and len(s["ori"]) == 3]
        if oris:
            # 保留实采平均 rz，rx/ry 归正到干净竖直 (179°, 0°)，避免把歪手拖均值带入每次进场
            rz_rad = [math.radians(float(o[2])) for o in oris]
            mean_rz = math.degrees(math.atan2(float(np.mean(np.sin(rz_rad))), float(np.mean(np.cos(rz_rad)))))
            ref_ori = [179.0, 0.0, round(mean_rz, 2)] if use_tip_space else [float(np.mean([o[i] for o in oris])) for i in range(3)]
        else:
            ref_ori = [179.0, 0.0, 140.0]

        normals = [np.asarray(s["normal"], dtype=np.float64) for s in samples if s.get("normal") and len(s["normal"]) == 3]
        if normals:
            rn = np.mean(normals, axis=0)
            rn /= max(1e-12, float(np.linalg.norm(rn)))
        else:
            rn = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        z_std = float(np.std(Q[:, 2])) if n >= 2 else 0.0
        z_span = float(np.ptp(Q[:, 2])) if n >= 2 else 0.0
        use_3d = bool(allow_3d and n >= 5 and (z_std >= 8.0 or z_span >= 15.0))

        if n < 3:
            mode = "tool_xy_fallback"
            mean_diff = np.mean(Q[:, :2] - F, axis=0)
            A = np.eye(2, dtype=np.float64)
            b = -mean_diff
            preds = Q[:, :2] + b
            loo_errs = []
        else:
            if use_3d:
                mode = "affine_3d"
                X = Q[:, :3]
                ridge_z = 2.0  # 轻微岭正则保数值稳定，同时不压扁真实 2 层叠块的高度视差梯度
            else:
                mode = "affine_2d"
                X = Q[:, :2]
                ridge_z = 0.0
            A, b = cls._solve_affine(X, F, ridge_last=ridge_z)
            preds = (X @ A.T) + b

            # 留一交叉验证 (LOO)
            min_loo_n = 5 if use_3d else 4
            loo_errs = []
            if n >= min_loo_n:
                for i in range(n):
                    mask = np.ones(n, dtype=bool)
                    mask[i] = False
                    Ai, bi = cls._solve_affine(X[mask], F[mask], ridge_last=ridge_z)
                    pi = Ai @ X[i] + bi
                    loo_errs.append(float(np.linalg.norm(pi - F[i])))

        train_errs = np.linalg.norm(preds - F, axis=1)
        train_rmse = float(np.sqrt(np.mean(train_errs ** 2)))
        loo_mean = float(np.mean(loo_errs)) if loo_errs else None
        loo_max = float(np.max(loo_errs)) if loo_errs else None

        # 如果样本里带悬停 LED 3D 中心，同步拟合 Q -> 期望悬停 LED_xy 映射（用于闭环视觉 XY 微调）
        led_samples = [s for s in samples if s.get("led_xyz") and len(s["led_xyz"]) >= 2]
        led_A, led_b = None, None
        if len(led_samples) >= 3:
            Ql = np.asarray([s["q_xyz"][:3] for s in led_samples], dtype=np.float64)
            Ll = np.asarray([s["led_xyz"][:2] for s in led_samples], dtype=np.float64)
            Xl = Ql[:, :3] if (use_3d and len(led_samples) >= 5) else Ql[:, :2]
            led_A, led_b = cls._solve_affine(Xl, Ll, ridge_last=(25.0 if Xl.shape[1] == 3 else 0.0))

        mean_offset = np.mean(Q[:, :2] - F, axis=0)
        return cls(
            mode=mode,
            A=A,
            b=b,
            led_A=led_A,
            led_b=led_b,
            ref_ori=ref_ori,
            ref_normal=rn,
            nozzle_length_mm=nozzle_length_mm,
            tip_space=bool(use_tip_space),
            tool_dx=float(mean_offset[0]),
            tool_dy=float(mean_offset[1]),
            samples=samples,
            loo_mean_mm=loo_mean,
            loo_max_mm=loo_max,
            train_rmse_mm=train_rmse,
        )

    def get_aruco1_anchor_q(self) -> Optional[list[float]]:
        """返回标定时记录的左上角 ArUco#1 3D 基准坐标，用于实时扣除相机支架漂移。"""
        amap = self.get_aruco_anchor_map()
        if 1 in amap and amap[1].get("center"):
            return [float(v) for v in amap[1]["center"][:3]]
        for s in reversed(self.samples):
            if not s.get("synthetic_prior") and str(s.get("label", "")) == "ArUco#1" and s.get("q_xyz"):
                return [float(v) for v in s["q_xyz"][:3]]
        return None

    def get_aruco_anchor_map(self) -> dict[int, dict[str, Any]]:
        """返回标定时记录的固定桌面 ArUco 码 3D 刚体锚点表 {id: {center, corners}}（支持 ArUco#1 和 ArUco#2）。"""
        out: dict[int, dict[str, Any]] = {}
        # 1) 从标定样本自动提取 ArUco#1 / ArUco#2 的中心与 4 个规范序角点（兼容旧版 spatial_comp.json！）
        for s in self.samples:
            if s.get("synthetic_prior"):
                continue
            lbl = str(s.get("label", ""))
            if lbl.startswith("ArUco#") and s.get("q_xyz"):
                try:
                    mid = int(lbl.split("#", 1)[1].split("_", 1)[0])
                except Exception:
                    continue
                entry: dict[str, Any] = {"center": [float(v) for v in s["q_xyz"][:3]]}
                cq = s.get("corners_q")
                if isinstance(cq, list) and len(cq) == 4:
                    entry["corners"] = [[float(v) for v in c[:3]] for c in cq]
                out[mid] = entry
        # 2) 若保存了显式双码刚体锚点表 anchor_aruco_map，合并补全（例如未手拖的 ArUco#2 也可参与 160mm 大对角线刚体锁定！）
        if isinstance(self.anchor_aruco_map, dict):
            for k, v in self.anchor_aruco_map.items():
                if not isinstance(v, dict) or not v.get("center"):
                    continue
                try:
                    mid = int(k)
                except Exception:
                    continue
                entry = {"center": [float(x) for x in v["center"][:3]]}
                if isinstance(v.get("corners"), list) and len(v["corners"]) == 4:
                    entry["corners"] = [[float(x) for x in c[:3]] for c in v["corners"]]
                if mid not in out or ("corners" in entry and "corners" not in out[mid]):
                    out[mid] = entry
        return out

    @staticmethod
    def _fit_kabsch_3d(
        pts_now: np.ndarray,
        pts_ref: np.ndarray,
    ) -> Optional[tuple[np.ndarray, np.ndarray, float, float]]:
        """3D 刚体 Kabsch SVD 求解 R, t 使得 R @ p_now + t ≈ p_ref，返回 (R, t, rot_deg, rmse_mm)。"""
        if pts_now.shape != pts_ref.shape or pts_now.shape[0] < 3 or pts_now.shape[1] != 3:
            return None
        mu_now = np.mean(pts_now, axis=0)
        mu_ref = np.mean(pts_ref, axis=0)
        X = pts_now - mu_now
        Y = pts_ref - mu_ref
        H = X.T @ Y
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if float(np.linalg.det(R)) < 0.0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T
        t = mu_ref - R @ mu_now
        pred = (pts_now @ R.T) + t
        rmse = float(np.sqrt(np.mean(np.sum((pred - pts_ref) ** 2, axis=1))))
        tr = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) * 0.5))
        rot_deg = math.degrees(math.acos(tr))
        return R, t, rot_deg, rmse

    @staticmethod
    def _fit_kabsch_2d_xy(
        pts_now: np.ndarray,
        pts_ref: np.ndarray,
    ) -> Optional[tuple[np.ndarray, np.ndarray, float, float]]:
        """2D-XY 平面刚体 SVD 求解 R2, t2（仅解水平面偏航角 yaw + 平移，彻底隔绝单小码 1mm Z噪声放大成 7° 假俯仰！）。"""
        if pts_now.shape != pts_ref.shape or pts_now.shape[0] < 3 or pts_now.shape[1] < 2:
            return None
        p_now = pts_now[:, :2]
        p_ref = pts_ref[:, :2]
        mu_now = np.mean(p_now, axis=0)
        mu_ref = np.mean(p_ref, axis=0)
        H = (p_now - mu_now).T @ (p_ref - mu_ref)
        U, _, Vt = np.linalg.svd(H)
        R2 = Vt.T @ U.T
        if float(np.linalg.det(R2)) < 0.0:
            Vt[-1, :] *= -1.0
            R2 = Vt.T @ U.T
        t2 = mu_ref - R2 @ mu_now
        pred = (p_now @ R2.T) + t2
        rmse_xy = float(np.sqrt(np.mean(np.sum((pred - p_ref) ** 2, axis=1))))
        yaw_deg = math.degrees(math.atan2(float(R2[1, 0]), float(R2[0, 0])))
        return R2, t2, abs(yaw_deg), rmse_xy

    def apply_aruco_rigid_drift(
        self,
        q_xyz: Sequence[float],
        current_aruco1_q: Optional[Sequence[float]] = None,
        *,
        current_aruco_map: Optional[dict[Any, Any]] = None,
        max_drift_mm: float = 120.0,
        max_rot_deg: float = 25.0,
    ) -> tuple[list[float], Optional[list[float]], dict[str, Any]]:
        """用固定桌面 ArUco#1/#2 3D 角点消除相机碰撞/旋转漂移（严格防小码 Z 噪声放大）：

        - 双码 (ArUco#1 + ArUco#2, 10点跨160mm)：完整 3D Kabsch（旋转+俯仰+平移），精度 < 0.5mm；
        - 单码含4角点 (ArUco#1, 5点)：仅用 2D-XY 水平旋转 + 3D 平移（绝不用 18mm 小码 Z 噪声反算俯仰角！）；
        - 仅单中心：回退为 3D 平移纠偏。
        """
        q_in = [float(q_xyz[0]), float(q_xyz[1]), float(q_xyz[2]) if len(q_xyz) >= 3 else 0.0]
        ref_map = self.get_aruco_anchor_map()

        # 规范化当前帧 ArUco 锚点表
        cur_map: dict[int, dict[str, Any]] = {}
        if isinstance(current_aruco_map, dict):
            for k, v in current_aruco_map.items():
                if not isinstance(v, dict) or not v.get("center"):
                    continue
                try:
                    mid = int(k)
                except Exception:
                    continue
                cur_map[mid] = v
        if 1 not in cur_map and current_aruco1_q is not None and len(current_aruco1_q) >= 3:
            cur_map[1] = {"center": [float(v) for v in current_aruco1_q[:3]]}

        # 收集所有匹配上的 3D 对应点（中心 + 4 个规范序角点）
        pts_now_list: list[list[float]] = []
        pts_ref_list: list[list[float]] = []
        matched_ids: list[int] = []
        for mid in sorted(set(ref_map.keys()) & set(cur_map.keys())):
            r_ent = ref_map[mid]
            c_ent = cur_map[mid]
            if not (r_ent.get("center") and c_ent.get("center")):
                continue
            matched_ids.append(mid)
            pts_ref_list.append([float(v) for v in r_ent["center"][:3]])
            pts_now_list.append([float(v) for v in c_ent["center"][:3]])
            r_cs = r_ent.get("corners")
            c_cs = c_ent.get("corners")
            if isinstance(r_cs, list) and len(r_cs) == 4 and isinstance(c_cs, list) and len(c_cs) == 4:
                for rc, cc in zip(r_cs, c_cs):
                    pts_ref_list.append([float(v) for v in rc[:3]])
                    pts_now_list.append([float(v) for v in cc[:3]])

        if len(pts_now_list) >= 4:
            P_now = np.asarray(pts_now_list, dtype=np.float64)
            P_ref = np.asarray(pts_ref_list, dtype=np.float64)
            ctr_shift = float(np.linalg.norm(np.mean(P_now, axis=0) - np.mean(P_ref, axis=0)))
            # 若各码中心本身 XY 几乎未动（<1.8mm）且水平转角 <0.8°，说明相机根本没被撞偏，直接 0 纠偏防角点 Z 噪声注入！
            fit2_chk = self._fit_kabsch_2d_xy(P_now, P_ref)
            if fit2_chk is not None:
                _, _, yaw_chk, _ = fit2_chk
                ctr_xy_diffs = [
                    float(np.linalg.norm(np.asarray(cur_map[m]["center"][:2]) - np.asarray(ref_map[m]["center"][:2])))
                    for m in matched_ids
                ]
                if max(ctr_xy_diffs) < 1.8 and abs(yaw_chk) < 0.8:
                    return q_in, None, {"mode": "no_bump", "matched_ids": matched_ids, "rot_deg": round(yaw_chk, 2)}

            if len(matched_ids) >= 2:
                # 双码大基线：仅当 3D Kabsch 残差极低 (<=1.2mm) 且绕对角线滚转/俯仰 <=5° 时才启用全 3D 旋转，
                # 严防双码共线导致 4mm 角点 Z 噪声被放大成 15° 假翻滚、把二层物块平推 18mm！
                fit = self._fit_kabsch_3d(P_now, P_ref)
                if fit is not None:
                    R, t, rot_deg, rmse_mm = fit
                    tilt_out_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))
                    if (
                        rmse_mm <= 1.2
                        and tilt_out_deg <= 5.0
                        and rot_deg <= float(max_rot_deg)
                        and ctr_shift <= float(max_drift_mm)
                    ):
                        q_rest = (R @ np.asarray(q_in, dtype=np.float64) + t).tolist()
                        dq_eff = [q_in[i] - float(q_rest[i]) for i in range(3)]
                        meta = {
                            "mode": f"kabsch_3d({len(matched_ids)}码/{len(pts_now_list)}点)",
                            "matched_ids": matched_ids,
                            "n_points": len(pts_now_list),
                            "rot_deg": round(rot_deg, 2),
                            "rmse_mm": round(rmse_mm, 2),
                            "shift_mm": round(ctr_shift, 2),
                        }
                        return [float(v) for v in q_rest], dq_eff, meta
            # 兜底/默认：用全部匹配点做 2D-XY 水平偏航 + 3D 平移（100% 免疫角点 Z 噪声，160mm 基线偏航极稳！）
            if fit2_chk is not None:
                R2, t2, yaw_deg, rmse_xy = fit2_chk
                if rmse_xy <= 2.5 and yaw_deg <= float(max_rot_deg) and ctr_shift <= float(max_drift_mm):
                    q_xy_rest = (R2 @ np.asarray(q_in[:2], dtype=np.float64) + t2).tolist()
                    dz_ctr = float(np.mean(P_now[:, 2]) - np.mean(P_ref[:, 2]))
                    q_rest = [float(q_xy_rest[0]), float(q_xy_rest[1]), float(q_in[2] - dz_ctr)]
                    dq_eff = [q_in[i] - q_rest[i] for i in range(3)]
                    meta = {
                        "mode": f"yaw2d_trans3d({len(matched_ids)}码/{len(pts_now_list)}点)",
                        "matched_ids": matched_ids,
                        "n_points": len(pts_now_list),
                        "rot_deg": round(yaw_deg, 2),
                        "rmse_mm": round(rmse_xy, 2),
                        "shift_mm": round(ctr_shift, 2),
                    }
                    return q_rest, dq_eff, meta

        # 回退：纯 3D 平移纠偏（用 ArUco#1 中心）
        anchor = self.get_aruco1_anchor_q()
        c1 = cur_map.get(1, {}).get("center") if 1 in cur_map else current_aruco1_q
        if anchor is not None and c1 is not None and len(c1) >= 3:
            dq = [float(c1[i]) - anchor[i] for i in range(3)]
            shift = math.sqrt(dq[0] ** 2 + dq[1] ** 2 + dq[2] ** 2)
            if shift <= float(max_drift_mm):
                return [q_in[i] - dq[i] for i in range(3)], dq, {
                    "mode": "translation_only(ArUco#1)",
                    "matched_ids": [1],
                    "n_points": 1,
                    "rot_deg": 0.0,
                    "rmse_mm": 0.0,
                    "shift_mm": round(shift, 2),
                }
        return q_in, None, {"mode": "none"}

    def apply_aruco1_drift(
        self,
        q_xyz: Sequence[float],
        current_aruco1_q: Optional[Sequence[float]],
        *,
        current_aruco_map: Optional[dict[Any, Any]] = None,
        max_drift_mm: float = 120.0,
    ) -> tuple[list[float], Optional[list[float]]]:
        """兼容接口：优先使用 3D 刚体 Kabsch（旋转+平移），无角点时回退纯平移扣除支架漂移。"""
        q_rest, dq, _ = self.apply_aruco_rigid_drift(
            q_xyz, current_aruco1_q, current_aruco_map=current_aruco_map, max_drift_mm=max_drift_mm
        )
        return q_rest, dq

    # ---- 推理与补偿 ----
    def predict_flange_xy(
        self,
        q_xyz: Sequence[float],
        *,
        current_normal: Optional[Sequence[float]] = None,
        current_ori: Optional[Sequence[float]] = None,
        current_rz: Optional[float] = None,
        anchor_aruco1_q: Optional[Sequence[float]] = None,
        anchor_aruco_map: Optional[dict[Any, Any]] = None,
    ) -> Tuple[float, float]:
        """根据双目 3D 目标点 Q 预测精确法兰目标 (Fx, Fy)：
        - 若传入当前帧实时 ArUco 锚点 (anchor_aruco_map / anchor_aruco1_q)，自动用 3D 刚体变换扣除相机撞偏与旋转；
        - 当 tip_space=True 时，仿射模型直接预测竖直吸嘴尖端坐标 p_tip_xy；
          若传入当前执行姿态 current_ori，则自动减去 L*R(ori)[:2,2] 得到精准法兰坐标 F_xy！
        - 若提供 3D LED 法向量 current_normal，则叠加吸嘴长度杠杆臂补偿。
        """
        q_use, _ = self.apply_aruco1_drift(q_xyz, anchor_aruco1_q, current_aruco_map=anchor_aruco_map)
        qx, qy, qz = q_use[0], q_use[1], q_use[2]

        if self.mode == "affine_3d" and self.A is not None and self.A.shape == (2, 3) and self.b is not None:
            base = self.A @ np.array([qx, qy, qz], dtype=np.float64) + self.b
        elif self.A is not None and self.A.shape == (2, 2) and self.b is not None:
            base = self.A @ np.array([qx, qy], dtype=np.float64) + self.b
        else:
            base = np.array([qx - self.tool_dx, qy - self.tool_dy], dtype=np.float64)

        if self.tip_space and current_ori is not None:
            base = base - _nozzle_tip_offset_xy(current_ori, self.nozzle_length_mm)
        elif current_normal is not None:
            dxy = self.tilt_lever_shift_xy(current_normal, self.ref_normal)
            base = base + dxy

        return float(base[0]), float(base[1])

    def tilt_lever_shift_xy(
        self,
        new_normal: Sequence[float],
        old_normal: Sequence[float],
    ) -> np.ndarray:
        """当末端 LED 向上法向量从 old_normal 变为 new_normal 时，为保持吸嘴尖端位置不动，法兰应补偿的 Δ(Fx, Fy)。

        物理推导：
          LED 法向量 n 指向斜上方（nz > 0），吸嘴尖端在法兰下方 -L * n 处：
              p_tip = p_flange - L * n
          欲令 p_tip 不变，则：
              p_flange_new - p_flange_old = +L * (n_new - n_old)
        """
        n1 = np.asarray(new_normal, dtype=np.float64)
        n0 = np.asarray(old_normal, dtype=np.float64)
        n1 = n1 / max(1e-12, float(np.linalg.norm(n1)))
        n0 = n0 / max(1e-12, float(np.linalg.norm(n0)))
        if n1[2] < 0:
            n1 = -n1
        if n0[2] < 0:
            n0 = -n0
        return float(self.nozzle_length_mm) * (n1[:2] - n0[:2])

    def predict_desired_led_xy(self, q_xyz: Sequence[float]) -> Optional[Tuple[float, float]]:
        """若标定样本含悬停 LED 3D 坐标，预测悬停调直后 LED 中心应处的目标双目 XY（用于闭环 XY 伺服）。"""
        if self.led_A is None or self.led_b is None:
            return None
        qx, qy = float(q_xyz[0]), float(q_xyz[1])
        qz = float(q_xyz[2]) if len(q_xyz) >= 3 else 0.0
        if self.led_A.shape == (2, 3):
            v = self.led_A @ np.array([qx, qy, qz], dtype=np.float64) + self.led_b
        else:
            v = self.led_A @ np.array([qx, qy], dtype=np.float64) + self.led_b
        return float(v[0]), float(v[1])

    def compute_visual_xy_trim(
        self,
        q_xyz: Sequence[float],
        measured_led_xyz: Sequence[float],
        *,
        max_trim_mm: float = 12.0,
        gain: float = 0.85,
    ) -> Optional[Tuple[float, float]]:
        """计算悬停调直后的闭环视觉 XY 微调量 Δ(Fx, Fy)，并限幅在安全范围内。"""
        des = self.predict_desired_led_xy(q_xyz)
        if des is None:
            return None
        dx = float(gain) * (des[0] - float(measured_led_xyz[0]))
        dy = float(gain) * (des[1] - float(measured_led_xyz[1]))
        norm = math.hypot(dx, dy)
        if norm > max_trim_mm and norm > 1e-6:
            scale = max_trim_mm / norm
            dx *= scale
            dy *= scale
        return dx, dy

    def predict_board_height_mm(
        self,
        q_xyz: Sequence[float],
        *,
        anchor_aruco1_q: Optional[Sequence[float]] = None,
    ) -> Optional[dict[str, Any]]:
        """用木板平面零曲面模型扣除双目 Qz 歪斜，输出目标相对木板表面的真实高度 h_real (mm) 与层数估计。"""
        bz = self.board_z_model
        if not isinstance(bz, dict) or not bz.get("quad_coef"):
            return None
        q_in = [float(q_xyz[0]), float(q_xyz[1]), float(q_xyz[2]) if len(q_xyz) >= 3 else 0.0]
        # 若标定木板平面时记录了 ArUco#1，优先用当前帧 ArUco#1 扣除支架漂移
        ref_a1 = bz.get("aruco1_q")
        if anchor_aruco1_q is not None and len(anchor_aruco1_q) >= 3 and ref_a1 is not None and len(ref_a1) >= 3:
            dq = [float(anchor_aruco1_q[i]) - float(ref_a1[i]) for i in range(3)]
            if math.sqrt(dq[0] ** 2 + dq[1] ** 2 + dq[2] ** 2) <= 30.0:
                q_in = [q_in[i] - dq[i] for i in range(3)]
        c = [float(v) for v in bz["quad_coef"]]
        x, y, z = q_in[0], q_in[1], q_in[2]
        z_board = c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y
        d_qz = z - z_board
        sc = bz.get("scale_xy_coef")
        if isinstance(sc, list) and len(sc) == 3:
            loc_scale = float(sc[0]) + float(sc[1]) * x + float(sc[2]) * y
            loc_scale = max(0.8, min(6.0, loc_scale))
        else:
            loc_scale = float(bz.get("scale_scalar", 2.0))
        h_real = d_qz * loc_scale
        blk_h = float(bz.get("block_height_mm", 38.0))
        layers = 0 if h_real < 0.45 * blk_h else max(1, int(round(h_real / blk_h)))
        return {
            "qz_board_mm": round(float(z_board), 2),
            "d_qz_mm": round(float(d_qz), 2),
            "scale_used": round(float(loc_scale), 3),
            "h_real_mm": round(float(h_real), 1),
            "layers": int(layers),
        }

    def sanitize_block_q_with_board_z(
        self,
        q_xyz: Sequence[float],
        *,
        anchor_aruco1_q: Optional[Sequence[float]] = None,
        min_block_h_mm: float = 15.0,
    ) -> tuple[list[float], Optional[str]]:
        """利用木板平面零曲面守卫异常 Qz（例如边缘物块被单路 ROI 裁切导致三角化算到“地下负高度”）。

        若木板模型判定目标高度 < 15mm（物理上木块至少 38mm 高），自动把异常 Qz 拉回 1 层物理底线，
        避免 A[:,2] 把异常负 Qz 放大成 -6~-9mm 的向后落点偏离！
        """
        q_out = [float(q_xyz[0]), float(q_xyz[1]), float(q_xyz[2]) if len(q_xyz) >= 3 else 0.0]
        bz = self.predict_board_height_mm(q_out, anchor_aruco1_q=anchor_aruco1_q)
        if bz is None:
            return q_out, None
        h_real = float(bz["h_real_mm"])
        if h_real < float(min_block_h_mm):
            blk_h = float(self.board_z_model.get("block_height_mm", 38.0)) if self.board_z_model else 38.0
            sc = max(1.0, float(bz.get("scale_used", 2.0)))
            qz_1l = float(bz["qz_board_mm"]) + blk_h / sc
            old_qz = q_out[2]
            q_out[2] = qz_1l
            note = (
                f"木板消Qz保护：边缘裁切致原始Qz={old_qz:.1f}mm异常(真实高≈{h_real:.0f}mm<15mm)，"
                f"已修正为1层基准Qz={qz_1l:.1f}mm（防止落点向后跑偏）"
            )
            return q_out, note
        return q_out, None

    def predict_feedforward_ori(
        self,
        flange_x: float,
        flange_y: float,
        *,
        rz_deg: Optional[float] = None,
        max_off_vertical_deg: float = 5.5,
    ) -> Optional[list[float]]:
        """根据全空间 5 点前馈倾角标定模型，0 秒预测当前位置 (x, y) 处的笔直补偿姿态 (rx*, ry*, rz)。

        安全边界：自动把输入 (x, y) 钳位在 5 点实测凸包范围内，杜绝边缘线性外推把倾角放大到 5°+！
        """
        tf = self.tilt_ff_model
        if not isinstance(tf, dict) or not tf.get("rx_coef") or not tf.get("ry_coef"):
            return None
        rx_c = [float(v) for v in tf["rx_coef"]]
        ry_c = [float(v) for v in tf["ry_coef"]]
        x, y = float(flange_x), float(flange_y)
        # 严禁线性外推到实测 5 点包络之外，边缘点就近取包络边界值，既稳又不跑偏！
        tf_samps = tf.get("samples")
        if isinstance(tf_samps, list) and len(tf_samps) >= 3:
            xs = [float(s["xy"][0]) for s in tf_samps if isinstance(s, dict) and s.get("xy")]
            ys = [float(s["xy"][1]) for s in tf_samps if isinstance(s, dict) and s.get("xy")]
            if xs and ys:
                x = max(min(xs), min(max(xs), x))
                y = max(min(ys), min(max(ys), y))
        drx = rx_c[0] + rx_c[1] * x + rx_c[2] * y  # 相对 180° 的偏置
        dry = ry_c[0] + ry_c[1] * x + ry_c[2] * y  # 相对 0° 的偏置
        mag = math.hypot(drx, dry)
        if not math.isfinite(mag) or mag > float(max_off_vertical_deg):
            if math.isfinite(mag) and mag > 1e-6:
                scale = float(max_off_vertical_deg) / mag
                drx *= scale
                dry *= scale
            else:
                return None
        rx_out = _wrap_deg(180.0 + drx)
        ry_out = _wrap_deg(dry)
        rz_out = float(rz_deg) if rz_deg is not None else float(tf.get("rz_ref", self.ref_ori[2]))
        return [round(rx_out, 2), round(ry_out, 2), round(_wrap_deg(rz_out), 2)]

    def describe(self) -> str:
        extras = []
        if self.led_A is not None:
            extras.append("LED闭环XY")
        if isinstance(self.board_z_model, dict) and self.board_z_model.get("quad_coef"):
            extras.append("木板消Qz")
        if isinstance(self.tilt_ff_model, dict) and self.tilt_ff_model.get("rx_coef"):
            extras.append("5点前馈倾角")
        ext_s = ("+" + "+".join(extras)) if extras else ""
        err_tag = (
            f"LOO={self.loo_mean_mm:.2f}mm"
            if self.loo_mean_mm is not None
            else (f"RMSE={self.train_rmse_mm:.2f}mm" if self.train_rmse_mm is not None else "已加载")
        )
        if self.mode == "affine_3d":
            return f"3D全空间仿射({len(self.samples)}点, {err_tag}{ext_s})"
        if self.mode == "affine_2d":
            return f"2D全空间仿射({len(self.samples)}点, {err_tag}{ext_s})"
        return f"单点tool_xy({self.tool_dx:+.1f},{self.tool_dy:+.1f})+3D倾角补偿{ext_s}"


def calibrate_wood_board_z_surface(
    img0: np.ndarray,
    img1: np.ndarray,
    model0: CameraModel,
    model1: CameraModel,
    *,
    samples: Optional[list[dict[str, Any]]] = None,
    block_height_mm: float = 38.0,
) -> tuple[dict[str, Any], np.ndarray]:
    """利用整个黄色木板工作区的 300~500 个稠密点一键拟合 Qz 零曲面，彻底消除双目 Qz 歪斜！

    流程：
      1. 提取 ArUco#1/#2 共 8 个木板平面亚像素角点 + 木头色区域 CLAHE-SIFT 木纹特征点 -> RANSAC 求木板双目单应 H_wood；
      2. 在木头色工作区（自动避开非木色物块与黑框）按 10px 网格稠密采样 300~500 点并双目三角化；
      3. 拟合 6 参数二次曲面 Qz_board(Qx, Qy)（实测 RMSE ≈ 1.3mm，消除 60~80mm 假斜坡！）；
      4. 若传入已实采的 1 层木块样本（flange_z≈100~135mm），自动拟合局部高度比例 s(Qx, Qy) -> 输出真实物理高度 h_real (mm)。
    """
    h, w = img0.shape[:2]
    # 载入 vision/blocks.json 的工作区多边形 ROI
    roi0 = np.array([[int(0.32 * w), int(0.30 * h)], [int(0.80 * w), int(0.30 * h)],
                     [int(0.80 * w), int(0.92 * h)], [int(0.32 * w), int(0.92 * h)]], dtype=np.int32)
    roi1 = roi0.copy()
    bjson = REPO_ROOT / "vision/blocks.json"
    if bjson.exists():
        try:
            bc = json.loads(bjson.read_text(encoding="utf-8"))
            for key_c, is_0 in (("cam0", True), ("cam1", False)):
                if isinstance(bc.get(key_c), dict) and bc[key_c].get("roi"):
                    arr = np.asarray(bc[key_c]["roi"], dtype=np.float64)
                    if arr.max() <= 1.5:
                        arr[:, 0] *= w
                        arr[:, 1] *= h
                    if is_0:
                        roi0 = arr.astype(np.int32)
                    else:
                        roi1 = arr.astype(np.int32)
        except Exception:
            pass

    def _wood_mask(img: np.ndarray, roi_poly: np.ndarray) -> np.ndarray:
        m_roi = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.fillPoly(m_roi, [roi_poly], 255)
        # 放宽一点覆盖到 ArUco#2 所在的右下木板区域
        x0, y0, rw, rh = cv2.boundingRect(roi_poly)
        cv2.rectangle(m_roi, (x0, y0), (min(w - 1, x0 + rw + 12), min(h - 1, y0 + rh + 12)), 255, -1)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m_wood = cv2.inRange(hsv, (7, 32, 65), (34, 210, 240))
        mask = cv2.bitwise_and(m_roi, m_wood)
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        return cv2.erode(mask, k_erode)

    wm0 = _wood_mask(img0, roi0)
    wm1 = _wood_mask(img1, roi1)

    a0 = {int(d["id"]): np.asarray(d["corners"], dtype=np.float64) for d in detect_aruco_markers(img0)}
    a1 = {int(d["id"]): np.asarray(d["corners"], dtype=np.float64) for d in detect_aruco_markers(img1)}
    common_ar = sorted(set(a0) & set(a1))

    # 提取木纹 CLAHE-SIFT 特征点
    clahe = cv2.createCLAHE(clipLimit=6.0, tileGridSize=(8, 8))
    g0 = clahe.apply(cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY))
    g1 = clahe.apply(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY))
    sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.004)
    kp0, des0 = sift.detectAndCompute(g0, wm0)
    kp1, des1 = sift.detectAndCompute(g1, wm1)
    raw_sift_src: list[np.ndarray] = []
    raw_sift_dst: list[np.ndarray] = []
    if des0 is not None and des1 is not None and len(kp0) >= 4 and len(kp1) >= 4:
        for pair in cv2.BFMatcher().knnMatch(des0, des1, k=2):
            if len(pair) == 2 and pair[0].distance < 0.80 * pair[1].distance:
                raw_sift_src.append(np.array(kp0[pair[0].queryIdx].pt, dtype=np.float64))
                raw_sift_dst.append(np.array(kp1[pair[0].trainIdx].pt, dtype=np.float64))

    src_list: list[np.ndarray] = []
    dst_list: list[np.ndarray] = []
    aruco1_q: Optional[list[float]] = None
    if common_ar:
        src_ar = np.vstack([a0[mid] for mid in common_ar])
        dst_ar = np.vstack([a1[mid] for mid in common_ar])
        if 1 in common_ar:
            c1s = [triangulate(model0, a0[1][k], model1, a1[1][k])[0] for k in range(4)]
            aruco1_q = [round(float(v), 2) for v in np.mean(c1s, axis=0)]
        if len(common_ar) >= 2:
            H_init, _ = cv2.findHomography(src_ar, dst_ar, cv2.RANSAC, 2.5)
            # 先按 ArUco#1+#2 初单应筛干净的木纹 SIFT 内点
            for ps, pd in zip(raw_sift_src, raw_sift_dst):
                pr = H_init @ np.array([ps[0], ps[1], 1.0])
                pr = pr[:2] / max(1e-9, pr[2])
                if float(np.linalg.norm(pr - pd)) <= 5.0:
                    src_list.append(ps)
                    dst_list.append(pd)
            # 给高精度 ArUco 角点 3x 权重
            for _ in range(3):
                for ps, pd in zip(src_ar, dst_ar):
                    src_list.append(ps)
                    dst_list.append(pd)
        else:
            # 只有 1 枚 ArUco 时，结合全部木纹 SIFT 做 RANSAC 单应
            for ps, pd in zip(src_ar, dst_ar):
                src_list.append(ps)
                dst_list.append(pd)
            for ps, pd in zip(raw_sift_src, raw_sift_dst):
                src_list.append(ps)
                dst_list.append(pd)
    else:
        src_list, dst_list = raw_sift_src, raw_sift_dst

    if len(src_list) < 8:
        raise RuntimeError(
            f"木板平面特征点不足（ArUco={common_ar}, 木纹SIFT={len(raw_sift_src)}）。"
            "请尽量腾空黄板、确保左上 ArUco#1 与右下 ArUco#2 均不被遮挡后再试！"
        )
    H_wood, inl_mask = cv2.findHomography(np.asarray(src_list), np.asarray(dst_list), cv2.RANSAC, 3.0)
    if H_wood is None:
        raise RuntimeError("木板平面单应矩阵 H_wood 求解失败")
    n_sift_inl = int(np.sum(inl_mask)) if inl_mask is not None else 0

    # 在整个黄色木板表面按 10px 网格稠密取点 + 合并 ArUco 角点
    vis0, vis1 = img0.copy(), img1.copy()
    pts_3d: list[np.ndarray] = []
    for y in range(60, h - 15, 10):
        for x in range(60, w - 15, 10):
            if wm0[y, x] == 0:
                continue
            pr = H_wood @ np.array([float(x), float(y), 1.0])
            if abs(pr[2]) < 1e-6:
                continue
            u1, v1 = pr[0] / pr[2], pr[1] / pr[2]
            if not (8 < u1 < w - 8 and 8 < v1 < h - 8):
                continue
            if wm1[int(round(v1)), int(round(u1))] == 0:
                continue
            q, gap, ang = triangulate(model0, (float(x), float(y)), model1, (float(u1), float(v1)))
            if gap <= 18.0 and ang >= 4.0 and -60.0 <= q[2] <= 110.0:
                pts_3d.append(np.asarray(q, dtype=np.float64))
                cv2.circle(vis0, (x, y), 2, (0, 255, 120), -1)
                cv2.circle(vis1, (int(round(u1)), int(round(v1))), 2, (0, 255, 120), -1)

    for mid in common_ar:
        for k in range(4):
            q, gap, _ = triangulate(model0, a0[mid][k], model1, a1[mid][k])
            pts_3d.append(np.asarray(q, dtype=np.float64))
            cv2.circle(vis0, tuple(np.rint(a0[mid][k]).astype(int)), 4, (0, 255, 255), -1)
            cv2.circle(vis1, tuple(np.rint(a1[mid][k]).astype(int)), 4, (0, 255, 255), -1)

    if len(pts_3d) < 25:
        raise RuntimeError(f"黄色木板有效采样点太少（仅 {len(pts_3d)} 个），请腾空黄板或检查相机左右眼顺序。")

    P = np.asarray(pts_3d, dtype=np.float64)
    A1 = np.column_stack([np.ones(len(P)), P[:, 0], P[:, 1]])
    c1, *_ = np.linalg.lstsq(A1, P[:, 2], rcond=None)
    r1 = P[:, 2] - A1 @ c1

    A2 = np.column_stack([np.ones(len(P)), P[:, 0], P[:, 1], P[:, 0] ** 2, P[:, 0] * P[:, 1], P[:, 1] ** 2])
    c2, *_ = np.linalg.lstsq(A2, P[:, 2], rcond=None)
    r2 = P[:, 2] - A2 @ c2

    # 利用已有 1 层木块样本自动拟合局部高度比例 s(Qx, Qy) = h_real / dQz
    def _eval_z_board(qx: float, qy: float) -> float:
        return float(c2[0] + c2[1] * qx + c2[2] * qy + c2[3] * qx * qx + c2[4] * qx * qy + c2[5] * qy * qy)

    scale_pts: list[tuple[float, float, float]] = []
    for s in (samples or []):
        if s.get("synthetic_prior"):
            continue
        fz = s.get("flange_z")
        q = s.get("q_xyz")
        if fz is None or not q or len(q) < 3:
            continue
        fz_f = float(fz)
        if 98.0 <= fz_f <= 135.0:
            dz = float(q[2]) - _eval_z_board(float(q[0]), float(q[1]))
            if dz > 4.0:
                scale_pts.append((float(q[0]), float(q[1]), float(block_height_mm) / dz))

    scale_xy_coef: Optional[list[float]] = None
    scale_scalar = 2.0
    if len(scale_pts) >= 3:
        Xs = np.array([[1.0, x, y] for x, y, _ in scale_pts], dtype=np.float64)
        ys = np.array([sc for _, _, sc in scale_pts], dtype=np.float64)
        reg = np.diag([0.0, 1e-4, 1e-4])
        coef_s = np.linalg.solve(Xs.T @ Xs + reg, Xs.T @ ys)
        scale_xy_coef = [round(float(v), 6) for v in coef_s]
        scale_scalar = round(float(np.median(ys)), 3)
    elif scale_pts:
        scale_scalar = round(float(np.mean([sc for _, _, sc in scale_pts])), 3)

    raw_span = float(P[:, 2].max() - P[:, 2].min())
    quad_rmse = float(np.sqrt(np.mean(r2 ** 2)))
    lin_rmse = float(np.sqrt(np.mean(r1 ** 2)))

    board_model = {
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_points": int(len(P)),
        "common_aruco": common_ar,
        "n_homography_inliers": n_sift_inl,
        "aruco1_q": aruco1_q,
        "raw_qz_min_mm": round(float(P[:, 2].min()), 2),
        "raw_qz_max_mm": round(float(P[:, 2].max()), 2),
        "raw_qz_span_mm": round(raw_span, 2),
        "linear_coef": [round(float(v), 6) for v in c1],
        "linear_rmse_mm": round(lin_rmse, 3),
        "quad_coef": [round(float(v), 8) for v in c2],
        "quad_rmse_mm": round(quad_rmse, 3),
        "block_height_mm": float(block_height_mm),
        "scale_xy_coef": scale_xy_coef,
        "scale_scalar": float(scale_scalar),
        "n_scale_blocks": len(scale_pts),
    }

    panel = cv2.hconcat([vis0, vis1])
    banner = (
        f"Wood-Plane Qz Removal: {len(P)} pts (ArUco={common_ar}) | "
        f"Raw Qz warp {raw_span:.1f}mm -> Residual RMSE {quad_rmse:.2f}mm!"
    )
    cv2.rectangle(panel, (0, 0), (panel.shape[1], 34), (16, 22, 34), -1)
    cv2.putText(panel, banner, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (80, 255, 160), 2, cv2.LINE_AA)
    return board_model, panel


def fit_tilt_feedforward_model(
    tilt_samples: list[dict[str, Any]],
    *,
    z_calib_mm: float = 143.0,
    rz_ref: float = 136.0,
) -> dict[str, Any]:
    """根据全空间 3~5 个自动调平采样点，拟合 2D 线性前馈倾角平面 (fx, fy) -> (rx*, ry*)。

    注意：rx 统一以相对 180° 的有符号偏差 drx = wrap(rx - 180) 拟合，彻底规避 ±180° 跳变！
    """
    if len(tilt_samples) < 3:
        raise ValueError(f"至少需要 3 个成功调平点才能拟合全空间前馈倾角平面（当前仅 {len(tilt_samples)} 个）")

    X = np.array([[1.0, float(s["xy"][0]), float(s["xy"][1])] for s in tilt_samples], dtype=np.float64)
    drx = np.array([_wrap_deg(float(s["leveled_ori"][0]) - 180.0) for s in tilt_samples], dtype=np.float64)
    dry = np.array([_wrap_deg(float(s["leveled_ori"][1])) for s in tilt_samples], dtype=np.float64)

    # 轻微岭正则防止共线点过拟合（不惩罚常数偏置项）
    reg = np.diag([0.0, 1e-5, 1e-5])
    rx_c = np.linalg.solve(X.T @ X + reg, X.T @ drx)
    ry_c = np.linalg.solve(X.T @ X + reg, X.T @ dry)

    err_rx = drx - X @ rx_c
    err_ry = dry - X @ ry_c
    err_tot = np.hypot(err_rx, err_ry)
    return {
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_points": len(tilt_samples),
        "z_calib_mm": float(z_calib_mm),
        "rz_ref": round(float(rz_ref), 2),
        "rx_coef": [round(float(v), 6) for v in rx_c],
        "ry_coef": [round(float(v), 6) for v in ry_c],
        "rmse_deg": round(float(np.sqrt(np.mean(err_tot ** 2))), 3),
        "max_err_deg": round(float(np.max(err_tot)), 3),
        "samples": tilt_samples,
    }


def expand_aruco_board_prior_samples(
    samples: list[dict[str, Any]],
    *,
    marker_size_mm: float = 25.0,
    board_dx_mm: Optional[float] = None,
    board_dy_mm: Optional[float] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """利用平贴黄板底面的 ArUco#1 / ArUco#2 刚体正方形先验（零黑板厚度遮挡！）自动扩展出 8 个亚像素角点。

    原理：
      - 黑色边框有 3~5mm 厚度，斜视下会遮挡黄色底板真边缘造成视差误差；
      - 而 ArUco#1 / ArUco#2 直接平贴在黄板同一底面（厚度 0mm、远离黑框阴影），其 4 个亚像素角点精度达 0.1px；
      - 只需手拖贴合 ArUco#1 + ArUco#2 中心（2 颗图钉定平移与面内转角 θz）+ 1 个方块顶面高点（定 Z 视差梯度），
        即可零悬空生成 10+ 个高精度 3D 标定点，直接拟合 8 参数 3D 全空间仿射模型！
    """
    half_s = 0.5 * float(marker_size_mm)
    if half_s <= 2.0:
        raise ValueError("ArUco 码边长必须 > 4 mm")

    aruco_by_label: dict[str, dict[str, Any]] = {}
    for s in samples:
        lbl = str(s.get("label", ""))
        if lbl in ("ArUco#1", "ArUco#2"):
            aruco_by_label[lbl] = s

    # 若同时提供了 ArUco#1、ArUco#2 及尺子实测 (dx, dy)，精确反推桌板相对机械臂基座的水平转角 θz
    theta_z_rad = 0.0
    diag_check = None
    if "ArUco#1" in aruco_by_label and "ArUco#2" in aruco_by_label:
        f1 = np.asarray(aruco_by_label["ArUco#1"]["flange_xy"], dtype=np.float64)
        f2 = np.asarray(aruco_by_label["ArUco#2"]["flange_xy"], dtype=np.float64)
        vf = f2 - f1
        robot_dist = float(np.linalg.norm(vf))
        if board_dx_mm is not None and board_dy_mm is not None and abs(board_dx_mm) > 1.0 and abs(board_dy_mm) > 1.0:
            # 保持与机械臂实测符号一致（ArUco#1 在左上大 X 大 Y，ArUco#2 在右下小 X 小 Y）
            sx_b = -abs(float(board_dx_mm)) if vf[0] < 0 else abs(float(board_dx_mm))
            sy_b = -abs(float(board_dy_mm)) if vf[1] < 0 else abs(float(board_dy_mm))
            vb = np.array([sx_b, sy_b], dtype=np.float64)
            ruler_dist = float(np.linalg.norm(vb))
            theta_z_rad = math.atan2(vf[1], vf[0]) - math.atan2(vb[1], vb[0])
            # 归一化到 [-pi, pi]
            theta_z_rad = math.atan2(math.sin(theta_z_rad), math.cos(theta_z_rad))
            diag_check = {
                "robot_dist_mm": round(robot_dist, 2),
                "ruler_dist_mm": round(ruler_dist, 2),
                "dist_diff_mm": round(robot_dist - ruler_dist, 2),
                "board_yaw_deg": round(math.degrees(theta_z_rad), 2),
            }

    ct, st = math.cos(theta_z_rad), math.sin(theta_z_rad)
    R_board = np.array([[ct, -st], [st, ct]], dtype=np.float64)

    expanded: list[dict[str, Any]] = []
    added_corners = 0
    for s in samples:
        expanded.append(dict(s))
        corners_q = s.get("corners_q")
        if not (isinstance(corners_q, list) and len(corners_q) == 4):
            continue
        q_ctr = np.asarray(s["q_xyz"][:2], dtype=np.float64)
        f_ctr = np.asarray(s["flange_xy"][:2], dtype=np.float64)
        # 按每个角点相对中心的 (dQx, dQy) 符号稳定归入 (±1, ±1) 四个象限，避免角点编号顺序依赖
        used_quads = set()
        quad_assign = []
        for idx, cq in enumerate(corners_q):
            dq = np.asarray(cq[:2], dtype=np.float64) - q_ctr
            qx_s = 1.0 if dq[0] >= 0.0 else -1.0
            qy_s = 1.0 if dq[1] >= 0.0 else -1.0
            quad_assign.append((idx, cq, qx_s, qy_s))
            used_quads.add((qx_s, qy_s))
        if len(used_quads) != 4:
            # 兜底：若某个角点极其倾斜导致象限撞车，按极角排序配给 (+,+), (-,+), (-,-), (+,-)
            angles_c = []
            for idx, cq in enumerate(corners_q):
                dq = np.asarray(cq[:2], dtype=np.float64) - q_ctr
                angles_c.append((math.atan2(dq[1], dq[0]), idx, cq))
            angles_c.sort()
            quads_ccw = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            quad_assign = [(idx, cq, qs[0], qs[1]) for (_, idx, cq), qs in zip(angles_c, quads_ccw)]

        for idx, cq, qx_s, qy_s in quad_assign:
            local_off = np.array([qx_s * half_s, qy_s * half_s], dtype=np.float64)
            f_corner = f_ctr + (R_board @ local_off)
            expanded.append({
                "label": f"{s.get('label', 'ArUco')}_c{idx}",
                "q_xyz": [round(float(v), 2) for v in cq[:3]],
                "flange_xy": [round(float(f_corner[0]), 2), round(float(f_corner[1]), 2)],
                "flange_z": s.get("flange_z"),
                "ori": s.get("ori"),
                "normal": s.get("normal", [0.0, 0.0, 1.0]),
                "led_xyz": None,
                "synthetic_prior": True,
            })
            added_corners += 1

    meta = {
        "n_raw_samples": len(samples),
        "n_added_corners": added_corners,
        "n_total": len(expanded),
        "marker_size_mm": float(marker_size_mm),
        "board_yaw_deg": round(math.degrees(theta_z_rad), 2),
        "diag_check": diag_check,
    }
    return expanded, meta


# ------------------------------------------------------------------ 2. 4 点全空间补偿交互式 GUI
BG_MAIN = "#121622"
BG_CARD = "#1e2433"
FG_TEXT = "#f8fafc"
FG_MUTED = "#cbd5e1"
BORDER = "#334155"


class _Btn(tk.Label):
    def __init__(self, parent, text, cmd, bg, fg="#ffffff", bold=False, font_size=11):
        self._bg, self._fg, self._cmd, self._on = bg, fg, cmd, True
        super().__init__(
            parent, text=text, bg=bg, fg=fg, padx=11, pady=7, cursor="hand2",
            font=("Helvetica", font_size, "bold" if bold else "normal"),
        )
        self.bind("<Button-1>", lambda _e: self._cmd() if self._on and callable(self._cmd) else None)

    def configure(self, cnf=None, **kw):
        if "state" in kw:
            self._on = kw.pop("state") != tk.DISABLED
            super().configure(bg=self._bg if self._on else "#2b303c", fg=self._fg if self._on else "#64748b",
                              cursor="hand2" if self._on else "arrow")
        if "bg" in kw:
            self._bg = kw["bg"]
        if "fg" in kw:
            self._fg = kw["fg"]
        if kw or cnf is not None:
            return super().configure(cnf, **kw)
        return None
    config = configure


def _classify_sample_layer(flange_z: Optional[float]) -> int:
    """按贴合时的法兰高度把标定样本自动归类为 0层(桌面<=95mm) / 1层(95~135mm) / 2层(>135mm)。"""
    if flange_z is None:
        return 0
    fz = float(flange_z)
    if fz < 95.0:
        return 0
    if fz < 135.0:
        return 1
    return 2


def analyze_samples_3d_coverage(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """诊断当前标定样本的各层覆盖度与 3D 非共面厚度（判断是否能精确外推到 2 层叠块）。"""
    raw = [s for s in samples if not s.get("synthetic_prior")]
    counts = {0: 0, 1: 0, 2: 0}
    for s in raw:
        counts[_classify_sample_layer(s.get("flange_z"))] += 1

    plane_rmse = 0.0
    cond = 999.0
    if len(samples) >= 4:
        Q = np.asarray([s["q_xyz"][:3] for s in samples], dtype=np.float64)
        A = np.column_stack([np.ones(len(Q)), Q[:, 0], Q[:, 1]])
        c, *_ = np.linalg.lstsq(A, Q[:, 2], rcond=None)
        res = Q[:, 2] - A @ c
        plane_rmse = float(np.sqrt(np.mean(res ** 2)))
        Qc = Q - Q.mean(axis=0)
        sv = np.linalg.svd(Qc, compute_uv=False)
        if len(sv) >= 3 and sv[2] > 1e-6:
            cond = float(sv[0] / sv[2])

    healthy_3d = (counts[2] >= 1 and plane_rmse >= 6.0) or (counts[2] >= 2)
    return {
        "counts": counts,
        "plane_rmse_mm": round(plane_rmse, 2),
        "cond": round(cond, 1),
        "healthy_3d": healthy_3d,
    }


class SpatialCalibGUI:
    """全空间三合一标定台：木板平面自动消 Qz + 3D 落点补偿 + 全自动 5 点前馈倾角标定。"""

    def __init__(self, root: tk.Tk, *, cam0_idx: Optional[int] = None, cam1_idx: Optional[int] = None):
        self.root = root
        self.root.title("全空间三合一标定台（木板消Qz + 3D落点 + 5点前馈倾角）")
        self.root.geometry("1400x860")
        self.root.configure(bg=BG_MAIN)

        self.model0 = CameraModel.load(str(REPO_ROOT / "control/data/dual_cam0.json"))
        self.model1 = CameraModel.load(str(REPO_ROOT / "control/data/dual_cam1.json"))
        from control.camera_select import resolve_camera_indices

        self.c0_idx, self.c1_idx = resolve_camera_indices(
            cam0_idx,
            cam1_idx,
            fallback=(int(self.model0.camera_index or 0), int(self.model1.camera_index or 1)),
            log=print,
        )
        self.cam0_var = tk.IntVar(value=self.c0_idx)
        self.cam1_var = tk.IntVar(value=self.c1_idx)
        self.target_var = tk.StringVar(value="(请先点 1. 拍图检测目标)")
        # 已有 5 点前馈倾角与 z=166 零点，默认关闭“采样后抬起调直记LED”，补录 2 层高点 3 秒/点极速完成！
        self.record_led_var = tk.BooleanVar(value=False)
        self.nozzle_len_var = tk.DoubleVar(value=80.0)
        self.marker_size_var = tk.DoubleVar(value=22.0)
        self.board_dx_var = tk.StringVar(value="113")
        self.board_dy_var = tk.StringVar(value="113")

        self.detected_targets: dict[str, dict[str, Any]] = {}
        self.samples: list[dict[str, Any]] = []
        self.board_z_model: Optional[dict[str, Any]] = None
        self.tilt_ff_model: Optional[dict[str, Any]] = None
        self.busy = False
        self.servos_released = False
        self._photo_ref = None
        self.ui_queue: queue.Queue = queue.Queue()

        # 若已有历史标定样本，先加载便于追加或重拟合（只加载人工实采点，不重复加载合成角点）
        if DEFAULT_COMP_PATH.exists():
            try:
                old = SpatialCompensationModel.load(DEFAULT_COMP_PATH)
                self.samples = [s for s in old.samples if not s.get("synthetic_prior")]
                self.nozzle_len_var.set(old.nozzle_length_mm)
                self.board_z_model = old.board_z_model
                self.tilt_ff_model = old.tilt_ff_model
            except Exception:
                pass

        self._setup_styles()
        self._build_ui()
        self._refresh_samples_list()
        self._refresh_status_card()
        self._log("欢迎使用【全空间三合一标定台】——三项标定均可独立运行、自动保存生效：")
        self._log("  A. 【木板平面消Qz误差 (全自动·3秒)】：腾空黄板直接一键取 300~500 个木板面点，把 60~80mm 假斜坡压平到 ~1.3mm！")
        self._log("  B. 【全自动5点前馈倾角标定 (~35秒)】：机械臂自动扫黄板 5 点做 LED 调平，拟合 0 秒前馈倾角曲面，抓边缘也笔直！")
        self._log("  C. 【3D 落点标定 (已有 9 点模型可直接用)】：如需重标或补 2 层高点，按 1->2->3->4A 操作即可。")
        self.root.after(40, self._poll_queue)

    def _setup_styles(self) -> None:
        st = ttk.Style()
        try:
            st.theme_use("clam")
        except Exception:
            pass
        st.configure("TCombobox", fieldbackground="#ffffff", background="#e2e8f0", foreground="#0f172a", arrowcolor="#0f172a")
        st.map("TCombobox", fieldbackground=[("readonly", "#ffffff")], foreground=[("readonly", "#0f172a")])
        st.configure("TCheckbutton", background=BG_CARD, foreground="#f8fafc", indicatorcolor="#ffffff")
        st.map("TCheckbutton", indicatorcolor=[("selected", "#22c55e"), ("!selected", "#ffffff")])

    def _build_ui(self) -> None:
        top = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        top.pack(fill=tk.X, padx=10, pady=(10, 6))
        r1 = tk.Frame(top, bg=BG_CARD)
        r1.pack(fill=tk.X, padx=10, pady=(8, 4))
        tk.Label(r1, text="全空间 3D/2D 落点补偿标定台（零黑框视差几何先验）", bg=BG_CARD, fg="#ffffff", font=("Helvetica", 13, "bold")).pack(side=tk.LEFT, padx=(0, 12))
        tk.Label(r1, text="cam0:", bg=BG_CARD, fg=FG_MUTED).pack(side=tk.LEFT)
        ttk.Combobox(r1, textvariable=self.cam0_var, values=[0, 1, 2, 3], width=3, state="readonly").pack(side=tk.LEFT, padx=(3, 8))
        tk.Label(r1, text="cam1:", bg=BG_CARD, fg=FG_MUTED).pack(side=tk.LEFT)
        ttk.Combobox(r1, textvariable=self.cam1_var, values=[0, 1, 2, 3], width=3, state="readonly").pack(side=tk.LEFT, padx=(3, 10))
        tk.Label(r1, text="吸嘴长L(mm):", bg=BG_CARD, fg=FG_MUTED).pack(side=tk.LEFT)
        ttk.Combobox(r1, textvariable=self.nozzle_len_var, values=[50.0, 55.0, 60.0, 70.0, 75.0, 80.0, 85.0, 90.0], width=5, state="readonly").pack(side=tk.LEFT, padx=(3, 10))
        ttk.Checkbutton(r1, text="采样后抬起调直记 LED 3D", variable=self.record_led_var).pack(side=tk.LEFT, padx=4)

        self.btn_swap = _Btn(r1, "⇄ 交换相机", self._on_swap, bg="#f59e0b", fg="#1f1400", bold=True, font_size=10)
        self.btn_swap.pack(side=tk.RIGHT)

        r2 = tk.Frame(top, bg=BG_CARD)
        r2.pack(fill=tk.X, padx=10, pady=(0, 8))
        tk.Label(r2, text="几何先验参数（仅量黄板平面内二维码，避开黑框厚度遮挡）→  ArUco边长s(mm):", bg=BG_CARD, fg="#93c5fd", font=("Helvetica", 10)).pack(side=tk.LEFT)
        tk.Entry(r2, textvariable=self.marker_size_var, width=6, bg="#ffffff", fg="#0f172a", relief=tk.FLAT, font=("Helvetica", 10)).pack(side=tk.LEFT, padx=(4, 12), ipady=2)
        tk.Label(r2, text="两码前后距ΔX(mm,可选):", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 10)).pack(side=tk.LEFT)
        tk.Entry(r2, textvariable=self.board_dx_var, width=6, bg="#ffffff", fg="#0f172a", relief=tk.FLAT, font=("Helvetica", 10)).pack(side=tk.LEFT, padx=(4, 10), ipady=2)
        tk.Label(r2, text="两码左右距ΔY(mm,可选):", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 10)).pack(side=tk.LEFT)
        tk.Entry(r2, textvariable=self.board_dy_var, width=6, bg="#ffffff", fg="#0f172a", relief=tk.FLAT, font=("Helvetica", 10)).pack(side=tk.LEFT, padx=(4, 8), ipady=2)

        body = tk.Frame(self.root, bg=BG_MAIN)
        body.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        left = tk.Frame(body, bg=BG_MAIN)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        cv_card = tk.Frame(left, bg="#0b0e14", highlightbackground=BORDER, highlightthickness=1)
        cv_card.pack(fill=tk.BOTH, expand=True)
        self.img_lbl = tk.Label(cv_card, bg="#0b0e14", fg=FG_MUTED, font=("Helvetica", 12),
                                text="请先点击下方【1. 拍图识别桌面目标】，自动标注 ArUco 与所有物块中心")
        self.img_lbl.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        ctrl = tk.Frame(left, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        ctrl.pack(fill=tk.X, pady=(8, 0))

        # 全自动全空间一键校准条（木板消Qz + 5点前馈倾角 + z=166高空零点）
        b0 = tk.Frame(ctrl, bg="#172033")
        b0.pack(fill=tk.X, padx=10, pady=(10, 6))
        tk.Label(b0, text="全自动校准:", bg="#172033", fg="#38bdf8", font=("Helvetica", 11, "bold")).pack(side=tk.LEFT, padx=(6, 8), pady=6)
        self.btn_wood_qz = _Btn(b0, "A. 木板平面消Qz误差 (3秒·全自动)", self._on_calib_wood_qz, bg="#0d9488", bold=True, font_size=10)
        self.btn_wood_qz.pack(side=tk.LEFT, padx=4, pady=5)
        self.btn_tilt_ff = _Btn(b0, "B. 全自动5点前馈倾角 (~35秒)", self._on_calib_tilt_ff, bg="#d97706", fg="#ffffff", bold=True, font_size=10)
        self.btn_tilt_ff.pack(side=tk.LEFT, padx=4, pady=5)
        self.btn_hz_ref = _Btn(b0, "C. 标z=166高空零点 (~10秒)", self._on_calib_high_z, bg="#2563eb", bold=True, font_size=10)
        self.btn_hz_ref.pack(side=tk.LEFT, padx=4, pady=5)

        b1 = tk.Frame(ctrl, bg=BG_CARD)
        b1.pack(fill=tk.X, padx=10, pady=(4, 6))
        self.btn_scan = _Btn(b1, "1. 拍图识别桌面目标", self._on_scan_targets, bg="#2563eb", bold=True)
        self.btn_scan.pack(side=tk.LEFT, padx=(0, 8))
        tk.Label(b1, text="当前标定目标:", bg=BG_CARD, fg=FG_MUTED).pack(side=tk.LEFT)
        self.target_cb = ttk.Combobox(b1, textvariable=self.target_var, values=[], width=28, state="readonly")
        self.target_cb.pack(side=tk.LEFT, padx=(4, 8))
        self.btn_release = _Btn(b1, "2. 松力手拖对准吸嘴", self._on_toggle_release, bg="#ef4444", bold=True)
        self.btn_release.pack(side=tk.LEFT, padx=4)

        b2 = tk.Frame(ctrl, bg=BG_CARD)
        b2.pack(fill=tk.X, padx=10, pady=(0, 10))
        self.btn_record = _Btn(b2, "3. 记录当前贴合点", self._on_record_sample, bg="#22c55e", fg="#06210f", bold=True)
        self.btn_record.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_fit_prior = _Btn(b2, "4A. 几何先验3D拟合(2码+1高点)", self._on_fit_prior_3d, bg="#7c3aed", bold=True)
        self.btn_fit_prior.pack(side=tk.LEFT, padx=4)
        self.btn_fit = _Btn(b2, "4B. 普通多点拟合(4~6点)", self._on_fit_model, bg="#0891b2", bold=True, font_size=10)
        self.btn_fit.pack(side=tk.LEFT, padx=4)
        self.btn_verify_aruco = _Btn(b2, "5. 验准: 吸左上角ArUco#1", self._on_verify_aruco1, bg="#0f766e", bold=True, font_size=10)
        self.btn_verify_aruco.pack(side=tk.LEFT, padx=4)
        self.btn_del = _Btn(b2, "撤销", self._on_pop_sample, bg="#334155", font_size=10)
        self.btn_del.pack(side=tk.RIGHT, padx=(6, 0))
        self.btn_clear = _Btn(b2, "清空", self._on_clear_samples, bg="#475569", font_size=10)
        self.btn_clear.pack(side=tk.RIGHT)

        self.buttons = [
            self.btn_wood_qz, self.btn_tilt_ff, self.btn_hz_ref,
            self.btn_scan, self.btn_release, self.btn_record,
            self.btn_fit_prior, self.btn_fit, self.btn_verify_aruco,
            self.btn_del, self.btn_clear, self.btn_swap,
        ]

        right = tk.Frame(body, bg=BG_MAIN, width=410)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        # 三合一标定生效状态总览卡片
        st_card = tk.Frame(right, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        st_card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(st_card, text="全空间三合一标定状态", bg=BG_CARD, fg="#ffffff", font=("Helvetica", 11, "bold")).pack(anchor=tk.W, padx=10, pady=(8, 4))
        self.status_lbl = tk.Label(
            st_card, text="-", bg="#0e1118", fg="#bae6fd", font=("Menlo", 9),
            justify=tk.LEFT, anchor=tk.W, padx=8, pady=6, wraplength=380,
        )
        self.status_lbl.pack(fill=tk.X, padx=10, pady=(0, 8))

        s_card = tk.Frame(right, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        s_card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(s_card, text="已采集 3D 落点样本（建议 4~6 个覆盖四角+高点）", bg=BG_CARD, fg="#ffffff", font=("Helvetica", 11, "bold")).pack(anchor=tk.W, padx=10, pady=(8, 4))
        self.samples_box = tk.Text(s_card, height=9, bg="#0e1118", fg="#bbf7d0", relief=tk.FLAT, font=("Menlo", 9), state=tk.DISABLED)
        self.samples_box.pack(fill=tk.X, padx=10, pady=(0, 8))

        l_card = tk.Frame(right, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        l_card.pack(fill=tk.BOTH, expand=True)
        tk.Label(l_card, text="标定日志与精度评估", bg=BG_CARD, fg="#ffffff", font=("Helvetica", 11, "bold")).pack(anchor=tk.W, padx=10, pady=(8, 4))
        self.log_box = tk.Text(l_card, bg="#0e1118", fg="#e2e8f0", relief=tk.FLAT, font=("Menlo", 9), wrap=tk.WORD, state=tk.DISABLED)
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 8))

    def _post(self, fn, *args, **kwargs):
        self.ui_queue.put((fn, args, kwargs))

    def _poll_queue(self):
        try:
            while True:
                fn, a, kw = self.ui_queue.get_nowait()
                try:
                    fn(*a, **kw)
                except Exception as exc:
                    try:
                        self._log(f"[界面更新异常] {exc}")
                    except Exception:
                        pass
        except queue.Empty:
            pass
        finally:
            self.root.after(40, self._poll_queue)

    def _log(self, text: str):
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, f"[{time.strftime('%H:%M:%S')}] {text}\n")
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _set_busy(self, busy: bool):
        self.busy = busy
        st = tk.DISABLED if busy else tk.NORMAL
        for b in self.buttons:
            b.configure(state=st)

    def _show_bgr(self, bgr: np.ndarray):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        mw = max(640, self.img_lbl.winfo_width() - 12)
        mh = max(360, self.img_lbl.winfo_height() - 12)
        if mw < 100 or mh < 100:
            mw, mh = 900, 480
        pil.thumbnail((mw, mh), Image.Resampling.LANCZOS)
        ph = ImageTk.PhotoImage(pil)
        self._photo_ref = ph
        self.img_lbl.configure(image=ph, text="")

    def _refresh_samples_list(self):
        self.samples_box.configure(state=tk.NORMAL)
        self.samples_box.delete("1.0", tk.END)
        if not self.samples:
            self.samples_box.insert(tk.END, "(尚无样本 — 建议采：0层ArUco + 1层物块 + 1~2个2层叠块)\n")
        else:
            for i, s in enumerate(self.samples, 1):
                q = s["q_xyz"]
                f = s["flange_xy"]
                lyr = _classify_sample_layer(s.get("flange_z"))
                led_s = " +LED" if s.get("led_xyz") else ""
                self.samples_box.insert(
                    tk.END,
                    f"#{i}[{lyr}层] {s.get('label','pt'):<8s} Q=({q[0]:.0f},{q[1]:.0f},{q[2]:.0f})->F=({f[0]:.0f},{f[1]:.0f}){led_s}\n",
                )
        self.samples_box.configure(state=tk.DISABLED)
        if hasattr(self, "status_lbl"):
            self._refresh_status_card()

    def _open_arm(self):
        sys.path.insert(0, str(REPO_ROOT / "control"))
        from pymycobot.mycobot280 import MyCobot280
        from serial_port import find_arm_port

        port = find_arm_port()
        if not port:
            raise RuntimeError("未找到机械臂串口（请确认 USB UART 且关闭其他占用窗口）")
        mc = MyCobot280(port, 115200, timeout=0.5)
        time.sleep(0.35)
        return mc

    def _on_swap(self):
        if self.busy:
            return
        a, b = int(self.cam0_var.get()), int(self.cam1_var.get())
        self.cam0_var.set(b)
        self.cam1_var.set(a)
        self._log(f"[已交换相机] cam0={b}, cam1={a}")

    def _on_scan_targets(self):
        if self.busy:
            return
        self._set_busy(True)
        c0_i, c1_i = int(self.cam0_var.get()), int(self.cam1_var.get())
        self._log(f"正在拍图识别桌面 ArUco 码与所有物块中心 (cam0={c0_i}, cam1={c1_i})...")

        def worker():
            c0 = _open_cam(c0_i, 640, 480)
            c1 = _open_cam(c1_i, 640, 480) if c0 is not None else None
            if c0 is None or c1 is None:
                if c0:
                    c0.release()
                self._post(self._log, f"[错误] 打不开相机 cam0={c0_i}, cam1={c1_i}")
                self._post(self._set_busy, False)
                return
            try:
                f0 = f1 = None
                for _ in range(6):
                    ok0, t0 = c0.read()
                    ok1, t1 = c1.read()
                    if ok0 and ok1:
                        f0, f1 = t0, t1
                if f0 is None or f1 is None:
                    raise RuntimeError("未采集到双目画面")
                det = detect_camera_order_from_frames(f0, f1, self.model0, self.model1)
                if det.get("ok") and det.get("swapped"):
                    f0, f1 = f1, f0
                    def _fix():
                        self.cam0_var.set(c1_i)
                        self.cam1_var.set(c0_i)
                        self._log(f"[自动纠偏] 检测到左右眼反了，已切换为 cam0={c1_i}, cam1={c0_i}")
                    self._post(_fix)

                targets: dict[str, dict[str, Any]] = {}
                vis0, vis1 = f0.copy(), f1.copy()

                # 1) 共同 ArUco 码（同步三角化全部 4 个亚像素角点，零黑框厚度视差！）
                a0 = {m["id"]: m for m in detect_aruco_markers(f0)}
                a1 = {m["id"]: m for m in detect_aruco_markers(f1)}
                scan_aruco_map: dict[str, Any] = {}
                for mid in sorted(set(a0) & set(a1)):
                    p0, p1 = a0[mid]["center"], a1[mid]["center"]
                    q, gap, ang = triangulate(self.model0, p0, self.model1, p1)
                    corners_q = []
                    for c0_pt, c1_pt in zip(a0[mid]["corners"], a1[mid]["corners"]):
                        cq, _, _ = triangulate(self.model0, c0_pt, self.model1, c1_pt)
                        corners_q.append([round(float(v), 2) for v in cq])
                    if float(gap) <= 15.0:
                        scan_aruco_map[str(int(mid))] = {
                            "center": [round(float(v), 2) for v in q],
                            "corners": corners_q,
                        }
                    key = f"ArUco#{mid}  Q=({q[0]:.1f},{q[1]:.1f},{q[2]:.1f}) gap={gap:.1f} [含4角点]"
                    targets[key] = {
                        "label": f"ArUco#{mid}",
                        "q_xyz": [round(float(v), 2) for v in q],
                        "corners_q": corners_q,
                        "gap": round(float(gap), 2),
                    }
                    for v, pt, cs in ((vis0, p0, a0[mid]["corners"]), (vis1, p1, a1[mid]["corners"])):
                        pts_i = np.rint(np.asarray(cs)).astype(np.int32)
                        cv2.polylines(v, [pts_i], True, (0, 255, 255), 2, cv2.LINE_AA)
                        for cpt in pts_i:
                            cv2.circle(v, tuple(cpt.tolist()), 3, (0, 140, 255), -1)
                        cx, cy = int(round(pt[0])), int(round(pt[1]))
                        cv2.drawMarker(v, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
                        cv2.putText(v, f"A#{mid}", (cx + 6, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

                # 2) 用 main/profiles.json + 自适应 ArUco 工作区检测 1层/2层物块并按最小射线 gap 自动配对
                from .pipeline import adapt_profile_roi

                prof_p = REPO_ROOT / "main/profiles.json"
                p0_cfg, _ = adapt_profile_roi(f0, load_profile("cam0", path=prof_p))
                p1_cfg, _ = adapt_profile_roi(f1, load_profile("cam1", path=prof_p))
                b0s = detect_blocks(f0, p0_cfg, camera_id="cam0", frame_id=1)
                b1s = detect_blocks(f1, p1_cfg, camera_id="cam1", frame_id=1)
                comp_cur = SpatialCompensationModel.load_default(DEFAULT_COMP_PATH)
                q_a1_now = targets.get(next((k for k, v in targets.items() if v["label"] == "ArUco#1"), ""), {}).get("q_xyz")
                used1 = set()
                blk_idx = 0
                for c0_blk in b0s:
                    best_j, best_q, best_gap = None, None, 999.0
                    for j, c1_blk in enumerate(b1s):
                        if j in used1:
                            continue
                        try:
                            q, gap, ang = triangulate(self.model0, c0_blk["center_px"], self.model1, c1_blk["center_px"])
                        except Exception:
                            continue
                        if gap < best_gap and gap <= 12.0 and ang >= 5.0 and -60.0 <= q[2] <= 115.0:
                            best_j, best_q, best_gap = j, q, gap
                    if best_j is not None:
                        used1.add(best_j)
                        blk_idx += 1
                        bz = comp_cur.predict_board_height_mm(best_q, anchor_aruco1_q=q_a1_now)
                        lyr_tag = f"[{bz['layers']}层≈{bz['h_real_mm']:.0f}mm]" if bz is not None else ""
                        key = f"物块#{blk_idx}{lyr_tag} Q=({best_q[0]:.1f},{best_q[1]:.1f},{best_q[2]:.1f}) gap={best_gap:.1f}"
                        targets[key] = {"label": f"Block#{blk_idx}", "q_xyz": [round(float(v), 2) for v in best_q], "gap": round(float(best_gap), 2)}
                        for v, pt in ((vis0, c0_blk["center_px"]), (vis1, b1s[best_j]["center_px"])):
                            cx, cy = int(round(pt[0])), int(round(pt[1]))
                            cv2.drawMarker(v, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
                            cv2.putText(v, f"B#{blk_idx}", (cx + 6, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

                panel = cv2.hconcat([vis0, vis1])
                def _apply():
                    self.detected_targets = targets
                    if scan_aruco_map:
                        self.last_aruco_map = scan_aruco_map
                    keys = list(targets.keys())
                    self.target_cb.configure(values=keys)
                    if keys:
                        self.target_var.set(keys[0])
                    self._show_bgr(panel)
                    self._log(f"[扫描完成] 发现 {len(keys)} 个双目配对目标（黄色=ArUco，绿色=物块中心）。请在下拉框选一个，再手拖吸嘴贴到它正中心。")
                self._post(_apply)
            except Exception as exc:
                self._post(self._log, f"[扫描失败] {exc}")
            finally:
                c0.release()
                c1.release()
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _on_toggle_release(self):
        if self.busy:
            return
        if not self.servos_released:
            if not messagebox.askyesno("松力提醒", "即将松开舵机力矩以便手拖吸嘴对准目标点！\n请先用手扶稳机械臂再点“是”。"):
                return
            self._set_busy(True)
            def do_rel():
                try:
                    mc = self._open_arm()
                    try:
                        mc.release_all_servos()
                    finally:
                        mc.close()
                    self.servos_released = True
                    self._post(self.btn_release.configure, text="2. 拖到位了 -> 点我恢复锁力", bg="#22c55e", fg="#06210f")
                    self._post(self._log, "[松力] 请用手把吸嘴正中心竖直贴到选中的目标点中心，贴稳后点绿色按钮恢复锁力。")
                except Exception as exc:
                    self._post(self._log, f"[松力失败] {exc}")
                finally:
                    self._post(self._set_busy, False)
            threading.Thread(target=do_rel, daemon=True).start()
        else:
            self._set_busy(True)
            def do_lock():
                try:
                    mc = self._open_arm()
                    try:
                        mc.focus_all_servos()
                        time.sleep(0.3)
                        c = mc.get_coords()
                    finally:
                        mc.close()
                    self.servos_released = False
                    self._post(self.btn_release.configure, text="2. 松力手拖对准吸嘴", bg="#ef4444", fg="#ffffff")
                    self._post(self._log, f"[已锁力] 当前贴合位姿 coords={c}，请点【3. 记录当前贴合点】。")
                except Exception as exc:
                    self._post(self._log, f"[锁力失败] {exc}")
                finally:
                    self._post(self._set_busy, False)
            threading.Thread(target=do_lock, daemon=True).start()

    def _on_record_sample(self):
        if self.busy:
            return
        if self.servos_released:
            messagebox.showwarning("请先锁力", "请先点击绿色按钮恢复锁力再采样！")
            return
        key = self.target_var.get()
        if key not in self.detected_targets:
            messagebox.showwarning("未选目标", "请先点击【1. 拍图识别桌面目标】并选择一个标定目标。")
            return
        tgt = self.detected_targets[key]
        rec_led = bool(self.record_led_var.get())
        c0_i, c1_i = int(self.cam0_var.get()), int(self.cam1_var.get())
        self._set_busy(True)
        self._log(f"正在记录样本 {tgt['label']}（{'含抬起 z=145 视觉调直+LED 3D' if rec_led else '仅记录贴合法兰坐标'}）...")

        def worker():
            mc = None
            c0 = c1 = None
            try:
                mc = self._open_arm()
                cur = mc.get_coords()
                if not isinstance(cur, (list, tuple)) or len(cur) != 6 or cur[0] == -1:
                    raise RuntimeError("读不到当前法兰坐标")
                cur = [float(v) for v in cur]
                # 检查 rz 是否与首个样本保持一致（吸嘴有偏心，手拖时大幅旋转 J6/rz 会把偏心旋转混进仿射缩放里！）
                if self.samples and self.samples[0].get("ori"):
                    ref_rz = float(self.samples[0]["ori"][2])
                    drz = abs(_wrap_deg(cur[5] - ref_rz))
                    if drz > 15.0:
                        self._post(
                            self._log,
                            f"[警告：rz 偏转过大！] 第 1 点 rz={ref_rz:.1f}°，当前 rz={cur[5]:.1f}°（相差 {drz:.1f}° > 15°）！"
                            "因为吸嘴有偏心，标定各点时请保持气管出口朝向大致一致，否则仿射矩阵会歪！",
                        )
                lbl_save = str(tgt["label"])
                if lbl_save.startswith("Block") and cur[2] >= 135.0:
                    lbl_save = lbl_save.replace("Block", "Blk2L", 1)
                sample: dict[str, Any] = {
                    "label": lbl_save,
                    "q_xyz": list(tgt["q_xyz"]),
                    "corners_q": tgt.get("corners_q"),
                    "flange_xy": [round(cur[0], 2), round(cur[1], 2)],
                    "flange_z": round(cur[2], 2),
                    "ori": [round(cur[3], 2), round(cur[4], 2), round(cur[5], 2)],
                    "normal": [0.0, 0.0, 1.0],
                    "led_xyz": None,
                }

                if rec_led:
                    # 原地直抬到 z=145mm（保持当前 XY 和姿态），用双目 25 点绿灯测倾角并记 LED 3D 中心
                    import arm_util as au
                    hover_z = max(145.0, cur[2] + 35.0)
                    a = au.read_angles(mc)
                    ik = mc.solve_inv_kinematics([cur[0], cur[1], hover_z, cur[3], cur[4], cur[5]], a) if a else None
                    if isinstance(ik, (list, tuple)) and len(ik) == 6 and all(float(v) != -1 for v in ik):
                        mc.send_angles([float(v) for v in ik], 16, _async=True)
                        au.wait_angles(mc, [float(v) for v in ik], tol=2.5, timeout=10.0)
                        time.sleep(0.4)
                        c0 = _open_cam(c0_i, 1280, 720, use_mjpg=True)
                        c1 = _open_cam(c1_i, 1280, 720, use_mjpg=True) if c0 is not None else None
                        if c0 is not None and c1 is not None:
                            mc.set_color(0, 140, 0)
                            time.sleep(0.25)
                            def _gp():
                                ok0, t0 = c0.read()
                                ok1, t1 = c1.read()
                                return (t0, t1) if (ok0 and ok1) else None
                            lvl = fast_visual_level_arm(
                                mc, _gp, self.model0, self.model1,
                                [cur[0], cur[1], hover_z], cur[3:6],
                                log_cb=lambda m: self._post(self._log, m),
                            )
                            # 调平完成后再抓一帧记录 LED 3D 中心与真实法向量
                            from .led_tilt_probe import run_on_frames
                            for _ in range(10):
                                _gp()
                            p = _gp()
                            if p is not None:
                                m_led = run_on_frames(p[0], p[1], self.model0, self.model1, "green",
                                                      REPO_ROOT / "integration/outputs/led_tilt", tag=f"calib_{tgt['label']}")
                                if m_led is not None:
                                    f25 = m_led["fit_25dots"]
                                    sample["normal"] = f25["normal"]
                                    sample["led_xyz"] = f25["center_xyz_mm"]
                                    # 若手拖贴合时本身有点歪，用调平后的法向量差反推完全竖直时的法兰坐标
                                    if lvl.get("ok") and lvl.get("leveled_ori"):
                                        sample["ori"] = [round(float(v), 2) for v in lvl["leveled_ori"]]
                                    vis_img = cv2.imread(m_led["vis_path"])
                                    if vis_img is not None:
                                        self._post(self._show_bgr, vis_img)

                def _done():
                    self.samples.append(sample)
                    self._refresh_samples_list()
                    self._log(f"[采样成功] 已录入 #{len(self.samples)} {sample['label']}：Q={sample['q_xyz']} -> F={sample['flange_xy']}, LED={sample['led_xyz']}")
                self._post(_done)
            except Exception as exc:
                self._post(self._log, f"[采样失败] {exc}")
            finally:
                if c0 is not None:
                    c0.release()
                if c1 is not None:
                    c1.release()
                if mc is not None:
                    try:
                        mc.close()
                    except Exception:
                        pass
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _refresh_status_card(self):
        comp = SpatialCompensationModel.load_default(DEFAULT_COMP_PATH)
        xy_s = (
            f"✓ {comp.mode} ({len(comp.samples)}点, RMSE={comp.train_rmse_mm:.2f}mm)"
            if comp.mode != "tool_xy_fallback" and comp.train_rmse_mm is not None
            else f"○ {comp.describe()}"
        )
        bz = self.board_z_model
        if isinstance(bz, dict) and bz.get("quad_coef"):
            bz_s = f"✓ {bz.get('n_points', 0)}点 ({bz.get('raw_qz_span_mm', 0):.0f}mm->RMSE {bz.get('quad_rmse_mm', 0):.2f}mm)"
        else:
            bz_s = "○ 未标定（点 A 键 3 秒）"
        tf = self.tilt_ff_model
        if isinstance(tf, dict) and tf.get("rx_coef"):
            tf_s = f"✓ {tf.get('n_points', 0)}点 (RMSE={tf.get('rmse_deg', 0):.2f}°, 0秒前馈)"
        else:
            tf_s = "○ 未标定（点 B 键 35 秒）"
        hz = load_high_z_tilt_ref()
        hz_s = f"✓ 已生效 (扣 {hz.get('apparent_bias_total_deg', '?')}°)" if hz is not None else "○ 未标定（点 C 键 10 秒）"
        cov = analyze_samples_3d_coverage(self.samples)
        cnt = cov["counts"]
        cov_tag = "✓ 3D立体充足" if cov["healthy_3d"] else "⚠ 缺2层点(近共面!)"
        cov_s = f"0层:{cnt[0]} | 1层:{cnt[1]} | 2层:{cnt[2]}  {cov_tag} (非共面={cov['plane_rmse_mm']:.1f}mm)"
        self.status_lbl.configure(
            text=f"1) 3D落点: {xy_s}\n   层覆盖: {cov_s}\n2) 木板消Qz: {bz_s}\n3) 前馈倾角: {tf_s}\n4) z=166零点: {hz_s}"
        )

    def _persist_model_extras(self) -> Path:
        """把最新标定的 board_z_model / tilt_ff_model 合并写入 spatial_comp.json，不丢已有 3D 落点模型。"""
        comp = SpatialCompensationModel.load_default(DEFAULT_COMP_PATH)
        comp.board_z_model = self.board_z_model
        comp.tilt_ff_model = self.tilt_ff_model
        return comp.save(DEFAULT_COMP_PATH)

    def _on_calib_wood_qz(self):
        """A. 全自动木板平面消 Qz 误差（3 秒）：取整个木头色工作区 300~500 点拟合二次零曲面 + 真实高度比例。"""
        if self.busy:
            return
        self._set_busy(True)
        c0_i, c1_i = int(self.cam0_var.get()), int(self.cam1_var.get())
        self._log("【A. 木板平面消Qz】正在拍双目画面并在整个黄色木板表面密集取点...")

        def worker():
            c0 = _open_cam(c0_i, 640, 480)
            c1 = _open_cam(c1_i, 640, 480) if c0 is not None else None
            if c0 is None or c1 is None:
                if c0:
                    c0.release()
                self._post(self._log, f"[木板消Qz失败] 打不开双目相机 cam0={c0_i}, cam1={c1_i}")
                self._post(self._set_busy, False)
                return
            try:
                f0 = f1 = None
                for _ in range(8):
                    ok0, t0 = c0.read()
                    ok1, t1 = c1.read()
                    if ok0 and ok1:
                        f0, f1 = t0, t1
                if f0 is None or f1 is None:
                    raise RuntimeError("未采集到双目图像")
                det = detect_camera_order_from_frames(f0, f1, self.model0, self.model1)
                if det.get("ok") and det.get("swapped"):
                    f0, f1 = f1, f0
                    self._post(self.cam0_var.set, c1_i)
                    self._post(self.cam1_var.set, c0_i)
                    self._post(self._log, f"[自动纠偏] 左右眼反了，已自动交换为 cam0={c1_i}, cam1={c0_i}")

                bz_model, panel = calibrate_wood_board_z_surface(
                    f0, f1, self.model0, self.model1,
                    samples=self.samples,
                    block_height_mm=38.0,
                )
                self.board_z_model = bz_model
                saved = self._persist_model_extras()

                def _done():
                    self._show_bgr(panel)
                    self._refresh_status_card()
                    self._log(
                        f"[木板消Qz成功！] 采集 {bz_model['n_points']} 个木板表面点 (ArUco={bz_model['common_aruco']}) | "
                        f"原始 Qz 假斜坡 {bz_model['raw_qz_span_mm']:.1f}mm ({bz_model['raw_qz_min_mm']:+.1f}~{bz_model['raw_qz_max_mm']:+.1f}) "
                        f"-> 压平后残差 RMSE={bz_model['quad_rmse_mm']:.2f}mm！"
                        f"（已用 {bz_model['n_scale_blocks']} 个 1 层块标定真实高度比例 -> 写入 {saved.name}）"
                    )
                self._post(_done)
            except Exception as exc:
                self._post(self._log, f"[木板消Qz失败] {exc}")
            finally:
                c0.release()
                c1.release()
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _on_calib_high_z(self):
        """C. 10 秒一键标定 z=166mm 高空调平零点。"""
        if self.busy:
            return
        if self.servos_released:
            messagebox.showwarning("请先锁力", "请先点绿色按钮恢复锁力再标定！")
            return
        if not messagebox.askyesno(
            "标定 z=166mm 高空零点",
            "请确认黄板中央上方无叠块！\n机械臂将在 z=143mm 调平后垂直抬至 z=166mm 记录高空零点（约 10 秒）。\n是否开始？",
        ):
            return
        self._set_busy(True)
        c0_i, c1_i = int(self.cam0_var.get()), int(self.cam1_var.get())
        self._log("【C. 标z=166高空零点】正在启动 1280x720 宽视野标定...")

        def worker():
            c0 = c1 = None
            mc = None
            try:
                from .arm_wrapper import RealArmController
                from .pipeline import load_integration_config

                c0 = _open_cam(c0_i, 1280, 720, use_mjpg=True)
                c1 = _open_cam(c1_i, 1280, 720, use_mjpg=True) if c0 is not None else None
                if c0 is None or c1 is None:
                    raise RuntimeError(f"打不开双目相机 cam0={c0_i}, cam1={c1_i}")
                # 自动校验左右眼
                f0 = f1 = None
                for _ in range(5):
                    ok0, t0 = c0.read()
                    ok1, t1 = c1.read()
                    if ok0 and ok1:
                        f0, f1 = t0, t1
                swapped = False
                if f0 is not None and f1 is not None:
                    det = detect_camera_order_from_frames(f0, f1, self.model0, self.model1)
                    if det.get("ok") and det.get("swapped"):
                        swapped = True
                        self._post(self.cam0_var.set, c1_i)
                        self._post(self.cam1_var.set, c0_i)

                def _gp():
                    ok0, t0 = c0.read()
                    ok1, t1 = c1.read()
                    if not (ok0 and ok1):
                        return None
                    return (t1, t0) if swapped else (t0, t1)

                cfg = load_integration_config()
                comp = SpatialCompensationModel.load_default(DEFAULT_COMP_PATH)
                arm = RealArmController(cfg.get("arm", {}), comp.ref_ori)
                mc = arm._open()
                res = calibrate_high_z_tilt_ref(
                    mc, _gp, self.model0, self.model1,
                    ref_ori=comp.ref_ori if comp.mode != "tool_xy_fallback" else None,
                    move_fn=lambda m, xyz, ori, spd: arm._safe_move_to(m, xyz, ori, spd),
                    log_cb=lambda m: self._post(self._log, m),
                )
                try:
                    arm._park_above_bin_d(mc)
                except Exception:
                    pass
                vis_p = res.get("vis_path")
                if vis_p:
                    img = cv2.imread(str(vis_p))
                    if img is not None:
                        self._post(self._show_bgr, img)
                self._post(self._refresh_status_card)
            except Exception as exc:
                self._post(self._log, f"[标z=166高空零点失败] {exc}")
            finally:
                if mc is not None:
                    try:
                        mc.close()
                    except Exception:
                        pass
                if c0 is not None:
                    c0.release()
                if c1 is not None:
                    c1.release()
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _on_calib_tilt_ff(self):
        """B. 全自动 5 点前馈倾角标定（~35 秒，零手拖）：自动扫黄板 5 点调平，拟合 (x,y)->(rx*,ry*) 0 秒前馈模型！"""
        if self.busy:
            return
        if self.servos_released:
            messagebox.showwarning("请先锁力", "请先点绿色按钮恢复锁力再标定！")
            return
        # 统一在 z=143mm 标定甜区扫描（双目全桌面零假倾角、视野最宽，保证 5 个点全部 100% 落在双目清晰甜区内！）
        z_sweep = 143.0
        if not messagebox.askyesno(
            "全自动 5 点前馈倾角标定",
            f"请确认黄板工作区已清空（无叠块遮挡）！\n\n"
            f"机械臂将在 z={z_sweep:.0f}mm（双目零畸变甜区）自动飞往黄板 5 个代表点（中心 + 4 角安全甜区），\n"
            f"逐点执行 25 点 LED 视觉闭环调平并拟合全空间前馈倾角曲面（约 35 秒，全程无需手拖）。\n"
            "完成后，每次抓取到位 0 秒即已笔直（连边缘看不全 LED 的角落也能自动摆正）！\n\n是否开始？",
        ):
            return
        self._set_busy(True)
        c0_i, c1_i = int(self.cam0_var.get()), int(self.cam1_var.get())
        self._log(f"【B. 全自动5点前馈倾角】开始在 z={z_sweep:.0f}mm 扫描黄板 5 个代表点...")

        def worker():
            c0 = c1 = None
            mc = None
            try:
                from .arm_wrapper import RealArmController
                from .pipeline import load_integration_config

                c0 = _open_cam(c0_i, 1280, 720, use_mjpg=True)
                c1 = _open_cam(c1_i, 1280, 720, use_mjpg=True) if c0 is not None else None
                if c0 is None or c1 is None:
                    raise RuntimeError(f"打不开双目相机 cam0={c0_i}, cam1={c1_i}")
                f0 = f1 = None
                for _ in range(5):
                    ok0, t0 = c0.read()
                    ok1, t1 = c1.read()
                    if ok0 and ok1:
                        f0, f1 = t0, t1
                swapped = False
                if f0 is not None and f1 is not None:
                    det = detect_camera_order_from_frames(f0, f1, self.model0, self.model1)
                    if det.get("ok") and det.get("swapped"):
                        swapped = True
                        self._post(self.cam0_var.set, c1_i)
                        self._post(self.cam1_var.set, c0_i)

                def _gp():
                    ok0, t0 = c0.read()
                    ok1, t1 = c1.read()
                    if not (ok0 and ok1):
                        return None
                    return (t1, t0) if swapped else (t0, t1)

                cfg = load_integration_config()
                comp = SpatialCompensationModel.load_default(DEFAULT_COMP_PATH)
                arm = RealArmController(cfg.get("arm", {}), comp.ref_ori)
                rz_ref = float(comp.ref_ori[2]) if comp.ref_ori else 136.0
                base_ori = [179.0, 0.0, rz_ref]

                # 5 个经双目反投影严格验证、四周余量 >=85px 的黄板甜区代表点（避免下缘/右缘裁切）
                sweep_pts = [
                    ("中心", 186.0, -6.0),
                    ("左上", 204.0, 20.0),
                    ("右上", 204.0, -28.0),
                    ("左下", 170.0, 20.0),
                    ("右下", 170.0, -28.0),
                ]
                mc = arm._open()
                cur_c = mc.get_coords()
                if isinstance(cur_c, (list, tuple)) and len(cur_c) == 6 and cur_c[0] != -1 and float(cur_c[2]) < 195.0:
                    arm._safe_move_to(mc, [float(cur_c[0]), float(cur_c[1]), 202.0], cur_c[3:6], 18)

                collected: list[dict[str, Any]] = []
                last_ori = list(base_ori)
                for idx, (name, px, py) in enumerate(sweep_pts, 1):
                    self._post(self._log, f"[5点扫描 {idx}/5] 飞往 {name} ({px:.0f}, {py:.0f}, z={z_sweep:.0f}mm)...")
                    if idx == 1:
                        m_hi = arm._safe_move_to(mc, [px, py, 202.0], last_ori, 18)
                        if m_hi is not None:
                            last_ori[2] = float(m_hi[5])
                    moved = arm._safe_move_to(mc, [px, py, z_sweep], last_ori, 16)
                    if moved is None:
                        self._post(self._log, f"  [跳过] {name} ({px:.0f},{py:.0f}) 不可达")
                        continue
                    last_ori[2] = float(moved[5])
                    lvl = fast_visual_level_arm(
                        mc, _gp, self.model0, self.model1,
                        [float(moved[0]), float(moved[1]), float(moved[2])],
                        last_ori,
                        target_deg=1.0,
                        n_frames=6,
                        flush_frames=10,
                        max_iters=4,
                        max_total_shift_deg=8.0,
                        allow_edge_rescue=False,
                        log_cb=lambda m: self._post(self._log, f"  {m}"),
                    )
                    if lvl.get("ok") and lvl.get("final_tilt_deg") is not None and float(lvl["final_tilt_deg"]) <= 2.0:
                        lo = [round(float(v), 2) for v in lvl["leveled_ori"]]
                        last_ori = list(lo)  # 用上一点的笔直姿态作为下一点初值，后续点往往 0~1 步秒过！
                        collected.append({
                            "name": name,
                            "xy": [round(float(moved[0]), 1), round(float(moved[1]), 1)],
                            "z": round(float(moved[2]), 1),
                            "leveled_ori": lo,
                            "init_tilt_deg": lvl.get("init_tilt_deg"),
                            "final_tilt_deg": lvl.get("final_tilt_deg"),
                        })
                        if lvl.get("vis_path"):
                            im = cv2.imread(str(lvl["vis_path"]))
                            if im is not None:
                                self._post(self._show_bgr, im)
                    else:
                        self._post(self._log, f"  [忽略] {name} 调平未收敛：{lvl.get('message')}")

                try:
                    arm._park_above_bin_d(mc)
                except Exception:
                    pass

                tf_model = fit_tilt_feedforward_model(collected, z_calib_mm=z_sweep, rz_ref=rz_ref)
                self.tilt_ff_model = tf_model
                saved = self._persist_model_extras()

                def _done():
                    self._refresh_status_card()
                    self._log(
                        f"[5点前馈倾角成功！] 有效 {tf_model['n_points']}/5 点 | "
                        f"全空间拟合残差 RMSE={tf_model['rmse_deg']:.2f}° (最大 {tf_model['max_err_deg']:.2f}°) | "
                        f"已保存到 {saved.name}！从此抓取到位 0 秒即已笔直！"
                    )
                self._post(_done)
            except Exception as exc:
                self._post(self._log, f"[5点前馈倾角失败] {exc}")
            finally:
                if mc is not None:
                    try:
                        mc.close()
                    except Exception:
                        pass
                if c0 is not None:
                    c0.release()
                if c1 is not None:
                    c1.release()
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _on_pop_sample(self):
        if self.samples:
            rem = self.samples.pop()
            self._refresh_samples_list()
            self._log(f"已撤销样本：{rem.get('label')}")

    def _on_clear_samples(self):
        if self.samples and messagebox.askyesno("确认清空", "确定清空当前所有标定样本吗？"):
            self.samples.clear()
            self._refresh_samples_list()
            self._log("已清空样本列表。")

    def _on_fit_prior_3d(self):
        """几何先验 3D 标定：自动展开 ArUco#1/#2 共 8 个零视差亚像素角点 + 方块顶面高点拟合 3D 全空间模型。"""
        if len(self.samples) < 2:
            messagebox.showwarning("样本不足", "请至少采 2 枚平面 ArUco（图钉）+ 1 个方块顶面高点（共 3 下贴合）！")
            return
        try:
            s_mm = float(self.marker_size_var.get())
            dx_txt = self.board_dx_var.get().strip()
            dy_txt = self.board_dy_var.get().strip()
            bdx = float(dx_txt) if dx_txt else None
            bdy = float(dy_txt) if dy_txt else None
            expanded, meta = expand_aruco_board_prior_samples(
                self.samples,
                marker_size_mm=s_mm,
                board_dx_mm=bdx,
                board_dy_mm=bdy,
            )
            if meta["n_added_corners"] == 0:
                messagebox.showwarning(
                    "缺少二维码角点数据",
                    "当前样本中未包含 ArUco 4 角点坐标（可能是旧样本）。\n请先点【1. 拍图识别】并重新录入 ArUco#1 / ArUco#2！",
                )
                return
            model = SpatialCompensationModel.fit_from_samples(
                expanded,
                nozzle_length_mm=float(self.nozzle_len_var.get()),
                allow_3d=True,
            )
            model.board_z_model = self.board_z_model
            model.tilt_ff_model = self.tilt_ff_model
            model.anchor_aruco_map = getattr(self, "last_aruco_map", None) or model.anchor_aruco_map
            saved = model.save(DEFAULT_COMP_PATH)
            self._refresh_status_card()
            chk = meta.get("diag_check")
            chk_s = (
                f" | 尺子/机械臂对角校验: 差={chk['dist_diff_mm']:+.1f}mm, 桌板转角={chk['board_yaw_deg']:+.2f}°"
                if chk else ""
            )
            self._log(
                f"[几何先验3D拟合成功！] 实采={meta['n_raw_samples']}点 + 展开零视差ArUco角点={meta['n_added_corners']}点 "
                f"-> 共{meta['n_total']}点 | 模式={model.mode} | RMSE={model.train_rmse_mm:.2f}mm | "
                f"LOO均值={model.loo_mean_mm if model.loo_mean_mm is not None else '-'}mm{chk_s}"
            )
            self._log(f"已保存到 {saved}，主演示 GUI 将自动加载生效！")
            messagebox.showinfo(
                "3D 几何先验标定已生效",
                f"拟合成功：{model.describe()}\n"
                f"（实采 {meta['n_raw_samples']} 点 + 自动展开 {meta['n_added_corners']} 个零黑框视差 ArUco 角点）\n"
                f"训练 RMSE = {model.train_rmse_mm:.2f} mm，LOO = {model.loo_mean_mm} mm\n\n"
                "现在回到主演示 GUI 即可直接生效！",
            )
        except Exception as exc:
            self._log(f"[几何先验拟合失败] {exc}")
            messagebox.showerror("拟合失败", str(exc))

    def _on_fit_model(self):
        if len(self.samples) < 3:
            messagebox.showwarning("样本不足", f"当前只有 {len(self.samples)} 个点，请至少采集 3~4 个分布于黄板不同区域的点再拟合！")
            return
        try:
            model = SpatialCompensationModel.fit_from_samples(
                self.samples,
                nozzle_length_mm=float(self.nozzle_len_var.get()),
            )
            model.board_z_model = self.board_z_model
            model.tilt_ff_model = self.tilt_ff_model
            model.anchor_aruco_map = getattr(self, "last_aruco_map", None) or model.anchor_aruco_map
            saved = model.save(DEFAULT_COMP_PATH)
            self._refresh_status_card()
            self._log(
                f"[拟合成功！] 模式={model.mode} | 样本数={len(self.samples)} | "
                f"训练RMSE={model.train_rmse_mm:.2f}mm | "
                f"留一交叉验证 LOO均值={model.loo_mean_mm if model.loo_mean_mm is not None else '-'}mm "
                f"(最大={model.loo_max_mm if model.loo_max_mm is not None else '-'}mm) | "
                f"LED闭环XY={'已启用' if model.led_A is not None else '未启用'}"
            )
            self._log(f"已保存到 {saved}，主抓取演示 GUI 将自动加载生效！")
            messagebox.showinfo(
                "全空间补偿已生效",
                f"拟合成功：{model.describe()}\n\n"
                f"保存路径：{saved}\n"
                "现在回到主演示 GUI 直接试抓即可自动应用全空间补偿！",
            )
        except Exception as exc:
            self._log(f"[拟合失败] {exc}")
            messagebox.showerror("拟合失败", str(exc))

    def _on_verify_aruco1(self):
        """一键验准：用当前已保存的全空间补偿模型飞去轻触并吸取左上角 ArUco#1，直观检查定位准度。"""
        if self.busy:
            return
        if self.servos_released:
            messagebox.showwarning("请先锁力", "当前舵机处于松力状态，请先点绿色按钮恢复锁力再验准！")
            return

        # 优先取刚拍图识别出的最新 ArUco#1 坐标，否则回退到已采样本里的 ArUco#1
        q_a1 = None
        for tgt in self.detected_targets.values():
            if tgt.get("label") == "ArUco#1":
                q_a1 = list(tgt["q_xyz"])
                break
        if q_a1 is None:
            for s in reversed(self.samples):
                if s.get("label") == "ArUco#1":
                    q_a1 = list(s["q_xyz"])
                    break
        if q_a1 is None:
            messagebox.showwarning("未找到 ArUco#1", "请先点【1. 拍图识别桌面目标】，确认画面中检测到左上角 ArUco#1！")
            return

        comp = SpatialCompensationModel.load_default(DEFAULT_COMP_PATH)
        tip_xy = comp.predict_flange_xy(q_a1, anchor_aruco1_q=q_a1)
        flange_xy = comp.predict_flange_xy(q_a1, current_ori=comp.ref_ori, anchor_aruco1_q=q_a1)
        if not messagebox.askyesno(
            "确认验准：去吸左上角 ArUco#1",
            f"即将用当前标定模型（{comp.describe()}，L={comp.nozzle_length_mm:.0f}mm）\n"
            f"驱动真机机械臂飞向左上角 ArUco#1 并缓慢下压轻触吸取 2.5 秒：\n\n"
            f"  双目 Q = ({q_a1[0]:.1f}, {q_a1[1]:.1f}, {q_a1[2]:.1f}) mm\n"
            f"  预测吸嘴尖端 = ({tip_xy[0]:.1f}, {tip_xy[1]:.1f}) mm\n"
            f"  预测法兰坐标 = ({flange_xy[0]:.1f}, {flange_xy[1]:.1f}) mm\n\n"
            "请确认工作区上方无障碍物后点“是”。",
        ):
            return

        self._set_busy(True)
        self._log(
            f"[验准开始] 飞往左上角 ArUco#1：Q=({q_a1[0]:.1f},{q_a1[1]:.1f},{q_a1[2]:.1f}) "
            f"-> 吸嘴尖端=({tip_xy[0]:.1f},{tip_xy[1]:.1f}), 法兰=({flange_xy[0]:.1f},{flange_xy[1]:.1f})"
        )

        def worker():
            try:
                from .arm_wrapper import RealArmController
                from .pipeline import load_integration_config

                cfg = load_integration_config()
                arm = RealArmController(cfg.get("arm", {}), self.model0.orientation or [179.0, 0.0, 140.0])
                res, diag = arm.probe_and_suck_point(
                    q_a1,
                    label="ArUco#1",
                    start_z=145.0,
                    floor_z=74.0,
                    suck_hold_s=2.5,
                    anchor_aruco1_q=q_a1,
                    log_cb=lambda m: self._post(self._log, m),
                )
                cp = diag.get("contact_pose")
                if res.success:
                    self._post(
                        self._log,
                        f"[验准完成] {res.message} | 触碰实测={cp}（请目视核对吸嘴是否正中压在 ArUco#1 十字中心）",
                    )
                else:
                    self._post(self._log, f"[验准未贴合] code={res.error_code}, {res.message}")
            except Exception as exc:
                self._post(self._log, f"[验准异常] {exc}")
            finally:
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()


def main() -> int:
    parser = argparse.ArgumentParser(description="全空间落点补偿 4 点标定 GUI")
    parser.add_argument("--cam0", type=int, default=None)
    parser.add_argument("--cam1", type=int, default=None)
    args = parser.parse_args()

    root = tk.Tk()
    SpatialCalibGUI(root, cam0_idx=args.cam0, cam1_idx=args.cam1)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
