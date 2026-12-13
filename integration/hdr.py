# -*- coding: utf-8 -*-
"""自适应多帧降噪与 Mertens HDR 曝光融合模块。

支持三种工作模式：
  1. 硬件真·多曝光 HDR（hardware_mertens）：
     相机支持手动曝光时，依次抓取欠曝 / 正常 / 过曝三帧，
     用 OpenCV Mertens Exposure Fusion（Mertens et al., 2007）直接融合高动态范围图像。
  2. 软件多帧降噪 + 虚拟多曝光 HDR（software_mertens）：
     普通 UVC 相机锁死自动曝光（或离线单帧图）时，先对多帧求均值去噪，
     再根据当前画面亮度自适应生成 3 档虚拟曝光分支并送入 Mertens 曝光融合，
     在恢复暗部边缘与压制过曝高光的同时保持色彩自然（避免干扰 CLIP 颜色判断）。
  3. 硬件调光能力自动探测（probe_exposure_support）：
     不只相信 OpenCV cap.set() 的返回值（很多 UVC 驱动会假返回 True），
     而是实测切换曝光前后画面真实亮度差是否达到阈值。

单独探测现场相机是否支持手动调光（仓库根目录运行）：
    python -m integration.hdr --probe --cam 1
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import cv2
import numpy as np


@dataclass
class ExposureStats:
    mean_luma: float
    p05_luma: float
    p95_luma: float
    dark_ratio: float
    bright_ratio: float
    needs_hdr: bool
    condition: str  # "normal" | "underexposed" | "overexposed" | "high_contrast"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_luma": round(self.mean_luma, 1),
            "p05_luma": round(self.p05_luma, 1),
            "p95_luma": round(self.p95_luma, 1),
            "dark_ratio": round(self.dark_ratio, 3),
            "bright_ratio": round(self.bright_ratio, 3),
            "needs_hdr": self.needs_hdr,
            "condition": self.condition,
        }


def assess_exposure(frame_bgr: np.ndarray, roi_norm: Optional[Sequence[Sequence[float]]] = None) -> ExposureStats:
    """评估当前画面（优先按工作区 ROI）的光照与动态范围状况。"""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if roi_norm is not None and len(roi_norm) >= 3:
        mask = np.zeros((h, w), dtype=np.uint8)
        poly = np.rint(np.asarray(roi_norm, np.float32) * [w - 1, h - 1]).astype(np.int32)
        cv2.fillPoly(mask, [poly], 255)
        vals = gray[mask > 0]
        if vals.size == 0:
            vals = gray.ravel()
    else:
        vals = gray.ravel()

    mean_l = float(vals.mean())
    p05, p95 = [float(x) for x in np.percentile(vals, [5, 95])]
    dark_ratio = float((vals < 45).mean())
    bright_ratio = float((vals > 235).mean())

    if mean_l < 85.0 or dark_ratio > 0.35:
        cond, need = "underexposed", True
    elif mean_l > 195.0 or bright_ratio > 0.28:
        cond, need = "overexposed", True
    elif (p95 - p05) > 215.0 and dark_ratio > 0.12 and bright_ratio > 0.12:
        cond, need = "high_contrast", True
    else:
        cond, need = "normal", False

    return ExposureStats(
        mean_luma=mean_l,
        p05_luma=p05,
        p95_luma=p95,
        dark_ratio=dark_ratio,
        bright_ratio=bright_ratio,
        needs_hdr=need,
        condition=cond,
    )


def temporal_denoise(frames_bgr: Sequence[np.ndarray]) -> np.ndarray:
    """静止桌面多帧时间平均降噪，有效压制暗光传感器噪声。"""
    if not frames_bgr:
        raise ValueError("frames_bgr cannot be empty")
    if len(frames_bgr) == 1:
        return frames_bgr[0].copy()
    acc = np.mean([f.astype(np.float32) for f in frames_bgr], axis=0)
    return np.clip(acc, 0, 255).astype(np.uint8)


def _apply_gain_gamma(frame_bgr: np.ndarray, gain: float, gamma: float) -> np.ndarray:
    """用查找表（LUT）对图像做平滑的亮度增益与伽马映射。"""
    x = np.arange(256, dtype=np.float32) / 255.0
    y = np.clip((x * gain) ** gamma, 0.0, 1.0)
    lut = np.rint(y * 255.0).astype(np.uint8)
    return cv2.LUT(frame_bgr, lut)


def merge_mertens_frames(
    frames_bgr: Sequence[np.ndarray],
    *,
    contrast_weight: float = 1.0,
    saturation_weight: float = 1.0,
    exposure_weight: float = 1.0,
) -> np.ndarray:
    """OpenCV Mertens 曝光融合（无需响应曲线标定，适合真多曝光与虚拟多曝光）。"""
    mertens = cv2.createMergeMertens(
        contrast_weight=float(contrast_weight),
        saturation_weight=float(saturation_weight),
        exposure_weight=float(exposure_weight),
    )
    fused = mertens.process(list(frames_bgr))
    # Mertens 输出可能略超出 [0, 1]，按分位数温和归一化避免色偏或截断
    lo, hi = np.percentile(fused, [0.5, 99.5])
    if hi - lo > 1e-4:
        fused = (fused - lo) / (hi - lo)
    return np.clip(fused * 255.0, 0, 255).astype(np.uint8)


def software_hdr_enhance(
    frames_or_single: np.ndarray | Sequence[np.ndarray],
    *,
    roi_norm: Optional[Sequence[Sequence[float]]] = None,
    contrast_weight: float = 1.0,
    saturation_weight: float = 1.0,
    exposure_weight: float = 1.0,
    clahe_clip: float = 1.8,
) -> tuple[np.ndarray, ExposureStats]:
    """软件自适应 HDR：多帧去噪 + 基于当前亮度的虚拟 3 档曝光 Mertens 融合 + 温和局部对比度恢复。"""
    if isinstance(frames_or_single, np.ndarray):
        base = frames_or_single.copy()
    else:
        base = temporal_denoise(frames_or_single)

    stats = assess_exposure(base, roi_norm=roi_norm)
    mean_l = max(12.0, stats.mean_luma)

    # 1. 根据当前画面实际亮度构造自适应虚拟曝光括号 [暗档, 校正中档, 亮档]
    if stats.condition == "underexposed":
        # 欠曝时：重点拉高暗部细节并恢复方块边界梯度
        mid_gain = min(2.6, 130.0 / mean_l)
        bracket = [
            _apply_gain_gamma(base, gain=mid_gain * 0.75, gamma=0.95),
            _apply_gain_gamma(base, gain=mid_gain, gamma=0.82),
            _apply_gain_gamma(base, gain=min(3.2, mid_gain * 1.35), gamma=0.72),
        ]
    elif stats.condition == "overexposed":
        # 过曝/强反光时：压低高光、拉回中间调，避免白边与贴图过曝泛白
        mid_gain = max(0.55, 125.0 / mean_l)
        bracket = [
            _apply_gain_gamma(base, gain=mid_gain * 0.78, gamma=1.45),
            _apply_gain_gamma(base, gain=mid_gain, gamma=1.22),
            _apply_gain_gamma(base, gain=min(1.05, mid_gain * 1.15), gamma=1.0),
        ]
    else:
        # 正常或高反差场景：经典三档对称曝光融合，同时兼顾暗影与反光区
        bracket = [
            _apply_gain_gamma(base, gain=0.85, gamma=1.35),
            base,
            _apply_gain_gamma(base, gain=1.25, gamma=0.75),
        ]

    fused = merge_mertens_frames(
        bracket,
        contrast_weight=contrast_weight,
        saturation_weight=saturation_weight,
        exposure_weight=exposure_weight,
    )

    # 2. 在 Lab 的 L 亮度通道做温和 CLAHE，只增强局部明暗边缘，不破坏 ab 色度（保护 CLIP 颜色识别）
    if clahe_clip > 0:
        lab = cv2.cvtColor(fused, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        # 温和混合 50%，防止把桌面细微纹理过度放大成假边缘
        l_out = cv2.addWeighted(l_ch, 0.5, l_eq, 0.5, 0)
        fused = cv2.cvtColor(cv2.merge([l_out, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    return fused, stats


def probe_exposure_support(
    cap: cv2.VideoCapture,
    exposure_values: Sequence[float] = (-8.0, -5.0, -2.0),
    settle_frames: int = 8,
    min_luma_span: float = 15.0,
) -> dict[str, Any]:
    """实测当前摄像头是否真正支持手动调曝光（通过像素真实亮度变化判定）。"""
    orig_auto = cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
    orig_exp = cap.get(cv2.CAP_PROP_EXPOSURE)

    # 不同后端关闭自动曝光的值不同：Windows DSHOW 常用 0.25，Linux V4L2 常用 1，部分驱动用 0
    for manual_flag in (0.25, 1.0, 0.0):
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual_flag)

    measurements = []
    for ev in exposure_values:
        set_ok = cap.set(cv2.CAP_PROP_EXPOSURE, float(ev))
        frame = None
        for _ in range(max(1, settle_frames)):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
            time.sleep(0.03)
        readback = cap.get(cv2.CAP_PROP_EXPOSURE)
        luma = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()) if frame is not None else None
        measurements.append({
            "requested_ev": float(ev),
            "set_returned": bool(set_ok),
            "readback_ev": float(readback),
            "mean_luma": round(luma, 2) if luma is not None else None,
        })

    # 恢复原设置
    try:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, orig_auto)
        if orig_exp != 0:
            cap.set(cv2.CAP_PROP_EXPOSURE, orig_exp)
    except Exception:
        pass

    lumas = [m["mean_luma"] for m in measurements if m["mean_luma"] is not None]
    span = (max(lumas) - min(lumas)) if len(lumas) >= 2 else 0.0
    supported = span >= float(min_luma_span)
    return {
        "supported": supported,
        "luma_span": round(span, 2),
        "min_luma_span": float(min_luma_span),
        "measurements": measurements,
        "recommended_mode": "hardware_mertens" if supported else "software_mertens",
    }


def capture_hardware_hdr_frame(
    cap: cv2.VideoCapture,
    exposure_values: Sequence[float] = (-7.0, -5.0, -3.0),
    settle_frames: int = 6,
) -> Optional[np.ndarray]:
    """在支持手动调光的相机上抓 3 档曝光并执行真·Mertens HDR 融合。"""
    orig_auto = cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
    orig_exp = cap.get(cv2.CAP_PROP_EXPOSURE)
    for manual_flag in (0.25, 1.0, 0.0):
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual_flag)

    bracket = []
    try:
        for ev in exposure_values:
            cap.set(cv2.CAP_PROP_EXPOSURE, float(ev))
            frame = None
            for _ in range(max(1, settle_frames)):
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
                time.sleep(0.025)
            if frame is not None:
                bracket.append(frame)
    finally:
        try:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, orig_auto)
            if orig_exp != 0:
                cap.set(cv2.CAP_PROP_EXPOSURE, orig_exp)
        except Exception:
            pass

    if len(bracket) < 2:
        return None
    return merge_mertens_frames(bracket)


def main() -> int:
    parser = argparse.ArgumentParser(description="摄像头手动调光能力探测 & 软件 HDR 效果测试")
    parser.add_argument("--probe", action="store_true", help="探测摄像头是否支持手动曝光调光")
    parser.add_argument("--cam", type=int, default=1, help="摄像头索引，默认 1")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--ev", type=float, nargs="+", default=[-8.0, -5.0, -2.0], help="测试曝光值列表")
    args = parser.parse_args()

    if not args.probe:
        parser.print_help()
        return 0

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.cam, backend)
    if not cap.isOpened():
        print(f"[X] 无法打开摄像头 index={args.cam}")
        return 1
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        for _ in range(10):
            cap.read()
        report = probe_exposure_support(cap, exposure_values=args.ev)
        import json
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["supported"]:
            print(f"\n[OK] 摄像头 {args.cam} 支持硬件手动调曝光（亮度变化幅度 {report['luma_span']}）-> 现场可启用真·多曝光 HDR！")
        else:
            print(f"\n[!] 摄像头 {args.cam} 看起来锁定了自动曝光（亮度变化仅 {report['luma_span']}）-> 系统将自动使用软件多帧降噪 + 虚拟 HDR 融合！")
        return 0
    finally:
        cap.release()


if __name__ == "__main__":
    raise SystemExit(main())
