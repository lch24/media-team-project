# -*- coding: utf-8 -*-
"""端到端主控流水线：指令分箱解析 -> 自适应 HDR -> vision -> clip_match -> 三重双目校验 -> 机械臂抓放。

已完全对齐最新实机架构：
  - offline 模式：使用 vision/blocks.json (A/B) + clip_match/config.json (min_score=0.280)
  - live 模式：使用 main/profiles.json (cam0/cam1, 640x480) + main/clip_config.json (min_score=0.235)
  - 支持中英文选箱指令（如 "put the dog into binA" / "把黄色的猫放到B桶"）
  - 机械臂执行自动扣减 control/data/tool_xy.json 偏心，并投放至 control/data/bins.json 对应箱子
"""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Tuple

from clip_match import ClipMatcher
from clip_match.prompts import load_config as load_clip_config
from control.calibration import CameraModel
from vision.blocks import detect, load_profile

from .arm_wrapper import (
    ArmActionResult,
    MockArmController,
    RealArmController,
    load_tool_offset,
)
from .hdr import assess_exposure, software_hdr_enhance
from .spatial_comp import DEFAULT_COMP_PATH, SpatialCompensationModel
from .stereo_matcher import HARD_BLOCK_REASONS, StereoMatchResult, match_stereo_candidates

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTROL_DIR = REPO_ROOT / "control"
if str(CONTROL_DIR) not in sys.path:
    sys.path.insert(0, str(CONTROL_DIR))

from bins import parse_command as _parse_en_bin_command

_CN_BIN_RE = re.compile(
    r"(?:放[到入进在]?|投[放]?[到入进]?|扔[到入进]?|移[动]?[到至]?|去|进)?\s*(?:bin\s*|垃圾桶\s*|箱子?\s*|桶\s*)?([a-dA-D])\s*(?:号)?(?:垃圾桶|箱子|箱|桶)(?:里|中|内)?",
    re.IGNORECASE,
)
_CN_BIN_WORD_RE = re.compile(r"(?:放[到入进在]?|投[放]?[到入进]?|扔[到入进]?|去|进)\s*bin\s*([a-dA-D])\b", re.IGNORECASE)
_UNSAFE_OR_NEG_RE = re.compile(
    r"\b(?:humans?|persons?|people|men|man|women|woman|boys?|girls?|child|children|baby|hands?|faces?|not|never|stop|except|without|don['’]?t)\b|人|男孩|女孩|孩子|儿童|小孩|婴儿|手(?!表)|脸|不要|别抓|停止|除了",
    re.IGNORECASE,
)


def parse_instruction_and_bin(text: str, default_bin: Optional[str] = None) -> tuple[str, Optional[str]]:
    """把中英文指令拆成 (给 CLIP 的物体描述, 目标箱子 binA..binD)。

    安全词与否定词原样保留，确保 clip_match 的安全拦截规则 100% 生效。
    """
    raw = " ".join((text or "").strip().split())
    if not raw or _UNSAFE_OR_NEG_RE.search(raw):
        return raw, default_bin

    # 1. 中文选箱句式（如“把黄色的猫放到A桶”“抓红苹果放进binB”）
    if re.search(r"[\u4e00-\u9fff]", raw):
        m = _CN_BIN_WORD_RE.search(raw) or _CN_BIN_RE.search(raw)
        if m:
            bin_name = f"bin{m.group(1).upper()}"
            obj = (raw[:m.start()] + " " + raw[m.end():]).strip(" ，。,.!！?")
            obj = re.sub(r"(?:然后|并|再)?(?:放[到入进在]?|投[放]?|扔[到入进]?)$", "", obj).strip(" ，。,.!！?")
            return obj or raw, bin_name
        # 兜底支持中英混输结尾带 "binA"
        m2 = re.search(r"\bbin\s*([a-dA-D])\b", raw, re.IGNORECASE)
        if m2:
            bin_name = f"bin{m2.group(1).upper()}"
            obj = re.sub(r"\bbin\s*[a-dA-D]\b", "", raw, flags=re.IGNORECASE).strip(" ，。,.!！?")
            return obj or raw, bin_name
        return raw, default_bin

    # 2. 英文句式直接复用队友 control/bins.py 的 parse_command
    obj, bin_name = _parse_en_bin_command(raw)
    if bin_name is None:
        return raw, default_bin
    return obj, bin_name


def load_integration_config(path: Optional[str | Path] = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else Path(__file__).with_name("config.json")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def _resolve_repo_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (REPO_ROOT / p)


@dataclass
class PipelineTimings:
    hdr_ms: float = 0.0
    detect_ms: float = 0.0
    match_ms: float = 0.0
    stereo_ms: float = 0.0
    arm_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "hdr_ms": round(self.hdr_ms, 2),
            "detect_ms": round(self.detect_ms, 2),
            "match_ms": round(self.match_ms, 2),
            "stereo_ms": round(self.stereo_ms, 2),
            "arm_ms": round(self.arm_ms, 2),
            "total_ms": round(self.total_ms, 2),
        }


@dataclass
class PipelineResult:
    instruction: str
    object_query: str
    target_bin: Optional[str]
    frame_id: int
    attempts: int
    candidates_0: list[dict[str, Any]]
    candidates_1: list[dict[str, Any]]
    clip_0: dict[str, Any]
    clip_1: dict[str, Any]
    stereo: StereoMatchResult
    arm: Optional[ArmActionResult]
    timings: PipelineTimings
    status: str
    target_flange_xy: Optional[Tuple[float, float]] = None
    aruco1_q_mm: Optional[list[float]] = None
    aruco_anchor_map: Optional[dict[int, dict[str, Any]]] = None
    hdr_used: bool = False
    hdr_mode: str = "none"
    exposure_0: Optional[dict[str, Any]] = None
    exposure_1: Optional[dict[str, Any]] = None
    used_frame_0: Any = None
    used_frame_1: Any = None
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    def summary_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "instruction": self.instruction,
            "object_query": self.object_query,
            "target_bin": self.target_bin,
            "target_flange_xy": [round(v, 2) for v in self.target_flange_xy] if self.target_flange_xy else None,
            "frame_id": self.frame_id,
            "attempts": self.attempts,
            "status": self.status,
            "hdr_used": self.hdr_used,
            "hdr_mode": self.hdr_mode,
            "exposure": [self.exposure_0, self.exposure_1],
            "n_candidates": [len(self.candidates_0), len(self.candidates_1)],
            "clip_0": {k: v for k, v in self.clip_0.items() if k != "ranking"},
            "clip_1": {k: v for k, v in self.clip_1.items() if k != "ranking"},
            "stereo": self.stereo.to_dict(),
            "arm": self.arm.to_dict() if self.arm is not None else None,
            "timings": self.timings.to_dict(),
        }


def adapt_profile_roi(
    frame_bgr: Any,
    base_profile: dict[str, Any],
    *,
    detected_aruco: Optional[dict[int, dict[str, Any]]] = None,
    fallback_profile: Optional[dict[str, Any]] = None,
    max_rot_deg: float = 180.0,
    max_shift_px: float = 360.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """根据当前帧检测到的 ArUco#1/#2 自动旋转+平移+缩放工作区 ROI，免疫相机轻微歪斜或支架旋转！

    优先级：
      1) 同时看到 ArUco#1 和 ArUco#2（8 个亚像素角点）：4-DOF 相似变换（精度 <0.5px）；
      2) 只看到其中 1 枚 ArUco（4 个有序角点）：4-DOF 相似变换（精度 ~1.3px，不怕另一枚被方块盖住）；
      3) 两枚都被挡住：沿用上一帧有效的自适应 ROI（或回退到静态基准 ROI）。
    """
    import cv2
    import math
    import numpy as np

    ref_ar = base_profile.get("ref_aruco")
    if not isinstance(ref_ar, dict) or not ref_ar or frame_bgr is None:
        return dict(base_profile), {"mode": "static"}

    h, w = frame_bgr.shape[:2]
    if detected_aruco is None:
        try:
            from calibration import detect_aruco_markers
            detected_aruco = {int(m["id"]): m for m in detect_aruco_markers(frame_bgr)}
        except Exception:
            detected_aruco = {}

    src_pts = []
    dst_pts = []
    used_ids = []
    for k_str, ref_corners in ref_ar.items():
        mid = int(k_str)
        if mid not in detected_aruco or not isinstance(ref_corners, list) or len(ref_corners) != 4:
            continue
        cur_c = np.asarray(detected_aruco[mid]["corners"], dtype=np.float64)
        if cur_c.shape != (4, 2):
            continue
        ref_px = np.asarray(ref_corners, dtype=np.float64) * np.array([w - 1.0, h - 1.0])

        # ArUco 四角点的起始角编号可能随检测/保存方式不同而循环错位（90° 的整数倍）。
        # 直接按索引配对会让单枚 ArUco 拟合出旋转 90° 的假 ROI，导致另一个视角只检测到
        # 角落里的一个物块、CLIP 低分或三角化飞掉。这里枚举 4 种循环错位，选“相对参考
        # 姿态旋转最小、且角点残差合理”的那一种。
        det_c = cur_c - cur_c.mean(axis=0)
        zd = det_c[:, 0] + 1j * det_c[:, 1]
        side = float(np.mean(np.linalg.norm(np.diff(np.vstack([cur_c, cur_c[0]]), axis=0), axis=1)))
        best = None
        for shift in range(4):
            cand_ref = np.roll(ref_px, shift, axis=0)
            ref_c = cand_ref - cand_ref.mean(axis=0)
            zr = ref_c[:, 0] + 1j * ref_c[:, 1]
            denom = float(np.vdot(zr, zr).real)
            if denom < 1e-6:
                continue
            a = np.vdot(zr, zd) / denom
            angle = abs(math.degrees(math.atan2(a.imag, a.real)))
            scale_i = abs(a)
            residual = float(np.abs(a * zr - zd).mean())
            if side > 1e-6 and residual > 0.30 * side:
                continue
            cost = angle + 30.0 * abs(scale_i - 1.0)
            if best is None or cost < best[0]:
                best = (cost, cand_ref)
        if best is None:
            continue
        src_pts.append(best[1])
        dst_pts.append(cur_c)
        used_ids.append(mid)

    if not src_pts:
        out = dict(fallback_profile) if fallback_profile is not None else dict(base_profile)
        return out, {"mode": "cached_fallback"}

    src = np.vstack(src_pts).astype(np.float32)
    dst = np.vstack(dst_pts).astype(np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None or M.shape != (2, 3) or not np.isfinite(M).all():
        out = dict(fallback_profile) if fallback_profile is not None else dict(base_profile)
        return out, {"mode": "fit_fallback"}

    scale = float(math.hypot(float(M[0, 0]), float(M[1, 0])))
    rot_deg = float(math.degrees(math.atan2(float(M[1, 0]), float(M[0, 0]))))
    # 计算 ROI 中心位移用于安全守卫
    base_roi_px = np.asarray(base_profile["roi"], dtype=np.float64) * np.array([w - 1.0, h - 1.0])
    new_roi_px = (base_roi_px @ M[:, :2].T) + M[:, 2]
    ctr_shift = np.mean(new_roi_px - base_roi_px, axis=0)
    shift_px = float(math.hypot(float(ctr_shift[0]), float(ctr_shift[1])))

    if not (0.50 <= scale <= 2.00) or abs(rot_deg) > float(max_rot_deg) or shift_px > float(max_shift_px):
        out = dict(fallback_profile) if fallback_profile is not None else dict(base_profile)
        return out, {"mode": "guard_rejected", "rot_deg": round(rot_deg, 2), "scale": round(scale, 3), "shift_px": round(shift_px, 1)}

    new_roi_norm = np.column_stack([
        np.clip(new_roi_px[:, 0] / max(1.0, w - 1.0), 0.005, 0.995),
        np.clip(new_roi_px[:, 1] / max(1.0, h - 1.0), 0.005, 0.995),
    ])
    adapted = dict(base_profile)
    adapted["roi"] = [[round(float(u), 4), round(float(v), 4)] for u, v in new_roi_norm]
    return adapted, {
        "mode": f"{len(used_ids)}-aruco",
        "ids": sorted(used_ids),
        "rot_deg": round(rot_deg, 2),
        "scale": round(scale, 3),
        "dx_px": round(float(ctr_shift[0]), 1),
        "dy_px": round(float(ctr_shift[1]), 1),
    }


class GraspPipeline:
    """整合指令分箱、自适应 HDR、视觉检测、CLIP 匹配、三重双目校验与实机抓取的统一入口。"""

    def __init__(
        self,
        config: Optional[dict[str, Any]] = None,
        *,
        config_path: Optional[str | Path] = None,
        runtime_mode: str = "offline",
        mock_arm: bool = True,
        matcher: Optional[ClipMatcher] = None,
        device: Optional[str] = None,
        weights: Optional[str | Path] = None,
        log_path: Optional[str | Path] = None,
    ):
        self.cfg = dict(config) if config is not None else load_integration_config(config_path)
        self.runtime_mode = runtime_mode

        cal_cfg = self.cfg.get("calibration", {})
        self.model0 = CameraModel.load(str(_resolve_repo_path(cal_cfg.get("cam0", "control/data/dual_cam0.json"))))
        self.model1 = CameraModel.load(str(_resolve_repo_path(cal_cfg.get("cam1", "control/data/dual_cam1.json"))))
        self.tool_path = _resolve_repo_path(cal_cfg.get("tool_xy", "control/data/tool_xy.json"))
        self.bins_path = _resolve_repo_path(cal_cfg.get("bins", "control/data/bins.json"))

        mode_cfg = self.cfg.get(runtime_mode, {})
        clip_cfg_path = _resolve_repo_path(mode_cfg.get("clip_config_path", "clip_match/config.json"))
        self.matcher = matcher or ClipMatcher(config=clip_cfg_path, weights=weights, device=device)

        self.views: tuple[str, str] = ("A", "B")
        self._base_profiles: dict[str, dict[str, Any]] = {}
        self.profiles: dict[str, dict[str, Any]] = {}
        self.set_runtime_mode(runtime_mode, reload_clip_cfg=False)

        _, _, tool_ori = load_tool_offset(self.tool_path)
        arm_cfg = self.cfg.get("arm", {})
        if mock_arm:
            self.arm = MockArmController(arm_cfg, tool_ori, tool_path=self.tool_path, bins_path=self.bins_path)
        else:
            self.arm = RealArmController(arm_cfg, tool_ori, tool_path=self.tool_path, bins_path=self.bins_path)
        self.mock_arm = mock_arm

        self._frame_id = 0
        self.log_path = Path(log_path) if log_path is not None else None

    def set_runtime_mode(self, mode: str, *, reload_clip_cfg: bool = True) -> None:
        """在 offline (1080p 样图) 与 live (640x480 实机双目) 间无缝切换配置，无需重载 CLIP 权重。"""
        self.runtime_mode = mode
        mode_cfg = self.cfg.get(mode, {})
        views = mode_cfg.get("views") or self.cfg.get("views", ["A", "B"])
        self.views = (str(views[0]), str(views[1]))
        profiles_path = _resolve_repo_path(mode_cfg.get("profiles_path", "vision/blocks.json"))
        self._base_profiles = {v: load_profile(v, path=profiles_path) for v in self.views}
        self.profiles = {v: dict(p) for v, p in self._base_profiles.items()}
        if reload_clip_cfg:
            clip_cfg_path = _resolve_repo_path(mode_cfg.get("clip_config_path", "clip_match/config.json"))
            self.matcher.cfg = load_clip_config(clip_cfg_path)
            if hasattr(self.matcher, "_text") and hasattr(self.matcher._text, "cache_clear"):
                self.matcher._text.cache_clear()

    def warmup(self) -> float:
        t0 = time.perf_counter()
        self.matcher.warmup()
        return time.perf_counter() - t0

    def _log(self, result: PipelineResult) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result.summary_dict(), ensure_ascii=False) + "\n")

    def _diagnose_color_conflict(self, cands: list[dict[str, Any]], res: dict[str, Any]) -> None:
        if res.get("matched") or res.get("reason") not in ("low_score", "ambiguous"):
            return
        label = res.get("label") or ""
        ranking = res.get("ranking") or []
        if not label or not ranking or not cands:
            return
        color, _, noun = label.partition(" ")
        groups = self.matcher.cfg.get("color_groups", [])
        if not noun or not any(color in g for g in groups):
            return
        alternatives = [c for g in groups if color not in g for c in g]
        if not alternatives:
            return
        top_id = ranking[0]["id"]
        top_score = float(ranking[0]["score"])
        top_cand = next((c for c in cands if c["id"] == top_id), None)
        if top_cand is None:
            return
        alt_results = self.matcher.match_many([top_cand], [f"{c} {noun}" for c in alternatives])
        best_alt = max(
            ((c, r["score"]) for c, r in zip(alternatives, alt_results) if r.get("score") is not None),
            key=lambda x: x[1],
            default=None,
        )
        if best_alt is None:
            return
        alt_color, alt_score = best_alt[0], float(best_alt[1])
        tol = float(self.matcher.cfg.get("color_tolerance", 0.012))
        if alt_score > top_score + tol:
            res["reason"] = "color_conflict"
            res["alternative_color"] = alt_color
            res["alternative_score"] = alt_score

    def _infer_pair(
        self,
        f0: Any,
        f1: Any,
        object_query: str,
        fid: int,
        enforce_geometry: bool,
    ):
        v0, v1 = self.views[0], self.views[1]
        t0 = time.perf_counter()
        cands0 = detect(f0, self.profiles[v0], camera_id=v0, frame_id=fid)
        cands1 = detect(f1, self.profiles[v1], camera_id=v1, frame_id=fid)
        detect_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        res0 = self.matcher.match(cands0, object_query)
        res1 = self.matcher.match(cands1, object_query)
        self._diagnose_color_conflict(cands0, res0)
        self._diagnose_color_conflict(cands1, res1)
        match_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        cv_sim_map = None
        if cands0 and cands1 and (res0.get("matched") or res1.get("matched")) and self.matcher.encoder is not None:
            top_k = max(3, int(self.cfg.get("stereo", {}).get("recovery_top_k", 3)))
            ids0 = {item["id"] for item in res0.get("ranking", [])[:top_k]}
            ids1 = {item["id"] for item in res1.get("ranking", [])[:top_k]}
            if res0.get("target_id") is not None:
                ids0.add(res0["target_id"])
            if res1.get("target_id") is not None:
                ids1.add(res1["target_id"])
            sub0 = [c for c in cands0 if c["id"] in ids0]
            sub1 = [c for c in cands1 if c["id"] in ids1]
            if sub0 and sub1:
                emb0 = self.matcher.encoder.images([c["crop"] for c in sub0], [0])
                emb1 = self.matcher.encoder.images([c["crop"] for c in sub1], [0])
                sim_mat = (emb0 @ emb1.T).detach().cpu().tolist()
                cv_sim_map = {
                    (sub0[i]["id"], sub1[j]["id"]): float(sim_mat[i][j])
                    for i in range(len(sub0))
                    for j in range(len(sub1))
                }

        h0, w0 = f0.shape[:2]
        h1, w1 = f1.shape[:2]
        auto_dlt = None
        if self.runtime_mode == "live":
            from .auto_stereo import AutoStereoDLT
            auto_dlt = AutoStereoDLT.load_default()
        stereo = match_stereo_candidates(
            cands0,
            cands1,
            res0,
            res1,
            self.model0,
            self.model1,
            (w0, h0),
            (w1, h1),
            self.cfg.get("stereo", {}),
            enforce_geometry=enforce_geometry,
            cross_view_sim_map=cv_sim_map,
            auto_stereo=auto_dlt,
        )
        stereo_ms = (time.perf_counter() - t2) * 1000.0
        return cands0, cands1, res0, res1, stereo, detect_ms, match_ms, stereo_ms

    def _make_hdr_pair(
        self,
        frame0_bgr: Any,
        frame1_bgr: Any,
        *,
        burst0: Optional[Sequence[Any]] = None,
        burst1: Optional[Sequence[Any]] = None,
        hardware_hdr_fn: Optional[Callable[[], Tuple[Any, Any, str]]] = None,
    ) -> Tuple[Any, Any, str, float]:
        hdr_cfg = self.cfg.get("hdr", {})
        clahe_clip = float(hdr_cfg.get("clahe_clip", 1.8))
        v0, v1 = self.views[0], self.views[1]
        t0 = time.perf_counter()
        if hardware_hdr_fn is not None:
            hf0, hf1, mode = hardware_hdr_fn()
            if hf0 is not None and hf1 is not None:
                return hf0, hf1, mode, (time.perf_counter() - t0) * 1000.0

        in0 = burst0 if burst0 else frame0_bgr
        in1 = burst1 if burst1 else frame1_bgr
        hf0, _ = software_hdr_enhance(in0, roi_norm=self.profiles[v0]["roi"], clahe_clip=clahe_clip)
        hf1, _ = software_hdr_enhance(in1, roi_norm=self.profiles[v1]["roi"], clahe_clip=clahe_clip)
        mode = "multiframe_mertens" if (burst0 and len(burst0) > 1) else "software_mertens"
        return hf0, hf1, mode, (time.perf_counter() - t0) * 1000.0

    def run_once(
        self,
        frame0_bgr: Any,
        frame1_bgr: Any,
        instruction: str,
        *,
        bin_override: Optional[str] = None,
        execute_arm: bool = False,
        hover_only: bool = False,
        enforce_geometry: bool = True,
        place_pose: Optional[Sequence[float]] = None,
        attempts: int = 1,
        hdr_mode: Optional[str] = None,
        burst0: Optional[Sequence[Any]] = None,
        burst1: Optional[Sequence[Any]] = None,
        hardware_hdr_fn: Optional[Callable[[], Tuple[Any, Any, str]]] = None,
    ) -> PipelineResult:
        """对一对同步帧执行一次完整推理（含指令分箱、两级自适应 HDR 与可选真机执行）。"""
        t_all = time.perf_counter()
        self._frame_id += 1
        fid = self._frame_id
        v0, v1 = self.views[0], self.views[1]

        default_bin = self.cfg.get("arm", {}).get("default_bin", "binA")
        object_query, parsed_bin = parse_instruction_and_bin(instruction, default_bin=None)
        target_bin = bin_override or parsed_bin or default_bin

        effective_hdr = (hdr_mode or self.cfg.get("hdr", {}).get("mode", "adaptive")).lower()
        # 现场模式提前 1 次检测 ArUco#1/#2（耗时 <3ms），同时驱动：① 自适应旋转/平移工作区 ROI；② ArUco#1 防支架漂移！
        a0_map: dict[int, dict[str, Any]] = {}
        a1_map: dict[int, dict[str, Any]] = {}
        if self.runtime_mode == "live":
            try:
                from calibration import detect_aruco_markers
                a0_map = {int(m["id"]): m for m in detect_aruco_markers(frame0_bgr)}
                a1_map = {int(m["id"]): m for m in detect_aruco_markers(frame1_bgr)}
            except Exception:
                a0_map, a1_map = {}, {}
            self.profiles[v0], _ = adapt_profile_roi(
                frame0_bgr, self._base_profiles[v0], detected_aruco=a0_map, fallback_profile=self.profiles.get(v0)
            )
            self.profiles[v1], _ = adapt_profile_roi(
                frame1_bgr, self._base_profiles[v1], detected_aruco=a1_map, fallback_profile=self.profiles.get(v1)
            )

        exp0 = assess_exposure(frame0_bgr, roi_norm=self.profiles[v0]["roi"])
        exp1 = assess_exposure(frame1_bgr, roi_norm=self.profiles[v1]["roi"])

        hdr_used = False
        hdr_mode_used = "none"
        hdr_ms = 0.0
        detect_ms = match_ms = stereo_ms = 0.0
        used_f0, used_f1 = frame0_bgr, frame1_bgr

        if effective_hdr == "always" or (effective_hdr == "adaptive" and (exp0.needs_hdr or exp1.needs_hdr)):
            used_f0, used_f1, hdr_mode_used, hdr_ms = self._make_hdr_pair(
                frame0_bgr, frame1_bgr, burst0=burst0, burst1=burst1, hardware_hdr_fn=hardware_hdr_fn
            )
            hdr_used = True
            cands0, cands1, res0, res1, stereo, detect_ms, match_ms, stereo_ms = self._infer_pair(
                used_f0, used_f1, object_query, fid, enforce_geometry
            )
            if stereo.ok:
                stereo.notes.append(f"hdr_preemptive({hdr_mode_used})")
        else:
            cands0, cands1, res0, res1, stereo, detect_ms, match_ms, stereo_ms = self._infer_pair(
                frame0_bgr, frame1_bgr, object_query, fid, enforce_geometry
            )
            if not stereo.ok and effective_hdr == "adaptive" and stereo.reason == "no_candidates":
                hf0, hf1, hmode, hms = self._make_hdr_pair(
                    frame0_bgr, frame1_bgr, burst0=burst0, burst1=burst1, hardware_hdr_fn=hardware_hdr_fn
                )
                hdr_ms += hms
                hc0, hc1, hr0, hr1, hst, d2, m2, s2 = self._infer_pair(
                    hf0, hf1, object_query, fid, enforce_geometry
                )
                detect_ms += d2
                match_ms += m2
                stereo_ms += s2
                if hst.ok:
                    cands0, cands1, res0, res1, stereo = hc0, hc1, hr0, hr1, hst
                    used_f0, used_f1 = hf0, hf1
                    hdr_used = True
                    hdr_mode_used = hmode
                    stereo.notes.append(f"hdr_fallback_rescued({hmode})")

        # 复用前面已检出的 ArUco#1/#2 实时 3D 中心+4角点（0ms 额外开销），Kabsch 3D 刚体变换自动抵消相机撞偏与旋转！
        aruco1_q_mm: Optional[list[float]] = None
        aruco_anchor_map: dict[int, dict[str, Any]] = {}
        auto_dlt = None
        if self.runtime_mode == "live":
            from .auto_stereo import AutoStereoDLT
            auto_dlt = AutoStereoDLT.load_default()
            try:
                from calibration import detect_aruco_markers
                from stereo import triangulate

                uh0, uw0 = used_f0.shape[:2]
                a0 = a0_map if a0_map else {int(m["id"]): m for m in detect_aruco_markers(used_f0)}
                a1 = a1_map if a1_map else {int(m["id"]): m for m in detect_aruco_markers(used_f1)}

                def _tri(pt0, pt1):
                    if auto_dlt is not None:
                        return auto_dlt.triangulate(pt0, pt1, frame_size=(uw0, uh0))
                    return triangulate(self.model0, pt0, self.model1, pt1)

                for mid in sorted(set(a0.keys()) & set(a1.keys())):
                    if mid not in (1, 2):
                        continue
                    qa, ga, _ = _tri(a0[mid]["center"], a1[mid]["center"])
                    if float(ga) > 15.0:
                        continue
                    ent: dict[str, Any] = {"center": [round(float(v), 2) for v in qa]}
                    cs0 = a0[mid].get("corners")
                    cs1 = a1[mid].get("corners")
                    if cs0 is not None and cs1 is not None and len(cs0) == 4 and len(cs1) == 4:
                        corners_q = []
                        ok_c = True
                        for c0_pt, c1_pt in zip(cs0, cs1):
                            cq, gc, _ = _tri(c0_pt, c1_pt)
                            if float(gc) > 18.0:
                                ok_c = False
                                break
                            corners_q.append([round(float(v), 2) for v in cq])
                        if ok_c and len(corners_q) == 4:
                            ent["corners"] = corners_q
                    aruco_anchor_map[int(mid)] = ent
                if 1 in aruco_anchor_map:
                    aruco1_q_mm = list(aruco_anchor_map[1]["center"])
            except Exception:
                aruco1_q_mm = None
                aruco_anchor_map = {}

        target_flange_xy = None
        if stereo.point_xyz_mm is not None:
            if auto_dlt is not None:
                target_flange_xy = auto_dlt.predict_flange_xy(
                    stereo.point_xyz_mm,
                    current_ori=auto_dlt.table_level_ori,
                    anchor_aruco1_q=aruco1_q_mm,
                    anchor_aruco_map=aruco_anchor_map or None,
                )
            else:
                comp = SpatialCompensationModel.load_default(DEFAULT_COMP_PATH, self.tool_path)
                target_flange_xy = comp.predict_flange_xy(
                    stereo.point_xyz_mm,
                    current_ori=comp.ref_ori if comp.tip_space else None,
                    anchor_aruco1_q=aruco1_q_mm,
                    anchor_aruco_map=aruco_anchor_map or None,
                )

        arm_res: Optional[ArmActionResult] = None
        arm_ms = 0.0
        if stereo.ok and execute_arm and stereo.point_xyz_mm is not None:
            t3 = time.perf_counter()
            arm_res = self.arm.pick_and_place(
                stereo.point_xyz_mm,
                place_pose=place_pose,
                bin_name=target_bin,
                hover_only=hover_only,
                anchor_aruco1_q=aruco1_q_mm,
                anchor_aruco_map=aruco_anchor_map or None,
            )
            arm_ms = (time.perf_counter() - t3) * 1000.0

        total_ms = (time.perf_counter() - t_all) * 1000.0
        if not stereo.ok:
            status = f"rejected:{stereo.reason}"
        elif arm_res is not None:
            status = "executed:ok" if arm_res.success else f"arm_failed:{arm_res.stage}"
        else:
            status = "ready_recovered" if stereo.recovered else "ready"

        result = PipelineResult(
            instruction=instruction,
            object_query=object_query,
            target_bin=target_bin,
            frame_id=fid,
            attempts=attempts,
            candidates_0=cands0,
            candidates_1=cands1,
            clip_0=res0,
            clip_1=res1,
            stereo=stereo,
            arm=arm_res,
            timings=PipelineTimings(
                hdr_ms=hdr_ms,
                detect_ms=detect_ms,
                match_ms=match_ms,
                stereo_ms=stereo_ms,
                arm_ms=arm_ms,
                total_ms=total_ms,
            ),
            status=status,
            target_flange_xy=target_flange_xy,
            aruco1_q_mm=aruco1_q_mm,
            aruco_anchor_map=aruco_anchor_map or None,
            hdr_used=hdr_used,
            hdr_mode=hdr_mode_used,
            exposure_0=exp0.to_dict(),
            exposure_1=exp1.to_dict(),
            used_frame_0=used_f0,
            used_frame_1=used_f1,
        )
        self._log(result)
        return result

    def run_with_retry(
        self,
        grab_pair_fn: Callable[[], Tuple[Any, Any]],
        instruction: str,
        *,
        bin_override: Optional[str] = None,
        execute_arm: bool = False,
        hover_only: bool = False,
        enforce_geometry: bool = True,
        place_pose: Optional[Sequence[float]] = None,
        hdr_mode: Optional[str] = None,
        hardware_hdr_fn: Optional[Callable[[], Tuple[Any, Any, str]]] = None,
    ) -> Tuple[PipelineResult, Any, Any]:
        rob = self.cfg.get("robustness", {})
        max_retries = max(1, int(rob.get("max_retries", 3)))
        retry_delay = float(rob.get("retry_delay_s", 0.25))
        n_temporal = max(1, int(self.cfg.get("hdr", {}).get("temporal_frames", 3)))

        last_res: Optional[PipelineResult] = None
        last_f0 = last_f1 = None
        for attempt in range(1, max_retries + 1):
            if attempt == 1:
                f0, f1 = grab_pair_fn()
                burst0 = burst1 = None
            else:
                burst0, burst1 = [], []
                for _ in range(n_temporal):
                    bf0, bf1 = grab_pair_fn()
                    burst0.append(bf0)
                    burst1.append(bf1)
                f0, f1 = burst0[-1], burst1[-1]

            last_f0, last_f1 = f0, f1
            res = self.run_once(
                f0,
                f1,
                instruction,
                bin_override=bin_override,
                execute_arm=False,
                enforce_geometry=enforce_geometry,
                attempts=attempt,
                hdr_mode=hdr_mode,
                burst0=burst0,
                burst1=burst1,
                hardware_hdr_fn=hardware_hdr_fn,
            )
            last_res = res
            if res.stereo.ok:
                if execute_arm and res.stereo.point_xyz_mm is not None:
                    t3 = time.perf_counter()
                    arm_res = self.arm.pick_and_place(
                        res.stereo.point_xyz_mm,
                        place_pose=place_pose,
                        bin_name=res.target_bin,
                        hover_only=hover_only,
                    )
                    res.arm = arm_res
                    res.timings.arm_ms = (time.perf_counter() - t3) * 1000.0
                    res.timings.total_ms += res.timings.arm_ms
                    res.status = "executed:ok" if arm_res.success else f"arm_failed:{arm_res.stage}"
                    self._log(res)
                return res, (res.used_frame_0 if res.used_frame_0 is not None else f0), (
                    res.used_frame_1 if res.used_frame_1 is not None else f1
                )

            if res.stereo.reason in HARD_BLOCK_REASONS:
                return res, f0, f1

            if attempt < max_retries:
                time.sleep(retry_delay)

        assert last_res is not None
        return last_res, last_f0, last_f1
