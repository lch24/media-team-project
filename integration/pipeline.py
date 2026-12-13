# -*- coding: utf-8 -*-
"""端到端主控流水线：自适应 HDR -> vision -> clip_match -> stereo_matcher -> arm_wrapper。

提供：
  - 单次快照推理 run_once(frame0, frame1, instruction, ...)
  - 两级自适应 HDR 兜底：正常光照走原图极速路径；检测到过暗/过曝或视觉匹配失败时，
    自动启用硬件多曝光 HDR 或软件多帧降噪 + Mertens 虚拟曝光融合并重算
  - 带重试的鲁棒运行 run_with_retry(grab_fn, instruction, ...)
  - 全链路分阶段耗时统计（hdr / detect / match / stereo / arm / total）
  - JSONL 结构化运行日志记录（便于实验分析与写课程报告）
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Tuple

from clip_match import ClipMatcher
from control.calibration import CameraModel
from vision.blocks import detect, load_profile

from .arm_wrapper import ArmActionResult, MockArmController, RealArmController
from .hdr import assess_exposure, software_hdr_enhance
from .stereo_matcher import HARD_BLOCK_REASONS, StereoMatchResult, match_stereo_candidates

REPO_ROOT = Path(__file__).resolve().parents[1]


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


class GraspPipeline:
    """整合自适应 HDR、视觉检测、CLIP 语义匹配、双目几何校验与机械臂执行的统一入口。"""

    def __init__(
        self,
        config: Optional[dict[str, Any]] = None,
        *,
        config_path: Optional[str | Path] = None,
        mock_arm: bool = True,
        matcher: Optional[ClipMatcher] = None,
        device: Optional[str] = None,
        weights: Optional[str | Path] = None,
        log_path: Optional[str | Path] = None,
    ):
        self.cfg = dict(config) if config is not None else load_integration_config(config_path)
        self.views = tuple(self.cfg.get("views", ["A", "B"]))
        self.profiles = {v: load_profile(v) for v in self.views}

        cal_cfg = self.cfg.get("calibration", {})
        self.model0 = CameraModel.load(str(_resolve_repo_path(cal_cfg.get("cam0", "control/data/dual_cam0.json"))))
        self.model1 = CameraModel.load(str(_resolve_repo_path(cal_cfg.get("cam1", "control/data/dual_cam1.json"))))

        self.matcher = matcher or ClipMatcher(weights=weights, device=device)
        orientation = self.model0.orientation or [177.0, 0.0, -94.0]
        arm_cfg = self.cfg.get("arm", {})
        self.arm = MockArmController(arm_cfg, orientation) if mock_arm else RealArmController(arm_cfg, orientation)
        self.mock_arm = mock_arm

        self._frame_id = 0
        self.log_path = Path(log_path) if log_path is not None else None

    def warmup(self) -> float:
        """预加载 CLIP 模型，返回加载耗时（秒）。"""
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
        """当带颜色查询因 low_score/ambiguous 被拒时，补充检查是否实际属于颜色冲突，提升可解释性。"""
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
        instruction: str,
        fid: int,
        enforce_geometry: bool,
    ):
        v0, v1 = self.views[0], self.views[1]
        t0 = time.perf_counter()
        cands0 = detect(f0, self.profiles[v0], camera_id=v0, frame_id=fid)
        cands1 = detect(f1, self.profiles[v1], camera_id=v1, frame_id=fid)
        detect_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        res0 = self.matcher.match(cands0, instruction)
        res1 = self.matcher.match(cands1, instruction)
        self._diagnose_color_conflict(cands0, res0)
        self._diagnose_color_conflict(cands1, res1)
        match_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        # 计算两路前 K 名候选图块之间的跨视角 CLIP 外观相似度（防不同物块在极线上产生空中假交点）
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
                # 两路俯视相机朝向基本一致，单视角 0° 编码即可快速比对外观（比 4 旋转快 4 倍）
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
        """对一对同步帧执行一次完整推理（含两级自适应 HDR 兜底与可选机械臂执行）。"""
        t_all = time.perf_counter()
        self._frame_id += 1
        fid = self._frame_id
        v0, v1 = self.views[0], self.views[1]

        effective_hdr = (hdr_mode or self.cfg.get("hdr", {}).get("mode", "adaptive")).lower()
        exp0 = assess_exposure(frame0_bgr, roi_norm=self.profiles[v0]["roi"])
        exp1 = assess_exposure(frame1_bgr, roi_norm=self.profiles[v1]["roi"])

        hdr_used = False
        hdr_mode_used = "none"
        hdr_ms = 0.0
        detect_ms = match_ms = stereo_ms = 0.0
        used_f0, used_f1 = frame0_bgr, frame1_bgr

        if effective_hdr == "always" or (effective_hdr == "adaptive" and (exp0.needs_hdr or exp1.needs_hdr)):
            # 极端过暗/过曝/高反差或强制 HDR：直接先做 HDR 增强，省去无效原图推理
            used_f0, used_f1, hdr_mode_used, hdr_ms = self._make_hdr_pair(
                frame0_bgr, frame1_bgr, burst0=burst0, burst1=burst1, hardware_hdr_fn=hardware_hdr_fn
            )
            hdr_used = True
            cands0, cands1, res0, res1, stereo, detect_ms, match_ms, stereo_ms = self._infer_pair(
                used_f0, used_f1, instruction, fid, enforce_geometry
            )
            if stereo.ok:
                stereo.notes.append(f"hdr_preemptive({hdr_mode_used})")
        else:
            # 正常光照快速路径：先用原图跑，保持最低延迟
            cands0, cands1, res0, res1, stereo, detect_ms, match_ms, stereo_ms = self._infer_pair(
                frame0_bgr, frame1_bgr, instruction, fid, enforce_geometry
            )
            # 正常光照下仅在漏检（某路未框出候选）时触发 HDR 兜底；
            # 若两路均已清晰框出方块只是语义不匹配（如搜桌面上没有的白猫），不再白跑 HDR 拖慢耗时
            if (
                not stereo.ok
                and effective_hdr == "adaptive"
                and stereo.reason == "no_candidates"
            ):
                hf0, hf1, hmode, hms = self._make_hdr_pair(
                    frame0_bgr, frame1_bgr, burst0=burst0, burst1=burst1, hardware_hdr_fn=hardware_hdr_fn
                )
                hdr_ms += hms
                hc0, hc1, hr0, hr1, hst, d2, m2, s2 = self._infer_pair(
                    hf0, hf1, instruction, fid, enforce_geometry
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

        # 可选机械臂执行
        arm_res: Optional[ArmActionResult] = None
        arm_ms = 0.0
        if stereo.ok and execute_arm and stereo.point_xyz_mm is not None:
            t3 = time.perf_counter()
            arm_res = self.arm.pick_and_place(
                stereo.point_xyz_mm,
                place_pose=place_pose,
                hover_only=hover_only,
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
        execute_arm: bool = False,
        hover_only: bool = False,
        enforce_geometry: bool = True,
        place_pose: Optional[Sequence[float]] = None,
        hdr_mode: Optional[str] = None,
        hardware_hdr_fn: Optional[Callable[[], Tuple[Any, Any, str]]] = None,
    ) -> Tuple[PipelineResult, Any, Any]:
        """带自动重拍重试与自适应多帧 HDR 的鲁棒执行。"""
        rob = self.cfg.get("robustness", {})
        max_retries = max(1, int(rob.get("max_retries", 3)))
        retry_delay = float(rob.get("retry_delay_s", 0.25))
        n_temporal = max(1, int(self.cfg.get("hdr", {}).get("temporal_frames", 3)))

        last_res: Optional[PipelineResult] = None
        last_f0 = last_f1 = None
        for attempt in range(1, max_retries + 1):
            # 第 1 次单帧快抓；若重试则顺手连抓多帧用于时间平均降噪 + HDR 融合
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
