# -*- coding: utf-8 -*-
"""双目语义匹配一致性校验与几何联合重排。

解决的核心痛点：
    clip_match 分别对 cam0 / cam1 各自打分，不保证两路选中的是物理上的同一个物块。
    本模块把两路候选中心送入双目射线三角化 triangulate()，检查：
      1. 两条射线的最近距离 ray_gap_mm 是否足够小（说明指向同一物理点）；
      2. 射线夹角 angle_deg 是否有效（避免病态退化）；
      3. 三角化 3D 坐标 Q 是否落在标定的安全工作区内（避开机械臂近区/越界区）。

    当两路 top-1 出现几何冲突，或其中一路轻微低于阈值/分差（如轻微遮挡/反光），
    但指令本身安全且无颜色冲突时，利用两路 CLIP ranking 的前 K 名进行联合几何配对，
    尝试恢复出既语义一致又几何自洽的目标点。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Tuple

from control.stereo import triangulate

HARD_BLOCK_REASONS = frozenset({
    "unsafe_prompt",
    "invalid_prompt",
    "unsupported_prompt",
    "no_candidates",
    "color_conflict",
})


@dataclass
class StereoMatchResult:
    ok: bool
    reason: str
    recovered: bool = False
    target_id_0: Optional[int] = None
    target_id_1: Optional[int] = None
    center_px_0: Optional[Tuple[float, float]] = None
    center_px_1: Optional[Tuple[float, float]] = None
    scaled_px_0: Optional[Tuple[float, float]] = None
    scaled_px_1: Optional[Tuple[float, float]] = None
    score_0: Optional[float] = None
    score_1: Optional[float] = None
    point_xyz_mm: Optional[Tuple[float, float, float]] = None
    ray_gap_mm: Optional[float] = None
    angle_deg: Optional[float] = None
    in_workspace: Optional[bool] = None
    cross_view_sim: Optional[float] = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "recovered": self.recovered,
            "target_id_0": self.target_id_0,
            "target_id_1": self.target_id_1,
            "center_px_0": list(self.center_px_0) if self.center_px_0 is not None else None,
            "center_px_1": list(self.center_px_1) if self.center_px_1 is not None else None,
            "scaled_px_0": list(self.scaled_px_0) if self.scaled_px_0 is not None else None,
            "scaled_px_1": list(self.scaled_px_1) if self.scaled_px_1 is not None else None,
            "score_0": self.score_0,
            "score_1": self.score_1,
            "point_xyz_mm": list(self.point_xyz_mm) if self.point_xyz_mm is not None else None,
            "ray_gap_mm": self.ray_gap_mm,
            "angle_deg": self.angle_deg,
            "in_workspace": self.in_workspace,
            "cross_view_sim": round(self.cross_view_sim, 4) if self.cross_view_sim is not None else None,
            "notes": list(self.notes),
        }


def scale_pixel_to_model(
    pixel: Sequence[float],
    frame_size: Tuple[int, int],
    model: Any,
) -> Tuple[float, float]:
    """把当前帧分辨率下的像素坐标换算到标定模型对应的画幅分辨率。"""
    fw, fh = int(frame_size[0]), int(frame_size[1])
    mw, mh = int(model.image_width), int(model.image_height)
    u, v = float(pixel[0]), float(pixel[1])
    if fw <= 0 or fh <= 0 or (fw == mw and fh == mh):
        return (u, v)
    return (u * (mw / fw), v * (mh / fh))


def is_in_workspace(point: Sequence[float], bounds: Optional[dict[str, Sequence[float]]]) -> bool:
    if not bounds:
        return True
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    bx = bounds.get("x")
    by = bounds.get("y")
    bz = bounds.get("z")
    if bx is not None and not (bx[0] <= x <= bx[1]):
        return False
    if by is not None and not (by[0] <= y <= by[1]):
        return False
    if bz is not None and not (bz[0] <= z <= bz[1]):
        return False
    return True


def _eval_pair(
    cand0: dict[str, Any],
    cand1: dict[str, Any],
    model0: Any,
    model1: Any,
    frame_size0: Tuple[int, int],
    frame_size1: Tuple[int, int],
    stereo_cfg: dict[str, Any],
    *,
    auto_stereo: Any = None,
) -> Tuple[Optional[Tuple[float, float, float]], Optional[float], Optional[float], bool, Tuple[float, float], Tuple[float, float], Optional[str]]:
    if auto_stereo is not None:
        p0 = scale_pixel_to_model(cand0["center_px"], frame_size0, auto_stereo)
        p1 = scale_pixel_to_model(cand1["center_px"], frame_size1, auto_stereo)
        try:
            pt, gap, ang = auto_stereo.triangulate(p0, p1)
        except Exception as exc:
            return None, None, None, False, p0, p1, f"triangulate_error:{exc}"
        xyz = (float(pt[0]), float(pt[1]), float(pt[2]))
        dlt_bounds = {"x": [100.0, 260.0], "y": [-100.0, 100.0], "z": [-30.0, 135.0]}
        in_ws = is_in_workspace(xyz, dlt_bounds)
        return xyz, float(gap), float(ang), in_ws, p0, p1, None

    p0 = scale_pixel_to_model(cand0["center_px"], frame_size0, model0)
    p1 = scale_pixel_to_model(cand1["center_px"], frame_size1, model1)
    try:
        pt, gap, ang = triangulate(model0, p0, model1, p1)
    except Exception as exc:
        return None, None, None, False, p0, p1, f"triangulate_error:{exc}"
    xyz = (float(pt[0]), float(pt[1]), float(pt[2]))
    in_ws = is_in_workspace(xyz, stereo_cfg.get("workspace_bounds"))
    return xyz, float(gap), float(ang), in_ws, p0, p1, None


def match_stereo_candidates(
    candidates0: list[dict[str, Any]],
    candidates1: list[dict[str, Any]],
    res0: dict[str, Any],
    res1: dict[str, Any],
    model0: Any,
    model1: Any,
    frame_size0: Tuple[int, int],
    frame_size1: Tuple[int, int],
    stereo_cfg: dict[str, Any],
    *,
    enforce_geometry: bool = True,
    cross_view_sim_map: Optional[dict[Tuple[int, int], float]] = None,
    auto_stereo: Any = None,
) -> StereoMatchResult:
    """校验两路 CLIP 匹配结果并计算双目 3D 坐标。

    参数:
        enforce_geometry:
            True（现场/已标定相机）时严格校验 ray_gap_mm、angle_deg 与安全工作区；
            False（离线未标定样图演示）时仍会计算三角化数据供参考，但不因标定机位不同而拒绝。
    """
    notes: list[str] = []
    reason0 = res0.get("reason", "unknown")
    reason1 = res1.get("reason", "unknown")

    # 1. 安全拦截或指令无效：任何一路触发都立刻中止，绝不放行
    for hard in ("unsafe_prompt", "invalid_prompt", "unsupported_prompt"):
        if reason0 == hard or reason1 == hard:
            return StereoMatchResult(ok=False, reason=hard, notes=[f"cam0={reason0}, cam1={reason1}"])

    # 任一路明确颜色冲突：不强行恢复，避免抓错颜色
    if reason0 == "color_conflict" or reason1 == "color_conflict":
        return StereoMatchResult(
            ok=False,
            reason="color_conflict",
            score_0=res0.get("score"),
            score_1=res1.get("score"),
            notes=[f"cam0={reason0}, cam1={reason1}"],
        )

    if not candidates0 or not candidates1:
        return StereoMatchResult(
            ok=False,
            reason="no_candidates",
            notes=[f"n0={len(candidates0)}, n1={len(candidates1)}"],
        )

    by_id0 = {c["id"]: c for c in candidates0}
    by_id1 = {c["id"]: c for c in candidates1}
    max_gap = float(stereo_cfg.get("max_ray_gap_mm", 10.0))
    min_ang = float(stereo_cfg.get("min_angle_deg", 5.0))
    min_cv_sim = float(stereo_cfg.get("min_cross_view_sim", 0.78))

    def _cv_sim(id0: int, id1: int) -> Optional[float]:
        if cross_view_sim_map is None:
            return None
        v = cross_view_sim_map.get((id0, id1))
        return float(v) if v is not None else None

    def _is_mutual_best_visual(id0: int, id1: int) -> bool:
        if not cross_view_sim_map:
            return True
        s = cross_view_sim_map.get((id0, id1))
        if s is None or s < min_cv_sim:
            return False
        best_for_0 = max((v for (k0, _), v in cross_view_sim_map.items() if k0 == id0), default=s)
        best_for_1 = max((v for (_, k1), v in cross_view_sim_map.items() if k1 == id1), default=s)
        # 要求两路候选在跨视角外观上互为近似最佳对应（防“左眼手枪+右眼鞋子”跨物块硬配）
        return (best_for_0 - s <= 0.04) and (best_for_1 - s <= 0.04)

    # 2. 两路各自都直接匹配成功：先验证它们的直接配对
    if res0.get("matched") and res1.get("matched"):
        c0 = by_id0[res0["target_id"]]
        c1 = by_id1[res1["target_id"]]
        xyz, gap, ang, in_ws, p0, p1, err = _eval_pair(
            c0, c1, model0, model1, frame_size0, frame_size1, stereo_cfg, auto_stereo=auto_stereo
        )
        cv_sim = _cv_sim(c0["id"], c1["id"])
        cv_ok = (cv_sim is None) or (cv_sim >= min_cv_sim)
        if err is None and (not enforce_geometry or (gap <= max_gap and ang >= min_ang and in_ws and cv_ok)):
            if not enforce_geometry and (gap > max_gap or not in_ws):
                notes.append(f"offline_uncalibrated_geometry(gap={gap:.1f}mm, in_ws={in_ws})")
            return StereoMatchResult(
                ok=True,
                reason="matched",
                recovered=False,
                target_id_0=c0["id"],
                target_id_1=c1["id"],
                center_px_0=tuple(c0["center_px"]),
                center_px_1=tuple(c1["center_px"]),
                scaled_px_0=p0,
                scaled_px_1=p1,
                score_0=float(res0["score"]),
                score_1=float(res1["score"]),
                point_xyz_mm=xyz,
                ray_gap_mm=gap,
                angle_deg=ang,
                in_workspace=in_ws,
                cross_view_sim=cv_sim,
                notes=notes,
            )
        if err is not None:
            notes.append(err)
        else:
            notes.append(
                f"direct_pair_rejected(gap={gap:.1f}mm, ang={ang:.1f}, in_ws={in_ws}, cv_sim={cv_sim})"
            )

    # 3. 联合几何重排恢复：仅在启用几何校验且允许恢复时尝试
    #    必须同时满足：3D 射线一致 + 桌面 Z 安全区内 + 跨视角图像外观互为最佳匹配
    can_recover = (
        enforce_geometry
        and bool(stereo_cfg.get("enable_joint_recovery", True))
        and (res0.get("matched") or res1.get("matched"))
        and reason0 not in HARD_BLOCK_REASONS
        and reason1 not in HARD_BLOCK_REASONS
    )
    if can_recover:
        top_k = int(stereo_cfg.get("recovery_top_k", 3))
        min_single = float(stereo_cfg.get("recovery_min_score", 0.25))
        min_avg = float(stereo_cfg.get("recovery_min_avg_score", 0.275))
        rank0 = res0.get("ranking", [])[:top_k]
        rank1 = res1.get("ranking", [])[:top_k]

        best_choice = None
        for r0_item in rank0:
            s0 = float(r0_item["score"])
            if s0 < min_single:
                continue
            c0 = by_id0.get(r0_item["id"])
            if c0 is None:
                continue
            for r1_item in rank1:
                s1 = float(r1_item["score"])
                if s1 < min_single or 0.5 * (s0 + s1) < min_avg:
                    continue
                c1 = by_id1.get(r1_item["id"])
                if c1 is None:
                    continue
                if not _is_mutual_best_visual(c0["id"], c1["id"]):
                    continue
                xyz, gap, ang, in_ws, p0, p1, err = _eval_pair(
                    c0, c1, model0, model1, frame_size0, frame_size1, stereo_cfg, auto_stereo=auto_stereo
                )
                if err is not None or not in_ws or gap > max_gap or ang < min_ang:
                    continue
                cv_sim = _cv_sim(c0["id"], c1["id"])
                combined = 0.5 * (s0 + s1) + (0.05 * cv_sim if cv_sim is not None else 0.0) - 0.001 * gap
                if best_choice is None or combined > best_choice[0]:
                    best_choice = (combined, c0, c1, s0, s1, xyz, gap, ang, in_ws, p0, p1, cv_sim)

        if best_choice is not None:
            _, c0, c1, s0, s1, xyz, gap, ang, in_ws, p0, p1, cv_sim = best_choice
            notes.append(f"joint_recovery_success(id0={c0['id']}, id1={c1['id']}, gap={gap:.1f}mm, cv_sim={cv_sim})")
            return StereoMatchResult(
                ok=True,
                reason="matched_recovered",
                recovered=True,
                target_id_0=c0["id"],
                target_id_1=c1["id"],
                center_px_0=tuple(c0["center_px"]),
                center_px_1=tuple(c1["center_px"]),
                scaled_px_0=p0,
                scaled_px_1=p1,
                score_0=s0,
                score_1=s1,
                point_xyz_mm=xyz,
                ray_gap_mm=gap,
                angle_deg=ang,
                in_workspace=in_ws,
                cross_view_sim=cv_sim,
                notes=notes,
            )

    # 4. 无法通过校验：返回清晰失败原因
    if res0.get("matched") and res1.get("matched"):
        # 说明两路语义都过关但几何校验未过
        c0 = by_id0[res0["target_id"]]
        c1 = by_id1[res1["target_id"]]
        xyz, gap, ang, in_ws, p0, p1, _ = _eval_pair(
            c0, c1, model0, model1, frame_size0, frame_size1, stereo_cfg, auto_stereo=auto_stereo
        )
        fail_reason = "out_of_workspace" if (in_ws is False) else "stereo_mismatch"
        return StereoMatchResult(
            ok=False,
            reason=fail_reason,
            target_id_0=c0["id"],
            target_id_1=c1["id"],
            center_px_0=tuple(c0["center_px"]),
            center_px_1=tuple(c1["center_px"]),
            scaled_px_0=p0,
            scaled_px_1=p1,
            score_0=float(res0["score"]),
            score_1=float(res1["score"]),
            point_xyz_mm=xyz,
            ray_gap_mm=gap,
            angle_deg=ang,
            in_workspace=in_ws,
            notes=notes,
        )

    # 至少一路语义匹配失败
    fail_reason = reason0 if not res0.get("matched") else reason1
    if not res0.get("matched") and not res1.get("matched") and reason0 != reason1:
        notes.append(f"cam0={reason0}, cam1={reason1}")
    return StereoMatchResult(
        ok=False,
        reason=fail_reason,
        score_0=res0.get("score"),
        score_1=res1.get("score"),
        notes=notes,
    )
