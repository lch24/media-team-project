# -*- coding: utf-8 -*-
"""实时可视化演示画布渲染。

把左右两路画面先缩放到统一分辨率，再以 1:1 清晰像素叠加：
  - 青色 ROI 工作区轮廓
  - 每个候选方块的 bbox、编号与对应 CLIP 相似度得分（紧凑内嵌标签，避免相邻方块文字互相遮挡）
  - 最终选定目标的绿色粗框与十字准星（若为双目联合恢复则用橙色标识）
  - 底部状态与性能信息栏：指令、状态/拒识原因（含颜色冲突明细）、3D 坐标 Q、射线误差 gap_mm、各阶段耗时
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import cv2
import numpy as np

from .pipeline import PipelineResult

# OpenCV BGR 配色
C_ROI = (220, 200, 0)         # 青色：工作区 ROI
C_CAND = (200, 200, 200)      # 灰白：普通候选框
C_TARGET = (40, 220, 40)      # 亮绿：直选命中
C_RECOVER = (0, 180, 255)     # 橙黄：双目联合恢复命中
C_WARN = (0, 80, 240)         # 红色：拒绝/警告
C_BG = (24, 24, 28)           # 深灰信息栏底色
C_TEXT = (240, 240, 240)


def _draw_single_view(
    frame_bgr: np.ndarray,
    profile: dict[str, Any],
    candidates: list[dict[str, Any]],
    clip_res: dict[str, Any],
    selected_id: Optional[int],
    recovered: bool,
    title: str,
    panel_width: int = 640,
) -> np.ndarray:
    orig_h, orig_w = frame_bgr.shape[:2]
    target_w = int(panel_width)
    target_h = max(1, int(round(orig_h * target_w / max(1, orig_w))))
    canvas = (
        frame_bgr.copy()
        if (orig_w == target_w and orig_h == target_h)
        else cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    )
    sx = target_w / max(1, orig_w)
    sy = target_h / max(1, orig_h)

    # 1. 画工作区 ROI 多边形
    roi = np.asarray(profile["roi"], np.float32) * [target_w - 1, target_h - 1]
    cv2.polylines(canvas, [np.rint(roi).astype(np.int32)], True, C_ROI, 2, cv2.LINE_AA)

    # 2. 建立 candidate_id -> CLIP score 映射
    score_map = {item["id"]: float(item["score"]) for item in clip_res.get("ranking", [])}

    # 3. 先画非目标候选，再画选中目标（保证目标框和标签始终在最上层）
    ordered = sorted(candidates, key=lambda c: (selected_id is not None and c["id"] == selected_id))
    for cand in ordered:
        cid = cand["id"]
        x1, y1, x2, y2 = [
            int(round(cand["bbox"][0] * sx)),
            int(round(cand["bbox"][1] * sy)),
            int(round(cand["bbox"][2] * sx)),
            int(round(cand["bbox"][3] * sy)),
        ]
        cx = int(round(cand["center_px"][0] * sx))
        cy = int(round(cand["center_px"][1] * sy))
        is_sel = selected_id is not None and cid == selected_id
        color = (C_RECOVER if recovered else C_TARGET) if is_sel else C_CAND

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2 if is_sel else 1, cv2.LINE_AA)
        quad = np.asarray([[p[0] * sx, p[1] * sy] for p in cand["quad_px"]], dtype=np.int32)
        cv2.polylines(canvas, [quad], True, color, 2 if is_sel else 1, cv2.LINE_AA)

        clip_s = score_map.get(cid)
        label = f"#{cid}" if clip_s is None else f"#{cid} {clip_s:.2f}" if not is_sel else f"#{cid} {clip_s:.3f}"
        fscale = 0.42 if is_sel else 0.34
        fthick = 1
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fscale, fthick)

        # 选中目标标签放框外上方，普通候选放框内左上角，避免相邻方块标签互相覆盖
        if is_sel:
            bx1 = max(2, min(target_w - tw - 8, x1))
            by2 = max(th + 6, y1 - 2)
            by1 = max(0, by2 - th - 6)
        else:
            bx1 = max(2, min(target_w - tw - 6, x1 + 1))
            by1 = max(2, min(target_h - th - 6, y1 + 1))
            by2 = by1 + th + 5

        cv2.rectangle(canvas, (bx1, by1), (bx1 + tw + 6, by2), C_BG, -1)
        cv2.putText(
            canvas,
            label,
            (bx1 + 3, by2 - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            fscale,
            color,
            fthick,
            cv2.LINE_AA,
        )

        if is_sel:
            cv2.drawMarker(canvas, (cx, cy), color, cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 3, (0, 0, 255), -1)

    # 4. 左上角相机标题与单路状态
    reason = clip_res.get("reason", "-")
    header = f"{title} | cands={len(candidates)} | {reason}"
    (hw, hh), _ = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    cv2.rectangle(canvas, (0, 0), (min(target_w, hw + 16), hh + 14), C_BG, -1)
    cv2.putText(canvas, header, (8, hh + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.50, C_TEXT, 1, cv2.LINE_AA)
    return canvas


def render_dashboard(
    frame0_bgr: np.ndarray,
    frame1_bgr: np.ndarray,
    result: PipelineResult,
    profiles: dict[str, dict[str, Any]],
    views: Sequence[str] = ("A", "B"),
    *,
    panel_width: int = 640,
) -> np.ndarray:
    """渲染双目拼接可视化演示画面（先缩放再以 1:1 像素叠加清晰标注）。"""
    st = result.stereo
    left_s = _draw_single_view(
        frame0_bgr,
        profiles[views[0]],
        result.candidates_0,
        result.clip_0,
        st.target_id_0 if st.ok else None,
        st.recovered,
        f"CAM0 ({views[0]})",
        panel_width=panel_width,
    )
    right_s = _draw_single_view(
        frame1_bgr,
        profiles[views[1]],
        result.candidates_1,
        result.clip_1,
        st.target_id_1 if st.ok else None,
        st.recovered,
        f"CAM1 ({views[1]})",
        panel_width=panel_width,
    )

    if left_s.shape[0] != right_s.shape[0]:
        min_h = min(left_s.shape[0], right_s.shape[0])
        left_s = cv2.resize(left_s, (panel_width, min_h))
        right_s = cv2.resize(right_s, (panel_width, min_h))

    top = cv2.hconcat([left_s, right_s])
    bar_h = 98
    bar = np.full((bar_h, top.shape[1], 3), C_BG, dtype=np.uint8)

    if st.ok:
        badge_color = C_RECOVER if st.recovered else C_TARGET
    else:
        badge_color = C_WARN

    badge_text = result.status[:26]
    (bw, _), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    badge_x2 = max(230, bw + 32)
    cv2.rectangle(bar, (12, 12), (badge_x2, 46), badge_color, -1)
    cv2.putText(
        bar,
        badge_text,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (15, 15, 15) if st.ok else (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    norm_label = result.clip_0.get("label") or result.clip_1.get("label") or "(blocked/invalid)"
    bin_tag = f" -> {result.target_bin}" if result.target_bin else ""
    hdr_tag = f"  |  HDR:{result.hdr_mode}" if result.hdr_used else ""
    line1 = f"Target: {norm_label}{bin_tag}   |   Attempts: {result.attempts}   |   Frame #{result.frame_id}{hdr_tag}"

    if st.point_xyz_mm is not None:
        q = st.point_xyz_mm
        flange_tag = (
            f"  flange=({result.target_flange_xy[0]:.1f},{result.target_flange_xy[1]:.1f})"
            if result.target_flange_xy is not None else ""
        )
        line2 = (
            f"3D Q=({q[0]:.1f}, {q[1]:.1f}, {q[2]:.1f}) mm{flange_tag}  "
            f"gap={st.ray_gap_mm:.2f} mm  in_ws={st.in_workspace}"
        )
    elif st.reason == "color_conflict":
        c_info = []
        for idx, r in ((0, result.clip_0), (1, result.clip_1)):
            if r.get("alternative_color") and r.get("alternative_score") is not None:
                c_info.append(
                    f"cam{idx}: {r.get('score', 0):.3f} < {r['alternative_color']}({r['alternative_score']:.3f})"
                )
        detail = " | ".join(c_info) if c_info else "; ".join(st.notes)
        line2 = f"Color conflict rejected -> {detail}"
    else:
        line2 = f"Stereo: {st.reason}  " + ("; ".join(st.notes) if st.notes else "")

    t = result.timings
    line3 = (
        f"Timing (ms): hdr={t.hdr_ms:.1f}  detect={t.detect_ms:.1f}  clip={t.match_ms:.1f}  "
        f"stereo={t.stereo_ms:.1f}  arm={t.arm_ms:.1f}  TOTAL={t.total_ms:.1f}"
    )

    cv2.putText(bar, line1, (badge_x2 + 16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, C_TEXT, 1, cv2.LINE_AA)
    cv2.putText(bar, line2, (16, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 230, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, line3, (16, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 220, 170), 1, cv2.LINE_AA)

    return cv2.vconcat([top, bar])
