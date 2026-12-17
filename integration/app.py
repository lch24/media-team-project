# -*- coding: utf-8 -*-
"""端到端系统统一演示入口（支持离线样图模式 & 现场真机/半实物联调模式）。

常用命令（在仓库根目录执行）：
  1. 离线快速体验（不需要相机和机械臂，直接用 pictures/ 跑完整流程并出图）：
       python -m integration.app --mode offline --scene 1 --query "请抓取黄色的猫"

  2. 现场只接双目相机、不碰机械臂（安全联调视觉+CLIP+三角化+实时界面）：
       python -m integration.app --mode live --mock-arm

  3. 现场接相机 + 真机（只悬停不下压，最安全的真机首测）：
       python -m integration.app --mode live --hover-only

  4. 现场完整自动抓取放置（人工按 Enter 确认目标后执行）：
       python -m integration.app --mode live
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .hdr import capture_hardware_hdr_frame, probe_exposure_support
from .pipeline import REPO_ROOT, GraspPipeline, load_integration_config
from .visualizer import render_dashboard


def open_camera(index: int, width: int, height: int, backend_name: str = "auto", warmup: int = 15):
    """跨平台打开相机（Windows 优先 DSHOW/MSMF，macOS 优先 AVFOUNDATION，Linux 使用默认后端）。"""
    backends = []
    if backend_name == "dshow":
        backends = [cv2.CAP_DSHOW]
    elif backend_name == "msmf":
        backends = [cv2.CAP_MSMF]
    elif sys.platform.startswith("win"):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    elif sys.platform == "darwin":
        backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]

    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        ok_any = False
        for _ in range(max(1, warmup)):
            ok, frame = cap.read()
            if ok and frame is not None:
                ok_any = True
            time.sleep(0.02)
        if ok_any:
            return cap
        cap.release()
    return None


def run_offline(args: argparse.Namespace, pipeline: GraspPipeline, out_dir: Path) -> int:
    img0_path = Path(args.img0) if args.img0 else (REPO_ROOT / "pictures" / f"pic{args.scene}_A.jpg")
    img1_path = Path(args.img1) if args.img1 else (REPO_ROOT / "pictures" / f"pic{args.scene}_B.jpg")
    f0 = cv2.imread(str(img0_path))
    f1 = cv2.imread(str(img1_path))
    if f0 is None or f1 is None:
        print(f"[X] 无法读取图像: {img0_path} / {img1_path}")
        return 1

    print("[..] 正在预热 CLIP 模型 ...")
    w_s = pipeline.warmup()
    print(f"[OK] CLIP 加载完成 ({w_s:.2f}s)")

    query = args.query
    if not query:
        try:
            query = input("请输入抓取指令（中/英文，例如 '请抓取黄色的猫' 或 'red apple'）: ").strip()
        except EOFError:
            return 1

    res = pipeline.run_once(
        f0,
        f1,
        query,
        execute_arm=not args.no_arm,
        hover_only=args.hover_only,
        enforce_geometry=args.enforce_geometry,
        hdr_mode=args.hdr_mode,
    )
    print(json.dumps(res.summary_dict(), ensure_ascii=False, indent=2))

    disp0 = res.used_frame_0 if res.used_frame_0 is not None else f0
    disp1 = res.used_frame_1 if res.used_frame_1 is not None else f1
    dash = render_dashboard(disp0, disp1, res, pipeline.profiles, pipeline.views)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    save_path = out_dir / f"offline_scene{args.scene}_{stamp}.jpg"
    cv2.imwrite(str(save_path), dash)
    print(f"[OK] 可视化结果图已保存: {save_path}")

    if args.show:
        win = "Media-Cog End-to-End Demo (press any key to close)"
        cv2.imshow(win, dash)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def run_live(args: argparse.Namespace, pipeline: GraspPipeline, out_dir: Path) -> int:
    cam_cfg = pipeline.cfg.get("camera", {})
    from control.camera_select import resolve_camera_indices

    cam0_sel = args.cam0 if args.cam0 is not None else cam_cfg.get("cam0_index")
    cam1_sel = args.cam1 if args.cam1 is not None else cam_cfg.get("cam1_index")
    cam0_idx, cam1_idx = resolve_camera_indices(
        cam0_sel,
        cam1_sel,
        fallback=(
            int(pipeline.model0.camera_index or 0),
            int(pipeline.model1.camera_index or 1),
        ),
        log=print,
    )
    width = int(cam_cfg.get("width", pipeline.model0.image_width))
    height = int(cam_cfg.get("height", pipeline.model0.image_height))
    backend = str(cam_cfg.get("backend", "auto"))
    warmup = int(cam_cfg.get("warmup_frames", 15))

    print("[..] 正在预热 CLIP 模型 ...")
    w_s = pipeline.warmup()
    print(f"[OK] CLIP 加载完成 ({w_s:.2f}s)")

    if not pipeline.mock_arm:
        print("[..] 先将机械臂移到安全避让位，避免遮挡相机 ...")
        away_res = pipeline.arm.move_to_away()
        print("    ", away_res.message)
        if not away_res.success:
            print("[X] 机械臂移到安全位失败，已中止。")
            return 2

    cap0 = open_camera(int(cam0_idx), width, height, backend, warmup)
    cap1 = open_camera(int(cam1_idx), width, height, backend, warmup) if cap0 is not None else None
    if cap0 is None or cap1 is None:
        print(f"[X] 打开双目相机失败: cam0={cam0_idx}, cam1={cam1_idx}")
        if cap0 is not None:
            cap0.release()
        return 2

    hdr_cfg = pipeline.cfg.get("hdr", {})
    hardware_hdr_fn = None
    effective_hdr = (args.hdr_mode or hdr_cfg.get("mode", "adaptive")).lower()
    if effective_hdr != "off" and hdr_cfg.get("auto_probe_hardware", True):
        print("[..] 正在自动探测两路相机是否支持硬件手动调曝光 ...")
        p0 = probe_exposure_support(cap0, exposure_values=hdr_cfg.get("hardware_exposures", [-7.0, -5.0, -3.0]))
        p1 = probe_exposure_support(cap1, exposure_values=hdr_cfg.get("hardware_exposures", [-7.0, -5.0, -3.0]))
        if p0["supported"] and p1["supported"]:
            print(f"[OK] 两路相机均支持手动曝光（亮度幅度 {p0['luma_span']}/{p1['luma_span']}）-> 启用真·多曝光 HDR 兜底")

            def _grab_hw_hdr():
                evs = hdr_cfg.get("hardware_exposures", [-7.0, -5.0, -3.0])
                settle = int(hdr_cfg.get("hardware_settle_frames", 6))
                hf0 = capture_hardware_hdr_frame(cap0, exposure_values=evs, settle_frames=settle)
                hf1 = capture_hardware_hdr_frame(cap1, exposure_values=evs, settle_frames=settle)
                return hf0, hf1, "hardware_mertens"

            hardware_hdr_fn = _grab_hw_hdr
        else:
            print(
                f"[!] 相机锁定自动曝光（幅度 {p0['luma_span']}/{p1['luma_span']}）"
                "-> 自动切换为软件多帧降噪 + Mertens 虚拟 HDR 兜底"
            )

    def grab_pair():
        for _ in range(5):
            ok0, f0 = cap0.read()
            ok1, f1 = cap1.read()
            if ok0 and ok1 and f0 is not None and f1 is not None:
                return f0, f1
            time.sleep(0.03)
        raise RuntimeError("连续读取双目相机失败")

    out_dir.mkdir(parents=True, exist_ok=True)
    win = "Media-Cog Live Demo (Enter=Execute, r=Retry, n=New Query, s=Save, Esc=Quit)"
    print("\n现场联调快捷键：")
    print("  [Enter] 确认两路绿色十字对准同一目标后，执行抓取")
    print("  [r]     使用最新画面重新检测与匹配")
    print("  [n]     输入下一条抓取指令")
    print("  [s]     保存当前演示截图")
    print("  [Esc/q] 安全退出")

    try:
        instruction = args.query
        while True:
            if not instruction:
                try:
                    instruction = input("\n请输入抓取指令（输入 quit 退出）: ").strip()
                except EOFError:
                    break
                if not instruction or instruction.lower() in ("q", "quit", "exit"):
                    break

            res, f0, f1 = pipeline.run_with_retry(
                grab_pair,
                instruction,
                execute_arm=False,
                enforce_geometry=not args.no_geo_check,
                hdr_mode=args.hdr_mode,
                hardware_hdr_fn=hardware_hdr_fn,
            )
            dash = render_dashboard(f0, f1, res, pipeline.profiles, pipeline.views)
            print(json.dumps(res.summary_dict(), ensure_ascii=False, indent=2))

            if args.auto and res.stereo.ok and not args.no_arm:
                arm_res = pipeline.arm.pick_and_place(res.stereo.point_xyz_mm, hover_only=args.hover_only)
                print("[AUTO ARM]", arm_res.to_dict())
                instruction = None
                continue

            cv2.imshow(win, dash)
            action: Optional[str] = None
            while True:
                key = cv2.waitKey(50) & 0xFF
                if key in (27, ord("q")):
                    return 0
                if key == ord("s"):
                    p = out_dir / f"live_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(p), dash)
                    print(f"[OK] 已保存截图: {p}")
                elif key == ord("r"):
                    action = "retry"
                    break
                elif key == ord("n"):
                    action = "new"
                    break
                elif key in (13, 32):
                    action = "exec"
                    break

            if action == "retry":
                continue
            if action == "new":
                instruction = None
                continue
            if action == "exec":
                if not res.stereo.ok or res.stereo.point_xyz_mm is None:
                    print(f"[!] 当前未通过校验（{res.stereo.reason}），拒绝驱动机械臂。请按 r 重试或 n 换指令。")
                    continue
                if args.no_arm:
                    print("[OK] 已启用 --no-arm，跳过机械臂动作。")
                else:
                    arm_res = pipeline.arm.pick_and_place(
                        res.stereo.point_xyz_mm,
                        bin_name=res.target_bin,
                        hover_only=args.hover_only,
                    )
                    print("[ARM]", json.dumps(arm_res.to_dict(), ensure_ascii=False))
                instruction = None
    except KeyboardInterrupt:
        print("\n[!] 检测到 Ctrl+C 中断，尝试安全恢复机械臂 ...")
        if not pipeline.mock_arm:
            pipeline.arm.emergency_recover()
        return 130
    finally:
        cv2.destroyAllWindows()
        cap0.release()
        cap1.release()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="媒体认知项目端到端集成与演示程序")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline", help="offline=离线样图, live=现场相机")
    parser.add_argument("--config", default=None, help="自定义配置文件路径，默认 integration/config.json")
    parser.add_argument("--scene", type=int, default=1, help="offline 模式选用 pictures/pic{N}_A/B.jpg")
    parser.add_argument("--img0", default=None, help="offline 模式自定义 cam0 图片")
    parser.add_argument("--img1", default=None, help="offline 模式自定义 cam1 图片")
    parser.add_argument("--query", default="", help="抓取指令（中/英文）")
    parser.add_argument("--cam0", type=int, default=None, help="live 模式覆盖 cam0 索引")
    parser.add_argument("--cam1", type=int, default=None, help="live 模式覆盖 cam1 索引")
    parser.add_argument("--views", nargs=2, default=None, help="覆盖视角映射，例如 --views B A")
    parser.add_argument("--mock-arm", action="store_true", help="使用仿真机械臂（不连串口）")
    parser.add_argument("--no-arm", action="store_true", help="只做视觉与定位，不执行抓取")
    parser.add_argument("--hover-only", action="store_true", help="真机仅悬停到目标上方，不下压开泵")
    parser.add_argument("--auto", action="store_true", help="live 模式校验通过后无需人工按 Enter 直接抓取")
    parser.add_argument("--enforce-geometry", action="store_true", help="offline 模式强制启用双目几何校验")
    parser.add_argument("--no-geo-check", action="store_true", help="live 模式跳过双目射线 gap 校验（仅调试用）")
    parser.add_argument("--hdr-mode", choices=["off", "adaptive", "always"], default=None,
                        help="HDR 模式：off=关闭, adaptive=自适应兜底(默认), always=强制开启")
    parser.add_argument("--show", action="store_true", help="offline 模式弹出可视化窗口")
    parser.add_argument("--out", default=None, help="输出目录，默认读取 config.json")
    args = parser.parse_args()

    cfg = load_integration_config(args.config)
    if args.views:
        cfg["views"] = list(args.views)
    out_dir = Path(args.out) if args.out else (REPO_ROOT / cfg.get("output_dir", "integration/outputs"))
    mock_arm = True if (args.mode == "offline" or args.mock_arm) else False

    pipeline = GraspPipeline(cfg, runtime_mode=args.mode, mock_arm=mock_arm, log_path=out_dir / "events.jsonl")
    if args.mode == "offline":
        return run_offline(args, pipeline, out_dir)
    return run_live(args, pipeline, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
