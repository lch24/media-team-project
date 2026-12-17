# -*- coding: utf-8 -*-
"""双目桌面校准、25 点 LED 倾角测量、视觉闭环自动调平与最优 rz 扫描桌面 GUI。

一键启动（仓库根目录）：
    python -m integration.led_tilt_gui

核心特点：
  - 告别繁琐命令行参数，按按钮 1 -> 2 -> 3 -> 4 -> 5 顺序点按即可完成全部实测；
  - 自动读取机械臂当前位姿 (x,y,z,rx,ry,rz) 与 J1~J6 关节角，无需人工手记 rz；
  - 内置“松力手拖 / 锁力固定”按钮，方便手动拖到左/中/右/前/后多点采样；
  - 内置“扫描最优 rz”功能：不移动机械臂，自动计算黄板工作区与 4 个箱子共同可达且 J4/J5 活动余量最大的推荐 rz；
  - 内置“离线演示”按钮：今晚无硬件时也能直接在 Mac 上点击预览完整界面与 25 点 LED 效果。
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
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from control.calibration import CameraModel

from .led_tilt_probe import (
    REPO_ROOT,
    _active_tilt_dict,
    _append_sample_log,
    _joint_summary,
    _measure_avg_tilt,
    _move_arm_ori,
    _open_cam,
    _wrap_deg,
    calibrate_table_plane_from_frames,
    detect_camera_order_from_frames,
    extract_led_grid_5x5,
    load_table_normal,
    run_on_frames,
    solve_damped_level_step,
    solve_stereo_led_tilt,
)

# 高对比度深蓝灰配色 + 白底深字输入/下拉框
BG_MAIN = "#121622"
BG_CARD = "#1e2433"
BG_INPUT = "#ffffff"
FG_INPUT = "#0f172a"
FG_TEXT = "#f8fafc"
FG_MUTED = "#cbd5e1"
ACCENT_GREEN = "#22c55e"
ACCENT_BLUE = "#2563eb"
ACCENT_CYAN = "#0891b2"
ACCENT_AMBER = "#f59e0b"
ACCENT_PURPLE = "#7c3aed"
ACCENT_RED = "#ef4444"
BORDER_COLOR = "#334155"


class _FlatButton(tk.Label):
    """跨平台（macOS / Windows）彩色扁平按钮。"""

    def __init__(self, parent, text, command, bg, fg="#ffffff", font_size=11, bold=False, padx=12, pady=7):
        self._bg = bg
        self._fg = fg
        self._cmd = command
        self._enabled = True
        super().__init__(
            parent,
            text=text,
            bg=bg,
            fg=fg,
            padx=padx,
            pady=pady,
            cursor="hand2",
            font=("Helvetica", font_size, "bold" if bold else "normal"),
        )
        self.bind("<Button-1>", self._on_click)

    def _on_click(self, _event=None):
        if self._enabled and callable(self._cmd):
            self._cmd()

    def configure(self, cnf=None, **kw):
        if "state" in kw:
            st = kw.pop("state")
            self._enabled = (st != tk.DISABLED)
            if self._enabled:
                super().configure(bg=self._bg, fg=self._fg, cursor="hand2")
            else:
                super().configure(bg="#2b303c", fg="#64748b", cursor="arrow")
        if "bg" in kw:
            self._bg = kw["bg"]
        if "fg" in kw:
            self._fg = kw["fg"]
        if kw or cnf is not None:
            return super().configure(cnf, **kw)
        return None

    config = configure


class LedTiltGUI:
    def __init__(
        self,
        root: tk.Tk,
        *,
        model0_path: Optional[str] = None,
        model1_path: Optional[str] = None,
        out_dir: Optional[str] = None,
        cam0_override: Optional[int] = None,
        cam1_override: Optional[int] = None,
    ):
        self.root = root
        self.root.title("双目桌面基准 · 25点LED倾角闭环调平与rz分析工具")
        self.root.geometry("1420x860")
        self.root.minsize(1160, 720)
        self.root.configure(bg=BG_MAIN)

        self.model0_path = Path(model0_path or (REPO_ROOT / "control/data/dual_cam0.json"))
        self.model1_path = Path(model1_path or (REPO_ROOT / "control/data/dual_cam1.json"))
        self.out_dir = Path(out_dir or (REPO_ROOT / "integration/outputs/led_tilt"))
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.model0 = CameraModel.load(str(self.model0_path))
        self.model1 = CameraModel.load(str(self.model1_path))
        from control.camera_select import resolve_camera_indices

        self.c0_idx, self.c1_idx = resolve_camera_indices(
            cam0_override,
            cam1_override,
            fallback=(
                int(self.model0.camera_index if self.model0.camera_index is not None else 0),
                int(self.model1.camera_index if self.model1.camera_index is not None else 1),
            ),
            log=print,
        )

        # 参数变量
        self.cam0_var = tk.IntVar(value=self.c0_idx)
        self.cam1_var = tk.IntVar(value=self.c1_idx)
        self.cam0_var.trace_add("write", lambda *_: self._sync_cam_indices())
        self.cam1_var.trace_add("write", lambda *_: self._sync_cam_indices())
        self.color_var = tk.StringVar(value="green")
        self.bright_var = tk.IntVar(value=140)
        self.res_var = tk.StringVar(value="1280x720")
        self.frames_var = tk.IntVar(value=10)
        self.mjpg_var = tk.BooleanVar(value=True)
        self.use_arm_var = tk.BooleanVar(value=True)
        self.note_var = tk.StringVar(value="center")
        self.target_deg_var = tk.DoubleVar(value=1.0)

        self.busy = False
        self.servos_released = False
        self.sample_count = self._count_existing_samples()
        self._photo_ref: Optional[ImageTk.PhotoImage] = None
        self.ui_queue: queue.Queue = queue.Queue()

        self._setup_styles()
        self._build_layout()
        self._refresh_table_badge()
        self._append_log(
            f"已加载标定模型: cam0={self.c0_idx}, cam1={self.c1_idx} "
            f"({int(self.model0.image_width)}x{int(self.model0.image_height)})"
        )
        self._append_log("提示：首次连机建议先点顶部【自动识别左右眼】确认 cam0/cam1 顺序，然后直接点第 3 步测倾角、第 4 步自动调平（第 2 步 ArUco 桌面标定可选）。")
        self.root.after(40, self._poll_queue)

    def _sync_cam_indices(self) -> None:
        try:
            self.c0_idx = int(self.cam0_var.get())
            self.c1_idx = int(self.cam1_var.get())
        except Exception:
            pass

    def _count_existing_samples(self) -> int:
        p = self.out_dir / "tilt_samples.jsonl"
        if not p.exists():
            return 0
        try:
            return sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
        except Exception:
            return 0

    def _setup_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background=BG_MAIN)
        style.configure("TLabel", background=BG_MAIN, foreground=FG_TEXT, font=("Helvetica", 11))
        style.configure(
            "TCheckbutton",
            background=BG_CARD,
            foreground="#f8fafc",
            indicatorcolor="#ffffff",
            font=("Helvetica", 11),
        )
        style.map(
            "TCheckbutton",
            background=[("active", BG_CARD)],
            foreground=[("active", "#ffffff")],
            indicatorcolor=[("selected", "#22c55e"), ("!selected", "#ffffff")],
        )
        style.configure(
            "TCombobox",
            fieldbackground="#ffffff",
            background="#e2e8f0",
            foreground="#0f172a",
            arrowcolor="#0f172a",
            bordercolor="#64748b",
            padding=(6, 3),
            font=("Helvetica", 11),
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", "#ffffff"), ("active", "#ffffff")],
            foreground=[("readonly", "#0f172a"), ("active", "#0f172a")],
            selectbackground=[("readonly", "#ffffff")],
            selectforeground=[("readonly", "#0f172a")],
        )
        self.root.option_add("*TCombobox*Listbox.background", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.foreground", "#0f172a")
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#2563eb")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

    def _build_layout(self) -> None:
        # 顶部 2 行设置栏
        top = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        top.pack(fill=tk.X, padx=10, pady=(10, 6))

        r1 = tk.Frame(top, bg=BG_CARD)
        r1.pack(fill=tk.X, padx=10, pady=(8, 4))
        tk.Label(r1, text="25 点 LED 视觉调平与姿态分析控制台", bg=BG_CARD, fg="#ffffff",
                 font=("Helvetica", 14, "bold")).pack(side=tk.LEFT, padx=(0, 14))

        self.table_badge = tk.Label(r1, text="● 桌面基准：未标定", bg="#3b2f14", fg="#fbbf24",
                                    font=("Helvetica", 10, "bold"), padx=10, pady=4)
        self.table_badge.pack(side=tk.RIGHT)

        self.btn_demo = _FlatButton(r1, "离线演示测试", self._on_offline_demo, bg="#334155", font_size=10, padx=10, pady=4)
        self.btn_demo.pack(side=tk.RIGHT, padx=(0, 8))

        self.btn_autodetect = _FlatButton(r1, "自动识别左右眼", self._on_auto_detect_cams, bg=ACCENT_BLUE, font_size=10, bold=True, padx=10, pady=4)
        self.btn_autodetect.pack(side=tk.RIGHT, padx=(0, 8))

        self.btn_swap = _FlatButton(r1, "⇄ 交换左右相机", self._on_swap_cams, bg=ACCENT_AMBER, fg="#1f1400", font_size=10, bold=True, padx=10, pady=4)
        self.btn_swap.pack(side=tk.RIGHT, padx=(0, 8))

        r2 = tk.Frame(top, bg=BG_CARD)
        r2.pack(fill=tk.X, padx=10, pady=(0, 8))

        tk.Label(r2, text="cam0:", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 10)).pack(side=tk.LEFT)
        ttk.Combobox(r2, textvariable=self.cam0_var, values=[0, 1, 2, 3], width=3, state="readonly").pack(side=tk.LEFT, padx=(3, 6))

        tk.Label(r2, text="cam1:", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 10)).pack(side=tk.LEFT)
        ttk.Combobox(r2, textvariable=self.cam1_var, values=[0, 1, 2, 3], width=3, state="readonly").pack(side=tk.LEFT, padx=(3, 10))

        tk.Label(r2, text="画幅:", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 10)).pack(side=tk.LEFT)
        ttk.Combobox(r2, textvariable=self.res_var, values=["1280x720", "640x480"], width=9, state="readonly").pack(side=tk.LEFT, padx=(3, 10))

        tk.Label(r2, text="LED:", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 10)).pack(side=tk.LEFT)
        ttk.Combobox(r2, textvariable=self.color_var, values=["green", "red", "blue"], width=6, state="readonly").pack(side=tk.LEFT, padx=(3, 8))

        tk.Label(r2, text="亮度:", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 10)).pack(side=tk.LEFT)
        ttk.Combobox(r2, textvariable=self.bright_var, values=[100, 120, 140, 180, 220, 255], width=4, state="readonly").pack(side=tk.LEFT, padx=(3, 8))

        tk.Label(r2, text="帧数:", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 10)).pack(side=tk.LEFT)
        ttk.Combobox(r2, textvariable=self.frames_var, values=[5, 8, 10, 15], width=3, state="readonly").pack(side=tk.LEFT, padx=(3, 8))

        tk.Label(r2, text="目标(°):", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 10)).pack(side=tk.LEFT)
        ttk.Combobox(r2, textvariable=self.target_deg_var, values=[0.5, 1.0, 1.5, 2.0], width=4, state="readonly").pack(side=tk.LEFT, padx=(3, 8))

        ttk.Checkbutton(r2, text="MJPG", variable=self.mjpg_var).pack(side=tk.LEFT, padx=4)
        ttk.Checkbutton(r2, text="连机械臂串口", variable=self.use_arm_var).pack(side=tk.LEFT, padx=4)

        # 主体区：左画布+操作按钮，右实时数据+日志
        body = tk.Frame(self.root, bg=BG_MAIN)
        body.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        left_col = tk.Frame(body, bg=BG_MAIN)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        canvas_card = tk.Frame(left_col, bg="#0b0e14", highlightbackground=BORDER_COLOR, highlightthickness=1)
        canvas_card.pack(fill=tk.BOTH, expand=True)
        self.image_label = tk.Label(
            canvas_card,
            bg="#0b0e14",
            fg=FG_MUTED,
            font=("Helvetica", 13),
            text="等待测量……\n\n建议顺序：\n1. 测 MJPG 720p  →  2. 标定桌面基准  →  3. 测当前 LED 倾角  →  4. 自动调平  →  5. 扫描最优 rz",
        )
        self.image_label.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # 底部操作区（2 行清晰大按钮）
        ctrl = tk.Frame(left_col, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        ctrl.pack(fill=tk.X, pady=(8, 0))

        b_row1 = tk.Frame(ctrl, bg=BG_CARD)
        b_row1.pack(fill=tk.X, padx=10, pady=(10, 6))

        self.btn_mjpg = _FlatButton(b_row1, "1. 测 MJPG/720p", self._on_probe_mjpg, bg=ACCENT_BLUE, bold=True)
        self.btn_mjpg.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_table = _FlatButton(b_row1, "2. 标定桌面基准", self._on_calibrate_table, bg=ACCENT_CYAN, bold=True)
        self.btn_table.pack(side=tk.LEFT, padx=6)

        self.btn_measure = _FlatButton(b_row1, "3. 测当前 LED 倾角", self._on_measure_led, bg=ACCENT_GREEN, fg="#06210f", bold=True)
        self.btn_measure.pack(side=tk.LEFT, padx=6)

        self.btn_level = _FlatButton(b_row1, "4. 视觉闭环自动调平", self._on_auto_level, bg=ACCENT_AMBER, fg="#1f1400", bold=True)
        self.btn_level.pack(side=tk.LEFT, padx=6)

        self.btn_rz = _FlatButton(b_row1, "5. 扫描最优 rz (自动算)", self._on_scan_rz, bg=ACCENT_PURPLE, bold=True)
        self.btn_rz.pack(side=tk.LEFT, padx=6)

        b_row2 = tk.Frame(ctrl, bg=BG_CARD)
        b_row2.pack(fill=tk.X, padx=10, pady=(0, 10))

        tk.Label(b_row2, text="位置标签(自动写入日志):", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 10)).pack(side=tk.LEFT)
        ttk.Combobox(
            b_row2,
            textvariable=self.note_var,
            values=["center", "left", "right", "front", "back", "binA_side", "binC_side"],
            width=12,
        ).pack(side=tk.LEFT, padx=(4, 14))

        self.btn_release = _FlatButton(
            b_row2, "松力手拖（移到新位置后记得再点锁力）", self._on_toggle_release, bg=ACCENT_RED, font_size=10, bold=True
        )
        self.btn_release.pack(side=tk.LEFT, padx=4)

        self.btn_read_arm = _FlatButton(
            b_row2, "只读机械臂当前位姿/关节", self._on_read_arm_only, bg="#334155", font_size=10
        )
        self.btn_read_arm.pack(side=tk.RIGHT)

        self.action_buttons = [
            self.btn_mjpg, self.btn_table, self.btn_measure, self.btn_level,
            self.btn_rz, self.btn_release, self.btn_read_arm, self.btn_demo,
            self.btn_swap, self.btn_autodetect,
        ]

        # 右侧实时数据与日志面板
        right_col = tk.Frame(body, bg=BG_MAIN, width=380)
        right_col.pack(side=tk.RIGHT, fill=tk.Y)
        right_col.pack_propagate(False)

        # 倾角大字卡
        tilt_card = tk.Frame(right_col, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        tilt_card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(tilt_card, text="实时视觉倾角（相对桌面基准）", bg=BG_CARD, fg="#ffffff",
                 font=("Helvetica", 12, "bold")).pack(anchor=tk.W, padx=10, pady=(8, 4))
        self.big_tilt_lbl = tk.Label(tilt_card, text="-- °", bg="#141925", fg="#38bdf8",
                                     font=("Helvetica", 26, "bold"), pady=8)
        self.big_tilt_lbl.pack(fill=tk.X, padx=10, pady=(0, 4))
        self.tilt_detail_lbl = tk.Label(
            tilt_card,
            text="X 分量: -   Y 分量: -\n相对世界Z: -   平面误差: -\n单帧抖动 std: -   射线 gap: -",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Menlo", 10),
            justify=tk.LEFT,
            anchor=tk.W,
        )
        self.tilt_detail_lbl.pack(fill=tk.X, padx=10, pady=(0, 8))

        # 机械臂与雅可比卡片
        arm_card = tk.Frame(right_col, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        arm_card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(arm_card, text="机械臂位姿 / J4-J6 取向 / 雅可比", bg=BG_CARD, fg="#ffffff",
                 font=("Helvetica", 12, "bold")).pack(anchor=tk.W, padx=10, pady=(8, 4))
        self.arm_detail_lbl = tk.Label(
            arm_card,
            text=f"XYZ: -\n自报 ori (rx,ry,rz): -\nJ1~J6: -\nJ4/J5 距限位余量: -\n已采集样本数: {self.sample_count}",
            bg=BG_CARD,
            fg="#dbeafe",
            font=("Menlo", 10),
            justify=tk.LEFT,
            anchor=tk.W,
        )
        self.arm_detail_lbl.pack(fill=tk.X, padx=10, pady=(0, 8))

        # 滚动日志卡片
        log_card = tk.Frame(right_col, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        log_card.pack(fill=tk.BOTH, expand=True)
        tk.Label(log_card, text="实测输出日志", bg=BG_CARD, fg="#ffffff",
                 font=("Helvetica", 12, "bold")).pack(anchor=tk.W, padx=10, pady=(8, 4))
        self.log_box = tk.Text(
            log_card,
            bg="#0e1118",
            fg="#e2e8f0",
            relief=tk.FLAT,
            font=("Menlo", 9),
            wrap=tk.WORD,
            state=tk.DISABLED,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 8))

    # ------------------------------------------------------------------ 队列/UI 工具
    def _post(self, fn, *args, **kwargs) -> None:
        self.ui_queue.put((fn, args, kwargs))

    def _poll_queue(self) -> None:
        try:
            while True:
                fn, args, kwargs = self.ui_queue.get_nowait()
                fn(*args, **kwargs)
        except queue.Empty:
            pass
        self.root.after(40, self._poll_queue)

    def _append_log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, f"[{stamp}] {msg}\n")
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        st = tk.DISABLED if busy else tk.NORMAL
        for b in self.action_buttons:
            b.configure(state=st)

    def _show_image_path(self, path: str | Path) -> None:
        img = cv2.imread(str(path))
        if img is None:
            return
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        max_w = max(640, self.image_label.winfo_width() - 12)
        max_h = max(360, self.image_label.winfo_height() - 12)
        if max_w < 100 or max_h < 100:
            max_w, max_h = 960, 540
        pil.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(pil)
        self._photo_ref = photo
        self.image_label.configure(image=photo, text="")

    def _refresh_table_badge(self) -> tuple[np.ndarray, Optional[dict[str, Any]]]:
        tp = self.out_dir / "table_plane.json"
        ref, meta = load_table_normal(tp if tp.exists() else None)
        if meta is not None:
            self.table_badge.configure(
                text=f"● 桌面基准就绪 ({len(meta['marker_ids'])}码, 倾角{meta['table_tilt_from_world_z_deg']}°)",
                bg="#123524",
                fg=ACCENT_GREEN,
            )
        else:
            self.table_badge.configure(text="● 基准：标定系世界Z (推荐)", bg="#1e3a5f", fg="#93c5fd")
        return ref, meta

    def _capture_wh(self) -> tuple[int, int]:
        try:
            parts = self.res_var.get().lower().split("x")
            return int(parts[0]), int(parts[1])
        except Exception:
            return int(self.model0.image_width), int(self.model0.image_height)

    def _led_rgb_tuple(self) -> tuple[int, int, int]:
        v = max(20, min(255, int(self.bright_var.get())))
        c = self.color_var.get()
        if c == "green":
            return (0, v, 0)
        if c == "red":
            return (v, 0, 0)
        return (0, 0, v)

    def _open_arm(self):
        sys.path.insert(0, str(REPO_ROOT / "control"))
        from pymycobot.mycobot280 import MyCobot280
        from serial_port import find_arm_port

        port = find_arm_port()
        if not port:
            raise RuntimeError("未找到机械臂串口（请确认 USB UART 模式并关闭 MyStudio）")
        mc = MyCobot280(port, 115200, timeout=0.5)
        time.sleep(0.4)
        return mc

    def _update_tilt_panel(self, res: dict[str, Any], std_deg: Optional[float] = None) -> None:
        f25 = res["fit_25dots"]
        active = _active_tilt_dict(f25)
        tot = active["tilt_total_deg"]
        fg = ACCENT_GREEN if tot <= 1.0 else (ACCENT_AMBER if tot <= 4.0 else ACCENT_RED)
        tag = "相对桌面" if "vs_table" in f25 else "相对世界Z"
        self.big_tilt_lbl.configure(text=f"{tot:.2f}° ({tag})", fg=fg)
        std_s = f"{std_deg:.3f}°" if std_deg is not None else "-"
        self.tilt_detail_lbl.configure(
            text=(
                f"X 分量: {active['tilt_x_deg']:+.2f}°   Y 分量: {active['tilt_y_deg']:+.2f}°\n"
                f"相对世界Z: {f25['tilt_total_deg']:.2f}°   平面误差: {f25['plane_rmse_mm']:.3f} mm\n"
                f"单帧抖动 std: {std_s}   射线 gap: {res['mean_ray_gap_mm']:.2f} mm"
            )
        )

    def _update_arm_panel(
        self,
        coords: Optional[list[float]],
        angles: Optional[list[float]],
        jac: Optional[np.ndarray] = None,
    ) -> None:
        jinfo = _joint_summary(angles)
        xyz_s = str([round(v, 1) for v in coords[:3]]) if coords and len(coords) == 6 else "-"
        ori_s = str([round(v, 2) for v in coords[3:6]]) if coords and len(coords) == 6 else "-"
        ang_s = str(jinfo["angles_deg"]) if jinfo else "-"
        mar_s = f"{jinfo['j4_j5_margins_deg']}°" if jinfo else "-"
        jac_s = f"\n雅可比 J: {np.round(jac, 2).tolist()}" if jac is not None else ""
        self.arm_detail_lbl.configure(
            text=(
                f"XYZ: {xyz_s}\n"
                f"自报 ori (rx,ry,rz): {ori_s}\n"
                f"J1~J6: {ang_s}\n"
                f"J4/J5 距限位余量: {mar_s}\n"
                f"已采集样本数: {self.sample_count}{jac_s}"
            )
        )

    # ------------------------------------------------------------------ 按钮事件
    def _on_swap_cams(self) -> None:
        if self.busy:
            return
        a, b = int(self.cam0_var.get()), int(self.cam1_var.get())
        self.cam0_var.set(b)
        self.cam1_var.set(a)
        self._sync_cam_indices()
        self._append_log(f"[已交换相机] 当前绑定：cam0={self.c0_idx}，cam1={self.c1_idx}")

    def _on_auto_detect_cams(self) -> None:
        if self.busy:
            return
        self._set_busy(True)
        self._sync_cam_indices()
        c0_cur, c1_cur = self.c0_idx, self.c1_idx
        color = self.color_var.get()
        use_mjpg = bool(self.mjpg_var.get())
        self._append_log(f"正在抓拍一帧自动识别左右相机顺序（当前 cam0={c0_cur}, cam1={c1_cur}）...")

        def worker():
            w, h = int(self.model0.image_width), int(self.model0.image_height)
            cap0 = _open_cam(c0_cur, w, h, use_mjpg=use_mjpg)
            cap1 = _open_cam(c1_cur, w, h, use_mjpg=use_mjpg) if cap0 is not None else None
            if cap0 is None or cap1 is None:
                if cap0:
                    cap0.release()
                self._post(self._append_log, f"[错误] 打不开双目相机 cam0={c0_cur}, cam1={c1_cur}")
                self._post(self._set_busy, False)
                return
            try:
                f0 = f1 = None
                for _ in range(5):
                    ok0, t0 = cap0.read()
                    ok1, t1 = cap1.read()
                    if ok0 and ok1 and t0 is not None and t1 is not None:
                        f0, f1 = t0, t1
                if f0 is None or f1 is None:
                    raise RuntimeError("未能读取有效双目画面")
                det = detect_camera_order_from_frames(f0, f1, self.model0, self.model1, color=color)
                if not det["ok"]:
                    self._post(self._append_log, f"[未能自动判别] {det['reason']}")
                    return
                if det["swapped"]:
                    def _apply_swap():
                        self.cam0_var.set(c1_cur)
                        self.cam1_var.set(c0_cur)
                        self._sync_cam_indices()
                        self._append_log(f"[已自动修正] 检测到左右相机反了！已切换为 cam0={self.c0_idx}, cam1={self.c1_idx}（{det['reason']}）")
                    self._post(_apply_swap)
                    vis = cv2.hconcat([f1, f0])
                else:
                    self._post(self._append_log, f"[顺序正确] 当前 cam0={c0_cur}, cam1={c1_cur} 无需交换（{det['reason']}）")
                    vis = cv2.hconcat([f0, f1])
                preview = self.out_dir / "cam_order_check.png"
                cv2.imwrite(str(preview), vis)
                self._post(self._show_image_path, preview)
            except Exception as exc:
                self._post(self._append_log, f"[自动识别失败] {exc}")
            finally:
                cap0.release()
                cap1.release()
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _on_offline_demo(self) -> None:
        if self.busy:
            return
        self._set_busy(True)
        self._append_log("运行离线演示（使用仓库 cat_hover 实拍图展示 25 点 LED 提取效果）...")

        def worker():
            try:
                m0 = CameraModel.load(str(REPO_ROOT / "control/archive/dual_cam0_v1.json"))
                m1 = CameraModel.load(str(REPO_ROOT / "control/archive/dual_cam1_v1.json"))
                f0 = cv2.imread(str(REPO_ROOT / "control/archive/probe/cat_hover_cam0.png"))
                f1 = cv2.imread(str(REPO_ROOT / "control/archive/probe/cat_hover_cam1.png"))
                res = run_on_frames(f0, f1, m0, m1, "blue", self.out_dir, tag="gui_offline_demo")
                if res is None:
                    raise RuntimeError("离线示例提取失败")
                self._post(self._show_image_path, res["vis_path"])
                self._post(self._update_tilt_panel, res, None)
                self._post(self._append_log, f"[离线演示完成] 25 点平面误差={res['fit_25dots']['plane_rmse_mm']} mm，射线 gap={res['mean_ray_gap_mm']} mm")
            except Exception as exc:
                self._post(self._append_log, f"[错误] {exc}")
            finally:
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _on_probe_mjpg(self) -> None:
        if self.busy:
            return
        self._set_busy(True)
        self._append_log(f"开始探测双目相机 (cam0={self.c0_idx}, cam1={self.c1_idx}) 的 480p/720p 与 MJPG 支持...")

        def worker():
            tests = [
                ("640x480 默认", 640, 480, False),
                ("640x480 MJPG", 640, 480, True),
                ("1280x720 默认", 1280, 720, False),
                ("1280x720 MJPG", 1280, 720, True),
            ]
            for label, w, h, mjpg in tests:
                c0 = _open_cam(self.c0_idx, w, h, use_mjpg=mjpg)
                c1 = _open_cam(self.c1_idx, w, h, use_mjpg=mjpg) if c0 is not None else None
                if c0 is None or c1 is None:
                    self._post(self._append_log, f"  [X] {label}: 打开失败")
                    if c0:
                        c0.release()
                    if c1:
                        c1.release()
                    continue
                try:
                    t0 = time.perf_counter()
                    n = 0
                    f0 = f1 = None
                    while time.perf_counter() - t0 < 1.0:
                        ok0, tf0 = c0.read()
                        ok1, tf1 = c1.read()
                        if ok0 and ok1 and tf0 is not None and tf1 is not None:
                            f0, f1 = tf0, tf1
                            n += 1
                    fps = n / max(1e-3, time.perf_counter() - t0)
                    s0 = f"{f0.shape[1]}x{f0.shape[0]}" if f0 is not None else "?"
                    self._post(self._append_log, f"  [OK] {label}: 实际画幅 {s0}，双目同步 ≈ {fps:.1f} fps")
                finally:
                    c0.release()
                    c1.release()
            self._post(self._append_log, "MJPG 探测结束。")
            self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _on_calibrate_table(self) -> None:
        if self.busy:
            return
        self._set_busy(True)
        n_frames = int(self.frames_var.get())
        use_mjpg = bool(self.mjpg_var.get())
        self._append_log("正在用桌面平放的多枚 ArUco 码标定真实桌面法向量 n_table（请确保机械臂未遮挡工作区）...")

        def worker():
            w, h = int(self.model0.image_width), int(self.model0.image_height)
            c0 = _open_cam(self.c0_idx, w, h, use_mjpg=use_mjpg)
            c1 = _open_cam(self.c1_idx, w, h, use_mjpg=use_mjpg) if c0 is not None else None
            if c0 is None or c1 is None:
                if c0:
                    c0.release()
                self._post(self._append_log, f"[错误] 打不开双目相机 cam0={self.c0_idx}, cam1={self.c1_idx}")
                self._post(self._set_busy, False)
                return
            try:
                f0s, f1s = [], []
                for _ in range(max(1, n_frames)):
                    ok0, t0 = c0.read()
                    ok1, t1 = c1.read()
                    if ok0 and ok1 and t0 is not None and t1 is not None:
                        f0s.append(t0)
                        f1s.append(t1)
                if not f0s:
                    raise RuntimeError("未采集到有效双目帧")
                avg0 = np.clip(np.mean([x.astype(np.float32) for x in f0s], axis=0), 0, 255).astype(np.uint8)
                avg1 = np.clip(np.mean([x.astype(np.float32) for x in f1s], axis=0), 0, 255).astype(np.uint8)
                res = calibrate_table_plane_from_frames(avg0, avg1, self.model0, self.model1, self.out_dir)
                self._post(self._show_image_path, res["vis_path"])
                self._post(self._refresh_table_badge)
                if res["trusted"]:
                    self._post(
                        self._append_log,
                        f"[OK] 桌面基准标定成功！共同码={res['marker_ids']}，桌面相对世界Z倾角={res['table_tilt_from_world_z_deg']}°，rmse={res['plane_rmse_mm']}mm",
                    )
                else:
                    self._post(self._append_log, f"[未生效] {res.get('warning')}")
            except Exception as exc:
                self._post(self._append_log, f"[桌面标定失败] {exc}")
            finally:
                c0.release()
                c1.release()
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _on_measure_led(self) -> None:
        if self.busy:
            return
        self._set_busy(True)
        color = self.color_var.get()
        rgb = self._led_rgb_tuple()
        n_frames = int(self.frames_var.get())
        use_mjpg = bool(self.mjpg_var.get())
        use_arm = bool(self.use_arm_var.get())
        note = self.note_var.get().strip()
        ref_normal, table_meta = self._refresh_table_badge()
        self._append_log(f"开始测量 LED 倾角 (color={color}, RGB={rgb}, frames={n_frames}, note={note!r})...")

        def worker():
            coords = angles = None
            if use_arm:
                try:
                    mc = self._open_arm()
                    try:
                        mc.set_color(*rgb)
                        time.sleep(0.25)
                        c = mc.get_coords()
                        a = mc.get_angles()
                        if isinstance(c, (list, tuple)) and len(c) == 6 and c[0] != -1:
                            coords = [float(v) for v in c]
                        if isinstance(a, (list, tuple)) and len(a) == 6 and a[0] != -1:
                            angles = [float(v) for v in a]
                    finally:
                        mc.close()
                except Exception as exc:
                    self._post(self._append_log, f"[提示] 机械臂串口跳过：{exc}")

            w, h = self._capture_wh()
            c0 = _open_cam(self.c0_idx, w, h, use_mjpg=use_mjpg)
            c1 = _open_cam(self.c1_idx, w, h, use_mjpg=use_mjpg) if c0 is not None else None
            if c0 is None or c1 is None:
                if c0:
                    c0.release()
                self._post(self._append_log, f"[错误] 打不开双目相机 cam0={self.c0_idx}, cam1={self.c1_idx}")
                self._post(self._set_busy, False)
                return

            try:
                f0s, f1s = [], []
                for _ in range(max(1, n_frames)):
                    ok0, t0 = c0.read()
                    ok1, t1 = c1.read()
                    if ok0 and ok1 and t0 is not None and t1 is not None:
                        f0s.append(t0)
                        f1s.append(t1)
                if not f0s:
                    raise RuntimeError("未采集到有效帧")
                avg0 = np.clip(np.mean([x.astype(np.float32) for x in f0s], axis=0), 0, 255).astype(np.uint8)
                avg1 = np.clip(np.mean([x.astype(np.float32) for x in f1s], axis=0), 0, 255).astype(np.uint8)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                res = run_on_frames(
                    avg0, avg1, self.model0, self.model1, color, self.out_dir, tag=f"gui_{stamp}",
                    ref_normal=ref_normal if table_meta else None,
                )
                if res is None:
                    raise RuntimeError("未能提取 25 颗 LED（请确认机械臂在双目视野内，或尝试换绿/红灯与亮度）")

                per = []
                for f0, f1 in zip(f0s, f1s):
                    g0, _, _ = extract_led_grid_5x5(f0, color=color)
                    g1, _, _ = extract_led_grid_5x5(f1, color=color)
                    if g0 is not None and g1 is not None:
                        try:
                            s = solve_stereo_led_tilt(
                                g0, g1, (f0.shape[1], f0.shape[0]), (f1.shape[1], f1.shape[0]),
                                self.model0, self.model1, ref_normal=ref_normal if table_meta else None,
                            )
                            per.append(_active_tilt_dict(s["result"]["fit_25dots"])["tilt_total_deg"])
                        except Exception:
                            pass
                std_deg = float(np.std(per)) if len(per) >= 2 else None

                _append_sample_log(self.out_dir, {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "mode": "gui_measure",
                    "note": note,
                    "used_table_plane": table_meta is not None,
                    "arm_coords": coords,
                    "joints": _joint_summary(angles),
                    "tilt": _active_tilt_dict(res["fit_25dots"]),
                    "tilt_vs_z": {k: res["fit_25dots"][k] for k in ("tilt_total_deg", "tilt_x_deg", "tilt_y_deg")},
                    "plane_rmse_mm": res["fit_25dots"]["plane_rmse_mm"],
                    "single_frame_std_deg": round(std_deg, 3) if std_deg is not None else None,
                })
                self.sample_count += 1
                self._post(self._show_image_path, res["vis_path"])
                self._post(self._update_tilt_panel, res, std_deg)
                self._post(self._update_arm_panel, coords, angles, None)
                act = _active_tilt_dict(res["fit_25dots"])
                self._post(
                    self._append_log,
                    f"[测角完成] total={act['tilt_total_deg']:.2f}° (X={act['tilt_x_deg']:+.2f}°, Y={act['tilt_y_deg']:+.2f}°), "
                    f"rmse={res['fit_25dots']['plane_rmse_mm']}mm, gap={res['mean_ray_gap_mm']}mm, side={res['grid_side_mm']}mm, "
                    f"std={round(std_deg, 3) if std_deg is not None else '-'}°",
                )
                if res.get("swap_suspected"):
                    self._post(self._append_log, f"[警告] {res.get('swap_hint')}")
            except Exception as exc:
                self._post(self._append_log, f"[测量失败] {exc}")
            finally:
                c0.release()
                c1.release()
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _on_auto_level(self) -> None:
        if self.busy:
            return
        if self.servos_released:
            messagebox.showwarning("请先锁力", "机械臂当前处于松力手拖状态，请先点击下方按钮恢复锁力再调平！")
            return
        ref_normal, table_meta = self._refresh_table_badge()
        ref_txt = "真实桌面法向量 n_table" if table_meta else "标定系世界竖直轴 (0,0,1)"
        if not messagebox.askyesno(
            "安全确认 · 视觉闭环自动调平",
            f"即将保持当前位置 (x,y,z) 不动，基于【{ref_txt}】执行自动调平：\n\n"
            "1. 先原地轻试 rx/ry 各 +2.5° 自动算雅可比（不用手猜方向）；\n"
            "2. 最多迭代 5 步收敛到目标倾角以内（单步限幅 5°，总限幅 15°）；\n"
            "3. 任意一步变歪将自动回退到最直姿态。\n\n"
            "请确认机械臂周围安全、手远离运动范围。是否开始？",
        ):
            return

        self._set_busy(True)
        color = self.color_var.get()
        rgb = self._led_rgb_tuple()
        n_frames = int(self.frames_var.get())
        use_mjpg = bool(self.mjpg_var.get())
        target_deg = float(self.target_deg_var.get())
        note = self.note_var.get().strip()
        self._append_log(f"开始视觉闭环自动调平 (基准={ref_txt}, 目标<={target_deg}°, note={note!r})...")

        def worker():
            w, h = self._capture_wh()
            c0 = _open_cam(self.c0_idx, w, h, use_mjpg=use_mjpg)
            c1 = _open_cam(self.c1_idx, w, h, use_mjpg=use_mjpg) if c0 is not None else None
            if c0 is None or c1 is None:
                if c0:
                    c0.release()
                self._post(self._append_log, "[错误] 打不开双目相机")
                self._post(self._set_busy, False)
                return

            mc = None
            try:
                mc = self._open_arm()
                mc.set_color(*rgb)
                time.sleep(0.25)
                cur = mc.get_coords()
                init_angles = mc.get_angles()
                if not isinstance(cur, (list, tuple)) or len(cur) != 6 or cur[0] == -1:
                    raise RuntimeError("读不到机械臂当前坐标")
                cur = [float(v) for v in cur]
                base_xyz, base_ori = cur[:3], cur[3:6]
                stamp = time.strftime("%Y%m%d_%H%M%S")
                ref_arg = ref_normal if table_meta else None

                m0 = _measure_avg_tilt(c0, c1, self.model0, self.model1, color, n_frames, self.out_dir, f"glvl_{stamp}_init", ref_arg)
                if m0 is None:
                    raise RuntimeError("初始画面未能提取 25 颗 LED")
                t0 = _active_tilt_dict(m0["fit_25dots"])
                self._post(self._show_image_path, m0["vis_path"])
                self._post(self._update_tilt_panel, m0, None)
                self._post(self._update_arm_panel, cur, init_angles, None)
                self._post(self._append_log, f"[初始] 倾角={t0['tilt_total_deg']:.2f}° (X={t0['tilt_x_deg']:+.2f}°, Y={t0['tilt_y_deg']:+.2f}°), gap={m0['mean_ray_gap_mm']}mm, side={m0['grid_side_mm']}mm")

                if m0.get("swap_suspected") or t0["tilt_total_deg"] > 45.0:
                    msg = m0.get("swap_hint") or f"初始倾角异常 ({t0['tilt_total_deg']:.2f}° > 45°)"
                    self._post(self._append_log, f"[安全拦截] {msg}，已中止自动调平，请先点顶部【自动识别左右眼】或【⇄ 交换左右相机】！")
                    return

                if t0["tilt_total_deg"] <= target_deg:
                    self._post(self._append_log, f"[OK] 已经很直（<= {target_deg}°），无需调整！")
                    return

                probe = 2.5
                self._post(self._append_log, f"[辨识 1/2] 轻试 rx +{probe}° ...")
                if _move_arm_ori(mc, base_xyz, [base_ori[0] + probe, base_ori[1], base_ori[2]]) is None:
                    raise RuntimeError("rx 微扰 IK 无解")
                m_rx = _measure_avg_tilt(c0, c1, self.model0, self.model1, color, n_frames, self.out_dir, f"glvl_{stamp}_rx", ref_arg)
                if m_rx is None:
                    _move_arm_ori(mc, base_xyz, base_ori)
                    raise RuntimeError("rx 微扰后未检测到 25 颗 LED")
                t_rx = _active_tilt_dict(m_rx["fit_25dots"])
                j1 = np.array([(t_rx["tilt_x_deg"] - t0["tilt_x_deg"]) / probe,
                               (t_rx["tilt_y_deg"] - t0["tilt_y_deg"]) / probe])

                self._post(self._append_log, f"[辨识 2/2] 轻试 ry +{probe}° ...")
                if _move_arm_ori(mc, base_xyz, [base_ori[0], base_ori[1] + probe, base_ori[2]]) is None:
                    _move_arm_ori(mc, base_xyz, base_ori)
                    raise RuntimeError("ry 微扰 IK 无解")
                m_ry = _measure_avg_tilt(c0, c1, self.model0, self.model1, color, n_frames, self.out_dir, f"glvl_{stamp}_ry", ref_arg)
                if m_ry is None:
                    _move_arm_ori(mc, base_xyz, base_ori)
                    raise RuntimeError("ry 微扰后未检测到 25 颗 LED")
                t_ry = _active_tilt_dict(m_ry["fit_25dots"])
                j2 = np.array([(t_ry["tilt_x_deg"] - t0["tilt_x_deg"]) / probe,
                               (t_ry["tilt_y_deg"] - t0["tilt_y_deg"]) / probe])

                jac = np.column_stack([j1, j2])
                self._post(self._append_log, f"[雅可比辨识完成] J={np.round(jac, 3).tolist()}")

                _move_arm_ori(mc, base_xyz, base_ori)
                best_ori, best_tilt = list(base_ori), float(t0["tilt_total_deg"])
                cur_ori, cur_t = list(base_ori), t0

                for step in range(1, 6):
                    sol = solve_damped_level_step((cur_t["tilt_x_deg"], cur_t["tilt_y_deg"]), jac, damping=0.7, max_step_deg=5.0)
                    if sol is None:
                        self._post(self._append_log, "[停止] 雅可比奇异，停止调平以保安全")
                        break
                    drx, dry = sol
                    cand_ori = [_wrap_deg(cur_ori[0] + drx), _wrap_deg(cur_ori[1] + dry), cur_ori[2]]
                    total_shift = max(abs(_wrap_deg(cand_ori[0] - base_ori[0])), abs(_wrap_deg(cand_ori[1] - base_ori[1])))
                    if total_shift > 15.0:
                        self._post(self._append_log, f"[停止] 累计调整 {total_shift:.1f}° 超过安全上限 15°")
                        break

                    self._post(self._append_log, f"[迭代 {step}/5] 修正 drx={drx:+.2f}°, dry={dry:+.2f}° ...")
                    if _move_arm_ori(mc, base_xyz, cand_ori) is None:
                        self._post(self._append_log, "[停止] 目标姿态 IK 无解")
                        break
                    m_now = _measure_avg_tilt(c0, c1, self.model0, self.model1, color, n_frames, self.out_dir, f"glvl_{stamp}_i{step}", ref_arg)
                    if m_now is None:
                        _move_arm_ori(mc, base_xyz, best_ori)
                        self._post(self._append_log, "[停止] 未检测到 25 颗 LED，已回退最直姿态")
                        break
                    t_now = _active_tilt_dict(m_now["fit_25dots"])
                    self._post(self._show_image_path, m_now["vis_path"])
                    self._post(self._update_tilt_panel, m_now, None)
                    self._post(
                        self._append_log,
                        f"  -> 实测倾角={t_now['tilt_total_deg']:.2f}° (X={t_now['tilt_x_deg']:+.2f}°, Y={t_now['tilt_y_deg']:+.2f}°)",
                    )
                    if t_now["tilt_total_deg"] < best_tilt:
                        best_tilt, best_ori, cur_ori, cur_t = float(t_now["tilt_total_deg"]), list(cand_ori), list(cand_ori), t_now
                    else:
                        _move_arm_ori(mc, base_xyz, best_ori)
                        self._post(self._append_log, f"[回退] 本步未变直，已自动回退到最优 {best_tilt:.2f}°")
                        break
                    if best_tilt <= target_deg:
                        self._post(self._append_log, f"[OK] 调平成功！最终倾角 {best_tilt:.2f}° <= {target_deg}°")
                        break

                f_coords = mc.get_coords()
                f_angles = mc.get_angles()
                _append_sample_log(self.out_dir, {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "mode": "gui_auto_level",
                    "note": note,
                    "used_table_plane": table_meta is not None,
                    "init_coords": cur,
                    "init_joints": _joint_summary(init_angles),
                    "init_tilt": t0,
                    "jacobian": np.round(jac, 4).tolist(),
                    "final_ori_cmd": [round(v, 3) for v in best_ori],
                    "final_coords": f_coords,
                    "final_joints": _joint_summary(f_angles),
                    "final_tilt_deg": best_tilt,
                })
                self.sample_count += 1
                self._post(self._update_arm_panel, f_coords, f_angles, jac)
                self._post(self._append_log, f"[汇总] 调平前 {t0['tilt_total_deg']:.2f}° -> 调平后 {best_tilt:.2f}°，数据已存入 tilt_samples.jsonl")
            except Exception as exc:
                self._post(self._append_log, f"[自动调平异常] {exc}")
            finally:
                c0.release()
                c1.release()
                if mc is not None:
                    try:
                        mc.close()
                    except Exception:
                        pass
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _on_scan_rz(self) -> None:
        """不动机械臂！纯调用 IK 扫描 rz in [-180, 180) 找出覆盖黄板+4箱子且 J4/J5 余量最大的最佳 rz。"""
        if self.busy:
            return
        self._set_busy(True)
        self._append_log("开始自动扫描最优 rz（只算 IK，机械臂完全不动）...")

        def worker():
            mc = None
            try:
                mc = self._open_arm()
                cur_a = mc.get_angles()
                cur_c = mc.get_coords()
                if not isinstance(cur_a, (list, tuple)) or len(cur_a) != 6:
                    raise RuntimeError("读不到当前关节角")
                seed = [float(v) for v in cur_a]
                rx = float(cur_c[3]) if isinstance(cur_c, (list, tuple)) and len(cur_c) == 6 else -179.0
                ry = float(cur_c[4]) if isinstance(cur_c, (list, tuple)) and len(cur_c) == 6 else 1.0

                # 黄板 5 个典型工作点 + bins.json 中所有已记录箱子上方
                test_pts = [
                    ("board_center", [183.0, 3.0, 150.0]),
                    ("board_TL", [140.0, 45.0, 150.0]),
                    ("board_TR", [140.0, -40.0, 150.0]),
                    ("board_BL", [225.0, 45.0, 150.0]),
                    ("board_BR", [225.0, -40.0, 150.0]),
                ]
                bins_p = REPO_ROOT / "control/data/bins.json"
                if bins_p.exists():
                    for bname, binfo in json.loads(bins_p.read_text(encoding="utf-8")).items():
                        test_pts.append((bname, [float(binfo["x"]), float(binfo["y"]), 175.0]))

                ranked = []
                for rz in range(-180, 180, 15):
                    ok_cnt = 0
                    min_j45_margin = 999.0
                    min_all_margin = 999.0
                    for _, xyz in test_pts:
                        ik = mc.solve_inv_kinematics([xyz[0], xyz[1], xyz[2], rx, ry, float(rz)], seed)
                        if isinstance(ik, (list, tuple)) and len(ik) == 6 and all(float(v) != -1 for v in ik):
                            ok_cnt += 1
                            angs = [float(v) for v in ik]
                            m_all = min(165.0 - abs(v) for v in angs)
                            m_j45 = min(165.0 - abs(angs[3]), 165.0 - abs(angs[4]))
                            min_all_margin = min(min_all_margin, m_all)
                            min_j45_margin = min(min_j45_margin, m_j45)
                    if ok_cnt > 0:
                        ranked.append((ok_cnt, min_j45_margin, min_all_margin, rz))

                ranked.sort(reverse=True)
                self._post(self._append_log, f"[rz 扫描结果] 共测试 {len(test_pts)} 个代表点（黄板5点 + 4个箱子），推荐 Top-5：")
                for idx, (cnt, mj45, mall, rz) in enumerate(ranked[:5], 1):
                    self._post(
                        self._append_log,
                        f"  #{idx}  rz={rz:+4d}°  可达={cnt}/{len(test_pts)}  J4/J5最小余量={mj45:5.1f}°  全关节最小余量={mall:5.1f}°",
                    )
            except Exception as exc:
                self._post(self._append_log, f"[rz 扫描失败] {exc}")
            finally:
                if mc is not None:
                    try:
                        mc.close()
                    except Exception:
                        pass
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _on_toggle_release(self) -> None:
        if self.busy:
            return
        if not self.servos_released:
            if not messagebox.askyesno("松力提醒", "即将松开全部舵机力矩以便你手拖机械臂！\n请先用手扶稳机械臂再点“是”！"):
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
                    self._post(self.btn_release.configure, text="点击恢复锁力（拖到位后点我！）", bg=ACCENT_GREEN, fg="#06210f")
                    self._post(self._append_log, "[松力] 已松开舵机，现在可以手拖到新位置；拖稳后点绿色按钮恢复锁力。")
                except Exception as exc:
                    self._post(self._append_log, f"[松力失败] {exc}")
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
                        a = mc.get_angles()
                    finally:
                        mc.close()
                    self.servos_released = False
                    self._post(self.btn_release.configure, text="松力手拖（移到新位置后记得再点锁力）", bg=ACCENT_RED, fg="#ffffff")
                    self._post(self._update_arm_panel, c, a, None)
                    self._post(self._append_log, f"[锁力] 已恢复锁力，当前 coords={c}")
                except Exception as exc:
                    self._post(self._append_log, f"[锁力失败] {exc}")
                finally:
                    self._post(self._set_busy, False)

            threading.Thread(target=do_lock, daemon=True).start()

    def _on_read_arm_only(self) -> None:
        if self.busy:
            return
        self._set_busy(True)

        def worker():
            try:
                mc = self._open_arm()
                try:
                    c = mc.get_coords()
                    a = mc.get_angles()
                finally:
                    mc.close()
                self._post(self._update_arm_panel, c, a, None)
                self._post(self._append_log, f"[机械臂] coords={c} | angles={a}")
            except Exception as exc:
                self._post(self._append_log, f"[读取失败] {exc}")
            finally:
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()


def main() -> int:
    parser = argparse.ArgumentParser(description="25 点 LED 视觉调平与姿态分析桌面 GUI")
    parser.add_argument("--model0", default=None)
    parser.add_argument("--model1", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--cam0", type=int, default=None, help="手动覆盖 cam0 相机编号（如 Mac 反了可传 1）")
    parser.add_argument("--cam1", type=int, default=None, help="手动覆盖 cam1 相机编号（如 Mac 反了可传 0）")
    args = parser.parse_args()

    root = tk.Tk()
    LedTiltGUI(
        root,
        model0_path=args.model0,
        model1_path=args.model1,
        out_dir=args.out,
        cam0_override=args.cam0,
        cam1_override=args.cam1,
    )
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
