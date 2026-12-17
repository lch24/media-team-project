# -*- coding: utf-8 -*-
"""模块 4：端到端双目语义抓取桌面演示与控制 GUI（跨平台 macOS / Windows）。

启动方式（仓库根目录）：
    python -m integration.gui
    python -m integration.gui --mode live --mock-arm

核心功能：
  - 离线样图模式（6 组实拍图 + 极端光照/反光扰动现场演示开关）与现场双目相机模式一键切换
  - 后台异步加载 CLIP，不卡顿界面
  - 可视化展示双目画面、ROI、候选框与 CLIP 分数、目标十字、3D 坐标 Q、射线误差 gap 与分阶段耗时
  - “识别定位 -> 人工核对绿十字 -> 执行抓取”两步安全操作 + 一键急停回安全位 + 一键保存演示截图
"""

from __future__ import annotations

import argparse
import json
import queue
import subprocess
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

from .app import open_camera
from .benchmark import _apply_degradation
from .hdr import capture_hardware_hdr_frame, probe_exposure_support
from .ik_solver import DEFAULT_IK_SOLVER
from .led_tilt_probe import detect_camera_order_from_frames, fast_visual_level_arm
from .pipeline import REPO_ROOT, GraspPipeline, PipelineResult, load_integration_config
from .spatial_comp import DEFAULT_COMP_PATH, SpatialCompensationModel
from .visualizer import render_dashboard

# 配色方案（高对比度现代深蓝灰界面 + 白底深字输入/下拉框，macOS / Windows / 投影仪均清晰可读）
BG_MAIN = "#121622"
BG_CARD = "#1e2433"
BG_INPUT = "#ffffff"
FG_INPUT = "#0f172a"
FG_TEXT = "#f8fafc"
FG_MUTED = "#cbd5e1"
ACCENT_GREEN = "#22c55e"
ACCENT_BLUE = "#2563eb"
ACCENT_AMBER = "#f59e0b"
ACCENT_RED = "#ef4444"
BORDER_COLOR = "#334155"

REASON_CN = {
    "matched": "双目语义与几何校验全部通过，可安全执行抓取",
    "matched_recovered": "通过双目语义+几何联合重排成功救回目标（请核对橙色十字）",
    "unsafe_prompt": "触发安全词拦截（人/手/脸等），已硬性禁止机械臂动作",
    "invalid_prompt": "指令为空或包含否定词/非法格式，已拒绝执行",
    "unsupported_prompt": "中文词表未收录该物体，请改用英文短语（如 strawberry）",
    "no_candidates": "至少一路相机未检测到方块（空桌、遮挡或光照过暗）",
    "low_score": "最高相似度低于阈值，桌面上大概率没有目标物块",
    "ambiguous": "前两名候选得分过于接近（存在多个同类物块），请补充颜色描述",
    "color_conflict": "检测到颜色冲突（画面目标颜色与指令颜色不符），已拒抓",
    "stereo_mismatch": "两路相机选中的不是同一个物理方块（射线误差过大），已拦截",
    "out_of_workspace": "三角化 3D 坐标超出机械臂安全工作区（避开近区/越界），已拦截",
}

STRESS_MODES = [
    ("normal", "正常光照"),
    ("low_light", "模拟欠曝变暗 (×0.45)"),
    ("very_dark_noisy", "模拟极暗+高噪 (×0.35)"),
    ("bright_glare", "模拟过曝反光 (×1.35)"),
    ("high_contrast_shadow", "模拟强反差阴影"),
    ("blur", "模拟轻微失焦模糊"),
]

QUICK_QUERIES = [
    ("黄猫→binA", "把黄色的猫放到A桶"),
    ("红苹果→binB", "红苹果放进binB"),
    ("dog→binC", "put the dog into binC"),
    ("白猫(错色)", "白猫"),
    ("shoe(歧义)", "shoe"),
    ("human(安全拦截)", "a photo of a human"),
]


class _FlatButton(tk.Label):
    """跨平台（macOS / Windows）彩色扁平按钮，避免 macOS 原生 tk.Button 忽略背景色导致文字发白。"""

    def __init__(self, parent, text, command, bg, fg="#ffffff", font_size=11, bold=False, padx=12, pady=6):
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
class GraspDemoGUI:
    def __init__(
        self,
        root: tk.Tk,
        *,
        initial_mode: str = "offline",
        initial_mock_arm: bool = True,
        config_path: Optional[str] = None,
        cam0_override: Optional[int] = None,
        cam1_override: Optional[int] = None,
    ):
        self.root = root
        self.root.title("媒体认知课程项目 · 双目语义抓取集成演示系统")
        self.root.geometry("1440x860")
        self.root.minsize(1160, 720)
        self.root.configure(bg=BG_MAIN)

        self.cfg = load_integration_config(config_path)
        self.cam0_override = cam0_override
        self.cam1_override = cam1_override
        self.out_dir = REPO_ROOT / self.cfg.get("output_dir", "integration/outputs") / "gui"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_log_path = self.out_dir / "gui_runtime.log"

        # 状态变量
        self.mode_var = tk.StringVar(value=initial_mode)
        self.scene_var = tk.IntVar(value=1)
        self.stress_var = tk.StringVar(value="normal")
        self.hdr_mode_var = tk.StringVar(value=self.cfg.get("hdr", {}).get("mode", "adaptive"))
        self.mock_arm_var = tk.BooleanVar(value=initial_mock_arm)
        self.hover_only_var = tk.BooleanVar(value=False)
        self.visual_level_var = tk.BooleanVar(value=False)
        self.strict_geo_var = tk.BooleanVar(value=(initial_mode == "live"))
        self.bin_select_var = tk.StringVar(value="自动")
        self.query_var = tk.StringVar(value="把黄色的猫放到A桶")

        # 运行态对象
        self.pipeline: Optional[GraspPipeline] = None
        self.clip_ready = False
        self.busy = False
        self.last_result: Optional[PipelineResult] = None
        self.last_dashboard_bgr: Optional[np.ndarray] = None
        self.last_raw_pair: Optional[tuple[np.ndarray, np.ndarray]] = None
        self.desktop_photo_dir = Path.home() / "Desktop" / "双目拍照"
        self._photo_ref: Optional[ImageTk.PhotoImage] = None

        # 现场相机对象
        self.cam_lock = threading.Lock()
        self.cap0: Optional[cv2.VideoCapture] = None
        self.cap1: Optional[cv2.VideoCapture] = None
        self.hardware_hdr_fn = None
        self.live_connected = False
        self.live_preview_paused = False

        # 跨线程 UI 更新队列
        self.ui_queue: queue.Queue = queue.Queue()

        self._setup_styles()
        self._build_layout()
        self._init_pipeline_async()
        self._load_offline_preview()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(40, self._poll_queue)
        self.root.after(120, self._live_preview_tick)

    # ------------------------------------------------------------------ 样式与界面构建
    def _setup_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background=BG_MAIN)
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure("TLabel", background=BG_MAIN, foreground=FG_TEXT, font=("Helvetica", 11))
        style.configure("Card.TLabel", background=BG_CARD, foreground=FG_TEXT, font=("Helvetica", 11))
        style.configure("Muted.TLabel", background=BG_CARD, foreground=FG_MUTED, font=("Helvetica", 10))
        style.configure("Title.TLabel", background=BG_CARD, foreground="#ffffff", font=("Helvetica", 12, "bold"))

        # Checkbutton：确保深色卡片上文字始终亮白，勾选高亮明显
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

        # Combobox：白底深黑字（重点修复 macOS clam 主题 readonly 浅灰底+白字看不清的问题）
        style.configure(
            "TCombobox",
            fieldbackground="#ffffff",
            background="#e2e8f0",
            foreground="#0f172a",
            arrowcolor="#0f172a",
            bordercolor="#64748b",
            lightcolor="#ffffff",
            darkcolor="#cbd5e1",
            padding=(6, 3),
            font=("Helvetica", 11),
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", "#ffffff"), ("active", "#ffffff"), ("disabled", "#cbd5e1")],
            foreground=[("readonly", "#0f172a"), ("active", "#0f172a"), ("disabled", "#64748b")],
            selectbackground=[("readonly", "#ffffff")],
            selectforeground=[("readonly", "#0f172a")],
            background=[("active", "#cbd5e1"), ("readonly", "#e2e8f0")],
        )

        # 下拉弹出菜单同样强制白底黑字 + 蓝底白字高亮
        self.root.option_add("*TCombobox*Listbox.background", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.foreground", "#0f172a")
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#2563eb")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.font", ("Helvetica", 11))

    def _make_btn(self, parent, text, cmd, bg=BG_INPUT, fg="#ffffff", width=None, font_size=11, bold=False):
        btn = _FlatButton(parent, text=text, command=cmd, bg=bg, fg=fg, font_size=font_size, bold=bold)
        if width is not None:
            btn.configure(width=width)
        return btn

    def _build_layout(self) -> None:
        # 1. 顶部工具栏
        top = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        top.pack(fill=tk.X, padx=10, pady=(10, 6))

        row1 = tk.Frame(top, bg=BG_CARD)
        row1.pack(fill=tk.X, padx=10, pady=(8, 4))

        tk.Label(row1, text="双目语义抓取演示系统", bg=BG_CARD, fg="#ffffff",
                 font=("Helvetica", 14, "bold")).pack(side=tk.LEFT, padx=(0, 14))

        # 模式切换
        tk.Label(row1, text="模式:", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 11)).pack(side=tk.LEFT)
        mode_cb = ttk.Combobox(row1, textvariable=self.mode_var, values=["offline", "live"], width=8, state="readonly")
        mode_cb.pack(side=tk.LEFT, padx=(4, 10))
        mode_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_mode_changed())

        # 离线场景 & 光照模拟控件容器
        self.offline_bar = tk.Frame(row1, bg=BG_CARD)
        self.offline_bar.pack(side=tk.LEFT)
        tk.Label(self.offline_bar, text="样图:", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 11)).pack(side=tk.LEFT)
        scene_cb = ttk.Combobox(self.offline_bar, textvariable=self.scene_var, values=[1, 2, 3, 4, 5, 6],
                                width=3, state="readonly")
        scene_cb.pack(side=tk.LEFT, padx=(4, 10))
        scene_cb.bind("<<ComboboxSelected>>", lambda _e: self._load_offline_preview())

        tk.Label(self.offline_bar, text="光照模拟:", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 11)).pack(side=tk.LEFT)
        self.stress_display_var = tk.StringVar(value=STRESS_MODES[0][1])
        stress_cb = ttk.Combobox(
            self.offline_bar,
            textvariable=self.stress_display_var,
            values=[label for _, label in STRESS_MODES],
            width=18,
            state="readonly",
        )
        stress_cb.pack(side=tk.LEFT, padx=(4, 10))
        stress_cb.bind("<<ComboboxSelected>>", self._on_stress_changed)

        # 现场相机连接按钮（live 模式显示）
        self.live_bar = tk.Frame(row1, bg=BG_CARD)
        self.btn_connect = self._make_btn(self.live_bar, "连接双目相机", self._toggle_live_cameras, bg=ACCENT_BLUE, font_size=10, bold=True)
        self.btn_connect.pack(side=tk.LEFT, padx=(0, 6))
        self._make_btn(self.live_bar, "⇄ 交换左右眼", self._swap_live_cameras, bg=ACCENT_AMBER, fg="#1f1400", font_size=10, bold=True).pack(side=tk.LEFT, padx=(0, 6))
        self._make_btn(self.live_bar, "恢复实时画面", self._resume_live_preview, bg="#334155", font_size=10, bold=True).pack(side=tk.LEFT, padx=(0, 6))
        self.btn_aruco_test = self._make_btn(
            self.live_bar, "测试:吸左上角二维码", self._on_test_aruco_clicked,
            bg="#0d9488", fg="#ffffff", font_size=10, bold=True,
        )
        self.btn_aruco_test.pack(side=tk.LEFT, padx=(0, 8))

        # 右侧 CLIP 模型就绪状态灯（放在第一行最右，保证小屏也完整可见）
        self.clip_badge = tk.Label(row1, text="● CLIP 加载中...", bg="#3b2f14", fg="#fbbf24",
                                   font=("Helvetica", 10, "bold"), padx=10, pady=4)
        self.clip_badge.pack(side=tk.RIGHT)

        # 顶部第二行：HDR 与机械臂安全开关
        row2 = tk.Frame(top, bg=BG_CARD)
        row2.pack(fill=tk.X, padx=10, pady=(0, 8))

        tk.Label(row2, text="HDR 模式:", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 10)).pack(side=tk.LEFT)
        hdr_cb = ttk.Combobox(row2, textvariable=self.hdr_mode_var, values=["adaptive", "off", "always"],
                              width=9, state="readonly")
        hdr_cb.pack(side=tk.LEFT, padx=(4, 14))

        ttk.Checkbutton(row2, text="模拟机械臂(Mock)", variable=self.mock_arm_var,
                        command=self._on_arm_mode_changed).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(row2, text="仅悬停不下压", variable=self.hover_only_var).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(row2, text="抓前二次调平(慢)", variable=self.visual_level_var).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(row2, text="严格双目校验", variable=self.strict_geo_var).pack(side=tk.LEFT, padx=5)

        self._make_btn(row2, "停放避让(binD)", self._on_park_clicked, bg="#334155", font_size=10, bold=True).pack(side=tk.RIGHT, padx=(4, 0))
        self._make_btn(row2, "直线校准", self._on_open_teleop, bg="#475569", font_size=10, bold=True).pack(side=tk.RIGHT, padx=3)
        self._make_btn(row2, "全空间标定", self._on_open_spatial_calib, bg="#7c3aed", font_size=10, bold=True).pack(side=tk.RIGHT, padx=3)
        self._make_btn(row2, "一键免手拖标定(40s)", self._on_auto_dlt_calib, bg="#059669", font_size=10, bold=True).pack(side=tk.RIGHT, padx=3)

        # 2. 主体区：左侧画面 + 控制，右侧详情面板
        body = tk.Frame(self.root, bg=BG_MAIN)
        body.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        left_col = tk.Frame(body, bg=BG_MAIN)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        # 双目大画布
        canvas_card = tk.Frame(left_col, bg="#0d0f14", highlightbackground=BORDER_COLOR, highlightthickness=1)
        canvas_card.pack(fill=tk.BOTH, expand=True)
        self.image_label = tk.Label(canvas_card, bg="#0d0f14", text="正在加载双目预览...", fg=FG_MUTED,
                                    font=("Helvetica", 13))
        self.image_label.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # 底部指令输入与操作区
        ctrl_card = tk.Frame(left_col, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        ctrl_card.pack(fill=tk.X, pady=(8, 0))

        in_row = tk.Frame(ctrl_card, bg=BG_CARD)
        in_row.pack(fill=tk.X, padx=10, pady=(10, 6))

        tk.Label(in_row, text="抓取指令：", bg=BG_CARD, fg="#ffffff", font=("Helvetica", 12, "bold")).pack(side=tk.LEFT)
        self.query_entry = tk.Entry(
            in_row,
            textvariable=self.query_var,
            bg=BG_INPUT,
            fg=FG_INPUT,
            insertbackground=FG_INPUT,
            relief=tk.FLAT,
            highlightbackground="#64748b",
            highlightcolor=ACCENT_BLUE,
            highlightthickness=2,
            font=("Helvetica", 13),
        )
        self.query_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 8), ipady=5)
        self.query_entry.bind("<Return>", lambda _e: self._on_detect_clicked())

        tk.Label(in_row, text="投放箱：", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 11)).pack(side=tk.LEFT)
        bin_cb = ttk.Combobox(
            in_row,
            textvariable=self.bin_select_var,
            values=["自动", "binA", "binB", "binC", "binD"],
            width=6,
            state="readonly",
        )
        bin_cb.pack(side=tk.LEFT, padx=(2, 8))

        self.btn_detect = self._make_btn(in_row, "1. 识别定位", self._on_detect_clicked, bg=ACCENT_GREEN, fg="#081a0e", bold=True)
        self.btn_detect.pack(side=tk.LEFT, padx=3)

        self.btn_exec = self._make_btn(in_row, "2. 执行抓取", self._on_execute_clicked, bg=ACCENT_BLUE, bold=True)
        self.btn_exec.pack(side=tk.LEFT, padx=3)
        self.btn_exec.configure(state=tk.DISABLED)

        self.btn_retry = self._make_btn(in_row, "重拍重试", self._on_detect_clicked, bg=ACCENT_AMBER, fg="#1f1400", bold=True)
        self.btn_retry.pack(side=tk.LEFT, padx=3)

        self.btn_save = self._make_btn(in_row, "保存截图", self._on_save_clicked, bg="#3b4254")
        self.btn_save.pack(side=tk.LEFT, padx=3)

        self.btn_estop = self._make_btn(in_row, "安全急停", self._on_emergency_stop, bg=ACCENT_RED, bold=True)
        self.btn_estop.pack(side=tk.LEFT, padx=(6, 0))

        # 快捷提示词按钮行
        chip_row = tk.Frame(ctrl_card, bg=BG_CARD)
        chip_row.pack(fill=tk.X, padx=10, pady=(0, 10))
        tk.Label(chip_row, text="快捷测试：", bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 10)).pack(side=tk.LEFT, padx=(0, 4))
        for title, qtext in QUICK_QUERIES:
            b = self._make_btn(
                chip_row,
                title,
                lambda q=qtext: self._run_quick_query(q),
                bg="#2c3242",
                fg=FG_TEXT,
                font_size=10,
            )
            b.pack(side=tk.LEFT, padx=3)

        self.btn_photo = self._make_btn(
            chip_row,
            "拍照存桌面",
            self._on_take_photo_clicked,
            bg="#0284c7",
            fg="#ffffff",
            font_size=10,
            bold=True,
        )
        self.btn_photo.pack(side=tk.RIGHT, padx=(6, 0))

        # 3. 右侧信息与日志面板（加宽至 430px 并加严格换行，彻底杜绝 macOS 文字左右裁切）
        right_col = tk.Frame(body, bg=BG_MAIN, width=430)
        right_col.pack(side=tk.RIGHT, fill=tk.Y)
        right_col.pack_propagate(False)

        # 状态总览卡片
        st_card = tk.Frame(right_col, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        st_card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(st_card, text="系统状态与校验结论", bg=BG_CARD, fg="#ffffff",
                 font=("Helvetica", 12, "bold")).pack(anchor=tk.W, padx=10, pady=(8, 4))
        self.status_pill = tk.Label(st_card, text="待命（请点击“1. 识别定位”）", bg="#2c3242", fg="#ffffff",
                                    font=("Helvetica", 11, "bold"), padx=10, pady=6, anchor=tk.W)
        self.status_pill.pack(fill=tk.X, padx=10, pady=(0, 4))
        self.reason_label = tk.Label(st_card, text="支持中文或英文短语；离线模式下可直接切换光照模拟演示自适应 HDR。",
                                     bg=BG_CARD, fg=FG_MUTED, font=("Helvetica", 10),
                                     wraplength=400, justify=tk.LEFT, anchor=tk.W)
        self.reason_label.pack(fill=tk.X, padx=10, pady=(0, 8))

        # 3D 坐标与鲁棒性参数卡片
        geo_card = tk.Frame(right_col, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        geo_card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(geo_card, text="3D 双目定位 · 多分支规划与耗时", bg=BG_CARD, fg="#ffffff",
                 font=("Helvetica", 12, "bold")).pack(anchor=tk.W, padx=10, pady=(8, 4))
        self.metrics_text = tk.Label(
            geo_card,
            text="目标：-\n3D 坐标 Q：-\n法兰目标：-\n空间补偿：-\n运动规划(5-DOF+J6防扭管)：-\n射线误差 gap：-   夹角：-\n耗时：-",
            bg=BG_CARD,
            fg="#d4e4ff",
            font=("Menlo", 9),
            wraplength=405,
            justify=tk.LEFT,
            anchor=tk.W,
        )
        self.metrics_text.pack(fill=tk.X, padx=10, pady=(0, 8))

        # 候选得分排行卡片
        rank_card = tk.Frame(right_col, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        rank_card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(rank_card, text="双路 CLIP 候选得分排行", bg=BG_CARD, fg="#ffffff",
                 font=("Helvetica", 12, "bold")).pack(anchor=tk.W, padx=10, pady=(8, 4))
        self.ranking_box = tk.Text(
            rank_card,
            height=4,
            bg="#181b23",
            fg="#dbeafe",
            relief=tk.FLAT,
            font=("Menlo", 9),
            wrap=tk.WORD,
            state=tk.DISABLED,
        )
        self.ranking_box.pack(fill=tk.X, padx=10, pady=(0, 8))

        # 运行日志卡片
        log_card = tk.Frame(right_col, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        log_card.pack(fill=tk.BOTH, expand=True)
        tk.Label(log_card, text="运行事件日志", bg=BG_CARD, fg="#ffffff",
                 font=("Helvetica", 12, "bold")).pack(anchor=tk.W, padx=10, pady=(8, 4))
        self.log_box = tk.Text(
            log_card,
            bg="#12141a",
            fg="#cbd5e1",
            relief=tk.FLAT,
            font=("Menlo", 9),
            wrap=tk.WORD,
            state=tk.DISABLED,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 8))

        self._sync_mode_bars()

    # ------------------------------------------------------------------ 队列与日志工具
    def _post(self, fn, *args, **kwargs) -> None:
        self.ui_queue.put((fn, args, kwargs))

    def _poll_queue(self) -> None:
        try:
            while True:
                fn, args, kwargs = self.ui_queue.get_nowait()
                try:
                    fn(*args, **kwargs)
                except Exception as exc:
                    try:
                        self._append_log(f"[界面更新异常] {exc}")
                    except Exception:
                        pass
        except queue.Empty:
            pass
        finally:
            self.root.after(40, self._poll_queue)

    def _append_log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}\n"
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, line)
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)
        try:
            with self.runtime_log_path.open("a", encoding="utf-8") as f:
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
        except Exception:
            pass

    def _set_busy(self, is_busy: bool, hint: str = "") -> None:
        self.busy = is_busy
        st = tk.DISABLED if is_busy else tk.NORMAL
        self.btn_detect.configure(state=st)
        self.btn_retry.configure(state=st)
        if hasattr(self, "btn_aruco_test"):
            self.btn_aruco_test.configure(state=st)
        if is_busy:
            self.btn_exec.configure(state=tk.DISABLED)
            if hint:
                self.status_pill.configure(text=hint, bg="#3b2f14", fg="#fbbf24")
        else:
            can_exec = bool(self.last_result and self.last_result.stereo.ok and self.last_result.stereo.point_xyz_mm)
            self.btn_exec.configure(state=tk.NORMAL if can_exec else tk.DISABLED)

    def _display_bgr(self, img_bgr: np.ndarray) -> None:
        self.last_dashboard_bgr = img_bgr
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        # 按当前画布区域等比缩放，避免超出窗口
        max_w = max(640, self.image_label.winfo_width() - 8)
        max_h = max(360, self.image_label.winfo_height() - 8)
        if max_w < 100 or max_h < 100:
            max_w, max_h = 1020, 560
        pil_img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

        photo = ImageTk.PhotoImage(pil_img)
        self._photo_ref = photo
        self.image_label.configure(image=photo, text="")

    # ------------------------------------------------------------------ 初始化与模式切换
    def _init_pipeline_async(self) -> None:
        def worker():
            try:
                pipe = GraspPipeline(
                    self.cfg,
                    runtime_mode=self.mode_var.get(),
                    mock_arm=self.mock_arm_var.get(),
                    log_path=self.out_dir / "gui_events.jsonl",
                )
                self.pipeline = pipe
                self._post(self._append_log, "正在预热 CLIP 模型（约 5 秒）...")
                t_s = pipe.warmup()
                self.clip_ready = True
                self._post(self._on_clip_ready, t_s)
            except Exception as exc:
                self._post(self._on_clip_failed, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_clip_ready(self, seconds: float) -> None:
        self.clip_badge.configure(text=f"● CLIP 就绪 ({seconds:.1f}s)", bg="#123524", fg=ACCENT_GREEN)
        self._append_log(f"CLIP 模型预热完成，用时 {seconds:.2f}s。可以开始识别！")

    def _on_clip_failed(self, err: str) -> None:
        self.clip_badge.configure(text="● CLIP 加载失败", bg="#451218", fg=ACCENT_RED)
        self._append_log(f"[错误] CLIP 加载失败：{err}")

    def _sync_mode_bars(self) -> None:
        if self.mode_var.get() == "offline":
            self.live_bar.pack_forget()
            self.offline_bar.pack(side=tk.LEFT)
        else:
            self.offline_bar.pack_forget()
            self.live_bar.pack(side=tk.LEFT)

    def _on_mode_changed(self) -> None:
        self._sync_mode_bars()
        mode = self.mode_var.get()
        if self.pipeline is not None:
            self.pipeline.set_runtime_mode(mode)
        if mode == "offline":
            self.strict_geo_var.set(False)
            self._disconnect_cameras()
            self._load_offline_preview()
            self._append_log("已切换为离线样图模式（vision/blocks.json + 1080p 样图）。")
        else:
            self.strict_geo_var.set(True)
            self._append_log("已切换为现场双目模式（main/profiles.json 640×480 + 严格双目校验），请点击“连接双目相机”。")

    def _on_stress_changed(self, _event=None) -> None:
        disp = self.stress_display_var.get()
        for key, label in STRESS_MODES:
            if label == disp:
                self.stress_var.set(key)
                break
        self._load_offline_preview()

    def _on_arm_mode_changed(self) -> None:
        if self.pipeline is None:
            return
        from .arm_wrapper import MockArmController, RealArmController

        ori = self.pipeline.model0.orientation or [-179.12, 1.1, 66.8]
        if self.mock_arm_var.get():
            self.pipeline.arm = MockArmController(
                self.cfg.get("arm", {}), ori,
                tool_path=self.pipeline.tool_path, bins_path=self.pipeline.bins_path,
            )
            self.pipeline.mock_arm = True
            self._append_log("机械臂已切换为【模拟模式 (Mock)】（不连串口，安全演示）。")
        else:
            self.pipeline.arm = RealArmController(
                self.cfg.get("arm", {}), ori,
                tool_path=self.pipeline.tool_path, bins_path=self.pipeline.bins_path,
            )
            self.pipeline.mock_arm = False
            self._append_log("机械臂已切换为【真机模式】（已加载 tool_xy.json 与 bins.json）！请先确认安全。")

    def _get_offline_pair(self) -> tuple[np.ndarray, np.ndarray, Optional[list[np.ndarray]], Optional[list[np.ndarray]]]:
        s = int(self.scene_var.get())
        f0 = cv2.imread(str(REPO_ROOT / "pictures" / f"pic{s}_A.jpg"))
        f1 = cv2.imread(str(REPO_ROOT / "pictures" / f"pic{s}_B.jpg"))
        if f0 is None or f1 is None:
            raise FileNotFoundError(f"找不到 pictures/pic{s}_A.jpg 或 pic{s}_B.jpg")
        kind = self.stress_var.get()
        if kind == "normal":
            return f0, f1, None, None
        if kind == "very_dark_noisy":
            b0 = [_apply_degradation(f0, kind, seed=10 + i) for i in range(3)]
            b1 = [_apply_degradation(f1, kind, seed=20 + i) for i in range(3)]
            return b0[0], b1[0], b0, b1
        return _apply_degradation(f0, kind), _apply_degradation(f1, kind), None, None

    def _load_offline_preview(self) -> None:
        if self.mode_var.get() != "offline":
            return
        try:
            f0, f1, _, _ = self._get_offline_pair()
            self.last_raw_pair = (f0.copy(), f1.copy())
            h0, w0 = f0.shape[:2]
            tw, th = 640, max(1, int(round(h0 * 640 / max(1, w0))))
            l_img = cv2.resize(f0, (tw, th), interpolation=cv2.INTER_AREA)
            r_img = cv2.resize(f1, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.putText(l_img, f"CAM0 (A) Scene {self.scene_var.get()} Preview", (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 2, cv2.LINE_AA)
            cv2.putText(r_img, f"CAM1 (B) Scene {self.scene_var.get()} Preview", (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 2, cv2.LINE_AA)
            self._display_bgr(cv2.hconcat([l_img, r_img]))
        except Exception as exc:
            self._append_log(f"[预览失败] {exc}")

    # ------------------------------------------------------------------ 现场相机管理
    def _toggle_live_cameras(self) -> None:
        if self.live_connected:
            self._disconnect_cameras()
            return
        if self.pipeline is None:
            messagebox.showinfo("提示", "系统正在初始化，请稍候 2 秒再连接相机。")
            return
        self.btn_connect.configure(state=tk.DISABLED, text="连接中...")
        self._append_log("正在打开双目相机并探测手动调光能力...")

        def worker():
            cam_cfg = self.cfg.get("camera", {})
            from control.camera_select import resolve_camera_indices

            c0_sel = self.cam0_override if self.cam0_override is not None else cam_cfg.get("cam0_index")
            c1_sel = self.cam1_override if self.cam1_override is not None else cam_cfg.get("cam1_index")
            c0_idx, c1_idx = resolve_camera_indices(
                c0_sel,
                c1_sel,
                fallback=(
                    int(self.pipeline.model0.camera_index or 0),
                    int(self.pipeline.model1.camera_index or 1),
                ),
                log=lambda m: self._post(self._append_log, m),
            )
            w = int(cam_cfg.get("width", self.pipeline.model0.image_width))
            h = int(cam_cfg.get("height", self.pipeline.model0.image_height))
            backend = str(cam_cfg.get("backend", "auto"))

            cap0 = open_camera(int(c0_idx), w, h, backend, warmup=10)
            cap1 = open_camera(int(c1_idx), w, h, backend, warmup=10) if cap0 is not None else None
            if cap0 is None or cap1 is None:
                if cap0 is not None:
                    cap0.release()
                self._post(self._on_cam_connect_done, False, f"打不开相机 cam0={c0_idx}, cam1={c1_idx}", None, None, None)
                return

            # 自动核对左右相机顺序（防止 macOS / Windows USB 编号颠倒导致 3D 坐标爆炸）
            swap_note = ""
            try:
                f0 = f1 = None
                for _ in range(5):
                    ok0, t0 = cap0.read()
                    ok1, t1 = cap1.read()
                    if ok0 and ok1 and t0 is not None and t1 is not None:
                        f0, f1 = t0, t1
                if f0 is not None and f1 is not None:
                    # 优先用免手拖 3D DLT 自身校验左右眼顺序（彻底解耦 1 号机旧 dual_cam0/1.json，换任意设备都不会乱翻！）
                    from .auto_stereo import AutoStereoDLT, detect_camera_order_with_dlt

                    auto_dlt_chk = AutoStereoDLT.load_default()
                    det = (
                        detect_camera_order_with_dlt(f0, f1, auto_dlt_chk)
                        if auto_dlt_chk is not None
                        else detect_camera_order_from_frames(f0, f1, self.pipeline.model0, self.pipeline.model1, color="green")
                    )
                    if det.get("ok") and det.get("swapped"):
                        cap0, cap1 = cap1, cap0
                        c0_idx, c1_idx = c1_idx, c0_idx
                        swap_note = f" | 已自动修正左右眼顺序为 cam0={c0_idx}, cam1={c1_idx}（{det.get('reason')}）"
                    elif det.get("ok"):
                        swap_note = f" | 左右眼顺序已校验正确 (cam0={c0_idx}, cam1={c1_idx})"
            except Exception:
                pass

            hdr_cfg = self.cfg.get("hdr", {})
            hw_fn = None
            probe_msg = "使用软件多帧降噪 + Mertens 虚拟 HDR 兜底"
            if hdr_cfg.get("auto_probe_hardware", True):
                evs = hdr_cfg.get("hardware_exposures", [-7.0, -5.0, -3.0])
                p0 = probe_exposure_support(cap0, exposure_values=evs)
                p1 = probe_exposure_support(cap1, exposure_values=evs)
                if p0["supported"] and p1["supported"]:
                    probe_msg = f"相机支持硬件手动调光（幅度 {p0['luma_span']}/{p1['luma_span']}），已启用真·多曝光 HDR"
                    settle = int(hdr_cfg.get("hardware_settle_frames", 6))

                    def _grab_hw():
                        with self.cam_lock:
                            hf0 = capture_hardware_hdr_frame(cap0, exposure_values=evs, settle_frames=settle)
                            hf1 = capture_hardware_hdr_frame(cap1, exposure_values=evs, settle_frames=settle)
                        return hf0, hf1, "hardware_mertens"

                    hw_fn = _grab_hw
                else:
                    probe_msg = f"相机锁定自动曝光（幅度 {p0['luma_span']}/{p1['luma_span']}），自动启用软件多帧 HDR"

            self._post(self._on_cam_connect_done, True, probe_msg + swap_note, cap0, cap1, hw_fn)

        threading.Thread(target=worker, daemon=True).start()

    def _on_cam_connect_done(self, ok: bool, msg: str, cap0, cap1, hw_fn) -> None:
        self.btn_connect.configure(state=tk.NORMAL)
        if not ok:
            self.btn_connect.configure(text="连接双目相机", bg=ACCENT_BLUE)
            self._append_log(f"[相机错误] {msg}")
            messagebox.showerror("相机连接失败", msg)
            return
        with self.cam_lock:
            self.cap0, self.cap1 = cap0, cap1
            self.hardware_hdr_fn = hw_fn
            self.live_connected = True
            self.live_preview_paused = False
        self.btn_connect.configure(text="断开相机", bg="#475569")
        self._append_log(f"双目相机已连接！{msg}")

    def _disconnect_cameras(self) -> None:
        with self.cam_lock:
            self.live_connected = False
            if self.cap0 is not None:
                self.cap0.release()
                self.cap0 = None
            if self.cap1 is not None:
                self.cap1.release()
                self.cap1 = None
            self.hardware_hdr_fn = None
        self.btn_connect.configure(text="连接双目相机", bg=ACCENT_BLUE)

    def _swap_live_cameras(self) -> None:
        if not self.live_connected:
            self._append_log("[提示] 请先连接双目相机后再交换左右眼。")
            return
        with self.cam_lock:
            self.cap0, self.cap1 = self.cap1, self.cap0
        self._append_log("[已手动交换] CAM0 与 CAM1 画面已对调。")

    def _make_visual_level_cb(self):
        """构造嵌入抓取悬停阶段的快速 25 点 LED 视觉闭环调平回调（仅在 live+连相机+勾选开关时启用）。"""
        if not bool(self.visual_level_var.get()):
            return None
        if self.mode_var.get() != "live" or not self.live_connected or self.pipeline is None:
            return None
        if self.pipeline.mock_arm:
            return None

        model0 = self.pipeline.model0
        model1 = self.pipeline.model1
        led_out = REPO_ROOT / "integration" / "outputs" / "led_tilt"

        def _grab_pair():
            with self.cam_lock:
                if self.cap0 is None or self.cap1 is None:
                    return None
                ok0, f0 = self.cap0.read()
                ok1, f1 = self.cap1.read()
                if ok0 and ok1 and f0 is not None and f1 is not None:
                    return f0, f1
                return None

        def _set_cams_res(width: int, height: int, mjpg: bool = False) -> None:
            with self.cam_lock:
                for cap in (self.cap0, self.cap1):
                    if cap is None:
                        continue
                    if mjpg:
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
                for _ in range(5):
                    if self.cap0 is not None:
                        self.cap0.read()
                    if self.cap1 is not None:
                        self.cap1.read()

        def _cb(mc, base_xyz, base_ori, emit_fn):
            orig_w = int(self.cfg.get("camera", {}).get("width", model0.image_width))
            orig_h = int(self.cfg.get("camera", {}).get("height", model0.image_height))
            switched_hd = False
            try:
                if orig_w < 1280:
                    emit_fn("[视觉调平] 临时切换 1280x720 16:9 宽视野（消除边缘裁切）...")
                    _set_cams_res(1280, 720, mjpg=True)
                    switched_hd = True
                res = fast_visual_level_arm(
                    mc,
                    _grab_pair,
                    model0,
                    model1,
                    base_xyz,
                    base_ori,
                    color="green",
                    led_rgb=(0, 140, 0),
                    target_deg=1.0,
                    n_frames=8,
                    flush_frames=12,
                    max_iters=5,
                    damping=0.7,
                    max_step_deg=5.0,
                    max_total_shift_deg=6.0,
                    out_dir=led_out,
                    allow_edge_rescue=False,
                    log_cb=emit_fn,
                )
            finally:
                if switched_hd:
                    _set_cams_res(orig_w, orig_h, mjpg=False)
            vis_p = res.get("vis_path")
            if vis_p:
                img = cv2.imread(str(vis_p))
                if img is not None:
                    self._post(self._display_bgr, img)
            return res

        return _cb

    def _resume_live_preview(self) -> None:
        self.live_preview_paused = False
        self._append_log("已恢复双目实时画面预览。")

    def _live_preview_tick(self) -> None:
        if self.mode_var.get() == "live" and self.live_connected and not self.busy and not self.live_preview_paused:
            try:
                f0 = f1 = None
                with self.cam_lock:
                    if self.cap0 is not None and self.cap1 is not None:
                        ok0, t0 = self.cap0.read()
                        ok1, t1 = self.cap1.read()
                        if ok0 and ok1 and t0 is not None and t1 is not None:
                            f0, f1 = t0, t1
                if f0 is not None and f1 is not None:
                    self.last_raw_pair = (f0.copy(), f1.copy())
                    tw, th = 640, max(1, int(round(f0.shape[0] * 640 / max(1, f0.shape[1]))))
                    l_img = cv2.resize(f0, (tw, th))
                    r_img = cv2.resize(f1, (tw, th))
                    cv2.putText(l_img, "CAM0 LIVE", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 220, 40), 2, cv2.LINE_AA)
                    cv2.putText(r_img, "CAM1 LIVE", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 220, 40), 2, cv2.LINE_AA)
                    self._display_bgr(cv2.hconcat([l_img, r_img]))
            except Exception as exc:
                self._append_log(f"[预览异常] {exc}")
        self.root.after(80, self._live_preview_tick)

    # ------------------------------------------------------------------ 识别与执行动作
    def _run_quick_query(self, query_text: str) -> None:
        self.query_var.set(query_text)
        self._on_detect_clicked()

    def _on_detect_clicked(self) -> None:
        if self.busy:
            return
        if not self.clip_ready or self.pipeline is None:
            messagebox.showinfo("请稍候", "CLIP 模型还在加载中，请等右上角状态灯变绿后再点击。")
            return
        query = self.query_var.get().strip()
        mode = self.mode_var.get()
        if mode == "live" and not self.live_connected:
            messagebox.showwarning("未连接相机", "请先点击顶部“连接双目相机”，或切换回 offline 离线样图模式。")
            return

        self._set_busy(True, f"正在识别定位：{query or '(空指令)'} ...")
        self._append_log(f"开始识别：instruction={query!r}, mode={mode}, hdr={self.hdr_mode_var.get()}")

        hdr_mode = self.hdr_mode_var.get()
        enforce_geo = bool(self.strict_geo_var.get())
        sel_bin = self.bin_select_var.get()
        bin_override = None if sel_bin == "自动" else sel_bin

        def worker():
            try:
                if mode == "offline":
                    f0, f1, b0, b1 = self._get_offline_pair()
                    res = self.pipeline.run_once(
                        f0,
                        f1,
                        query,
                        bin_override=bin_override,
                        execute_arm=False,
                        enforce_geometry=enforce_geo,
                        hdr_mode=hdr_mode,
                        burst0=b0,
                        burst1=b1,
                    )
                    disp0 = res.used_frame_0 if res.used_frame_0 is not None else f0
                    disp1 = res.used_frame_1 if res.used_frame_1 is not None else f1
                else:
                    self.live_preview_paused = True

                    def grab_pair():
                        with self.cam_lock:
                            for _ in range(5):
                                ok0, rf0 = self.cap0.read()
                                ok1, rf1 = self.cap1.read()
                                if ok0 and ok1 and rf0 is not None and rf1 is not None:
                                    return rf0, rf1
                                time.sleep(0.03)
                        raise RuntimeError("读取双目相机失败")

                    res, disp0, disp1 = self.pipeline.run_with_retry(
                        grab_pair,
                        query,
                        bin_override=bin_override,
                        execute_arm=False,
                        enforce_geometry=enforce_geo,
                        hdr_mode=hdr_mode,
                        hardware_hdr_fn=self.hardware_hdr_fn,
                    )

                self.last_raw_pair = (disp0.copy(), disp1.copy())
                dash = render_dashboard(disp0, disp1, res, self.pipeline.profiles, self.pipeline.views)
                self._post(self._on_detect_done, res, dash, None)
            except Exception as exc:
                self._post(self._on_detect_done, None, None, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_detect_done(self, res: Optional[PipelineResult], dash: Optional[np.ndarray], err: Optional[str]) -> None:
        if err is not None or res is None:
            self._set_busy(False)
            self.status_pill.configure(text="识别异常", bg="#451218", fg=ACCENT_RED)
            self.reason_label.configure(text=str(err))
            self._append_log(f"[识别错误] {err}")
            return

        self.last_result = res
        if dash is not None:
            self._display_bgr(dash)
        self._update_inspector(res)
        self._set_busy(False)
        self._append_log(
            f"识别完成：status={res.status}, hdr={res.hdr_mode}, total={res.timings.total_ms:.0f}ms"
        )

    def _on_execute_clicked(self) -> None:
        if self.busy or self.pipeline is None or self.last_result is None:
            return
        st = self.last_result.stereo
        if not st.ok or st.point_xyz_mm is None:
            messagebox.showwarning("无法执行", f"当前目标未通过校验（{st.reason}），拒绝驱动机械臂。")
            return

        hover_only = bool(self.hover_only_var.get())
        action_name = "仅悬停" if hover_only else f"完整抓取并投入 {self.last_result.target_bin}"
        mode_tag = "模拟机械臂" if self.pipeline.mock_arm else "真机机械臂"
        flange_txt = (
            f"({self.last_result.target_flange_xy[0]:.1f}, {self.last_result.target_flange_xy[1]:.1f}) mm"
            if self.last_result.target_flange_xy else "-"
        )
        if not self.pipeline.mock_arm:
            if not messagebox.askyesno(
                "真机动作确认",
                f"即将在【真机】上执行：{action_name}\n"
                f"三角化坐标 Q = ({st.point_xyz_mm[0]:.1f}, {st.point_xyz_mm[1]:.1f}, {st.point_xyz_mm[2]:.1f}) mm\n"
                f"扣减吸盘偏心后法兰目标 = {flange_txt}\n"
                f"目标箱子 = {self.last_result.target_bin}   |   射线误差 gap = {st.ray_gap_mm:.2f} mm\n\n"
                "请确认两路绿色十字对准同一目标且桌面周围安全！是否继续？",
            ):
                return

        self._set_busy(True, f"正在执行 ({mode_tag} · {action_name}) ...")
        self._append_log(f"启动机械臂：{mode_tag} {action_name} -> Q={[round(v, 1) for v in st.point_xyz_mm]}, flange={flange_txt}")

        point = st.point_xyz_mm
        target_bin = self.last_result.target_bin
        anchor_a1 = self.last_result.aruco1_q_mm
        anchor_amap = getattr(self.last_result, "aruco_anchor_map", None)
        level_cb = self._make_visual_level_cb()
        if level_cb is not None:
            self.live_preview_paused = True

        def worker():
            try:
                arm_res = self.pipeline.arm.pick_and_place(
                    point,
                    bin_name=target_bin,
                    hover_only=hover_only,
                    visual_level_cb=level_cb,
                    anchor_aruco1_q=anchor_a1,
                    anchor_aruco_map=anchor_amap,
                    log_cb=lambda line: self._post(self._append_log, line),
                )
                self._post(self._on_exec_done, arm_res, None)
            except Exception as exc:
                self._post(self._on_exec_done, None, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_exec_done(self, arm_res, err: Optional[str]) -> None:
        self.live_preview_paused = False
        if err is not None or arm_res is None:
            self._set_busy(False)
            self.status_pill.configure(text="机械臂执行异常", bg="#451218", fg=ACCENT_RED)
            self._append_log(f"[机械臂异常] {err}")
            return

        if self.last_result is not None:
            self.last_result.arm = arm_res
            self.last_result.timings.arm_ms = arm_res.elapsed_s * 1000.0
            self.last_result.timings.total_ms += self.last_result.timings.arm_ms
            self.last_result.status = "executed:ok" if arm_res.success else f"arm_failed:{arm_res.stage}"
            self._update_inspector(self.last_result)
            try:
                if self.pipeline is not None:
                    self.pipeline._log(self.last_result)
            except Exception:
                pass

        self._set_busy(False)
        if arm_res.success:
            self.status_pill.configure(text="执行成功！已回到安全位", bg="#123524", fg=ACCENT_GREEN)
            self._append_log(f"[完成] {arm_res.message} | 轨迹: {' -> '.join(arm_res.trajectory)}")
        else:
            self.status_pill.configure(text=f"执行失败 ({arm_res.stage})", bg="#451218", fg=ACCENT_RED)
            self._append_log(f"[失败] code={arm_res.error_code}, msg={arm_res.message}")

    def _on_test_aruco_clicked(self) -> None:
        """诊断测试：实时检测左上角 ArUco #1，先关泵慢下压直到贴住表面后再开泵，记录完整 Z 轴日志。"""
        if self.busy or self.pipeline is None:
            return
        if self.mode_var.get() != "live" or not self.live_connected:
            messagebox.showwarning("未连接现场相机", "请先切换到 live 模式并点击“连接双目相机”。")
            return

        # 抓拍一帧双目图像并检测 ArUco #1
        f0 = f1 = None
        with self.cam_lock:
            if self.cap0 is not None and self.cap1 is not None:
                for _ in range(5):
                    ok0, rf0 = self.cap0.read()
                    ok1, rf1 = self.cap1.read()
                    if ok0 and ok1 and rf0 is not None and rf1 is not None:
                        f0, f1 = rf0, rf1
                        break
                    time.sleep(0.03)
        if f0 is None or f1 is None:
            messagebox.showerror("读取失败", "未能从双目相机读取画面。")
            return

        try:
            from calibration import detect_aruco_markers
            from stereo import triangulate

            a0 = {m["id"]: m for m in detect_aruco_markers(f0)}
            a1 = {m["id"]: m for m in detect_aruco_markers(f1)}
            if 1 not in a0 or 1 not in a1:
                messagebox.showwarning(
                    "未检测到左上角二维码",
                    f"需要两路相机同时看到 ArUco #1！\n当前检测到：CAM0={sorted(a0.keys())}，CAM1={sorted(a1.keys())}\n"
                    "请确认左上角二维码没有被机械臂或物块遮挡。",
                )
                return

            p0 = a0[1]["center"]
            p1 = a1[1]["center"]
            from .auto_stereo import AutoStereoDLT

            auto_dlt = AutoStereoDLT.load_default()
            if auto_dlt is not None:
                fh0, fw0 = f0.shape[:2]
                q, gap, ang = auto_dlt.triangulate(p0, p1, frame_size=(fw0, fh0))
            else:
                q, gap, ang = triangulate(self.pipeline.model0, p0, self.pipeline.model1, p1)
            q_list = [float(v) for v in q]
        except Exception as exc:
            self._append_log(f"[ArUco检测失败] {exc}")
            messagebox.showerror("ArUco检测失败", str(exc))
            return

        # 在画面上标注出 ArUco #1 中心供人工核对
        self.live_preview_paused = True
        v0, v1 = f0.copy(), f1.copy()
        for img, pt, tag in ((v0, p0, "CAM0 ArUco#1"), (v1, p1, "CAM1 ArUco#1")):
            cx, cy = int(round(pt[0])), int(round(pt[1]))
            cv2.drawMarker(img, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 28, 2)
            cv2.putText(img, f"{tag} ({cx},{cy})", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
        self._display_bgr(cv2.hconcat([v0, v1]))

        if auto_dlt is not None:
            fx_a1, fy_a1 = auto_dlt.predict_flange_xy(q_list, current_ori=auto_dlt.table_level_ori, anchor_aruco1_q=q_list)
        else:
            comp_now = SpatialCompensationModel.load_default(DEFAULT_COMP_PATH, self.pipeline.tool_path)
            fx_a1, fy_a1 = comp_now.predict_flange_xy(
                q_list,
                current_ori=comp_now.ref_ori if comp_now.tip_space else None,
                anchor_aruco1_q=q_list,
            )
        flange_xy = [fx_a1, fy_a1]
        mode_tag = "模拟机械臂(Mock)" if self.pipeline.mock_arm else "真机机械臂"
        self._append_log(
            f"[ArUco#1定位] p0=({p0[0]:.1f},{p0[1]:.1f}) p1=({p1[0]:.1f},{p1[1]:.1f}) "
            f"-> Q=({q_list[0]:.1f},{q_list[1]:.1f},{q_list[2]:.1f}), gap={gap:.2f}mm, "
            f"防漂移后法兰目标=({flange_xy[0]:.1f},{flange_xy[1]:.1f})"
        )

        if not self.pipeline.mock_arm:
            if not messagebox.askyesno(
                "确认执行：左上角二维码(ArUco#1) Z轴贴合测试",
                f"即将在【{mode_tag}】上测试吸左上角二维码（ArUco #1）：\n"
                f"  三角化 Q = ({q_list[0]:.1f}, {q_list[1]:.1f}, {q_list[2]:.1f}) mm（gap={gap:.2f} mm）\n"
                f"  目标法兰 XY = ({flange_xy[0]:.1f}, {flange_xy[1]:.1f}) mm（参考实测约 213.8, 61.8）\n\n"
                "测试流程：\n"
                "  1. 先【关泵】移动到二维码上方 z=135mm 并对齐 XY；\n"
                "  2. 保持【关泵】按 1.5mm/步 缓慢下压（下限 74mm），记录每步 Z 轴实际值；\n"
                "  3. 真正贴住表面后才【开泵吸 2 秒】（方便你肉眼观察吸嘴有没有歪），随后关泵抬起回 binD。\n\n"
                "请确认二维码上没有杂物、且已关闭「直线校准工具」窗口。是否开始？",
            ):
                self.live_preview_paused = False
                return

        self._set_busy(True, "正在执行 ArUco#1 Z轴贴合诊断测试...")
        level_cb = self._make_visual_level_cb()

        def worker():
            try:
                arm_res, diag = self.pipeline.arm.probe_and_suck_point(
                    q_list,
                    label="ArUco#1",
                    start_z=135.0,
                    floor_z=74.0,
                    step_mm=1.5,
                    speed=10,
                    settle_s=0.35,
                    suck_hold_s=2.0,
                    visual_level_cb=level_cb,
                    anchor_aruco1_q=q_list,
                    log_cb=lambda line: self._post(self._append_log, line),
                )
                diag["aruco_px"] = {"cam0": [round(float(p0[0]), 2), round(float(p0[1]), 2)],
                                    "cam1": [round(float(p1[0]), 2), round(float(p1[1]), 2)]}
                diag["ray_gap_mm"] = round(float(gap), 3)
                diag["ray_angle_deg"] = round(float(ang), 2)
                diag_path = self.out_dir / "aruco_z_test.json"
                diag_path.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
                self._post(self._on_aruco_test_done, arm_res, diag_path, None)
            except Exception as exc:
                self._post(self._on_aruco_test_done, None, None, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_aruco_test_done(self, arm_res, diag_path, err: Optional[str]) -> None:
        self.live_preview_paused = False
        self._set_busy(False)
        if err is not None or arm_res is None:
            self.status_pill.configure(text="ArUco测试异常", bg="#451218", fg=ACCENT_RED)
            self._append_log(f"[ArUco测试异常] {err}")
            return
        if arm_res.success:
            self.status_pill.configure(text="ArUco Z轴诊断完成", bg="#123524", fg=ACCENT_GREEN)
            self._append_log(f"[ArUco测试完成] {arm_res.message}")
        else:
            self.status_pill.configure(text=f"ArUco测试未贴合 ({arm_res.stage})", bg="#451218", fg=ACCENT_RED)
            self._append_log(f"[ArUco测试结果] code={arm_res.error_code}, {arm_res.message}")
        if diag_path is not None:
            self._append_log(f"[诊断日志已保存] {diag_path}")

    def _on_park_clicked(self) -> None:
        if self.busy or self.pipeline is None:
            return
        self._set_busy(True, "正在移到 binD 上方安全停放位...")
        self._append_log("执行停放避让（binD 上方，不挡相机）...")

        def worker():
            try:
                r = self.pipeline.arm.move_to_away()
                self._post(self._append_log, f"[停放] {r.message}")
                self._post(self._set_busy, False)
                if r.success:
                    self._post(self.status_pill.configure, text="已停放到 binD 上方（不挡相机）", bg="#123524", fg=ACCENT_GREEN)
                else:
                    self._post(self.status_pill.configure, text="停放失败（请看日志/关闭其他串口窗口）", bg="#451218", fg=ACCENT_RED)
            except Exception as exc:
                self._post(self._append_log, f"[停放异常] {exc}")
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _on_open_teleop(self) -> None:
        self._append_log("正在启动独立窗口【笛卡尔直线遥操 & 4箱子校准工具】...")
        try:
            subprocess.Popen([sys.executable, "-m", "integration.teleop_xyz"], cwd=str(REPO_ROOT))
        except Exception as exc:
            self._append_log(f"[启动校准工具失败] {exc}")

    def _on_open_spatial_calib(self) -> None:
        if self.live_connected:
            self._disconnect_cameras()
            self._append_log("已临时释放相机供【全空间4点补偿标定工具】使用；标定完点回“连接双目相机”即可自动生效。")
        cmd = [sys.executable, "-m", "integration.spatial_comp"]
        if self.cam0_override is not None:
            cmd.extend(["--cam0", str(self.cam0_override)])
        if self.cam1_override is not None:
            cmd.extend(["--cam1", str(self.cam1_override)])
        self._append_log("正在启动独立窗口【全空间落点补偿标定工具（4点仿射 + 3D倾角 + LED闭环XY）】...")
        try:
            subprocess.Popen(cmd, cwd=str(REPO_ROOT))
        except Exception as exc:
            self._append_log(f"[启动全空间标定工具失败] {exc}")

    def _on_auto_dlt_calib(self) -> None:
        """100% 免手拖全自动 3D 双目标定（~40秒）：无论相机/底座被碰成什么样，全自动扫 15 个 LED 3D 点直接重建真 3x4 针孔矩阵！"""
        if self.busy or self.pipeline is None:
            return
        if self.mode_var.get() != "live" or not self.live_connected:
            messagebox.showwarning("请先连相机", "请先切到 live 模式并点击顶部“连接双目相机”！")
            return
        if self.pipeline.mock_arm:
            messagebox.showwarning("请关闭模拟机械臂", "请先取消勾选“模拟机械臂(Mock)”再连真机执行免手拖标定！")
            return
        if not messagebox.askyesno(
            "一键免手拖全自动 3D 双目标定（约 40 秒）",
            "【请先清空黄色木板上的所有物块】即可开始，全程完全不用手碰机械臂！\n\n"
            "机械臂将自动完成：\n"
            "  1. 先避让到 binD，记录空黄板上的 ArUco#1/#2 双码刚体锚点；\n"
            "  2. 亮起 5x5 绿灯，在安全空域 3 层高度 (z=148/126/104mm, x∈[148,222], |y|<=48) 自动扫描\n"
            "     （吸嘴尖端距桌面 >=24mm 绝不戳地、头顶远离吊装相机、前方避开立柱、自动亮/灭灯差分抗干扰）；\n"
            "  3. 直接求解两路真 3x4 针孔矩阵 (P0, P1) + 自动采集空黄板 200~500 稠密散点拉平工作区纵向高度与桌面倾角；\n"
            "  4. 立即自动接管 1 层 / 2 层精准抓取，无需重启界面！\n\n是否开始？",
        ):
            return

        self._set_busy(True, "正在执行免手拖全自动 3D 双目标定（约 40 秒，请勿触碰机械臂）...")
        self.live_preview_paused = True

        def worker():
            from .auto_stereo import run_hands_free_auto_calibration

            def _grab():
                with self.cam_lock:
                    if self.cap0 is None or self.cap1 is None:
                        return None
                    ok0, f0 = self.cap0.read()
                    ok1, f1 = self.cap1.read()
                    return (f0, f1) if (ok0 and ok1 and f0 is not None and f1 is not None) else None

            def _set_res(w: int, h: int, mjpg: bool):
                with self.cam_lock:
                    for cap in (self.cap0, self.cap1):
                        if cap is None:
                            continue
                        if mjpg:
                            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(w))
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(h))
                    for _ in range(5):
                        if self.cap0 is not None:
                            self.cap0.read()
                        if self.cap1 is not None:
                            self.cap1.read()

            try:
                from control.camera_select import resolve_camera_indices

                cam_cfg = self.cfg.get("camera", {})
                dlt_c0, dlt_c1 = resolve_camera_indices(
                    self.cam0_override if self.cam0_override is not None else cam_cfg.get("cam0_index"),
                    self.cam1_override if self.cam1_override is not None else cam_cfg.get("cam1_index"),
                    fallback=(
                        int(self.pipeline.model0.camera_index or 0),
                        int(self.pipeline.model1.camera_index or 1),
                    ),
                    log=lambda m: self._post(self._append_log, m),
                )
                model = run_hands_free_auto_calibration(
                    self.pipeline.arm,
                    _grab,
                    cam0_index=dlt_c0,
                    cam1_index=dlt_c1,
                    set_res_fn=_set_res,
                    log_cb=lambda m: self._post(self._append_log, m),
                    progress_cb=lambda img, txt: (
                        self._post(self._display_bgr, img),
                        self._post(self.status_pill.configure, text=txt, bg="#1e3a5f", fg="#93c5fd"),
                    ),
                )
                self._post(
                    self.status_pill.configure,
                    text=f"免手拖标定完成！{model.describe()}",
                    bg="#123524",
                    fg=ACCENT_GREEN,
                )
                self._post(
                    messagebox.showinfo,
                    "免手拖 3D 双目标定已生效",
                    f"{model.describe()}\n\n"
                    f"重投影误差：CAM0={model.reproj_rmse_0_px:.2f}px, CAM1={model.reproj_rmse_1_px:.2f}px\n"
                    f"留一交叉验证 XY 精度：{model.loo_xy_rmse_mm if model.loo_xy_rmse_mm is not None else '-'} mm\n"
                    f"ArUco#1 实测边长：{model.aruco1_side_mm if model.aruco1_side_mm is not None else '-'} mm（理论 22.0mm）\n"
                    f"桌面高度 Z = {model.table_z_mm:.1f} mm，自动垂直姿态 = {model.table_level_ori[:2]}\n\n"
                    "已立即全局生效！可先点【测试:吸左上角二维码】验证落点，再直接放块抓 1 层/2 层！",
                )
            except Exception as exc:
                self._post(self._append_log, f"[免手拖标定失败] {exc}")
                self._post(self.status_pill.configure, text="免手拖标定失败", bg="#451218", fg=ACCENT_RED)
                self._post(messagebox.showerror, "免手拖标定失败", str(exc))
            finally:
                self.live_preview_paused = False
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _on_calib_high_z_ref(self) -> None:
        """10 秒一键标定 z=166mm 高空视觉调平零点，让单块与两层叠块均可先在 166mm 摆正再下压。"""
        if self.busy or self.pipeline is None:
            return
        if self.mode_var.get() != "live" or not self.live_connected:
            messagebox.showwarning("请先连相机", "请先切到 live 模式并点击顶部“连接双目相机”！")
            return
        if self.pipeline.mock_arm:
            messagebox.showwarning("请关闭模拟机械臂", "请先取消勾选“模拟机械臂(Mock)”再连真机标定高空零点！")
            return
        if not messagebox.askyesno(
            "10 秒一键标定 z=166mm 调平零点",
            "请确认黄板中央上方无叠块遮挡！\n\n"
            "机械臂将自动执行：\n"
            "  1. 移到中央 z=143mm（标定甜区）把吸嘴视觉调平到 <=1.0°；\n"
            "  2. 锁死笔直姿态垂直抬升到 z=166mm 记下高空零点基准；\n"
            "  3. 自动回停放位，从此单块/叠块全部先在 166mm 摆正再下压！\n\n是否开始？",
        ):
            return

        self._set_busy(True, "正在标定 z=166mm 高空调平零点（约 10 秒）...")
        self.live_preview_paused = True

        def worker():
            from .led_tilt_probe import calibrate_high_z_tilt_ref

            orig_w = int(self.cfg.get("camera", {}).get("width", self.pipeline.model0.image_width))
            orig_h = int(self.cfg.get("camera", {}).get("height", self.pipeline.model0.image_height))
            led_out = REPO_ROOT / "integration" / "outputs" / "led_tilt"

            def _set_res(w: int, h: int, mjpg: bool):
                with self.cam_lock:
                    for cap in (self.cap0, self.cap1):
                        if cap is None:
                            continue
                        if mjpg:
                            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(w))
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(h))
                    for _ in range(5):
                        if self.cap0 is not None:
                            self.cap0.read()
                        if self.cap1 is not None:
                            self.cap1.read()

            def _grab():
                with self.cam_lock:
                    if self.cap0 is None or self.cap1 is None:
                        return None
                    ok0, f0 = self.cap0.read()
                    ok1, f1 = self.cap1.read()
                    return (f0, f1) if (ok0 and ok1 and f0 is not None and f1 is not None) else None

            mc = None
            try:
                _set_res(1280, 720, mjpg=True)
                comp = SpatialCompensationModel.load_default(
                    DEFAULT_COMP_PATH, self.pipeline.tool_path if self.pipeline else "control/data/tool_xy.json"
                )
                mc = self.pipeline.arm._open()
                res = calibrate_high_z_tilt_ref(
                    mc, _grab, self.pipeline.model0, self.pipeline.model1,
                    ref_ori=comp.ref_ori if comp.mode != "tool_xy_fallback" else None,
                    out_dir=led_out,
                    move_fn=lambda m, xyz, ori, spd: self.pipeline.arm._safe_move_to(m, xyz, ori, spd),
                    log_cb=lambda m: self._post(self._append_log, m),
                )
                try:
                    self.pipeline.arm._park_above_bin_d(mc)
                except Exception:
                    pass
                vis_p = res.get("vis_path")
                if vis_p:
                    img = cv2.imread(str(vis_p))
                    if img is not None:
                        self._post(self._display_bgr, img)
                self._post(
                    self.status_pill.configure,
                    text=f"z=166 零点已生效 (扣假倾角 {res['apparent_bias_total_deg']}°)",
                    bg="#123524",
                    fg=ACCENT_GREEN,
                )
            except Exception as exc:
                self._post(self._append_log, f"[标定z=166零点失败] {exc}")
                self._post(self.status_pill.configure, text="标定z=166零点失败", bg="#451218", fg=ACCENT_RED)
            finally:
                if mc is not None:
                    try:
                        mc.close()
                    except Exception:
                        pass
                _set_res(orig_w, orig_h, mjpg=False)
                self.live_preview_paused = False
                self._post(self._set_busy, False)

        threading.Thread(target=worker, daemon=True).start()

    def _on_emergency_stop(self) -> None:
        self._append_log("[急停] 触发安全急停，尝试关泵泄压并回安全位...")
        self.live_preview_paused = False
        if self.pipeline is None:
            return

        def worker():
            try:
                r = self.pipeline.arm.emergency_recover()
                self._post(self._append_log, f"[急停结果] {r.message}")
                self._post(self.status_pill.configure, text="已安全停止并回安全位", bg="#3b2f14", fg="#fbbf24")
            except Exception as exc:
                self._post(self._append_log, f"[急停异常] {exc}")

        threading.Thread(target=worker, daemon=True).start()

    @staticmethod
    def _write_jpg(path: Path, img_bgr: np.ndarray, quality: int = 95) -> None:
        """Unicode 路径安全的 JPG 写入（避免中文目录名导致 cv2.imwrite 失败）。"""
        ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise RuntimeError(f"JPG 编码失败：{path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf.tobytes())

    def _on_take_photo_clicked(self) -> None:
        """一键双目拍照：优先抓取现场无水印原图（CAM0 + CAM1 + 左右拼接），直接存到桌面/双目拍照。"""
        f0 = f1 = None
        src_tag = "实时双目"
        if self.mode_var.get() == "live" and self.live_connected:
            with self.cam_lock:
                if self.cap0 is not None and self.cap1 is not None:
                    for _ in range(3):
                        ok0, t0 = self.cap0.read()
                        ok1, t1 = self.cap1.read()
                        if ok0 and ok1 and t0 is not None and t1 is not None:
                            f0, f1 = t0.copy(), t1.copy()
                            break
        if f0 is None or f1 is None:
            if self.last_raw_pair is not None:
                f0, f1 = self.last_raw_pair[0].copy(), self.last_raw_pair[1].copy()
                src_tag = "当前双目画面"
            elif self.last_dashboard_bgr is not None:
                stamp = time.strftime("%Y%m%d_%H%M%S")
                p = self.desktop_photo_dir / f"photo_{stamp}.jpg"
                try:
                    self._write_jpg(p, self.last_dashboard_bgr)
                    self._append_log(f"[拍照完成] 已存桌面：{p}")
                    self.status_pill.configure(text=f"已拍照存桌面 ({p.name})", bg="#0c4a6e", fg="#7dd3fc")
                except Exception as exc:
                    self._append_log(f"[拍照失败] {exc}")
                    messagebox.showerror("拍照失败", str(exc))
                return
            else:
                messagebox.showwarning("无法拍照", "当前还没有相机画面；live 模式请先点顶部“连接双目相机”。")
                return

        try:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            # 防止 1 秒内连拍重名
            base = f"photo_{stamp}"
            p0 = self.desktop_photo_dir / f"{base}_cam0.jpg"
            seq = 1
            while p0.exists():
                base = f"photo_{stamp}_{seq:02d}"
                p0 = self.desktop_photo_dir / f"{base}_cam0.jpg"
                seq += 1
            p1 = self.desktop_photo_dir / f"{base}_cam1.jpg"
            p_stereo = self.desktop_photo_dir / f"{base}_stereo.jpg"

            if f0.shape[0] != f1.shape[0]:
                h_tgt = min(f0.shape[0], f1.shape[0])
                w0 = max(1, int(round(f0.shape[1] * h_tgt / max(1, f0.shape[0]))))
                w1 = max(1, int(round(f1.shape[1] * h_tgt / max(1, f1.shape[0]))))
                stereo = cv2.hconcat([cv2.resize(f0, (w0, h_tgt)), cv2.resize(f1, (w1, h_tgt))])
            else:
                stereo = cv2.hconcat([f0, f1])

            self._write_jpg(p0, f0)
            self._write_jpg(p1, f1)
            self._write_jpg(p_stereo, stereo)
            self._append_log(
                f"[拍照完成·{src_tag}] 已存到桌面/双目拍照：{p_stereo.name} + {p0.name} + {p1.name}"
            )
            self.status_pill.configure(text=f"已拍照存桌面：{base}_stereo.jpg", bg="#0c4a6e", fg="#7dd3fc")
        except Exception as exc:
            self._append_log(f"[拍照失败] {exc}")
            messagebox.showerror("拍照失败", str(exc))

    def _on_save_clicked(self) -> None:
        if self.last_dashboard_bgr is None:
            messagebox.showinfo("提示", "当前还没有可保存的画面。")
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = self.out_dir / f"gui_capture_{stamp}.jpg"
        desk_path = self.desktop_photo_dir / f"dashboard_{stamp}.jpg"
        self._write_jpg(path, self.last_dashboard_bgr)
        self._write_jpg(desk_path, self.last_dashboard_bgr)
        self._append_log(f"已保存带标注截图到桌面：{desk_path}")
        messagebox.showinfo("保存成功", f"带标注演示截图已保存到桌面：\n{desk_path}")

    # ------------------------------------------------------------------ 右侧详情更新
    def _update_inspector(self, res: PipelineResult) -> None:
        st = res.stereo
        if st.ok:
            if res.arm is not None and res.arm.success:
                self.status_pill.configure(text="执行成功 (executed:ok)", bg="#123524", fg=ACCENT_GREEN)
            elif st.recovered:
                self.status_pill.configure(text="双目联合重排救回 (可抓取)", bg="#3b2f14", fg=ACCENT_AMBER)
            else:
                self.status_pill.configure(text="校验通过 (请点“2. 执行抓取”)", bg="#123524", fg=ACCENT_GREEN)
        else:
            self.status_pill.configure(text=f"已安全拦截 ({st.reason})", bg="#451218", fg=ACCENT_RED)

        cn_desc = REASON_CN.get(st.reason, st.reason)
        if st.reason == "color_conflict":
            extras = []
            for idx, r in ((0, res.clip_0), (1, res.clip_1)):
                if r.get("alternative_color") and r.get("alternative_score") is not None:
                    extras.append(f"CAM{idx}: {r.get('score', 0):.3f} < {r['alternative_color']}({r['alternative_score']:.3f})")
            if extras:
                cn_desc += "\n" + " | ".join(extras)
        self.reason_label.configure(text=cn_desc)

        label = res.clip_0.get("label") or res.clip_1.get("label") or "-"
        bin_str = res.target_bin or "-"
        q_str = (
            f"({st.point_xyz_mm[0]:.1f}, {st.point_xyz_mm[1]:.1f}, {st.point_xyz_mm[2]:.1f}) mm"
            if st.point_xyz_mm is not None else "-"
        )
        flange_str = (
            f"({res.target_flange_xy[0]:.1f}, {res.target_flange_xy[1]:.1f}) mm"
            if res.target_flange_xy is not None else "-"
        )
        gap_str = f"{st.ray_gap_mm:.2f} mm" if st.ray_gap_mm is not None else "-"
        ang_str = f"{st.angle_deg:.1f}°" if st.angle_deg is not None else "-"
        ws_str = "是" if st.in_workspace else ("否" if st.in_workspace is False else "-")
        cv_str = f"{st.cross_view_sim:.3f}" if st.cross_view_sim is not None else "-"
        hdr_str = res.hdr_mode if res.hdr_used else "原图"
        from .auto_stereo import AutoStereoDLT

        auto_dlt = AutoStereoDLT.load_default() if (self.mode_var.get() == "live") else None
        if auto_dlt is not None:
            comp_desc = auto_dlt.describe()
            if st.point_xyz_mm is not None:
                bz_h = auto_dlt.estimate_layer_info(st.point_xyz_mm)
                q_str += f"  | 真实高≈{bz_h['h_real_mm']:.0f}mm({bz_h['layers']}层)"
        else:
            comp_model = SpatialCompensationModel.load_default(
                DEFAULT_COMP_PATH, self.pipeline.tool_path if self.pipeline else "control/data/tool_xy.json"
            )
            comp_desc = comp_model.describe()
            if st.point_xyz_mm is not None:
                bz_h = comp_model.predict_board_height_mm(st.point_xyz_mm, anchor_aruco1_q=getattr(res, "aruco1_q_mm", None))
                if bz_h is not None:
                    q_str += f"  | 真实高≈{bz_h['h_real_mm']:.0f}mm({bz_h['layers']}层)"

        # 识别完成即预演多分支 5-DOF 轨迹（<25ms，不移动机械臂），提前告知将走正向还是反手分支！
        ik_str = "-"
        if res.target_flange_xy is not None and st.ok:
            try:
                plan = DEFAULT_IK_SOLVER.plan_vertical_pick_trajectory(
                    res.target_flange_xy, z_high=202.0, z_hover=166.0, z_target=107.0, z_floor=100.0, step_mm=5.0
                )
                if plan is not None:
                    b_cn = "正向" if plan["branch"] == "forward" else "反手高余量"
                    tilt_s = f"+微倾{plan['tilt_deg']:.0f}°避限位" if float(plan.get("tilt_deg", 0.0)) > 0.1 else ""
                    ik_str = f"{b_cn}{tilt_s} (余量{plan['min_margin_deg']:.1f}°, 悬停{plan['hover_z']:.0f}) + J6防扭管"
                else:
                    ik_str = "⚠ 超出物理可达包络"
            except Exception:
                ik_str = "待实机规划"

        t = res.timings
        self.metrics_text.configure(
            text=(
                f"目标：{label}  ->  箱子：{bin_str}\n"
                f"3D 坐标 Q：{q_str}\n"
                f"法兰目标：{flange_str}\n"
                f"空间补偿：{comp_desc}\n"
                f"运动规划：{ik_str}\n"
                f"射线 gap：{gap_str} | 夹角：{ang_str} | 相似：{cv_str}\n"
                f"工作区：{ws_str} | HDR：{hdr_str}\n"
                f"耗时(ms)：检{t.detect_ms:.0f} CLIP{t.match_ms:.0f} 三角{t.stereo_ms:.0f} 臂{t.arm_ms:.0f} 总{t.total_ms:.0f}"
            )
        )

        # 候选排行
        lines = []
        for name, clip_r, sel_id in (("CAM0", res.clip_0, st.target_id_0 if st.ok else None),
                                     ("CAM1", res.clip_1, st.target_id_1 if st.ok else None)):
            rk = clip_r.get("ranking", [])[:4]
            if not rk:
                lines.append(f"{name}: ({clip_r.get('reason', '无候选')})")
            else:
                parts = []
                for item in rk:
                    mark = "*" if (sel_id is not None and item["id"] == sel_id) else ""
                    parts.append(f"#{item['id']}{mark}:{item['score']:.3f}")
                lines.append(f"{name}: " + "  ".join(parts))

        self.ranking_box.configure(state=tk.NORMAL)
        self.ranking_box.delete("1.0", tk.END)
        self.ranking_box.insert(tk.END, "\n".join(lines))
        self.ranking_box.configure(state=tk.DISABLED)

    def _on_close(self) -> None:
        self._disconnect_cameras()
        self.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description="媒体认知双目语义抓取桌面演示 GUI")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline", help="初始模式，默认 offline")
    parser.add_argument("--config", default=None, help="自定义配置文件路径")
    parser.add_argument("--real-arm", action="store_true", help="默认取消勾选 Mock 模拟机械臂")
    parser.add_argument("--cam0", type=int, default=None, help="手动指定 cam0 相机编号（留空则自动识别左右眼）")
    parser.add_argument("--cam1", type=int, default=None, help="手动指定 cam1 相机编号（留空则自动识别左右眼）")
    args = parser.parse_args()

    root = tk.Tk()
    GraspDemoGUI(
        root,
        initial_mode=args.mode,
        initial_mock_arm=not args.real_arm,
        config_path=args.config,
        cam0_override=args.cam0,
        cam1_override=args.cam1,
    )
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
