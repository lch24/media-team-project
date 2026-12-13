# -*- coding: utf-8 -*-
"""笛卡尔直线遥操 + 4 箱子(binA-D) & ArUco 一站式校准验证工具。

用法（在仓库根目录执行）：
    .venv/bin/python -m integration.teleop_xyz

操作说明：
    W / S       : 真正水平前后（X +step / X -step）
    A / D       : 真正水平左右（Y +step / Y -step）
    ↑ / ↓ 或 R/F: 真正竖直升降（Z +step / Z -step）
    [ / ]       : 切换步长（2 / 5 / 10 / 20 mm）
    V           : 一键摆正吸盘竖直向下（锁定 PICK_ORI）
    Space       : 切换【松力手拖】/【上电锁住】（松力前务必先扶住机械臂！）
    1 / 2 / 3 / 4: 记录当前位置为 binA / binB / binC / binD
    P           : 开关吸泵（关阀吸 / 开阀泄压放）
    H           : 慢速回零位站直
    Esc         : 安全关闭（自动关泵）

新增校准功能：
    - 实时展示 4 个箱子（binA~binD）当前已保存的坐标
    - 每个箱子配【记录】和【飞去验证】双按钮（修复原 goto_bin 高空 IK 无解问题）
    - 支持【一键巡检全部 4 个箱子】连续悬停验收
    - 支持对准左上角 ArUco 二维码后一键计算并更新 control/data/tool_xy.json（自动备份）
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import queue
import shutil
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTROL_DIR = REPO_ROOT / "control"
if str(CONTROL_DIR) not in sys.path:
    sys.path.insert(0, str(CONTROL_DIR))

from pymycobot.mycobot280 import MyCobot280

import arm_util as au
from bins import BIN_KEYS, DEFAULT_PATH as BINS_DEFAULT_PATH, load_bins, save_bin
from serial_port import find_arm_port

DATA_DIR = CONTROL_DIR / "data"
TOOL_PATH = DATA_DIR / "tool_xy.json"
ARUCO_REFS_PATH = DATA_DIR / "aruco_refs.json"

BG_MAIN = "#121622"
BG_CARD = "#1e2433"
FG_TEXT = "#f8fafc"
FG_MUTED = "#cbd5e1"
ACCENT_GREEN = "#22c55e"
ACCENT_BLUE = "#2563eb"
ACCENT_TEAL = "#0f766e"
ACCENT_AMBER = "#f59e0b"
ACCENT_RED = "#ef4444"
BORDER_COLOR = "#334155"

STEP_OPTIONS = [2.0, 5.0, 10.0, 20.0]
# myCobot 280 M5 各关节软件安全限位（J2 固件限位为 ±140°）
JOINT_LIMITS = [165.0, 139.0, 148.0, 143.0, 163.0, 178.0]
HIGH_CANDIDATES = (220.0, 210.0, 200.0, 195.0, 190.0, 185.0, 180.0, 175.0)


def _clamp_angles(angles: list[float]) -> list[float]:
    return [max(-lim, min(lim, float(v))) for v, lim in zip(angles, JOINT_LIMITS)]


def _angles_within_limits(angles: list[float]) -> bool:
    return all(abs(float(v)) <= lim for v, lim in zip(angles, JOINT_LIMITS))


class _FlatButton(tk.Label):
    def __init__(self, parent, text, command, bg, fg="#ffffff", font_size=11, bold=False, padx=10, pady=6, width=None):
        self._bg = bg
        self._fg = fg
        self._cmd = command
        self._enabled = True
        kw = dict(
            text=text,
            bg=bg,
            fg=fg,
            padx=padx,
            pady=pady,
            cursor="hand2",
            font=("Helvetica", font_size, "bold" if bold else "normal"),
        )
        if width is not None:
            kw["width"] = width
        super().__init__(parent, **kw)
        self.bind("<Button-1>", self._on_click)

    def _on_click(self, _e=None):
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


def detect_port(explicit_port: Optional[str] = None) -> str:
    if explicit_port:
        return explicit_port
    p = find_arm_port()
    if p:
        return p
    mac_ports = sorted(glob.glob("/dev/cu.usbserial*"))
    if mac_ports:
        return mac_ports[0]
    raise RuntimeError("未找到机械臂串口，请检查 Type-C 线与 USB UART 模式")


def open_arm_with_retry(port: str, baud: int = 115200) -> MyCobot280:
    last_err = None
    for _ in range(3):
        try:
            mc = MyCobot280(port, baud, timeout=0.5)
            time.sleep(0.5)
            return mc
        except Exception as exc:
            last_err = exc
            time.sleep(0.6)
    raise RuntimeError(f"打开串口 {port} 失败: {last_err}")


class CartesianTeleopGUI:
    def __init__(self, root: tk.Tk, mc: MyCobot280, port: str, speed: int = 25):
        self.root = root
        self.mc = mc
        self.port = port
        self.speed = int(speed)

        self.root.title("机械臂笛卡尔直线遥操 & 4 箱子 / 二维码一站式校准")
        self.root.geometry("940x680")
        self.root.minsize(860, 620)
        self.root.configure(bg=BG_MAIN)

        self.serial_lock = threading.Lock()
        self.ui_queue: queue.Queue = queue.Queue()
        self.cmd_queue: queue.Queue = queue.Queue()
        self.closing = False

        # 运行态
        self.step_idx = 1  # 默认 5mm
        self.locked_ori = [float(v) for v in au.PICK_ORI]
        self.use_locked_ori = True
        self.cmd_xyz: Optional[list[float]] = None
        self.last_cmd_time = 0.0
        self.released = False
        self.pump_on = False
        self.backed_up_bins = False
        self.bin_coord_labels: dict[str, tk.Label] = {}

        self._build_ui()
        self._refresh_bin_labels()
        self._bind_keys()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        threading.Thread(target=self._worker_loop, daemon=True).start()
        self.root.after(50, self._poll_ui)
        self.root.after(200, self._schedule_refresh)
        self._enqueue("init_sync")

    # ------------------------------------------------------------------ UI 构建
    def _build_ui(self) -> None:
        # 顶部状态栏
        top = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        top.pack(fill=tk.X, padx=12, pady=(12, 8))

        tk.Label(
            top,
            text=f"笛卡尔直线遥操 & 4 箱子 / ArUco 一站式校准  |  串口: {self.port}",
            bg=BG_CARD,
            fg="#ffffff",
            font=("Helvetica", 13, "bold"),
        ).pack(anchor=tk.W, padx=12, pady=(10, 4))

        self.pose_label = tk.Label(
            top,
            text="当前位姿：读取中...",
            bg=BG_CARD,
            fg="#93c5fd",
            font=("Menlo", 11, "bold"),
            justify=tk.LEFT,
            anchor=tk.W,
        )
        self.pose_label.pack(fill=tk.X, padx=12, pady=(0, 4))

        self.status_label = tk.Label(
            top,
            text="流程：按 V 摆竖直 -> 用 W/S/A/D/↑/↓ 或 Space 手拖对准箱子中心 -> 点右侧【录】保存 -> 点【验】飞过去核对！",
            bg="#172554",
            fg="#e0f2fe",
            font=("Helvetica", 10),
            padx=10,
            pady=6,
            anchor=tk.W,
        )
        self.status_label.pack(fill=tk.X, padx=12, pady=(2, 10))

        # 中间区域
        mid = tk.Frame(self.root, bg=BG_MAIN)
        mid.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))

        # 左卡片：直线方向控制
        left = tk.Frame(mid, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        tk.Label(left, text="水平前后左右 & 竖直升降（吸盘锁定竖直）", bg=BG_CARD, fg="#ffffff",
                 font=("Helvetica", 12, "bold")).pack(anchor=tk.W, padx=12, pady=(10, 8))

        pad_frame = tk.Frame(left, bg=BG_CARD)
        pad_frame.pack(pady=6)

        xy_box = tk.Frame(pad_frame, bg=BG_CARD)
        xy_box.pack(side=tk.LEFT, padx=8)
        _FlatButton(xy_box, "前  W (X+)", lambda: self._nudge(1, 0, 0), ACCENT_BLUE, bold=True, width=12).grid(row=0, column=1, pady=4)
        _FlatButton(xy_box, "左  A (Y+)", lambda: self._nudge(0, 1, 0), ACCENT_BLUE, bold=True, width=12).grid(row=1, column=0, padx=4, pady=4)
        _FlatButton(xy_box, "吸盘竖直 V", lambda: self._enqueue("snap_vertical"), ACCENT_GREEN, fg="#052e16", bold=True, width=12).grid(row=1, column=1, padx=4, pady=4)
        _FlatButton(xy_box, "右  D (Y-)", lambda: self._nudge(0, -1, 0), ACCENT_BLUE, bold=True, width=12).grid(row=1, column=2, padx=4, pady=4)
        _FlatButton(xy_box, "后  S (X-)", lambda: self._nudge(-1, 0, 0), ACCENT_BLUE, bold=True, width=12).grid(row=2, column=1, pady=4)

        z_box = tk.Frame(pad_frame, bg=BG_CARD)
        z_box.pack(side=tk.LEFT, padx=(12, 6))
        _FlatButton(z_box, "上升 ↑ / R (Z+)", lambda: self._nudge(0, 0, 1), ACCENT_TEAL, bold=True, width=14).pack(pady=8)
        _FlatButton(z_box, "下降 ↓ / F (Z-)", lambda: self._nudge(0, 0, -1), ACCENT_TEAL, bold=True, width=14).pack(pady=8)

        # 步长切换行
        step_row = tk.Frame(left, bg=BG_CARD)
        step_row.pack(fill=tk.X, padx=12, pady=(12, 8))
        tk.Label(step_row, text="步长（快捷键 [ / ] ）：", bg=BG_CARD, fg=FG_MUTED,
                 font=("Helvetica", 10)).pack(side=tk.LEFT)
        self.step_btns: list[_FlatButton] = []
        for idx, val in enumerate(STEP_OPTIONS):
            btn = _FlatButton(
                step_row,
                f"{int(val)}mm",
                lambda i=idx: self._set_step(i),
                ACCENT_AMBER if idx == self.step_idx else "#334155",
                fg="#1f1400" if idx == self.step_idx else "#ffffff",
                font_size=10,
                bold=True,
                padx=10,
                pady=4,
            )
            btn.pack(side=tk.LEFT, padx=3)
            self.step_btns.append(btn)

        # 手拖示教 & 吸泵 & 复位大按钮行
        act_row = tk.Frame(left, bg=BG_CARD)
        act_row.pack(fill=tk.X, padx=12, pady=(6, 12))

        self.btn_release = _FlatButton(
            act_row,
            "松力手拖 (Space) — 先扶稳！",
            self._toggle_release,
            ACCENT_AMBER,
            fg="#1f1400",
            bold=True,
        )
        self.btn_release.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_pump = _FlatButton(
            act_row,
            "吸泵：关 (P)",
            self._toggle_pump,
            "#475569",
            bold=True,
        )
        self.btn_pump.pack(side=tk.LEFT, padx=4)

        _FlatButton(
            act_row,
            "回零位站直 (H)",
            lambda: self._enqueue("home"),
            "#334155",
            bold=True,
        ).pack(side=tk.LEFT, padx=4)

        # 右卡片：4 个箱子校准 + 验证 + ArUco 工具偏移校准
        right = tk.Frame(mid, bg=BG_CARD, width=360, highlightbackground=BORDER_COLOR, highlightthickness=1)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        tk.Label(right, text="4 个箱子校准与验收（bins.json）", bg=BG_CARD, fg="#ffffff",
                 font=("Helvetica", 12, "bold")).pack(anchor=tk.W, padx=12, pady=(10, 4))
        tk.Label(
            right,
            text="吸嘴对准箱子中心后点【录】，点【验】飞到上方悬停检查：",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Helvetica", 9),
        ).pack(anchor=tk.W, padx=12, pady=(0, 6))

        for num, bname in (("1", "binA"), ("2", "binB"), ("3", "binC"), ("4", "binD")):
            row = tk.Frame(right, bg=BG_CARD)
            row.pack(fill=tk.X, padx=12, pady=3)
            _FlatButton(
                row,
                f"录 {bname} ({num})",
                lambda bn=bname: self._enqueue("record_bin", bn),
                ACCENT_BLUE,
                font_size=10,
                bold=True,
                padx=8,
                pady=5,
                width=10,
            ).pack(side=tk.LEFT)
            _FlatButton(
                row,
                f"验 {bname}",
                lambda bn=bname: self._enqueue("goto_bin", bn),
                ACCENT_TEAL,
                font_size=10,
                bold=True,
                padx=8,
                pady=5,
                width=6,
            ).pack(side=tk.LEFT, padx=(6, 6))
            lbl = tk.Label(row, text="未记录", bg=BG_CARD, fg="#cbd5e1", font=("Menlo", 9), anchor=tk.W)
            lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.bin_coord_labels[bname] = lbl

        tour_row = tk.Frame(right, bg=BG_CARD)
        tour_row.pack(fill=tk.X, padx=12, pady=(8, 4))
        _FlatButton(
            tour_row,
            "一键巡检全部 4 个箱子 (A→B→C→D)",
            lambda: self._enqueue("tour_all_bins"),
            ACCENT_GREEN,
            fg="#052e16",
            font_size=10,
            bold=True,
        ).pack(fill=tk.X)

        tk.Frame(right, height=1, bg=BORDER_COLOR).pack(fill=tk.X, padx=12, pady=10)

        tk.Label(right, text="左上角 ArUco 二维码校准（tool_xy.json）", bg=BG_CARD, fg="#ffffff",
                 font=("Helvetica", 11, "bold")).pack(anchor=tk.W, padx=12, pady=(0, 6))

        aruco_row = tk.Frame(right, bg=BG_CARD)
        aruco_row.pack(fill=tk.X, padx=12, pady=2)
        _FlatButton(
            aruco_row,
            "打印当前坐标",
            lambda: self._enqueue("print_pose"),
            "#334155",
            font_size=10,
            bold=True,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        _FlatButton(
            aruco_row,
            "写入 tool_xy.json",
            lambda: self._enqueue("calibrate_aruco_tool"),
            "#7c3aed",
            font_size=10,
            bold=True,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        _FlatButton(
            right,
            "紧急停机并退出 (Esc)",
            self._on_close,
            ACCENT_RED,
            bold=True,
        ).pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=12)

        # 底部日志区
        log_card = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        log_card.pack(fill=tk.BOTH, expand=False, padx=12, pady=(0, 12))
        self.log_box = tk.Text(
            log_card,
            height=8,
            bg="#0f131c",
            fg="#e2e8f0",
            relief=tk.FLAT,
            font=("Menlo", 10),
            state=tk.DISABLED,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    def _refresh_bin_labels(self) -> None:
        bins = load_bins()
        for bname, lbl in self.bin_coord_labels.items():
            p = bins.get(bname)
            if p is None:
                lbl.configure(text="未记录", fg="#94a3b8")
            else:
                lbl.configure(text=f"({p['x']:.1f}, {p['y']:.1f}, z={p['z']:.0f})", fg="#bae6fd")

    def _bind_keys(self) -> None:
        self.root.bind("<KeyPress>", self._on_key)
        self.root.focus_force()

    def _on_key(self, event) -> None:
        key = event.keysym.lower()
        if key == "escape":
            self._on_close()
        elif key == "w":
            self._nudge(1, 0, 0)
        elif key == "s":
            self._nudge(-1, 0, 0)
        elif key == "a":
            self._nudge(0, 1, 0)
        elif key == "d":
            self._nudge(0, -1, 0)
        elif key in ("up", "r"):
            self._nudge(0, 0, 1)
        elif key in ("down", "f"):
            self._nudge(0, 0, -1)
        elif key == "v":
            self._enqueue("snap_vertical")
        elif key == "space":
            self._toggle_release()
        elif key == "p":
            self._toggle_pump()
        elif key == "h":
            self._enqueue("home")
        elif key == "bracketleft":
            self._set_step(max(0, self.step_idx - 1))
        elif key == "bracketright":
            self._set_step(min(len(STEP_OPTIONS) - 1, self.step_idx + 1))
        elif key in ("1", "2", "3", "4"):
            self._enqueue("record_bin", BIN_KEYS[int(key) - 1])

    # ------------------------------------------------------------------ 队列与状态
    def _post(self, fn, *args, **kwargs) -> None:
        self.ui_queue.put((fn, args, kwargs))

    def _poll_ui(self) -> None:
        try:
            while True:
                fn, args, kwargs = self.ui_queue.get_nowait()
                fn(*args, **kwargs)
        except queue.Empty:
            pass
        if not self.closing:
            self.root.after(50, self._poll_ui)

    def _log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, f"[{stamp}] {msg}\n")
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _set_status(self, msg: str, bg: str = "#172554", fg: str = "#e0f2fe") -> None:
        self.status_label.configure(text=msg, bg=bg, fg=fg)

    def _set_step(self, idx: int) -> None:
        self.step_idx = idx
        for i, btn in enumerate(self.step_btns):
            if i == idx:
                btn.configure(bg=ACCENT_AMBER, fg="#1f1400")
            else:
                btn.configure(bg="#334155", fg="#ffffff")
        self._set_status(f"步长已切换为 {int(STEP_OPTIONS[idx])} mm")

    def _enqueue(self, kind: str, payload=None) -> None:
        self.cmd_queue.put((kind, payload))

    def _nudge(self, sx: int, sy: int, sz: int) -> None:
        if self.released:
            self._set_status("当前处于【松力手拖】状态，请先按空格键重新上电锁住再用键盘移动！", bg="#451218", fg="#fecaca")
            return
        step = STEP_OPTIONS[self.step_idx]
        self._enqueue("nudge", (sx * step, sy * step, sz * step))

    def _toggle_release(self) -> None:
        self._enqueue("toggle_release")

    def _toggle_pump(self) -> None:
        self._enqueue("toggle_pump")

    def _schedule_refresh(self) -> None:
        if not self.closing:
            if self.cmd_queue.empty():
                self._enqueue("refresh")
            self.root.after(450, self._schedule_refresh)

    # ------------------------------------------------------------------ 串口工作线程
    def _worker_loop(self) -> None:
        while not self.closing:
            try:
                kind, payload = self.cmd_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                with self.serial_lock:
                    if kind == "init_sync":
                        self._do_init_sync()
                    elif kind == "refresh":
                        self._do_refresh()
                    elif kind == "nudge":
                        self._do_nudge(*payload)
                    elif kind == "snap_vertical":
                        self._do_snap_vertical()
                    elif kind == "toggle_release":
                        self._do_toggle_release()
                    elif kind == "toggle_pump":
                        self._do_toggle_pump()
                    elif kind == "home":
                        self._do_home()
                    elif kind == "record_bin":
                        self._do_record_bin(payload)
                    elif kind == "goto_bin":
                        self._do_goto_bin(payload)
                    elif kind == "tour_all_bins":
                        self._do_tour_all_bins()
                    elif kind == "print_pose":
                        self._do_print_pose()
                    elif kind == "calibrate_aruco_tool":
                        self._do_calibrate_aruco_tool()
            except Exception as exc:
                self._post(self._set_status, f"操作异常：{exc}", "#451218", "#fecaca")
                self._post(self._log, f"[错误] {exc}")

    def _ensure_locked(self) -> None:
        if self.released:
            self.mc.power_on()
            time.sleep(1.0)
            try:
                self.mc.clear_error_information()
            except Exception:
                pass
            self.released = False
            self._post(self.btn_release.configure, text="松力手拖 (Space) — 先扶稳！", bg=ACCENT_AMBER, fg="#1f1400")

    def _do_init_sync(self) -> None:
        if self.mc.is_power_on() != 1:
            self.mc.power_on()
            time.sleep(1.2)
        try:
            self.mc.clear_error_information()
        except Exception:
            pass
        c = au.read_coords(self.mc)
        if c is not None:
            self.cmd_xyz = [c[0], c[1], c[2]]
            self.locked_ori = [float(v) for v in au.PICK_ORI]
            self._post(self._log, f"已连接 {self.port}，当前坐标 {[round(v, 1) for v in c[:3]]}。按 V 摆正吸盘，右侧可录制并验证 4 个箱子。")
        self._do_refresh()

    def _do_refresh(self) -> None:
        c = au.read_coords(self.mc)
        err = self.mc.get_error_information()
        if c is not None:
            if not self.released and (time.time() - self.last_cmd_time > 0.8 or self.cmd_xyz is None):
                self.cmd_xyz = [c[0], c[1], c[2]]
            ori_diff = max(au.ang_diff(c[3 + i], self.locked_ori[i]) for i in range(3))
            text = (
                f"X={c[0]:6.1f}  Y={c[1]:6.1f}  Z={c[2]:6.1f} mm   |   "
                f"姿态=({c[3]:.1f}, {c[4]:.1f}, {c[5]:.1f})°   |   "
                f"竖直差={ori_diff:.1f}°   err={err}"
            )
            self._post(self.pose_label.configure, text=text)

    def _do_nudge(self, dx: float, dy: float, dz: float) -> None:
        angles = au.read_angles(self.mc)
        if angles is None:
            self._post(self._set_status, "读不到关节角，请检查串口连接", "#451218", "#fecaca")
            return
        if self.cmd_xyz is None:
            c = au.read_coords(self.mc)
            if c is None:
                return
            self.cmd_xyz = [c[0], c[1], c[2]]

        nxt = [self.cmd_xyz[0] + dx, self.cmd_xyz[1] + dy, max(65.0, self.cmd_xyz[2] + dz)]
        cur_c = au.read_coords(self.mc)
        ori = self.locked_ori if self.use_locked_ori else (cur_c[3:6] if cur_c else self.locked_ori)
        seed = _clamp_angles(angles)

        ori_candidates = [ori]
        if cur_c is not None:
            alt_ori = [float(au.PICK_ORI[0]), float(au.PICK_ORI[1]), float(cur_c[5])]
            if au.ang_diff(alt_ori[2], ori[2]) > 3.0:
                ori_candidates.append(alt_ori)

        chosen_ik = None
        for try_ori in ori_candidates:
            try:
                ik = self.mc.solve_inv_kinematics(nxt + try_ori, seed)
            except Exception:
                continue
            if (
                isinstance(ik, (list, tuple))
                and len(ik) == 6
                and all(float(v) != -1 for v in ik)
                and _angles_within_limits(ik)
            ):
                chosen_ik = [float(v) for v in ik]
                if try_ori is not ori:
                    self.locked_ori = try_ori
                break

        if chosen_ik is None:
            self._post(
                self._set_status,
                "已到关节限位（如 J2 ±140°），无法继续往该方向移动：可先按 ↑ 稍微抬高或按 Space 手拖调整肘部",
                "#78350f",
                "#fef3c7",
            )
            return
        self.mc.send_angles(chosen_ik, self.speed, _async=True)
        self.cmd_xyz = nxt
        self.last_cmd_time = time.time()
        self._post(
            self._set_status,
            f"直线移动 -> X={nxt[0]:.1f}, Y={nxt[1]:.1f}, Z={nxt[2]:.1f} mm（吸盘锁定竖直）",
            "#14532d",
            "#dcfce7",
        )

    def _do_snap_vertical(self) -> None:
        self._ensure_locked()
        c = au.read_coords(self.mc)
        angles = au.read_angles(self.mc)
        if c is None or angles is None:
            self._post(self._set_status, "读不到当前位姿，无法摆正", "#451218", "#fecaca")
            return
        ori = [float(v) for v in au.PICK_ORI]
        seed = _clamp_angles(angles)
        z_try = [c[2], 180.0, 170.0, 160.0, 190.0, 150.0, 200.0]
        for z in z_try:
            try:
                ik = self.mc.solve_inv_kinematics([c[0], c[1], z] + ori, seed)
            except Exception:
                continue
            if isinstance(ik, (list, tuple)) and len(ik) == 6 and all(float(v) != -1 for v in ik) and _angles_within_limits(ik):
                self.mc.send_angles([float(v) for v in ik], 18, _async=True)
                self.locked_ori = ori
                self.use_locked_ori = True
                self.cmd_xyz = [c[0], c[1], z]
                self.last_cmd_time = time.time()
                self._post(self._set_status, f"吸盘已摆正竖直向下！(z={z:.1f}mm) 可用 W/S/A/D/↑/↓ 直线微调", "#14532d", "#dcfce7")
                self._post(self._log, f"一键摆正竖直完成：xy=({c[0]:.1f}, {c[1]:.1f}), z={z:.1f}")
                return
        fallback = [180.0, 0.0, 180.0]
        try:
            ik = self.mc.solve_inv_kinematics(fallback + ori, seed)
        except Exception:
            ik = None
        if isinstance(ik, (list, tuple)) and len(ik) == 6 and all(float(v) != -1 for v in ik) and _angles_within_limits(ik):
            self.mc.send_angles([float(v) for v in ik], 18, _async=True)
            self.locked_ori = ori
            self.use_locked_ori = True
            self.cmd_xyz = fallback
            self.last_cmd_time = time.time()
            self._post(self._set_status, "已移至黄板上方 (180, 0, 180) 并摆正吸盘竖直！", "#14532d", "#dcfce7")
            self._post(self._log, "当前位置过近底座，已自动移至黄板正上方并摆正竖直。")
            return
        self._post(self._set_status, "当前点无法直接摆直，请先按空格松力用手稍微移到黄板上方再按 V！", "#78350f", "#fef3c7")

    def _do_toggle_release(self) -> None:
        if not self.released:
            self.mc.release_all_servos()
            self.released = True
            self.cmd_xyz = None
            self._post(self.btn_release.configure, text="已松力！拖好后点此【上电锁住】", bg=ACCENT_RED, fg="#ffffff")
            self._post(self._set_status, "舵机已松力！请用手扶着把吸盘拎到目标正上方，再按空格或点按钮上电锁住。", "#7f1d1d", "#fecaca")
            self._post(self._log, "舵机已松力，进入手拖示教模式。")
        else:
            self._ensure_locked()
            c = au.read_coords(self.mc)
            if c is not None:
                self.cmd_xyz = [c[0], c[1], c[2]]
                self.locked_ori = [float(au.PICK_ORI[0]), float(au.PICK_ORI[1]), float(c[5])]
            self._post(self._set_status, "已重新上电锁住！建议按一下 V 摆正吸盘竖直，再用 W/S/A/D/↑/↓ 精调。", "#14532d", "#dcfce7")
            self._post(self._log, f"重新上电锁住，当前坐标 {[round(v, 1) for v in c[:3]] if c else None}")

    def _do_toggle_pump(self) -> None:
        self.pump_on = not self.pump_on
        au.set_pump(self.mc, self.pump_on)
        if self.pump_on:
            self._post(self.btn_pump.configure, text="吸泵：开 (P)", bg=ACCENT_RED, fg="#ffffff")
            self._post(self._log, "吸泵已开启（关阀吸）。")
        else:
            self._post(self.btn_pump.configure, text="吸泵：关 (P)", bg="#475569", fg="#ffffff")
            self._post(self._log, "吸泵已关闭并泄压。")

    def _do_home(self) -> None:
        self._ensure_locked()
        self.mc.send_angles([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 15, _async=True)
        self.cmd_xyz = None
        self.last_cmd_time = time.time()
        self._post(self._set_status, "正在慢速回零位站直...", "#172554", "#e0f2fe")
        self._post(self._log, "发送回零位站直指令 [0,0,0,0,0,0] (speed=15)")

    def _do_record_bin(self, bname: str) -> None:
        c = au.read_stable_coords(self.mc, settle=0.25, tol=0.6, tries=6)
        if c is None:
            self._post(self._set_status, f"记录 {bname} 失败：读不到坐标", "#451218", "#fecaca")
            return
        if not self.backed_up_bins and Path(BINS_DEFAULT_PATH).exists():
            bak = Path(str(BINS_DEFAULT_PATH) + ".bak")
            if not bak.exists():
                shutil.copy2(BINS_DEFAULT_PATH, bak)
                self._post(self._log, f"已自动备份原箱子坐标到 {bak.name}")
            self.backed_up_bins = True

        pose = {
            "x": round(float(c[0]), 2),
            "y": round(float(c[1]), 2),
            "z": round(float(c[2]), 2),
            "rx": round(float(c[3]), 2),
            "ry": round(float(c[4]), 2),
            "rz": round(float(c[5]), 2),
            "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        save_bin(bname, pose)
        msg = f"已校准并保存 {bname}: x={pose['x']}, y={pose['y']}, z={pose['z']}"
        self._post(self._refresh_bin_labels)
        self._post(self._set_status, msg, "#14532d", "#dcfce7")
        self._post(self._log, msg)

    def _do_goto_bin(self, bname: str, hold_s: float = 0.0) -> bool:
        """安全飞到指定箱子上方悬停验收（修复高空 IK 无解，自动先抬高再平移再精校）。"""
        self._ensure_locked()
        pose = load_bins().get(bname)
        if not pose:
            self._post(self._set_status, f"{bname} 还没有记录，请先对准后点【录 {bname}】", "#78350f", "#fef3c7")
            return False

        xy = (float(pose["x"]), float(pose["y"]))
        ori = [float(pose["rx"]), float(pose["ry"]), float(pose["rz"])]
        target_z = float(pose["z"])
        hover_z = max(160.0, target_z + 25.0)

        self._post(self._set_status, f"正在安全飞往 {bname} 上方验收 (xy=({xy[0]:.1f},{xy[1]:.1f}), z≈{hover_z:.0f})...", "#172554", "#e0f2fe")
        # 若当前在低处，先在当前点适度抬高防止横穿撞箱子
        cur = au.read_coords(self.mc)
        if cur is not None and cur[2] < 165.0:
            cur_high = au.approach_z(self.mc, (cur[0], cur[1]), cur[3:6], candidates=(190.0, 185.0, 180.0, 175.0, 170.0))
            if cur_high is not None and cur_high > cur[2] + 5.0:
                au.move_to(self.mc, [cur[0], cur[1], cur_high], cur[3:6], 15)

        dst_high = au.approach_z(self.mc, xy, ori, candidates=HIGH_CANDIDATES)
        if dst_high is None:
            self._post(self._set_status, f"{bname} 上方不可达，请检查坐标是否超出机械臂工作半径", "#451218", "#fecaca")
            self._post(self._log, f"[失败] {bname} 上方 IK 不可达")
            return False

        if au.move_to(self.mc, [xy[0], xy[1], dst_high], ori, 15) is None:
            self._post(self._set_status, f"移动到 {bname} 高点失败", "#451218", "#fecaca")
            return False

        au.align_z(self.mc, xy, ori, hover_z, tol=3.0, rounds=3, speed=10)
        au.align_xy(self.mc, xy, ori, speed=8, tol=0.8, rounds=3)

        actual = au.read_coords(self.mc)
        err = self.mc.get_error_information()
        if actual is not None:
            self.cmd_xyz = [actual[0], actual[1], actual[2]]
            self.locked_ori = ori
            self.last_cmd_time = time.time()
            dx, dy = actual[0] - xy[0], actual[1] - xy[1]
            msg = f"已到达 {bname} 上方悬停！XY误差=({dx:+.1f}, {dy:+.1f})mm, z={actual[2]:.1f}, err={err}"
            self._post(self._set_status, msg, "#14532d", "#dcfce7")
            self._post(self._log, msg)
        if hold_s > 0:
            time.sleep(hold_s)
            if dst_high > hover_z + 5.0:
                au.move_to(self.mc, [xy[0], xy[1], dst_high], ori, 15)
        return True

    def _do_tour_all_bins(self) -> None:
        self._post(self._log, "开始一键巡检 4 个箱子（binA -> binB -> binC -> binD，每处悬停 2.5 秒）...")
        for bname in BIN_KEYS:
            if self.closing:
                return
            self._do_goto_bin(bname, hold_s=2.5)
        self._post(self._set_status, "4 个箱子全部巡检完毕，当前安全悬停在 binD 上方！", "#14532d", "#dcfce7")
        self._post(self._log, "[完成] 4 个箱子全部巡检完毕。")

    def _do_print_pose(self) -> None:
        c = au.read_stable_coords(self.mc, settle=0.25, tol=0.6, tries=6)
        if c is None:
            self._post(self._set_status, "读不到当前坐标", "#451218", "#fecaca")
            return
        msg = f"当前法兰位姿: x={c[0]:.2f}, y={c[1]:.2f}, z={c[2]:.2f}, ori=({c[3]:.1f}, {c[4]:.1f}, {c[5]:.1f})"
        self._post(self._set_status, msg, "#172554", "#e0f2fe")
        self._post(self._log, msg)

    def _do_calibrate_aruco_tool(self) -> None:
        """结合 control/data/aruco_refs.json 和当前人工对准的二维码位姿，计算并更新 tool_xy.json。"""
        c = au.read_stable_coords(self.mc, settle=0.25, tol=0.6, tries=6)
        if c is None:
            self._post(self._set_status, "校准失败：读不到当前法兰坐标", "#451218", "#fecaca")
            return
        if not ARUCO_REFS_PATH.exists():
            self._post(self._set_status, "缺少 control/data/aruco_refs.json，请先插双目相机跑 calibrate.py", "#78350f", "#fef3c7")
            return
        refs = json.loads(ARUCO_REFS_PATH.read_text(encoding="utf-8")).get("markers", {})
        if not refs:
            self._post(self._set_status, "aruco_refs.json 中没有有效二维码参考点", "#78350f", "#fef3c7")
            return

        best = min(
            ((math.hypot(info["q"][0] - c[0], info["q"][1] - c[1]), int(mid), info["q"])
             for mid, info in refs.items()),
            key=lambda x: x[0],
        )
        dist, mid, q = best
        dx = float(q[0]) - float(c[0])
        dy = float(q[1]) - float(c[1])
        data = {
            "dx": round(dx, 2),
            "dy": round(dy, 2),
            "orientation": [round(float(v), 2) for v in c[3:6]],
            "ref": "aruco+teleop_xyz",
            "marker_id": mid,
            "note": (
                f"{time.strftime('%Y-%m-%d %H:%M')} teleop_xyz 联合标定："
                f"人工法兰({c[0]:.1f},{c[1]:.1f},{c[2]:.1f})，"
                f"ArUco id={mid} Q=({q[0]:.1f},{q[1]:.1f})，tool=Q-flange。"
            ),
        }
        if TOOL_PATH.exists():
            shutil.copy2(TOOL_PATH, str(TOOL_PATH) + ".bak")
        TOOL_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        msg = f"已更新 tool_xy.json (ArUco #{mid}, 距参考 {dist:.1f}mm): dx={dx:+.2f}, dy={dy:+.2f}mm"
        self._post(self._set_status, msg, "#14532d", "#dcfce7")
        self._post(self._log, msg + "（旧文件已备份为 tool_xy.json.bak）")

    def _on_close(self) -> None:
        self.closing = True
        try:
            with self.serial_lock:
                if self.pump_on:
                    au.set_pump(self.mc, False)
                self.mc.close()
        except Exception:
            pass
        self.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description="笛卡尔直线遥操 + 4 箱子 / 二维码一站式校准工具")
    parser.add_argument("--port", default=None, help="串口名，不填则自动识别")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--speed", type=int, default=25, help="直线移动速度，默认 25")
    args = parser.parse_args()

    port = detect_port(args.port)
    mc = open_arm_with_retry(port, args.baud)
    root = tk.Tk()
    CartesianTeleopGUI(root, mc, port, speed=args.speed)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
