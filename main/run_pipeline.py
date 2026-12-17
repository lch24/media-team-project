# -*- coding: utf-8 -*-
"""双相机前端联调：抓拍 -> 分割 -> 终端指令 -> CLIP -> 像素坐标/3D 交接。

当前阶段不动机器人。CLIP 选中后：
  1. 两幅画面里高亮对应物块，画出中心像素坐标和候选裁剪图；
  2. 终端打印两路像素坐标；
  3. 调用 control/ 的标定模型三角化，打印三维点 Q 和射线间隔；
  4. 把交接数据写入 main/last_target.json。

用法（在 team 目录下）：
    conda activate media-cog
    python main/run_pipeline.py
"""

import json
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONTROL_DIR = ROOT / "control"
for _path in (str(ROOT), str(CONTROL_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import arm_util as au
from bins import load_bins, parse_command
from calibration import CameraModel
from clip_match import ClipMatcher
from stereo import triangulate
from vision.blocks import detect, load_profile

HERE = Path(__file__).resolve().parent
WINDOW = "front-end: cam0 | cam1"
VIEWS = ("cam0", "cam1")
REASONS = {
    "low_score": "匹配分过低",
    "ambiguous": "候选太接近，无法确定",
    "color_conflict": "颜色复核不通过",
    "unsafe_prompt": "指令被安全规则拒绝",
    "invalid_prompt": "指令无法解析",
    "unsupported_prompt": "词表外的中文类别",
    "no_candidates": "该画面没有候选物块",
}


def load_config():
    return json.loads((HERE / "config.json").read_text(encoding="utf-8"))


class App:
    def __init__(self, cfg):
        self.cfg = cfg
        self.width = int(cfg["width"])
        self.height = int(cfg["height"])
        self.profiles = {v: load_profile(v, HERE / cfg["profiles"]) for v in VIEWS}
        self.caps = []
        self.frames = [None, None]
        self.cands = [[], []]
        self.results = [None, None]
        self.frame_id = 0
        self.status = "starting"
        self.commands = queue.Queue()
        self.active_bin = None

    # ---------- 采集与分割 ----------
    def open_cameras(self):
        indices = self.cfg.get("camera_indices")
        if not indices:
            from camera_select import resolve_camera_indices
            indices = resolve_camera_indices(fallback=(0, 1), log=print)
        self.camera_indices = [int(index) for index in indices]
        for index in self.camera_indices:
            cap = au.open_camera(int(index), self.width, self.height)
            if cap is None:
                raise RuntimeError(f"无法打开相机 {index}")
            self.caps.append(cap)

    def capture(self):
        self.frames = au.fresh_frames(self.caps, flush=5)
        for i, frame in enumerate(self.frames):
            if frame is None:
                raise RuntimeError(f"相机 {VIEWS[i]} 读帧失败")
        self.frame_id += 1
        self.cands = [
            detect(self.frames[i], self.profiles[VIEWS[i]],
                   camera_id=VIEWS[i], frame_id=self.frame_id)
            for i in range(2)
        ]
        self.results = [None, None]
        self.active_bin = None
        self.status = (f"frame {self.frame_id}: "
                       f"cam0 {len(self.cands[0])} blocks, cam1 {len(self.cands[1])} blocks")
        self.print_candidates()

    def print_candidates(self):
        for i, view in enumerate(VIEWS):
            print(f"[分割] {view} 候选 {len(self.cands[i])} 个")
            for c in self.cands[i]:
                print(f"       id={c['id']}  center={c['center_px']}  "
                      f"bbox={c['bbox']}  score={c['score']:.2f}")

    # ---------- CLIP 选择 ----------
    def handle_command(self, text, matcher):
        object_text, bin_name = parse_command(text)
        if not object_text:
            print("[指令] 没有识别到物体描述，示例: put the dog into binA")
            return
        self.active_bin = None
        if bin_name:
            pose = load_bins().get(bin_name)
            if pose is None:
                print(f"[指令] 目标 {bin_name} 还没有记录"
                      f"（先运行 python control/record_bins.py）")
                self.active_bin = (bin_name, None)
            else:
                print(f"[指令] 物体='{object_text}'  目标={bin_name}  "
                      f"记录法兰=({pose['x']:.1f},{pose['y']:.1f})")
                self.active_bin = (bin_name, pose)
        else:
            print(f"[指令] 物体='{object_text}'（没有指定 bin）")

        self.results = [matcher.match(self.cands[i], object_text) for i in range(2)]
        for i, result in enumerate(self.results):
            view = VIEWS[i]
            if result["matched"]:
                margin = result["margin"]
                margin_text = f"{margin:.3f}" if margin is not None else "n/a"
                print(f"[CLIP] {view}: 选中 id={result['target_id']}  "
                      f"label={result['label']}  score={result['score']:.3f}  "
                      f"margin={margin_text}  center={result['center_px']}")
            else:
                print(f"[CLIP] {view}: 未选中  reason={result['reason']}"
                      f"（{REASONS.get(result['reason'], result['reason'])}）")
        if all(r is not None and r["matched"] for r in self.results):
            self.send_to_control()
        else:
            self.status = "no target in both views; try another description or press r"

    def send_to_control(self):
        """把两路像素坐标交给控制层：三角化 + 写入 last_target.json。"""
        r0, r1 = self.results
        p0 = [int(v) for v in r0["center_px"]]
        p1 = [int(v) for v in r1["center_px"]]
        try:
            q, gap, angle = triangulate(MODELS[0], p0, MODELS[1], p1)
        except ValueError as exc:
            print(f"[控制] 三角化失败：{exc}")
            self.status = f"triangulation failed: {exc}"
            return
        consistent = gap <= float(self.cfg["max_ray_gap_mm"])
        bin_info = None
        if self.active_bin is not None:
            name, pose = self.active_bin
            if pose is None:
                bin_info = {"name": name, "flange_xy": None, "recorded": None}
            else:
                bin_info = {
                    "name": name,
                    "flange_xy": [round(float(pose["x"]), 2),
                                  round(float(pose["y"]), 2)],
                    "recorded": pose.get("recorded"),
                }
        record = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "label": r0["label"],
            "score": round(float(r0["score"]), 4),
            "pixels": {"cam0": p0, "cam1": p1},
            "flange_xyz_mm": [round(float(v), 2) for v in q],
            "ray_gap_mm": round(float(gap), 2),
            "ray_angle_deg": round(float(angle), 2),
            "consistent": bool(consistent),
            "bin": bin_info,
        }
        (HERE / self.cfg["output"]).write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[控制] 像素 cam0={tuple(p0)}  cam1={tuple(p1)}")
        print(f"[控制] Q=({q[0]:.1f}, {q[1]:.1f}, {q[2]:.1f}) mm  "
              f"ray_gap={gap:.2f} mm  ray_angle={angle:.1f}°  "
              f"{'一致' if consistent else '警告：两路可能不是同一物块'}")
        if bin_info is not None:
            if bin_info["flange_xy"] is None:
                print(f"[控制] 目标 {bin_info['name']} 还没有记录位置")
            else:
                print(f"[控制] 目标 {bin_info['name']} 法兰位置="
                      f"({bin_info['flange_xy'][0]:.1f},"
                      f"{bin_info['flange_xy'][1]:.1f})")
        status = (f"target '{r0['label']}'  cam0 {tuple(p0)}  cam1 {tuple(p1)}  "
                  f"Q=({q[0]:.1f},{q[1]:.1f},{q[2]:.1f})  gap={gap:.1f}mm")
        if bin_info is not None:
            if bin_info["flange_xy"] is None:
                status += f"  -> {bin_info['name']} not recorded"
            else:
                status += (f"  -> {bin_info['name']} "
                           f"({bin_info['flange_xy'][0]:.0f},"
                           f"{bin_info['flange_xy'][1]:.0f})")
        self.status = status

    # ---------- 显示 ----------
    def render(self):
        left = self.draw_view(0, "cam0")
        right = self.draw_view(1, "cam1")
        canvas = np.hstack([left, right])
        cv2.line(canvas, (self.width, 0), (self.width, canvas.shape[0]), (70, 70, 70), 1)
        bar = np.full((34, canvas.shape[1], 3), 28, np.uint8)
        cv2.putText(bar, self.status[:150], (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (235, 235, 235), 1, cv2.LINE_AA)
        return np.vstack([canvas, bar])

    def draw_view(self, i, title):
        frame = self.frames[i]
        view = frame.copy()
        width = view.shape[1]
        result = self.results[i]
        selected_id = result["target_id"] if result is not None and result["matched"] else None

        for cand in self.cands[i]:
            quad = np.asarray(cand["quad_px"], np.int32)
            selected = cand["id"] == selected_id
            color = (40, 220, 60) if selected else (110, 160, 110)
            cv2.polylines(view, [quad], True, color, 3 if selected else 1)
            x, y = cand["center_px"]
            cv2.drawMarker(view, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
            cv2.putText(view, str(cand["id"]), (x + 7, y - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
            if selected:
                cv2.putText(view, f"({x},{y})", (x + 7, y + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 220, 60), 2, cv2.LINE_AA)

        if selected_id is not None:
            cand = next((c for c in self.cands[i] if c["id"] == selected_id), None)
            if cand is not None:
                crop = cv2.cvtColor(np.asarray(cand["crop"].convert("RGB")), cv2.COLOR_RGB2BGR)
                crop = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)
                x0, y0 = width - 124, 36
                view[y0:y0 + 112, x0:x0 + 112] = crop
                cv2.rectangle(view, (x0 - 2, y0 - 2), (x0 + 114, y0 + 114), (40, 220, 60), 2)
                cv2.putText(view, f"{result['label']} {result['score']:.3f}",
                            (x0 - 2, y0 + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (40, 220, 60), 1, cv2.LINE_AA)

        cv2.rectangle(view, (0, 0), (width, 27), (28, 28, 28), -1)
        cv2.putText(view, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return view


def read_commands(commands):
    while True:
        try:
            line = input()
        except EOFError:
            commands.put("q")
            return
        commands.put(line)


def main():
    cfg = load_config()
    app = App(cfg)
    app.open_cameras()
    app.capture()

    print("正在加载 CLIP 模型（首次运行会下载约 338 MiB 权重）...")
    matcher = ClipMatcher(config=HERE / cfg["clip_config"])
    matcher.warmup()
    print(f"CLIP 就绪，设备 {matcher.encoder.device}")
    print("输入英文指令（例如 dog / hamburger / blue sneaker），"
          "r 重新抓拍，q 退出。")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1290, 530)
    threading.Thread(target=read_commands, args=(app.commands,), daemon=True).start()

    print("\n指令> ", end="", flush=True)
    while True:
        cv2.imshow(WINDOW, app.render())
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        try:
            text = app.commands.get_nowait().strip()
        except queue.Empty:
            continue
        if text.lower() in ("q", "quit", "exit"):
            break
        if not text:
            print("指令> ", end="", flush=True)
            continue
        if text.lower() in ("r", "recapture"):
            app.capture()
        else:
            app.handle_command(text, matcher)
            print()
        print("指令> ", end="", flush=True)

    cv2.destroyAllWindows()
    for cap in app.caps:
        cap.release()
    print("\n已退出。")


# 标定模型与控制层共用；相机标定文件缺失时在启动阶段直接报错。
MODELS = [CameraModel.load(CONTROL_DIR / "data" / f"dual_cam{i}.json") for i in (0, 1)]


if __name__ == "__main__":
    main()
