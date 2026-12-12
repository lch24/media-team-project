"""Run from the repository root with python -m vision.demo --help."""
import argparse
import json
from pathlib import Path
import tempfile
from time import perf_counter

import cv2
import numpy as np

from .blocks import detect, load_profile


def annotate(frame, candidates, profile, elapsed):
    view = frame.copy()
    height, width = view.shape[:2]
    roi = np.asarray(profile["roi"]) * [width - 1, height - 1]
    cv2.polylines(view, [np.rint(roi).astype(np.int32)], True, (255, 200, 0), 2)
    for c in candidates:
        cv2.polylines(view, [np.array(c["quad_px"], np.int32)], True, (40, 220, 50), 3)
        x, y = c["center_px"]
        cv2.drawMarker(view, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(view, str(c["id"]), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 200), 2, cv2.LINE_AA)
    cv2.putText(view, f"{len(candidates)} blocks   detect {elapsed:.0f} ms", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 200, 40), 2, cv2.LINE_AA)
    return view


def export(out, preview, candidates, camera_id, frame_id):
    out.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f"frame_{frame_id:06d}_", dir=out))
    if not cv2.imwrite(str(folder / "preview.jpg"), preview):
        raise OSError(f"Could not save preview to {folder}")
    rows = []
    for candidate in candidates:
        row = {k: v for k, v in candidate.items() if k != "crop"}
        row["crop_file"] = f'crop_{row["id"]}.png'
        candidate["crop"].save(folder / row["crop_file"])
        rows.append(row)
    packet = dict(camera_id=camera_id, frame_id=frame_id,
                  frame_size=list(preview.shape[1::-1]), candidates=rows)
    (folder / "candidates.json").write_text(json.dumps(packet, indent=2), encoding="utf-8")
    print(folder)


def main():
    p = argparse.ArgumentParser(description="实时提取方块顶面，按 S 保存当前帧，Q 退出")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--camera", type=int)
    p.add_argument("--view", default="A", help="配置文件里的视角名")
    p.add_argument("--config", type=Path, help="默认使用同目录的 blocks.json")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--out", type=Path, default=Path("vision_out"))
    args = p.parse_args()
    profile = load_profile(args.view, args.config)
    camera_id = args.view
    if args.image is not None:
        frame = cv2.imread(str(args.image))
        if frame is None:
            p.error(f"无法读取图片 {args.image}")
        start = perf_counter()
        rows = detect(frame, profile, camera_id=camera_id, frame_id=0)
        elapsed = (perf_counter() - start) * 1000
        export(args.out, annotate(frame, rows, profile, elapsed), rows, camera_id, 0)
        print(f"{len(rows)} candidates, {elapsed:.1f} ms")
        return

    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            p.error(f"无法打开相机 {args.camera}，请检查设备号和相机权限")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        frame_id = 0
        cv2.namedWindow("blocks", cv2.WINDOW_NORMAL)
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"相机 {args.camera} 读帧失败")
            if frame_id == 0:
                print(f"采集画幅 {frame.shape[1]} x {frame.shape[0]}, 视角 {camera_id}")
            start = perf_counter()
            rows = detect(frame, profile, camera_id=camera_id, frame_id=frame_id)
            elapsed = (perf_counter() - start) * 1000
            view = annotate(frame, rows, profile, elapsed)
            cv2.imshow("blocks", view)
            key = cv2.waitKey(1) & 0xff
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")):
                export(args.out, view, rows, camera_id, frame_id)
            frame_id += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
