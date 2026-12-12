"""Evaluate the sample views with approximate, manually marked top-face boxes."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
from .blocks import detect, load_profile


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - w*h
    return w*h / union


def main():
    p = argparse.ArgumentParser(description="前 3 组双视角照片，按 IoU >= 0.5 一对一匹配")
    p.add_argument("--pictures", type=Path, default=Path("pictures"))
    args = p.parse_args()
    labels = json.loads(Path(__file__).with_name("sample_boxes.json").read_text())
    times = []
    hits = predictions = targets = 0
    for name, boxes in labels.items():
        frame = cv2.imread(str(args.pictures / name))
        if frame is None:
            p.error(f"读不到 {args.pictures / name}")
        camera = Path(name).stem[-1]
        profile = load_profile(camera)
        start = perf_counter()
        rows = detect(frame, profile, camera_id=camera, frame_id=0)
        times.append(1000 * (perf_counter() - start))
        pairs = sorted(((iou(c["bbox"], b), i, j) for i, c in enumerate(rows)
                        for j, b in enumerate(boxes)), reverse=True)
        used, matched = set(), set()
        for overlap, i, j in pairs:
            if overlap < 0.5:
                break
            if i not in used and j not in matched:
                used.add(i)
                matched.add(j)
        print(f"{name}: TP={len(used)} FP={len(rows)-len(used)} "
              f"FN={len(boxes)-len(used)} detect={times[-1]:.1f} ms")
        hits += len(used)
        targets += len(boxes)
        predictions += len(rows)
    print(f"recall={hits}/{targets}, precision={hits}/{predictions}, "
          f"median detect={median(times):.1f} ms")


if __name__ == "__main__":
    main()
