# -*- coding: utf-8 -*-
"""查看 UVC 相机的实际分辨率、FPS 和视野。

按键:
    1-6     切换分辨率（1920x1080 / 1280x720 / 1024x768 / 800x600 / 640x480 / 320x240）
    z       尝试把 CAP_PROP_ZOOM 设为最小值（有些相机支持，多数不支持）
    s       保存当前画面到 data/
    Esc/q   退出

用法:
    python camera_view.py --cam 0
    python camera_view.py --cam 1
"""

import argparse
import os
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
RESOLUTIONS = [
    (1920, 1080),
    (1280, 720),
    (1024, 768),
    (800, 600),
    (640, 480),
    (320, 240),
]


def open_camera(index, width, height):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(20):
        cap.read()
        time.sleep(0.02)
    return cap


def save_png(path, frame):
    ok, buf = cv2.imencode(".png", frame)
    if ok:
        buf.tofile(path)


def main():
    parser = argparse.ArgumentParser(description="查看相机实际分辨率和视野")
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    current = 0
    for i, (w, h) in enumerate(RESOLUTIONS):
        if (w, h) == (args.width, args.height):
            current = i

    cap = open_camera(args.cam, args.width, args.height)
    if cap is None:
        print(f"[X] 打不开相机 index={args.cam}")
        return 2

    os.makedirs(DATA_DIR, exist_ok=True)
    win = f"camera {args.cam}"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    print("按键: 1-6 切换分辨率, z 尝试 zoom 最小, s 保存, Esc 退出")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = None
            aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)

            if frame is not None:
                cv2.putText(
                    frame,
                    f"{aw}x{ah}  fps={fps:.1f}  [1-6] res  z zoom  s save  Esc",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
                cv2.imshow(win, frame)
            else:
                print("[!] 读不到画面")

            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                break
            if ord("1") <= key <= ord("6"):
                idx = key - ord("1")
                if idx < len(RESOLUTIONS):
                    w, h = RESOLUTIONS[idx]
                    print(f"[..] 尝试 {w}x{h}")
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                    for _ in range(10):
                        cap.read()
                        time.sleep(0.03)
                    print(f"    实际 {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
            if key == ord("z"):
                try:
                    cap.set(cv2.CAP_PROP_ZOOM, 0)
                    print("[..] 已尝试 CAP_PROP_ZOOM=0（相机不支持时会忽略）")
                except Exception as e:
                    print(f"[!] zoom 设置失败: {e}")
            if key == ord("s") and frame is not None:
                path = os.path.join(DATA_DIR,
                                    f"camera_cam{args.cam}_{aw}x{ah}.png")
                save_png(path, frame)
                print(f"[OK] 保存 {path}")
    finally:
        cv2.destroyAllWindows()
        cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
