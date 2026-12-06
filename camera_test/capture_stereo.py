# -*- coding: utf-8 -*-
"""双目相机抓图脚本：同时打开左右两路，保存一帧左图、右图和拼接图。

用法:
    python capture_stereo.py
    python capture_stereo.py --left-index 1 --right-index 2
    python capture_stereo.py --width 1280 --height 720   # 两路同时 720p 可能带宽不足
    python capture_stereo.py --out snapshots

说明:
    - 在这台机器上，OpenCV 的相机索引 0 是笔记本内置相机，1 和 2 是双目左右两路。
    - 默认 640x480，两路可同时约 30 fps；单路可到 1280x720 / 1920x1080，
      但两路同时高分辨率会因 USB 带宽失败（720p 时第二路打不开）。
    - 索引可能随 USB 插拔/重启变化，用 --left-index / --right-index 指定。
"""

import argparse
import os
import time

import cv2


def open_cam(index, backend_name, width, height):
    backend_map = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
    if backend_name in backend_map:
        backends = [backend_map[backend_name]]
    else:
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF]

    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        if width and height:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        frame = None
        for _ in range(12):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
                break
            time.sleep(0.05)
        if frame is not None:
            return cap, frame
        cap.release()
    return None, None


def main():
    parser = argparse.ArgumentParser(description="双目相机抓图")
    parser.add_argument("--left-index", type=int, default=1, help="左相机索引，默认 1")
    parser.add_argument("--right-index", type=int, default=2, help="右相机索引，默认 2")
    parser.add_argument("--backend", choices=["dshow", "msmf", "auto"], default="dshow",
                        help="OpenCV 后端，默认 dshow")
    parser.add_argument("--width", type=int, default=640, help="请求宽度，默认 640")
    parser.add_argument("--height", type=int, default=480, help="请求高度，默认 480")
    parser.add_argument("--out", default="snapshots", help="保存目录，默认 snapshots")
    parser.add_argument("--warmup", type=int, default=15, help="预热帧数，默认 15")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    capL, frameL = open_cam(args.left_index, args.backend, args.width, args.height)
    capR, frameR = open_cam(args.right_index, args.backend, args.width, args.height)
    if capL is None or capR is None:
        print(f"[X] 打开失败: left={args.left_index} right={args.right_index}")
        print("    检查相机是否被其它程序占用，或换 --left-index/--right-index。")
        if capL is not None:
            capL.release()
        if capR is not None:
            capR.release()
        return 1

    try:
        print(f"[OK] 左相机 index={args.left_index}, 右相机 index={args.right_index}")
        # 预热并测量同时读取的帧率
        for _ in range(max(0, args.warmup)):
            capL.read()
            capR.read()
            time.sleep(0.02)

        t0 = time.time()
        n = 0
        while time.time() - t0 < 1.0:
            okL, fL = capL.read()
            okR, fR = capR.read()
            if okL and okR:
                frameL, frameR = fL, fR
                n += 1
        fps = n / (time.time() - t0)

        hL, wL = frameL.shape[:2]
        hR, wR = frameR.shape[:2]
        print(f"[OK] 左图 {wL}x{hL}，右图 {wR}x{hR}，同时读取约 {fps:.1f} fps")

        stamp = time.strftime("%Y%m%d_%H%M%S")
        left_path = os.path.join(args.out, f"left_{stamp}.png")
        right_path = os.path.join(args.out, f"right_{stamp}.png")
        pair_path = os.path.join(args.out, f"pair_{stamp}.png")

        cv2.imwrite(left_path, frameL)
        cv2.imwrite(right_path, frameR)

        pair = cv2.hconcat([frameL, frameR])
        cv2.putText(pair, "LEFT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(pair, "RIGHT", (wL + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imwrite(pair_path, pair)

        print(f"[OK] 已保存:\n     {left_path}\n     {right_path}\n     {pair_path}")
        return 0
    finally:
        capL.release()
        capR.release()


if __name__ == "__main__":
    raise SystemExit(main())
