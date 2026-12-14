"""Detect printed square block faces in one original BGR camera frame."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_profile(view="A", path=None):
    with open(path or Path(__file__).with_name("blocks.json"), encoding="utf-8") as f:
        return json.load(f)[view]


def _edge_scores(rotated):
    # Edge orientation matters: printed textures alone rarely form four long sides.
    dx = np.abs(cv2.Sobel(rotated, cv2.CV_32F, 1, 0, ksize=3))
    dy = np.abs(cv2.Sobel(rotated, cv2.CV_32F, 0, 1, ksize=3))
    vertical = np.clip((dx - 0.4 * dy - 15) / 90, 0, 1)
    horizontal = np.clip((dy - 0.4 * dx - 15) / 90, 0, 1)
    vertical = cv2.dilate(vertical, np.ones((1, 3), np.uint8))
    horizontal = cv2.dilate(horizontal, np.ones((3, 1), np.uint8))
    return vertical, horizontal


def _square_peaks(vertical, horizontal, radius, threshold):
    # A radius r implies a 2r x 2r face. Ignore the very ends of each edge.
    span = 2 * radius - 3
    v = cv2.blur(vertical, (1, span))
    h = cv2.blur(horizontal, (span, 1))
    r = radius
    left, right = v[r:-r, :-2*r], v[r:-r, 2*r:]
    top, bottom = h[:-2*r, r:-r], h[2*r:, r:-r]
    weakest = np.minimum(np.minimum(left, right), np.minimum(top, bottom))
    scores = 0.5 * weakest + 0.125 * (left + right + top + bottom)
    maxima = cv2.dilate(scores, np.ones((7, 7), np.uint8))
    ys, xs = np.where((scores >= threshold) & (scores == maxima))
    # Flat-topped maxima can have several pixels; final NMS merges them.
    return zip(xs + r, ys + r, scores[ys, xs])


def detect(frame_bgr, profile, *, camera_id, frame_id):
    """Return dicts for one frame. crop is PIL RGB; bbox is full-frame XYXY (exclusive end)."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
        raise ValueError("Expected an H x W x 3 uint8 BGR frame")
    height, width = frame_bgr.shape[:2]
    roi = np.asarray(profile["roi"], np.float32) * [width - 1, height - 1]
    if (roi.ndim != 2 or roi.shape[1] != 2 or len(roi) < 3
            or not np.isfinite(roi).all() or np.any(roi < 0)
            or np.any(roi > [width - 1, height - 1])):
        raise ValueError("roi must contain normalized [x, y] points within the image")
    roi = roi.astype(np.float32)
    side = float(profile["side_fraction"]) * width
    threshold = float(profile["min_score"])
    if not (8 <= side <= min(width, height)) or not (0 < threshold <= 1):
        raise ValueError("Check side_fraction and min_score in the camera profile")
    radii = tuple(int(v) for v in profile.get("radii", (13, 14, 15)))
    pad = int(np.ceil(side * max(0.8, max(radii) / 14.0 * 0.8)))
    x, y, w, h = cv2.boundingRect(roi)
    x0, y0 = max(0, x-pad), max(0, y-pad)
    patch = frame_bgr[y0:min(height, y+h+pad), x0:min(width, x+w+pad)]
    # Search at about 28 pixels per face; crop from the original frame afterwards.
    scale = 28.0 / side
    gray = cv2.cvtColor(cv2.resize(patch, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    # Pixel-centre mapping for OpenCV resize with explicit fx and fy.
    def original(points):
        return (points + 0.5) / scale - 0.5 + [x0, y0]

    ph, pw = gray.shape
    proposals = []
    step = int(profile.get("angle_step", 10))
    for angle in range(-40, 46, step):
        matrix = cv2.getRotationMatrix2D((pw/2, ph/2), angle, 1)
        rw, rh = np.ceil(np.abs(matrix[:, :2]) @ [pw, ph]).astype(int)
        matrix[:, 2] += [(rw-pw)/2, (rh-ph)/2]
        rotated = cv2.warpAffine(gray, matrix, (int(rw), int(rh)), borderMode=cv2.BORDER_REPLICATE)
        v, h_edge = _edge_scores(rotated)
        inverse = cv2.invertAffineTransform(matrix)
        for r in radii:
            if min(rw, rh) <= 2*r:
                continue
            for cx, cy, score in _square_peaks(v, h_edge, r, threshold):
                corners = np.float32([[cx-r, cy-r], [cx+r, cy-r],
                                      [cx+r, cy+r], [cx-r, cy+r]])
                quad = original(corners @ inverse[:, :2].T + inverse[:, 2]).astype(np.float32)
                center = quad.mean(axis=0)
                if cv2.pointPolygonTest(roi, tuple(map(float, center)), False) < 0:
                    continue
                if np.any(quad < 0) or np.any(quad > [width-1, height-1]):
                    continue
                proposals.append((float(score), quad, center))

    candidates = []
    centers = []
    for score, quad, center in sorted(proposals, key=lambda p: -p[0]):
        if any(np.linalg.norm(center - other) < 0.73 * side for other in centers):
            continue
        pixels = max(2, round(float(np.linalg.norm(quad[1] - quad[0]))))
        dst = np.float32([[0, 0], [pixels-1, 0], [pixels-1, pixels-1], [0, pixels-1]])
        crop = cv2.warpPerspective(frame_bgr, cv2.getPerspectiveTransform(quad, dst),
                                   (pixels, pixels))
        # Smooth shadows framed by nearby blocks can look like another square.
        thumb = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
        inside = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)[5:-5, 5:-5].astype(np.float32)
        texture = (np.abs(np.diff(inside)).mean() + np.abs(np.diff(inside, axis=0)).mean()) / 2
        if texture < profile.get("min_texture", 3.5):
            continue
        centers.append(center)
        left, top = np.floor(quad.min(axis=0)).astype(int).tolist()
        right, bottom = (np.floor(quad.max(axis=0)).astype(int) + 1).tolist()
        candidates.append(dict(camera_id=camera_id, frame_id=frame_id,
                               bbox=(left, top, right, bottom),
                               center_px=tuple(np.rint(center).astype(int).tolist()),
                               quad_px=np.rint(quad).astype(int).tolist(), score=score,
                               crop=Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
    candidates.sort(key=lambda c: c["center_px"])
    for i, candidate in enumerate(candidates):
        candidate["id"] = i
    return candidates


def clip_views(candidate):
    """同一候选的四个朝向，匹配时按原候选聚合相似度。"""
    crop = candidate["crop"]
    return [crop, crop.transpose(Image.Transpose.ROTATE_90),
            crop.transpose(Image.Transpose.ROTATE_180),
            crop.transpose(Image.Transpose.ROTATE_270)]
