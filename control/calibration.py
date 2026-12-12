# -*- coding: utf-8 -*-
"""像素坐标 -> 机械臂坐标的标定与映射。

模型假设
--------
1. 相机固定，光轴近似垂直向下（俯视桌面）。
2. 标定过程中机械臂末端姿态固定，且吸盘朝下。
3. 末端 5x5 蓝色 LED 点阵的中心在 XY 上与吸盘近似重合。

标定数据
--------
每个点包含机械臂 TCP 坐标 (x, y, z) 和 LED 中心像素 (u, v)。

模型
----
1. 估计相机主点 c=(cx, cy) 和相机高度 H（相对机械臂 z=0 平面）。
2. 把不同高度的像素换算到参考平面 z_ref：
       p_ref = c + (p - c) * (H - z) / (H - z_ref)
3. 在 z_ref 平面上用单应矩阵 M 把 p_ref 映射到机械臂 XY。
4. 对目标平面 z_target（桌面/物块顶面）：
       p_ref = c + (p - c) * (H - z_target) / (H - z_ref)
       (x, y) = M * p_ref

注意：z_target 是目标点在机械臂基座坐标系下的高度（mm）。
"""

import json
import time

import cv2
import numpy as np

ARUCO_DICT = "DICT_6X6_50"
DEFAULT_CAMERA_INDEX = 1
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
MODEL_VERSION = 1


# ------------------------------------------------------------------ 视觉检测
def detect_led_center(frame, min_area=2500, min_v=160, margin=4):
    """检测末端 5x5 蓝色 LED 点阵的中心。

    返回 dict: u, v, area, bbox, vmean；找不到返回 None。
    只接受完整出现在画面内、亮度足够的蓝色块，避免误检蓝色收纳筐。
    """
    if frame is None:
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (80, 110, 140), (145, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    h, w = frame.shape[:2]

    best = None
    for i in range(1, n):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if area < min_area:
            continue
        if x <= margin or y <= margin or x + bw >= w - margin or y + bh >= h - margin:
            continue
        if not (0.45 <= bw / max(bh, 1) <= 1.8):
            continue
        vals = hsv[:, :, 2][labels == i]
        vmean = float(vals.mean()) if vals.size else 0.0
        if vmean < min_v:
            continue
        score = area * (vmean / 255.0)
        if best is None or score > best["score"]:
            best = {
                "u": float(cents[i][0]),
                "v": float(cents[i][1]),
                "area": area,
                "bbox": [x, y, bw, bh],
                "vmean": vmean,
                "score": score,
            }
    return best


def detect_aruco_markers(frame, dict_name=ARUCO_DICT):
    """检测画面中的 ArUco 标记，返回 [{id, center:[u,v], corners:...}]。"""
    if frame is None:
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return []
    ids = np.asarray(ids).ravel()
    markers = []
    for i, c in enumerate(corners):
        pts = c.reshape(-1, 2).astype(float)
        markers.append({
            "id": int(ids[i]),
            "center": pts.mean(axis=0).tolist(),
            "corners": pts.tolist(),
        })
    return markers


# ------------------------------------------------------------------ 拟合
def _points_array(points):
    arr = []
    for p in points:
        if all(k in p for k in ("x", "y", "z", "u", "v")):
            arr.append([p["x"], p["y"], p["z"], p["u"], p["v"]])
    return np.asarray(arr, dtype=np.float64)


def _fit_at_params(arr, cx, cy, H, z_ref, ransac=False):
    """在给定相机参数下，把点换算到 z_ref 平面并拟合单应矩阵。"""
    c = np.array([cx, cy], dtype=np.float64)
    scale = (H - arr[:, 2]) / (H - z_ref)
    p_ref = c + (arr[:, 3:5] - c) * scale[:, None]
    dst = arr[:, 0:2]
    src = p_ref.reshape(-1, 1, 2)
    dst_pts = dst.reshape(-1, 1, 2)
    if ransac:
        M, mask = cv2.findHomography(src, dst_pts, cv2.RANSAC, 3.0, maxIters=3000)
    else:
        M, mask = cv2.findHomography(src, dst_pts, 0)
        mask = np.ones((len(arr), 1), dtype=np.uint8)
    if M is None:
        return None
    pred = cv2.perspectiveTransform(src, M).reshape(-1, 2)
    err = np.linalg.norm(pred - dst, axis=1)
    return M, err, mask.ravel().astype(bool), p_ref


def _leave_one_out(arr, cx, cy, H, z_ref):
    errors = []
    for i in range(len(arr)):
        keep = np.ones(len(arr), dtype=bool)
        keep[i] = False
        if keep.sum() < 6:
            continue
        r = _fit_at_params(arr[keep], cx, cy, H, z_ref, ransac=False)
        if r is None:
            continue
        M = r[0]
        p = arr[i]
        scale = (H - p[2]) / (H - z_ref)
        c = np.array([cx, cy], dtype=np.float64)
        p_ref = c + (p[3:5] - c) * scale
        q = cv2.perspectiveTransform(p_ref.reshape(1, 1, 2), M).reshape(2)
        errors.append(float(np.linalg.norm(q - p[0:2])))
    return errors


def fit_camera_model(points, image_width=DEFAULT_WIDTH, image_height=DEFAULT_HEIGHT,
                     z_ref=None, search=True, verbose=False,
                     h_range=(200.0, 450.0)):
    """用标定点拟合带高度修正的相机模型。

    h_range 是相机高度的物理范围（相对机械臂 z=0 平面，mm）。
    本机相机装在桌面上方约 0.2~0.45m，限制它可避免 z 跨度不足时
    拟合出 H=600mm 之类的伪解。

    返回 dict，可直接传给 CameraModel.from_dict。
    """
    arr = _points_array(points)
    if len(arr) < 6:
        raise ValueError("至少需要 6 个有效标定点，当前只有 %d 个" % len(arr))

    zs = arr[:, 2]
    if z_ref is None:
        z_ref = float(np.median(zs))
    z_ref = float(z_ref)
    if z_ref <= zs.max():
        # 参考平面可以低于最高点；只要 H 足够大即可。这里只做提示。
        pass
    if z_ref >= zs.max() + 200:
        raise ValueError("z_ref 不合理，请检查数据")

    cx0, cy0 = image_width / 2.0, image_height / 2.0
    h_min, h_max = float(h_range[0]), float(h_range[1])
    if h_max <= h_min:
        raise ValueError("h_range 无效")
    best = None

    if search:
        cx_vals = np.arange(cx0 - 200, cx0 + 201, 20)
        cy_vals = np.arange(cy0 - 180, cy0 + 181, 20)
        H_vals = np.arange(max(zs.max() + 40.0, h_min), h_max + 1e-9, 20.0)
        for cx in cx_vals:
            for cy in cy_vals:
                for H in H_vals:
                    if H <= zs.max() + 20:
                        continue
                    r = _fit_at_params(arr, cx, cy, H, z_ref)
                    if r is None:
                        continue
                    _, err, _, _ = r
                    # 用中位数抵抗少量误检点
                    score = float(np.median(err))
                    if best is None or score < best[0]:
                        best = (score, float(cx), float(cy), float(H))

        if best is not None:
            _, bcx, bcy, bH = best
            for cx in np.arange(bcx - 20, bcx + 20.01, 5):
                for cy in np.arange(bcy - 20, bcy + 20.01, 5):
                    for H in np.arange(bH - 20, bH + 20.01, 5):
                        if H <= zs.max() + 20:
                            continue
                        if H < h_min or H > h_max:
                            continue
                        r = _fit_at_params(arr, cx, cy, H, z_ref)
                        if r is None:
                            continue
                        _, err, _, _ = r
                        score = float(np.median(err))
                        if score < best[0]:
                            best = (score, float(cx), float(cy), float(H))
    else:
        H = max(zs.max() + 150.0, 350.0)
        r = _fit_at_params(arr, cx0, cy0, H, z_ref)
        if r is None:
            raise ValueError("单应矩阵拟合失败")
        _, err, _, _ = r
        best = (float(np.median(err)), cx0, cy0, H)

    if best is None:
        raise ValueError("相机参数搜索失败，请检查标定点")

    _, cx, cy, H = best
    # 用 RANSAC 做最终拟合，去掉明显误检点
    r = _fit_at_params(arr, cx, cy, H, z_ref, ransac=True)
    if r is None:
        r = _fit_at_params(arr, cx, cy, H, z_ref, ransac=False)
    M, err, inliers, _ = r

    if inliers.sum() < 6:
        # RANSAC 认为内点太少，退回最小二乘
        r = _fit_at_params(arr, cx, cy, H, z_ref, ransac=False)
        M, err, inliers, _ = r

    outlier_idx = np.where(~inliers)[0].tolist()
    err_in = err[inliers]
    loo = _leave_one_out(arr, cx, cy, H, z_ref)

    result = {
        "version": MODEL_VERSION,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cx": float(cx),
        "cy": float(cy),
        "H": float(H),
        "z_ref": float(z_ref),
        "homography": M.tolist(),
        "image_width": int(image_width),
        "image_height": int(image_height),
        "points_count": int(len(arr)),
        "inliers_count": int(inliers.sum()),
        "outlier_indices": outlier_idx,
        "residual_mean_mm": float(err_in.mean()) if len(err_in) else float("nan"),
        "residual_max_mm": float(err_in.max()) if len(err_in) else float("nan"),
        "loo_mean_mm": float(np.mean(loo)) if loo else float("nan"),
        "loo_max_mm": float(np.max(loo)) if loo else float("nan"),
    }

    if verbose:
        print(f"[fit] 点: {len(arr)}  内点: {int(inliers.sum())}  z_ref: {z_ref:.1f}mm")
        print(f"[fit] c=({cx:.1f},{cy:.1f})  H={H:.1f}mm")
        print(f"[fit] 残差 mean={result['residual_mean_mm']:.2f}mm "
              f"max={result['residual_max_mm']:.2f}mm")
        print(f"[fit] 留一法 mean={result['loo_mean_mm']:.2f}mm "
              f"max={result['loo_max_mm']:.2f}mm")

    return result


# ------------------------------------------------------------------ 模型
class CameraModel:
    """像素 -> 机械臂 XY 的映射模型。"""

    def __init__(self, data):
        self.data = dict(data)
        self.cx = float(data["cx"])
        self.cy = float(data["cy"])
        self.H = float(data["H"])
        self.z_ref = float(data["z_ref"])
        self.homography = np.asarray(data["homography"], dtype=np.float64).reshape(3, 3)
        self.image_width = int(data.get("image_width", DEFAULT_WIDTH))
        self.image_height = int(data.get("image_height", DEFAULT_HEIGHT))
        self.orientation = data.get("orientation")
        self.camera_index = data.get("camera_index")

    @classmethod
    def from_dict(cls, data):
        return cls(data)

    def pixel_at_ref(self, u, v, z):
        c = np.array([self.cx, self.cy], dtype=np.float64)
        p = np.array([u, v], dtype=np.float64)
        scale = (self.H - float(z)) / (self.H - self.z_ref)
        return c + (p - c) * scale

    def map_pixel(self, u, v, z_target=0.0):
        """把像素 (u,v) 在高度 z_target 处的点映射为机械臂 (x,y)，单位 mm。"""
        if z_target >= self.H - 1.0:
            raise ValueError("z_target 必须小于相机高度 H")
        p_ref = self.pixel_at_ref(u, v, z_target)
        q = self.homography @ np.array([p_ref[0], p_ref[1], 1.0])
        if abs(q[2]) < 1e-9:
            raise ValueError("单应矩阵退化")
        return float(q[0] / q[2]), float(q[1] / q[2])

    def map_marker(self, marker, z_target=0.0):
        u, v = marker["center"]
        return self.map_pixel(u, v, z_target=z_target)

    def to_dict(self):
        data = dict(self.data)
        data.update({
            "version": MODEL_VERSION,
            "cx": self.cx,
            "cy": self.cy,
            "H": self.H,
            "z_ref": self.z_ref,
            "homography": self.homography.tolist(),
            "image_width": self.image_width,
            "image_height": self.image_height,
        })
        return data

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


def load_model(path):
    return CameraModel.load(path)


def pixel_to_robot(model, u, v, z_target=0.0):
    return model.map_pixel(u, v, z_target=z_target)
