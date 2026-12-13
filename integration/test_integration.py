# -*- coding: utf-8 -*-
"""模块 4 核心鲁棒性与实机对齐逻辑单元测试（无需下载 CLIP 权重，秒级运行）。"""

import json
import unittest
from pathlib import Path

import numpy as np

from control.calibration import CameraModel
from integration.arm_wrapper import MockArmController, load_tool_offset
from integration.hdr import assess_exposure, software_hdr_enhance, temporal_denoise
from integration.pipeline import load_integration_config, parse_instruction_and_bin
from integration.stereo_matcher import match_stereo_candidates

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestStereoMatcherAndArm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_integration_config()
        cls.m0 = CameraModel.load(str(REPO_ROOT / "control/data/dual_cam0.json"))
        cls.m1 = CameraModel.load(str(REPO_ROOT / "control/data/dual_cam1.json"))
        pts = json.loads((REPO_ROOT / "control/data/dual_points.json").read_text(encoding="utf-8"))
        cls.valid_poses = [
            p for p in pts["poses"]
            if all(p.get(k) for k in ("reached", "actual", "cam0", "cam1"))
        ]
        # 选 XY 距离最远的两个标定点模拟桌上两个不同方块
        cls.pA = cls.valid_poses[0]
        cls.pB = max(
            cls.valid_poses,
            key=lambda p: (p["actual"][0] - cls.pA["actual"][0]) ** 2 + (p["actual"][1] - cls.pA["actual"][1]) ** 2,
        )
        cls.size = (int(cls.m0.image_width), int(cls.m0.image_height))
        xs = [p["actual"][0] for p in cls.valid_poses]
        ys = [p["actual"][1] for p in cls.valid_poses]
        zs = [p["actual"][2] for p in cls.valid_poses]
        cls.test_bounds = {
            "x": [min(xs) - 30, max(xs) + 30],
            "y": [min(ys) - 30, max(ys) + 30],
            "z": [min(zs) - 30, max(zs) + 30],
        }

    def _cands(self):
        c0 = [
            {"id": 0, "center_px": (self.pA["cam0"]["u"], self.pA["cam0"]["v"])},
            {"id": 1, "center_px": (self.pB["cam0"]["u"], self.pB["cam0"]["v"])},
        ]
        c1 = [
            {"id": 0, "center_px": (self.pA["cam1"]["u"], self.pA["cam1"]["v"])},
            {"id": 1, "center_px": (self.pB["cam1"]["u"], self.pB["cam1"]["v"])},
        ]
        return c0, c1

    def test_consistent_pair_passes(self):
        c0, c1 = self._cands()
        r0 = {"matched": True, "target_id": 0, "score": 0.32, "reason": "matched",
              "ranking": [{"id": 0, "score": 0.32}, {"id": 1, "score": 0.21}]}
        r1 = {"matched": True, "target_id": 0, "score": 0.31, "reason": "matched",
              "ranking": [{"id": 0, "score": 0.31}, {"id": 1, "score": 0.20}]}
        stereo_cfg = dict(self.cfg["stereo"])
        stereo_cfg["workspace_bounds"] = self.test_bounds
        res = match_stereo_candidates(c0, c1, r0, r1, self.m0, self.m1, self.size, self.size, stereo_cfg)
        self.assertTrue(res.ok)
        self.assertFalse(res.recovered)
        self.assertLess(res.ray_gap_mm, 15.0)

    def test_mismatched_blocks_recovered_by_geometry(self):
        """cam0 选了 A，cam1 轻微选错成 B，但 A 仍在 cam1 前两名 -> 几何联合重排应恢复为 (A, A)。"""
        c0, c1 = self._cands()
        r0 = {"matched": True, "target_id": 0, "score": 0.33, "reason": "matched",
              "ranking": [{"id": 0, "score": 0.33}, {"id": 1, "score": 0.22}]}
        r1 = {"matched": True, "target_id": 1, "score": 0.29, "reason": "matched",
              "ranking": [{"id": 1, "score": 0.29}, {"id": 0, "score": 0.27}]}
        stereo_cfg = dict(self.cfg["stereo"])
        stereo_cfg["workspace_bounds"] = self.test_bounds
        res = match_stereo_candidates(c0, c1, r0, r1, self.m0, self.m1, self.size, self.size, stereo_cfg)
        self.assertTrue(res.ok)
        self.assertTrue(res.recovered)
        self.assertEqual((res.target_id_0, res.target_id_1), (0, 0))

    def test_mismatched_blocks_rejected_when_no_valid_recovery(self):
        c0, c1 = self._cands()
        r0 = {"matched": True, "target_id": 0, "score": 0.33, "reason": "matched",
              "ranking": [{"id": 0, "score": 0.33}, {"id": 1, "score": 0.15}]}
        r1 = {"matched": True, "target_id": 1, "score": 0.31, "reason": "matched",
              "ranking": [{"id": 1, "score": 0.31}, {"id": 0, "score": 0.15}]}
        stereo_cfg = dict(self.cfg["stereo"])
        stereo_cfg["workspace_bounds"] = self.test_bounds
        res = match_stereo_candidates(c0, c1, r0, r1, self.m0, self.m1, self.size, self.size, stereo_cfg)
        self.assertFalse(res.ok)
        self.assertIn(res.reason, ("stereo_mismatch", "out_of_workspace"))

    def test_unsafe_and_color_conflict_never_recovered(self):
        c0, c1 = self._cands()
        for reason in ("unsafe_prompt", "color_conflict"):
            r0 = {"matched": False, "target_id": None, "score": 0.35, "reason": reason,
                  "ranking": [{"id": 0, "score": 0.35}]}
            r1 = {"matched": True, "target_id": 0, "score": 0.35, "reason": "matched",
                  "ranking": [{"id": 0, "score": 0.35}]}
            res = match_stereo_candidates(c0, c1, r0, r1, self.m0, self.m1, self.size, self.size, self.cfg["stereo"])
            self.assertFalse(res.ok)
            self.assertEqual(res.reason, reason)

    def test_mock_arm_full_cycle(self):
        arm = MockArmController(self.cfg["arm"], self.m0.orientation)
        dx, dy, _ = load_tool_offset()
        r = arm.pick_and_place([180.0, 20.0, 10.0], bin_name="binB")
        self.assertTrue(r.success)
        self.assertEqual(r.error_code, 0)
        self.assertEqual(r.bin_name, "binB")
        self.assertAlmostEqual(r.target_flange_xy[0], round(180.0 - dx, 1), places=1)
        self.assertAlmostEqual(r.target_flange_xy[1], round(20.0 - dy, 1), places=1)
        self.assertIn("release_at_binB", " ".join(r.trajectory))

    def test_parse_instruction_and_bin_bilingual(self):
        self.assertEqual(parse_instruction_and_bin("put the dog into binA"), ("dog", "binA"))
        self.assertEqual(parse_instruction_and_bin("pick the blue shoe and put it in bin B"), ("blue shoe", "binB"))
        obj_cn, b_cn = parse_instruction_and_bin("把黄色的猫放到C桶")
        self.assertEqual(b_cn, "binC")
        self.assertIn("黄色的猫", obj_cn)
        # 安全词必须原样保留给 clip_match 拦截
        obj_safe, _ = parse_instruction_and_bin("put human into binA")
        self.assertIn("human", obj_safe)

    def test_hdr_exposure_assessment_and_enhancement(self):
        dark = np.full((120, 160, 3), 30, dtype=np.uint8)
        bright = np.full((120, 160, 3), 230, dtype=np.uint8)
        normal = np.full((120, 160, 3), 128, dtype=np.uint8)

        self.assertEqual(assess_exposure(dark).condition, "underexposed")
        self.assertTrue(assess_exposure(dark).needs_hdr)
        self.assertEqual(assess_exposure(bright).condition, "overexposed")
        self.assertFalse(assess_exposure(normal).needs_hdr)

        rng = np.random.default_rng(0)
        noisy_frames = [np.clip(60 + rng.normal(0, 15, (80, 80, 3)), 0, 255).astype(np.uint8) for _ in range(5)]
        denoised = temporal_denoise(noisy_frames)
        self.assertLess(float(denoised.std()), float(noisy_frames[0].std()))

        grad_dark = np.tile(np.linspace(15, 65, 160, dtype=np.uint8), (120, 1))
        grad_bgr = np.stack([grad_dark, grad_dark, grad_dark], axis=-1)
        enhanced, stats = software_hdr_enhance(grad_bgr)
        self.assertEqual(stats.condition, "underexposed")
        self.assertEqual(enhanced.shape, grad_bgr.shape)
        self.assertGreater(float(enhanced.mean()), float(grad_bgr.mean()) + 30.0)


if __name__ == "__main__":
    unittest.main()
