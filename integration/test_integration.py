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
        from integration.spatial_comp import DEFAULT_COMP_PATH, SpatialCompensationModel

        arm = MockArmController(self.cfg["arm"], self.m0.orientation)
        _, _, tool_ori = load_tool_offset()
        comp = SpatialCompensationModel.load_default(DEFAULT_COMP_PATH)
        ex, ey = comp.predict_flange_xy([180.0, 20.0, 10.0], current_rz=tool_ori[2])
        r = arm.pick_and_place([180.0, 20.0, 10.0], bin_name="binB")
        self.assertTrue(r.success)
        self.assertEqual(r.error_code, 0)
        self.assertEqual(r.bin_name, "binB")
        self.assertAlmostEqual(r.target_flange_xy[0], round(ex, 1), places=1)
        self.assertAlmostEqual(r.target_flange_xy[1], round(ey, 1), places=1)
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


    def test_spatial_comp_2d_3d_tilt_and_led_trim(self):
        import math
        from integration.spatial_comp import SpatialCompensationModel

        # 1) 4-point 2D affine with varying hand-dragged wrist tilts (+-5 deg, L=80mm) -> tip_space must cancel all tilt bias!
        from integration.ik_solver import euler_xyz_deg_to_rot

        A_true = np.array([[1.05, -0.04], [0.03, 0.96]], dtype=np.float64)
        b_true = np.array([6.0, 21.0], dtype=np.float64)
        qs = [
            [130.0, -45.0, 20.0],
            [210.0, -40.0, 22.0],
            [205.0, 40.0, 18.0],
            [135.0, 42.0, 21.0],
        ]
        hand_oris = [
            [175.0, 2.0, 140.0],
            [179.0, -5.5, 135.0],
            [177.0, 3.0, 145.0],
            [178.5, -3.5, 150.0],
        ]
        samples = []
        for i, (q, ori) in enumerate(zip(qs, hand_oris)):
            tip_xy = A_true @ np.array(q[:2]) + b_true
            # 模拟手拖歪了 ori 时读到的法兰坐标 = tip_xy - L * R(ori)[:2, 2]
            f_xy = tip_xy - 80.0 * euler_xyz_deg_to_rot(ori)[:2, 2]
            led_xy = np.array(q[:2]) + np.array([2.0, -3.0])
            samples.append({
                "label": f"pt{i}",
                "q_xyz": q,
                "flange_xy": f_xy.tolist(),
                "ori": ori,
                "normal": [0.0, 0.0, 1.0],
                "led_xyz": [led_xy[0], led_xy[1], 145.0],
            })
        m2 = SpatialCompensationModel.fit_from_samples(samples, nozzle_length_mm=80.0)
        self.assertEqual(m2.mode, "affine_2d")
        self.assertTrue(m2.tip_space)
        self.assertIsNotNone(m2.loo_mean_mm)
        self.assertLess(m2.loo_mean_mm, 0.05)

        pred = m2.predict_flange_xy([170.0, 0.0, 20.0])
        exp = A_true @ np.array([170.0, 0.0]) + b_true
        self.assertAlmostEqual(pred[0], float(exp[0]), places=2)
        self.assertAlmostEqual(pred[1], float(exp[1]), places=2)

        # 2) 3D nozzle-tilt lever-arm sign: tilting normal from +X (+0.1) to vertical (0) shifts flange by -8.0mm in X (L=80mm)
        d_tilt = m2.tilt_lever_shift_xy([0.0, 0.0, 1.0], [0.1, 0.0, math.sqrt(0.99)])
        self.assertAlmostEqual(float(d_tilt[0]), -8.0, places=2)
        self.assertAlmostEqual(float(d_tilt[1]), 0.0, places=2)

        # 3) Closed-loop LED XY trim clamping
        trim = m2.compute_visual_xy_trim([170.0, 0.0, 20.0], [150.0, -3.0, 145.0], max_trim_mm=10.0)
        self.assertIsNotNone(trim)
        self.assertAlmostEqual(math.hypot(trim[0], trim[1]), 10.0, places=2)

        # 4) Multi-height 3D affine (N >= 5 with Z span)
        A3_true = np.array([[1.02, -0.02, 0.08], [0.01, 0.98, -0.06]], dtype=np.float64)
        s3 = []
        for idx, q in enumerate([
            [130.0, -40.0, 0.0],
            [210.0, -40.0, 0.0],
            [210.0, 40.0, 0.0],
            [130.0, 40.0, 25.0],
            [170.0, 0.0, 30.0],
            [190.0, -10.0, 28.0],
        ]):
            f_xy = A3_true @ np.array(q) + b_true
            s3.append({"label": f"h{idx}", "q_xyz": q, "flange_xy": f_xy.tolist()})
        m3 = SpatialCompensationModel.fit_from_samples(s3)
        self.assertEqual(m3.mode, "affine_3d")
        self.assertLess(m3.train_rmse_mm, 0.5)


    def test_multibranch_5dof_ik_and_continuous_trajectory(self):
        from integration.ik_solver import MyCobotIKSolver, forward_kinematics

        solver = MyCobotIKSolver()
        # 1) 验证正向运动学与真机实测位姿吻合 (< 0.25mm)
        T = forward_kinematics([22.9, -3.2, -148.1, 57.5, 0.9, 22.9])
        self.assertLess(float(np.linalg.norm(T[:3, 3] - np.array([138.9, -9.5, 115.0]))), 0.3)

        # 2) 验证此前固件单分支卡死的近距汉堡点 (138.8, -9.5) 与叠块近点 (137.1, -14.4) 现可连续下压且无跳变
        traj = solver.plan_vertical_pick_trajectory((138.8, -9.5), z_hover=166.0, z_target=110.0, z_floor=100.0)
        self.assertIsNotNone(traj)
        self.assertLessEqual(traj["z_min_reached"], 110.5)
        self.assertLess(traj["max_step_jump_deg"], 6.0)
        self.assertGreaterEqual(traj["min_elbow_z_mm"], 75.0)

        # 3) 验证 x=140 衔接带可无缝闭合
        t140 = solver.plan_vertical_pick_trajectory((140.0, 0.0), z_hover=166.0, z_target=110.0, z_floor=100.0)
        self.assertIsNotNone(t140)
        self.assertLessEqual(t140["z_min_reached"], 110.5)

        # 4) 验证远区优先选正向大余量分支
        t_far = solver.plan_vertical_pick_trajectory((185.0, 10.0), z_hover=166.0, z_target=110.0, z_floor=100.0)
        self.assertIsNotNone(t_far)
        self.assertEqual(t_far["branch"], "forward")
        self.assertGreater(t_far["min_margin_deg"], 15.0)

        # 5) 验证近底座左侧角点 (133.5, 51.5) 与叠块近点 (137.1, -14.4) 均严格满足 pymycobot SDK 全部 6 关节限位
        from pymycobot.robot_info import RobotLimit
        sdk_lo = RobotLimit.robot_limit["MyCobot280"]["angles_min"]
        sdk_hi = RobotLimit.robot_limit["MyCobot280"]["angles_max"]
        for pt_chk in ((117.8, 31.7), (133.5, 51.5), (137.1, -14.4), (138.8, -9.5), (185.0, 10.0)):
            plan = solver.plan_vertical_pick_trajectory(pt_chk, z_high=215.0, z_hover=166.0, z_target=114.0, z_floor=100.0)
            self.assertIsNotNone(plan, f"point {pt_chk} should have valid plan")
            self.assertEqual(plan["branch"], "forward", f"{pt_chk} must NEVER flip into reverse_shoulder!")
            self.assertGreaterEqual(plan["min_elbow_z_mm"], 180.0)
            self.assertLessEqual(plan["z_min_reached"], 114.5)
            for angs in [plan["high_angles"], plan["hover_angles"]] + [w[1] for w in plan["waypoints"]]:
                for j in range(6):
                    self.assertGreaterEqual(angs[j], sdk_lo[j], f"{pt_chk} J{j+1}={angs[j]} < {sdk_lo[j]}")
                    self.assertLessEqual(angs[j], sdk_hi[j], f"{pt_chk} J{j+1}={angs[j]} > {sdk_hi[j]}")

        # 6) 验证 J6 独立解耦锁死气管世界朝向（任意两处位置 0 变动、世界朝向严格守恒）
        from integration.ik_solver import flange_world_azimuth_deg
        target_hose_az = -140.0
        s_fwd = solver.solve_ik_5dof([185.0, 10.0, 110.0], lock_world_hose_az_deg=target_hose_az)
        s_near = solver.solve_ik_5dof([150.0, -25.0, 110.0], lock_world_hose_az_deg=target_hose_az)
        self.assertIsNotNone(s_fwd)
        self.assertIsNotNone(s_near)
        self.assertAlmostEqual(flange_world_azimuth_deg(s_fwd.angles_deg), target_hose_az, delta=0.5)
        self.assertAlmostEqual(flange_world_azimuth_deg(s_near.angles_deg), target_hose_az, delta=0.5)
        self.assertLess(s_fwd.pos_err_mm, 0.1)
        self.assertLess(s_near.pos_err_mm, 0.1)

    def test_aruco_board_prior_3d_calibration(self):
        import math
        from integration.spatial_comp import SpatialCompensationModel, expand_aruco_board_prior_samples

        # 模拟真实场景：黄板相对机械臂基座偏转 3.0°，双目外推到桌面存在缩放+剪切+Z视差耦合
        theta_deg = 3.0
        rad = math.radians(theta_deg)
        R_board = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float64)

        A_true = np.array([[1.05, -0.02, 0.12], [0.015, 1.38, -0.09]], dtype=np.float64)
        b_true = np.array([-15.0, 14.0], dtype=np.float64)
        A_xy_inv = np.linalg.inv(A_true[:, :2])

        def inv_q_from_f(f_xy, qz):
            rhs = np.asarray(f_xy, dtype=np.float64) - b_true - A_true[:, 2] * float(qz)
            q_xy = A_xy_inv @ rhs
            return [float(q_xy[0]), float(q_xy[1]), float(qz)]

        marker_s = 25.0
        half_s = 0.5 * marker_s
        board_dx, board_dy = 90.0, 76.0
        f_a1 = np.array([210.0, 42.0], dtype=np.float64)
        # ArUco#2 在桌板坐标系下相对 #1 位移 (-dx, -dy)，经 R_board 转到机械臂系
        f_a2 = f_a1 + R_board @ np.array([-board_dx, -board_dy], dtype=np.float64)

        def make_aruco_sample(label, f_ctr, qz):
            corners_q = []
            for sx, sy in ((-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
                fc = f_ctr + R_board @ np.array([sx * half_s, sy * half_s], dtype=np.float64)
                corners_q.append(inv_q_from_f(fc, qz))
            return {
                "label": label,
                "q_xyz": inv_q_from_f(f_ctr, qz),
                "corners_q": corners_q,
                "flange_xy": f_ctr.tolist(),
                "ori": [178.0, 0.0, -165.0],
                "normal": [0.0, 0.0, 1.0],
            }

        # 仅 3 次实采：2 枚平面 ArUco（z=0）+ 1 个方块顶面高点（z=25mm）
        f_high = np.array([155.0, 20.0], dtype=np.float64)
        raw_samples = [
            make_aruco_sample("ArUco#1", f_a1, qz=-2.0),
            make_aruco_sample("ArUco#2", f_a2, qz=-1.0),
            {
                "label": "Block#1",
                "q_xyz": inv_q_from_f(f_high, 25.0),
                "flange_xy": f_high.tolist(),
                "ori": [178.0, 0.0, -165.0],
                "normal": [0.0, 0.0, 1.0],
            },
        ]

        expanded, meta = expand_aruco_board_prior_samples(
            raw_samples,
            marker_size_mm=marker_s,
            board_dx_mm=board_dx,
            board_dy_mm=board_dy,
        )
        self.assertEqual(meta["n_added_corners"], 8)
        self.assertEqual(meta["n_total"], 11)
        self.assertAlmostEqual(meta["board_yaw_deg"], theta_deg, delta=0.15)
        self.assertIsNotNone(meta["diag_check"])
        self.assertAlmostEqual(meta["diag_check"]["dist_diff_mm"], 0.0, delta=0.1)

        model = SpatialCompensationModel.fit_from_samples(expanded, allow_3d=True)
        self.assertEqual(model.mode, "affine_3d")

        # 在未参与标定的另一个高处物块位置 (z=26mm) 检验 3D 外推落点误差（带回同一执行姿态）
        f_test = np.array([195.0, -25.0], dtype=np.float64)
        q_test = inv_q_from_f(f_test, 26.0)
        pred_xy = model.predict_flange_xy(q_test, current_ori=[178.0, 0.0, -165.0])
        err_mm = float(np.linalg.norm(np.array(pred_xy) - f_test))
        self.assertLess(err_mm, 0.5)

        # 验证 ArUco#1 实时防支架漂移：整块相机架漂移 (-2.5, +9.0, -4.0) mm 时，自动归零后误差仍 < 0.5 mm
        drift = np.array([-2.5, 9.0, -4.0], dtype=np.float64)
        q_a1_drifted = (np.array(raw_samples[0]["q_xyz"]) + drift).tolist()
        q_test_drifted = (np.array(q_test) + drift).tolist()
        pred_drifted = model.predict_flange_xy(
            q_test_drifted,
            current_ori=[178.0, 0.0, -165.0],
            anchor_aruco1_q=q_a1_drifted,
        )
        err_drifted = float(np.linalg.norm(np.array(pred_drifted) - f_test))
        self.assertLess(err_drifted, 0.5)

    def test_wood_board_z_and_tilt_feedforward(self):
        import tempfile
        from integration.spatial_comp import SpatialCompensationModel, fit_tilt_feedforward_model

        # 1) 验证木板平面消 Qz 误差 + 真实高度分层 + ArUco#1 防漂移
        # 模拟一个 60mm 斜坡的木板曲面 Qz_board = 25 - 0.1*x - 0.6*y
        bz_model = {
            "quad_coef": [25.0, -0.1, -0.6, 0.0, 0.0, 0.0],
            "aruco1_q": [205.0, 25.0, -10.5],
            "block_height_mm": 38.0,
            "scale_scalar": 2.0,
            "scale_xy_coef": None,
            "n_points": 400,
            "raw_qz_span_mm": 75.0,
            "quad_rmse_mm": 1.2,
        }
        # 2) 验证 5 点前馈倾角跨 ±180° 拟合无跳变
        tilt_samples = []
        for x, y in ((182, -10), (204, 22), (204, -38), (156, 22), (156, -38)):
            drx = -2.0 + 0.03 * (x - 180.0) - 0.015 * y  # 跨越 180° / -180°
            dry = 1.5 - 0.02 * (x - 180.0) + 0.025 * y
            rx = ((180.0 + drx + 180.0) % 360.0) - 180.0
            tilt_samples.append({"xy": [x, y], "leveled_ori": [rx, dry, 136.0]})
        tf_model = fit_tilt_feedforward_model(tilt_samples, z_calib_mm=143.0, rz_ref=136.0)
        self.assertLess(tf_model["rmse_deg"], 0.05)

        comp = SpatialCompensationModel(
            mode="affine_2d",
            A=np.eye(2),
            b=np.zeros(2),
            board_z_model=bz_model,
            tilt_ff_model=tf_model,
        )
        # 桌面点 (130, -50, Qz=42) 虽原始 Qz=42mm，但扣除木板曲面后 h_real ≈ 0mm (0层)
        h0 = comp.predict_board_height_mm([130.0, -50.0, 25.0 - 13.0 + 30.0])
        self.assertAlmostEqual(h0["h_real_mm"], 0.0, delta=0.5)
        self.assertEqual(h0["layers"], 0)
        # 1 层块 (dQz=+19 -> h=38mm) 与 2 层叠块 (dQz=+38 -> h=76mm)
        h1 = comp.predict_board_height_mm([150.0, -30.0, 25.0 - 15.0 + 18.0 + 19.0])
        h2 = comp.predict_board_height_mm([150.0, -30.0, 25.0 - 15.0 + 18.0 + 38.0])
        self.assertEqual(h1["layers"], 1)
        self.assertEqual(h2["layers"], 2)

        # 验证前馈倾角跨 ±180° 预测精确（且持久化 save/load 完整保留）
        ori_pred = comp.predict_feedforward_ori(190.0, 10.0, rz_deg=136.0)
        self.assertIsNotNone(ori_pred)
        exp_drx = -2.0 + 0.03 * 10.0 - 0.015 * 10.0
        exp_dry = 1.5 - 0.02 * 10.0 + 0.025 * 10.0
        self.assertAlmostEqual(((ori_pred[0] - 180.0 + 180.0) % 360.0) - 180.0, exp_drx, delta=0.1)
        self.assertAlmostEqual(ori_pred[1], exp_dry, delta=0.1)

        with tempfile.TemporaryDirectory() as td:
            p = comp.save(Path(td) / "comp.json")
            reloaded = SpatialCompensationModel.load(p)
            self.assertIsNotNone(reloaded.board_z_model)
            self.assertIsNotNone(reloaded.tilt_ff_model)
            self.assertIn("木板消Qz", reloaded.describe())
            self.assertIn("5点前馈倾角", reloaded.describe())

    def test_adaptive_workspace_roi_rotation_and_shift(self):
        import cv2
        from integration.pipeline import adapt_profile_roi
        from vision.blocks import load_profile

        base = load_profile("cam0", path=Path(__file__).resolve().parents[1] / "main/profiles.json")
        w, h = 640, 480
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        # 模拟相机顺时针旋转 +12° 并平移 (+35, -20) px
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), -12.0, 1.03)
        M[0, 2] += 35.0
        M[1, 2] -= 20.0

        def warp_norm(pts_norm):
            pts_px = np.asarray(pts_norm, dtype=np.float64) * np.array([w - 1.0, h - 1.0])
            return (pts_px @ M[:, :2].T) + M[:, 2]

        # 1) 两枚 ArUco 均可见
        det2 = {
            1: {"id": 1, "corners": warp_norm(base["ref_aruco"]["1"])},
            2: {"id": 2, "corners": warp_norm(base["ref_aruco"]["2"])},
        }
        p_out2, meta2 = adapt_profile_roi(dummy, base, detected_aruco=det2)
        self.assertEqual(meta2["mode"], "2-aruco")
        self.assertAlmostEqual(meta2["rot_deg"], 12.0, delta=0.2)
        exp_roi = np.clip(warp_norm(base["roi"]) / np.array([w - 1.0, h - 1.0]), 0.005, 0.995)
        got_roi = np.asarray(p_out2["roi"], dtype=np.float64)
        self.assertLess(float(np.max(np.abs(got_roi - exp_roi))), 0.005)

        # 2) ArUco#2 被物块遮挡，仅剩 ArUco#1 仍可精确旋转跟踪
        det1 = {1: det2[1]}
        p_out1, meta1 = adapt_profile_roi(dummy, base, detected_aruco=det1)
        self.assertEqual(meta1["mode"], "1-aruco")
        self.assertAlmostEqual(meta1["rot_deg"], 12.0, delta=0.3)
        got_roi1 = np.asarray(p_out1["roi"], dtype=np.float64)
        self.assertLess(float(np.max(np.abs(got_roi1 - exp_roi))), 0.006)

        # 3) 两枚都被挡住时自动沿用上一次有效自适应 ROI
        p_out0, meta0 = adapt_profile_roi(dummy, base, detected_aruco={}, fallback_profile=p_out2)
        self.assertEqual(meta0["mode"], "cached_fallback")
        self.assertEqual(p_out0["roi"], p_out2["roi"])

    def test_adaptive_workspace_roi_single_aruco_cyclic_corner_order(self):
        import cv2
        from integration.pipeline import adapt_profile_roi
        from vision.blocks import load_profile

        base = load_profile("cam0", path=Path(__file__).resolve().parents[1] / "main/profiles.json")
        w, h = 640, 480
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        # 模拟仅有 ArUco#2 可见，且检测角点的起始角编号与参考错开 1 个（90° 循环错位）
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), -8.0, 1.0)
        M[0, 2] += 18.0
        M[1, 2] += 10.0

        def warp_norm(pts_norm):
            pts_px = np.asarray(pts_norm, dtype=np.float64) * np.array([w - 1.0, h - 1.0])
            return (pts_px @ M[:, :2].T) + M[:, 2]

        det2_corners = np.roll(warp_norm(base["ref_aruco"]["2"]), 1, axis=0)
        p_out, meta = adapt_profile_roi(dummy, base, detected_aruco={2: {"id": 2, "corners": det2_corners}})
        self.assertEqual(meta["mode"], "1-aruco")
        self.assertAlmostEqual(meta["rot_deg"], 8.0, delta=0.3)
        exp_roi = np.clip(warp_norm(base["roi"]) / np.array([w - 1.0, h - 1.0]), 0.005, 0.995)
        got_roi = np.asarray(p_out["roi"], dtype=np.float64)
        self.assertLess(float(np.max(np.abs(got_roi - exp_roi))), 0.01)

    def test_workspace_2layer_nofly_clearance_checker(self):
        from integration.arm_wrapper import (
            SAFE_CORRIDOR_LEFT_XYZ,
            SAFE_MID_XYZ,
            check_joint_path_workspace_clearance,
        )
        from integration.ik_solver import DEFAULT_IK_SOLVER

        # 1) 安全夹层 z=202mm：从 binD 飞往右上角两层苹果、及从中心飞往左侧外走廊 -> 空载与挂块均应安全通过！
        q_bind = DEFAULT_IK_SOLVER.solve_ik_5dof([129.5, -155.5, 202.0]).angles_deg
        q_apple_hi = DEFAULT_IK_SOLVER.solve_ik_5dof([219.3, -56.8, 202.0]).angles_deg
        ok_empty, mfz, mtz, mlz = check_joint_path_workspace_clearance(q_bind, q_apple_hi, holding_block=False)
        self.assertTrue(ok_empty, f"Expected safe empty transit: fz={mfz}, tz={mtz}, lz={mlz}")
        ok_hold, mfz2, mtz2, mlz2 = check_joint_path_workspace_clearance(q_bind, q_apple_hi, holding_block=True)
        self.assertTrue(ok_hold, f"Expected safe loaded transit: fz={mfz2}, tz={mtz2}, lz={mlz2}")

        q_center = DEFAULT_IK_SOLVER.solve_ik_5dof([180.0, 0.0, 202.0]).angles_deg
        q_cor_l = DEFAULT_IK_SOLVER.solve_ik_5dof(list(SAFE_CORRIDOR_LEFT_XYZ)).angles_deg
        q_mid = DEFAULT_IK_SOLVER.solve_ik_5dof(list(SAFE_MID_XYZ)).angles_deg
        ok_cor, _, _, _ = check_joint_path_workspace_clearance(q_center, q_cor_l, holding_block=True)
        ok_mid, _, _, _ = check_joint_path_workspace_clearance(q_cor_l, q_mid, holding_block=False)
        self.assertTrue(ok_cor)
        self.assertTrue(ok_mid)

        # 2) 头顶相机防撞天花板：z=225mm 越过相机悬垂区（腕顶逼近 300mm 相机镜头）-> 必须拦截！
        q_cam_a = DEFAULT_IK_SOLVER.solve_ik_5dof([180.0, -30.0, 225.0]).angles_deg
        q_cam_b = DEFAULT_IK_SOLVER.solve_ik_5dof([180.0, 30.0, 225.0]).angles_deg
        ok_cam, _, _, _ = check_joint_path_workspace_clearance(q_cam_a, q_cam_b, holding_block=False)
        self.assertFalse(ok_cam)

        # 3) 黑色相机铝型材立柱禁飞区：x=245, y=0 -> 必须拦截！
        q_pole_a = DEFAULT_IK_SOLVER.solve_ik_5dof([245.0, -10.0, 198.0]).angles_deg
        q_pole_b = DEFAULT_IK_SOLVER.solve_ik_5dof([245.0, 10.0, 198.0]).angles_deg
        ok_pole, _, _, _ = check_joint_path_workspace_clearance(q_pole_a, q_pole_b, holding_block=False)
        self.assertFalse(ok_pole)

        # 4) 低空 z=155mm 横扫工作区（会撞飞两层叠块！）-> 必须被拦截！
        q_low_a = DEFAULT_IK_SOLVER.solve_ik_5dof([180.0, -40.0, 155.0]).angles_deg
        q_low_b = DEFAULT_IK_SOLVER.solve_ik_5dof([180.0, 40.0, 155.0]).angles_deg
        ok_low, _, _, _ = check_joint_path_workspace_clearance(q_low_a, q_low_b, holding_block=False)
        self.assertFalse(ok_low)

        # 5) z=185mm 空载可过，但挂着 38mm 木块时底面会刮碰 2 层叠块 -> holding_block=True 必须拦截！
        q_mid_a = DEFAULT_IK_SOLVER.solve_ik_5dof([180.0, -40.0, 185.0]).angles_deg
        q_mid_b = DEFAULT_IK_SOLVER.solve_ik_5dof([180.0, 40.0, 185.0]).angles_deg
        ok_mid_empty, _, _, _ = check_joint_path_workspace_clearance(q_mid_a, q_mid_b, holding_block=False)
        ok_mid_hold, _, _, _ = check_joint_path_workspace_clearance(q_mid_a, q_mid_b, holding_block=True)
        self.assertTrue(ok_mid_empty)
        self.assertFalse(ok_mid_hold)

    def test_kabsch_3d_camera_bump_recovery(self):
        import math
        from integration.spatial_comp import SpatialCompensationModel

        # 构造标定时的双码 3D 刚体锚点（ArUco#1 左上 + ArUco#2 右下，跨度 160mm）
        ref_a1_ctr = np.array([205.1, 25.45, -2.12], dtype=np.float64)
        ref_a1_cs = np.array(
            [[197.17, 18.17, -1.88], [197.92, 34.8, -10.66], [213.0, 32.68, -1.48], [211.97, 16.31, 6.37]],
            dtype=np.float64,
        )
        ref_a2_ctr = np.array([125.0, -55.0, 28.0], dtype=np.float64)
        ref_a2_cs = ref_a1_cs + (ref_a2_ctr - ref_a1_ctr)

        # 模拟相机支架被狠狠撞歪：绕 Z 偏转 10° + 俯仰 3° + 3D 平移 [1.0, +12.0, -4.0] mm
        az, ay = math.radians(10.0), math.radians(3.0)
        Rz = np.array([[math.cos(az), -math.sin(az), 0.0], [math.sin(az), math.cos(az), 0.0], [0.0, 0.0, 1.0]])
        Ry = np.array([[math.cos(ay), 0.0, math.sin(ay)], [0.0, 1.0, 0.0], [-math.sin(ay), 0.0, math.cos(ay)]])
        R_bump = Rz @ Ry
        t_bump = np.array([1.0, 12.0, -4.0])

        rng = np.random.default_rng(7)
        bump = lambda pts: (pts @ R_bump.T) + t_bump + rng.normal(0.0, 0.12, pts.shape)
        cur_a1_ctr = (R_bump @ ref_a1_ctr + t_bump).tolist()
        cur_a1_cs = bump(ref_a1_cs).tolist()
        cur_a2_ctr = (R_bump @ ref_a2_ctr + t_bump).tolist()
        cur_a2_cs = bump(ref_a2_cs).tolist()

        # 远角二层物块真实坐标
        q_true = np.array([140.0, -50.0, 50.0])
        q_bumped = (R_bump @ q_true + t_bump).tolist()

        # 1) 仅有 ArUco#1（与现有 spatial_comp.json 完全一致，免重标）：2D-XY 水平旋转 + 3D 平移，
        #    既能消除 10° 偏航角，又对单码 1mm Z 噪声完全免疫（不再被放大成 ±13mm 假摇摆！）
        m1 = SpatialCompensationModel(
            mode="affine_3d",
            samples=[{"label": "ArUco#1", "q_xyz": ref_a1_ctr.tolist(), "corners_q": ref_a1_cs.tolist(), "flange_xy": [217.0, 50.4]}],
        )
        # 1a) 纯 10° 偏航 + 3D 平移 + 1.0mm Z 抖动 -> XY 恢复误差 < 3mm
        Rz_only = Rz
        cur_a1_yaw = (Rz_only @ ref_a1_ctr + t_bump).tolist()
        cur_a1_yaw_cs = (
            (ref_a1_cs @ Rz_only.T)
            + t_bump
            + np.column_stack([rng.normal(0.0, 0.15, 4), rng.normal(0.0, 0.15, 4), rng.normal(0.0, 1.0, 4)])
        ).tolist()
        q_yaw_bumped = (Rz_only @ q_true + t_bump).tolist()
        q_rec1, _, meta1 = m1.apply_aruco_rigid_drift(
            q_yaw_bumped, cur_a1_yaw, current_aruco_map={1: {"center": cur_a1_yaw, "corners": cur_a1_yaw_cs}}
        )
        self.assertIn("yaw2d_trans3d", meta1["mode"])
        self.assertAlmostEqual(meta1["rot_deg"], 10.0, delta=1.5)
        self.assertLess(float(np.linalg.norm(np.array(q_rec1[:2]) - q_true[:2])), 3.0)

        # 2) 双码 ArUco#1 + ArUco#2（10 点跨 160mm 对角线）：完整 3D Kabsch 恢复误差 < 0.5mm！
        m2 = SpatialCompensationModel(
            mode="affine_3d",
            anchor_aruco_map={
                "1": {"center": ref_a1_ctr.tolist(), "corners": ref_a1_cs.tolist()},
                "2": {"center": ref_a2_ctr.tolist(), "corners": ref_a2_cs.tolist()},
            },
        )
        q_rec2, _, meta2 = m2.apply_aruco_rigid_drift(
            q_bumped,
            cur_a1_ctr,
            current_aruco_map={
                1: {"center": cur_a1_ctr, "corners": cur_a1_cs},
                2: {"center": cur_a2_ctr, "corners": cur_a2_cs},
            },
        )
        self.assertIn("kabsch_3d", meta2["mode"])
        self.assertEqual(meta2["n_points"], 10)
        self.assertLess(float(np.linalg.norm(np.array(q_rec2) - q_true)), 0.5)

    def test_soft_touch_rejects_midair_drift_and_catches_1layer_block(self):
        """同时复现两次真机日志：
        1) 21:17~21:18 5-DOF 空中 DH/固件差 +3.5mm：同源 forward_kinematics 测滞后 -> 绝不在 z=154mm 半空误停；
        2) 21:40:41 软硅胶 3 褶吸盘触块后以 ~0.9mm/步弹性压缩 -> 绝不压扁吸嘴，在压缩 2~3mm (z≈115mm) 时立刻轻触刹车！
        """
        from integration.arm_wrapper import RealArmController
        from integration.ik_solver import DEFAULT_IK_SOLVER, forward_kinematics

        class FakeBellowsMC:
            def __init__(self):
                self.z_block_top = 117.0  # 吸嘴刚好轻触 1 层木块顶面时的法兰高度
                self.cur_angles = DEFAULT_IK_SOLVER.solve_ik_5dof([150.0, 0.0, 168.0]).angles_deg
                self.cur_z_dh = 168.0
                self.step_idx = 0

            def get_angles(self):
                # 复现 21:45:31 第 10 步（z≈153mm 半空）舵机单步回弹抖动 +4.0mm，绝不可虚空开吸！
                if self.step_idx == 10:
                    s_jit = DEFAULT_IK_SOLVER.solve_ik_5dof([150.0, 0.0, self.cur_z_dh + 4.0], seed_angles=self.cur_angles, prefer_continuous=True)
                    if s_jit is not None:
                        return list(s_jit.angles_deg)
                return list(self.cur_angles)

            def solve_inv_kinematics(self, target, seed):
                s = DEFAULT_IK_SOLVER.solve_ik_5dof(target[:3], seed_angles=seed, prefer_continuous=True)
                return list(s.angles_deg) if s is not None else [-1] * 6

            def send_angles(self, angs, speed, _async=True):
                self.step_idx += 1
                z_cmd_dh = float(forward_kinematics(angs)[2, 3])
                if z_cmd_dh >= self.z_block_top:
                    # 自由空气：无阻力，实测关节完全到达目标（哪怕固件 get_coords 有 +3.5mm 偏移！）
                    self.cur_angles = list(angs)
                    self.cur_z_dh = z_cmd_dh
                else:
                    # 接触软硅胶 3 褶吸盘：按弹簧刚度 k 抵抗，只压下去 ~55% 行程，lag 随压缩线性上升
                    comp = (self.z_block_top - z_cmd_dh) * 0.55
                    z_real = self.z_block_top - comp
                    s_real = DEFAULT_IK_SOLVER.solve_ik_5dof([150.0, 0.0, z_real], seed_angles=self.cur_angles, prefer_continuous=True)
                    if s_real is not None:
                        self.cur_angles = list(s_real.angles_deg)
                    self.cur_z_dh = z_real

            def get_coords(self):
                # 故意注入 +3.5mm 固件-DH 系统偏差，验证 5-DOF 同源测距完全不受其误导！
                fw_drift = min(3.5, 0.25 * self.step_idx)
                return [150.0, 0.0, round(self.cur_z_dh + fw_drift, 2), 179.0, 0.0, 127.0]

            def get_error_information(self):
                return 0

        arm = RealArmController({})
        mc = FakeBellowsMC()
        contact, status, trace, _ = arm._descend_soft_touch(
            mc, (150.0, 0.0), [179.0, 0.0, 127.0], 168.0, 100.0,
            step_mm=1.5, speed=12, settle_s=0.0, rel_lag_thresh_mm=2.0,
            use_5dof_ik=True, force_5dof_ik=True,
        )
        self.assertIn(status, ("contact_soft_lag", "contact_soft_stall"))
        self.assertIsNotNone(contact)
        # 必须精准在吸盘刚压缩 2~4mm 时轻触刹车（绝不在 154mm 半空停，也绝不把吸嘴压扁到 107mm！）
        z_dh_stop = trace[-1]["z_meas"]
        self.assertGreaterEqual(z_dh_stop, 112.5, f"Bellows crushed too deep: {z_dh_stop}")
        self.assertLessEqual(z_dh_stop, 116.5, f"Stopped too early in mid-air: {z_dh_stop}")

    def test_visual_depth_guided_descent_scales_with_stack_height(self):
        """视觉深度辅助下降：视觉层高越高慢速区越早；快降段大步走，最终仍由轻触检测在真实叠块高度刹车。"""
        from integration.arm_wrapper import RealArmController, plan_visual_descent
        from integration.ik_solver import DEFAULT_IK_SOLVER, forward_kinematics

        # 1) 规划：同样起点/底限，视觉预计触碰高度不同 -> 慢速区随物块高度自适应移动
        p1 = plan_visual_descent(176.0, 100.0, 129.0, margin_mm=16.0, near_step_mm=1.5)
        p2 = plan_visual_descent(176.0, 100.0, 155.0, margin_mm=16.0, near_step_mm=1.5)
        self.assertTrue(p1["valid"])
        self.assertAlmostEqual(p1["z_slow"], 145.0, delta=0.1)
        self.assertAlmostEqual(p2["z_slow"], 171.0, delta=0.1)
        self.assertLess(p2["far_steps"], p1["far_steps"])
        self.assertGreater(p2["near_steps"], p1["near_steps"])
        p0 = plan_visual_descent(176.0, 100.0, None)
        self.assertFalse(p0["valid"])
        self.assertEqual(p0["far_steps"], 0)

        # 2) 模拟叠块顶面在 z=150mm，视觉 Q 噪声估计触碰 145mm：快降后轻触刹车在 150 附近
        class FakeStackMC:
            def __init__(self, z_block_top):
                self.z_block_top = z_block_top
                self.cur_angles = DEFAULT_IK_SOLVER.solve_ik_5dof([160.0, 0.0, 176.0]).angles_deg
                self.cur_z_dh = 176.0

            def get_angles(self):
                return list(self.cur_angles)

            def solve_inv_kinematics(self, target, seed):
                s = DEFAULT_IK_SOLVER.solve_ik_5dof(target[:3], seed_angles=seed, prefer_continuous=True)
                return list(s.angles_deg) if s is not None else [-1] * 6

            def send_angles(self, angs, speed, _async=True):
                z_cmd_dh = float(forward_kinematics(angs)[2, 3])
                if z_cmd_dh >= self.z_block_top:
                    self.cur_angles = list(angs)
                    self.cur_z_dh = z_cmd_dh
                else:
                    comp = (self.z_block_top - z_cmd_dh) * 0.55
                    z_real = self.z_block_top - comp
                    s_real = DEFAULT_IK_SOLVER.solve_ik_5dof(
                        [160.0, 0.0, z_real], seed_angles=self.cur_angles, prefer_continuous=True
                    )
                    if s_real is not None:
                        self.cur_angles = list(s_real.angles_deg)
                    self.cur_z_dh = z_real

            def get_coords(self):
                return [160.0, 0.0, round(self.cur_z_dh, 2), 179.0, 0.0, 127.0]

            def get_error_information(self):
                return 0

        arm = RealArmController({})
        mc = FakeStackMC(150.0)
        contact, status, trace, _ = arm._descend_soft_touch(
            mc, (160.0, 0.0), [179.0, 0.0, 127.0], 176.0, 100.0,
            step_mm=1.5, speed=12, settle_s=0.0,
            use_5dof_ik=True, force_5dof_ik=True,
            visual_contact_z=145.0, visual_margin_mm=16.0,
            far_settle_s=0.0, contact_z_ceiling=167.0,
        )
        self.assertIn(status, ("contact_soft_lag", "contact_soft_stall"))
        z_dh_stop = trace[-1]["z_meas"]
        self.assertGreaterEqual(z_dh_stop, 145.5)
        self.assertLessEqual(z_dh_stop, 150.0, f"Stopped too early: {z_dh_stop}")
        deltas = [round(trace[k]["z_cmd"] - trace[k + 1]["z_cmd"], 2) for k in range(len(trace) - 1)]
        self.assertTrue(any(d >= 3.0 for d in deltas), f"expected far coarse steps, got {deltas[:10]}")

        # 同条件不启用视觉辅助（全程 1.5mm 小步）应走明显更多步
        mc_legacy = FakeStackMC(150.0)
        contact_l, status_l, trace_l, _ = arm._descend_soft_touch(
            mc_legacy, (160.0, 0.0), [179.0, 0.0, 127.0], 176.0, 100.0,
            step_mm=1.5, speed=12, settle_s=0.0,
            use_5dof_ik=True, force_5dof_ik=True,
        )
        self.assertIn(status_l, ("contact_soft_lag", "contact_soft_stall"))
        self.assertLess(len(trace), len(trace_l) - 1, f"visual descent {len(trace)} vs legacy {len(trace_l)}")

        # 3) 流式连续下降：每拍只下发微小目标增量（不再一步一停），同时在真实叠块高度轻触刹车
        mc_smooth = FakeStackMC(150.0)
        contact_s, status_s, trace_s, _ = arm._descend_soft_touch(
            mc_smooth, (160.0, 0.0), [179.0, 0.0, 127.0], 176.0, 100.0,
            step_mm=1.5, speed=12, settle_s=0.0,
            use_5dof_ik=True, force_5dof_ik=True,
            visual_contact_z=145.0, visual_margin_mm=16.0,
            contact_z_ceiling=167.0,
            smooth=True, smooth_tick_s=0.0,
        )
        self.assertIn(status_s, ("contact_soft_lag", "contact_soft_stall"))
        z_stop_s = trace_s[-1]["z_meas"]
        self.assertGreaterEqual(z_stop_s, 145.5)
        self.assertLessEqual(z_stop_s, 150.0, f"smooth stop too early/deep: {z_stop_s}")
        cmd_steps = [round(trace_s[k]["z_cmd"] - trace_s[k + 1]["z_cmd"], 3) for k in range(len(trace_s) - 1)]
        self.assertTrue(cmd_steps, "expected streaming descent trace")
        self.assertLessEqual(max(cmd_steps), 1.2, "per-tick target step should stay tiny")
        self.assertLess(max(cmd_steps[-12:]), 0.4, "near-contact streaming step should be sub-0.4mm")

    def test_hands_free_auto_stereo_dlt_end_to_end(self):
        """端到端验证 100% 免手拖 3D 双目 DLT 标定：任意歪斜机位 + 亮灭差分抗绿块干扰 + 1/2层真实高度 + 底座歪斜补偿。"""
        import math
        import tempfile
        from pathlib import Path
        from integration.auto_stereo import (
            AutoStereoDLT,
            _fit_table_plane_3d,
            _table_normal_to_level_ori,
            detect_led_diff_center,
            fit_projection_matrix_robust,
        )
        from integration.ik_solver import euler_xyz_deg_to_rot
        from integration.stereo_matcher import match_stereo_candidates

        # 1) 验证「亮灯 - 灭灯」差分检测在满屏绿色木块干扰下仍亚像素命中 (< 0.3px)
        rng = np.random.default_rng(42)
        bg = np.full((480, 640, 3), 120, dtype=np.uint8)
        bg[100:220, 100:220] = (40, 210, 40)  # 大块高亮绿色干扰物块
        f_off = bg.copy()
        f_on = bg.copy()
        true_u, true_v = 372.4, 261.7
        ys, xs = np.mgrid[0:480, 0:640]
        blob = 190.0 * np.exp(-((xs - true_u) ** 2 + (ys - true_v) ** 2) / (2.0 * 9.0 ** 2))
        f_on[:, :, 1] = np.clip(f_on[:, :, 1].astype(np.float32) + blob, 0, 255).astype(np.uint8)
        det = detect_led_diff_center(f_off, f_on)
        self.assertIsNotNone(det)
        self.assertLess(math.hypot(det["u"] - true_u, det["v"] - true_v), 0.3)

        # 2) 构造任意歪斜/旋转的真实双目针孔相机
        def make_P(C, target, f=550.0, cx=320.0, cy=240.0, roll_deg=12.0):
            z = target - C
            z /= np.linalg.norm(z)
            up = np.array([1.0, math.tan(math.radians(roll_deg)), 0.0])
            x = np.cross(up, z)
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            R = np.vstack([x, y, z])
            t = -R @ C
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
            return K @ np.hstack([R, t[:, None]])

        P0_true = make_P(np.array([205.0, -55.0, 325.0]), np.array([175.0, 5.0, 20.0]), roll_deg=14.0)
        P1_true = make_P(np.array([195.0, 60.0, 318.0]), np.array([175.0, -5.0, 20.0]), roll_deg=-11.0)

        def proj(P, X):
            Xh = np.hstack([X, np.ones((len(X), 1))])
            uv = Xh @ P.T
            return uv[:, :2] / uv[:, 2:3]

        # 15 个免手拖 3D LED 位姿（Flange z=92/124/156 -> LED z=167/199/231）
        xys = [(182.0, -5.0), (152.0, 32.0), (152.0, -38.0), (208.0, 32.0), (208.0, -38.0)]
        X_cal = np.array([[x, y, z + 75.0] for z in (92.0, 124.0, 156.0) for (x, y) in xys], dtype=np.float64)
        uv0 = proj(P0_true, X_cal) + rng.normal(0.0, 0.25, (len(X_cal), 2))
        uv1 = proj(P1_true, X_cal) + rng.normal(0.0, 0.25, (len(X_cal), 2))

        P0_est, m0, r0 = fit_projection_matrix_robust(X_cal, uv0)
        P1_est, m1, r1 = fit_projection_matrix_robust(X_cal, uv1)
        self.assertLess(r0, 0.8)
        self.assertLess(r1, 0.8)

        # 模拟机械臂底座前倾 3.5° 时的倾斜桌面平面点
        ang = math.radians(3.5)
        n_true = np.array([math.sin(ang), 0.0, math.cos(ang)])
        tbl_pts = np.array([[x, y, -3.0 - math.tan(ang) * (x - 180.0)] for x in (140, 220) for y in (-50, 50)], dtype=float)
        n_est, z_tbl, p_rmse = _fit_table_plane_3d(tbl_pts)
        self.assertLess(p_rmse, 0.1)
        ori_lvl = _table_normal_to_level_ori(n_est, rz_deg=135.0)
        tz_lvl = euler_xyz_deg_to_rot(ori_lvl)[:, 2]
        if tz_lvl[2] > 0:
            tz_lvl = -tz_lvl
        # 吸嘴轴 -tz_lvl 应严格对齐物理桌面法向量 n_true (< 0.2°)
        self.assertLess(math.degrees(math.acos(max(-1.0, min(1.0, float((-tz_lvl) @ n_true))))), 0.2)

        model = AutoStereoDLT(
            P0=P0_est, P1=P1_est, table_z_mm=z_tbl, table_normal=n_est.tolist(),
            table_level_ori=ori_lvl, reproj_rmse_0_px=r0, reproj_rmse_1_px=r1, n_poses=15,
        )
        with tempfile.TemporaryDirectory() as td:
            p = model.save(Path(td) / "auto_stereo_dlt.json")
            m_loaded = AutoStereoDLT.load(p)

        # 3) 验证 1 层 (Z=35mm) 与 2 层 (Z=73mm) 方块全局三角化误差 < 2.0mm 且层数准确！
        for pt_gt, exp_layer in (([145.0, -35.0, 35.0], 1), ([215.0, 45.0, 73.0], 2)):
            u0 = proj(P0_true, np.array([pt_gt]))[0]
            u1 = proj(P1_true, np.array([pt_gt]))[0]
            q, gap, ang_d = m_loaded.triangulate(u0, u1)
            self.assertLess(gap, 1.5)
            self.assertGreater(ang_d, 10.0)
            self.assertLess(float(np.linalg.norm(q[:2] - np.array(pt_gt[:2]))), 2.0)
            lyr = m_loaded.estimate_layer_info(q)
            self.assertEqual(lyr["layers"], exp_layer)

        # 4) 验证无缝接入 match_stereo_candidates
        pt_test = np.array([[180.0, 10.0, 35.0]])
        u0_t = proj(P0_true, pt_test)[0].tolist()
        u1_t = proj(P1_true, pt_test)[0].tolist()
        c0 = [{"id": 0, "center_px": u0_t}]
        c1 = [{"id": 0, "center_px": u1_t}]
        st = match_stereo_candidates(
            c0, c1,
            {"matched": True, "target_id": 0, "score": 0.32, "reason": "matched", "ranking": [{"id": 0, "score": 0.32}]},
            {"matched": True, "target_id": 0, "score": 0.31, "reason": "matched", "ranking": [{"id": 0, "score": 0.31}]},
            None, None, (640, 480), (640, 480), {"max_ray_gap_mm": 10.0, "min_angle_deg": 5.0},
            enforce_geometry=True, auto_stereo=m_loaded,
        )
        self.assertTrue(st.ok, f"Expected DLT stereo match ok, got {st.reason} {st.notes}")
        self.assertLess(float(np.linalg.norm(np.array(st.point_xyz_mm[:2]) - pt_test[0, :2])), 2.0)

    def test_decoupled_rig2_auto_fov_ransac_and_health_gate(self):
        """复现 2 号机换设备场景：镜头后移 +40mm、旋转 180°、混入 160px 贴边坏点 ->
        验证自适应共视区网格 + RANSAC DLT 剔除坏点 + 坏标定健康门禁全部生效！
        """
        import math
        import tempfile
        from pathlib import Path
        from integration.auto_stereo import (
            AutoStereoDLT,
            fit_projection_matrix_robust,
            plan_shared_fov_3d_grid,
        )

        def make_P(C, target, f=540.0, cx=320.0, cy=240.0, roll_deg=175.0):
            z = target - C
            z /= np.linalg.norm(z)
            up = np.array([math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg)), 0.0])
            x = np.cross(up, z)
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            R = np.vstack([x, y, z])
            t = -R @ C
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
            return K @ np.hstack([R, t[:, None]])

        # 2 号机：相机整体比 1 号机偏后 +40mm（瞄准 x=215），且旋转 ~175°！
        P0_r2 = make_P(np.array([225.0, -55.0, 340.0]), np.array([212.0, 0.0, 20.0]), roll_deg=172.0)
        P1_r2 = make_P(np.array([220.0, 58.0, 335.0]), np.array([212.0, 0.0, 20.0]), roll_deg=-176.0)

        def proj(P, X):
            Xh = np.hstack([X, np.ones((len(X), 1))])
            uv = Xh @ P.T
            return uv[:, :2] / uv[:, 2:3]

        # 1) 验证中层探视后 plan_shared_fov_3d_grid 自动把采样区移到 2 号机真实共视区，且全部点严格遵守防戳地+防撞杆包络！
        probe_pts = np.array([[190, 0], [216, 0], [202, 34], [202, -34], [218, 32]], dtype=float)
        P_probe = np.column_stack([probe_pts, np.full(len(probe_pts), 130.0 + 75.0)])
        u0_p = proj(P0_r2, P_probe)
        u1_p = proj(P1_r2, P_probe)
        grid = plan_shared_fov_3d_grid(probe_pts, u0_p, u1_p, 640, 480)
        self.assertGreaterEqual(len(grid), 8)
        for gx, gy, gz in grid:
            self.assertGreaterEqual(gx, 148.0)
            self.assertLessEqual(gx, 222.0)
            self.assertLessEqual(abs(gy), 48.0)
            self.assertGreaterEqual(gz, 104.0)
            self.assertLessEqual(gz, 198.0)
        G_led = np.array([[x, y, z + 75.0] for (x, y, z) in grid], dtype=float)
        # 2 号机自动规划出的采样点中心 X 应自然落向安全盒偏远侧 (~180~215mm)，且跨度充足！
        self.assertGreater(float(np.mean(G_led[:, 0])), 178.0)
        self.assertGreater(float(np.ptp(G_led[:, 0])), 35.0)
        self.assertGreater(float(np.ptp(G_led[:, 1])), 40.0)

        # 2) 混入 2 个 160px 贴边废点（复现 21:55:17 [03/15]），验证 RANSAC DLT 100% 剔除！
        X_all = np.vstack([P_probe, G_led])
        rng = np.random.default_rng(99)
        uv0_all = proj(P0_r2, X_all) + rng.normal(0.0, 0.25, (len(X_all), 2))
        uv1_all = proj(P1_r2, X_all) + rng.normal(0.0, 0.25, (len(X_all), 2))
        uv0_all[0] += np.array([155.0, -110.0])  # 注入极端 190px 坏点
        uv1_all[1] += np.array([-140.0, 120.0])  # 注入极端 184px 坏点

        P0_est, m0, r0 = fit_projection_matrix_robust(X_all, uv0_all)
        P1_est, m1, r1 = fit_projection_matrix_robust(X_all, uv1_all)
        self.assertFalse(bool(m0[0]), "RANSAC must reject 190px outlier in cam0")
        self.assertFalse(bool(m1[1]), "RANSAC must reject 184px outlier in cam1")
        self.assertLess(r0, 0.8)
        self.assertLess(r1, 0.8)

        # 3) 验证坏标定健康门禁（模拟 21:55 的 RMSE=17.88px, table_z=188.5mm 文件 -> load_default 必须返回 None！）
        bad_m = AutoStereoDLT(
            P0=P0_est, P1=P1_est, table_z_mm=188.54, reproj_rmse_0_px=8.74, reproj_rmse_1_px=17.88,
            loo_xy_rmse_mm=20.37, n_poses=9,
        )
        self.assertFalse(bad_m.is_healthy())
        with tempfile.TemporaryDirectory() as td:
            bp = bad_m.save(Path(td) / "bad_dlt.json")
            self.assertIsNone(AutoStereoDLT.load_default(bp))

    def test_global_motion_envelope_guard_prevents_table_stab_ceiling_and_pole(self):
        """验证全局运动包络硬拦截器：放行安全标定/垂直抬升，坚决拦截戳地(z=88)、撞头顶相机(z=225)与撞立柱(x=235,y=0)！"""
        from integration.arm_wrapper import check_joint_path_envelope_safety
        from integration.ik_solver import DEFAULT_IK_SOLVER

        q_mid = DEFAULT_IK_SOLVER.solve_ik_5dof([190.0, 0.0, 130.0]).angles_deg
        q_low_ok = DEFAULT_IK_SOLVER.solve_ik_5dof([190.0, 0.0, 104.0]).angles_deg
        q_hi_ok = DEFAULT_IK_SOLVER.solve_ik_5dof([185.0, -35.0, 158.0]).angles_deg
        q_stab = DEFAULT_IK_SOLVER.solve_ik_5dof([215.0, 20.0, 88.0]).angles_deg
        q_ceil = DEFAULT_IK_SOLVER.solve_ik_5dof([185.0, 0.0, 225.0]).angles_deg
        q_pole_a = DEFAULT_IK_SOLVER.solve_ik_5dof([244.0, -30.0, 110.0]).angles_deg
        q_pole_b = DEFAULT_IK_SOLVER.solve_ik_5dof([244.0, 30.0, 110.0]).angles_deg
        q_table = DEFAULT_IK_SOLVER.solve_ik_5dof([205.0, 55.0, 76.0]).angles_deg
        q_lift = DEFAULT_IK_SOLVER.solve_ik_5dof([205.0, 55.0, 125.0]).angles_deg

        # 1) 安全标定包络内 (130 -> 104, 130 -> 158) 必须通过
        ok1, msg1 = check_joint_path_envelope_safety(q_mid, q_low_ok, min_flange_z=98.0, min_tip_z=16.0)
        ok2, msg2 = check_joint_path_envelope_safety(q_mid, q_hi_ok, min_flange_z=98.0, min_tip_z=16.0)
        self.assertTrue(ok1, msg1)
        self.assertTrue(ok2, msg2)

        # 2) 复现 17:15:39 戳地低层 z=88mm -> 必须硬拦截！
        ok_stab, why_stab = check_joint_path_envelope_safety(q_mid, q_stab, min_flange_z=98.0, min_tip_z=16.0)
        self.assertFalse(ok_stab, f"Expected table stab rejection, got {why_stab}")

        # 3) 头顶相机天花板 z=225mm -> 必须硬拦截！
        ok_ceil, why_ceil = check_joint_path_envelope_safety(q_mid, q_ceil, min_flange_z=98.0, min_tip_z=16.0)
        self.assertFalse(ok_ceil, f"Expected camera ceiling rejection, got {why_ceil}")

        # 4) 复现 17:15:41 远端横穿黑色相机立柱 x=235, y:-35->+35 -> 必须硬拦截！
        ok_pole, why_pole = check_joint_path_envelope_safety(q_pole_a, q_pole_b, min_flange_z=98.0, min_tip_z=16.0)
        self.assertFalse(ok_pole, f"Expected camera pole rejection, got {why_pole}")

        # 5) 从桌面 ArUco#1 (z=76mm) 纯垂直向上拔高至 z=125mm -> 必须放行撤离，绝不锁死机械臂！
        ok_lift, why_lift = check_joint_path_envelope_safety(q_table, q_lift, min_flange_z=93.0, min_tip_z=12.0)
        self.assertTrue(ok_lift, f"Expected upward lift from table allowed, got {why_lift}")

    def test_yellow_board_dense_plane_calibration_in_auto_dlt(self):
        """验证免手拖 DLT 自动校准中的全工作区黄色木板稠密散点平面校准（无 ArUco 也能跑通，消除 5° 底座倾角导致的 ±10mm 纵向误差！）。"""
        import cv2
        import math
        from integration.auto_stereo import AutoStereoDLT, calibrate_yellow_board_plane_dlt

        def make_P(C, target, f=550.0, cx=320.0, cy=240.0):
            z = target - C
            z /= np.linalg.norm(z)
            x = np.cross(np.array([1.0, 0.0, 0.0]), z)
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            R = np.vstack([x, y, z])
            t = -R @ C
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
            return K @ np.hstack([R, t[:, None]])

        P0 = make_P(np.array([195.0, -55.0, 330.0]), np.array([175.0, 0.0, 0.0]))
        P1 = make_P(np.array([195.0, 55.0, 330.0]), np.array([175.0, 0.0, 0.0]))

        # 生成一块 160x160mm、绕 Y 倾 5° 的带木纹黄色工作区底板（在物理 3D 平面上渲染到双目两图）
        tilt = math.radians(5.0)
        n_true = np.array([math.sin(tilt), 0.0, math.cos(tilt)])
        def z_board(x, y):
            return -8.0 - math.tan(tilt) * (x - 175.0)

        # 生成带丰富纹理的木色贴图 (320x320) 对应 X∈[95,255], Y∈[-80,80]
        rng = np.random.default_rng(123)
        tex = np.full((320, 320, 3), (85, 145, 195), dtype=np.uint8)  # BGR 黄木色 (HSV≈18,144,195)
        for _ in range(180):
            p1 = (int(rng.integers(5, 315)), int(rng.integers(5, 315)))
            p2 = (int(rng.integers(5, 315)), int(rng.integers(5, 315)))
            col = (int(rng.integers(60, 105)), int(rng.integers(120, 165)), int(rng.integers(170, 215)))
            cv2.line(tex, p1, p2, col, int(rng.integers(1, 3)))
            cv2.circle(tex, p1, int(rng.integers(2, 6)), col, -1)

        corners_tex = np.array([[0, 0], [319, 0], [319, 319], [0, 319]], dtype=np.float32)
        corners_3d = np.array([
            [95.0, -80.0, z_board(95.0, -80.0)],
            [255.0, -80.0, z_board(255.0, -80.0)],
            [255.0, 80.0, z_board(255.0, 80.0)],
            [95.0, 80.0, z_board(95.0, 80.0)],
        ], dtype=np.float64)

        def render_view(P):
            Xh = np.hstack([corners_3d, np.ones((4, 1))])
            uv = (Xh @ P.T)
            uv = (uv[:, :2] / uv[:, 2:3]).astype(np.float32)
            H = cv2.getPerspectiveTransform(corners_tex, uv)
            canvas = np.full((480, 640, 3), 25, dtype=np.uint8)
            warped = cv2.warpPerspective(tex, H, (640, 480))
            mask = cv2.warpPerspective(np.full((320, 320), 255, dtype=np.uint8), H, (640, 480))
            canvas[mask > 0] = warped[mask > 0]
            return canvas

        bg0 = render_view(P0)
        bg1 = render_view(P1)
        yb = calibrate_yellow_board_plane_dlt(bg0, bg1, P0, P1)
        self.assertIsNotNone(yb)
        self.assertGreaterEqual(yb["board_z_surface"]["n_points"], 100)
        self.assertLess(yb["board_z_surface"]["surface_rmse_mm"], 1.0)
        ang_err = math.degrees(math.acos(max(-1.0, min(1.0, float(yb["table_normal"] @ n_true)))))
        self.assertLess(ang_err, 0.5)

        m = AutoStereoDLT(
            P0=P0, P1=P1, table_z_mm=yb["table_z_mm"], table_normal=yb["table_normal"],
            board_z_surface=yb["board_z_surface"], n_poses=12,
        )
        # 在黄板前后两端各放一个 1 层 (38mm) 和 2 层 (76mm) 木块，验证局部零曲面把 5° 倾斜误差彻底消零 (<1mm)！
        for (bx, by, true_h, exp_l) in ((120.0, -40.0, 38.0, 1), (230.0, 45.0, 76.0, 2)):
            qz = z_board(bx, by) + true_h
            info = m.estimate_layer_info([bx, by, qz])
            self.assertEqual(info["layers"], exp_l)
            self.assertAlmostEqual(info["h_real_mm"], true_h, delta=1.0)


if __name__ == "__main__":
    unittest.main()
