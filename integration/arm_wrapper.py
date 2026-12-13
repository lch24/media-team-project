# -*- coding: utf-8 -*-
"""机械臂安全执行封装（完全对齐 control/ 最新实机标定：tool_xy.json + bins.json + arm_util.py）。

设计目标：
  1. 统一返回结构：success / error_code / final_pose / elapsed_s / stage / message / trajectory；
  2. 真机模式直接复用 control/ 实机跑通的：
       - serial_port.find_arm_port()（自动兼容 Windows COM 口与 macOS /dev/cu.usbserial*）
       - control/data/tool_xy.json（自动扣减吸盘偏心 target_xy = Q - tool，并配套竖直姿态）
       - control/data/bins.json（支持精准投放至 binA / binB / binC / binD）
       - arm_util 的 approach_z / move_to / align_xy / align_z / descend_to_contact_ex / set_pump
       - 启动与结束自动停放至 binD 上方安全避让位（不挡相机）
  3. 离线 Mock 模式同步仿真相同的 tool_xy 修正与 4 箱子投放轨迹，方便无真机开发与答辩演示。
"""

from __future__ import annotations

import glob
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTROL_DIR = REPO_ROOT / "control"
if str(CONTROL_DIR) not in sys.path:
    sys.path.insert(0, str(CONTROL_DIR))


JOINT_LIMITS: list[tuple[float, float]] = [
    (-165.0, 165.0),
    (-139.0, 139.0),
    (-165.0, 165.0),
    (-165.0, 165.0),
    (-165.0, 165.0),
    (-170.0, 170.0),
]


def _angles_within_limits(angles: Any) -> bool:
    if not isinstance(angles, (list, tuple)) or len(angles) != 6:
        return False
    for i, v in enumerate(angles):
        fv = float(v)
        if fv == -1.0:
            return False
        lo, hi = JOINT_LIMITS[i]
        if fv < lo or fv > hi:
            return False
    return True


def _format_serial_hint(exc: Exception) -> str:
    msg = str(exc)
    if "multiple access" in msg.lower() or "returned no data" in msg.lower():
        return f"{msg}（串口被占用或断开：请先关闭「直线校准工具」等其他占用机械臂串口的窗口）"
    return msg


def _resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (REPO_ROOT / p)


def load_tool_offset(path: str | Path = "control/data/tool_xy.json") -> tuple[float, float, list[float]]:
    p = _resolve_path(path)
    if not p.exists():
        return 0.0, 0.0, [-179.12, 1.1, 66.8]
    data = json.loads(p.read_text(encoding="utf-8"))
    ori = data.get("orientation") or [-179.12, 1.1, 66.8]
    return float(data.get("dx", 0.0)), float(data.get("dy", 0.0)), [float(v) for v in ori]


def load_bin_poses(path: str | Path = "control/data/bins.json") -> dict[str, dict[str, Any]]:
    p = _resolve_path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return {k: data[k] for k in ("binA", "binB", "binC", "binD") if k in data}


def detect_arm_port(explicit_port: Optional[str] = None) -> Optional[str]:
    if explicit_port:
        return explicit_port
    try:
        from serial_port import find_arm_port

        found = find_arm_port()
        if found:
            return found
    except Exception:
        pass
    mac_ports = sorted(glob.glob("/dev/cu.usbserial*"))
    return mac_ports[0] if mac_ports else None


@dataclass
class ArmActionResult:
    success: bool
    error_code: int
    final_pose: Optional[list[float]]
    elapsed_s: float
    stage: str
    message: str = ""
    bin_name: Optional[str] = None
    target_flange_xy: Optional[list[float]] = None
    trajectory: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "error_code": self.error_code,
            "final_pose": self.final_pose,
            "elapsed_s": round(self.elapsed_s, 3),
            "stage": self.stage,
            "message": self.message,
            "bin_name": self.bin_name,
            "target_flange_xy": self.target_flange_xy,
            "trajectory": list(self.trajectory),
        }


class MockArmController:
    """无真机时的仿真机械臂，完整模拟 tool_xy 修正与 binA~binD 投放轨迹。"""

    def __init__(
        self,
        arm_cfg: dict[str, Any],
        orientation: Optional[Sequence[float]] = None,
        *,
        tool_path: str | Path = "control/data/tool_xy.json",
        bins_path: str | Path = "control/data/bins.json",
    ):
        self.cfg = dict(arm_cfg)
        self.tool_path = tool_path
        self.bins_path = bins_path
        dx, dy, tool_ori = load_tool_offset(tool_path)
        self.dx, self.dy = dx, dy
        self.orientation = [float(v) for v in (orientation or tool_ori)]
        bins = load_bin_poses(bins_path)
        park_bin = self.cfg.get("park_bin", "binD")
        park = bins.get(park_bin) or {"x": 129.5, "y": -155.5, "z": 170.0}
        self.current_pose = [float(park["x"]), float(park["y"]), 170.0] + self.orientation
        self.pump_on = False

    def move_to_away(self) -> ArmActionResult:
        t0 = time.perf_counter()
        bins = load_bin_poses(self.bins_path)
        park_bin = self.cfg.get("park_bin", "binD")
        park = bins.get(park_bin) or {"x": 129.5, "y": -155.5, "z": 170.0}
        self.current_pose = [float(park["x"]), float(park["y"]), 170.0] + self.orientation
        return ArmActionResult(
            success=True,
            error_code=0,
            final_pose=list(self.current_pose),
            elapsed_s=time.perf_counter() - t0,
            stage="park",
            message=f"[MOCK] 已停放到 {park_bin} 上方 (z=170)，不挡相机",
            bin_name=park_bin,
            trajectory=[f"park_above({park_bin}: {park['x']:.1f}, {park['y']:.1f}, 170.0)"],
        )

    def pick_and_place(
        self,
        point_xyz_mm: Sequence[float],
        place_pose: Optional[Sequence[float]] = None,
        *,
        bin_name: Optional[str] = None,
        hover_only: bool = False,
    ) -> ArmActionResult:
        t0 = time.perf_counter()
        dx, dy, tool_ori = load_tool_offset(self.tool_path)
        self.dx, self.dy, self.orientation = dx, dy, tool_ori

        qx, qy = float(point_xyz_mm[0]), float(point_xyz_mm[1])
        tx, ty = qx - dx, qy - dy
        fast_z = float(self.cfg.get("fast_z", 180.0))
        floor_z = float(self.cfg.get("pick_floor_z", 120.0))

        target_bin = bin_name or self.cfg.get("default_bin", "binA")
        bins = load_bin_poses(self.bins_path)
        bin_pose = bins.get(target_bin)
        if place_pose is not None:
            dest_xy = [float(place_pose[0]), float(place_pose[1])]
        elif bin_pose is not None:
            dest_xy = [float(bin_pose["x"]), float(bin_pose["y"])]
        else:
            dest_xy = [137.5, 172.7]

        steps = [
            f"apply_tool_offset(Q=({qx:.1f},{qy:.1f}) - tool=({dx:.1f},{dy:.1f}) -> flange=({tx:.1f},{ty:.1f}))",
            f"approach_and_fast_z({tx:.1f}, {ty:.1f}, {fast_z:.0f})",
        ]
        self.current_pose = [tx, ty, fast_z] + self.orientation
        if hover_only:
            return ArmActionResult(
                success=True,
                error_code=0,
                final_pose=list(self.current_pose),
                elapsed_s=time.perf_counter() - t0,
                stage="hover",
                message=f"[MOCK] 仅悬停完成（目标箱子={target_bin}）",
                bin_name=target_bin,
                target_flange_xy=[round(tx, 1), round(ty, 1)],
                trajectory=steps,
            )

        steps.extend([
            "align_xy & ori_check",
            f"pump_on -> descend_to_contact(floor={floor_z:.0f})",
            f"lift -> move_above_{target_bin}({dest_xy[0]:.1f}, {dest_xy[1]:.1f})",
            f"release_at_{target_bin}(z_contact+5, pump_off_release)",
            f"return_park({self.cfg.get('park_bin', 'binD')})",
        ])
        park_bin = self.cfg.get("park_bin", "binD")
        park = bins.get(park_bin) or {"x": 129.5, "y": -155.5}
        self.current_pose = [float(park["x"]), float(park["y"]), 170.0] + self.orientation
        self.pump_on = False
        return ArmActionResult(
            success=True,
            error_code=0,
            final_pose=list(self.current_pose),
            elapsed_s=time.perf_counter() - t0,
            stage="done",
            message=f"[MOCK] 模拟完整吸取并投放至 {target_bin} 成功",
            bin_name=target_bin,
            target_flange_xy=[round(tx, 1), round(ty, 1)],
            trajectory=steps,
        )

    def emergency_recover(self) -> ArmActionResult:
        self.pump_on = False
        return self.move_to_away()

    def probe_and_suck_point(
        self,
        point_xyz_mm: Sequence[float],
        *,
        label: str = "ArUco#1",
        start_z: float = 135.0,
        floor_z: float = 74.0,
        step_mm: float = 1.5,
        speed: int = 10,
        settle_s: float = 0.35,
        lag_threshold_mm: float = 3.5,
        stall_threshold_mm: float = 0.35,
        suck_hold_s: float = 2.0,
        log_cb=None,
    ) -> tuple[ArmActionResult, dict[str, Any]]:
        t0 = time.perf_counter()
        dx, dy, ori = load_tool_offset(self.tool_path)
        tx, ty = float(point_xyz_mm[0]) - dx, float(point_xyz_mm[1]) - dy
        diag = {
            "label": label,
            "mode": "mock",
            "Q": [round(float(v), 2) for v in point_xyz_mm],
            "tool_offset": [round(dx, 2), round(dy, 2)],
            "target_flange_xy": [round(tx, 2), round(ty, 2)],
            "contact_status": "mock_contact",
            "contact_pose": [round(tx, 2), round(ty, 2), 81.0] + ori,
            "z_trace": [],
        }
        res = ArmActionResult(
            True, 0, diag["contact_pose"], time.perf_counter() - t0, "aruco_test",
            f"[MOCK] 模拟贴合 {label} 后开泵测试完成 (flange=({tx:.1f},{ty:.1f}), z=81.0)",
            target_flange_xy=[round(tx, 1), round(ty, 1)],
            trajectory=[f"hover({tx:.1f},{ty:.1f},{start_z:.0f})", "descend_pump_off", "contact_z=81.0", "pump_on_2s", "park"],
        )
        return res, diag


class RealArmController:
    """myCobot 280 M5 真机控制器：直接复用 control/arm_util.py、tool_xy.json 与 bins.json。"""

    def __init__(
        self,
        arm_cfg: dict[str, Any],
        orientation: Optional[Sequence[float]] = None,
        *,
        tool_path: str | Path = "control/data/tool_xy.json",
        bins_path: str | Path = "control/data/bins.json",
    ):
        self.cfg = dict(arm_cfg)
        self.tool_path = tool_path
        self.bins_path = bins_path
        _, _, tool_ori = load_tool_offset(tool_path)
        self.orientation = [float(v) for v in (orientation or tool_ori)]

    def _open(self):
        from pymycobot.mycobot280 import MyCobot280

        port = detect_arm_port(self.cfg.get("port"))
        if not port:
            raise RuntimeError("未找到机械臂串口，请确认 Type-C 已连接且屏幕处于 USB UART -> Atom: ok")
        baud = int(self.cfg.get("baud", 115200))
        last_err = None
        for _ in range(3):
            try:
                mc = MyCobot280(port, baud, timeout=0.5)
                time.sleep(0.5)
                if mc.is_power_on() != 1:
                    mc.power_on()
                    time.sleep(1.2)
                try:
                    mc.clear_error_information()
                    time.sleep(0.2)
                except Exception:
                    pass
                return mc
            except Exception as exc:
                last_err = exc
                time.sleep(0.6)
        raise RuntimeError(f"打开串口 {port} 失败: {last_err}")

    def _safe_move_to(
        self,
        mc,
        xyz: Sequence[float],
        ori: Sequence[float],
        speed: int = 15,
        timeout: float = 12.0,
        tol_deg: float = 2.5,
    ) -> Optional[list[float]]:
        """带关节限位检查与关节角到位等待的安全移动（避免 wait_settled 提前返回或 J2 超限报错）。"""
        import arm_util as au

        angles = au.read_angles(mc)
        if angles is None:
            return None
        target = [float(xyz[0]), float(xyz[1]), float(xyz[2])] + [float(v) for v in ori]
        ik = mc.solve_inv_kinematics(target, angles)
        if not _angles_within_limits(ik):
            return None
        ik_f = [float(v) for v in ik]
        mc.send_angles(ik_f, int(speed), _async=True)
        au.wait_angles(mc, ik_f, tol=tol_deg, timeout=timeout, poll=0.15)
        return au.read_coords(mc)

    def _safe_approach_z(
        self,
        mc,
        xy: Sequence[float],
        ori: Sequence[float],
        candidates: Sequence[float],
    ) -> Optional[float]:
        """带关节限位检查的可达高度搜索。"""
        import arm_util as au

        angles = au.read_angles(mc)
        if angles is None:
            return None
        for z in candidates:
            ik = mc.solve_inv_kinematics(
                [float(xy[0]), float(xy[1]), float(z)] + [float(v) for v in ori],
                angles,
            )
            if _angles_within_limits(ik):
                return float(z)
        return None

    def _descend_soft_touch(
        self,
        mc,
        xy: Sequence[float],
        ori: Sequence[float],
        z_start: float,
        z_floor: float,
        *,
        step_mm: float = 1.5,
        speed: int = 10,
        settle_s: float = 0.32,
        rel_lag_thresh_mm: float = 2.0,
        hard_rel_lag_mm: float = 3.2,
        stall_dz_mm: float = 0.35,
        log_cb=None,
    ) -> tuple[Optional[list[float]], str, list[dict[str, Any]], Optional[float]]:
        """关泵相对基线轻触下压：先测空中自重下垂基线 baseline_lag，相对基线突增即轻触刹车。

        解决 myCobot 自由下落时约 -4mm 自重下垂导致绝对 lag 判据过度压扁软吸嘴 8~10mm 的问题。
        返回 (contact_pose, status, z_trace, baseline_lag)。
        """
        import arm_util as au

        def emit(text: str) -> None:
            if callable(log_cb):
                try:
                    log_cb(text)
                except Exception:
                    pass

        z_cmd = float(z_start)
        last_z = float(z_start)
        free_lags: list[float] = []
        baseline_lag: Optional[float] = None
        rel_lag_hits = 0
        stall_hits = 0
        z_trace: list[dict[str, Any]] = []
        status = "floor_reached"
        contact_pose = None
        n_steps = max(1, int(round((z_cmd - float(z_floor)) / float(step_mm))))

        for i in range(1, n_steps + 1):
            z_cmd -= float(step_mm)
            ang = au.read_angles(mc)
            if ang is None:
                status = "read_fail"
                break
            ik = mc.solve_inv_kinematics([float(xy[0]), float(xy[1]), z_cmd] + [float(v) for v in ori], ang)
            if not _angles_within_limits(ik):
                status = "no_ik_or_limit"
                contact_pose = au.read_coords(mc)
                emit(f"  [Z步{i:02d}] z_cmd={z_cmd:.1f} IK无解或关节超限，停止下压")
                break
            mc.send_angles([float(v) for v in ik], int(speed), _async=True)
            time.sleep(float(settle_s))

            c = au.read_coords(mc)
            err = mc.get_error_information()
            if c is None:
                status = "read_fail"
                break

            lag = c[2] - z_cmd
            dz = last_z - c[2]
            step_drift = max(au.ang_diff(c[3 + j], ori[j]) for j in range(3))

            # 动态维护空中自重下垂基线（前 3 步先采集；后续仅在未明显受阻时滑动更新）
            if len(free_lags) < 3:
                free_lags.append(lag)
                baseline_lag = float(statistics.median(free_lags))
                rel_lag = 0.0
            else:
                baseline_lag = float(statistics.median(free_lags[-8:]))
                rel_lag = lag - baseline_lag
                if rel_lag < 1.1 and dz >= 0.4:
                    free_lags.append(lag)

            rec = {
                "step": i,
                "z_cmd": round(z_cmd, 2),
                "x": round(c[0], 2),
                "y": round(c[1], 2),
                "z_act": round(c[2], 2),
                "lag_mm": round(lag, 2),
                "baseline_lag_mm": round(baseline_lag, 2),
                "rel_lag_mm": round(rel_lag, 2),
                "dz_down_mm": round(dz, 2),
                "drift_deg": round(step_drift, 2),
                "err": int(err) if isinstance(err, int) else err,
            }
            z_trace.append(rec)

            if i % 4 == 0 or rel_lag >= 1.4 or dz < 0.4 or err not in (0, None):
                emit(
                    f"  [Z步{i:02d}] 目标z={z_cmd:.1f} 实际z={c[2]:.1f} "
                    f"(相对滞后={rel_lag:+.1f}mm/基线={baseline_lag:+.1f}, 本步下移={dz:+.1f}mm, err={err})"
                )

            if err in (1, 2, 3, 4, 5, 6, 16, 17, 18, 19, 32, 33):
                status = f"blocked_error({err})"
                contact_pose = c
                break
            if step_drift > 8.0:
                status = "blocked_drift"
                contact_pose = c
                break

            if i >= 4:
                if rel_lag >= float(hard_rel_lag_mm):
                    status = "contact_soft_lag"
                    contact_pose = c
                    break
                if rel_lag >= float(rel_lag_thresh_mm):
                    rel_lag_hits += 1
                    if rel_lag_hits >= 2:
                        status = "contact_soft_lag"
                        contact_pose = c
                        break
                else:
                    rel_lag_hits = 0

                if dz < float(stall_dz_mm) and rel_lag >= 1.2:
                    stall_hits += 1
                    if stall_hits >= 2:
                        status = "contact_soft_stall"
                        contact_pose = c
                        break
                else:
                    stall_hits = 0

            last_z = c[2]

        if contact_pose is None:
            contact_pose = au.read_coords(mc)
        return contact_pose, status, z_trace, baseline_lag

    def _park_above_bin_d(self, mc) -> Optional[list[float]]:
        import arm_util as au

        bins = load_bin_poses(self.bins_path)
        park_bin = self.cfg.get("park_bin", "binD")
        pose = bins.get(park_bin)
        # 优先使用当前标定姿态（避免无意义大角度旋转 J6），不可达时回退到 au.PICK_ORI
        park_ori = list(self.orientation) if len(self.orientation) == 3 else [float(v) for v in au.PICK_ORI]
        if pose is None:
            target_xy = (150.0, -170.0)
            base_z = 170.0
        else:
            target_xy = (float(pose["x"]), float(pose["y"]))
            base_z = float(pose["z"])

        cur = au.read_coords(mc)
        if cur is not None:
            high = self._safe_approach_z(
                mc, (cur[0], cur[1]), cur[3:6],
                candidates=(240.0, 230.0, 220.0, 210.0, 200.0, 190.0, 180.0),
            )
            if high is not None and high > cur[2] + 5.0:
                self._safe_move_to(mc, [cur[0], cur[1], high], cur[3:6], 16)

        park_high = self._safe_approach_z(
            mc, target_xy, park_ori,
            candidates=(230.0, 220.0, 210.0, 200.0, 190.0, 180.0, 170.0, 160.0),
        )
        if park_high is None:
            park_ori = [float(v) for v in au.PICK_ORI]
            park_high = self._safe_approach_z(
                mc, target_xy, park_ori,
                candidates=(230.0, 220.0, 210.0, 200.0, 190.0, 180.0, 170.0, 160.0),
            )
        if park_high is None:
            return au.read_angles(mc)
        hover = min(park_high, max(170.0, base_z + 30.0))
        self._safe_move_to(mc, [target_xy[0], target_xy[1], park_high], park_ori, 16)
        if park_high - hover > 3.0:
            self._safe_move_to(mc, [target_xy[0], target_xy[1], hover], park_ori, 12)
        return au.read_angles(mc)

    def move_to_away(self) -> ArmActionResult:
        t0 = time.perf_counter()
        import arm_util as au

        park_bin = self.cfg.get("park_bin", "binD")
        mc = self._open()
        try:
            self._park_above_bin_d(mc)
            final = au.read_coords(mc)
            return ArmActionResult(
                True, 0, final, time.perf_counter() - t0, "park",
                f"已安全停放到 {park_bin} 上方（不挡相机）", bin_name=park_bin,
            )
        except Exception as exc:
            return ArmActionResult(False, -99, None, time.perf_counter() - t0, "park", str(exc), bin_name=park_bin)
        finally:
            try:
                mc.close()
            except Exception:
                pass

    def pick_and_place(
        self,
        point_xyz_mm: Sequence[float],
        place_pose: Optional[Sequence[float]] = None,
        *,
        bin_name: Optional[str] = None,
        hover_only: bool = False,
    ) -> ArmActionResult:
        t0 = time.perf_counter()
        import arm_util as au

        dx, dy, ori = load_tool_offset(self.tool_path)
        self.orientation = ori
        target_xy = [float(point_xyz_mm[0]) - dx, float(point_xyz_mm[1]) - dy]
        fast_z_cfg = float(self.cfg.get("fast_z", 180.0))
        floor_z = float(self.cfg.get("pick_floor_z", 120.0))
        max_drift = float(self.cfg.get("max_ori_drift_deg", 10.0))

        target_bin = bin_name or self.cfg.get("default_bin", "binA")
        bins = load_bin_poses(self.bins_path)
        bin_pose = bins.get(target_bin)
        if not hover_only and place_pose is None and bin_pose is None:
            return ArmActionResult(
                False, -10, None, time.perf_counter() - t0, "validate_bin",
                f"目标箱子 {target_bin} 尚未在 control/data/bins.json 中记录",
                bin_name=target_bin, target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)],
            )

        if place_pose is not None:
            dest_xy = [float(place_pose[0]), float(place_pose[1])]
            dest_ori = list(ori)
        elif bin_pose is not None:
            dest_xy = [float(bin_pose["x"]), float(bin_pose["y"])]
            dest_ori = [float(bin_pose["rx"]), float(bin_pose["ry"]), float(bin_pose["rz"])]
        else:
            dest_xy, dest_ori = [137.5, 172.7], list(ori)

        steps: list[str] = [f"target_flange_xy=({target_xy[0]:.1f},{target_xy[1]:.1f})"]
        mc = self._open()
        holding = False
        pick_xy = None
        z_contact = None
        az = 220.0
        start_angles = au.read_angles(mc)

        try:
            au.set_pump(mc, False)
            # 1. 找到目标上方安全可达高度并移到上方
            az = self._safe_approach_z(
                mc, target_xy, ori,
                candidates=(260.0, 250.0, 240.0, 230.0, 220.0, 210.0, 200.0, 190.0, 180.0),
            )
            if az is None:
                return ArmActionResult(
                    False, 32, au.read_coords(mc), time.perf_counter() - t0, "approach",
                    "目标上方没有可达高度", bin_name=target_bin,
                    target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)], trajectory=steps,
                )

            if self._safe_move_to(mc, [target_xy[0], target_xy[1], az], ori, 15) is None:
                return ArmActionResult(
                    False, 32, au.read_coords(mc), time.perf_counter() - t0, "hover",
                    "目标上方 IK 无解或超限", bin_name=target_bin,
                    target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)], trajectory=steps,
                )
            steps.append(f"hover_z({az:.0f})")

            # 2. 快下到安全预接触高度（默认 165）并做 XY 闭环微调
            fast_z = min(fast_z_cfg, az - 10.0) if az > fast_z_cfg + 10.0 else az
            if abs(az - fast_z) > 2.0:
                if self._safe_move_to(mc, [target_xy[0], target_xy[1], fast_z], ori, 16) is None:
                    return ArmActionResult(
                        False, 32, au.read_coords(mc), time.perf_counter() - t0, "fast_descend",
                        "快下 IK 无解或超限", bin_name=target_bin,
                        target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)], trajectory=steps,
                    )
            aligned = au.align_xy(mc, target_xy, ori, speed=8, tol=0.6, rounds=3)
            if aligned is None:
                return ArmActionResult(
                    False, -3, au.read_coords(mc), time.perf_counter() - t0, "align_xy",
                    "XY 闭环修正失败", bin_name=target_bin,
                    target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)], trajectory=steps,
                )
            drift = max(au.ang_diff(aligned[3 + i], ori[i]) for i in range(3))
            if drift > max_drift:
                if self._safe_move_to(mc, [target_xy[0], target_xy[1], aligned[2]], ori, 14, tol_deg=3.0) is not None:
                    aligned = au.align_xy(mc, target_xy, ori, speed=8, tol=0.8, rounds=2) or au.read_coords(mc)
                    if aligned is not None:
                        drift = max(au.ang_diff(aligned[3 + i], ori[i]) for i in range(3))

            steps.append(f"align_xy(drift={drift:.1f}deg)")
            if drift > max_drift:
                actual_ori = [round(v, 1) for v in aligned[3:6]]
                want_ori = [round(v, 1) for v in ori]
                return ArmActionResult(
                    False, -4, aligned, time.perf_counter() - t0, "ori_check",
                    f"腕部姿态偏差过大 ({drift:.1f}° > {max_drift}°)，实际={actual_ori} 期望={want_ori}，请先点右上角【停放避让(binD)】再试",
                    bin_name=target_bin, target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)],
                    trajectory=steps,
                )

            if hover_only:
                return ArmActionResult(
                    True, 0, aligned, time.perf_counter() - t0, "hover",
                    f"仅悬停完成（目标箱子={target_bin}）", bin_name=target_bin,
                    target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)], trajectory=steps,
                )

            # 3. 关泵相对基线轻触下压，贴住表面后再开泵吸附（避免空中误吸和过度压扁软吸嘴）
            contact, status, _, base_lag = self._descend_soft_touch(
                mc, (aligned[0], aligned[1]), ori, aligned[2], floor_z,
                step_mm=1.5, speed=10, settle_s=0.30, rel_lag_thresh_mm=2.0,
            )
            steps.append(f"soft_touch({status},z={contact[2]:.1f})" if contact is not None else f"soft_touch({status})")
            if contact is None or status == "read_fail":
                au.set_pump(mc, False)
                self._safe_move_to(mc, [aligned[0], aligned[1], az], ori, 15)
                return ArmActionResult(
                    False, -5, au.read_coords(mc), time.perf_counter() - t0, "descend",
                    f"下压中读不到坐标 ({status})，已关泵回撤",
                    bin_name=target_bin, target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)],
                    trajectory=steps,
                )
            if status == "floor_reached":
                au.set_pump(mc, False)
                self._safe_move_to(mc, [aligned[0], aligned[1], az], ori, 15)
                return ArmActionResult(
                    False, -6, contact, time.perf_counter() - t0, "descend",
                    f"降到安全下限 z={floor_z:.0f}mm 仍未触及物块（实际z={contact[2]:.1f}mm），未开泵，已安全回撤",
                    bin_name=target_bin, target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)],
                    trajectory=steps,
                )

            # 贴合成功 -> 稳住再开泵，稍停 0.6s 建负压吸牢
            try:
                mc.clear_error_information()
            except Exception:
                pass
            au.hold_current(mc, ori)
            au.set_pump(mc, True)
            time.sleep(0.6)

            z_contact = float(contact[2])
            pick_xy = [float(aligned[0]), float(aligned[1])]
            holding = True

            # 4. 抬起并移到指定箱子上方
            dest_az = self._safe_approach_z(
                mc, dest_xy, dest_ori,
                candidates=(240.0, 230.0, 220.0, 210.0, 200.0, 190.0, 180.0, 170.0, 160.0, 150.0),
            )
            if dest_az is None:
                dest_ori = list(ori)
                dest_az = self._safe_approach_z(
                    mc, dest_xy, dest_ori,
                    candidates=(240.0, 230.0, 220.0, 210.0, 200.0, 190.0, 180.0, 170.0, 160.0, 150.0),
                )
            if dest_az is None:
                raise RuntimeError(f"箱子 {target_bin} 超出可达范围")

            self._safe_move_to(mc, [pick_xy[0], pick_xy[1], az], ori, 12)
            steps.append(f"lift({az:.0f})")
            if self._safe_move_to(mc, [dest_xy[0], dest_xy[1], dest_az], dest_ori, 15) is None:
                raise RuntimeError(f"移动到 {target_bin} 上方 IK 无解")
            steps.append(f"move_{target_bin}({dest_xy[0]:.1f},{dest_xy[1]:.1f},{dest_az:.0f})")

            # 5. 在箱子上方闭环下降至 z_contact + 5 释放
            z_release = z_contact + 5.0
            au.align_z(mc, dest_xy, dest_ori, z_release, tol=3.0, rounds=3, speed=6)
            au.align_xy(mc, dest_xy, dest_ori, speed=6, tol=0.5, rounds=3)
            actual = au.read_coords(mc)
            if actual is not None and actual[2] < z_release - 5.0:
                self._safe_move_to(mc, [dest_xy[0], dest_xy[1], z_release + 10.0], dest_ori, 8)
            au.set_pump(mc, False)
            holding = False
            time.sleep(0.5)
            self._safe_move_to(mc, [dest_xy[0], dest_xy[1], dest_az], dest_ori, 15)
            steps.append(f"release_at_{target_bin}")

            # 6. 回到 binD 上方安全停放位
            self._park_above_bin_d(mc)
            steps.append("park")
            return ArmActionResult(
                True, 0, au.read_coords(mc), time.perf_counter() - t0, "done",
                f"吸取并成功投放至 {target_bin}",
                bin_name=target_bin, target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)],
                trajectory=steps,
            )
        except Exception as exc:
            # 异常安全回退：先尝试放回原处并确保关泵泄压
            try:
                if holding and pick_xy is not None and z_contact is not None:
                    au.move_to(mc, [pick_xy[0], pick_xy[1], z_contact + 5.0], ori, 8)
                au.set_pump(mc, False)
                steps.append("emergency_pump_off")
            except Exception:
                pass
            try:
                if start_angles is not None:
                    mc.send_angles([float(v) for v in start_angles], 18, _async=True)
                    au.wait_angles(mc, [float(v) for v in start_angles], timeout=15.0)
                else:
                    self._park_above_bin_d(mc)
                steps.append("emergency_park")
            except Exception:
                pass
            return ArmActionResult(
                False, -99, au.read_coords(mc), time.perf_counter() - t0, "recover",
                _format_serial_hint(exc), bin_name=target_bin,
                target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)],
                trajectory=steps,
            )
        finally:
            try:
                mc.close()
            except Exception:
                pass

    def probe_and_suck_point(
        self,
        point_xyz_mm: Sequence[float],
        *,
        label: str = "ArUco#1",
        start_z: float = 135.0,
        floor_z: float = 74.0,
        step_mm: float = 1.5,
        speed: int = 10,
        settle_s: float = 0.35,
        lag_threshold_mm: float = 3.5,
        stall_threshold_mm: float = 0.35,
        suck_hold_s: float = 2.0,
        log_cb=None,
    ) -> tuple[ArmActionResult, dict[str, Any]]:
        """Z 轴贴合诊断测试：先关泵缓慢下压，记录每步 z_cmd/z_act/lag/dz，确认贴住表面后再开泵吸住验证。"""
        t0 = time.perf_counter()
        import arm_util as au

        def emit(text: str) -> None:
            if callable(log_cb):
                try:
                    log_cb(text)
                except Exception:
                    pass

        dx, dy, ori = load_tool_offset(self.tool_path)
        self.orientation = ori
        target_xy = [float(point_xyz_mm[0]) - dx, float(point_xyz_mm[1]) - dy]
        max_drift = float(self.cfg.get("max_ori_drift_deg", 10.0))

        diag: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "label": label,
            "mode": "real",
            "Q": [round(float(v), 2) for v in point_xyz_mm],
            "tool_offset": [round(dx, 2), round(dy, 2)],
            "ori_target": [round(float(v), 2) for v in ori],
            "target_flange_xy": [round(target_xy[0], 2), round(target_xy[1], 2)],
            "start_z_cfg": start_z,
            "floor_z_cfg": floor_z,
            "step_mm": step_mm,
            "settle_s": settle_s,
            "aligned_pose": None,
            "contact_pose": None,
            "contact_status": None,
            "z_trace": [],
        }

        # 安全保护：防止误识别把机械臂带飞
        if not (90.0 <= target_xy[0] <= 275.0 and -110.0 <= target_xy[1] <= 120.0):
            msg = f"{label} 计算出的法兰目标 ({target_xy[0]:.1f}, {target_xy[1]:.1f}) 超出安全测试区，已取消"
            return ArmActionResult(False, -11, None, time.perf_counter() - t0, "validate", msg), diag

        steps: list[str] = [f"target_flange=({target_xy[0]:.1f},{target_xy[1]:.1f})"]
        mc = self._open()
        az = 210.0
        try:
            au.set_pump(mc, False)
            emit(f"[{label}测试] 目标 Q=({point_xyz_mm[0]:.1f},{point_xyz_mm[1]:.1f},{point_xyz_mm[2]:.1f}) -> 法兰目标=({target_xy[0]:.1f},{target_xy[1]:.1f})")

            # 1. 安全移到上方并精准降到测试起始高度 start_z（关泵状态，用关节角等待确保真的降到位）
            az = self._safe_approach_z(
                mc, target_xy, ori,
                candidates=(240.0, 230.0, 220.0, 210.0, 200.0, 190.0, 180.0, 160.0),
            )
            if az is None:
                return ArmActionResult(False, 32, au.read_coords(mc), time.perf_counter() - t0, "approach", f"{label} 上方无可达高度"), diag

            if self._safe_move_to(mc, [target_xy[0], target_xy[1], az], ori, 15) is None:
                return ArmActionResult(False, 32, au.read_coords(mc), time.perf_counter() - t0, "hover", f"{label} 上方 IK 无解"), diag
            steps.append(f"hover_z({az:.0f})")

            z0_move = min(float(start_z), az - 10.0) if az > start_z + 10.0 else az
            if abs(az - z0_move) > 2.0:
                if self._safe_move_to(mc, [target_xy[0], target_xy[1], z0_move], ori, 15) is None:
                    return ArmActionResult(False, 32, au.read_coords(mc), time.perf_counter() - t0, "start_z", f"下降到起始高度 z={z0_move:.0f} IK 无解"), diag

            # 2. XY 闭环对齐 + 腕姿复核
            aligned = au.align_xy(mc, target_xy, ori, speed=8, tol=0.6, rounds=3)
            if aligned is None:
                return ArmActionResult(False, -3, au.read_coords(mc), time.perf_counter() - t0, "align_xy", "XY 闭环对准失败"), diag
            drift = max(au.ang_diff(aligned[3 + i], ori[i]) for i in range(3))
            if drift > max_drift:
                if self._safe_move_to(mc, [target_xy[0], target_xy[1], aligned[2]], ori, 14, tol_deg=3.0) is not None:
                    aligned = au.align_xy(mc, target_xy, ori, speed=8, tol=0.8, rounds=2) or au.read_coords(mc)
                    if aligned is not None:
                        drift = max(au.ang_diff(aligned[3 + i], ori[i]) for i in range(3))

            diag["aligned_pose"] = [round(v, 2) for v in aligned]
            diag["aligned_drift_deg"] = round(drift, 2)
            emit(
                f"[{label}测试] 预对准完成：实际=({aligned[0]:.1f},{aligned[1]:.1f},{aligned[2]:.1f}), "
                f"XY差=({aligned[0]-target_xy[0]:+.1f},{aligned[1]-target_xy[1]:+.1f})mm, 姿态差={drift:.1f}°"
            )
            if drift > max_drift:
                return ArmActionResult(
                    False, -4, aligned, time.perf_counter() - t0, "ori_check",
                    f"腕部姿态偏差过大 ({drift:.1f}° > {max_drift}°)，请先点【停放避让(binD)】再试",
                    target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)],
                ), diag

            # 3. 关泵相对基线轻触下压（相对空中自重基线突增 +2.0mm 立即刹车，不把软吸嘴压扁！）
            emit(f"[{label}测试] 开始【关泵轻触】慢速下压：z={aligned[2]:.1f} -> 下限 {floor_z:.1f}mm（相对基线阈值 +2.0mm）...")
            contact_pose, contact_status, z_trace, base_lag = self._descend_soft_touch(
                mc,
                (aligned[0], aligned[1]),
                ori,
                aligned[2],
                floor_z,
                step_mm=step_mm,
                speed=speed,
                settle_s=settle_s,
                rel_lag_thresh_mm=2.0,
                hard_rel_lag_mm=3.2,
                stall_dz_mm=stall_threshold_mm,
                log_cb=emit,
            )
            diag["baseline_lag_mm"] = round(base_lag, 2) if base_lag is not None else None
            diag["z_trace"] = z_trace
            diag["contact_status"] = contact_status
            diag["contact_pose"] = [round(v, 2) for v in contact_pose] if contact_pose else None
            steps.append(f"soft_touch({contact_status})")

            # 4. 只有确认贴住（非 floor_reached / read_fail）后才开泵吸住验证
            touched = contact_status not in ("floor_reached", "read_fail")
            if touched and contact_pose is not None:
                try:
                    mc.clear_error_information()
                except Exception:
                    pass
                au.hold_current(mc, ori)
                emit(
                    f"[{label}测试] 轻触贴合（{contact_status}）！法兰=({contact_pose[0]:.1f},{contact_pose[1]:.1f},{contact_pose[2]:.1f})，"
                    f"空中基线={base_lag:+.1f}mm，现在【开泵吸住 {suck_hold_s:.1f} 秒】请观察吸嘴是否竖直正对二维码..."
                )
                au.set_pump(mc, True)
                time.sleep(float(suck_hold_s))
                after_suck = au.read_coords(mc)
                if after_suck is not None:
                    diag["suck_pose"] = [round(v, 2) for v in after_suck]
                au.set_pump(mc, False)
                steps.append(f"suck_hold({suck_hold_s:.1f}s)")
                time.sleep(0.4)
            else:
                emit(
                    f"[{label}测试] 已下到测试下限 z={floor_z:.1f}mm 仍未触发接触（status={contact_status}，"
                    f"实际z={contact_pose[2] if contact_pose else 'None'}），未开泵，准备安全抬起。"
                )

            # 5. 安全抬起并回到 binD 停放位
            try:
                mc.clear_error_information()
            except Exception:
                pass
            self._safe_move_to(mc, [aligned[0], aligned[1], az], ori, 14)
            self._park_above_bin_d(mc)
            steps.append("park")

            z_hit_txt = f"{contact_pose[2]:.1f}mm" if contact_pose is not None else "未知"
            xy_hit_txt = f"({contact_pose[0]:.1f}, {contact_pose[1]:.1f})" if contact_pose is not None else "未知"
            msg = (
                f"{label} Z轴诊断完成：status={contact_status}, 贴合法兰={xy_hit_txt} z={z_hit_txt} "
                f"(目标XY=({target_xy[0]:.1f},{target_xy[1]:.1f}), 参考桌面z≈80.6mm)"
            )
            return ArmActionResult(
                touched, 0 if touched else -6, contact_pose, time.perf_counter() - t0, "aruco_test",
                msg, target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)], trajectory=steps,
            ), diag
        except Exception as exc:
            try:
                au.set_pump(mc, False)
            except Exception:
                pass
            try:
                self._park_above_bin_d(mc)
            except Exception:
                pass
            err_txt = _format_serial_hint(exc)
            diag["error"] = err_txt
            return ArmActionResult(
                False, -99, au.read_coords(mc), time.perf_counter() - t0, "aruco_test_err",
                err_txt, target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)], trajectory=steps,
            ), diag
        finally:
            try:
                mc.close()
            except Exception:
                pass

    def emergency_recover(self) -> ArmActionResult:
        t0 = time.perf_counter()
        import arm_util as au

        mc = self._open()
        try:
            try:
                au.set_pump(mc, False)
            except Exception:
                pass
            self._park_above_bin_d(mc)
            return ArmActionResult(
                True, 0, au.read_coords(mc), time.perf_counter() - t0,
                "emergency_recover", "已关泵泄压并回到安全停放位",
            )
        except Exception as exc:
            return ArmActionResult(False, -99, None, time.perf_counter() - t0, "emergency_recover", str(exc))
        finally:
            try:
                mc.close()
            except Exception:
                pass
