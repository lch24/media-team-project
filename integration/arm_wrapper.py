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
import math
import statistics
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from .ik_solver import DEFAULT_IK_SOLVER, euler_xyz_deg_to_rot, flange_world_azimuth_deg
from .spatial_comp import DEFAULT_COMP_PATH, SpatialCompensationModel

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTROL_DIR = REPO_ROOT / "control"
if str(CONTROL_DIR) not in sys.path:
    sys.path.insert(0, str(CONTROL_DIR))


JOINT_LIMITS: list[tuple[float, float]] = [
    (-166.0, 166.0),  # J1 (SDK ±168)
    (-139.0, 139.0),  # J2 (SDK ±140)
    (-149.5, 149.5),  # J3 (SDK ±150)
    (-149.5, 149.5),  # J4 (SDK ±150)
    (-154.0, 159.0),  # J5 (SDK -155~160)
    (-175.0, 175.0),  # J6 (SDK ±180)
]


# ------------------------------------------------------------------ 2-Layer Floor + Overhead Camera Ceiling/Pole + Global Envelope Checker
# 物理安全包络常量（同时防范：戳桌底板、碰两层叠块、撞头顶 295mm 吊装相机、撞黑色铝型材立柱！）：
#   - 桌面底限：木板表面对应法兰高度约 74~83mm（受底座松动 4° 前倾与远端自重下垂影响）；
#       * 标定硬底限：法兰 >= 100mm（标定低层 z=104mm，吸嘴尖端距桌面 >= 24mm，绝不戳地）；
#       * 抓块下压硬底限：floor_z >= 98mm（1层木块顶面约 112~118mm，空桌也绝不戳木板）；
#       * 桌面 ArUco 验准硬底限：floor_z >= 72mm（仅限垂直慢速轻触测桌面二维码）；
#   - 禁飞夹层（工作区上方两层叠块 76mm 与头顶 295mm 吊装相机之间）：
#       * 空载平移：吸嘴尖端 >= 92mm，法兰 >= 174mm，肘/腕连杆 >= 170mm；
#       * 挂 38mm 块平移：吸嘴尖端 >= 116mm（块底 >= 78mm > 76mm），法兰 >= 196mm；
#   - 头顶相机天花板：相机悬垂区 (x>=160, |y|<=95) 内，J2~J6 外壳最高点 (pz + 29mm) <= 286mm（法兰 <= 205mm）；
#   - 黑色铝型材立柱禁飞区：禁止任意连杆进入 x>=225 且 |y|<=36 的立柱区！
WORKSPACE_NOFLY_XY = (80.0, 265.0, -110.0, 110.0)  # (x_min, x_max, y_min, y_max)
SAFE_MID_XYZ = (135.0, 0.0, 202.0)  # 离相机立柱足有 110mm、低于相机镜头 20mm、高于两层叠块+挂块！
SAFE_CORRIDOR_LEFT_XYZ = (135.0, 155.0, 202.0)   # 左侧外走廊（binA 旁，进出远箱 binB 必经，完全绕开相机和工作区！）
SAFE_CORRIDOR_RIGHT_XYZ = (135.0, -155.0, 202.0)  # 右侧外走廊（binD 旁，进出远箱 binC 必经，完全绕开相机和工作区！）

SAFE_FLANGE_Z_MAX = 206.0
SAFE_PICK_FLOOR_Z_MIN = 98.0
SAFE_TABLE_PROBE_FLOOR_Z_MIN = 72.0
SAFE_CALIB_FLANGE_Z_MIN = 100.0
SAFE_CALIB_TIP_Z_MIN = 18.0
CAMERA_CEILING_X_MIN = 160.0
CAMERA_CEILING_Y_HALF = 95.0
CAMERA_HEAD_CEILING_Z = 286.0
CAMERA_POLE_X_MIN = 240.0
CAMERA_POLE_Y_HALF = 32.0

# ------------------------------------------------------------------ 视觉深度辅助的自适应下降
# 实测：吸嘴轻触物块顶面时，法兰 z ≈ DLT 三角化物块顶面 Q.z + 85mm。
# Q.z 是每个物块自身的 3D 深度（堆叠块会自然抬高），不把物块高度拟合成统一平面。
# 视觉深度有 ±10mm 级噪声，因此只用来选“开始慢速轻触的高度”和“预计触碰上限”：
# 预计触碰点上方 VISUAL_SLOW_MARGIN_MM 以外用大步快降，以内用小步软触，最终仍由力/滞后轻触刹车。
VISUAL_CONTACT_OFFSET_MM = 85.0
VISUAL_SLOW_MARGIN_MM = 16.0
VISUAL_FAR_STEP_MM = 4.0
VISUAL_FAR_SPEED = 16
VISUAL_FAR_SETTLE_S = 0.18
VISUAL_NEAR_SETTLE_S = 0.26
VISUAL_SMOOTH_TICK_S = 0.05
VISUAL_SMOOTH_FAR_V_MM_S = 22.0
VISUAL_SMOOTH_NEAR_V_MM_S = 5.0


def plan_visual_descent(
    z_start: float,
    z_floor: float,
    visual_contact_z: Optional[float] = None,
    *,
    margin_mm: float = VISUAL_SLOW_MARGIN_MM,
    near_step_mm: float = 1.5,
    far_step_mm: float = VISUAL_FAR_STEP_MM,
) -> dict[str, Any]:
    """根据视觉深度估计的触碰高度规划下降分段。

    - 预计触碰法兰 z ≈ Q.z + VISUAL_CONTACT_OFFSET_MM（随每个物块自身三角化深度变化，堆叠块自动抬高）；
    - 在预计触碰点上方 margin_mm 之外用大步快速下降，接近后切入 near_step_mm 小步软触下压；
    - 视觉不可用（visual_contact_z=None）时退化为全程小步软触。
    """
    z_start = float(z_start)
    z_floor = float(z_floor)
    valid = visual_contact_z is not None and math.isfinite(float(visual_contact_z))
    if valid:
        # 至少保留最后 3 个近距小步在慢速段内，防止视觉把触碰高度估得过低时快速冲下去
        z_slow = max(
            z_floor + 3.0 * float(near_step_mm),
            min(z_start, float(visual_contact_z) + float(margin_mm)),
        )
    else:
        z_slow = z_floor
    far_dist = max(0.0, z_start - z_slow)
    slow_dist = max(0.0, z_slow - z_floor) if valid else max(0.0, z_start - z_floor)
    far_steps = int(math.ceil(far_dist / max(0.1, float(far_step_mm)) - 1e-9)) if (valid and far_dist > 1e-6) else 0
    near_steps = int(math.ceil(slow_dist / max(0.1, float(near_step_mm)) - 1e-9)) if slow_dist > 1e-6 else 0
    if valid:
        z_contact_est = min(z_slow, max(z_floor, float(visual_contact_z)))
        near_to_contact = int(math.ceil(max(0.0, z_slow - z_contact_est) / max(0.1, float(near_step_mm)) - 1e-9)) if z_slow > z_contact_est + 1e-6 else 0
    else:
        near_to_contact = near_steps
    return {
        "valid": bool(valid),
        "visual_contact_z": round(float(visual_contact_z), 2) if valid else None,
        "z_slow": round(z_slow, 2),
        "far_steps": far_steps,
        "near_steps": near_steps,
        "near_to_contact": near_to_contact,
        "est_steps": far_steps + near_to_contact,
    }


def check_joint_path_envelope_safety(
    q_start: Sequence[float],
    q_end: Sequence[float],
    *,
    min_flange_z: float = SAFE_CALIB_FLANGE_Z_MIN,
    max_flange_z: float = SAFE_FLANGE_Z_MAX,
    min_tip_z: float = SAFE_CALIB_TIP_Z_MIN,
    max_head_ceiling: float = CAMERA_HEAD_CEILING_Z,
    check_camera_ceiling: bool = True,
    check_camera_pole: bool = True,
    nozzle_length_mm: float = 80.0,
    n_samples: int = 13,
) -> tuple[bool, str]:
    """通用关节插值路径安全包络硬拦截器（适用于免手拖标定、常规移动、调平转移）：
    拦截以下 4 类物理碰撞/戳地风险：
      1) 末端或中段下潜戳地（endpoint < min_flange_z / 中段低于 min(min_flange_z, start_z - 2mm) / 吸嘴尖端 < min_tip_z）；
      2) 超出顶部法兰安全帽（> max_flange_z）；
      3) 任意连杆 (J2~J6) 顶撞头顶双目相机主板/镜头（x>=160, |y|<=95, pz+29 > 286mm）；
      4) 任意连杆 (J2~J6) 扫撞前方黑色铝型材相机立柱（x>=225, |y|<=36）。
    """
    import numpy as np
    from .ik_solver import forward_kinematics, link_positions

    q0 = np.asarray(q_start, dtype=np.float64)
    q1 = np.asarray(q_end, dtype=np.float64)

    T0 = forward_kinematics(q0)
    f0 = T0[:3, 3]
    z0_ax = T0[:3, 2]
    if float(z0_ax[2]) > 0.0:
        z0_ax = -z0_ax
    tip0_z = float((f0 + float(nozzle_length_mm) * z0_ax)[2])
    # 若起点本身处于低位（如桌面 ArUco 轻触后正在纯垂直抬升），允许单调抬升但不允许比起点再往下掉 >2mm
    arc_min_fz = min(float(min_flange_z), float(f0[2]) - 2.0)
    arc_min_tz = min(float(min_tip_z), tip0_z - 2.0)

    n = max(2, int(n_samples))
    for k in range(n):
        t = k / float(n - 1)
        q = (1.0 - t) * q0 + t * q1
        T = forward_kinematics(q)
        pts = link_positions(q)
        flange = T[:3, 3]
        z_ax = T[:3, 2]
        if float(z_ax[2]) > 0.0:
            z_ax = -z_ax
        tip = flange + float(nozzle_length_mm) * z_ax
        fz = float(flange[2])
        tz = float(tip[2])

        if k == n - 1:
            if fz < float(min_flange_z):
                return False, f"终点法兰过低(z={fz:.1f} < {min_flange_z:.1f}mm，防戳地)"
            if tz < float(min_tip_z):
                return False, f"终点吸嘴尖端过低(tip_z={tz:.1f} < {min_tip_z:.1f}mm，防戳地)"
            if fz > float(max_flange_z):
                return False, f"终点法兰超过安全上限(z={fz:.1f} > {max_flange_z:.1f}mm，防撞相机)"
        else:
            if fz < arc_min_fz:
                return False, f"中段弧线法兰下潜(z={fz:.1f} < {arc_min_fz:.1f}mm，防低空刮地)"
            if tz < arc_min_tz:
                return False, f"中段弧线吸嘴下潜(tip_z={tz:.1f} < {arc_min_tz:.1f}mm，防低空刮地)"
            if fz > float(max_flange_z) + 14.0:
                return False, f"中段弧线法兰过高(z={fz:.1f} > {max_flange_z + 14.0:.1f}mm，防撞相机)"

        if check_camera_ceiling or check_camera_pole:
            for j in (2, 3, 4, 5, 6):
                px, py, pz = float(pts[j][0]), float(pts[j][1]), float(pts[j][2])
                if (
                    check_camera_ceiling
                    and px >= CAMERA_CEILING_X_MIN
                    and abs(py) <= CAMERA_CEILING_Y_HALF
                    and (pz + 29.0) > float(max_head_ceiling)
                ):
                    return False, f"连杆J{j}逼近头顶相机(x={px:.0f},y={py:.0f},顶高={pz+29:.0f} > {max_head_ceiling:.0f}mm)"
                if check_camera_pole and px >= CAMERA_POLE_X_MIN and abs(py) <= CAMERA_POLE_Y_HALF:
                    return False, f"连杆J{j}侵入黑色相机立柱禁区(x={px:.0f},y={py:.0f})"
    return True, "ok"


def check_joint_path_workspace_clearance(
    q_start: Sequence[float],
    q_end: Sequence[float],
    *,
    holding_block: bool = False,
    nozzle_length_mm: float = 80.0,
    n_samples: int = 13,
) -> tuple[bool, float, float, float]:
    """沿关节空间线性插值路径校验全连杆与吸嘴尖端：
    下不碰工作区两层叠块、上不撞头顶双目相机主板/镜头、前不撞黑色铝型材立柱！

    返回 (safe, min_flange_z, min_tip_z, min_link_z)。
    """
    import numpy as np
    from .ik_solver import forward_kinematics, link_positions

    min_flange_req = 196.0 if holding_block else 174.0
    min_tip_req = 116.0 if holding_block else 92.0
    min_link_req = 170.0
    max_head_ceiling = CAMERA_HEAD_CEILING_Z  # 头顶双目相机镜头下沿约 295~305mm，留足安全余量
    x_lo, x_hi, y_lo, y_hi = WORKSPACE_NOFLY_XY

    q0 = np.asarray(q_start, dtype=np.float64)
    q1 = np.asarray(q_end, dtype=np.float64)
    min_fz = 999.0
    min_tz = 999.0
    min_lz = 999.0
    safe = True
    for k in range(max(2, int(n_samples))):
        t = k / float(max(1, int(n_samples) - 1))
        q = (1.0 - t) * q0 + t * q1
        T = forward_kinematics(q)
        pts = link_positions(q)
        flange = T[:3, 3]
        z_ax = T[:3, 2]
        if float(z_ax[2]) > 0.0:
            z_ax = -z_ax
        tip = flange + float(nozzle_length_mm) * z_ax
        fz = float(flange[2])
        tz = float(tip[2])
        lz = min(float(pts[j][2]) for j in (2, 3, 4, 5))

        over_ws = (x_lo <= float(flange[0]) <= x_hi and y_lo <= float(flange[1]) <= y_hi) or (
            x_lo <= float(tip[0]) <= x_hi and y_lo <= float(tip[1]) <= y_hi
        )
        if over_ws:
            min_fz = min(min_fz, fz)
            min_tz = min(min_tz, tz)
            min_lz = min(min_lz, lz)
            if fz < min_flange_req or tz < min_tip_req or lz < min_link_req:
                safe = False

        # 1) 头顶相机主板/镜头防撞天花板检查（相机悬臂位于 x>=160, |y|<=95 上方）
        for j in (2, 3, 4, 5, 6):
            px, py, pz = float(pts[j][0]), float(pts[j][1]), float(pts[j][2])
            if px >= CAMERA_CEILING_X_MIN and abs(py) <= CAMERA_CEILING_Y_HALF and (pz + 29.0) > max_head_ceiling:
                safe = False
            # 2) 黑色相机铝型材立柱防撞检查
            if px >= CAMERA_POLE_X_MIN and abs(py) <= CAMERA_POLE_Y_HALF:
                safe = False
    return safe, round(min_fz, 1), round(min_tz, 1), round(min_lz, 1)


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
        visual_level_cb=None,
        anchor_aruco1_q: Optional[Sequence[float]] = None,
        anchor_aruco_map: Optional[dict[Any, Any]] = None,
        log_cb=None,
    ) -> ArmActionResult:
        t0 = time.perf_counter()
        dx, dy, tool_ori = load_tool_offset(self.tool_path)
        self.dx, self.dy, self.orientation = dx, dy, tool_ori
        comp = SpatialCompensationModel.load_default(DEFAULT_COMP_PATH, self.tool_path)

        qx, qy = float(point_xyz_mm[0]), float(point_xyz_mm[1])
        tx, ty = comp.predict_flange_xy(point_xyz_mm, current_rz=tool_ori[2], anchor_aruco1_q=anchor_aruco1_q)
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
        visual_level_cb=None,
        anchor_aruco1_q: Optional[Sequence[float]] = None,
        log_cb=None,
    ) -> tuple[ArmActionResult, dict[str, Any]]:
        t0 = time.perf_counter()
        dx, dy, ori = load_tool_offset(self.tool_path)
        comp = SpatialCompensationModel.load_default(DEFAULT_COMP_PATH, self.tool_path)
        tx, ty = comp.predict_flange_xy(point_xyz_mm, current_rz=ori[2], anchor_aruco1_q=anchor_aruco1_q)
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
        self._cancel_event = threading.Event()
        self._serial_lock = threading.Lock()

    def _check_cancel(self) -> None:
        if self._cancel_event.is_set():
            raise RuntimeError("已收到安全急停指令，中止当前动作")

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
        prevent_j6_wrap: bool = True,
        min_z_mm: float = 95.0,
        max_z_mm: float = SAFE_FLANGE_Z_MAX,
        check_envelope: bool = True,
    ) -> Optional[list[float]]:
        """带关节限位检查、FK 真值核验、全路径防戳地/防撞相机/防撞立柱包络校核、防 J6 甩管的安全移动。"""
        import arm_util as au
        import numpy as np
        from .ik_solver import forward_kinematics

        self._check_cancel()
        if check_envelope and not (float(min_z_mm) <= float(xyz[2]) <= float(max_z_mm)):
            return None
        angles = au.read_angles(mc)
        if angles is None:
            return None
        target = [float(xyz[0]), float(xyz[1]), float(xyz[2])] + [float(v) for v in ori]
        ik = mc.solve_inv_kinematics(target, angles)
        if not _angles_within_limits(ik):
            return None
        ik_f = [float(v) for v in ik]
        # FK 核验：固件 IK 在超出可达包络时（如远角 z=260）会返回偏差 30~50mm 或弯肘反折的假解！
        fk_pos = forward_kinematics(ik_f)[:3, 3]
        fk_err = float(np.linalg.norm(fk_pos - np.array([float(xyz[0]), float(xyz[1]), float(xyz[2])], dtype=np.float64)))
        if fk_err > 12.0:
            return None
        # 防甩管硬保险：J6 绕吸嘴自转完全不影响 (X,Y,Z) 和竖直度！
        # 若逆解为保固定 rz 强行跨 ±180° 绕远路（如 +145° -> -158° 猛甩 303°），
        # 自动就近停在同侧限位 ±170°，把 300° 甩管压成 ~20° 微转！
        if prevent_j6_wrap and abs(ik_f[5] - float(angles[5])) > 140.0:
            ik_f[5] = 170.0 if float(angles[5]) >= 0.0 else -170.0
        if check_envelope:
            ok_env, _ = check_joint_path_envelope_safety(
                angles,
                ik_f,
                min_flange_z=float(min_z_mm) - 2.0,
                max_flange_z=float(max_z_mm),
                min_tip_z=max(8.0, float(min_z_mm) - 82.0),
                check_camera_ceiling=True,
                check_camera_pole=True,
            )
            if not ok_env:
                return None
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
        """带关节限位 + FK 精度 + 防弯肘反折检查的真实可达高度搜索。"""
        import arm_util as au
        import numpy as np
        from .ik_solver import forward_kinematics

        self._check_cancel()
        angles = au.read_angles(mc)
        if angles is None:
            return None
        for z in candidates:
            ik = mc.solve_inv_kinematics(
                [float(xy[0]), float(xy[1]), float(z)] + [float(v) for v in ori],
                angles,
            )
            if not _angles_within_limits(ik):
                continue
            ik_f = [float(v) for v in ik]
            # 拒绝固件超包络返回的“近似假解”以及 J3 > +5° 反折解（确保平滑拱肘高位平移）
            if ik_f[2] > 5.0:
                continue
            fk_pos = forward_kinematics(ik_f)[:3, 3]
            fk_err = float(np.linalg.norm(fk_pos - np.array([float(xy[0]), float(xy[1]), float(z)], dtype=np.float64)))
            if fk_err <= 10.0:
                return float(z)
        return None

    def _pure_vertical_lift(
        self,
        mc,
        *,
        target_z: float = 202.0,
        min_safe_z: float = 196.0,
        speed: int = 12,
        log_cb=None,
    ) -> Optional[list[float]]:
        """硬性纯垂直拔高（吸上物块后或出发/回撤前专用）：
        锁死当前实测 (x, y) 与当前腕部姿态 (rx, ry, rz) 分段直上（0mm 横向拖拽、0° 拧转），
        只有实测高度 >= min_safe_z 才允许后续任何横向运动！
        """
        import arm_util as au

        def emit(msg: str) -> None:
            if callable(log_cb):
                try:
                    log_cb(msg)
                except Exception:
                    pass

        cur = au.read_coords(mc)
        if cur is None or len(cur) != 6:
            return None
        cur_xy = [float(cur[0]), float(cur[1])]
        cur_z = float(cur[2])
        cur_ori = [float(cur[3]), float(cur[4]), float(cur[5])]
        if cur_z >= float(min_safe_z):
            return cur

        # 搜索该 (x, y) 处真实可达的安全高度（严格封顶 <=205mm，下越两层叠块、上避 295mm 吊装相机！）
        z_goal = min(205.0, max(float(target_z), float(min_safe_z)))
        z_reach = self._safe_approach_z(
            mc, cur_xy, cur_ori,
            candidates=tuple(z for z in (z_goal, 205.0, 202.0, 198.0, 195.0) if z > cur_z + 2.0),
        )
        if z_reach is None:
            z_reach = z_goal

        # 构造分段垂直上升高度列表
        z_steps: list[float] = []
        z_now = cur_z
        while z_reach - z_now > 45.0:
            z_now += 45.0
            z_steps.append(round(z_now, 1))
        if not z_steps or abs(z_steps[-1] - z_reach) > 2.0:
            z_steps.append(round(z_reach, 1))

        tz_ax = euler_xyz_deg_to_rot(cur_ori)[:, 2]
        if float(tz_ax[2]) > 0.0:
            tz_ax = -tz_ax
        last_c = cur
        for zs in z_steps:
            self._check_cancel()
            moved = self._safe_move_to(mc, [cur_xy[0], cur_xy[1], zs], cur_ori, speed=speed, tol_deg=2.5)
            if moved is None:
                # 固件 IK 受限时自动用 5-DOF 连续垂直逆解兜底（先保原倾角 -> 失败自动切严格竖直多分支解，绝不卡在 158mm！）
                ang = au.read_angles(mc)
                if ang is not None:
                    hose_az = flange_world_azimuth_deg(ang)
                    sol5 = DEFAULT_IK_SOLVER.solve_ik_5dof(
                        [cur_xy[0], cur_xy[1], zs],
                        tool_z_axis=tz_ax,
                        seed_angles=ang,
                        prefer_continuous=True,
                        lock_world_hose_az_deg=hose_az,
                        min_margin_deg=0.5,
                    )
                    if sol5 is None:
                        for zs_try in (zs, min(zs, 198.0), min(zs, 192.0)):
                            sol5 = DEFAULT_IK_SOLVER.solve_ik_5dof(
                                [cur_xy[0], cur_xy[1], zs_try],
                                tool_z_axis=(0.0, 0.0, -1.0),
                                seed_angles=ang,
                                prefer_continuous=False,
                                lock_world_hose_az_deg=hose_az,
                                min_margin_deg=0.5,
                            )
                            if sol5 is not None:
                                break
                    if sol5 is not None:
                        mc.send_angles([float(v) for v in sol5.angles_deg], int(speed), _async=True)
                        au.wait_angles(mc, [float(v) for v in sol5.angles_deg], tol=2.5, timeout=10.0, poll=0.15)
                        moved = au.read_coords(mc)
            if moved is not None:
                last_c = moved
                cur_ori[2] = float(moved[5])
        if last_c is not None and float(last_c[2]) < float(min_safe_z):
            # 若处于远距箱子边缘（如 binB r=284mm / binC r=271mm，纯垂直 z=200 已超出 280mm 球面物理包络）：
            # 先沿同方位角向底座轻微缩半径到 r=205mm 并同步抬升至 z=215mm（仍在箱口外侧、完全不进黄板工作区！）
            r_cur = math.hypot(float(last_c[0]), float(last_c[1]))
            if r_cur > 235.0:
                scale_in = 195.0 / r_cur
                in_xy = [float(last_c[0]) * scale_in, float(last_c[1]) * scale_in]
                m_in = self._safe_move_to(mc, [in_xy[0], in_xy[1], 202.0], cur_ori, speed=speed, tol_deg=3.0)
                if m_in is None:
                    sol_in = DEFAULT_IK_SOLVER.solve_ik_5dof(
                        [in_xy[0], in_xy[1], 202.0],
                        tool_z_axis=(0.0, 0.0, -1.0),
                        prefer_continuous=False,
                        min_margin_deg=0.5,
                    )
                    if sol_in is not None:
                        mc.send_angles([float(v) for v in sol_in.angles_deg], int(speed), _async=True)
                        au.wait_angles(mc, [float(v) for v in sol_in.angles_deg], tol=3.0, timeout=10.0, poll=0.15)
                        m_in = au.read_coords(mc)
                if m_in is not None:
                    last_c = m_in
                    emit(f"[远距箱口内缩抬高] r={r_cur:.0f}->195mm, z -> {last_c[2]:.1f}mm（避开球面极限并远离相机/工作区）")
                    return last_c

        emit(f"[纯垂直拔高] ({cur_xy[0]:.1f},{cur_xy[1]:.1f}) z={cur_z:.1f} -> {last_c[2]:.1f}mm（0横向拖拽）")
        return last_c

    def _safe_high_transit(
        self,
        mc,
        dest_xy: Sequence[float],
        dest_ori: Sequence[float],
        dest_z: float,
        *,
        holding_block: bool = False,
        speed: int = 15,
        log_cb=None,
    ) -> Optional[list[float]]:
        """带“工作区两层禁飞区 + 头顶相机/立柱全连杆碰撞校核 + 远箱外走廊绕行”的安全高空水平转移：
        1) 若当前高度不够，先强制原地纯垂直拔高（封顶 <=204mm 防撞相机）；
        2) 进出远箱 binB(y>110, x>185) / binC(y<-110, x>185) 时，强制经由左右外走廊 (135, ±155, 202) 进出，
           彻底杜绝斜切头顶相机下方或撞到相机立柱；
        3) 校核直飞关节插值轨迹上全部连杆与吸嘴尖端，若触及下禁飞区或上天花板，自动经近底座中继点 (135, 0, 202) 绕行！
        """
        import arm_util as au

        def emit(msg: str) -> None:
            if callable(log_cb):
                try:
                    log_cb(msg)
                except Exception:
                    pass

        min_lift_z = 198.0 if holding_block else 185.0
        cur = au.read_coords(mc)
        if cur is not None and float(cur[2]) < min_lift_z:
            cur = self._pure_vertical_lift(mc, target_z=202.0, min_safe_z=min_lift_z, speed=12, log_cb=log_cb)
            if cur is not None and float(cur[2]) < (192.0 if holding_block else 175.0):
                raise RuntimeError(f"原地垂直拔高后仍不足安全高度 (实际z={cur[2]:.1f}mm)，禁止横向移动以防撞飞叠块！")

        # 2a) 若当前正处在远箱外侧（如 binB / binC）且目的地不在同侧，先沿外侧走廊退回 (135, ±155, 202)
        if cur is not None and float(cur[0]) > 185.0 and abs(float(cur[1])) > 110.0:
            same_side_dest = (float(cur[1]) * float(dest_xy[1]) > 0.0) and (abs(float(dest_xy[1])) > 110.0)
            if not same_side_dest:
                cor_out = SAFE_CORRIDOR_LEFT_XYZ if float(cur[1]) > 0.0 else SAFE_CORRIDOR_RIGHT_XYZ
                emit(f"[外走廊安全退回] 从远箱先沿侧方外走廊退至 {cor_out}（完全避开相机与工作区）")
                cor_ori = [179.0, 0.0, float(cur[5])]
                m_cor = self._safe_move_to(mc, list(cor_out), cor_ori, speed=speed)
                if m_cor is not None:
                    cur = m_cor

        # 2b) 若目的地是远箱（binB / binC，x>185 且 |y|>110），必须先飞到同侧外走廊 (135, ±155, 202)，再沿外缘直入箱口！
        if float(dest_xy[0]) > 185.0 and abs(float(dest_xy[1])) > 110.0:
            cor_in = SAFE_CORRIDOR_LEFT_XYZ if float(dest_xy[1]) > 0.0 else SAFE_CORRIDOR_RIGHT_XYZ
            need_cor = True
            if cur is not None and math.hypot(float(cur[0]) - cor_in[0], float(cur[1]) - cor_in[1]) < 35.0:
                need_cor = False
            if need_cor:
                emit(f"[外走廊安全绕行] 前往远箱先经侧方外走廊 {cor_in}（0经过相机下方、0撞立柱）")
                cor_ori = [179.0, 0.0, float(cur[5]) if cur is not None else float(dest_ori[2])]
                m_cor = self._safe_move_to(mc, list(cor_in), cor_ori, speed=speed)
                if m_cor is not None:
                    cur = m_cor

        ang_now = au.read_angles(mc)
        if ang_now is not None:
            ik_direct = mc.solve_inv_kinematics(
                [float(dest_xy[0]), float(dest_xy[1]), float(dest_z)] + [float(v) for v in dest_ori],
                ang_now,
            )
            if _angles_within_limits(ik_direct):
                ik_f = [float(v) for v in ik_direct]
                if abs(ik_f[5] - float(ang_now[5])) > 140.0:
                    ik_f[5] = 170.0 if float(ang_now[5]) >= 0.0 else -170.0
                ok_path, min_fz, min_tz, min_lz = check_joint_path_workspace_clearance(
                    ang_now, ik_f, holding_block=holding_block
                )
                if not ok_path:
                    emit(
                        f"[禁飞区安全绕行] 直飞将逼近叠块或相机/立柱(法兰={min_fz}mm,尖端={min_tz}mm,肘={min_lz}mm)，"
                        f"自动经近底座安全中继点 {SAFE_MID_XYZ}（低于相机且远离立柱）飞越！"
                    )
                    mid_ori = [179.0, 0.0, float(cur[5]) if cur is not None else float(dest_ori[2])]
                    self._safe_move_to(mc, list(SAFE_MID_XYZ), mid_ori, speed=speed)

        z_cands = [float(dest_z)]
        if not holding_block:
            for zf in (192.0, 186.0, 180.0):
                if zf < float(dest_z) - 2.0:
                    z_cands.append(zf)
        else:
            if float(dest_z) > 198.0:
                z_cands.append(196.0)
        for z_try in z_cands:
            res_m = self._safe_move_to(mc, [float(dest_xy[0]), float(dest_xy[1]), z_try], dest_ori, speed=speed)
            if res_m is not None:
                return res_m
        return None

    def _align_xy_integral(
        self,
        mc,
        want_xy: Sequence[float],
        ori: Sequence[float],
        *,
        speed: int = 10,
        tol: float = 0.5,
        rounds: int = 5,
        max_preload_mm: float = 8.0,
    ) -> tuple[Optional[list[float]], list[float]]:
        """真·积分闭环 XY 对齐（克服气管弹性右拉与舵机稳态静差）：
        与旧 au.align_xy 反复发同一个 want_xy 不同，本函数累加积分预紧量 cmd_xy += 0.85 * err，
        直到实测法兰落入 want_xy ± tol 内，并返回 (实测位姿, 带预紧的指令XY) 供后续下压全程保持！
        """
        import arm_util as au

        wx, wy = float(want_xy[0]), float(want_xy[1])
        cmd_xy = [wx, wy]
        last_c = au.read_coords(mc)
        if last_c is None:
            return None, cmd_xy
        for _ in range(max(1, int(rounds))):
            ex = wx - float(last_c[0])
            ey = wy - float(last_c[1])
            if abs(ex) <= float(tol) and abs(ey) <= float(tol):
                return last_c, cmd_xy
            cmd_xy[0] = max(wx - max_preload_mm, min(wx + max_preload_mm, cmd_xy[0] + max(-5.0, min(5.0, 0.85 * ex))))
            cmd_xy[1] = max(wy - max_preload_mm, min(wy + max_preload_mm, cmd_xy[1] + max(-5.0, min(5.0, 0.85 * ey))))
            moved = self._safe_move_to(mc, [cmd_xy[0], cmd_xy[1], float(last_c[2])], ori, speed, tol_deg=1.5)
            if moved is None:
                return last_c, cmd_xy
            last_c = moved
        return last_c, cmd_xy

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
        use_5dof_ik: bool = True,
        force_5dof_ik: bool = False,
        lock_world_hose_az_deg: Optional[float] = None,
        contact_z_ceiling: Optional[float] = None,
        visual_contact_z: Optional[float] = None,
        visual_margin_mm: float = VISUAL_SLOW_MARGIN_MM,
        far_step_mm: float = VISUAL_FAR_STEP_MM,
        far_speed: int = VISUAL_FAR_SPEED,
        far_settle_s: float = VISUAL_FAR_SETTLE_S,
        smooth: bool = False,
        smooth_tick_s: float = VISUAL_SMOOTH_TICK_S,
        smooth_far_v_mm_s: float = VISUAL_SMOOTH_FAR_V_MM_S,
        smooth_near_v_mm_s: float = VISUAL_SMOOTH_NEAR_V_MM_S,
        log_cb=None,
    ) -> tuple[Optional[list[float]], str, list[dict[str, Any]], Optional[float]]:
        """关泵相对基线轻触下压：先测空中自重下垂基线 baseline_lag，相对基线突增即轻触刹车。

        支持视觉深度辅助分段：给 visual_contact_z 时，在预计触碰点上方 visual_margin_mm 以外用
        大步快降（far_step_mm/far_speed），进入预计触碰区后自动切回 step_mm/speed 小步轻触；
        不依赖统一高度平面，每个物块/堆叠块按自身 Q.z 计算。
        smooth=True 时改走流式连续下降（固定时间片下发微小 Z 增量，不再一步一停），
        目标速度 smooth_far_v_mm_s / smooth_near_v_mm_s。
        支持 5-DOF 连续阻尼最小二乘逆解（放开吸盘冗余自转 rz 避开 J3=-150° 限位与单分支锁死）。
        返回 (contact_pose, status, z_trace, baseline_lag)。
        """
        import arm_util as au
        from .ik_solver import forward_kinematics

        def emit(text: str) -> None:
            if callable(log_cb):
                try:
                    log_cb(text)
                except Exception:
                    pass

        if smooth:
            return self._descend_smooth_touch(
                mc, xy, ori, z_start, z_floor,
                step_mm=step_mm, speed=speed, far_speed=far_speed,
                rel_lag_thresh_mm=rel_lag_thresh_mm, stall_dz_mm=stall_dz_mm,
                use_5dof_ik=use_5dof_ik, force_5dof_ik=force_5dof_ik,
                lock_world_hose_az_deg=lock_world_hose_az_deg,
                contact_z_ceiling=contact_z_ceiling,
                visual_contact_z=visual_contact_z,
                visual_margin_mm=visual_margin_mm,
                tick_s=smooth_tick_s,
                far_v_mm_s=smooth_far_v_mm_s,
                near_v_mm_s=smooth_near_v_mm_s,
                log_cb=emit,
            )

        tool_z_axis = euler_xyz_deg_to_rot(ori)[:, 2]
        if float(tool_z_axis[2]) > 0.0:
            tool_z_axis = -tool_z_axis

        z_floor = max(SAFE_TABLE_PROBE_FLOOR_Z_MIN, float(z_floor))
        z_cmd = float(z_start)
        last_z = float(z_start)
        z_hist: list[float] = [float(z_start)]
        free_lags: list[float] = []
        baseline_lag: Optional[float] = None
        rel_lag_hits = 0
        stall_hits = 0
        z_trace: list[dict[str, Any]] = []
        status = "floor_reached"
        contact_pose = None
        visual_ok = visual_contact_z is not None and math.isfinite(float(visual_contact_z))
        if visual_ok:
            z_slow_boundary = max(
                float(z_floor) + 3.0 * float(step_mm),
                min(float(z_start), float(visual_contact_z) + float(visual_margin_mm)),
            )
        else:
            z_slow_boundary = float(z_floor)
        used_5dof_notice = False
        prev_used_5dof: Optional[bool] = None
        far_started = False
        i = 0

        while z_cmd > float(z_floor) + 1e-6:
            if self._cancel_event.is_set():
                status = "cancelled"
                contact_pose = au.read_coords(mc)
                break
            i += 1
            remaining = z_cmd - float(z_floor)
            in_far = visual_ok and z_cmd > z_slow_boundary + 1e-6
            if in_far:
                step_this = min(float(far_step_mm), z_cmd - z_slow_boundary)
                if step_this < 0.6:
                    # 离慢速区边界只剩一点余量：并成一步落下，避免多一次几乎不动的微步
                    step_this = min(remaining, z_cmd - z_slow_boundary + float(step_mm))
                speed_this = int(far_speed)
                settle_this = float(far_settle_s)
                if not far_started:
                    far_started = True
                    emit(
                        f"  [快速下降段] z={z_cmd:.1f}->{max(z_slow_boundary, float(z_floor)):.1f}mm "
                        f"(步长{far_step_mm:.1f}mm/速度{far_speed})，之后转慢速轻触"
                    )
            else:
                step_this = float(step_mm)
                speed_this = int(speed)
                settle_this = float(settle_s)
            step_this = max(0.05, min(step_this, remaining))
            z_cmd -= step_this
            ang = au.read_angles(mc)
            if ang is None:
                status = "read_fail"
                break
            ik_f: Optional[list[float]] = None
            used_5dof_step = False
            if not force_5dof_ik:
                ik = mc.solve_inv_kinematics([float(xy[0]), float(xy[1]), z_cmd] + [float(v) for v in ori], ang)
                if _angles_within_limits(ik) and abs(float(ik[2])) <= 148.5:
                    ik_f = [float(v) for v in ik]
            if ik_f is None and use_5dof_ik:
                sol5 = DEFAULT_IK_SOLVER.solve_ik_5dof(
                    [float(xy[0]), float(xy[1]), z_cmd],
                    tool_z_axis=tool_z_axis,
                    seed_angles=ang,
                    prefer_continuous=True,
                    lock_world_hose_az_deg=lock_world_hose_az_deg,
                    min_margin_deg=0.5,
                )
                if sol5 is not None:
                    ik_f = [float(v) for v in sol5.angles_deg]
                    used_5dof_step = True
                    if not used_5dof_notice:
                        emit(f"  [5-DOF连续跟踪] z={z_cmd:.1f} 启用零空间避限位逆解（J3={ik_f[2]:.1f}°, 最小余量={sol5.min_margin_deg:.1f}°）")
                        used_5dof_notice = True
            if ik_f is None:
                status = "no_ik_or_limit"
                contact_pose = au.read_coords(mc)
                emit(f"  [Z步{i:02d}] z_cmd={z_cmd:.1f} IK无解或关节超限，停止下压")
                break
            mc.send_angles(ik_f, int(speed_this), _async=True)
            time.sleep(float(settle_this))

            c = au.read_coords(mc)
            err = mc.get_error_information()
            if c is None:
                status = "read_fail"
                break

            # 同源运动学测滞后（根除 5-DOF 解析DH 与固件 get_coords 之间 3mm 模型差，同时绝不放过软硅胶吸盘压缩！）：
            #   - 5-DOF 步骤：用实测关节角经同一个 forward_kinematics 算 z_meas，空中零模型漂移；
            #   - 固件 IK 步骤：直接用固件 get_coords()[2] 算 z_meas。
            z_meas = float(c[2])
            if used_5dof_step:
                ang_after = au.read_angles(mc)
                if ang_after is not None:
                    z_meas = float(forward_kinematics(ang_after)[2, 3])
            # 若中途刚从固件 IK 切换到 5-DOF，重置空中参考高度避免单步跳变
            if prev_used_5dof is not None and used_5dof_step != prev_used_5dof:
                last_z = z_meas + float(step_this)
                free_lags.clear()
                baseline_lag = None
            prev_used_5dof = used_5dof_step

            lag = z_meas - z_cmd
            dz = last_z - z_meas
            # 下压过程只监控竖直倾角漂移 (rx, ry)，不把 5-DOF 逆解/J6防扭管主动调整的 rz 误判成碰撞！
            step_drift = max(au.ang_diff(c[3 + j], ori[j]) for j in range(2))

            # 空中自由下落基线：仅采集真实自由下落点（dz >= 0.8 且无正托举阻力 lag <= 0.6），
            # 滑动保留最近 5 个自由下落样本（彻底杜绝第 1~3 步瞬时下垂 -3.3mm 投毒整段基线导致半空误开吸！）
            if dz >= 0.8 and lag <= 0.6:
                free_lags.append(lag)
                if len(free_lags) > 5:
                    free_lags.pop(0)
            if free_lags:
                baseline_lag = float(statistics.median(free_lags))
            elif baseline_lag is None:
                baseline_lag = lag
            rel_lag = lag - float(baseline_lag)
            two_step_drop = (z_hist[-2] - z_meas) if len(z_hist) >= 2 else dz
            z_hist.append(z_meas)

            rec = {
                "step": i,
                "z_cmd": round(z_cmd, 2),
                "x": round(c[0], 2),
                "y": round(c[1], 2),
                "z_act": round(c[2], 2),
                "z_meas": round(z_meas, 2),
                "lag_mm": round(lag, 2),
                "baseline_lag_mm": round(float(baseline_lag), 2),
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
            if step_drift > 12.0:
                status = "blocked_drift"
                contact_pose = c
                break

            # 真实物理贴合三重联锁判据（彻底根除半空虚空开吸，同时软硅胶吸盘压缩 2~3mm 即轻触刹车！）：
            #   1) 高度在有效触碰区内（若有 DLT 3D 高度上限 contact_z_ceiling）；
            #   2) 必须存在真实正托举阻力（lag = z_meas - z_cmd >= +0.7mm，绝不在实际z <= 目标z 的纯空气区开吸！）；
            #   3) 必须连续 2 步同时满足：相对基线抬升 >= 2.0mm 且近 2 步实际总下移 <= 1.9mm（相比指令 3.0mm 明显受阻，
            #      绝不在全速下落 1.5~2.3mm/步的半空中误触发！）。
            in_contact_zone = (contact_z_ceiling is None) or (float(z_meas) <= float(contact_z_ceiling))
            max_2step_drop_for_contact = max(1.9, 1.28 * float(step_this))
            if not in_contact_zone:
                rel_lag_hits = 0
                stall_hits = 0
            elif i in (2, 3) and not in_far:
                if dz < float(stall_dz_mm) and lag >= 0.7 and len(free_lags) < 2:
                    stall_hits += 1
                    if stall_hits >= 2:
                        status = "contact_soft_stall"
                        contact_pose = c
                        break
                else:
                    stall_hits = 0
            elif i >= 4:
                real_pushback = (lag >= 0.7) and (two_step_drop <= max_2step_drop_for_contact)
                if rel_lag >= max(float(rel_lag_thresh_mm), 2.0) and real_pushback:
                    rel_lag_hits += 1
                    if rel_lag_hits >= 2:
                        status = "contact_soft_lag"
                        contact_pose = c
                        break
                else:
                    rel_lag_hits = 0

                if dz < float(stall_dz_mm) and lag >= 0.7 and rel_lag >= 1.2:
                    stall_hits += 1
                    if stall_hits >= 2:
                        status = "contact_soft_stall"
                        contact_pose = c
                        break
                else:
                    stall_hits = 0

            last_z = z_meas

        if contact_pose is None:
            contact_pose = au.read_coords(mc)
        return contact_pose, status, z_trace, baseline_lag

    def _descend_smooth_touch(
        self,
        mc,
        xy: Sequence[float],
        ori: Sequence[float],
        z_start: float,
        z_floor: float,
        *,
        step_mm: float = 1.5,
        speed: int = 10,
        far_speed: int = VISUAL_FAR_SPEED,
        rel_lag_thresh_mm: float = 2.0,
        stall_dz_mm: float = 0.35,
        use_5dof_ik: bool = True,
        force_5dof_ik: bool = False,
        lock_world_hose_az_deg: Optional[float] = None,
        contact_z_ceiling: Optional[float] = None,
        visual_contact_z: Optional[float] = None,
        visual_margin_mm: float = VISUAL_SLOW_MARGIN_MM,
        tick_s: float = VISUAL_SMOOTH_TICK_S,
        far_v_mm_s: float = VISUAL_SMOOTH_FAR_V_MM_S,
        near_v_mm_s: float = VISUAL_SMOOTH_NEAR_V_MM_S,
        log_cb=None,
    ) -> tuple[Optional[list[float]], str, list[dict[str, Any]], Optional[float]]:
        """流式连续下降：按固定节拍连续下发微小 Z 增量，机械臂连续跟随而不是一步一停。

        每拍只做「读一次坐标 + 发一次角度」；视觉预计触碰点上方用 far_v_mm_s 快降，
        进入慢速区后自动降到 near_v_mm_s，接触时仍用实际 z 相对指令 z 的滞后/停滞判据刹车。
        tick_s<=0 时使用虚拟节拍（不回真实 sleep，供离线单元测试）。
        """
        import arm_util as au

        def emit(text: str) -> None:
            if callable(log_cb):
                try:
                    log_cb(text)
                except Exception:
                    pass

        tool_z_axis = euler_xyz_deg_to_rot(ori)[:, 2]
        if float(tool_z_axis[2]) > 0.0:
            tool_z_axis = -tool_z_axis

        z_floor = max(SAFE_TABLE_PROBE_FLOOR_Z_MIN, float(z_floor))
        z_cmd = float(z_start)
        visual_ok = visual_contact_z is not None and math.isfinite(float(visual_contact_z))
        if visual_ok:
            z_slow_boundary = max(
                float(z_floor) + 3.0 * float(step_mm),
                min(float(z_start), float(visual_contact_z) + float(visual_margin_mm)),
            )
        else:
            z_slow_boundary = float(z_floor)

        z_trace: list[dict[str, Any]] = []
        status = "floor_reached"
        contact_pose = None
        free_lags: list[float] = []
        baseline_lag: Optional[float] = None
        rel_lag_hits = 0
        stall_hits = 0
        used_5dof_notice = False
        far_started = False
        was_far = False

        c = au.read_coords(mc)
        if c is None:
            return None, "read_fail", z_trace, None
        last_z_meas = float(c[2])
        z_meas_hist: list[float] = [last_z_meas]
        z_cmd_hist: list[float] = [z_cmd]
        ang_seed = au.read_angles(mc)
        if ang_seed is None:
            return c, "read_fail", z_trace, None

        virtual = float(tick_s) <= 0.0
        dt_tick = 0.05 if virtual else float(tick_s)
        last_tick_time = time.perf_counter()
        i = 0

        while z_cmd > float(z_floor) + 1e-6:
            if self._cancel_event.is_set():
                status = "cancelled"
                contact_pose = au.read_coords(mc)
                break
            i += 1
            now = time.perf_counter()
            if virtual or i == 1:
                dt = dt_tick
            else:
                dt = max(0.02, min(0.15, now - last_tick_time))
            last_tick_time = now

            in_far = visual_ok and z_cmd > z_slow_boundary + 1e-6
            if was_far and not in_far:
                # 从快速段进入慢速段：清空快降时的滞后基线，按慢速段重新学习，接触判定更灵敏
                free_lags.clear()
                baseline_lag = None
                rel_lag_hits = 0
                stall_hits = 0
            was_far = in_far
            v_mm_s = float(far_v_mm_s if in_far else near_v_mm_s)
            speed_this = int(far_speed if in_far else speed)
            z_cmd_prev = z_cmd
            z_next = z_cmd - v_mm_s * dt
            if in_far and z_next < z_slow_boundary:
                z_next = z_slow_boundary
            z_next = max(float(z_floor), z_next)
            if z_next >= z_cmd - 1e-4:
                z_next = max(float(z_floor), z_cmd - 0.02)
            z_cmd = z_next

            if not far_started and in_far:
                far_started = True
                emit(
                    f"  [连续快降段] z={z_cmd_prev:.1f}->{z_slow_boundary:.1f}mm "
                    f"({far_v_mm_s:.0f}mm/s 连续下发)，之后以 {near_v_mm_s:.0f}mm/s 慢速轻触"
                )

            ik_f: Optional[list[float]] = None
            used_5dof_step = False
            if not force_5dof_ik:
                ik = mc.solve_inv_kinematics(
                    [float(xy[0]), float(xy[1]), z_cmd] + [float(v) for v in ori], ang_seed
                )
                if _angles_within_limits(ik) and abs(float(ik[2])) <= 148.5:
                    ik_f = [float(v) for v in ik]
            if ik_f is None and use_5dof_ik:
                sol5 = DEFAULT_IK_SOLVER.solve_ik_5dof(
                    [float(xy[0]), float(xy[1]), z_cmd],
                    tool_z_axis=tool_z_axis,
                    seed_angles=ang_seed,
                    prefer_continuous=True,
                    lock_world_hose_az_deg=lock_world_hose_az_deg,
                    min_margin_deg=0.5,
                )
                if sol5 is not None:
                    ik_f = [float(v) for v in sol5.angles_deg]
                    used_5dof_step = True
                    if not used_5dof_notice:
                        emit(
                            f"  [5-DOF连续跟踪] z={z_cmd:.1f} 启用零空间避限位逆解"
                            f"（J3={ik_f[2]:.1f}°, 最小余量={sol5.min_margin_deg:.1f}°）"
                        )
                        used_5dof_notice = True
            if ik_f is None:
                status = "no_ik_or_limit"
                contact_pose = au.read_coords(mc)
                emit(f"  [连续下降{i:03d}] z_cmd={z_cmd:.1f} IK无解或关节超限，停止下压")
                break

            mc.send_angles(ik_f, speed_this, _async=True)
            ang_seed = ik_f
            if not virtual:
                time.sleep(dt_tick)

            c = au.read_coords(mc)
            err = mc.get_error_information()
            if c is None:
                status = "read_fail"
                break
            z_meas = float(c[2])
            step_drift = max(au.ang_diff(c[3 + j], ori[j]) for j in range(2))
            lag = z_meas - z_cmd
            dz_cmd = z_cmd_prev - z_cmd
            dz_meas = last_z_meas - z_meas

            # 只有实际确实按指令跟着往下走（≥72% 指令位移）时才更新空中滞后基线；
            # 接触后软硅胶/物块会显著减速（<55% 指令位移），不会把接触滞后学进基线。
            if i >= 2 and dz_meas >= 0.72 * max(0.05, dz_cmd):
                free_lags.append(lag)
                if len(free_lags) > 8:
                    free_lags.pop(0)
            if free_lags:
                baseline_lag = float(statistics.median(free_lags))
            elif baseline_lag is None:
                baseline_lag = lag
            rel_lag = lag - float(baseline_lag)

            two_cmd_drop = (z_cmd_hist[-2] - z_cmd) if len(z_cmd_hist) >= 2 else dz_cmd
            two_meas_drop = (z_meas_hist[-2] - z_meas) if len(z_meas_hist) >= 2 else dz_meas
            z_cmd_hist.append(z_cmd)
            z_meas_hist.append(z_meas)

            rec = {
                "step": i,
                "z_cmd": round(z_cmd, 2),
                "x": round(c[0], 2),
                "y": round(c[1], 2),
                "z_act": round(c[2], 2),
                "z_meas": round(z_meas, 2),
                "lag_mm": round(lag, 2),
                "baseline_lag_mm": round(float(baseline_lag), 2),
                "rel_lag_mm": round(rel_lag, 2),
                "dz_down_mm": round(dz_meas, 2),
                "dz_cmd_mm": round(dz_cmd, 2),
                "drift_deg": round(step_drift, 2),
                "err": int(err) if isinstance(err, int) else err,
            }
            z_trace.append(rec)

            if i % 5 == 0 or rel_lag >= 1.2 or err not in (0, None):
                emit(
                    f"  [连续下降{i:03d}] 目标z={z_cmd:.1f} 实际z={c[2]:.1f} "
                    f"(滞后={lag:+.1f}/基线={baseline_lag:+.1f}, 本周期下移={dz_meas:+.2f}mm, err={err})"
                )

            if err in (1, 2, 3, 4, 5, 6, 16, 17, 18, 19, 32, 33):
                status = f"blocked_error({err})"
                contact_pose = c
                break
            if step_drift > 12.0:
                status = "blocked_drift"
                contact_pose = c
                break

            in_contact_zone = (contact_z_ceiling is None) or (float(z_meas) <= float(contact_z_ceiling))
            # 每拍只走一点点：接触阈值随本拍指令步长自适应（慢速段更灵敏）
            lag_thresh = max(0.8, min(float(rel_lag_thresh_mm), 1.8 * max(dz_cmd, 0.1) + 0.4))
            if not in_contact_zone or i < 3:
                rel_lag_hits = 0
                stall_hits = 0
            else:
                real_pushback = (
                    lag >= 0.7
                    and two_cmd_drop > 0.05
                    and two_meas_drop <= max(0.15, 0.55 * two_cmd_drop)
                )
                if rel_lag >= lag_thresh and real_pushback:
                    rel_lag_hits += 1
                    if rel_lag_hits >= 2:
                        status = "contact_soft_lag"
                        contact_pose = c
                        break
                else:
                    rel_lag_hits = 0

                if (
                    dz_meas < max(0.08, 0.30 * max(dz_cmd, 0.05))
                    and lag >= 0.7
                    and rel_lag >= max(0.7, 0.7 * lag_thresh)
                ):
                    stall_hits += 1
                    if stall_hits >= 2:
                        status = "contact_soft_stall"
                        contact_pose = c
                        break
                else:
                    stall_hits = 0

            last_z_meas = z_meas

        if contact_pose is None:
            contact_pose = au.read_coords(mc)
        return contact_pose, status, z_trace, baseline_lag

    def _park_above_bin_d(self, mc) -> Optional[list[float]]:
        import arm_util as au

        bins = load_bin_poses(self.bins_path)
        park_bin = self.cfg.get("park_bin", "binD")
        pose = bins.get(park_bin)
        cur = au.read_coords(mc)
        # 停放优先保持当前世界朝向 rz（避免飞回 binD 停放时把气管拧转 140°！）
        if cur is not None and len(cur) == 6:
            park_ori = [179.0, 0.0, float(cur[5])]
        else:
            park_ori = list(self.orientation) if len(self.orientation) == 3 else [float(v) for v in au.PICK_ORI]
        if pose is None:
            target_xy = (150.0, -170.0)
            base_z = 170.0
        else:
            target_xy = (float(pose["x"]), float(pose["y"]))
            base_z = float(pose["z"])

        if cur is not None and float(cur[2]) < 192.0:
            self._pure_vertical_lift(mc, target_z=202.0, min_safe_z=192.0, speed=14)

        park_high = self._safe_approach_z(
            mc, target_xy, park_ori,
            candidates=(202.0, 200.0, 195.0, 190.0, 180.0),
        )
        if park_high is None:
            park_ori = [float(v) for v in au.PICK_ORI]
            park_high = self._safe_approach_z(
                mc, target_xy, park_ori,
                candidates=(202.0, 200.0, 195.0, 190.0, 180.0),
            )
        if park_high is None:
            # 固件从远侧 binB 种子解 binD 偶尔不收敛：经近底座安全中继 (135,0,202) 避开相机与立柱稳回 binD！
            sol_mid = DEFAULT_IK_SOLVER.solve_ik_5dof(list(SAFE_MID_XYZ), prefer_continuous=False)
            sol_pk = DEFAULT_IK_SOLVER.solve_ik_5dof([target_xy[0], target_xy[1], 198.0], prefer_continuous=False)
            if sol_mid is not None:
                mc.send_angles([float(v) for v in sol_mid.angles_deg], 16, _async=True)
                au.wait_angles(mc, [float(v) for v in sol_mid.angles_deg], tol=3.0, timeout=12.0, poll=0.15)
            if sol_pk is not None:
                mc.send_angles([float(v) for v in sol_pk.angles_deg], 16, _async=True)
                au.wait_angles(mc, [float(v) for v in sol_pk.angles_deg], tol=3.0, timeout=12.0, poll=0.15)
            return au.read_angles(mc)
        hover = min(park_high, max(195.0, base_z + 55.0))
        moved_pk = self._safe_high_transit(mc, target_xy, park_ori, park_high, holding_block=False, speed=16)
        if moved_pk is None:
            sol_pk = DEFAULT_IK_SOLVER.solve_ik_5dof([target_xy[0], target_xy[1], 198.0], prefer_continuous=False)
            if sol_pk is not None:
                mc.send_angles([float(v) for v in sol_pk.angles_deg], 16, _async=True)
                au.wait_angles(mc, [float(v) for v in sol_pk.angles_deg], tol=3.0, timeout=12.0, poll=0.15)
        elif park_high - hover > 3.0:
            self._safe_move_to(mc, [target_xy[0], target_xy[1], hover], park_ori, 12)
        return au.read_angles(mc)

    def move_to_away(self) -> ArmActionResult:
        t0 = time.perf_counter()
        import arm_util as au

        park_bin = self.cfg.get("park_bin", "binD")
        self._cancel_event.clear()
        with self._serial_lock:
            mc = self._open()
            try:
                self._park_above_bin_d(mc)
                final = au.read_coords(mc)
                bins = load_bin_poses(self.bins_path)
                bp = bins.get(park_bin)
                if final is not None and bp is not None:
                    dist_pk = math.hypot(float(final[0]) - float(bp["x"]), float(final[1]) - float(bp["y"]))
                    if dist_pk > 55.0:
                        return ArmActionResult(
                            False, -8, final, time.perf_counter() - t0, "park",
                            f"停放未到位：当前 ({final[0]:.1f},{final[1]:.1f},{final[2]:.1f}) 距 {park_bin} 仍有 {dist_pk:.0f}mm（请检查是否被其他校准窗口占用了串口）",
                            bin_name=park_bin,
                        )
                return ArmActionResult(
                    True, 0, final, time.perf_counter() - t0, "park",
                    f"已安全停放到 {park_bin} 上方（不挡相机）", bin_name=park_bin,
                )
            except Exception as exc:
                return ArmActionResult(False, -99, None, time.perf_counter() - t0, "park", _format_serial_hint(exc), bin_name=park_bin)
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
        visual_level_cb=None,
        anchor_aruco1_q: Optional[Sequence[float]] = None,
        anchor_aruco_map: Optional[dict[Any, Any]] = None,
        log_cb=None,
    ) -> ArmActionResult:
        t0 = time.perf_counter()
        import arm_util as au

        def emit(text: str) -> None:
            if callable(log_cb):
                try:
                    log_cb(text)
                except Exception:
                    pass

        from .auto_stereo import AutoStereoDLT

        dx, dy, ori = load_tool_offset(self.tool_path)
        comp = SpatialCompensationModel.load_default(DEFAULT_COMP_PATH, self.tool_path)
        auto_dlt = AutoStereoDLT.load_default()
        if auto_dlt is not None:
            # 免手拖全自动 3D 双目 DLT 模式：直接工作在机械臂基座真实毫米系，彻底摆脱旧 dual_cam0/1 畸变与手拖标定！
            q_for_xy, dq_anchor, drift_meta = auto_dlt.apply_bump_recovery(
                point_xyz_mm, anchor_aruco_map, anchor_aruco1_q
            )
            if dq_anchor is not None and (
                abs(dq_anchor[0]) >= 0.8 or abs(dq_anchor[1]) >= 0.8 or float(drift_meta.get("rot_deg", 0.0)) >= 0.5
            ):
                emit(
                    f"[双码防撞镜头纠偏] {drift_meta.get('mode')} | 镜头转角={drift_meta.get('rot_deg', 0):.1f}° "
                    f"残差={drift_meta.get('rmse_mm', 0):.2f}mm | 等效ΔQ=({dq_anchor[0]:+.1f},{dq_anchor[1]:+.1f},{dq_anchor[2]:+.1f})mm，已自动抵消！"
                )
            ori = list(auto_dlt.table_level_ori)
            self.orientation = ori
            pick_ori = list(ori)
            ff_ori = list(ori)
            tip_x, tip_y = float(q_for_xy[0]), float(q_for_xy[1])
            tx, ty = auto_dlt.predict_flange_xy(q_for_xy, current_ori=pick_ori)
            target_xy = [float(tx), float(ty)]
            bz_info = auto_dlt.estimate_layer_info(q_for_xy)
            # 保留用户勾选的 25 点 LED 实时视觉准直（已全面升级为直用最新 DLT (P0,P1) + 真实桌面法向量，0 旧畸变依赖！）
            emit(
                f"[免手拖3D双目DLT] {auto_dlt.describe()} | 真实3D=({q_for_xy[0]:.1f},{q_for_xy[1]:.1f},{q_for_xy[2]:.1f})mm | "
                f"真实高≈{bz_info['h_real_mm']:.1f}mm({bz_info['layers']}层) -> 目标法兰=({target_xy[0]:.1f},{target_xy[1]:.1f}), "
                f"桌面垂直初姿=({pick_ori[0]:.1f}°,{pick_ori[1]:.1f}°)"
            )
        else:
            if comp.mode != "tool_xy_fallback" and comp.ref_ori:
                ori = list(comp.ref_ori)
            self.orientation = ori
            pick_ori = list(ori)
            # 1) 先在原始相机坐标系下用木板零曲面校验异常 Qz（与 board_z_model 同坐标系，杜绝撞镜头重标 A 后坐标系错位！）
            bz_info = comp.predict_board_height_mm(point_xyz_mm, anchor_aruco1_q=anchor_aruco1_q)
            q_sanitized, qz_guard_msg = comp.sanitize_block_q_with_board_z(point_xyz_mm, anchor_aruco1_q=anchor_aruco1_q)
            if qz_guard_msg:
                emit(f"[{qz_guard_msg}]")
            # 2) 再用固定桌面 ArUco#1/#2 3D 角点刚体变换，同步消除相机碰撞引起的旋转 + 3D 平移！
            q_for_xy, dq_anchor, drift_meta = comp.apply_aruco_rigid_drift(
                q_sanitized, anchor_aruco1_q, current_aruco_map=anchor_aruco_map
            )
            if dq_anchor is not None and (
                abs(dq_anchor[0]) >= 0.8 or abs(dq_anchor[1]) >= 0.8 or float(drift_meta.get("rot_deg", 0.0)) >= 0.5
            ):
                emit(
                    f"[ArUco3D防撞镜头纠偏] {drift_meta.get('mode')} | 镜头转角={drift_meta.get('rot_deg', 0):.1f}° "
                    f"残差={drift_meta.get('rmse_mm', 0):.2f}mm | 等效ΔQ=({dq_anchor[0]:+.1f},{dq_anchor[1]:+.1f},{dq_anchor[2]:+.1f})mm，已自动抵消！"
                )
            base_ori = list(ori)
            tx, ty = comp.predict_flange_xy(q_for_xy, current_ori=base_ori, current_rz=base_ori[2])
            target_xy = [float(tx), float(ty)]
            tip_x, tip_y = target_xy[0], target_xy[1]
            ff_ori = comp.predict_feedforward_ori(target_xy[0], target_xy[1], rz_deg=pick_ori[2])
            if ff_ori is not None:
                tz_ff = euler_xyz_deg_to_rot(ff_ori)[:, 2]
                if float(tz_ff[2]) > 0.0:
                    tz_ff = -tz_ff
                if DEFAULT_IK_SOLVER.solve_ik_5dof([target_xy[0], target_xy[1], 108.0], tool_z_axis=tz_ff, prefer_continuous=False, min_margin_deg=0.5) is not None:
                    pick_ori = list(ff_ori)
                    ori = list(ff_ori)
                    emit(f"[5点前馈倾角] 0秒预摆正 -> 姿态=({pick_ori[0]:.1f}°, {pick_ori[1]:.1f}°, {pick_ori[2]:.1f}°)")
            bz_s = f" | 木板消Qz真实高≈{bz_info['h_real_mm']:.1f}mm({bz_info['layers']}层)" if bz_info is not None else ""
            emit(
                f"[全空间补偿] {comp.describe()} | Q=({q_for_xy[0]:.1f},{q_for_xy[1]:.1f},{q_for_xy[2]:.1f}){bz_s} "
                f"-> 目标法兰=({target_xy[0]:.1f},{target_xy[1]:.1f})"
            )
        fast_z_cfg = float(self.cfg.get("fast_z", 180.0))
        floor_z = max(SAFE_PICK_FLOOR_Z_MIN, float(self.cfg.get("pick_floor_z", 100.0)))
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
        self._cancel_event.clear()
        with self._serial_lock:
            return self._pick_and_place_locked(
                point_xyz_mm, target_xy, tip_x, tip_y, ori, pick_ori, ff_ori, comp, bz_info,
                dest_xy, dest_ori, bin_pose, target_bin, fast_z_cfg, floor_z, max_drift,
                hover_only, visual_level_cb, emit, steps, t0,
            )

    def _pick_and_place_locked(
        self,
        point_xyz_mm, target_xy, tip_x, tip_y, ori, pick_ori, ff_ori, comp, bz_info,
        dest_xy, dest_ori, bin_pose, target_bin, fast_z_cfg, floor_z, max_drift,
        hover_only, visual_level_cb, emit, steps, t0,
    ) -> ArmActionResult:
        import arm_util as au

        # 视觉深度辅助：Q.z 是当前物块自身三角化深度（堆叠块自然抬高），不拟合统一高度平面
        visual_margin_mm = float(self.cfg.get("visual_slow_margin_mm", VISUAL_SLOW_MARGIN_MM))
        z_obj_real: Optional[float] = None
        visual_contact_z: Optional[float] = None
        if bz_info is not None and "table_z_mm" in bz_info:
            try:
                z_obj_real = float(bz_info["table_z_mm"]) + float(bz_info["h_real_mm"])
                h_real_mm = float(bz_info["h_real_mm"])
                if -12.0 <= h_real_mm <= 130.0:
                    visual_contact_z = z_obj_real + float(
                        self.cfg.get("visual_contact_offset_mm", VISUAL_CONTACT_OFFSET_MM)
                    )
            except Exception:
                z_obj_real, visual_contact_z = None, None

        mc = self._open()
        holding = False
        pick_xy = None
        z_contact = None
        az = 202.0
        start_angles = au.read_angles(mc)

        try:
            au.set_pump(mc, False)
            # 0.5 多分支 5-DOF 全行程逆解预规划：J1~J5 解位置与竖直度（近角点仅允许 <=5.5° 微倾，防吸盘漏气！），
            #     J6 独立解耦锁死气管世界朝向防缠绕防扫块！两层叠块按 z_target=140mm 规划，绝不为了迁就 107mm 把二层吸嘴掰歪 9°！
            using_5dof_plan = False
            using_tilt_fallback = False
            plan_5dof: Optional[dict[str, Any]] = None
            cur_ang_chk = au.read_angles(mc)
            hose_lock_az = (
                flange_world_azimuth_deg(cur_ang_chk)
                if cur_ang_chk is not None
                else float(ori[2])
            )
            # 保留 5 点前馈倾角的笔直轴向作为首选规划轴，避免固件受限切入 5-DOF 时冲掉前馈倾角！
            pref_tz = euler_xyz_deg_to_rot(pick_ori)[:, 2]
            if float(pref_tz[2]) > 0.0:
                pref_tz = -pref_tz
            z_plan_target = 140.0 if (bz_info is not None and float(bz_info.get("h_real_mm", 0.0)) >= 62.0) else 112.0
            z_hover_plan = 168.0
            if visual_contact_z is not None:
                z_hover_plan = max(168.0, min(192.0, visual_contact_z + visual_margin_mm + 2.0))
            traj_plan = DEFAULT_IK_SOLVER.plan_vertical_pick_trajectory(
                [tip_x, tip_y],
                z_high=202.0,
                z_hover=z_hover_plan,
                z_target=z_plan_target,
                z_floor=floor_z,
                step_mm=2.0,
                tool_z_axis=pref_tz,
                current_angles=cur_ang_chk,
                lock_world_hose_az_deg=hose_lock_az,
                allow_tilt_fallback=True,
                nozzle_length_mm=comp.nozzle_length_mm,
            )
            if traj_plan is not None and (traj_plan["branch"] == "reverse_shoulder" or float(traj_plan.get("tilt_deg", 0.0)) > 0.1):
                using_5dof_plan = True
                using_tilt_fallback = float(traj_plan.get("tilt_deg", 0.0)) > 0.1
                plan_5dof = traj_plan
                target_xy = [float(v) for v in traj_plan["flange_xy_used"]]
                pick_ori = list(traj_plan["hover_ori"])
                ori = list(pick_ori)
                if using_tilt_fallback:
                    emit(
                        f"[近距微倾避限位+J6防扭管] 严格竖直接近 J3 限位，自动采用 {traj_plan['tilt_deg']:.1f}° 腕部外展微倾 + "
                        f"吸嘴杠杆补偿 -> 法兰=({target_xy[0]:.1f},{target_xy[1]:.1f})（吸嘴尖端 0 偏移，余量={traj_plan['min_margin_deg']}°, "
                        f"悬停z={traj_plan['hover_z']}mm, 可下压至 z={traj_plan['z_min_reached']}mm）"
                    )
                    steps.append(f"multi_branch(tilt={traj_plan['tilt_deg']}deg,margin={traj_plan['min_margin_deg']}deg)")
                else:
                    emit(
                        f"[多分支5-DOF逆解+J6防扭管] 近距自动启用【反手高余量分支】并锁死气管世界朝向 {hose_lock_az:+.0f}° "
                        f"（最小余量={traj_plan['min_margin_deg']}°, 肘高={traj_plan['min_elbow_z_mm']}mm, "
                        f"可连续下压至 z={traj_plan['z_min_reached']}mm）"
                    )
                    steps.append(f"multi_branch(reverse,hose={hose_lock_az:+.0f}deg,margin={traj_plan['min_margin_deg']}deg)")
            elif cur_ang_chk is not None and traj_plan is not None:
                # 若旧固件固定 rz 在高空或底部无解，也直接切到 5-DOF 规划结果（彻底消除 code=32 假不可达！）
                ik_115 = mc.solve_inv_kinematics([target_xy[0], target_xy[1], 115.0] + pick_ori, cur_ang_chk)
                az_chk = self._safe_approach_z(mc, target_xy, pick_ori, candidates=(202.0, 200.0, 195.0, 185.0))
                if (az_chk is None) or (not _angles_within_limits(ik_115)) or abs(float(ik_115[2])) > 148.5:
                    using_5dof_plan = True
                    plan_5dof = traj_plan
                    pick_ori = list(traj_plan["hover_ori"])
                    ori = list(pick_ori)
                    emit(
                        f"[多分支5-DOF逆解+J6防扭管] 固件固定姿态受限，自动接管正向最优轨迹 "
                        f"（rz={pick_ori[2]:.0f}°, 最小余量={traj_plan['min_margin_deg']}°, 可下压至 z={traj_plan['z_min_reached']}mm）"
                    )
                    steps.append(f"multi_branch(fwd_5dof,rz={pick_ori[2]:.0f})")

            # 1 & 2. 移到目标上方并进入预接触悬停位（出发前先纯垂直拔高 + 全连杆两层禁飞区校核！）
            if using_5dof_plan and plan_5dof is not None:
                # 先在当前位置纯垂直抬至安全夹层 (202mm，下越两层叠块、上避 295mm 吊装相机！)
                self._pure_vertical_lift(mc, target_z=202.0, min_safe_z=195.0, speed=15, log_cb=emit)
                az = float(plan_5dof["high_z"])
                hi_angs = [float(v) for v in plan_5dof["high_angles"]]
                hov_angs = [float(v) for v in plan_5dof["hover_angles"]]
                ang_now = au.read_angles(mc)
                if ang_now is not None:
                    ok_p5, mfz, mtz, mlz = check_joint_path_workspace_clearance(ang_now, hi_angs, holding_block=False)
                    if not ok_p5:
                        emit(f"[禁飞区安全绕行] 5-DOF直飞逼近禁飞区({mfz}/{mtz}/{mlz}mm)，先经安全中继 {SAFE_MID_XYZ}！")
                        c_mid = au.read_coords(mc)
                        self._safe_move_to(mc, list(SAFE_MID_XYZ), [179.0, 0.0, float(c_mid[5]) if c_mid else 136.0], 15)
                mc.send_angles(hi_angs, 15, _async=True)
                au.wait_angles(mc, hi_angs, tol=2.5, timeout=14.0, poll=0.15)
                steps.append(f"plan5_high_z({az:.0f})")
                mc.send_angles(hov_angs, 14, _async=True)
                au.wait_angles(mc, hov_angs, tol=2.5, timeout=12.0, poll=0.15)
                aligned = au.read_coords(mc)
                if aligned is None:
                    return ArmActionResult(
                        False, -3, None, time.perf_counter() - t0, "hover",
                        "5-DOF 分支悬停后读不到坐标", bin_name=target_bin,
                        target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)], trajectory=steps,
                    )
                pick_ori = [float(v) for v in aligned[3:6]]
                ori = list(pick_ori)
                descend_cmd_xy = [float(aligned[0]), float(aligned[1])]
                steps.append(f"plan5_hover({aligned[0]:.1f},{aligned[1]:.1f},{aligned[2]:.1f})")
            else:
                az = self._safe_approach_z(
                    mc, target_xy, ori,
                    candidates=(202.0, 200.0, 195.0, 190.0, 185.0, 180.0),
                )
                if az is None:
                    return ArmActionResult(
                        False, 32, au.read_coords(mc), time.perf_counter() - t0, "approach",
                        "目标上方没有可达高度", bin_name=target_bin,
                        target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)], trajectory=steps,
                    )

                moved_az = self._safe_high_transit(
                    mc, target_xy, ori, az, holding_block=False, speed=15, log_cb=emit
                )
                if moved_az is None:
                    return ArmActionResult(
                        False, 32, au.read_coords(mc), time.perf_counter() - t0, "hover",
                        "目标上方 IK 无解或超限", bin_name=target_bin,
                        target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)], trajectory=steps,
                    )
                # 高空到位后立刻锁死实际 rz：杜绝下面从 z=260 降到 z=168 时 J6 解除防甩管钳位突然甩管撞飞叠块！
                ori[2] = float(moved_az[5])
                pick_ori[2] = float(moved_az[5])
                steps.append(f"hover_z({az:.0f},rz={ori[2]:.0f})")

                # 2. 快下到安全预接触高度（默认 176，对抗远角 -8mm 自重下垂，确保实际高度 >= 166mm 远离两层叠块顶面 154mm！）
                fast_z = min(fast_z_cfg, az - 10.0) if az > fast_z_cfg + 10.0 else az
                if visual_contact_z is not None:
                    # 堆叠物块较高时自动抬高快下终点，保证快速下降段始终停在预计触碰点上方
                    z_fast_safe = visual_contact_z + visual_margin_mm + 2.0
                    if fast_z < z_fast_safe:
                        fast_z = min(az, z_fast_safe)
                if abs(az - fast_z) > 2.0:
                    moved_fz = self._safe_move_to(mc, [target_xy[0], target_xy[1], fast_z], ori, 16)
                    if moved_fz is None:
                        return ArmActionResult(
                            False, 32, au.read_coords(mc), time.perf_counter() - t0, "fast_descend",
                            "快下 IK 无解或超限", bin_name=target_bin,
                            target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)], trajectory=steps,
                        )
                    ori[2] = float(moved_fz[5])
                    pick_ori[2] = float(moved_fz[5])
                aligned, descend_cmd_xy = self._align_xy_integral(mc, target_xy, ori, speed=10, tol=0.5, rounds=5)
                if aligned is None:
                    return ArmActionResult(
                        False, -3, au.read_coords(mc), time.perf_counter() - t0, "align_xy",
                        "XY 闭环修正失败", bin_name=target_bin,
                        target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)], trajectory=steps,
                    )
                # 实测防下垂兜底：若远角自重下垂导致实际 z < 166mm（离两层叠块太近），立刻闭环补抬回实际 z>=168mm！
                if float(aligned[2]) < 166.0:
                    z_boost = min(az - 5.0, float(aligned[2]) + (169.0 - float(aligned[2])) * 1.4)
                    m_up = self._safe_move_to(mc, [descend_cmd_xy[0], descend_cmd_xy[1], z_boost], ori, 14)
                    if m_up is not None:
                        aligned = m_up
                # 仅检查竖直倾角漂移 (rx, ry)；若 _safe_move_to 因防 J6 甩管把 rz 钳在同侧，直接同步当前实际 rz
                ori[2] = float(aligned[5])
                pick_ori[2] = float(aligned[5])
                drift = max(au.ang_diff(aligned[3 + i], ori[i]) for i in range(2))
                if drift > max_drift:
                    if self._safe_move_to(mc, [descend_cmd_xy[0], descend_cmd_xy[1], aligned[2]], ori, 14, tol_deg=3.0) is not None:
                        aligned2, descend_cmd_xy = self._align_xy_integral(mc, target_xy, ori, speed=10, tol=0.6, rounds=3)
                        aligned = aligned2 or au.read_coords(mc)
                        if aligned is not None:
                            ori[2] = float(aligned[5])
                            pick_ori[2] = float(aligned[5])
                            drift = max(au.ang_diff(aligned[3 + i], ori[i]) for i in range(2))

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

            # 3. 先摆正再下压：
            #    - 若已标定 z=166mm 高空调平零点 (high_z_tilt_ref.json)：无论单块还是双层叠块，统一先在 z≈166mm
            #      安全高空完成视觉闭环摆正，随后一口气平稳轻触下压！
            #    - 若尚未标定高空零点：自动退回到两段安全探高（166->143 遇叠块秒刹车，无叠块再于 143 调平）。
            from .led_tilt_probe import load_high_z_tilt_ref

            using_dlt_mode = (bz_info is not None and "table_z_mm" in bz_info)
            has_high_z_ref = using_dlt_mode or (load_high_z_tilt_ref() is not None)
            contact: Optional[list[float]] = None
            status = "floor_reached"
            base_lag: Optional[float] = None
            need_stage2_descend = True

            def _apply_visual_level_at_current() -> None:
                nonlocal pick_ori, target_xy, aligned, descend_cmd_xy
                try:
                    lvl = visual_level_cb(mc, [aligned[0], aligned[1], aligned[2]], pick_ori, emit)
                except Exception as exc:
                    emit(f"[视觉调平异常] {exc}（安全保留原姿态继续）")
                    lvl = None
                if isinstance(lvl, dict) and lvl.get("ok") and lvl.get("leveled_ori"):
                    pick_ori = [float(v) for v in lvl["leveled_ori"]]
                    steps.append(f"visual_level({lvl.get('message', 'ok')})")
                    # 视觉调平把物理吸嘴从歪斜调成真正竖直：此时应以“相机实测法向量变化量 Δn”而不是“舵机编码器角 R(pick_ori)”算微调，
                    # 避免把舵机本身下垂补偿角误当成真实歪斜多平移 5~10mm！
                    comp_shift = [0.0, 0.0]
                    fn = lvl.get("final_normal")
                    in_n = lvl.get("init_normal")
                    if fn is not None and in_n is not None:
                        d_tilt = comp.tilt_lever_shift_xy(fn, in_n)
                        # 只在视觉真把歪斜改小 > 1.5° 时才补偿对应尖端微移（上限 6mm 防误拉）
                        if math.hypot(float(d_tilt[0]), float(d_tilt[1])) >= 1.5:
                            mag_d = math.hypot(float(d_tilt[0]), float(d_tilt[1]))
                            if mag_d > 6.0:
                                d_tilt = d_tilt * (6.0 / mag_d)
                            comp_shift[0] += float(d_tilt[0])
                            comp_shift[1] += float(d_tilt[1])
                            emit(f"[视觉调平Δn尖端微补] L={comp.nozzle_length_mm:.0f}mm -> Δxy=({d_tilt[0]:+.1f}, {d_tilt[1]:+.1f}) mm")
                    f_led = lvl.get("final_led_xyz")
                    if (not using_dlt_mode) and f_led is not None:
                        vtrim = comp.compute_visual_xy_trim(point_xyz_mm, f_led, max_trim_mm=12.0)
                        if vtrim is not None:
                            comp_shift[0] += float(vtrim[0])
                            comp_shift[1] += float(vtrim[1])
                            emit(f"[LED闭环XY微调] Δxy=({vtrim[0]:+.1f}, {vtrim[1]:+.1f}) mm")
                    if abs(comp_shift[0]) > 0.3 or abs(comp_shift[1]) > 0.3:
                        mag = (comp_shift[0] ** 2 + comp_shift[1] ** 2) ** 0.5
                        if mag > 14.0:
                            comp_shift[0] *= 14.0 / mag
                            comp_shift[1] *= 14.0 / mag
                        cand_xy = [target_xy[0] + comp_shift[0], target_xy[1] + comp_shift[1]]
                    else:
                        cand_xy = list(target_xy)
                    tz_chk = euler_xyz_deg_to_rot(pick_ori)[:, 2]
                    if float(tz_chk[2]) > 0.0:
                        tz_chk = -tz_chk
                    chk_bot = DEFAULT_IK_SOLVER.solve_ik_5dof(
                        [cand_xy[0], cand_xy[1], 108.0],
                        tool_z_axis=tz_chk,
                        prefer_continuous=False,
                        min_margin_deg=0.5,
                    )
                    if chk_bot is None:
                        emit("[调平防限位回退] 调平后姿态在底部 z=108mm 接近 J3 限位，自动恢复原竖直姿态继续下压！")
                        pick_ori = list(ori)
                        self._safe_move_to(mc, [target_xy[0], target_xy[1], aligned[2]], pick_ori, 14)
                    else:
                        target_xy = cand_xy
                        if abs(comp_shift[0]) > 0.3 or abs(comp_shift[1]) > 0.3:
                            steps.append(f"comp_xy({comp_shift[0]:+.1f},{comp_shift[1]:+.1f})")
                        re_aligned, descend_cmd_xy = self._align_xy_integral(mc, target_xy, pick_ori, speed=10, tol=0.5, rounds=4)
                        if re_aligned is not None:
                            aligned = re_aligned
                elif isinstance(lvl, dict):
                    steps.append(f"visual_level_skip({lvl.get('message', '-')})")

            if visual_contact_z is not None:
                plan_preview = plan_visual_descent(
                    aligned[2], floor_z, visual_contact_z,
                    margin_mm=visual_margin_mm, near_step_mm=1.5,
                )
                far_travel = max(0.0, float(aligned[2]) - float(plan_preview["z_slow"]))
                near_target = max(float(floor_z), float(visual_contact_z))
                near_travel = max(0.0, float(plan_preview["z_slow"]) - near_target)
                emit(
                    f"[视觉深度辅助下降] 物块顶面 z≈{z_obj_real:.1f}mm"
                    f"（相对木板高 {float(bz_info['h_real_mm']):.1f}mm，{bz_info.get('layers')}层）"
                    f" -> 预计触碰法兰 z≈{visual_contact_z:.1f}mm；"
                    f"z≈{plan_preview['z_slow']:.1f}mm 以上连续快降({far_travel / VISUAL_SMOOTH_FAR_V_MM_S:.1f}s)，"
                    f"以下连续慢速轻触({near_travel / VISUAL_SMOOTH_NEAR_V_MM_S:.1f}s到预计触碰)"
                )

            in_led_sweet_spot = (168.0 <= float(target_xy[0]) <= 208.0) and (-36.0 <= float(target_xy[1]) <= 26.0)
            z_trace_used: list[dict[str, Any]] = []
            if callable(visual_level_cb) and (not using_tilt_fallback):
                if (not using_dlt_mode) and ff_ori is not None and not in_led_sweet_spot:
                    emit(
                        f"[5点前馈接管边缘调平] 目标 ({target_xy[0]:.0f},{target_xy[1]:.0f}) 位于双目边缘外推区，"
                        "直接信任 5 点前馈倾角 0 秒下压（避免高空边缘假倾角原地试探蹭块）！"
                    )
                    steps.append("ff_tilt_edge_direct")
                elif has_high_z_ref:
                    # 统一先在安全高空 z≈166~172mm 精确摆正（严禁降到 164mm 以下以免蹭到两层叠块！）
                    if float(aligned[2]) > 173.0:
                        m_lz = self._safe_move_to(mc, [descend_cmd_xy[0], descend_cmd_xy[1], 168.0], pick_ori, 14)
                        if m_lz is not None:
                            aligned = m_lz
                    _apply_visual_level_at_current()
                elif float(aligned[2]) > 145.0:
                    emit(f"[两段安全探高] 从 z={aligned[2]:.1f}mm 轻触探测至 143mm（遇双层叠块立刻轻触刹车，无叠块再于 143mm 视觉调平）...")
                    c1, st1, zt1, bl1 = self._descend_soft_touch(
                        mc, (descend_cmd_xy[0], descend_cmd_xy[1]), pick_ori, aligned[2], 143.0,
                        step_mm=1.5, speed=12, settle_s=VISUAL_NEAR_SETTLE_S, rel_lag_thresh_mm=2.0,
                        use_5dof_ik=True, force_5dof_ik=using_5dof_plan,
                        lock_world_hose_az_deg=hose_lock_az,
                        visual_contact_z=visual_contact_z,
                        visual_margin_mm=visual_margin_mm,
                        smooth=True,
                        log_cb=emit,
                    )
                    if st1 != "floor_reached":
                        contact, status, base_lag, z_trace_used = c1, st1, bl1, zt1
                        need_stage2_descend = False
                        if c1 is not None and st1.startswith("contact_"):
                            emit(f"[检测到叠块顶面] 已在 z={c1[2]:.1f}mm 轻触刹车，直接开泵吸取！")
                    else:
                        if c1 is not None:
                            aligned = c1
                        _apply_visual_level_at_current()
                else:
                    _apply_visual_level_at_current()

            # 视觉 Z 深度有 ±10mm 级噪声：触碰有效上限 = 预计触碰法兰 + (视觉余量 + 6mm)，
            # 既封堵半空误触发，又不会因 Q.z 偏低几毫米把真实叠块接触误拦掉；
            # 叠块高度越高，上限随该物块自身 Q.z 自动抬升（最高 174mm），不再只认同一层高度。
            visual_slack_mm = max(16.0, visual_margin_mm + 6.0)
            dlt_contact_ceiling = None
            allowed_max_contact_z = float(self.cfg.get("max_contact_z", 164.0))
            if z_obj_real is not None:
                est_contact_z = (visual_contact_z if visual_contact_z is not None
                                 else (z_obj_real + VISUAL_CONTACT_OFFSET_MM))
                dlt_contact_ceiling = max(122.0, min(174.0, est_contact_z + visual_slack_mm))
                allowed_max_contact_z = max(allowed_max_contact_z, min(174.0, est_contact_z + visual_slack_mm))

            if need_stage2_descend:
                contact, status, z_trace_used, base_lag = self._descend_soft_touch(
                    mc, (descend_cmd_xy[0], descend_cmd_xy[1]), pick_ori, aligned[2], floor_z,
                    step_mm=1.5, speed=12, settle_s=VISUAL_NEAR_SETTLE_S, rel_lag_thresh_mm=2.0,
                    use_5dof_ik=True, force_5dof_ik=using_5dof_plan,
                    lock_world_hose_az_deg=hose_lock_az,
                    contact_z_ceiling=dlt_contact_ceiling,
                    visual_contact_z=visual_contact_z,
                    visual_margin_mm=visual_margin_mm,
                    smooth=True,
                    log_cb=emit,
                )
            steps.append(f"soft_touch({status},z={contact[2]:.1f})" if contact is not None else f"soft_touch({status})")
            if status == "cancelled":
                au.set_pump(mc, False)
                return ArmActionResult(
                    False, -98, contact or au.read_coords(mc), time.perf_counter() - t0, "cancelled",
                    "已响应安全急停中止下压并关泵", bin_name=target_bin,
                    target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)], trajectory=steps,
                )
            if contact is None or status == "read_fail":
                au.set_pump(mc, False)
                self._pure_vertical_lift(mc, target_z=202.0, min_safe_z=195.0, speed=14, log_cb=emit)
                return ArmActionResult(
                    False, -5, au.read_coords(mc), time.perf_counter() - t0, "descend",
                    f"下压中读不到坐标 ({status})，已关泵原地垂直回撤",
                    bin_name=target_bin, target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)],
                    trajectory=steps,
                )
            if status == "floor_reached":
                au.set_pump(mc, False)
                self._pure_vertical_lift(mc, target_z=202.0, min_safe_z=195.0, speed=14, log_cb=emit)
                return ArmActionResult(
                    False, -6, contact, time.perf_counter() - t0, "descend",
                    f"降到安全下限 z={floor_z:.0f}mm 仍未触及物块（实际z={contact[2]:.1f}mm），未开泵，已原地垂直安全回撤",
                    bin_name=target_bin, target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)],
                    trajectory=steps,
                )
            # 严禁在半空因关节限位/姿态漂移/IK无解误开泵空吸：
            #   - 任何 blocked_*（含 blocked_error / blocked_drift）或 no_ik_or_limit 一律禁止开泵！
            #   - 只要是真实物理轻触 contact_soft_lag / contact_soft_stall 且高度不超过按视觉深度
            #     自适应放宽的上限（单层 ~164mm，叠块自动抬升到最高 174mm）即可开泵。
            max_contact_z = allowed_max_contact_z
            if status.startswith("blocked_") or status == "no_ik_or_limit" or float(contact[2]) > max_contact_z:
                au.set_pump(mc, False)
                try:
                    mc.clear_error_information()
                except Exception:
                    pass
                self._pure_vertical_lift(mc, target_z=202.0, min_safe_z=195.0, speed=14, log_cb=emit)
                return ArmActionResult(
                    False, -7, contact, time.perf_counter() - t0, "descend_limit",
                    f"在 z={contact[2]:.1f}mm 触发关节限位/异常 ({status})，已禁止开泵并原地垂直安全回撤（允许真实触碰高度 <= {max_contact_z:.0f}mm）",
                    bin_name=target_bin, target_flange_xy=[round(target_xy[0], 1), round(target_xy[1], 1)],
                    trajectory=steps,
                )

            # 贴合成功 -> 先开泵建负压，再仅给 1 步受控 -2.5mm 硅胶褶皱贴合轻压（既彻底贴严不漏气，又绝不狠摁 9mm 压塌叠块！）
            try:
                mc.clear_error_information()
            except Exception:
                pass
            if len(contact) >= 6:
                pick_ori[2] = float(contact[5])
            au.set_pump(mc, True)
            time.sleep(0.20)
            last_cmd_z = float(z_trace_used[-1]["z_cmd"]) if z_trace_used else float(contact[2])
            # 轻触刹车时软硅胶吸盘已轻贴 2mm，开泵后再补微幅 -1.5mm 压实吸盘唇边锁紧负压，既不漏气也不压塌叠块！
            z_seal = max(float(floor_z) - 2.0, min(float(contact[2]) - 1.5, last_cmd_z - 1.5))
            cur_seal_ang = au.read_angles(mc)
            if cur_seal_ang is not None:
                seal_ik = None
                if not using_5dof_plan:
                    ik_s = mc.solve_inv_kinematics(
                        [descend_cmd_xy[0], descend_cmd_xy[1], z_seal] + [float(v) for v in pick_ori],
                        cur_seal_ang,
                    )
                    if _angles_within_limits(ik_s) and abs(float(ik_s[2])) <= 148.5:
                        seal_ik = [float(v) for v in ik_s]
                if seal_ik is None:
                    tz_s = euler_xyz_deg_to_rot(pick_ori)[:, 2]
                    if float(tz_s[2]) > 0.0:
                        tz_s = -tz_s
                    sol_s = DEFAULT_IK_SOLVER.solve_ik_5dof(
                        [descend_cmd_xy[0], descend_cmd_xy[1], z_seal],
                        tool_z_axis=tz_s,
                        seed_angles=cur_seal_ang,
                        prefer_continuous=True,
                        lock_world_hose_az_deg=hose_lock_az,
                        min_margin_deg=0.5,
                    )
                    if sol_s is not None:
                        seal_ik = [float(v) for v in sol_s.angles_deg]
                if seal_ik is not None:
                    mc.send_angles(seal_ik, 8, _async=True)
                    time.sleep(0.35)
            time.sleep(0.55)

            z_contact = float(contact[2])
            pick_xy = [float(contact[0]), float(contact[1])]
            holding = True

            # 4. 硬规则：吸上物块后【必须先原地纯垂直直提至安全夹层 z≈202mm（块底>=84mm高过两层叠块，腕顶<=277mm低于吊装相机！）】，
            #    绝对不允许低空横向拖拽、也绝不抬太高撞头顶相机！
            lifted = self._pure_vertical_lift(mc, target_z=204.0, min_safe_z=198.0, speed=12, log_cb=emit)
            if lifted is None or float(lifted[2]) < 190.0:
                raise RuntimeError(
                    f"吸上物块后原地纯垂直提拉高度不足 (z={lifted[2] if lifted else 'None'}mm < 190mm)，禁止横向移动以防撞飞工作区叠块！"
                )
            pick_ori[2] = float(lifted[5])
            steps.append(f"pure_lift({lifted[2]:.0f})")

            cand_dest_oris = [
                [179.0, 0.0, float(pick_ori[2])],
                list(pick_ori),
            ]
            if bin_pose is not None:
                cand_dest_oris.append([float(bin_pose["rx"]), float(bin_pose["ry"]), float(pick_ori[2])])
                cand_dest_oris.append(list(dest_ori))
            dest_az = None
            for cand_ori in cand_dest_oris:
                # 挂块平飞高度封顶 <=204mm（防撞头顶相机）；远箱 binB(r=284mm) 已由外走廊 (135,155,202) 绕入，
                # 在箱口外侧允许最低 165mm 抵达（远箱球面物理极限约 165mm）
                z_try = self._safe_approach_z(
                    mc, dest_xy, cand_ori,
                    candidates=(204.0, 202.0, 200.0, 195.0, 190.0, 185.0, 175.0, 165.0),
                )
                if z_try is not None:
                    dest_ori = list(cand_ori)
                    dest_az = z_try
                    break
            if dest_az is None:
                raise RuntimeError(f"箱子 {target_bin} 超出高空安全可达范围")

            moved_dest = self._safe_high_transit(
                mc, dest_xy, dest_ori, dest_az, holding_block=True, speed=15, log_cb=emit
            )
            if moved_dest is None:
                raise RuntimeError(f"移动到 {target_bin} 上方 IK 无解")
            # 若 _safe_move_to 触发了防 J6 跨 ±180° 甩管保护，同步锁住当前实际 rz，确保箱口下降也不回甩！
            dest_ori = [float(dest_ori[0]), float(dest_ori[1]), float(moved_dest[5])]
            steps.append(f"move_{target_bin}({dest_xy[0]:.1f},{dest_xy[1]:.1f},{dest_az:.0f},rz={dest_ori[2]:.0f})")

            # 5. 在箱口安全高度平稳释放（不低于箱子基准 z+25mm 且至少 155mm，彻底杜绝把吸住的木块强行摁进箱底或压碎箱内已有木块！）
            bin_base_z = float(bin_pose["z"]) if (bin_pose is not None and bin_pose.get("z") is not None) else 130.0
            z_release = min(dest_az - 10.0, max(155.0, bin_base_z + 25.0))
            if z_release < dest_az - 3.0:
                self._safe_move_to(mc, [dest_xy[0], dest_xy[1], z_release], dest_ori, 10, tol_deg=3.0)
            au.set_pump(mc, False)
            holding = False
            time.sleep(0.5)
            # 释放后也先原地纯垂直抬起再回停放位（封顶 <=202mm），避免低空刮碰箱沿或撞相机
            self._pure_vertical_lift(mc, target_z=min(dest_az, 202.0), min_safe_z=195.0, speed=14, log_cb=emit)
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
            # 异常安全回退：先关泵泄压；若是急停指令则立刻释放串口交由 emergency_recover 接管，否则原地垂直拔高回停放位
            try:
                au.set_pump(mc, False)
                steps.append("emergency_pump_off")
            except Exception:
                pass
            if not self._cancel_event.is_set():
                try:
                    self._pure_vertical_lift(mc, target_z=202.0, min_safe_z=195.0, speed=14)
                    self._park_above_bin_d(mc)
                    steps.append("emergency_park")
                except Exception:
                    pass
            return ArmActionResult(
                False, -98 if self._cancel_event.is_set() else -99, au.read_coords(mc), time.perf_counter() - t0,
                "cancelled" if self._cancel_event.is_set() else "recover",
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
        visual_level_cb=None,
        anchor_aruco1_q: Optional[Sequence[float]] = None,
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

        from .auto_stereo import AutoStereoDLT

        dx, dy, ori = load_tool_offset(self.tool_path)
        comp = None
        q_aligned = list(point_xyz_mm)
        auto_dlt = AutoStereoDLT.load_default()
        if auto_dlt is not None:
            ori = list(auto_dlt.table_level_ori)
            self.orientation = ori
            q_rest, dq_anchor, _ = auto_dlt.apply_bump_recovery(point_xyz_mm, None, anchor_aruco1_q)
            q_aligned = list(q_rest)
            tx, ty = auto_dlt.predict_flange_xy(q_rest, current_ori=ori)
            target_xy = [float(tx), float(ty)]
            emit(f"[免手拖3D双目DLT验准] Q=({q_rest[0]:.1f},{q_rest[1]:.1f},{q_rest[2]:.1f}) -> 法兰目标=({tx:.1f},{ty:.1f})")
        else:
            comp = SpatialCompensationModel.load_default(DEFAULT_COMP_PATH, self.tool_path)
            if comp.mode != "tool_xy_fallback" and comp.ref_ori:
                ori = list(comp.ref_ori)
            self.orientation = ori
            q_aligned, dq_anchor = comp.apply_aruco1_drift(point_xyz_mm, anchor_aruco1_q)
            if dq_anchor is not None and (abs(dq_anchor[0]) >= 0.8 or abs(dq_anchor[1]) >= 0.8):
                emit(
                    f"[ArUco#1防支架漂移] 实时漂移 ΔQ=({dq_anchor[0]:+.1f},{dq_anchor[1]:+.1f},{dq_anchor[2]:+.1f})mm，已自动归零纠偏！"
                )
            tx, ty = comp.predict_flange_xy(q_aligned, current_ori=ori, current_rz=ori[2])
            target_xy = [float(tx), float(ty)]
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

        # 安全保护：防止误识别把机械臂带飞或戳进立柱/砸穿桌面
        floor_z = max(SAFE_TABLE_PROBE_FLOOR_Z_MIN, float(floor_z))
        if not (90.0 <= target_xy[0] <= 265.0 and -110.0 <= target_xy[1] <= 120.0) or (
            target_xy[0] >= CAMERA_POLE_X_MIN and abs(target_xy[1]) <= CAMERA_POLE_Y_HALF
        ):
            msg = f"{label} 计算出的法兰目标 ({target_xy[0]:.1f}, {target_xy[1]:.1f}) 超出安全测试区或侵入相机立柱禁区，已取消"
            return ArmActionResult(False, -11, None, time.perf_counter() - t0, "validate", msg), diag

        steps: list[str] = [f"target_flange=({target_xy[0]:.1f},{target_xy[1]:.1f})"]
        self._cancel_event.clear()
        with self._serial_lock:
            return self._probe_and_suck_locked(
                point_xyz_mm, target_xy, ori, comp, q_aligned, auto_dlt,
                label, start_z, floor_z, step_mm, speed, settle_s,
                stall_threshold_mm, suck_hold_s, max_drift, visual_level_cb,
                emit, steps, diag, t0,
            )

    def _probe_and_suck_locked(
        self,
        point_xyz_mm, target_xy, ori, comp, q_aligned, auto_dlt,
        label, start_z, floor_z, step_mm, speed, settle_s,
        stall_threshold_mm, suck_hold_s, max_drift, visual_level_cb,
        emit, steps, diag, t0,
    ) -> tuple[ArmActionResult, dict[str, Any]]:
        import arm_util as au

        mc = self._open()
        az = 202.0
        try:
            au.set_pump(mc, False)
            emit(f"[{label}测试] 目标 Q=({point_xyz_mm[0]:.1f},{point_xyz_mm[1]:.1f},{point_xyz_mm[2]:.1f}) -> 法兰目标=({target_xy[0]:.1f},{target_xy[1]:.1f})")

            # 1. 先在安全夹层(<=202mm)越过工作区两层禁飞区且避开吊装相机，再垂直降到测试起始高度 start_z
            az = self._safe_approach_z(
                mc, target_xy, ori,
                candidates=(202.0, 200.0, 195.0, 190.0, 180.0, 160.0),
            )
            if az is None:
                return ArmActionResult(False, 32, au.read_coords(mc), time.perf_counter() - t0, "approach", f"{label} 上方无可达高度"), diag

            moved_az_p = self._safe_high_transit(mc, target_xy, ori, az, holding_block=False, speed=15, log_cb=emit)
            if moved_az_p is None:
                return ArmActionResult(False, 32, au.read_coords(mc), time.perf_counter() - t0, "hover", f"{label} 上方 IK 无解"), diag
            ori[2] = float(moved_az_p[5])
            steps.append(f"hover_z({az:.0f})")

            z0_move = min(float(start_z), az - 10.0) if az > start_z + 10.0 else az
            if abs(az - z0_move) > 2.0:
                if self._safe_move_to(mc, [target_xy[0], target_xy[1], z0_move], ori, 15) is None:
                    return ArmActionResult(False, 32, au.read_coords(mc), time.perf_counter() - t0, "start_z", f"下降到起始高度 z={z0_move:.0f} IK 无解"), diag

            # 2. 真·积分 XY 闭环对齐（拉掉气管弹性回弹）+ 腕姿复核
            aligned, descend_cmd_xy = self._align_xy_integral(mc, target_xy, ori, speed=10, tol=0.5, rounds=5)
            if aligned is None:
                return ArmActionResult(False, -3, au.read_coords(mc), time.perf_counter() - t0, "align_xy", "XY 闭环对准失败"), diag
            ori[2] = float(aligned[5])
            drift = max(au.ang_diff(aligned[3 + i], ori[i]) for i in range(2))
            if drift > max_drift:
                if self._safe_move_to(mc, [descend_cmd_xy[0], descend_cmd_xy[1], aligned[2]], ori, 14, tol_deg=3.0) is not None:
                    aligned2, descend_cmd_xy = self._align_xy_integral(mc, target_xy, ori, speed=10, tol=0.6, rounds=3)
                    aligned = aligned2 or au.read_coords(mc)
                    if aligned is not None:
                        ori[2] = float(aligned[5])
                        drift = max(au.ang_diff(aligned[3 + i], ori[i]) for i in range(2))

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

            # 2.5 可选视觉闭环自动调平
            probe_ori = list(ori)
            if callable(visual_level_cb):
                try:
                    lvl = visual_level_cb(mc, [aligned[0], aligned[1], aligned[2]], probe_ori, emit)
                except Exception as exc:
                    emit(f"[视觉调平异常] {exc}（安全保留原姿态继续）")
                    lvl = None
                if isinstance(lvl, dict) and lvl.get("ok") and lvl.get("leveled_ori"):
                    probe_ori = [float(v) for v in lvl["leveled_ori"]]
                    diag["visual_level"] = {k: v for k, v in lvl.items() if k != "vis_path"}
                    steps.append(f"visual_level({lvl.get('message', 'ok')})")
                    comp_shift = [0.0, 0.0]
                    if auto_dlt is not None:
                        ntx, nty = auto_dlt.predict_flange_xy(q_aligned, current_ori=probe_ori)
                        comp_shift[0] += float(ntx) - target_xy[0]
                        comp_shift[1] += float(nty) - target_xy[1]
                        emit(f"[DLT吸嘴尖端杠杆重算] L={auto_dlt.nozzle_length_mm:.0f}mm -> Δxy=({comp_shift[0]:+.1f}, {comp_shift[1]:+.1f}) mm")
                    elif comp is not None and comp.tip_space:
                        ntx, nty = comp.predict_flange_xy(q_aligned, current_ori=probe_ori, current_rz=probe_ori[2])
                        comp_shift[0] += float(ntx) - target_xy[0]
                        comp_shift[1] += float(nty) - target_xy[1]
                        emit(f"[3D吸嘴尖端杠杆重算] L={comp.nozzle_length_mm:.0f}mm -> Δxy=({comp_shift[0]:+.1f}, {comp_shift[1]:+.1f}) mm")
                    elif comp is not None:
                        fn = lvl.get("final_normal")
                        in_n = lvl.get("init_normal")
                        if fn is not None:
                            ref_n = comp.ref_normal if comp.mode != "tool_xy_fallback" else (in_n if in_n is not None else comp.ref_normal)
                            d_tilt = comp.tilt_lever_shift_xy(fn, ref_n)
                            comp_shift[0] += float(d_tilt[0])
                            comp_shift[1] += float(d_tilt[1])
                            emit(f"[3D倾角杠杆补偿] Δxy=({d_tilt[0]:+.1f}, {d_tilt[1]:+.1f}) mm")
                    f_led = lvl.get("final_led_xyz")
                    if auto_dlt is None and comp is not None and f_led is not None:
                        vtrim = comp.compute_visual_xy_trim(point_xyz_mm, f_led, max_trim_mm=12.0)
                        if vtrim is not None:
                            comp_shift[0] += float(vtrim[0])
                            comp_shift[1] += float(vtrim[1])
                            emit(f"[LED闭环XY微调] Δxy=({vtrim[0]:+.1f}, {vtrim[1]:+.1f}) mm")
                    if abs(comp_shift[0]) > 0.3 or abs(comp_shift[1]) > 0.3:
                        mag = (comp_shift[0] ** 2 + comp_shift[1] ** 2) ** 0.5
                        if mag > 14.0:
                            comp_shift[0] *= 14.0 / mag
                            comp_shift[1] *= 14.0 / mag
                        target_xy = [target_xy[0] + comp_shift[0], target_xy[1] + comp_shift[1]]
                    re_aligned, descend_cmd_xy = self._align_xy_integral(mc, target_xy, probe_ori, speed=10, tol=0.5, rounds=4)
                    if re_aligned is not None:
                        aligned = re_aligned

            # 3. 关泵相对基线轻触下压（保持带积分预紧的 descend_cmd_xy，防止下压途中被气管拉偏！）
            emit(f"[{label}测试] 开始【关泵轻触】慢速下压：z={aligned[2]:.1f} -> 下限 {floor_z:.1f}mm（相对基线阈值 +2.0mm）...")
            contact_pose, contact_status, z_trace, base_lag = self._descend_soft_touch(
                mc,
                (descend_cmd_xy[0], descend_cmd_xy[1]),
                probe_ori,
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

            # 4. 只有确认真实物理轻触（contact_*，严禁 blocked_* / no_ik_or_limit 误开泵）后才开泵吸住验证
            touched = contact_status.startswith("contact_")
            if touched and contact_pose is not None:
                try:
                    mc.clear_error_information()
                except Exception:
                    pass
                if len(contact_pose) >= 6:
                    probe_ori[2] = float(contact_pose[5])
                cur_hold_ang = au.read_angles(mc)
                if cur_hold_ang is not None:
                    mc.send_angles([float(v) for v in cur_hold_ang], 10, _async=True)
                    time.sleep(0.25)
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
                    f"[{label}测试] 未触发真实贴合（status={contact_status}，"
                    f"实际z={contact_pose[2] if contact_pose else 'None'}），未开泵，准备安全抬起。"
                )

            # 5. 先原地纯垂直抬起再回到 binD 停放位
            try:
                mc.clear_error_information()
            except Exception:
                pass
            self._pure_vertical_lift(mc, target_z=min(az, 202.0), min_safe_z=195.0, speed=14, log_cb=emit)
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

        # 先发线程级急停信号，让正在下压/移动的线程在 0.3s 内自动停手并关闭串口，彻底杜绝 multiple access on port！
        self._cancel_event.set()
        acquired = self._serial_lock.acquire(timeout=4.0)
        mc = None
        try:
            self._cancel_event.clear()
            mc = self._open()
            try:
                au.set_pump(mc, False)
            except Exception:
                pass
            self._park_above_bin_d(mc)
            return ArmActionResult(
                True, 0, au.read_coords(mc), time.perf_counter() - t0,
                "emergency_recover", "已安全中止动作、关泵泄压并回到停放位",
            )
        except Exception as exc:
            return ArmActionResult(False, -99, None, time.perf_counter() - t0, "emergency_recover", _format_serial_hint(exc))
        finally:
            if mc is not None:
                try:
                    mc.close()
                except Exception:
                    pass
            if acquired:
                self._serial_lock.release()
