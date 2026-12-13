# -*- coding: utf-8 -*-
"""机械臂安全执行封装（支持真机执行与离线仿真 Mock 模式）。

设计目标：
  1. 统一返回根 README 约定的结构：success / error_code / final_pose / elapsed_s / stage / message；
  2. 补全 control/click_hover.py 缺失的后半段动作：
       安全位避让 -> 悬停目标上方 -> 快下 + 步进慢下（带反馈保护） -> 关阀开泵
       -> 垂直抬起 -> 移动到放置区 -> 下降放置 -> 关泵并短暂开阀泄压 -> 回安全位；
  3. 异常回退策略：任意一步失败或 Ctrl+C 中断时，立即关泵泄压并尝试安全回撤。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence


@dataclass
class ArmActionResult:
    success: bool
    error_code: int
    final_pose: Optional[list[float]]
    elapsed_s: float
    stage: str
    message: str = ""
    trajectory: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "error_code": self.error_code,
            "final_pose": self.final_pose,
            "elapsed_s": round(self.elapsed_s, 3),
            "stage": self.stage,
            "message": self.message,
            "trajectory": list(self.trajectory),
        }


class MockArmController:
    """无真机时的仿真机械臂，用于本地联调、演示界面测试与自动化压测。"""

    def __init__(self, arm_cfg: dict[str, Any], orientation: Optional[Sequence[float]] = None):
        self.cfg = dict(arm_cfg)
        self.orientation = [float(v) for v in (orientation or [177.0, 0.0, -94.0])]
        away = self.cfg.get("away_pose", [213.6, -63.1, 151.4])
        self.current_pose = [float(away[0]), float(away[1]), float(away[2])] + self.orientation
        self.pump_on = False

    def move_to_away(self) -> ArmActionResult:
        t0 = time.perf_counter()
        away = self.cfg.get("away_pose", [213.6, -63.1, 151.4])
        self.current_pose = [float(away[0]), float(away[1]), float(away[2])] + self.orientation
        return ArmActionResult(
            success=True,
            error_code=0,
            final_pose=list(self.current_pose),
            elapsed_s=time.perf_counter() - t0,
            stage="away",
            message="[MOCK] 已到达安全避让位",
            trajectory=[f"move_away({[round(v, 1) for v in away]})"],
        )

    def pick_and_place(
        self,
        point_xyz_mm: Sequence[float],
        place_pose: Optional[Sequence[float]] = None,
        *,
        hover_only: bool = False,
    ) -> ArmActionResult:
        t0 = time.perf_counter()
        x, y, z = float(point_xyz_mm[0]), float(point_xyz_mm[1]), float(point_xyz_mm[2])
        hover_z = float(self.cfg.get("hover_z", 180.0))
        lift_z = float(self.cfg.get("lift_z", 185.0))
        tool_offset = float(self.cfg.get("tool_offset", 50.0))
        z_min = float(self.cfg.get("z_min", 60.0))
        contact_z = max(z_min, z + tool_offset)
        place = list(place_pose or self.cfg.get("place_pose", [150.0, 120.0, 140.0]))
        place_hover_z = float(self.cfg.get("place_hover_z", 185.0))
        away = list(self.cfg.get("away_pose", [213.6, -63.1, 151.4]))

        steps = [f"hover({x:.1f}, {y:.1f}, {hover_z:.1f})"]
        self.current_pose = [x, y, hover_z] + self.orientation
        if hover_only:
            return ArmActionResult(
                success=True,
                error_code=0,
                final_pose=list(self.current_pose),
                elapsed_s=time.perf_counter() - t0,
                stage="hover",
                message="[MOCK] 仅悬停完成",
                trajectory=steps,
            )

        steps.extend([
            f"descend_feedback(z->{contact_z:.1f})",
            "pump_on(valve_closed)",
            f"lift({x:.1f}, {y:.1f}, {lift_z:.1f})",
            f"move_place_hover({place[0]:.1f}, {place[1]:.1f}, {place_hover_z:.1f})",
            f"move_place({place[0]:.1f}, {place[1]:.1f}, {place[2]:.1f})",
            "pump_off_and_release_valve",
            f"return_away({away[0]:.1f}, {away[1]:.1f}, {away[2]:.1f})",
        ])
        self.pump_on = False
        self.current_pose = [float(away[0]), float(away[1]), float(away[2])] + self.orientation
        return ArmActionResult(
            success=True,
            error_code=0,
            final_pose=list(self.current_pose),
            elapsed_s=time.perf_counter() - t0,
            stage="done",
            message="[MOCK] 模拟完整抓取-放置-回位流程成功",
            trajectory=steps,
        )

    def emergency_recover(self) -> ArmActionResult:
        self.pump_on = False
        return self.move_to_away()


def _ang_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


class RealArmController:
    """myCobot 280 M5 真机控制器封装，复用 control/ 实机验证过的 IK 与反馈下压逻辑。"""

    def __init__(self, arm_cfg: dict[str, Any], orientation: Sequence[float]):
        self.cfg = dict(arm_cfg)
        self.orientation = [float(v) for v in orientation]

    def _open(self):
        from pymycobot.mycobot280 import MyCobot280

        mc = MyCobot280(self.cfg.get("port", "COM5"), int(self.cfg.get("baud", 115200)), timeout=0.4)
        time.sleep(0.5)
        return mc

    @staticmethod
    def _read_coords(mc) -> Optional[list[float]]:
        c = mc.get_coords()
        if isinstance(c, (list, tuple)) and len(c) == 6 and c[0] != -1:
            return [float(v) for v in c]
        return None

    @staticmethod
    def _read_angles(mc) -> Optional[list[float]]:
        a = mc.get_angles()
        if isinstance(a, (list, tuple)) and len(a) == 6 and a[0] != -1:
            return [float(v) for v in a]
        return None

    def _wait_angles(self, mc, target: Sequence[float], tol: float = 3.0, timeout: float = 20.0):
        t0 = time.time()
        last = None
        while time.time() - t0 < timeout:
            a = self._read_angles(mc)
            if a is not None:
                last = a
                if max(abs(a[i] - target[i]) for i in range(6)) <= tol:
                    return True, a
            time.sleep(0.25)
        return False, last

    def _move_pose_ik(self, mc, xyz: Sequence[float], speed: Optional[int] = None, timeout: float = 20.0):
        angles = self._read_angles(mc)
        if angles is None:
            return False, -1, "无法读取机械臂当前关节角"
        target = [float(xyz[0]), float(xyz[1]), float(xyz[2])] + self.orientation
        ik = mc.solve_inv_kinematics(target, angles)
        if not isinstance(ik, (list, tuple)) or len(ik) != 6 or any(float(v) == -1 for v in ik):
            return False, 32, f"IK 无解: target={[round(v, 1) for v in target]}"
        ik_f = [float(v) for v in ik]
        mc.send_angles(ik_f, int(speed or self.cfg.get("speed", 15)), _async=True)
        ok, _ = self._wait_angles(mc, ik_f, timeout=timeout)
        err = mc.get_error_information()
        err_int = int(err) if isinstance(err, int) else 0
        if not ok:
            return False, err_int or -2, f"运动超时 (err={err_int})"
        if err_int not in (0,):
            return False, err_int, f"机械臂报错 code={err_int}"
        return True, 0, "ok"

    def _set_pump(self, mc, on: bool) -> None:
        pump_pin = int(self.cfg.get("pump_pin", 5))
        valve_pin = int(self.cfg.get("valve_pin", 2))
        active = int(self.cfg.get("pump_active", 0))
        idle = 1 - active
        if on:
            # 吸的时候关阀，避免漏气
            mc.set_basic_output(valve_pin, idle)
            time.sleep(0.2)
            mc.set_basic_output(pump_pin, active)
        else:
            mc.set_basic_output(pump_pin, idle)
            time.sleep(0.2)
            # 短暂开阀泄压，再关阀
            mc.set_basic_output(valve_pin, active)
            time.sleep(float(self.cfg.get("release_wait_s", 0.5)))
            mc.set_basic_output(valve_pin, idle)

    def _descend_with_feedback(self, mc, xy: Sequence[float], z_start: float, q_z: float) -> tuple[bool, int, str]:
        tool_offset = float(self.cfg.get("tool_offset", 50.0))
        fast_margin = float(self.cfg.get("fast_margin", 20.0))
        z_min = float(self.cfg.get("z_min", 60.0))
        contact_est = float(q_z) + tool_offset
        pre = max(z_min + 5.0, min(contact_est + fast_margin, z_start - 10.0))

        # 1) 快下到预接触高度
        angles = self._read_angles(mc)
        if angles is not None:
            ik = mc.solve_inv_kinematics([float(xy[0]), float(xy[1]), pre] + self.orientation, angles)
            if isinstance(ik, (list, tuple)) and len(ik) == 6 and all(float(v) != -1 for v in ik):
                mc.send_angles([float(v) for v in ik], int(self.cfg.get("fast_speed", 30)), _async=True)
                time.sleep(float(self.cfg.get("fast_settle", 1.2)))
                actual = self._read_coords(mc)
                if actual is not None:
                    z_start = actual[2]

        # 2) 1mm 步进慢下，依赖反馈停住
        step = float(self.cfg.get("press_step", 1.0))
        max_press = float(self.cfg.get("press_max", 100.0))
        ori_tol = float(self.cfg.get("press_ori_tol", 6.0))
        stall_mm = float(self.cfg.get("press_stall_mm", 2.0))
        stall_limit = int(self.cfg.get("stall_steps", 2))
        press_speed = int(self.cfg.get("press_speed", 6))
        press_settle = float(self.cfg.get("press_settle", 0.4))

        z = float(z_start)
        stall = 0
        stop_reason = "max_press_reached"
        steps = max(1, int(round(max_press / step)))
        for _ in range(steps):
            z -= step
            if z < z_min:
                stop_reason = f"reached_z_min({z_min})"
                break
            angles = self._read_angles(mc)
            if angles is None:
                return False, -1, "下压中无法读取关节角"
            ik = mc.solve_inv_kinematics([float(xy[0]), float(xy[1]), z] + self.orientation, angles)
            if not isinstance(ik, (list, tuple)) or len(ik) != 6 or any(float(v) == -1 for v in ik):
                stop_reason = "ik_stop"
                break
            mc.send_angles([float(v) for v in ik], press_speed, _async=True)
            time.sleep(press_settle)
            actual = self._read_coords(mc)
            err = mc.get_error_information()
            if actual is None:
                return False, -1, "下压中无法读取位姿"
            drift = max(_ang_diff(actual[3 + j], self.orientation[j]) for j in range(3))
            if err in (1, 2, 3, 4, 5, 6, 16, 17, 18, 19, 32, 33):
                stop_reason = f"arm_feedback_err_{err}"
                break
            if drift > ori_tol:
                stop_reason = f"ori_drift_{drift:.1f}deg"
                break
            if actual[2] > z + stall_mm:
                stall += 1
                if stall >= stall_limit:
                    stop_reason = "contact_stall"
                    break
            else:
                stall = 0

        # 锁定当前实际位姿，取消残余下压目标
        cur = self._read_coords(mc)
        ang = self._read_angles(mc)
        if cur is not None and ang is not None:
            ik = mc.solve_inv_kinematics(cur[:3] + self.orientation, ang)
            if isinstance(ik, (list, tuple)) and len(ik) == 6 and all(float(v) != -1 for v in ik):
                mc.send_angles([float(v) for v in ik], 10, _async=True)
        return True, 0, stop_reason

    def move_to_away(self) -> ArmActionResult:
        t0 = time.perf_counter()
        away = self.cfg.get("away_pose", [213.6, -63.1, 151.4])
        mc = self._open()
        try:
            cur = self._read_coords(mc)
            if cur is None:
                return ArmActionResult(False, -1, None, time.perf_counter() - t0, "away", "无法读取机械臂状态")
            target = [float(away[0]), float(away[1]), float(away[2])] + cur[3:6]
            mc.send_coords(target, int(self.cfg.get("speed", 15)), 0)
            time.sleep(2.5)
            final = self._read_coords(mc)
            return ArmActionResult(True, 0, final, time.perf_counter() - t0, "away", "已移动到安全位")
        except Exception as exc:
            return ArmActionResult(False, -99, None, time.perf_counter() - t0, "away", str(exc))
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
        hover_only: bool = False,
    ) -> ArmActionResult:
        t0 = time.perf_counter()
        x, y, z = float(point_xyz_mm[0]), float(point_xyz_mm[1]), float(point_xyz_mm[2])
        hover_z = float(self.cfg.get("hover_z", 180.0))
        lift_z = float(self.cfg.get("lift_z", 185.0))
        place = list(place_pose or self.cfg.get("place_pose", [150.0, 120.0, 140.0]))
        place_hover_z = float(self.cfg.get("place_hover_z", 185.0))
        away = list(self.cfg.get("away_pose", [213.6, -63.1, 151.4]))
        steps: list[str] = []

        mc = self._open()
        pump_active_now = False
        try:
            # 1. 悬停目标上方
            ok, err, msg = self._move_pose_ik(mc, [x, y, hover_z])
            steps.append(f"hover({x:.1f},{y:.1f},{hover_z:.1f}):{ok}")
            if not ok:
                return ArmActionResult(False, err, self._read_coords(mc), time.perf_counter() - t0, "hover", msg, steps)
            if hover_only:
                return ArmActionResult(True, 0, self._read_coords(mc), time.perf_counter() - t0, "hover", "仅悬停完成", steps)

            # 2. 快下 + 慢下反馈停
            cur = self._read_coords(mc)
            z0 = cur[2] if cur is not None else hover_z
            ok, err, stop_reason = self._descend_with_feedback(mc, [x, y], z0, z)
            steps.append(f"descend:{stop_reason}")
            if not ok:
                return ArmActionResult(False, err, self._read_coords(mc), time.perf_counter() - t0, "descend", stop_reason, steps)

            # 3. 关阀开泵吸住
            self._set_pump(mc, True)
            pump_active_now = True
            time.sleep(0.5)
            steps.append("pump_on")

            # 4. 垂直抬起
            ok, err, msg = self._move_pose_ik(mc, [x, y, lift_z])
            steps.append(f"lift({lift_z:.1f}):{ok}")
            if not ok:
                raise RuntimeError(f"抬起失败({err}): {msg}")

            # 5. 移动到放置区上方再下降
            ok, err, msg = self._move_pose_ik(mc, [place[0], place[1], place_hover_z])
            steps.append(f"place_hover:{ok}")
            if not ok:
                raise RuntimeError(f"移动至放置区上方失败({err}): {msg}")

            ok, err, msg = self._move_pose_ik(mc, place)
            steps.append(f"place:{ok}")
            if not ok:
                raise RuntimeError(f"下降至放置区失败({err}): {msg}")

            # 6. 关泵并短暂开阀泄压释放
            self._set_pump(mc, False)
            pump_active_now = False
            steps.append("pump_off_release")

            # 7. 抬升并回安全避让位
            self._move_pose_ik(mc, [place[0], place[1], place_hover_z])
            self._move_pose_ik(mc, away)
            steps.append("return_away")
            return ArmActionResult(
                True, 0, self._read_coords(mc), time.perf_counter() - t0, "done", "抓取并放置完成", steps
            )
        except Exception as exc:
            # 异常安全回退：确保关泵泄压，避免持续空转或带物块碰撞
            if pump_active_now:
                try:
                    self._set_pump(mc, False)
                    steps.append("emergency_pump_off")
                except Exception:
                    pass
            try:
                cur = self._read_coords(mc)
                if cur is not None and cur[2] < hover_z:
                    self._move_pose_ik(mc, [cur[0], cur[1], hover_z])
                self._move_pose_ik(mc, away)
                steps.append("emergency_away")
            except Exception:
                pass
            return ArmActionResult(
                False, -99, self._read_coords(mc), time.perf_counter() - t0, "recover", str(exc), steps
            )
        finally:
            try:
                mc.close()
            except Exception:
                pass

    def emergency_recover(self) -> ArmActionResult:
        t0 = time.perf_counter()
        mc = self._open()
        try:
            try:
                self._set_pump(mc, False)
            except Exception:
                pass
            cur = self._read_coords(mc)
            hover_z = float(self.cfg.get("hover_z", 180.0))
            if cur is not None and cur[2] < hover_z:
                self._move_pose_ik(mc, [cur[0], cur[1], hover_z])
            away = self.cfg.get("away_pose", [213.6, -63.1, 151.4])
            ok, err, msg = self._move_pose_ik(mc, away)
            return ArmActionResult(ok, err, self._read_coords(mc), time.perf_counter() - t0, "emergency_recover", msg)
        finally:
            try:
                mc.close()
            except Exception:
                pass
