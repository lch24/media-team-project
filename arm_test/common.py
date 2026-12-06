# -*- coding: utf-8 -*-
"""myCobot 280 M5 基础测试的公共函数。

适配 pymycobot 4.x 的 MyCobot280；若环境中只有旧版 pymycobot，
则自动回退到 MyCobot。所有脚本共用这里的连接、读取、等待逻辑。
"""

import time

try:
    from pymycobot.mycobot280 import MyCobot280 as _Robot
    ROBOT_CLASS_NAME = "MyCobot280"
except ImportError:  # 兼容旧版 pymycobot
    from pymycobot.mycobot import MyCobot as _Robot
    ROBOT_CLASS_NAME = "MyCobot"

DEFAULT_BAUD = 115200
BAUD_CANDIDATES = (115200, 1000000)
DEG_TOL = 1.5      # 判定到位时的角度容差（度）
COORD_TOL = 3.0    # 判定到位时的坐标容差（毫米）


# ---------------------------------------------------------------- 环境/串口
def describe_ports():
    """返回系统枚举到的串口列表（不打开串口）。"""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []

    ports = []
    for p in list_ports.comports():
        ports.append({
            "device": p.device,
            "description": p.description or "",
            "hwid": p.hwid or "",
            "vid": p.vid,
            "pid": p.pid,
        })
    return ports


def is_bluetooth(port):
    text = (port.get("description", "") + " " + port.get("hwid", "")).lower()
    return ("bthenum" in text) or ("bluetooth" in text) or ("蓝牙" in port.get("description", ""))


def likely_arm_ports():
    """按驱动描述挑出最像机械臂的串口，例如 CP210x / CH9102 / CH340。"""
    keywords = ("cp210", "ch910", "cp34", "ch340", "usb-serial", "usb serial", "uart", "m5stack")
    result = []
    for p in describe_ports():
        if is_bluetooth(p):
            continue
        text = (p["description"] + " " + p["hwid"]).lower()
        if any(k in text for k in keywords):
            result.append(p["device"])
    return result


def open_arm(port, baud, timeout=0.2):
    return _Robot(port, baud, timeout=timeout)


def safe_close(mc):
    try:
        mc.close()
    except Exception:
        pass


# ---------------------------------------------------------------- 数据检查
def valid_angles(value):
    return (isinstance(value, (list, tuple)) and len(value) == 6
            and all(isinstance(v, (int, float)) for v in value))


def valid_coords(value):
    return valid_angles(value)


def safe_call(func, *args, **kwargs):
    """调用并吞掉异常，失败返回 None。用于状态读取。"""
    try:
        return func(*args, **kwargs)
    except Exception:
        return None


def format_vec(vec, unit=""):
    if not isinstance(vec, (list, tuple)):
        return repr(vec)
    try:
        text = "[" + ", ".join(f"{float(v):.2f}" for v in vec) + "]"
    except (TypeError, ValueError):
        return repr(vec)
    return text + unit


def describe_error(code):
    if isinstance(code, (list, tuple)) and len(code) == 1:
        code = code[0]
    if code == 0:
        return "(无错误)"
    if isinstance(code, int):
        if 1 <= code <= 6:
            return f"(J{code} 超出限位)"
        if 16 <= code <= 19:
            return "(碰撞保护)"
        if code == 32:
            return "(逆运动学无解)"
        if code in (33, 34):
            return "(线性运动无相邻解)"
    return ""


# ---------------------------------------------------------------- 连接
def probe_arm(bauds=None, verbose=True):
    """自动探测机械臂。优先试 CP210x/CH9102 等端口，再试其余非蓝牙端口。

    返回 (mc, port, baud)；全部失败返回 (None, None, None)。
    """
    bauds = tuple(bauds) if bauds else BAUD_CANDIDATES

    candidates = list(likely_arm_ports())
    for p in describe_ports():
        dev = p["device"]
        if not is_bluetooth(p) and dev not in candidates:
            candidates.append(dev)

    if not candidates:
        if verbose:
            print("[X] 没有找到可用的非蓝牙串口。")
            print("    请检查: 机械臂上电 -> 屏幕进入 USB UART 模式 -> Type-C 连接底部 Basic 口")
            print("    并安装 CP210x 或 CH9102 驱动。")
        return None, None, None

    if verbose:
        print(f"[..] 自动探测串口: {', '.join(candidates)}")

    for port in candidates:
        for baud in bauds:
            if verbose:
                print(f"[..] 尝试 {port} @ {baud} ...", flush=True)
            mc = None
            success = False
            try:
                mc = open_arm(port, baud)
                time.sleep(0.2)
                angles = mc.get_angles()
                if valid_angles(angles):
                    if verbose:
                        print(f"[OK] 连接成功: {port} @ {baud}", flush=True)
                    success = True
                    return mc, port, baud
                if verbose:
                    print(f"[--] {port} @ {baud}: 无有效角度回复 (返回 {angles!r})", flush=True)
            except Exception as e:
                if verbose:
                    print(f"[--] {port} @ {baud}: {type(e).__name__}: {e}", flush=True)
            finally:
                if mc is not None and not success:
                    safe_close(mc)

    if verbose:
        print("[X] 自动探测失败，请确认:")
        print("    1. 机械臂已上电，屏幕显示进入 USB UART 模式")
        print("    2. Type-C 线接的是底部 Basic 口（不是末端 Atom 口）")
        print("    3. 驱动已安装（CP210x 或 CH9102）")
        print("    4. 没有其它程序占用串口（如 MyStudio）")
        print("    5. 可运行 python 01_list_ports.py，然后手动指定 --port COMx")
    return None, None, None


def connect(port=None, baud=None, verbose=True):
    """按指定端口或自动探测连接，成功返回 mc，失败返回 None。"""
    if port:
        baud = baud or DEFAULT_BAUD
        if verbose:
            print(f"[..] 连接 {port} @ {baud} ...", flush=True)
        mc = None
        try:
            mc = open_arm(port, baud)
            time.sleep(0.2)
            angles = mc.get_angles()
            if valid_angles(angles):
                if verbose:
                    print(f"[OK] 连接成功: {port} @ {baud}")
                return mc
            if verbose:
                print(f"[X] {port} 可以打开，但读不到有效角度 (返回 {angles!r})")
                print("    可能是 Atom 端口或波特率不对。")
            safe_close(mc)
            return None
        except Exception as e:
            if verbose:
                print(f"[X] 打开 {port} 失败: {type(e).__name__}: {e}")
            if mc is not None:
                safe_close(mc)
            return None

    mc, _, _ = probe_arm(bauds=[baud] if baud else None, verbose=verbose)
    return mc


def add_connection_args(parser):
    parser.add_argument("--port", help="串口名，如 COM5；不填则自动探测")
    parser.add_argument("--baud", type=int, help="波特率；M5 通常为 115200，不填则自动尝试")


# ---------------------------------------------------------------- 状态/上电
def print_state(mc):
    power = safe_call(mc.is_power_on)
    angles = safe_call(mc.get_angles)
    coords = safe_call(mc.get_coords)
    version = safe_call(mc.get_system_version)
    error = safe_call(mc.get_error_information)

    print(f"  上电状态 is_power_on = {power!r}   (1=上电, 0=未上电)")
    print(f"  角度 J1-J6          = {format_vec(angles, ' deg')}")
    print(f"  坐标 x,y,z,rx,ry,rz = {format_vec(coords)}")
    print(f"  系统版本            = {version!r}")
    print(f"  错误码              = {error!r} {describe_error(error)}")
    return {"power": power, "angles": angles, "coords": coords,
            "version": version, "error": error}


def ensure_power_on(mc, wait=2.0, verbose=True):
    status = safe_call(mc.is_power_on)
    if status == 1:
        return True
    if verbose:
        print(f"[..] is_power_on={status!r}，发送 power_on() 并等待 {wait}s ...")
    try:
        mc.power_on()
    except Exception as e:
        if verbose:
            print(f"[X] power_on() 失败: {e}")
        return False
    time.sleep(wait)
    status = safe_call(mc.is_power_on)
    if status == 1:
        if verbose:
            print("[OK] 机械臂已上电")
        return True
    if verbose:
        print(f"[X] 上电后 is_power_on 仍为 {status!r}，请检查电源和急停开关。")
    return False


# ---------------------------------------------------------------- 等待运动
def wait_angles(mc, target, tol=DEG_TOL, timeout=12.0, poll=0.2, settle=2):
    """轮询角度，连续 settle 次进入容差才认为到位；返回 (ok, 最新角度)。"""
    deadline = time.time() + timeout
    latest = None
    stable = 0
    while time.time() < deadline:
        latest = safe_call(mc.get_angles)
        if valid_angles(latest):
            diff = max(abs(float(a) - float(b)) for a, b in zip(latest, target))
            if diff <= tol:
                stable += 1
                if stable >= settle:
                    return True, latest
            else:
                stable = 0
        else:
            stable = 0
        time.sleep(poll)
    return False, latest


def wait_coords(mc, target, tol=COORD_TOL, timeout=15.0, poll=0.2, settle=2):
    """轮询坐标，连续 settle 次 xyz 进入容差才认为到位；返回 (ok, 最新坐标)。"""
    deadline = time.time() + timeout
    latest = None
    stable = 0
    while time.time() < deadline:
        latest = safe_call(mc.get_coords)
        if valid_coords(latest):
            diff = max(abs(float(latest[i]) - float(target[i])) for i in range(3))
            if diff <= tol:
                stable += 1
                if stable >= settle:
                    return True, latest
            else:
                stable = 0
        else:
            stable = 0
        time.sleep(poll)
    return False, latest


def safe_restore_angles(mc, angles, speed=25, timeout=15.0):
    """停止并回到给定角度，带判断和提示。"""
    if not valid_angles(angles):
        return False
    print("[..] 正在恢复到初始角度 ...", flush=True)
    try:
        mc.stop()
    except Exception:
        pass
    try:
        mc.send_angles(list(angles), speed)
    except Exception as e:
        print(f"[X] 恢复角度指令失败: {e}")
        return False
    ok, latest = wait_angles(mc, angles, tol=1.5, timeout=timeout)
    print(f"    恢复结果: {'成功' if ok else '超时'}  当前角度: {format_vec(latest, ' deg')}")
    return ok


def safe_restore_coords(mc, coords, speed=20, timeout=15.0):
    """停止并回到给定坐标，带判断和提示。"""
    if not valid_coords(coords):
        return False
    print("[..] 正在恢复到初始坐标 ...", flush=True)
    try:
        mc.stop()
    except Exception:
        pass
    try:
        mc.send_coords(list(coords), speed, 1)
    except Exception as e:
        print(f"[X] 恢复坐标指令失败: {e}")
        return False
    ok, latest = wait_coords(mc, coords, tol=COORD_TOL, timeout=timeout)
    print(f"    恢复结果: {'成功' if ok else '超时'}  当前坐标: {format_vec(latest)}")
    return ok


# ---------------------------------------------------------------- 交互
def confirm(prompt, assume_yes=False):
    """回车或 y 表示继续；--yes 参数直接跳过。"""
    if assume_yes:
        return True
    try:
        answer = input(prompt)
    except EOFError:
        return False
    return answer.strip().lower() in ("", "y", "yes")
