# -*- coding: utf-8 -*-
"""机械臂键盘控制：运行后弹出小窗口，按住按键控制关节。

W / S   肩部前后
A / D   底座左右
Up/Down 肘部升降
Left/Right 腕部俯仰
Q / E   J4 腕转
Z / C   J6 末端旋转
按钮    开/关吸泵（Basic G5/G2，低电平有效）
关闭窗口退出（退出时自动关泵）

说明：当前机械臂的 send_coords 在多个姿态下报 error 33（线性无相邻解），
实际走不准，所以这里用关节增量 send_angles，运动可靠。
"""

import time
import tkinter as tk

from pymycobot.mycobot280 import MyCobot280

from serial_port import find_arm_port

PORT = find_arm_port() or "COM6"
BAUD = 115200
SPEED = 20
STEP = 1.5          # 每 0.1 秒转动的角度
RATE_MS = 100

# 吸泵：Basic G5（泵）/ G2（阀），低电平有效；如果接在末端 Atom，
# 改成 set_digital_output 并使用 33/23。
PUMP_PIN = 5
VALVE_PIN = 2
PUMP_ACTIVE = 0

mc = MyCobot280(PORT, BAUD, timeout=0.4)
time.sleep(0.5)

angles = mc.get_angles()
if not isinstance(angles, list) or len(angles) != 6:
    raise SystemExit(
        f"机械臂连接失败（{PORT}）：串口可能已打开，但角度读不到。"
        "检查上电、屏幕 Transponder→USB UART、末端 Atom 是否连好。"
    )

target = [float(v) for v in angles]
pressed = set()

pump_on = False


def apply_pump(on):
    global pump_on
    pump_value = PUMP_ACTIVE if on else 1 - PUMP_ACTIVE
    valve_closed = 1 - PUMP_ACTIVE   # 阀不通电 = 关阀（吸的时候用）
    valve_open = PUMP_ACTIVE         # 阀通电 = 打开/泄压
    if on:
        # 吸的时候关阀，避免泄压阀漏气
        mc.set_basic_output(VALVE_PIN, valve_closed)
        time.sleep(0.2)
        mc.set_basic_output(PUMP_PIN, pump_value)
    else:
        mc.set_basic_output(PUMP_PIN, pump_value)
        time.sleep(0.2)
        # 短暂打开泄压阀放掉真空，再关阀
        mc.set_basic_output(VALVE_PIN, valve_open)
        time.sleep(0.5)
        mc.set_basic_output(VALVE_PIN, valve_closed)
    pump_on = on
    pump_btn.config(
        text="泵：开（点击关）" if on else "泵：关（点击开）",
        bg="#ff8888" if on else "#dddddd",
    )


def toggle_pump():
    apply_pump(not pump_on)


root = tk.Tk()
root.title("机械臂键盘控制")
root.geometry("470x175")
root.attributes("-topmost", True)
tk.Label(
    root,
    text="W/S 肩部    A/D 底座    ↑/↓ 肘部    ←/→ 腕俯仰\n"
         "Q/E J4腕转    Z/C J6末端转    点击窗口后按住按键",
    font=("Microsoft YaHei", 11),
    justify="center",
).pack(expand=True)

pump_btn = tk.Button(
    root,
    text="泵：关（点击开）",
    command=toggle_pump,
    font=("Microsoft YaHei", 12),
    width=18,
    bg="#dddddd",
    activebackground="#ffaaaa",
)
pump_btn.pack(pady=8)


def on_close():
    try:
        apply_pump(False)
    except Exception:
        pass
    root.destroy()


root.protocol("WM_DELETE_WINDOW", on_close)
root.focus_force()

KEYMAP = {
    "w": (1, +1),
    "s": (1, -1),
    "a": (0, +1),
    "d": (0, -1),
    "up": (2, +1),
    "down": (2, -1),
    "left": (4, -1),
    "right": (4, +1),
    "q": (3, -1),
    "e": (3, +1),
    "z": (5, -1),
    "c": (5, +1),
}


def on_press(event):
    key = event.keysym.lower()
    if key == "escape":
        on_close()
        return
    if key in KEYMAP:
        pressed.add(key)


def on_release(event):
    pressed.discard(event.keysym.lower())


def on_focus_out(*_):
    pressed.clear()


root.bind("<KeyPress>", on_press)
root.bind("<KeyRelease>", on_release)
root.bind("<FocusOut>", on_focus_out)


def tick():
    if pressed:
        new = list(target)
        for key in pressed:
            idx, sign = KEYMAP[key]
            new[idx] = max(-168.0, min(168.0, new[idx] + sign * STEP))
        if any(abs(new[i] - target[i]) > 1e-6 for i in range(6)):
            target[:] = new
            try:
                mc.send_angles(target, SPEED, _async=True)
            except Exception:
                pass
    root.after(RATE_MS, tick)


root.after(0, tick)
root.mainloop()

try:
    mc.close()
except Exception:
    pass
