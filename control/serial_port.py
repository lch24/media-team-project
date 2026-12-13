# -*- coding: utf-8 -*-
"""自动找机械臂串口（CP210x / CH9102），排除蓝牙串口。"""

import serial.tools.list_ports


def find_arm_port():
    """返回机械臂的串口名，找不到返回 None。"""
    for p in serial.tools.list_ports.comports():
        text = f"{p.description} {p.hwid}".lower()
        if any(k in text for k in ("cp210", "ch910", "10c4:ea60", "1a86")):
            return p.device
    return None
