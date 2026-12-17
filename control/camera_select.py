# -*- coding: utf-8 -*-
"""自动选择两路外接 USB 相机（Windows 下跳过笔记本内置摄像头 / 虚拟摄像头）。

问题背景：OpenCV 的 CAP_DSHOW 按下标打开设备，下标顺序就是 DirectShow 视频输入设备的枚举顺序。
笔记本内置摄像头（如 Integrated Camera）常插在两个 USB 相机中间：
    0 = H264 USB Camera, 1 = Integrated Camera, 2 = H264 USB Camera
所以写死 0/1 会误把内置摄像头当成第二路。本模块直接通过 COM 枚举 DirectShow 设备并读取
FriendlyName，按名字区分“内置 / 虚拟 / 外接”，返回两路外接相机在 OpenCV DSHOW 中的下标。

对外接口：
    list_dshow_devices() -> list[dict]       # index/name/path/kind
    resolve_camera_indices(cam0, cam1, fallback=(0,1), log=print) -> (int, int)

显式传入的 cam0 / cam1（命令行 --cam0/--cam1 或配置里的非空下标）始终优先；未指定的那一路
自动从外接相机里选。非 Windows 或 COM 枚举失败时退回 fallback。
"""

from __future__ import annotations

import ctypes
import sys
import uuid
from typing import Callable, Optional, Sequence, Tuple

# DirectShow 视频输入设备类别相关 GUID
_CLSID_SYSTEM_DEVICE_ENUM = "62BE5D10-60EB-11D0-BD3B-00A0C911CE86"
_IID_ICREATE_DEV_ENUM = "29840822-5B84-11D0-BD3B-00A0C911CE86"
_CLSID_VIDEO_INPUT_DEVICE_CATEGORY = "860BB310-5D01-11D0-BD3B-00A0C911CE86"
_IID_IPROPERTY_BAG = "55272A00-42CB-11CE-8135-00AA004BB851"

_BUILTIN_KEYWORDS = (
    "integrated", "built-in", "builtin", "built in", "internal", "laptop",
    "facetime", "ir camera", "infrared", "内建", "内置", "笔记本", "红外",
    "easycamera", "pc camera",
)
_VIRTUAL_KEYWORDS = (
    "virtual", "obs", "snap camera", "droidcam", "manycam", "xsplit", "虚拟",
)
_USB_KEYWORDS = ("usb", "uvc", "h264", "webcam", "camera")


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, s: str) -> "_GUID":
        raw = uuid.UUID(s).bytes_le
        g = cls()
        ctypes.memmove(ctypes.byref(g), raw, 16)
        return g


def _proto(restype, *argtypes):
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)


def _vcall(obj, idx: int, restype, *argtypes):
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return _proto(restype, *argtypes)(vtbl[idx])


def _release(obj) -> None:
    if obj:
        try:
            _vcall(obj, 2, ctypes.c_ulong)(obj)
        except Exception:
            pass


def classify_device_name(name: str, path: str = "") -> str:
    """返回 'builtin' / 'virtual' / 'external'。"""
    low = (name or "").strip().lower()
    path_low = (path or "").strip().lower()
    if any(k in low for k in _BUILTIN_KEYWORDS):
        return "builtin"
    if any(k in low for k in _VIRTUAL_KEYWORDS) or path_low.startswith("@device:sw:"):
        return "virtual"
    return "external"


def list_dshow_devices() -> list[dict]:
    """按 OpenCV CAP_DSHOW 的下标顺序枚举视频输入设备（只支持 Windows，失败返回 []）。"""
    if sys.platform != "win32":
        return []

    ole32 = ctypes.windll.ole32
    oleaut32 = ctypes.windll.oleaut32
    try:
        ole32.CoInitializeEx(None, 2)  # COINIT_APARTMENTTHREADED
    except Exception:
        pass
    ole32.CoCreateInstance.argtypes = [
        ctypes.POINTER(_GUID), ctypes.c_void_p, ctypes.c_ulong,
        ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p),
    ]
    ole32.CoCreateInstance.restype = ctypes.c_long
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    oleaut32.SysFreeString.argtypes = [ctypes.c_void_p]

    devices: list[dict] = []
    p_enum_dev = ctypes.c_void_p()
    p_enum_mon = ctypes.c_void_p()
    try:
        clsid = _GUID.from_str(_CLSID_SYSTEM_DEVICE_ENUM)
        iid = _GUID.from_str(_IID_ICREATE_DEV_ENUM)
        hr = ole32.CoCreateInstance(ctypes.byref(clsid), None, 1, ctypes.byref(iid), ctypes.byref(p_enum_dev))
        if hr != 0 or not p_enum_dev.value:
            return []

        category = _GUID.from_str(_CLSID_VIDEO_INPUT_DEVICE_CATEGORY)
        hr = _vcall(p_enum_dev, 3, ctypes.c_long, ctypes.POINTER(_GUID),
                    ctypes.POINTER(ctypes.c_void_p), ctypes.c_ulong)(
            p_enum_dev, ctypes.byref(category), ctypes.byref(p_enum_mon), 0)
        # S_OK(0)=有设备；S_FALSE(1)=该类别下没有设备
        if hr != 0 or not p_enum_mon.value:
            return []

        nxt = _vcall(p_enum_mon, 3, ctypes.c_long, ctypes.c_ulong,
                     ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_ulong))
        get_display_name = None

        idx = 0
        while True:
            p_mon = ctypes.c_void_p()
            fetched = ctypes.c_ulong()
            hr = nxt(p_enum_mon, 1, ctypes.byref(p_mon), ctypes.byref(fetched))
            if hr != 0 or fetched.value != 1 or not p_mon.value:
                break
            try:
                if get_display_name is None:
                    get_display_name = _vcall(
                        p_mon, 20, ctypes.c_long, ctypes.c_void_p,
                        ctypes.c_ulong, ctypes.POINTER(ctypes.c_void_p))
                sp = ctypes.c_void_p()
                path = ""
                if get_display_name(p_mon, None, 0, ctypes.byref(sp)) == 0 and sp.value:
                    try:
                        path = ctypes.wstring_at(sp.value)
                    finally:
                        ole32.CoTaskMemFree(sp)

                friendly = ""
                bag = ctypes.c_void_p()
                iid_bag = _GUID.from_str(_IID_IPROPERTY_BAG)
                hr_b = _vcall(
                    p_mon, 9, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))(
                    p_mon, None, None, ctypes.byref(iid_bag), ctypes.byref(bag))
                if hr_b == 0 and bag.value:
                    try:
                        buf = (ctypes.c_byte * 32)()
                        ctypes.c_ushort.from_buffer(buf, 0).value = 8  # VT_BSTR
                        hr_r = _vcall(
                            bag, 3, ctypes.c_long, ctypes.c_wchar_p,
                            ctypes.c_void_p, ctypes.c_void_p)(
                            bag, "FriendlyName", ctypes.byref(buf), None)
                        if hr_r == 0:
                            bstr = ctypes.c_void_p.from_buffer(buf, 8).value
                            if bstr:
                                try:
                                    friendly = ctypes.wstring_at(bstr)
                                finally:
                                    oleaut32.SysFreeString(bstr)
                    finally:
                        _release(bag)

                if not friendly:
                    friendly = f"Camera {idx}"
                devices.append({
                    "index": idx,
                    "name": friendly,
                    "path": path,
                    "kind": classify_device_name(friendly, path),
                })
            finally:
                _release(p_mon)
            idx += 1
    except Exception:
        return []
    finally:
        _release(p_enum_mon)
        _release(p_enum_dev)
    return devices


def _pick_auto_external(devices: Sequence[dict]) -> list[int]:
    """按优先顺序返回外接相机下标：优先名字像 USB/UVC 的外接相机，其次其他外接相机。"""
    externals = [d for d in devices if d.get("kind") == "external"]
    usb_like = [
        d for d in externals
        if any(k in (d.get("name") or "").lower() for k in ("usb", "uvc"))
    ]
    ordered = usb_like + [d for d in externals if d not in usb_like]
    return [int(d["index"]) for d in ordered]


def _describe_devices(devices: Sequence[dict]) -> str:
    parts = []
    for d in devices:
        kind_cn = {"external": "外接", "builtin": "内置,跳过", "virtual": "虚拟,跳过"}.get(d["kind"], d["kind"])
        parts.append(f'{d["index"]}={d["name"]}[{kind_cn}]')
    return ", ".join(parts)


def resolve_camera_indices(
    cam0: Optional[int] = None,
    cam1: Optional[int] = None,
    fallback: Tuple[int, int] = (0, 1),
    log: Optional[Callable[[str], None]] = print,
) -> Tuple[int, int]:
    """解析最终使用的 (cam0, cam1) 下标。

    - cam0/cam1 都显式给出：直接用；
    - 只给了一路：另一路自动选一个不同的外接相机；
    - 都没给：自动选两个外接相机，跳过内置/虚拟摄像头；
    - 枚举失败或外接相机不足两台：回退到 fallback。
    """
    explicit = (cam0 is not None, cam1 is not None)
    devices = list_dshow_devices()
    if devices:
        auto = _pick_auto_external(devices)
        chosen: Optional[Tuple[int, int]] = None
        if explicit == (True, True):
            chosen = (int(cam0), int(cam1))
        elif explicit == (True, False):
            others = [i for i in auto if i != int(cam0)]
            if not others:
                others = [int(d["index"]) for d in devices
                          if d["index"] != int(cam0) and d["kind"] == "external"]
            if others:
                chosen = (int(cam0), others[0])
        elif explicit == (False, True):
            others = [i for i in auto if i != int(cam1)]
            if not others:
                others = [int(d["index"]) for d in devices
                          if d["index"] != int(cam1) and d["kind"] == "external"]
            if others:
                chosen = (others[0], int(cam1))
        elif len(auto) >= 2:
            chosen = (auto[0], auto[1])

        if chosen is None:
            chosen = (int(fallback[0]), int(fallback[1]))
            note = "外接相机不足两台，使用回退下标"
        elif explicit == (True, True):
            note = "使用显式指定下标"
        else:
            note = "自动选择"
        if callable(log):
            try:
                log(f"[相机] DSHOW: {_describe_devices(devices)} -> cam0={chosen[0]}, cam1={chosen[1]}（{note}）")
            except Exception:
                pass
        return chosen

    chosen = (int(fallback[0]), int(fallback[1]))
    if callable(log):
        try:
            log(f"[相机] 未枚举到 DirectShow 设备，使用默认下标 cam0={chosen[0]}, cam1={chosen[1]}")
        except Exception:
            pass
    return chosen


if __name__ == "__main__":
    for d in list_dshow_devices():
        print(d)
    print("resolve ->", resolve_camera_indices())
