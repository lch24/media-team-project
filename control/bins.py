# -*- coding: utf-8 -*-
"""binA/binB/binC/binD 放置位置的读写与指令解析。

bins.json 保存的是“吸嘴对准 bin 中心时读到的法兰位姿”：
    {"binA": {"x": 123.4, "y": -56.7, "z": 180.0,
              "rx": ..., "ry": ..., "rz": ..., "recorded": "..."}}

放置时直接用 bin 的 x、y 作为法兰目标（和 pick_place.py 里
dest_xy = Q - tool 是同一个量）。z 只作参考，实际释放高度仍由
抓取时的接触高度 z_contact 决定。

指令示例（parse_command 返回 (物体描述, bin 名)）：
    put the dog into binA          -> ("dog", "binA")
    pick the blue shoe and put it in bin B -> ("blue shoe", "binB")
    dog to binC                    -> ("dog", "binC")
    dog                            -> ("dog", None)
"""

import json
import re
from pathlib import Path

BIN_KEYS = ("binA", "binB", "binC", "binD")
DEFAULT_PATH = Path(__file__).resolve().with_name("data") / "bins.json"

_BIN_RE = re.compile(r"\bbin\s*([abcd])\b", re.IGNORECASE)
_DEST_RE = re.compile(
    r"\b(?:into|in|to|at|inside)\s+(?:the\s+)?bin\s*[abcd]\b.*$",
    re.IGNORECASE)
_BARE_BIN_RE = re.compile(r"\bbin\s*[abcd]\b", re.IGNORECASE)
_TRAILING_RE = re.compile(
    r"\s+(?:and\s+)?(?:then\s+)?(?:put|place|drop|move)\s+(?:it\s+)?"
    r"(?:there|down)?\s*$", re.IGNORECASE)
_LEADING_RE = re.compile(
    r"^(?:please\s+)?(?:pick\s+up|pick|grab|take|put|place|move|drop)\s+",
    re.IGNORECASE)


def load_bins(path=None):
    path = Path(path or DEFAULT_PATH)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {key: data[key] for key in BIN_KEYS if key in data}


def save_bin(key, pose, path=None):
    if key not in BIN_KEYS:
        raise ValueError(f"bin 名字必须是 {BIN_KEYS}")
    path = Path(path or DEFAULT_PATH)
    data = load_bins(path)
    data[key] = pose
    ordered = {k: data[k] for k in BIN_KEYS if k in data}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return ordered


def bin_xy(key, path=None):
    pose = load_bins(path).get(key)
    if not pose or "x" not in pose or "y" not in pose:
        return None
    return float(pose["x"]), float(pose["y"])


def parse_command(text):
    """把 'put the dog into binA' 拆成 (物体描述, 'binA')。"""
    command = " ".join(text.strip().split())
    match = _BIN_RE.search(command)
    bin_name = f"bin{match.group(1).upper()}" if match else None

    obj = _DEST_RE.sub("", command)
    obj = _BARE_BIN_RE.sub("", obj)
    obj = _TRAILING_RE.sub("", obj)
    obj = _LEADING_RE.sub("", obj)
    obj = re.sub(r"^(?:the|a|an)\s+", "", obj, flags=re.IGNORECASE)
    obj = obj.strip(" .,!")
    return obj, bin_name
