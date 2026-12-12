# 机械臂控制程序如何调用 CLIP

**CLIP 负责选点，控制程序负责定位和运动。** [click_hover.py](../control/click_hover.py) 目前靠鼠标选点。控制同学按下面三步接入后，操作员就可以输入“请抓取黄色的猫”，核对两幅画面上的十字，再按 Enter 确认。操作员不需要单独启动 CLIP。

## 1. 控制程序启动时加载一次模型

控制同学在仓库根目录用控制程序的 Python 环境执行 `python -m pip install -r clip_match/requirements.txt`。如果从 `control` 目录启动脚本，请先在该目录的 PowerShell 中执行 `$env:PYTHONPATH = "$(Resolve-Path ..);$env:PYTHONPATH"`，让 Python 找到 `clip_match` 和 `vision`。

首次加载时，模块会下载约 338 MiB 的预训练权重，无需训练。离线时可用环境变量 `CLIP_WEIGHTS` 指定已下载的 `ViT-B-32.pt`。

控制同学把以下代码放在 `main()` 内、打开相机之前。下例假定 `cam0` 对应 A，`cam1` 对应 B。如果现场对应关系相反，控制同学只需把 `views` 改成 `('B', 'A')`。

```python
from clip_match import ClipMatcher
from vision.blocks import detect, load_profile

matcher = ClipMatcher()
matcher.warmup()
views = ('A', 'B')
profiles = {v: load_profile(v) for v in views}


def select_point(frame, view, frame_id, instruction):
    candidates = detect(frame, profiles[view], camera_id=view, frame_id=frame_id)
    return matcher.match(candidates, instruction)


instruction = input('要抓取什么物块？').strip()
pending = bool(instruction)
frame_id = 0
```

如果上游程序已提供指令，控制程序直接用指令文本替换 `input(...)`。如果视觉程序已提供对应相机当前帧的完整候选列表，控制程序直接调用 `matcher.match(candidates, instruction)`，无需重复检测。

## 2. 控制程序收到指令后，用两路原图选点

控制同学把以下代码放在预览循环内，紧接 `cap0.read()` 和 `cap1.read()`，放在程序填充黑图、画十字或写字之前。`pending` 让程序每条指令只匹配一次。

```python
if not ok0 or not ok1 or frame0 is None or frame1 is None:
    points[0] = points[1] = None
    pending = False
elif pending:
    pending = False
    points[0] = points[1] = None
    frame_id += 1
    try:
        r0 = select_point(frame0, views[0], frame_id, instruction)
        r1 = select_point(frame1, views[1], frame_id, instruction)
        if r0['matched'] and r1['matched']:
            points[0], points[1] = r0['center_px'], r1['center_px']
        else:
            print('未选中目标，请重选：', r0['reason'], r1['reason'])
    except Exception as exc:
        print('本次选点失败：', exc)
```

控制程序沿用原来的 `cv2.drawMarker` 显示两个点。控制同学还需要在原来的 `if key == ord('r'):` 分支中，在清空两个点后加上 `pending = bool(instruction)`，让程序在下一轮用新画面重试。上游发来新指令时，程序也要清空旧点并重新设置 `pending`。

## 3. 操作员确认后，控制程序再定位

- **Enter 确认：** 操作员先确认两个十字都落在指令所指的同一物块顶面中心，且现场没有移动。按下 Enter 后，原程序会把两个点交给 `triangulate(model0, p0, model1, p1)`，随后可能驱动机械臂移动到悬停位置。
- **r 重选，Esc 取消：** 如果任一路失败、标记不对、相机或物块发生移动，操作员应重选或取消。控制程序不得沿用旧坐标。

**两路匹配成功不代表两路选中了同一个物块。** CLIP 不检查双目一致性，两路的 `target_id` 不能用来判定同一物块。`center_px` 是原图中的 `(x, y)` 像素坐标，不能直接当作机械臂坐标。相同的 `frame_id` 只是采集编号，不能保证相机同步。

模块支持的中文词汇和匹配阈值见[配置文件](config.json)，识别能力和限制见[评测报告](REPORT.md)。
