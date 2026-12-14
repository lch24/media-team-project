# CLIP 物块语义匹配模块

`clip_match` 负责回答一个问题：**画面中的哪个物块最符合操作员的描述？** 例如，操作员说“请抓取黄色的猫”时，`vision` 先找出画面中的物块，`clip_match` 再从候选中选出贴有黄色猫图案的物块。控制程序拿到的是检测器给出的物块中心，而不是贴图中猫的位置。

## 模块怎样选择目标

CLIP 是一种能比较图片和文字含义的模型。本项目通过 OpenCLIP 加载 OpenAI 预训练的 ViT-B/32，直接使用已有权重，没有额外训练或微调。项目代码在模型基础上增加了以下处理：

1. **理解指令。** 模块根据[中文词表](config.json)把“请抓取黄色的猫”转换为 `yellow cat`，也把“大黄狗”“黄狗”“黄色的狗”等表达转换为 `yellow dog`。模块再用多种英文描述表达目标。模块也接受英文短语，其他中文表达取决于词表和句式。
2. **比较图文。** 为了适应不同朝向的贴图，模块从四个方向读取每张候选图。CLIP 分别把图片和文字转换为特征向量，模块综合各个方向和多种描述，按图文余弦相似度给候选排序。
3. **先识别品种，再核对颜色。** 对“黄色哈士奇”这类指令，模块先比较哈士奇、柯基、拉布拉多等品种提示词；只有品种证据足够明确的候选才会进入颜色比较。接着，模块只在同一候选和同一朝向上比较黄色、橙色等提示词。品种提示词会描述“立方体上印着某品种的照片”，以贴合项目中的方块目标。对“黄色狗”这类未指定品种的指令，模块先识别候选犬种，再按该犬种比较颜色。若匹配分数过低、品种或候选难以区分、颜色证据冲突，模块会拒绝返回坐标。

`matcher.match(candidates, instruction)` 每次接收一路相机同一帧的候选列表和一条文字指令。匹配成功时，模块返回 `matched=True`、候选编号 `target_id` 和原图像素中心 `center_px`。匹配失败时，模块返回 `matched=False`，编号和坐标均为 `None`，`reason` 说明原因。

## 效果和限制

项目 PDF 中新增的 14 个示例查询里，模块正确选中或正确拒绝了 13 个。9 个指定物块查询中有 8 个选中正确目标；“黄色拉布拉多”和“黄色狗”都选中了拉布拉多方块。哈士奇示例与柯基提示分数接近，因此模块拒绝返回坐标。橙色柯基也因同一方块上的白色提示分数更高而被拒绝。

这些结果只用于检查当前改动是否破坏已有示例，不能代表未见目标上的准确率。现有哈士奇示例说明 CLIP 仍可能无法可靠区分外观相近的品种；颜色边界和新光照也需要用人工标注、未参与调参的样品继续测试。模块只能从检测器提供的候选中选择，无法找回漏检的物块。

可用 `python -m clip_match.evaluate --pdf <项目PDF路径>` 回归检查 PDF 示例。若仓库根目录提供 `pictures` 文件夹，评测程序也会一并检查实拍图。

## 机械臂控制程序如何调用 CLIP

[click_hover.py](../control/click_hover.py) 目前靠鼠标选点。控制同学按下面三步接入后，操作员就可以输入指令，核对两幅画面上的十字，再按 Enter 确认。操作员不需要单独启动 CLIP。

### 1. 控制程序启动时加载一次模型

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

### 2. 控制程序收到指令后，用两路原图选点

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

### 3. 操作员确认后，控制程序再定位

- **Enter 确认：** 操作员先确认两个十字都落在指令所指的同一物块顶面中心，且现场没有移动。按下 Enter 后，原程序会把两个点交给 `triangulate(model0, p0, model1, p1)`，随后可能驱动机械臂移动到悬停位置。
- **r 重选，Esc 取消：** 如果任一路失败、标记不对、相机或物块发生移动，操作员应重选或取消。控制程序不得沿用旧坐标。

**两路匹配成功不代表两路选中了同一个物块。** CLIP 不检查双目一致性，两路的 `target_id` 不能用来判定同一物块。`center_px` 是原图中的 `(x, y)` 像素坐标，不能直接当作机械臂坐标。相同的 `frame_id` 只是采集编号，不能保证相机同步。
