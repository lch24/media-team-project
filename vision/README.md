# 实时方块顶面提取

适用于固定相机、近似俯视、物块尺寸相近的课程台面。每次读入一张 OpenCV 原始 BGR 帧，一次返回这张图里所有候选物块。桌上出现训练集以外的图片类别，也可以按外形提取。无需模型权重或空桌背景照。

## 跑通仓库实拍图

在仓库根目录执行：

```bash
python -m pip install numpy opencv-python Pillow
python -m vision.demo --image pictures/pic1_A.jpg --view A
python -m vision.demo --image pictures/pic1_B.jpg --view B
python -m vision.check_samples
```

每次静态测试都会在终端打印一个新的输出目录。先打开 `preview.jpg` 看绿色顶面框和红色中心，再查看 `crop_*.png` 是否各自只有一张完整的贴图。`candidates.json` 给出每张裁剪图对应的原图坐标。空画面可以返回零个候选。

## 接相机

```bash
python -m vision.demo --camera 1 --view A --width 1280 --height 720
```

把 `1` 换成实际设备索引，按 `S` 导出当前帧，按 `Q` 或 Esc 退出。窗口里的耗时是单帧检测及裁剪耗时。进入组内已有的双路采集主程序时，直接把各自读到的原始帧传给 `detect` 即可。

`blocks.json` 的 A、B 对应仓库照片文件名后缀。实际设备索引和 A/B 的关系需要现场核对。换机位或画幅后，先在预览中看青色工作区轮廓是否贴合台面，再按下面的方法调整每路配置：

1. 在本相机原图中沿台面边缘依次取角点，将每个角点写为 `[x/(图宽-1), y/(图高-1)]`，填入 `roi`。检测按顶面中心是否在此多边形内筛选。
2. 在图上量一块顶面的一条边，填 `side_fraction = 顶面边长像素 / 原图宽度`。例如 1920 像素宽的图上，方块边长 164 像素，对应 0.085。视角或分辨率改变时保持与坐标标定一致的原始画幅，尤其留意驱动是否切换了裁切模式。
3. 对比单块、并排、旋转、部分遮挡和空桌场景。边长、工作区正确后，漏检可小幅降低 `min_score`，误检可提高。反光或遮挡使边缘消失时，可能漏检，重叠图案也可能构成假方框。要实测当前机位的效果。

## 交给 CLIP 同学

在**同一 Python 进程**中直接传列表，这条路径每帧都在内存里传图。集成代码示意，`frame_bgr` 来自相机的 `cap.read()`，`frame_id` 是采集程序的帧号：

```python
from vision.blocks import detect, load_profile

profile = load_profile("A")  # 相机初始化时执行一次

# 每收到一帧
candidates = detect(frame_bgr, profile, camera_id="A", frame_id=frame_id)
images = [c["crop"] for c in candidates]  # RGB PIL.Image，可交给队友的图像预处理
```

把整份 `candidates` 交给匹配模块。队友用 `images` 和文本打分。如果有匹配且返回了该批图像的下标 `i`，就用 `target = candidates[i]` 取回 `target["center_px"]`。若对方返回候选 ID，就在原批次按 `id` 查找。无候选或无匹配时跳过该帧，下一帧重新计算。如果两人分开测试，可把一次导出的整个目录交给队友，对方读取 JSON 后按 `crop_file` 打开相应的 PNG。

| 字段 | 含义 |
| --- | --- |
| `camera_id, frame_id, id` | 视角、采集帧号和该帧内的物块编号。整组值用于回查一次检测 |
| `crop` | 从原图取出的 RGB 方形顶面图，保留原采样尺寸，可供 CLIP 侧统一缩放和归一化 |
| `bbox` | 原图像素 `(x1,y1,x2,y2)`，左上含、右下不含，可直接切 `frame[y1:y2, x1:x2]` |
| `quad_px` | 原图中估计的四个顶面角点，顺序对应裁剪图的左上、右上、右下、左下 |
| `center_px` | 顶面中心 `(x,y)`，原图左上为原点，向右、向下为正，单位 px |
| `score` | 0–1 的四边支持程度，供分割调参用；语义匹配分数由 CLIP 侧另算 |

A/B 两路各自编号，`A.id=0` 和 `B.id=0` 可能是不同物块。双目定位要先在同一采集时刻确认两路匹配到同一物块，再传该物块在两张原图中的两个中心。摄像头或方块移动后应重新取帧。

## 检测和评估方法

先把工作区局部缩放到每块边长约 28 像素，在不同朝向和边长上逐一统计顶、底、左、右四条边的梯度支持。四条边中最弱的一条占总分的一半，避免只凭两条相交线就报出一个物块。对顶面中央的小图计算相邻像素的平均灰度差，用 `min_texture` 去掉内部平滑的阴影框。如果贴图本身很淡，可降低此值。对相近中心的重复方框保留得分最高的一个，再从原始分辨率画面按四角采样方形顶面。

`check_samples.py` 使用 `sample_boxes.json` 中对前三组 A/B 照片的手工近似顶面外接框。按 IoU ≥ 0.5 一对一匹配，输出每图 TP、FP、FN、总召回、精确率和检测耗时中位数。这六张图可作为本机位的回归检查。第 4–6 组包含堆叠和遮挡，可用同一个静态入口观察失败案例。实机验收应再用新拍画面标注、统计。

## 640×480 双目现场复测

现场主程序与集成界面读取 main/profiles.json。单独运行 vision.demo 时用 --view cam0 或 --view cam1 选择对应视角。工作区按 12 月 14 日照片设置（已与 control/data/dual_cam0.json / dual_cam1.json 标定序对齐），现场请核对相机顺序和青色工作区。组内 CLIP 已自动处理四方向。

```bash
python -m vision.demo --image pictures/双目拍照/photo_20261214_162359_cam1.jpg --view cam0
python -m vision.demo --image pictures/双目拍照/photo_20261214_162359_cam0.jpg --view cam1
```
