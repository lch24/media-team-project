# CLIP 物块语义匹配

本目录独立于 `vision` 和 `control`。团队成员只需把 `clip_match` 目录放到仓库根目录，现有模块无需改动。以下命令均在仓库根目录执行。

## 本机运行（PowerShell）

```powershell
$py = '..\.runtime\venv\Scripts\python.exe'
& $py -m clip_match --image pictures/pic1_A.jpg --view A --text '请抓取黄色的猫'
& $py -m clip_match --image pictures/pic3_B.jpg --view B --text 'a photo of a brown shoe'
& $py -m unittest -v clip_match.test_matcher
& $py -m clip_match.evaluate --pdf ../Project_team.pdf
```

本机虚拟环境复用了已有 PyTorch。其他电脑请在自己的 Python 环境中执行 `python -m pip install -r clip_match/requirements.txt`，并把命令中的 `& $py` 替换为 `python`。只有复测课件示例需要额外安装 `PyMuPDF`；省略 `--pdf` 时评测脚本只处理仓库照片。`--baseline` 可复测单模板对照，`--out` 可指定新的 JSON 输出路径。

OpenCLIP 使用 OpenAI ViT-B/32 预训练权重。默认路径为仓库上一级的 `.runtime/ViT-B-32.pt`，本机已下载。其他电脑缺少默认文件时，模块首次推理会下载约 338 MiB 并核验 SHA-256。离线环境可用 `--weights` 或 `CLIP_WEIGHTS` 指定同一份权重。模块默认优先使用 CUDA，也支持 `--device cpu`。

## 内存接口

```python
from clip_match import ClipMatcher
from vision.blocks import detect, load_profile

matcher = ClipMatcher()
matcher.warmup()
profile = load_profile('A')

def select_target(frame_bgr, frame_id, instruction):
    candidates = detect(frame_bgr, profile, camera_id='A', frame_id=frame_id)
    return matcher.match(candidates, instruction)
```

调用方应复用同一实例，以便复用模型和最近 128 个文本向量。同一帧多条指令可用 `matcher.match_many(candidates, instructions)`。每个候选包含 `id`、`center_px` 和 RGB PIL `crop`。模块会检查候选 ID 是否重复、相机与帧号是否一致。A、B 两路编号互相独立，调用方不能仅凭编号确认两路目标一致。

模块也能读取 `vision.demo` 导出的目录：`python -m clip_match --packet D:\frames\frame_000001_example --text 'red apple'`。本机 OpenCV 在中文绝对路径下写入预览图可能失败，导出端可指定英文目录，例如 `--out D:\frames`。内存接口不依赖预览图。

## 返回值与边界

- 只有 `matched=true` 时，调用方才能使用 `target_id` 和原图像素坐标 `center_px`。拒识时两者均为 `None`。`ranking` 仅供调试，不是备用目标。
- `score` 是图文余弦相似度，不是概率，也不是检测器的边缘分数。`margin` 是前两名分差；单候选仍须达到最低分。没有推理时 `score=None`。
- `reason` 给出 `matched`、`low_score`、`ambiguous`、`color_conflict`、`no_candidates`、`unsafe_prompt`、`invalid_prompt` 或 `unsupported_prompt`。无效坐标、重复编号或混帧会抛出异常，调用方应停止使用该批数据。
- `config.json` 定义模板、同义词、中文词表、色组、旋转角度与阈值。模块对英文名词短语开放，不要求候选类别预先出现在词表中。中文只支持词表和常见指令句式，未知中文不会被猜译。模块不支持复杂否定、空间推理或多目标任务。
- 文本规则会拒绝 `human`、`person` 等指令。规则无法判断镜头前是否有人，也不具备硬件安全保护能力。本模块不调用机械臂。

评测口径及局限见 [评测报告](REPORT.md)。
