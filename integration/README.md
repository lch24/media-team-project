# 模块 4：端到端系统集成、鲁棒性与演示系统

本目录负责串联 `vision`（视觉分割）→ `clip_match`（CLIP 语义匹配）→ `control`（双目三角定位与机械臂执行），并补齐鲁棒性校验、重试恢复、性能统计与实时可视化界面。

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `config.json` | 统一配置文件（相机视角映射、标定路径、工作区安全范围、双目一致阈值、自适应 HDR 参数、重试次数、放置区坐标与吸泵参数） |
| `hdr.py` | **自适应 HDR 与相机调光探测**：支持硬件多曝光 Mertens HDR、软件多帧降噪 + 虚拟曝光融合兜底，以及 `python -m integration.hdr --probe --cam 1` 一键检测相机是否支持手动调光 |
| `stereo_matcher.py` | **双目一致性校验与联合重排**：利用 `triangulate()` 的 `ray_gap_mm` 和安全工作区拦截“两路选错不同物块”，在轻微遮挡/反光时结合两路 `ranking` 尝试几何自洽恢复 |
| `arm_wrapper.py` | 机械臂安全执行封装：`MockArmController`（离线仿真）与 `RealArmController`（补全悬停→下压→吸取→抬起→放置→泄压→回安全位及异常回退） |
| `pipeline.py` | 端到端主控状态机：统一调度、自动重拍重试、分阶段耗时统计、JSONL 日志记录 |
| `visualizer.py` | 双目拼接可视化演示画布（ROI、候选框与 CLIP 得分、目标十字高亮、3D 坐标与 `gap_mm`、状态徽章与耗时面板） |
| `benchmark.py` | 离线全量评测与光照/模糊扰动压测脚本，自动生成 JSON 与 Markdown 报告 |
| `app.py` | 统一命令行入口，支持离线样图模式与现场真机联调模式 |
| `gui.py` | **跨平台桌面演示与控制 GUI**：已对齐最新 640×480 双目配置、`tool_xy.json` 与 `bins.json`，支持中英文选箱（`binA~D`）、光照模拟/自适应 HDR、三重校验、停放避让与一键启动校准工具 |
| `teleop_xyz.py` | **笛卡尔直线遥操 & 4箱子/ArUco 一站式校准工具**：吸盘锁定竖直向下水平前后左右移动、手拖示教、一键录制与巡检验收 `binA~D` 及更新 `tool_xy.json` |

## 快速运行（仓库根目录）

### 0. 一键启动桌面 GUI（推荐！支持离线演示与现场真机联调）

```bash
python -m integration.gui
```

### 1. 离线跑单条指令并生成可视化图（无需相机/机械臂）

```bash
python -m integration.app --mode offline --scene 1 --query "请抓取黄色的猫"
```

### 2. 跑全量离线评测与 HDR 消融压测（自动出报告表格与对比图）

```bash
python -m integration.benchmark
```

### 2.5 现场一键检测相机是否支持手动调光（真多曝光 HDR）

```bash
python -m integration.hdr --probe --cam 1
python -m integration.hdr --probe --cam 2
```

### 3. 现场联调（推荐按从安全到完整的 3 步推进）

```bash
# 第一步：只接双目相机，不连机械臂（先核对 views 是 A B 还是 B A，看绿色十字和 gap_mm）
python -m integration.app --mode live --mock-arm

# 第二步：连机械臂，但只悬停不下压（验证定位精度）
python -m integration.app --mode live --hover-only

# 第三步：确认 config.json 里的 arm.place_pose（放置盒坐标）无误后，跑完整抓取放置
python -m integration.app --mode live
```

## 现场联调前只需和队友核对的 2 个配置项（在 `config.json` 中修改）

> **相机自动选择**：Windows 下会按 DirectShow 设备名自动跳过笔记本内置摄像头（Integrated Camera）和虚拟摄像头（OBS Virtual Camera 等），选取两路外接 USB 相机；`config.json` 的 `camera.cam0_index/cam1_index` 默认是 `null`（自动）。需要手动指定时填下标，或启动时加 `--cam0 N --cam1 M`。


1. `"views": ["A", "B"]`：如果现场 `cam0` 实际对应 `vision/blocks.json` 的 `B`，改成 `["B", "A"]`（或启动加 `--views B A`）。
2. `"arm.place_pose"`：目前是占位坐标 `[150.0, 120.0, 140.0]`，去实验室与控制同学测一下放置箱子上方和放下的安全坐标填入即可。

## 遮挡鲁棒性设计与后续扩展建议

### 1. 现阶段已实现的防误抓机制（三重双目校验）
当目标物块被压在下层或严重遮挡时，单路相机容易漏检，且两路选出的不同方块若恰巧位于相机基线方向上，可能产生“半空中假相交（极线虚交点）”导致误抓无关物块。当前系统已通过三重普适校验兜底：
- **3D 射线共面约束**：要求两路视线最近距离 `ray_gap_mm ≤ 10 mm` 且夹角 `≥ 5°`；
- **物理桌面高度约束**：收紧 `workspace_bounds.z ∈ [-10, 85] mm`（覆盖单层与双层堆叠物块），直接拦截半空假交点；
- **跨视角视觉外观一致性**：利用已加载的 CLIP 图像编码器比对两路候选图块的特征余弦相似度（`min_cross_view_sim ≥ 0.78` 且在联合重排时要求互为外观近似最佳对应），阻止将不同物块硬配成对。

### 2. 后续扩展建议：面向压底遮挡物块的“两步清理抓取”
物理上吸盘无法直接吸取被压在下层的方块；若未来需要支持主动抓取被遮挡的下层目标，可在当前状态机上扩展两步策略：
1. **识别遮挡关系**：当目标物块仅露出局部边角、或检测失败但台面存在高位堆叠块（`Q.z > 40 mm`）时，优先定位压在其上方的顶层遮挡物块；
2. **先清障再抓取**：控制机械臂先吸起上层遮挡块移至桌面临时安全空位（或指定暂存区）→ 机械臂回安全避让位 → 自动重拍双目画面 → 重新执行 `vision → clip_match → stereo` 定位并抓取原先被遮挡的下层目标。

