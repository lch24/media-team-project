# main · 双相机 + CLIP + 机械臂主流程

`main/` 是联调入口，底层相机标定、吸泵和投放逻辑在 `../control/`。

| 脚本 | 作用 |
| --- | --- |
| `run_all.py` | **完整流程**：抓拍 → 分割 → 终端指令 → CLIP → 吸取 → 放到 bin |
| `run_pipeline.py` | 只跑视觉前端：抓拍 → 分割 → CLIP → 坐标，不动机械臂 |

## 一次性准备

在 `control/` 下完成两件事（详细步骤见 `control/README_dual.md`）：

```bash
cd control
python calibrate.py     # 相机模型 + 工具偏移（按 V 摆竖直腕姿）
python record_bins.py   # 四个 bin 的放置位置（每个 bin 按 V 摆竖直腕姿）
```

四个 bin 必须用**竖直姿态**记录；否则抓取是竖直的，但放 bin 时末端会按旧的斜姿态歪。

## 运行完整流程

```bash
conda activate media-cog
cd C:\Users\lenovo\OneDrive\桌面\媒认\team
python main/run_all.py
```

1. 启动时机械臂先抬到安全高度，停到 **binD 上方 (z≈170)**，不挡相机；然后抓拍两路画面。
2. 终端输入例如：

   ```text
   put the dog into binA
   put the hamburger into binC
   pick the blue shoe and put it in bin B
   ```

   物块描述交给 CLIP，`binA..binD` 交给投放控制。
3. CLIP 在两路画面里分别选出最匹配的物块，三角化出坐标，画面用粗绿框标出，右上角显示裁剪图。
4. 在**终端直接回车**（或在画面窗口按 Enter）确认抓取；`r` 取消重选，`q` 退出。
5. 机械臂吸取物块，移动到 `control/data/bins.json` 记录的 bin 放下，回 binD 停放位，重新抓拍等待下一条指令。

### 抓取/投放行为

- 快下固定到 **z=180**，下降下限固定 **z=120**；`Q.z` 只打印参考，不参与运动。
- 接触判定：实际 z 滞后目标，或实际 z 连续两步几乎不动。
- 如果下降被错误码/姿态漂/IK 中断，或到了下限仍未判出明确接触，**不关泵**，按“可能已吸住”继续抬升、投放；只有读不到机械臂坐标才关泵放弃。
- 投放用 `bins.json` 记录的 bin 法兰 x、y 和记录时的姿态；释放 z = 抓取接触高度 `z_contact + 5`，带 z 闭环和偏低保护。

## 只跑前端（不动机械臂）

```bash
python main/run_pipeline.py
```

- 启动后抓拍两路 640×480 画面；终端输入指令（可带 bin，例如 `put the dog into binA`）。
- CLIP 选中后，画面显示选中物块和中心像素坐标，终端打印两路像素、三角化 Q 和射线间隔，并写入 `main/last_target.json`。
- `r` 重新抓拍，`q` 退出。

首次运行 `ClipMatcher` 会下载 ViT-B-32 权重（约 338 MiB，保存到 `媒认/.runtime/ViT-B-32.pt`）；之后启动只需几秒。CLIP 依赖 `open_clip_torch==3.3.0`，当前 `media-cog` 环境已安装。

## 文件

| 文件 | 作用 |
| --- | --- |
| `run_all.py` | 完整流程：前端 + 吸取 + 按 bin 位置投放 |
| `run_pipeline.py` | 视觉前端：采集、分割、CLIP、显示、三角化、写交接文件 |
| `config.json` | 相机编号（`null` 表示自动选两路 USB 相机）、分辨率、profiles、CLIP 配置、射线间隔阈值、输出文件 |
| `profiles.json` | 分割器为 cam0/cam1 在 640×480 下实测的 ROI 和方块边长比例 |
| `clip_config.json` | CLIP 提示词/阈值配置，复制自 `clip_match/config.json`，最低分改为 0.235 |
| `last_target.json` | 前端交接数据（运行时生成，不提交） |

## 与控制部分的接口

`last_target.json` 示例：

```json
{
  "time": "2026-12-13 17:30:00",
  "label": "dog",
  "score": 0.31,
  "pixels": {"cam0": [325, 262], "cam1": [240, 256]},
  "flange_xyz_mm": [158.1, 18.5, -30.3],
  "ray_gap_mm": 5.13,
  "ray_angle_deg": 9.0,
  "consistent": true,
  "bin": {
    "name": "binA",
    "flange_xy": [137.5, 172.7],
    "recorded": "2026-12-13 18:02:11"
  }
}
```

- `flange_xyz_mm` 是控制层三角化的 Q；抓取 `target_xy = Q - tool`。
- `ray_gap_mm` 是两路射线最近距离；超过 `config.json` 的 `max_ray_gap_mm` 会提示不一致。
- `bin.flange_xy` 是**吸嘴对准 bin 中心时记录的法兰 x、y**，放置时直接用，不要再减一次 tool。
- 两路 CLIP 独立匹配成功不代表选中同一个物块；`ray_gap` 是校验之一，最终仍以画面里的选中框为准。

## 调整分割参数

`profiles.json` 中每个相机：

- `roi`：归一化多边形 `[x/(W-1), y/(H-1)]`，按实际画面沿工作区边缘取角点；
- `side_fraction`：顶面边长像素 / 原图宽度，换分辨率按比例缩放；
- `min_score`：漏检时小幅降低，误检时提高；
- `min_texture`：过低会把物块围出的阴影框当物块。

当前值在 640×480、现有两个固定机位、`Camera Zone` 黄板上实测（四块贴图物块 cam0/cam1 均 4/4 检出）。换物块、换机位或换分辨率后要重新抓图并更新 `roi` / `side_fraction`。

CLIP 最低分 `min_score=0.235`（原 0.280）：640×480 裁剪图分数整体偏低。当前场景实测正确目标分数约 0.25~0.31，画面中不存在的类别约 0.20~0.24；换机位/换物块后要重新统计，不要直接沿用。颜色复核不是万无一失。

## 注意

- 两台相机用 **640×480**；1280×720 会把 UVC 卡黑。
- **相机自动选择**：`camera_indices` 为 `null` 时会枚举 DirectShow 设备，自动跳过笔记本内置摄像头和虚拟摄像头，选取两路外接 USB 相机；若两路画面左右颠倒，把 `camera_indices` 改成实际下标（例如 `[2, 0]`）即可。
- **相机或底座动过**后要重跑 `control/calibrate.py`；只动 bin 位置时重跑 `control/record_bins.py` 即可。
- 启动停放位是 binD 上方；如果 binD 会被占用，机械臂只是悬停，不会碰到 bin 里的东西。
- 终端输入由后台线程读取，OpenCV 窗口在主线程刷新，等待输入时窗口不会“未响应”。
- 目前是**抓拍**流程：每次 `r` 或投放完成才重新取帧，和“选一次、抓一次”的节奏一致。
