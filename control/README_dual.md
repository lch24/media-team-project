# 双相机吸泵控制

本目录负责相机标定、吸泵、接触检测和 bin 投放；完整视觉流程入口在
`../main/run_all.py`。

## 快速使用

```bash
cd control

python calibrate.py      # 一次性：相机模型 + 工具偏移（按 V 摆竖直腕姿）
python record_bins.py    # 一次性：四个 bin 的放置位置（每个 bin 按 V）

cd ..
python main/run_all.py   # 完整流程：CLIP 选目标 → 吸取 → 放到 bin
```

## 一、联合标定：`calibrate.py`

```bash
python calibrate.py
```

不需要命令行参数。脚本按顺序做：

1. **人工对准**：弹出遥操窗口。

   - **先按 `V`**：用固定竖直腕姿 `PICK_ORI=(-179.65, 0.85, 67.06)`
     重解当前点，吸嘴朝下；窗口实时显示 `x/y/z` 和 `rx/ry/rz`；
   - 用 `W/S A/D ↑↓` 把吸盘尖移到 ArUco 中心；位置动了姿态漂了就再按
     一次 `V` 摆正，重复微调；
   - 调好后关闭窗口。脚本记录法兰位姿 `F`（这一步不需要清空台面）。

2. **自动采点**（如果 `data/aruco_refs.json` 不存在）：

   - 提示把物块/障碍物移出工作区，按回车；
   - 相机采点使用专门让 LED 朝向相机的 `SWEEP_ORI=(178.3, 9.0, 86.4)`，
     和抓取用的竖直姿态分开；
   - 以黄板中心 `(183,3)` 为基准，xy ±75mm 的 5×5 网格（约 31 点，
     含中心/四角 z 采样）；bin 不参与相机标定；
   - 从中心向外采点；单点错误码/姿态漂/LED 没看到会跳过，连续 5 个
     点报错才停；
   - LED 每点采 4 帧取平均，拟合新相机模型，旧模型备份到
     `data/backup_时间戳/`；
   - 同一批画面里检测 ArUco，用新模型三角化各标记位置，保存
     `data/aruco_refs.json`。

   如果 `data/aruco_refs.json` 已存在，脚本会**跳过重复采点**，直接用
   现有相机模型和刚才的人工对准综合。相机/底座动过、需要重采时，删除
   `data/aruco_refs.json` 再运行。

3. **综合**：在自动相机模型下选离人工法兰最近的 ArUco，
   `tool = Q - 法兰 F`，写入 `data/tool_xy.json`；旧工具备份为
   `tool_xy.json.bak`。不设工具长度上限，也不打印“偏大”警告。

> 相机采点只用 LED 标定“像素→机械臂”模型；抓取/放 bin 用人工对准得到的
> 竖直姿态和工具偏移。两者必须配套：换相机模型后要重测工具。

## 二、记录 bin：`record_bins.py`

```bash
python record_bins.py
```

- 弹出遥操窗口后**先按 `V` 摆竖直**，再用 `W/S A/D ↑↓` 把吸嘴对到 bin 中心；
- 位置动了姿态漂了就再按一次 `V`；
- 按 `1/2/3/4`（或切到终端输入 `A/B/C/D`）记录；`p` 查看位姿，`q` 退出；
- 四个 bin 都用竖直姿态记录，写入 `data/bins.json`；重复记录会覆盖。

记录的是**法兰位姿**；放置时直接用其中的 x、y 和姿态，不要再减工具偏移。
`z` 只作参考，释放高度仍由抓取接触 `z_contact + 5` 决定。

`bins.py` 负责指令解析：`put the dog into binA` → 物体 `dog`、bin `binA`。

## 三、完整流程：`../main/run_all.py`

```bash
cd ..
python main/run_all.py
```

启动时先抬到 binD 上方（竖直姿态、z≈170）不挡相机，再抓拍；输入
`put the dog into binA`，回车确认后吸取并放到 bin，回 binD 停放位后
重新抓拍。详细说明见 `../main/README.md`。

## 四、手动点击搬运：`pick_place.py`

```bash
python pick_place.py
```

不依赖 CLIP 的兜底流程：

1. 双画面点击物块上的同一个物理点，Enter 确认；
2. 上方接近 → 快下固定 180 → XY 闭环 → 姿态复核 → 开泵慢下压（下限 120）；
3. 吸住后保持不动，再点击投放点（双画面点同一个地面位置）；
4. 抬起、送到投放点、释放、回起始位姿。

交互键：Enter 确认，`r` 重选，`Esc` 取消。投放取消时会把物块放回抓取点。

## 五、移动到 bin：`goto_bin.py`

```bash
python goto_bin.py
```

终端输入 `A/B/C/D` 移动到记录的 bin 上方；`p` 查看位姿，`q` 退出。
先抬到不超过 190mm 的安全高度，平移到 bin 上方，再降到悬停位
（约 175mm，不硬压记录的 z），XY 用闭环修正。适合单独检查 bin 位置。

## 接触/下降行为

- 快下固定 **z=180**，下降下限固定 **z=120**；三角化 `Q.z` 只打印参考，
  不参与运动（自动检测的 z 噪声大，且会随相机模型改变）。
- 接触判据：实际 z 滞后目标，或实际 z 连续两步几乎不动（停顿）。
- 下降被错误码/姿态漂/IK 中断，或到下限仍没判出明确接触：**不关泵**，
  按“可能已吸住”继续抬升、投放；只有读不到机械臂坐标才关泵放弃。
- 这是根据法兰 z 推断的接触，不是吸盘真空传感器；软物体、边缘接触时
  可能判不准，所以下限/中断时选择保留泵。

## 文件

| 文件 | 作用 |
| --- | --- |
| `calibrate.py` | 联合标定：人工对准 + 自动相机采点 + 综合工具偏移 |
| `record_bins.py` | 遥操记录 binA-D 的放置位置 |
| `goto_bin.py` | 终端输入 A-D，移动到记录的 bin 位置 |
| `pick_place.py` | 手动点击吸取 + 点击投放（兜底） |
| `bins.py` | `bins.json` 读写 + 指令解析 |
| `arm_util.py` | 运动、吸泵、接触检测、键盘遥操、z 闭环 |
| `calibration.py` | 相机模型、LED/ArUco 检测、模型拟合 |
| `stereo.py` | 射线构造、三角化 |
| `serial_port.py` | 自动找机械臂串口 |
| `data/` | 相机模型、标定点、`tool_xy.json`、`bins.json`、`aruco_refs.json` |
| `archive/` | 旧的测试/实验脚本，不参与主流程 |

## 标定数据说明

- `data/dual_cam0.json`、`dual_cam1.json`：相机模型（640×480）；
  宽范围采点后的 `notes` 为 `wide grid ... points`。
- `data/dual_points.json`：最近一次采点的原始位姿和 LED/ArUco 像素。
- `data/aruco_refs.json`：自动采点过程中得到的 ArUco 位置；工具综合和
  “跳过重复采点”使用。
- `data/tool_xy.json`：`dx,dy` 是吸嘴尖相对法兰的横向偏移，
  `orientation` 是人工对准时的竖直姿态，必须配套使用；
  `marker_id` 是对准的 ArUco。
- `data/bins.json`：四个 bin 的竖直法兰位姿。
- 旧文件：`tool_xy.json.bak`、`backup_时间戳/`；标定写坏时可拷回。

**当前直立姿态常量**在 `arm_util.py`：

```python
PICK_ORI  = [-179.65, 0.85, 67.06]   # 抓取/放 bin 的竖直腕姿
SWEEP_ORI = [178.3, 9.0, 86.4]       # 相机 LED 采点姿态（LED 朝相机）
```

如果黄板整体挪了位置，改 `calibrate.py` 顶部的
`BOARD_CX / BOARD_CY / BOARD_SPAN`（当前 183 / 3 / 75mm）。

## 注意

- 两台相机用 **640×480**；1280×720 会把 UVC 卡黑。
- **相机自动选择**：默认通过 DirectShow 设备名跳过笔记本内置摄像头（Integrated Camera）和虚拟摄像头，自动选两路外接 USB 相机（本机为下标 0 和 2，1 是内置）；`calibrate.py`、`pick_place.py` 不再写死 0/1，需要手动指定时用 `--cam0/--cam1`。
- 相机或底座动过后重跑 `calibrate.py`；只动 bin 位置时重跑 `record_bins.py`。
- 四个 bin 必须用 `V` 竖直重录，否则投放时末端会按旧姿态歪。
- 可达范围随高度缩小，bin 在边缘时搬运高度会自动降低（240→150mm）。
- 泵接 Basic G5（泵）/ G2（阀），低电平有效；吸时关阀开泵，放时停泵、
  短暂开阀泄压再关阀。
- 工具偏移和姿态必须配套：只改姿态不改偏移会把吸嘴尖甩偏。
