# 双目相机测试

## 环境

```bash
conda activate media-cog
cd "C:\Users\lenovo\OneDrive\桌面\媒认\team\camera_test"
```

依赖：`opencv-python 5.1`、`numpy`（已安装在 media-cog）。

## 当前设备情况（2026-12-06 实测）

- 相机类型：两个 UVC 相机（PNP 名称均为 "H264 USB Camera"，VID 32E4 / VID 05A3），另有一个笔记本内置相机。
- OpenCV 索引（DSHOW 和 MSMF 一致）：
  - `0`：笔记本内置相机（不要用于项目）
  - `1`：双目左路
  - `2`：双目右路
- 默认分辨率：640×480，两路同时约 30 fps。
- 单路可设置 1280×720 / 1920×1080；**两路同时 720p 时第二路打不开**，推测是 USB 带宽限制。项目先用 640×480 或单路高分辨率即可。

## 抓图

```bash
python capture_stereo.py
```

会在 `snapshots/` 下保存：

- `left_时间戳.png`
- `right_时间戳.png`
- `pair_时间戳.png`（左右拼接，方便检查视差）

常用参数：

```bash
python capture_stereo.py --left-index 1 --right-index 2
python capture_stereo.py --width 1280 --height 720   # 两路同时高分辨率可能失败
python capture_stereo.py --backend msmf
```

## 关于双目深度

当前左右两路看起来是**两个独立 UVC 相机**，画面有视差，但没有证据表明它们出厂已做双目校准/同步。如果要用深度：

1. 先确认两个相机刚性固定、相对位置不变；
2. 用棋盘格/ArUco 做双目标定（内参 + 外参 + 极线校正）；
3. 用 `cv2.StereoSGBM` 或其他立体匹配算法生成深度；
4. 如果只是做检测 + CLIP 识别，用其中一路 RGB 就够了，不一定需要深度。

## 下一步

- 用 ArUco 标记做单目/双目标定；
- 建立像素坐标到机械臂坐标的映射（九点标定）；
- 再做候选物块检测和 CLIP 匹配。
