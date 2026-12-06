# myCobot 280 M5 基础测试

这套脚本用于今天这类“只想确认机械臂能连上、能读状态、能动一下”的测试，
不需要训练模型，也不需要相机/CLIP。

## 0. 环境

```bash
conda activate media-cog
cd "C:\Users\lenovo\OneDrive\桌面\媒认\team\arm_test"
```

当前环境已确认：Python 3.12、pymycobot 4.0.8、pyserial 3.5。

## 1. 上电与连接检查

1. 机械臂接电源，自动开机。
2. 屏幕进入 **Transponder 端口转发** 模式，再进入 **USB UART** 模式。
3. 用 Type-C 转 USB-A 线连接机械臂底部 Basic 口与电脑。
4. 关闭 MyStudio 等可能占用串口的程序。

先跑：

```bash
python 01_list_ports.py
```

会列出所有串口，并标出“可能是机械臂”的端口。然后：

```bash
python 02_connect_test.py
# 或指定端口
python 02_connect_test.py --port COM5 --baud 115200
```

只读状态，不会运动。想额外验证一条控制指令：

```bash
python 02_connect_test.py --led
```

正常情况下会看到上电状态、J1-J6 角度、`[x, y, z, rx, ry, rz]` 坐标、系统版本和错误码。

## 2. 关节运动测试（会动）

```bash
# 第一次建议只测 J1，幅度 5 度，速度 15
python 03_joint_motion_test.py --joints 1 --delta 5 --speed 15

# 通过后再测全部关节
python 03_joint_motion_test.py --delta 8 --speed 20
```

每个关节依次小幅摆动，然后回到初始角度；脚本结束或 Ctrl+C 时会尝试恢复初始位姿。

## 3. 坐标运动测试（会动）

```bash
python 04_coords_test.py                      # 沿 x +10mm
python 04_coords_test.py --axis z --delta 10  # 沿 z +10mm
```

在当前坐标基础上做增量移动，再返回原坐标。默认线性模式、速度 15。
如果报错误码 32/33，说明该方向逆解失败，换方向或减小位移。

## 4. 吸泵测试（不运动）

```bash
python 05_pump_test.py
```

默认按官方 M5 示例：泵接 Basic-G5、泄压阀接 Basic-G2、低电平(0)有效。
不同套件接线可能不同：

```bash
python 05_pump_test.py --pump-pin 5 --valve-pin 2 --active 0
python 05_pump_test.py --driver atom          # 泵 33, 阀 23
python 05_pump_test.py --no-valve             # 没有泄压阀
```

泵不动作时，先检查接线，再试 `--active 1` 或 `--driver atom`。

## 5. 安全须知

- 清空机械臂周围和桌面上的物品，手离开运动范围。
- 第一次测试只用小幅度（5 度 / 5-10mm）和低速（15-20）。
- 随时准备切断电源；Ctrl+C 会让脚本尝试回到初始位姿。
- 机械臂负载 250g，吸泵建议不超过 150g。
- 不要长时间空转吸泵。

## 6. 常见问题

| 现象 | 处理 |
|---|---|
| `01` 看不到机械臂端口 | 检查 USB UART 模式、Type-C 是否接底部 Basic 口、CP210x/CH9102 驱动 |
| 端口能打开但读不到角度 | 可能选到了 Atom 口或波特率不对；用 `--port COMx --baud 1000000` 再试 |
| 角度正常但不动 | `is_power_on` 是否为 1；是否急停/舵机被 release；重新上电再试 |
| 报错 32/33 | 逆解失败；换方向、减小位移、先把姿态移到工作空间中间 |
| 串口打不开 | 关闭 MyStudio、串口监视器等占用程序；换 USB 口 |
| 泵不动作 | 检查 G2/G5 接线，试 `--active 1`、`--driver atom` |
| 中文显示乱码 | 换用 cmd/PowerShell；或在 Git Bash 中设 `PYTHONIOENCODING=utf-8` |

## 7. 实机验证记录（2026-12-06）

- 机械臂: myCobot 280 M5，固件版本 7.3
- 串口: COM5（USB-Enhanced-SERIAL CH9102），115200 波特率
- 连接与状态读取: 通过，`is_power_on=1`，错误码 0
- LED: 通过（顶部绿色闪烁）
- 关节测试: J1-J6 各 ±5°，全部运动并复位成功，残余误差 <1°
- 坐标测试: 沿 z +10mm，到达并返回，回位误差约 0.3mm
- 吸泵: 默认 Basic G5（泵）/ G2（阀）、低电平(0)启动，有声音和吸力

以上结果说明：连接、关节控制、坐标控制、末端 IO 均正常，可以进入相机标定和识别部分。

## 文件说明

| 文件 | 说明 |
|---|---|
| `common.py` | 公共函数：串口探测、连接、读取、等待到位、恢复 |
| `01_list_ports.py` | 环境和串口检查（不连接） |
| `02_connect_test.py` | 连接与状态读取（不运动） |
| `03_joint_motion_test.py` | 单关节小幅摆动并复位 |
| `04_coords_test.py` | 世界坐标小幅移动并返回 |
| `05_pump_test.py` | 吸泵/泄压阀 IO 测试 |

## 参考

- myCobot 280 M5 IO 控制: https://docs.elephantrobotics.com/docs/mycobot_280_m5_en/3-FunctionsAndApplications/6.developmentGuide/python/5_IO.html
- 吸泵控制（新固件/AR 版）: https://docs.elephantrobotics.com/docs/mycobot_280_ar_en/3-FunctionsAndApplications/7.UNOQDevelopmentBoard/python/7.2.6-GripperPump.html
- 吸泵抓木块示例: https://docs.elephantrobotics.com/docs/mycobot_280_ar_en/demo-en/280ar_pump.html
- M5 吸泵接线与控制讨论: https://forum.arduino.cc/t/process-of-controlling-the-suction-pump-on-mycobot280/990927
