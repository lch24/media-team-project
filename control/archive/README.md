# 归档（旧版本）

这里保留旧脚本和旧数据，**不参与当前主流程**：

- 单相机/早期双相机调试：`collect_points.py`、`solve_calibration.py`、`validate_mapping.py`、`dual_collect.py`、`solve_dual.py`、`test_stereo_offline.py`；
- Δ（吸盘尖端偏移）相关：`touch_delta.py`、`click_delta.py`、`locate3d.py`、`offset_calibrate.py`；
- 吸泵早期实验：`pump_hold.py`、`pick_test.py`、`pick_press.py`；
- 旧标定数据、网格、调试图、v1 模型。

当前主流程在上一级目录：

```
set_vertical.py → calibrate.py → click_hover.py → keyboard_teleop.py
```

不使用 Δ。如果确认不需要这些旧文件，可以整个 `archive/` 目录删掉。
