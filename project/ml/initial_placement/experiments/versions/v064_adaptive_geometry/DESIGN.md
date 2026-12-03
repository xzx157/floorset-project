# v064_adaptive_geometry

按初始合法布局的实际软约束残余分配几何工作。超过 CONFIG.json 中预先固定的阈值时使用原完整预算；否则省去位置QP和形状搜索，保留一次精确HPWL及其后的原修复。仅在内部验证筛选，全部硬检查和原权重不变。


本目录用于内部候选比较。部分入口导入辅助优化器基类，不适合作为官方类枚举入口；v073单独修正此兼容性，当前部署始终读取SELECTED.json。

## 文件介绍

- `adaptive.py`：按输入代理残余选择完整或快速几何预算。
- `CHECKPOINTS.json`：共享检查点路径与角色。
- `CONFIG.json`：不可变预算、迭代与起点配置。
- `DESIGN.md`：算法来源、采用状态与文件职责。
- `INTERNAL_EVIDENCE.json`：所有涉及本版本的内部比较摘要与证据路径。
- `my_optimizer.py`：候选入口；公开部署以initial_placement/SELECTED.json为准。
- `runs/`：服务器本地完整原始记录，Git忽略；全部内部阶段另见 `project/model_test/loop_opt/INTERNAL_RESULTS.md`。
