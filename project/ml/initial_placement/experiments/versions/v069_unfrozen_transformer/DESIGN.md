# 不冻结的 FP32 TorchScript

沿用v060几何预算，将原权重网络脚本化但不freeze，减少编译常数折叠可能引入的浮点差异。权重不训练、不量化；初始化用合成输入预热，完整solve独立验收。


本目录用于内部候选比较。部分入口导入辅助优化器基类，不适合作为官方类枚举入口；v073单独修正此兼容性，当前部署始终读取SELECTED.json。

## 文件介绍

- `CHECKPOINTS.json`：共享检查点路径与角色。
- `CONFIG.json`：不可变预算、迭代与起点配置。
- `DESIGN.md`：算法来源、采用状态与文件职责。
- `INTERNAL_EVIDENCE.json`：所有涉及本版本的内部比较摘要与证据路径。
- `my_optimizer.py`：候选入口；公开部署以initial_placement/SELECTED.json为准。
- `runs/`：服务器本地完整原始记录，Git忽略；全部内部阶段另见 `project/model_test/loop_opt/INTERNAL_RESULTS.md`。
