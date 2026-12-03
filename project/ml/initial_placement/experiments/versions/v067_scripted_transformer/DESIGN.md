# TorchScript FP32 算子调度研究

保持原 Transformer 运算、参数名称和权重，给 forward 加类型签名后测试脚本化/冻结能否降低 Python 调度开销。首先只用合成输入验证输出与耗时，不能把神经微测试当完整求解收益。


本目录用于内部候选比较。部分入口导入辅助优化器基类，不适合作为官方类枚举入口；v073单独修正此兼容性，当前部署始终读取SELECTED.json。

## 文件介绍

- `CHECKPOINTS.json`：共享检查点路径与角色。
- `CONFIG.json`：不可变预算、迭代与起点配置。
- `DESIGN.md`：算法来源、采用状态与文件职责。
- `INTERNAL_EVIDENCE.json`：所有涉及本版本的内部比较摘要与证据路径。
- `my_optimizer.py`：候选入口；公开部署以initial_placement/SELECTED.json为准。
- `prepare.py`：研究用冻结TorchScript构造。
- `script_model.py`：保留原数学操作的带类型Transformer前向。
- `runs/`：服务器本地完整原始记录，Git忽略；全部内部阶段另见 `project/model_test/loop_opt/INTERNAL_RESULTS.md`。
