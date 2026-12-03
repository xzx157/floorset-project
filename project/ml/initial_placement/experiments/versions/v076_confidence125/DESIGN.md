# v076_confidence125

保持完整连续迭代和全部硬约束，只改多起点顺序或触发置信阈值；初始有合法且代理质量足够好的布局时停止追加种子，失败仍尝试全部原种子。配置先固定，内部复核，不据公开逐题结果调参数。


## 文件介绍

- `CHECKPOINTS.json`：共享检查点路径与角色。
- `CONFIG.json`：不可变预算、迭代与起点配置。
- `DESIGN.md`：算法来源、采用状态与文件职责。
- `INTERNAL_EVIDENCE.json`：所有涉及本版本的内部比较摘要与证据路径。
- `my_optimizer.py`：候选入口；公开部署以initial_placement/SELECTED.json为准。
- `runs/`：服务器本地完整原始记录，Git忽略；全部内部阶段另见 `project/model_test/loop_opt/INTERNAL_RESULTS.md`。

目录名中的confidence指输入代理质量触发门槛，不是神经网络的统计置信度。
