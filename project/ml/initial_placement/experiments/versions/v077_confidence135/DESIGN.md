# v077_confidence135

保持v073的网络、连续迭代和几何预算；仅按固定代理阈值决定是否追加原17/41起点。阈值在测试前写入CONFIG.json，须通过固定v057布局增幅≤5%和对当前最佳含时成本下降的双重条件。


## 文件介绍

- `CHECKPOINTS.json`：共享检查点路径与角色。
- `CONFIG.json`：不可变预算、迭代与起点配置。
- `DESIGN.md`：算法来源、采用状态与文件职责。
- `INTERNAL_EVIDENCE.json`：所有涉及本版本的内部比较摘要与证据路径。
- `my_optimizer.py`：候选入口；公开部署以initial_placement/SELECTED.json为准。
- `runs/`：服务器本地完整原始记录，Git忽略；全部内部阶段另见 `project/model_test/loop_opt/INTERNAL_RESULTS.md`。

目录名中的confidence指输入代理质量触发门槛，不是神经网络的统计置信度。
