# v080_confidence300

保持原连续迭代，只减少代理质量触发的冗余起点。首起点无硬合法候选时仍尝试全部原补充起点，不能用非法结果换速度。全部真实硬检查、固定尺寸和非负输出规则保留；固定v057布局增幅≤5%，含时总成本必须降低。


## 文件介绍

- `CHECKPOINTS.json`：共享检查点路径与角色。
- `CONFIG.json`：不可变预算、迭代与起点配置。
- `DESIGN.md`：算法来源、采用状态与文件职责。
- `INTERNAL_EVIDENCE.json`：所有涉及本版本的内部比较摘要与证据路径。
- `legalize.py`：多起点调度、面积锥投影、硬检查和扫描线兜底。
- `my_optimizer.py`：候选入口；公开部署以initial_placement/SELECTED.json为准。
- `runtime.py`：为当前实例构造私有函数依赖并绑定配置。
- `runs/`：服务器本地完整原始记录，Git忽略；全部内部阶段另见 `project/model_test/loop_opt/INTERNAL_RESULTS.md`。

目录名中的confidence指输入代理质量触发门槛，不是神经网络的统计置信度。
