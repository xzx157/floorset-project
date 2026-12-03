# v083_short_continuous

Internal-only candidate. Uses v082 feasibility recovery and the unchanged FP32 scripted Transformer. Continuous relaxation iterations are [60, 90, 110]; downstream geometry budgets remain v069. No public data, training or new weights. Candidate acceptance requires independent internal screening and frozen official evaluation.


## 文件介绍

- `CHECKPOINTS.json`：共享检查点路径与角色。
- `CONFIG.json`：不可变预算、迭代与起点配置。
- `DESIGN.md`：算法来源、采用状态与文件职责。
- `INTERNAL_EVIDENCE.json`：所有涉及本版本的内部比较摘要与证据路径。
- `my_optimizer.py`：候选入口；公开部署以initial_placement/SELECTED.json为准。
- `runtime.py`：为当前实例构造私有函数依赖并绑定配置。
- `runs/`：服务器本地完整原始记录，Git忽略；全部内部阶段另见 `project/model_test/loop_opt/INTERNAL_RESULTS.md`。
