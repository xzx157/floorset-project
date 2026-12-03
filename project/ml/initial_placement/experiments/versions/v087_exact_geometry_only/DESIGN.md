# v087_exact_geometry_only

Internal candidate using v083 relaxation and v082 feasibility recovery. Geometry overrides: {'qp_setup': 0.0, 'qp_per_block': 0.0, 'shape_per_block': 0.0}. Hard legality checks and input-only quality guards remain. No training or new weights.


## 文件介绍

- `CHECKPOINTS.json`：共享检查点路径与角色。
- `CONFIG.json`：不可变预算、迭代与起点配置。
- `DESIGN.md`：算法来源、采用状态与文件职责。
- `INTERNAL_EVIDENCE.json`：所有涉及本版本的内部比较摘要与证据路径。
- `my_optimizer.py`：候选入口；公开部署以initial_placement/SELECTED.json为准。
- `runs/`：服务器本地完整原始记录，Git忽略；全部内部阶段另见 `project/model_test/loop_opt/INTERNAL_RESULTS.md`。
