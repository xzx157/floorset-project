# v059_compiled_pipeline

循环优化候选。固定原 v020 Transformer 权重、原输入规模与全部硬约束；参数预先固定于 CONFIG.json，仅通过已审计内部验证筛选。复用 v059 的私有依赖构造，原归档代码不改写。质量容差锚定本轮起点 v057，最多增加5%，同时要求含时间总Cost降低；原始规模、硬合法与非负仍是必要条件。


本目录用于内部候选比较。部分入口导入辅助优化器基类，不适合作为官方类枚举入口；v073单独修正此兼容性，当前部署始终读取SELECTED.json。

## 文件介绍

- `CHECKPOINTS.json`：共享检查点路径与角色。
- `CONFIG.json`：不可变预算、迭代与起点配置。
- `continuous.py`：解析梯度L-BFGS-B与分段迭代上限。
- `DESIGN.md`：算法来源、采用状态与文件职责。
- `INTERNAL_EVIDENCE.json`：所有涉及本版本的内部比较摘要与证据路径。
- `legalize.py`：多起点调度、面积锥投影、硬检查和扫描线兜底。
- `my_optimizer.py`：候选入口；公开部署以initial_placement/SELECTED.json为准。
- `runtime.py`：为当前实例构造私有函数依赖并绑定配置。
- `runs/`：服务器本地完整原始记录，Git忽略；全部内部阶段另见 `project/model_test/loop_opt/INTERNAL_RESULTS.md`。
