# GroupFlow + 策略引导拓扑快筛

第一阶段沿用 GroupFlow，第二阶段使用 [v012](../../../../layout_refinement/experiments/versions/v012_budgeted_guided/DESIGN.md) 的 64 候选池、拓扑缓存和快筛后限时尺寸精评。v011 的完整精评预留原型另行保留。加载与 v028 相同的冻结 v010 Actor，便于比较搜索分配；没有在推理时训练，也没有把原 Critic 当作绝对质量网络。

`my_optimizer.py` 是官方七参数入口，`CHECKPOINTS.json` 声明本地策略位置，`runs/` 保存统一评测的本地坐标、日志与摘要。二阶段默认 10 秒，最多 4096 个新编码快分、256 个父节点扩展、7 次包含初始保底的尺寸精评。搜索计数遵循 [v4 协议](../../../../../docs/RL_SEARCH_V4.md)。

配置在内部开发完成后冻结，再用统一 `project/scripts/test_optimizer.py --optimizer project/ml/initial_placement/experiments/versions/v029_guided_topology/my_optimizer.py --case-ids 0 49 99 --threads 2 --require-feasible` 验收。公开结果不用于选择配置，源码和权重不覆盖旧版本。

实际接入验收与内部质量限制见 [RESULTS.md](RESULTS.md)。公开基本验收通过，但内部加权质量回退，因此本版保留为实验入口。
