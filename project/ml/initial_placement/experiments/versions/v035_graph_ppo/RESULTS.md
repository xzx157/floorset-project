# v035：保持拓扑 Actor 职责的重训入口

直接使用原 v032 的推理类，替换为 v018 重训权重；原候选、分支、入围及尺寸优化算法不变。内部固定工作量 12 题双种子相对旧策略改善 0.619%，但没有稳定胜过无 Actor；更多证据与重复题审计见 [重训报告](../../../../../docs/GRAPH_PPO_RETRAIN_20261124.md)。公开前冻结为实验入口，不替换 v032。

121 项相关检查通过。统一公开 0/49/99 验收均合法，保存坐标重评分一致，官方本地 R=1 Cost 3.658212，非比赛分。完整 solve 约 6.878/9.657/14.979 秒；模型构造另测约 0.010 秒，排除模块导入，并非公开运行当时的初始化计时。

[公开验收摘要](runs/v035_graph_ppo__my_optimizer__cases_0-49-99__20261124_024003_019494_seed20261011/summary.json) · [权重和验证指纹](../../../../layout_refinement/experiments/versions/v018_graph_ppo/VALIDATION.json) · [公开前采用决定](../../../../layout_refinement/experiments/versions/v018_graph_ppo/SELECTION.json)

`my_optimizer.py` 负责官方接口与初始布局交接，`CHECKPOINTS.json` 声明三份本地权重，`DESIGN.md` 保存接入前方案。`runs/` 提交配置、摘要及诊断，完整坐标、评分和日志留本地。
