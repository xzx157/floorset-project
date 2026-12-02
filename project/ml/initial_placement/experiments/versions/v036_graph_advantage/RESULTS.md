# v036：中心化回报训练的实验入口

推理仍为原 v032 的拓扑搜索，使用 v019 Actor。确定搜索基线只用于训练。内部四组等工作量对照相对旧策略回退 0.070%，没有采用为默认方案；完整报告包含重合题审计及训练局限。[重训报告](../../../../../docs/GRAPH_PPO_RETRAIN_20261124.md)

121 项相关检查通过。冻结后统一公开 0/49/99 验收均合法，保存坐标重评分一致，官方本地 R=1 Cost 3.671612，非比赛分。完整 solve 约 5.443/8.886/15.129 秒；模型构造另测约 0.013 秒，排除模块导入，并非公开运行当时的初始化计时。未使用公开结果改权重或采用决定。

[公开验收摘要](runs/v036_graph_advantage__my_optimizer__cases_0-49-99__20261124_024041_918268_seed20261011/summary.json) · [权重和验证指纹](../../../../layout_refinement/experiments/versions/v019_graph_advantage/VALIDATION.json) · [公开前采用决定](../../../../layout_refinement/experiments/versions/v019_graph_advantage/SELECTION.json)

`my_optimizer.py` 负责官方接口与原推理类加载，`CHECKPOINTS.json` 声明本地权重，`DESIGN.md` 保存接入前方案。`runs/` 提交配置、摘要及诊断，完整坐标、评分和日志留本地。
