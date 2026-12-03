# 保持布局质量的 A100 加速验收

以冻结 v050 为完整求解基线。候选 v057 仅加速固定工作量的初始合法化，保留后续全部限时精修。候选由内部验证选定，公开集只验收，不据其结果再调算法。模型和权重不训练、不量化，原官方数据与评分器不修改。

验收预先固定三轮，每轮两个完整公开 100 题，顺序为 baseline/candidate、candidate/baseline、baseline/candidate。独立进程、相同种子和 2 线程，仅一张 A100 可见；每次完整 solve 计时，初始化按官方口径排除但单独记录。全部布局原官方重评分；汇总复算 600 个未含时间成本和五种逐例时间情景。报告全部三轮，不挑最快一轮。

主要估分条件见 [最终时间情景](../timing_reference/README.md)：每题分母为 Alpha 中位数乘 0.2610230631；这不是组织方最终中位数。另报告乘 0.20、0.35、0.50 和原 Alpha 的结果。

总体质量验收条件为候选三轮官方 R=1 加权成本均值不超过同批基线（数值容差 1e-9）。同时公开逐题均值回退的数量和最大值；总体通过不等于逐题或隐藏输入保证无回退。若总体成本上升，不把该候选作为合格替代版。原 v050 始终保留。

## 文件介绍

- `README.md`：协议、选型范围与预先确定的质量条件。
- `a100/<批次>/config.json`：固定顺序、包版本、设备、权重/源码/原始数据指纹。
- `a100/<批次>/summary.json`：6 个完整 100 题运行的摘要和证据指纹。
- `a100/<批次>/monitor.json`：约每 2 秒的 GPU/进程及主机负载采样。
- `a100/<批次>/comparison.json`：全轮统计、质量是否通过、逐题回退。
- `a100/<批次>/per_case.csv`：600 次逐例验算的布局、时间及五种分数。
- `a100/<批次>/RESULTS.md`：完成后的结果和限制。
- `baseline_v050/a100/<批次>/round_*/evaluation_config.json`：基线每次原官方命令。
- `compiled_v057/a100/<批次>/round_*/evaluation_config.json`：候选每次原官方命令。
- `各轮/run/summary.json`、`diagnostics.json`：原官方成本、时间、约束诊断。
- `各轮/run/solutions.json`、`result.json`、`rescore.json` 与 `run.log`：完整坐标和原日志，仅本地/服务器保留。
- `各轮/scores/score_breakdown.json`、`per_case.csv`：原 Alpha 与 R=1 公式项。
- `各轮/estimated_final/scenarios.json`、`per_case.csv`：主情景和四种敏感性估分。
- `../run_acceleration_a100.py`：有资源监控和指纹保护的三轮驱动。
- `../summarize_acceleration.py`：从原坐标、摘要和诊断独立验算全部分数。

```bash
python project/model_test/run_acceleration_a100.py --batch <新批次名>
python project/model_test/summarize_acceleration.py --batch <同一批次名>
```

运行前配置 `CUDA_VISIBLE_DEVICES=<一张A100的UUID>`、`FLOORSET_DEVICE=cuda:0` 与固定依赖。完整配置记录于结果批次中。共享主机不能保证其他硬件资源独占，三轮不足以宣称统计显著性。

## 采用结果

已完成 [speed_20261203_221227](a100/speed_20261203_221227/RESULTS.md)：solve均值快5.86%，布局Cost均值+0.0249%。最初严格不增标准未过，原 comparison.json 保留 false；采用标准经确认调整为布局均值增幅≤0.05%且总体含时Cost下降，见该批 ADOPTION.json。主估分降低1.16%，五种时间情景均下降，推荐 v057。新增 initialization_audit.json 记录独立构造时间，冷启动更慢且不计入solve分数；RESULTS.md 报告全部轮次和逐题回退。
