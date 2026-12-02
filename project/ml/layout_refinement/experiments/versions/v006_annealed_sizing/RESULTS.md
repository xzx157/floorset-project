# 固定拓扑尺寸搜索实测

本机 Windows CPU，2 个计算线程。使用同一批 24 个内部验证实例和相同 GroupFlow 初值，覆盖 21、40、60、80、101、120 块。固定拓扑的尺寸评价限时 2 秒，完整 PPO 的第二阶段限时 10 秒。PPO 对照共用按原五次尺寸试探训练的冻结 v005 权重。各组均硬合法，Cost 按官方公式在 `RuntimeFactor=1` 下计算。表中时间包含首阶段和全部后处理。

| 方法 | 加权 Cost ↓ | 总求解秒数 | LP 次数 |
|---|---:|---:|---:|
| GroupFlow | 5.082787 | 37.59 | 0 |
| 固定拓扑 + 仅位置 LP | 4.885204 | 37.78 | 24 |
| 固定拓扑 + 五次尺寸试探 | 4.866881 | 43.15 | 95 |
| 固定拓扑 + 退火 | 4.842049 | 64.41 | 360 |
| 固定拓扑 + 近零温搜索 | 4.215560 | 59.94 | 361 |
| PPO + 五次尺寸试探 | 5.077729 | 74.54 | 388 |
| PPO + 退火 | 4.844997 | 150.35 | 1552 |
| PPO + 近零温搜索 | 4.255230 | 145.82 | 1543 |

固定拓扑的退火版在每例实际试探 450–517 套尺寸，访问全部 1,435 个可变单元。相对五次试探，同拓扑加权 Cost 下降 0.51%，16 例下降、8 例持平。最终布局在单例内最多调整 45 块的宽高。LP 总数为 360，尺寸试探总数为 12,340。

近零温对照使用同样的 2 秒限时、512 个额外提案上限和 16 次 LP 上限，将初温和终温都固定为 `1e-9`。退火版接受了 4,951 个升高快速代价的提案，近零温组实际接受 0 个。近零温相对常温度设定的退火改善 23 例、持平 1 例，加权 Cost 再降 12.94%。固定拓扑的最佳实测配置相对原 GroupFlow 降低 17.06%。

同样采用近零温尺寸搜索时，旧 PPO 策略相对固定拓扑有 1 例官方 Cost 下降、5 例上升、18 例持平。这组数据测量的是旧策略直接接入新评价器的表现。固定拓扑的 2 秒搜索可作为按新版奖励训练后的对照基线。

另在一个 80 块的训练实例上冻结策略，分别用原试探与新版尺寸搜索评价同一条轨迹。8 步的观测、候选与所选动作逐项相同，8 步的奖励数值发生改变，其中 3 步正负反转。例如第 2 步的奖励从 `-0.005623` 变为 `+0.087044`。新版尺寸搜索会改变不同拓扑的相对价值。比较重新训练后的 PPO 时，应固定新版尺寸评价与整段预算。

## 官方公开验证基本用例

两套冻结入口均完成用例 0、49、99，3/3 硬合法，保存坐标重评分一致。低温固定拓扑入口在 120 块的用例 99 上相对原 GroupFlow 调整了 85 块的尺寸，官方本地 Cost 为 `4.047255`，完整 solve 为 6.12 秒。

- 固定拓扑低温入口的逐例验收。[summary.json](../../../../../traditional/experiments/versions/v003_groupflow_sizing/runs/v003_groupflow_sizing__my_optimizer__cases_0-49-99__20261123_024725_761451_seed20261011/summary.json)
- PPO 加退火入口的逐例验收。[summary.json](https://github.com/xzx157/floorset-project/blob/b036e0d0e45362270e3d5bbb729bf3ed556ee33c/project/ml/initial_placement/experiments/versions/v025_groupflow_annealed/runs/v025_groupflow_annealed__my_optimizer__cases_0-49-99__20261123_024057_664698_seed20261011/summary.json)

## 本机复现与逐例数据

[退火设计与内部评测命令](DESIGN.md) · [固定拓扑低温入口](../../../../../traditional/experiments/versions/v003_groupflow_sizing/DESIGN.md)

本机 `experiments/benchmarks/annealed-sizing-20261123-final/` 下的 `internal_validation.json` 保存首组完全配对记录，`temperature_control.json` 保存近零温与仅位置 LP 的逐例记录，`low_temperature_ppo.json` 保存同温度 PPO 对照，`training_reward_comparison.json` 保存新旧奖励的逐步比较。`compare_low_temperature_ppo.py` 是同温度 PPO 对照的本机复现脚本。仅位置 LP 对照在旧评价器中使用 `size_trials=1`。顺序运行的首阶段时间存在波动。
