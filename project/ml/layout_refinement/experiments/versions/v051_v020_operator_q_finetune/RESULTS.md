# v051 v020 operator-Q 微调结果

本版从 v048 的已选 operator-Q 权重继续训练，父权重 SHA-256 为 `ab446030...f946b2`，不是早期 `v004_reference.npz`。训练只使用受审计 `training` 分片上的 v020 合法初值；公开验证集和内部验证集没有进入梯度更新或检查点选择。

## 训练

固定采样 12 个规模、每个规模 2 题，共 24 条 v020 训练起点。每题最多执行 36 次邻域调用，实际采集 3,332 个转移。每个转移都包含真实矩形、六个可用邻域的状态和输入代理能量差。

| 项目 | 数值 |
|---|---:|
| 轨迹 | 24 |
| 转移 | 3,332 |
| 正奖励 | 52（1.56%） |
| 负奖励 | 0 |
| 采集时间 | 82.85 秒 |
| 拟合时间 | 8.52 秒 |
| PPO/Q 更新 | 3 次 Bellman 拟合 × 20 epoch |
| 学习率 / 折扣 | 0.0002 / 0.8 |

父权重直接加载，归一化均值、尺度及网络参数均保留；优化器、轨迹和拟合状态重新建立。训练输出为 `checkpoints/20261125_v020_ft/model.pt`，SHA-256 为 `431150...b440e`。训练报告保存在 checkpoint 目录的 `summary.json`，回放保存在 `transitions.npz`。

## 内部同初值对照

所有方法使用同一题、同一 v020 初值、同一邻域预算和同一搜索种子。Cost 为官方本地 `RuntimeFactor=1`，不是比赛榜单分。

| 数据集 | 方法 | 加权 Cost ↓ | 相对 v020 胜 / 平 / 负 | 相对父模型胜 / 平 / 负 | 第二阶段合计秒 |
|---|---|---:|---:|---:|---:|
| 12 个训练规模各 2 题 | v020 | 1.172895517 | — | — | 0 |
|  | v048 父模型 | 1.172893465 | 6 / 18 / 0 | — | 9.859 |
|  | v051 微调 | 1.172783412 | 9 / 15 / 0 | 5 / 18 / 1 | 10.079 |
| 12 个未见规模各 2 题 | v020 | 1.419447019 | — | — | 0 |
|  | v048 父模型 | 1.389321561 | 7 / 17 / 0 | — | 2.762 |
|  | v051 微调 | 1.389235457 | 10 / 14 / 0 | 6 / 16 / 2 | 2.822 |
| 合并 48 题 | v020 | 1.300342513 | — | — | 0 |
|  | v048 父模型 | 1.284769120 | 13 / 35 / 0 | — | 12.621 |
|  | v051 微调 | **1.284671447** | 19 / 29 / 0 | 11 / 34 / 3 | 12.901 |

合并后相对父模型降低 `0.00760%`；按数据批次和规模分层重采样 50,000 次的 95% 区间为 `[0.00325%, 0.01213%]`。所有 48 题均硬合法。

收益并不均匀：第一组的主要改善来自 40 模块题的 `1.416861 → 1.414513`，第二组来自 55、85、95、105、119 模块题。另有 1 题在第一组和 2 题在第二组出现小幅回退。因此该结果支持“同分布微调有可测增量”，不支持把 0.0076% 解释为稳定的公开集收益，也不足以替换当前 v040 的 v048 + v050 默认组合。

## 复现

从仓库根目录执行：

```powershell
$python = './project/.venv/Scripts/python.exe'
$module = 'project.ml.layout_refinement.experiments.versions.v051_v020_operator_q_finetune'
$version = 'project/ml/layout_refinement/experiments/versions/v051_v020_operator_q_finetune'
& $python -B -X utf8 -m "${module}.train" --per-scale 2 --iterations 3 --epochs 20 --seed 2026112508 --output "$version/checkpoints/<新的运行目录>"
$model = "$version/checkpoints/20261125_v020_ft/model.pt"
& $python -B -X utf8 -m "${module}.audit" --per-scale 2 --seed 2026112509 --model $model --output "$version/runs/20261125_internal_24_rerun/summary.json"
& $python -B -X utf8 -m "${module}.audit" --scales 24 34 45 55 65 75 85 95 105 111 116 119 --per-scale 2 --seed 2026112510 --model $model --output "$version/runs/20261125_unseen_24/summary.json"
```

第一次审计在写完 JSON 后因缺省 `json` 导入退出；该文件保留为 `runs/20261125_internal_24/`，修正后结果在 `_rerun/`。训练和正式配对均未读取官方公开验证集。
