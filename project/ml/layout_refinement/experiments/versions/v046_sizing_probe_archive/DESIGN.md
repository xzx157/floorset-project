# v046 sizing-probe archive

## 目标

v045 证明 stochastic archive 能改善单路径 action RL，但最终 sized winner 仍可能不在 raw 前沿。本版在 archive 生成过程中加入真实 4-LP sizing probe，并让 probe 结果参与 finalist 选择。

## 流程

对每个 GA child：

1. 执行 v045 的 deterministic 和 stochastic trajectory；
2. 取轨迹中 raw 最好的新 topology；
3. 对候选 topology 做一次真实 4-LP sizing probe；
4. 把 probe 的 layout、cost、LP/geometry 计数缓存；
5. finalist hook 优先保留 probe 已经验证的 topology；
6. 父级 final phase 复用缓存，不重复解同一个 topology。

probe 使用与 final sizing 相同的 `evaluate_sizes`、固定房间检查和 `check_layout`。

## 预算

- P0Z 的 LP 上限仍为 28；
- probe 计入 `result.sizing_evaluations`、`geometry_calls` 和 `lp_calls`；
- 默认 `probe_budget=1`；
- finalist policy 仍保留 raw 安全候选；
- matched GA 使用与实际 raw 评估数相同的预算。

## 结论

这个版本验证了“搜索内 probe 的接口和预算会计”，但没有取得质量收益：probe 选的是 raw best 而不是 sized best，且只测一个候选，无法改变后续轨迹。当前保留为实验实现，推荐仍是 v045 archive-only。
