# v045 diverse action-RL archive

## 目标

v043/v044 的 RL 精修主要是一条 deterministic improvement 路径：每步只在 raw 改善动作中取策略 argmax。它安全，但 archive 分布窄，容易在同一个局部平台上重复采样。

本版只改变 action RL 产生 archive 的方式，不改 v043 policy 和 v044 finalist selector：

- 保留一条 deterministic raw-improvement 轨迹；
- 从同一 GA child 重新起步一条 stochastic 轨迹；
- stochastic 轨迹允许有限步 raw 回退，以跨越局部平台；
- 所有轨迹节点写入 archive；
- 推荐配置不把轨迹结果写回 GA population，避免 raw 排序和真实 sized 排序不一致时扰动精英。

## 搜索流程

```text
GA child
  ├─ deterministic trajectory: raw-improving policy argmax
  └─ exploratory trajectory:
       policy sampling over complete legal ECBL menu
       at most one raw-regression step
       after that, raw-improving actions only
```

两条轨迹都从同一 child 重建 `RelationalEnvironment`。`candidate_pool` 仅限制每题允许生成的合法 ECBL 邻居数量，不改变完整布局精修的定义。

## Archive 与 population

本版有两组配置：

- population injection：轨迹最终 best 若 raw 改善，可以进入 offspring；
- archive-only：轨迹 best 和所有中间 candidate 只进入 archive，GA population 与 GA raw 分支保持一致。

两套内部种子的审计显示 population injection 会带来 1 次负例；archive-only 在两种子中均为零负例，因此推荐 archive-only。

## 预算与安全

- P0Y 使用 28 LP 上限；
- GA+RL 和 matched GA 使用实际相同的 raw 评估预算；
- deterministic 轨迹保留 raw 改善安全路径；
- selector 仍保留 3 个 raw 安全 finalist；
- 公开验证集没有进入训练或参数选择。

## 边界

- 不重新训练 action policy；
- 只探索至多 1 次 raw regression；
- stochastic rollout 数量为 2，尚未做大规模搜索；
- 相对 matched GA 仍没有整体胜势，因此不替换默认入口。
