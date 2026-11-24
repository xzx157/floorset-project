# v042 sizing-aware accept/reject RL

## 目标

前面版本的主要差异是 RL 在候选菜单中选择动作，训练奖励主要来自 raw 代理。本版按论文中的局部搜索交互重做：

- state 来自 GA child 和合法 ECBL 编辑轨迹；
- action 是二元 accept/reject；
- 训练数据来自 GA seeded population 和 mutation child；
- episode 终局奖励来自真实 4-LP sizing 后成本；
- RL 精修结果可以进入 GA population，受 elite 保护。

## 网络

复用 v040 HyperGCN encoder，并新增 accept head：

```text
current graph embedding
+ candidate graph embedding
+ affected block embeddings
+ 67-D action/context features
→ accept logit
```

Critic 估计当前状态价值。v042 policy 从 v040 policy 的共享 encoder 和 critic 迁移，accept head 重新初始化。

## 训练数据

对每个内部训练题：

1. 用 raw beam 生成 seed population；
2. 选取最好 seed；
3. 对 seed 做 structural mutation，得到具有改进空间的 GA child；
4. 每个 child 先做 4-LP 初始 sizing；
5. 运行最多 5 步 accept/reject 轨迹；
6. 对轨迹历史最好 raw 候选再次做 4-LP sizing；
7. terminal reward：

```text
100 * log(initial_sized_cost / final_sized_cost)
```

如果 final sizing 失败则奖励 -10。raw improvement 只作为 dense shaping。

## Proposal 分布

训练 proposal 从 raw 前八名中采样：

- 50% 从严格改善邻居中采样；
- 其余从全部前八名采样；
- accept/reject 由当前策略采样；
- 训练期增加 60% forced-accept exploration，保证 accepted branch 有足够样本。

这避免 v042 早期训练中策略全部 reject、terminal reward 全为零的问题。

## PPO

- reward-to-go + value baseline；
- clip ratio 0.2；
- value loss 0.5；
- entropy coefficient 0.01；
- 8 次更新，每次 3 个 episode、15 个转移。

## GA 接入

P0V 默认使用 `rl_population=True`。RL 精修结果若优于原 child，会加入下一轮 GA offspring；同时 archive 和 raw elite 保留，避免 RL 早期退化破坏全局最好解。

## 边界

本版仍然是在完整布局上做 accept/reject，不是 Generalizable CBL 的顺序构造；proposal 仍限制在 raw 前八名，不是严格任意随机邻居。真实 sizing reward 只用于训练，不进入推理输入。
