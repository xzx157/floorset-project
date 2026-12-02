# v032 context-aware neural ranker

## 动机

v029 的线性尾部模型能够偶尔恢复 raw 代理盲点，但不能稳定识别。论文中的局部搜索状态强调当前能量、邻居能量、历史最好和搜索进度；现有 45 维 Actor 主要描述当前候选，对这些上下文表达不足。

## 模型

上下文模型沿用现有合法候选和真实 post-sizing 标签，并显式加入：

- 候选在全缓存 raw 排名中的位置；
- 相对 raw 最优的 gap；
- 当前 reference Actor 分数及 Actor 排名；
- 动作来源、深度和候选软约束；
- 全局排名与 guided-swap、深度、局部 raw 排名及软约束的交互。

网络为 64-32-1 MLP，使用 pairwise logistic 与 listwise 目标。raw 排序与真实成本冲突的 pair 加权，尾部 winner 再额外加权。

最终名额提供：

```text
neural1: raw 5 + context ranker 1
neural2: raw 4 + context ranker 2
```

所有部署方法仍为初始 4 LP + 6 个候选 x 4 LP = 28 LP。

## 数据

- 训练：v029 尾部 18 题/576 候选 + v027 深层 18 题/1296 候选；
- 验证：v029 尾部 12 题/384 候选 + v027 深层 12 题/864 候选；
- 模型选择只使用验证划分；
- 另用未参与模型选择的新采样 36 配对复核。

## 边界

- 模型不直接使用 GroupFlow；
- 不使用官方成本作为候选输入；
- 先保持 raw 4/5 个名额，不让神经模型控制整条搜索；
- 当前仍不替换默认 raw 策略。
