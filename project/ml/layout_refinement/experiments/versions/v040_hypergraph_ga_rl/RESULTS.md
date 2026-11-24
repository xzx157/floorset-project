# v040 HyperGraph GA + multi-step RL 结果

## 训练

HyperGCN actor-critic：

- 训练分片：6 个规模各 1 个内部题；
- 36 条多步 episode，每条 5 步；
- 60 个监督 warmstart 菜单；
- 12 次 clipped PPO 更新；
- 模型：2 层 HyperGCN、48 隐层、67 维动作上下文。

训练检查点的 SHA-256 为 `ff8570aeb297f19c4c6e22fca1d4cea58592ed29c5c9af43a4a61077589e4fac`。

## P0U 设置

- 两套独立 6 例内部验证，共 12 例；
- stock raw：512 fast score；
- GA raw：128 raw-beam seed，之后 12 代 GA，平均约 225 raw evaluations；
- GA+RL：相同 GA 路径，额外约 108 raw evaluations；
- smoothing/sizing：最多 7 次 sizing、28 LP；
- 所有保存布局均通过硬合法检查。

## 分种子结果

| 种子 | stock raw | GA raw | GA+RL | GA+RL vs GA raw |
|---|---:|---:|---:|---:|
| 20261272 | 1.978169 | 2.371257 | 2.364646 | 1 / 5 / 0 |
| 20261273 | 2.126820 | 2.121406 | 2.121328 | 2 / 4 / 0 |

## 合并结果

| 方法 | 加权 Cost | 普通均值 | vs GA raw 胜/平/负 | vs stock 胜/平/负 |
|---|---:|---:|---:|---:|
| stock raw | **2.052495** | **1.597214** | 5 / 4 / 3 | - |
| GA raw | 2.246332 | 1.670730 | - | 3 / 4 / 5 |
| GA+RL | 2.242987 | 1.643107 | **3 / 9 / 0** | 4 / 5 / 3 |

## 结论

- HyperGCN、seeded GA、PPO 局部精修和独立 ablation 链路全部可运行；
- RL archive 相对 GA raw 取得 3 胜、9 平、0 负，证明多步局部精修已有可归因增量；
- 但 GA+RL 相对 stock raw 仍为 4 胜、5 平、3 负，整体未达到替换门槛；
- GA 的全局探索仍弱于当前 raw beam，下一步应优先提高 GA 初始化多样性、改进 ECBL crossover 和扩大训练集，而不是只增加网络宽度；
- 本版保留为研究入口，不接默认 optimizer。
