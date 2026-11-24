# v041 结果

## Semantic crossover

在 v040 与 v041 相同的 12 题 GA seeds 上：

| 方法 | GA raw 加权 Cost |
|---|---:|
| v040 S-only crossover | 2.246332 |
| v041 record-aware crossover | **2.229101** |

record-aware crossover 使 GA raw 加权 Cost 下降约 `0.77%`，说明保留 L/T 与 block 的耦合有效。

## Expanded PPO

扩展训练从 v040 checkpoint 继续：

- 训练题从 6 增至 12；
- 96 个 episode；
- 6 步 horizon；
- 216 个 warmstart 菜单；
- 24 次 clipped PPO 更新；
- 训练 293.7 秒。

但 v041 expanded policy 在 P0U 中只相对 GA raw 取得 `1胜/11平/0负`，低于 v040 父策略的 `2胜/10平/0负`。扩大训练没有转化为更好的最终布局选择。

## P0U

两套 6 例内部验证，共 12 例。所有方法均通过硬合法检查。

### v040 parent policy + v041 semantic GA

| 方法 | 加权 Cost | 普通均值 | vs GA raw |
|---|---:|---:|---:|
| stock raw | **2.052495** | **1.597214** | 3 / 5 / 4 |
| GA raw | 2.229101 | 1.620351 | - |
| GA+RL | 2.228866 | 1.618348 | **2 / 10 / 0** |

### v041 expanded policy + v041 semantic GA

| 方法 | 加权 Cost | 普通均值 | vs GA raw |
|---|---:|---:|---:|
| GA raw | 2.229101 | 1.620351 | - |
| GA+RL | 2.229089 | 1.619959 | 1 / 11 / 0 |

## 结论

- semantic ECBL crossover 是可保留的正向改进；
- 扩大 PPO 数据没有稳定改善最终布局，当前不应替换 v040 父策略；
- 即使使用 semantic crossover，GA+RL 仍整体弱于 stock raw；
- 下一步应转向 GA 初始多样性和更接近最终 sizing 的长期价值，而不是单纯扩大 PPO 更新次数。
