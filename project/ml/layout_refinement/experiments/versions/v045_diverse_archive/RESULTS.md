# v045 结果

## P0Y 设置

- 6 个内部验证题（21/40/60/80/101/120）；
- stock 256 fast score；
- GA 128 seed fast score、8 代、population 16；
- action RL 1 child、3 步；
- diverse RL 2 条轨迹；
- 每条 stochastic 轨迹最多允许 1 步 raw regression；
- 28 LP 上限；
- matched GA 使用和 diverse RL 实际相同的 raw 评估数。

## 两种子 archive-only

### seed 20261330

| 方法 | 加权 Cost | 普通均值 |
|---|---:|---:|
| stock | 1.363599 | 1.434985 |
| GA raw | 1.367861 | 1.457288 |
| action-only RL | 1.366465 | 1.456452 |
| diverse archive | **1.344320** | 1.451841 |
| matched GA | 1.347325 | **1.398266** |

diverse 相对 action-only RL：`1胜/5平/0负`。

### seed 20261370

| 方法 | 加权 Cost | 普通均值 |
|---|---:|---:|
| stock | 1.256268 | 1.596090 |
| GA raw | 1.443486 | 1.557613 |
| action-only RL | 1.443486 | 1.557613 |
| diverse archive | **1.443322** | **1.556658** |
| matched GA | 1.449313 | 1.570083 |

diverse 相对 action-only RL：`1胜/5平/0负`。

## Population injection 消融

允许 diverse trajectory 的 best 写入 GA population 时：

- 第一种子：`3胜/3平/0负`；
- 第二种子：`1胜/4平/1负`。

第二种子出现负例，说明 stochastic trajectory 不应直接改变 raw elite/population。最终推荐配置因此是 archive-only。

## 结论

- diverse archive 已经能在两种独立内部种子上稳定产生 `1胜/5平/0负`，相对单路径 action RL 没有失败；
- 第一种子加权 Cost 从 `1.366465` 降到 `1.344320`；
- 但 matched GA 在普通均值上仍更好，当前仍不替换默认入口；
- 下一阶段应继续改善 archive 内的 sizing-aware 保留策略，而不是增加 population 注入。
