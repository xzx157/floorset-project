# v047 结果

## P0AA

内部验证 6 题，stock 256 fast score，GA 128 seed fast score，population 16，proposal candidate pool 4，28 LP 上限。matched GA 使用和 proposal GA 实际相同的 raw 评估数。

最新 raw-safe proposal 配置：

| 方法 | 加权 Cost | 普通均值 |
|---|---:|---:|
| stock | 1.363599 | 1.434985 |
| GA raw | 1.367861 | 1.457288 |
| proposal GA | 1.370184 | 1.486111 |
| matched GA | **1.366268** | **1.447991** |

proposal GA 逐例为 `3胜/1平/2负`，但普通均值更差。个别题有明显收益：proposal 在 40 模块题从 GA 的 `1.380686` 降至 `1.297117`；同时另有题退化，因此不能作为稳定替换方案。

## 早期 proposal 消融

- 完整 proposal 菜单 12 个候选但只返回一个 offspring 时，raw 预算被快速耗尽，GA 只跑约 1 代，结果明显退化。
- 菜单缓存 + 候选池 4 后，GA 能跑 2–6 代，性能才接近可比区间。
- 不做 raw-safe 门时，proposal 能出现很大的单题收益，但也会选择明显退化的 child；安全门减少了退化，却没有消除整体均值回退。

## 结论

RL proposal generator 已经成功接入 GA offspring 生成，但没有超过 matched GA。当前失败点不是接口，而是 proposal policy/监督目标和 GA 的 raw 预算仍不对齐。
