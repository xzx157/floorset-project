# v046 结果

## P0Z

内部验证 6 题、28 LP 上限，P0Z 比较：

- stock raw；
- GA raw；
- 单路径 action RL；
- v045 diverse archive；
- v046 sizing-probe archive；
- matched GA。

### 加权 Cost

| 方法 | 加权 Cost | 普通均值 |
|---|---:|---:|
| stock | 1.363599 | 1.434985 |
| GA raw | 1.367861 | 1.457288 |
| action-only RL | 1.366465 | 1.456452 |
| diverse archive | **1.358490** | **1.448364** |
| sizing probe | 1.366392 | 1.455004 |
| matched GA | 1.347325 | 1.398266 |

diverse archive 相对 action-only RL 为：`1胜/5平/0负`。
sizing probe 相对 diverse archive 为：`1胜/4平/1负`。

## Probe 行为

probe 确实执行了真实 sizing，并把结果计入预算；但 probe 的候选来自当前轨迹的 raw best。对于某些题目，这个 candidate 的 sized cost 并没有优于已有 raw 安全候选，反而占用了 final sizing 名额。

因此，单纯“在 best raw candidate 上探一次 size”不足以让 RL 胜过 diverse archive。要产生收益，probe 必须反馈到后续 action 的选择，而不是只在 finalist 阶段替换一个候选。

## 结论

- probe 缓存和预算会计实现正确；
- P0Z 没有质量收益；
- 不替换 v045 archive-only 推荐配置；
- 下一步应做 sizing-aware expansion（probe 后改变 frontier），而不是再加静态 finalist probe。
