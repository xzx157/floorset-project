# v052 几何 A/B 结果

本版回答两个问题：

1. Transformer 合法化后，第二阶段的 v048 operator search + v050 是否比 v020 的 QP + shape/frame neighborhood 更适合作为最终几何优化；
2. 加入一个不执行最终 LP 的快速 ECBL 拓扑筛选后，结论是否改变。

所有 Cost 为官方本地 `RuntimeFactor=1`；只使用受审计内部验证集，公开集没有参与。

## 24 题默认预算

12 个规模各 2 题，seed `2026112512`。A 使用 v020 原始预算，B 使用 v048 默认预算并追加 v050。

| 方法 | 加权 Cost ↓ | 合法 | 相对输入胜 / 平 / 负 | 24 题几何总秒数 |
|---|---:|---:|---:|---:|
| Transformer + legalize | 1.171754408 | 24/24 | — | — |
| 快速拓扑筛选 | 1.226902329 | 24/24 | — | 7.28（单列） |
| A：legalize → v020 geometry | 1.133225407 | 24/24 | 22 / 2 / 0 | 13.14 |
| B：legalize → v048 + v050 | 1.163234131 | 24/24 | 6 / 18 / 0 | 4.47 |
| A：topology → v020 geometry | **1.125987570** | 24/24 | 22 / 2 / 0 | 13.16 |
| B：topology → v048 + v050 | 1.175519554 | 24/24 | 18 / 6 / 0 | 4.55 |

在相同合法化输入上，A 对 B 为 **20 胜 / 2 平 / 2 负**；经过相同拓扑输入后，A 对 B 为 **21 胜 / 2 平 / 1 负**。A 的加权 Cost 分别低约 `2.58%` 和 `4.22%`，但默认预算约慢 `2.94×`。

## 压缩 A 预算

将 A 的 fixed-shape QP 预算从 `0.0008*N` 降至 `0.0004*N`，shape/frame 预算从 `0.006*N` 降至 `0.0015*N`，仍使用相同 24 题和 B 权重。

| 方法 | 加权 Cost ↓ | A/B 胜平负 | 24 题几何总秒数 |
|---|---:|---:|---:|
| A：legalize → 快速 v020 geometry | **1.135292344** | 20 / 2 / 2 | 5.68 |
| B：legalize → v048 + v050 | 1.163234131 | — | 4.49 |
| A：topology → 快速 v020 geometry | **1.128656045** | 19 / 3 / 2 | 5.65 |
| B：topology → v048 + v050 | 1.175519554 | — | 4.56 |

A 的耗时降到约 B 的 `1.26×` 后，仍有约 `2.4%` 的加权质量优势。因此 A 的优势不只是来自更多几何预算。

## 36 题合并与稳定性

合并另一组 12 题独立抽样并按题目去重后共 36 题：

| 方法 | 加权 Cost ↓ |
|---|---:|
| legalize | 1.263207979 |
| topology | 1.302983954 |
| A：legalize → A | 1.170547977 |
| B：legalize → B | 1.204987619 |
| A：topology → A | **1.169249563** |
| B：topology → B | 1.213232377 |

A 对 B：直接输入为 **32 胜 / 2 平 / 2 负**，拓扑后为 **33 胜 / 2 平 / 1 负**。A 相对 legalize 为 34 胜 / 2 平 / 0 负；B 相对 legalize 有 9 次回退。

但“拓扑是否值得”目前不稳定：

- `topology → A` 对 `legalize → A` 为 12 胜 / 10 平 / 14 负。
- 加权差接近零：按规模分层重采样 50,000 次的 95% 区间约为 `[-0.58%, +0.85%]`，不能拒绝零收益。
- 快速拓扑筛选本身从 legalize 的 `1.263208` 退到 `1.302984`，并显著增加 Grouping 违反；A 只是把这种退化大部分恢复。

## 结论

- **最终几何优化应选 A**：v020 的 QP + shape/frame neighborhood 在当前质量和近等时预算下都优于 v048+v050。
- **不建议把 B 作为最终几何器**保留；B 的主要职责应限制在它独有的 swap/relocate/重插入动作上，或者直接作为研究入口保留。
- **`legalize → topology → A` 方向可行但尚未证明优于 `legalize → A`**。当前拓扑筛选使用 raw proxy，它挑出的布局经常在真实几何下更差。下一步应先改变拓扑候选评分，例如用 A 的小预算真实评价 top-k 候选，或训练“最终 A 质量”的拓扑排序器，再做闭环对照。
- 本版不替换 v020/v040 默认入口，也不使用公开验证集做选择。

## 复现

```powershell
$python = './project/.venv/Scripts/python.exe'
$module = 'project.ml.layout_refinement.experiments.versions.v052_legalize_topology_geometry_ab'
$version = 'project/ml/layout_refinement/experiments/versions/v052_legalize_topology_geometry_ab'
& $python -B -X utf8 -m "${module}.audit" --per-scale 2 --seed 2026112512 --output "$version/runs/<运行目录>/summary.json"
& $python -B -X utf8 -m "${module}.audit" --per-scale 2 --seed 2026112512 --a-polish-factor 0.0004 --a-shape-factor 0.0015 --output "$version/runs/<快速A目录>/summary.json"
```
