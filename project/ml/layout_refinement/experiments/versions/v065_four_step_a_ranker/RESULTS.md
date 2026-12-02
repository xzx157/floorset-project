# v065 终局收益排序的独立验证

从 24 道受审计内部训练题采集 368 个候选的完整 A 后标签，连同原布局共执行 392 次 A。42 个候选有可通过原保护规则的正收益，分布在 11 道题。复用 26 维快评特征和 v013 线性岭回归，冻结模型后取 48 道新内部验证题。验证题与训练题及 v064 诊断题的组 ID 均不重合。[设计](DESIGN.md) · [权重指纹和逐题报告](runs/20261126_train24_val48/summary.json)

| 48 题方法 | R=1 加权 Cost ↓ | 相对 raw 前三 | 胜 / 平 / 负 | A 次数 | 48 题原始秒数 | 46 题秒数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 直接 A | 1.197910265 | +0.97033% | 0 / 37 / 11 | 48 | 10,792.717 | 167.953 |
| raw 前三 | 1.186398254 | — | — | 183 | 11,109.582 | 457.347 |
| 软约束补位 | **1.186260527** | **−0.01161%** | 2 / 46 / 0 | 183 | 11,111.346 | 459.263 |
| raw 前二 + 线性排序第三席 | 1.186283018 | −0.00971% | 3 / 44 / 1 | 183 | 11,111.981 | 459.706 |

胜平负以同题 raw 前三为基线，Cost 绝对差不超过 1e-8 计为持平。排序器换了 41 题的入围，实际采用的改善候选分别排 raw 第 22、14、33。80 模块的回退题中，原第三名经过 A 后有收益，换入的新候选使该组回到原布局。排序器相对软约束补位为 2 胜、44 平、2 负，加权 Cost 高 0.00190%。排序器相对 raw 的分规模配对重采样 95% 区间为 −0.02315% 至 +0.00042%。

48 题各方法终局硬合法。3 题 ECBL 编码冲突时，各组均采用直接 A。共享几何后实际调用 A 239 次。计时按完整求解所需阶段实耗加总，验证初始化另计 1.824 秒。验证期间 Windows 待机与逐题索引 20、21 的求解相交，46 题列使用其余题目。Cost 仍采用完整 48 题。当前轻量模型对 raw 前三的总体收益很小，软约束补位在这批配对中取得最低加权 Cost。

## 复现

```powershell
$env:FLOORSET_DEVICE = 'cpu'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$python = './project/.venv/Scripts/python.exe'
$versions = 'project/ml/layout_refinement/experiments/versions'
$diagnostic = "$versions/v064_four_step_shortlist/runs/20261126_internal48_cache12/summary.json"
$run = Get-Date -Format 'yyyyMMdd_HHmmss'
& $python -B -X utf8 -m project.ml.layout_refinement.experiments.versions.v065_four_step_a_ranker.train --diagnostic $diagnostic --train-per-scale 2 --validation-per-scale 4 --seed 2026112665 --output "$versions/v065_four_step_a_ranker/runs/train24_val48_$run/summary.json"
```
