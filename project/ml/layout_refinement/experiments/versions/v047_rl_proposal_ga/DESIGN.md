# v047 RL proposal GA

## 目标

把 action policy 从“GA 之后的局部精修器”改成 GA offspring 的 proposal generator：

- GA 仍负责 population、elite、crossover、mutation 和最终保留；
- action policy 在每个候选 parent 上对完整合法 ECBL 邻域打分；
- proposal 进入 offspring，接受 GA 的 raw 评估和 population 选择；
- proposal 菜单可缓存，避免一个 parent 的候选只产出一个子代。

## 实现

`RLProposalGARefiner` 覆盖基础 GA 的 `_ga_offspring` hook：

1. 以 `proposal_probability` 选择 RL proposal 或普通 GA crossover/mutation；
2. 对 parent 生成 `proposal_candidate_pool` 个合法邻居；
3. 用 action attention 采样一个候选；
4. 将同一菜单的剩余候选缓存给后续 offspring；
5. 允许 raw-safe proposal，退化时回退普通 GA。

`proposal_candidate_pool=4` 是为了避免每次都消耗完整 12 个 raw 候选，导致只跑一代 GA。所有被评测的候选都计入 GA raw 预算。

## 预算

- 28 LP 上限；
- matched GA 使用和 proposal GA 实际相同的 raw 评估数；
- proposal GA 不执行 post-GA local trajectory；
- 保留 finalist selector，方便与 v045/v046 对齐。

## 边界

- proposal policy 没有针对 sizing cost 端到端重训；
- proposal 仍以 raw menu 为状态；
- 目前的 proposal 缓存只按 parent topology 复用菜单；
- 该版本不替换 v045 archive-only，也不替换默认入口。
