# v044 论文映射

## 与 GoodFloorplan 的关系

本版沿用图状态、Actor-Critic 精修和真实布局质量评估，并增加基于真实 sizing 的 finalist 监督。与论文相比，当前数据规模和端到端训练规模仍然很小。

## 与 Generalizable CBL 的关系

v043 已经补上 query-key action attention 和 CBL 状态；v044 进一步把注意力侧的候选质量监督放到最终 LP 入围阶段。仍然不是从空 CBL 顺序构造，也没有固定轮廓约束。

## 与 local-search/GA 论文的关系

GA 使用 ECBL record crossover，RL 使用多步局部精修。v044 的新颖点是：

- collector 同时覆盖局部菜单和最终 archive；
- finalist selector 只使用推理时可见特征预测真实 sized quality；
- finalist 保留 raw 安全槽，避免学习排序完全替代 raw。

## 剩余差异

1. 原始标签只有 624，实际 top-12 训练行只有 288，远低于论文级训练集。
2. selector backbone 冻结，尚未做完整端到端 finetune。
3. finalist 只在 6 个内部验证题上审计，仍需独立内部种子复核。
4. 仍未实现固定轮廓，也未实现完整 CBL 从零生成。
5. 最终 LP 次数仍受 28 次上限，selector 的收益必须与匹配 raw 预算的 GA 比较。
