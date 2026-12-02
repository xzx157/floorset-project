# v044 finalist selector with real sizing labels

## 目标

v043 已经能在完整合法 ECBL 布局上做 action-set attention，但 finalist 仍按 raw cost 排序。本版专门处理这个问题：

1. 从内部训练题的局部菜单和最终 GA/action-RL archive 中采集真实 4-LP sizing 标签；
2. 在这些标签上训练 finalist selector；
3. 推理时保留 raw 安全名额，再用 selector 补足 finalist 名额；
4. 仍然从完整合法布局精修，不做逐块顺序 CBL 构造。

## 标签

`collect.py` 从 GA child 的局部菜单采集标签，`collect_archive.py` 从实际搜索结束时的 archive 采集标签。两类标签使用同一字段：

```text
group, blocks, topology, raw_cost,
sized_cost, root_sized_cost, source, step
```

`raw_cost` 只来自搜索阶段的代理评测；`sized_cost` 必须来自固定房间后的真实 LP 评估。若 sizing 结果不满足 `check_layout`，该样本不会写入标签文件。

本版正式训练使用：

- 局部菜单标签：336 条；
- 最终 archive 标签：288 条；
- 原始合并去重后：624 条；
- 对每个题只保留推理同分布的 raw 前 12 名，实际训练行 288 条；
- 覆盖 24 个内部训练题（六个规模各 4 题）。

公开验证集没有进入采集或训练。

## 选择器

`FinalistSelector` 使用 v043 action-attention backbone 的 HyperGCN + CBL 编码器。训练时冻结 backbone，只训练 quality head，输入为：

```text
candidate global embedding
+ root global embedding
+ candidate-root difference
+ log(raw/root_raw)
+ raw relative to menu best
+ raw rank
+ root raw / candidate raw
```

输出由 raw 基线加 sizing correction 组成的相对 sized cost：

```text
score = log(raw / root_raw) + correction
target = log(candidate_sized_cost / root_sized_cost)
```

其中 correction head 只学习 raw 到真实 sized cost 的偏差，避免模型把有限的标签全部用于重复拟合 raw 排序。损失由 MSE 和组内 listwise cross-entropy 组成。selector 的输入不包含 sized cost、参考解或最终布局标签。

## Finalist hook

v042 的基础 refiner 增加了 `_select_finalists(...)` 默认 hook，原实现完全保持 raw 排序。v044 的 `FinalistSelectorGARefiner` 覆盖这个 hook：

- 固定保留 raw 前 `raw_slots=3`；
- 在 raw 前 `selector_pool=12` 中按 selector 预测补 `selector_slots=3`；
- selector 强制从尚未被 raw 槽选中的候选中补位，避免 finalist 被 raw 前几名重复占满；
- 按 topology 去重；
- selector 缺失或解码失败时回退 raw finalist。

因此选择器只能影响最终入围，不会绕过 raw 安全候选。

## 边界

- selector backbone 在标签训练时冻结，尚未进行大规模端到端重训。
- 实际参与训练的 288 个 top-12 候选仍远少于论文级数据量。
- archive 标签来自内部训练搜索，和验证搜索仍存在分布差。
- selector 只在 finalist 阶段介入；GA 生成和 action RL 仍沿用 v043。

