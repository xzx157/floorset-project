# 2026-11-23 ECBL PPO 正式训练结果

本机 Windows CPU、2 个计算线程。从已审计的官方 FloorSet-Lite 训练分片中的 56,000 个可用布局采样。以原 `v004_reference.npz` 为起点正式预训练，然后用 GroupFlow 生成的初值微调 PPO。本机缺少 v020 权重，实际微调初值与 v024 对照的第一阶段一致。[配置和复现命令](DESIGN.md)

| 阶段 | PPO 更新 | 实采轨迹 | 交互步 |
|---|---:|---:|---:|
| 参考布局扰动预训练 | 32 | 256 | 6,144 |
| GroupFlow 初值微调 | 16 | 128 | 3,072 |

本轮合计 48 次更新、384 条轨迹和 9,216 个交互步。两阶段均采满目标轨迹，检查点加载后的来源、父权重指纹和参数更新均通过核对。

## 内部验证集

按种子 20261125 选取 24 例。从同一份 GroupFlow 布局开始，三份 PPO 权重使用相同的轮末评价配置和推理预算。官方公式固定 `RuntimeFactor=1`，并按模块数加权。求解时间是同一初值生成时间加各策略的交接和搜索时间。

| 方法 | 硬约束通过 | 加权 Cost ↓ | 更换布局数 | Cost 下降 / 上升 | 总求解秒数 |
|---|---:|---:|---:|---:|---:|
| GroupFlow | 24/24 | 5.082787 | 0 | 0 / 0 | 29.51 |
| GroupFlow + 原试跑权重 | 24/24 | 5.089491 | 2 | 1 / 1 | 58.55 |
| GroupFlow + 正式预训练权重 | 24/24 | 5.077893 | 2 | 2 / 0 | 55.75 |
| GroupFlow + 正式微调权重 | 24/24 | 5.077729 | 2 | 2 / 0 | 55.44 |

微调权重相对原试跑权重成本降低 0.231%，相对 GroupFlow 降低 0.100%。微调权重比正式预训练权重再低 0.000165，两份正式权重均在 2 例上降低成本。微调权重完整求解累计 55.44 秒，其中 GroupFlow 初值累计 29.51 秒。

## 本机文件

- 正式预训练权重 `checkpoints/v005_reference_formal_20261123.npz`，SHA-256 `4df178b96d9ff4b5572c8d8e679a1cbf54174408c4c7c89ed7f3097b154728af`。
- 正式微调权重 `checkpoints/v005_groupflow_formal_20261123.npz`，SHA-256 `e7d505bcde8c51bed2a428f8420c4a8c5cff28617afdc3fdd55aa501df1b7ce7`。第 4、8、12 次更新另存有相同前缀的阶段权重。
- `experiments/benchmarks/ppo-formal-20261123/` 中的 `pretrain.log` 和 `finetune.log` 记录逐次更新。`validation.log` 和 `internal_validation.json` 记录逐例成本及布局替换，后者的 SHA-256 为 `b23e9e621c12bfd16d8454b4d5fddf32f39bf324dc746bd692ed3d80da7c6a2e`。
