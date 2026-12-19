# v160 批次核验

三个新进程分别运行公开验证集全部 100 题。重算时按题号连接数据，每轮单独聚合，最后取三轮算术平均。[逐轮文件](../../RESULTS.md) 已包含官方评分所需的差距、违反和计时字段。

## 从已发布摘要复算时间情景

使用[运行指南](../../../../GUIDE.md)的 Python 环境，在仓库根目录执行。此步骤无需重新推理或加载模型，也不会覆盖原始结果。

```bash
DATA=project/model_test/v159_v160_a100/candidate_v160/a100/v160_20261216_matched
OUTPUT=$(mktemp -d "$PWD/project/.tmp-rescore-XXXXXXXX")
for i in 1 2 3; do
  "$PYTHON" -B project/model_test/timing_reference/score_scenarios.py \
    --summary "$DATA/round_$i/run/summary.json" --output "$OUTPUT/round_$i"
done
```

新生成的 `scenarios.json` 中，主情景三轮的 `score` 应依次约为 0.739194704、0.739267064 和 0.739176973。复算固定已测布局与用时。重新运行 `solve` 会重新计时，数值可能变化。

[时间因子分解](TIME_FACTORS.json) 采用 `variants.candidate_v160` 下的 `rounds` 和 `mean`。在[初始化记录](initialization.json)中按 `version = v160_ecbl_room_q` 筛选即可验证三次构造耗时。原始坐标的重评分在测试时完成，发布的摘要可用于复核一致性标记。
