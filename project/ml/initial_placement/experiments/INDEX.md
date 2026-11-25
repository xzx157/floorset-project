# 实验版本与测试索引

每行对应一次测试。机器学习版本的本地模型权重另存于 checkpoints/。
点击版本查看方案，点击运行查看 summary.json；同一对比组的成功运行可直接比较。

| 版本 / 设计 | 运行 / 结果 | 样例 | 种子 | 线程 | 流程 | 合法数 | 成本总分 | 求解秒数合计 | 对比组 |
|---|---|---|---|---|---|---|---|---|---|
| [v020_refined_reference](versions/v020_refined_reference/DESIGN.md) | [v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011](versions/v020_refined_reference/runs/v020_refined_reference__my_optimizer__cases_all100__20261121_174905_936025_seed20261011/summary.json) | 全部100例 | 20261011 | 2 | 通过 | 100/100 | 1.042542 | 95.564 | 457ae680c527 |
