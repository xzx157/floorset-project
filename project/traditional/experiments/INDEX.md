# 实验版本与测试索引

每行对应一次测试。机器学习版本的本地模型权重另存于 checkpoints/。
点击版本查看方案，点击运行查看 summary.json；同一对比组的成功运行可直接比较。

| 版本 / 设计 | 运行 / 结果 | 样例 | 种子 | 线程 | 流程 | 合法数 | 成本总分 | 求解秒数合计 | 对比组 |
|---|---|---|---|---|---|---|---|---|---|
| [v002_groupflow](versions/v002_groupflow/DESIGN.md) | [v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011](versions/v002_groupflow/runs/v002_groupflow__my_optimizer__cases_all100__20261121_025014_148377_seed20261011/summary.json) | 全部100例 | 20261011 | 2 | 通过 | 100/100 | 3.810435 | 117.252 | 485a7aeeeac9 |
| [v002_groupflow](versions/v002_groupflow/DESIGN.md) | [v002_groupflow__my_optimizer__cases_all100__20261123_011909_624006_seed20261011](versions/v002_groupflow/runs/v002_groupflow__my_optimizer__cases_all100__20261123_011909_624006_seed20261011/summary.json) | 全部100例 | 20261011 | 2 | 通过 | 100/100 | 3.810435 | 103.399 | e090816f3ea5 |
| [v003_groupflow_sizing](versions/v003_groupflow_sizing/DESIGN.md) | [v003_groupflow_sizing__my_optimizer__cases_0-49-99__20261123_024725_761451_seed20261011](versions/v003_groupflow_sizing/runs/v003_groupflow_sizing__my_optimizer__cases_0-49-99__20261123_024725_761451_seed20261011/summary.json) | 0,49,99 | 20261011 | 2 | 通过 | 3/3 | 4.026313 | 7.745 | 1bb7f29c1abb |
| [v003_groupflow_sizing](versions/v003_groupflow_sizing/DESIGN.md) | [v003_groupflow_sizing__my_optimizer__cases_0-49-99__20261125_201359_072459_seed20261011](versions/v003_groupflow_sizing/runs/v003_groupflow_sizing__my_optimizer__cases_0-49-99__20261125_201359_072459_seed20261011/summary.json) | 0,49,99 | 20261011 | 2 | 通过 | 3/3 | 4.026313 | 7.213 | 1bb7f29c1abb |
| [v003_groupflow_sizing](versions/v003_groupflow_sizing/DESIGN.md) | [v003_groupflow_sizing__my_optimizer__cases_all100__20261125_201715_906519_seed20261011](versions/v003_groupflow_sizing/runs/v003_groupflow_sizing__my_optimizer__cases_all100__20261125_201715_906519_seed20261011/summary.json) | 全部100例 | 20261011 | 2 | 通过 | 100/100 | 3.290176 | 182.677 | e090816f3ea5 |
